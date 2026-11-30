"""Reconstruct a recorded acquisition series: defocus and astigmatism refit per frame, every other optic held fixed.

``refit="none"`` instead reconstructs every scan at the complete initial fit, with no fitting evaluations.

A full fifth-order fit takes seconds to minutes; between frames of a time series the specimen height and
the objective lens drift, but coma, trefoil, spherical aberration and the sample tilt change far less.
``series`` therefore keeps the reference fit's coordinates and refines only C10 and the two C12 components
on each new frame, starting from the previous frame, with the same model-agreement objective and exact-gradient
trust-region refinement as the full fit. On the measured series this is about 0.05 s of fitting per frame, so the
per-frame time is dominated by reading the compressed acquisition, far inside the 13 s scan.

Each new phase is also placed live: registered against the frame placed before it by the lattice-safe band
lattice-safe band registration, with Bragg-spot bands from the first frame, and added in register to a
combined image that grows with the drift. On the measured series this adds 0.013 s a frame (median) and
agrees with the full pairwise drift to 0.09 Å over 107 Å of drift; ``DirectPtychoSeries.align`` then re-places every frame by that pairwise drift.

With ``save_dir`` each frame's optics and shift are written as it finishes, so a restarted kernel
reconstructs the finished frames from them, with no refit and no registration, and continues.

``method`` adds the regularized phase-only and amplitude + phase reconstructions at each frame's optics,
moved by the shifts measured on the direct ptychography phase: on a measured 40-frame series at 1536 x 1536 (2026-10-24,
one GPU) they cost a median 0.039 s and 0.050 s a frame beside direct ptychography's 0.034 s, 0.84 s a frame in all,
with shifts identical to direct ptychography alone and a 26 GB peak above the reference session.
"""

import copy
from collections import Counter, deque
from contextlib import ExitStack, nullcontext
from functools import wraps
import hashlib
import json
import re
import threading
import time
import weakref
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from quantem.gpu import io
from quantem.gpu.device.cuda_runtime import cp
from quantem.gpu.direct_ptycho._register import bands, peaks, prepared, register_spectra, shifted, spots
from quantem.gpu.resident.hot_pixels import hot_pixel_outcome
from quantem.gpu.direct_ptycho._annular_detector import annular_counts, annular_limits
from quantem.gpu.direct_ptycho.direct_workflow import settings as direct_settings
from quantem.gpu.direct_ptycho.fifth_order_fit import _objective, _refine_with_gradients
from quantem.gpu.direct_ptycho.fifth_order_parameters import public_params
from quantem.gpu.direct_ptycho.persistence import _write_atomically, acquisition_identity, json_value, software_signature
from quantem.gpu.direct_ptycho.results import DirectPtychoResult, host_array, reference_phase_limits

# Coordinates 0..2 of the fifth-order vector: C10 and the two C12 components.
VARIED = slice(0, 3)
# A defocus refit that moves C10 more than this from the last frame's, or ends on its search bounds, is not trusted:
# the frame keeps the last frame's optics (one bad scan must not carry into the phases and the drift after it).
MAX_DEFOCUS_STEP_NM = 50.0
EVALUATION_CAP = 300
# Pair confidence below which a frame is not added to the combined image. On the measured series every pair
# drift rejected as a wrong region or lattice image scored at most 0.034 and every neighbour pair at
# least 0.050; the live check is a neighbour pair (each frame against the one placed before it), whose
# lowest live score there is 0.043.
CONFIDENCE = 0.04
# The live search reaches as far as drift's pairs: the residual past the extrapolated guess is a few Å.
REACH_A = 30.0
# The layout of a saved frame record; a record of another layout is computed again.
# 3: the shared settings name the output factor upsampling (upsampling_factor in 2).
# 4: each frame's C10/C12 refit is the exact-gradient trust region, held coordinates fixed (main's /3).
# 5: the shared settings name the output factor upsample (upsampling in 4).
RECORD_SCHEMA = "quantem.direct-stream-frame/6"


def _regularization(key, strengths):
    """Resolve the same damping strengths that produced this image."""
    if key == "phase_of_mean":
        return {}
    method = "complex" if key in ("complex", "amplitude") else "phase"
    policy = direct_settings(method, strengths.get("phase_damp"),
                             strengths.get("amplitude_damp") if method == "complex" else None,
                             None, None)
    return {name: policy[name] for name in ("phase_damp", "amplitude_damp") if name in policy}


def _damping_caption(policy):
    return " · ".join(f"{key.replace('_', ' ')} {value:g}" for key, value in policy.items())


class DriftVelocity(dict):
    """A drift fit as ``viewer.drift`` holds it; a notebook shows it as one line, ``dict(...)`` every field."""

    def summary(self) -> str:
        row, col = self["velocity"]
        scans = self["scans"]
        rotation = self.get("scan_rotation_deg")
        return (f"DirectPtycho drift {(row ** 2 + col ** 2) ** 0.5:.4f} nm/s (row {row:+.4f}, col {col:+.4f}) over "
                f"{scans[0]} to {scans[-1]} ({len(scans)} scans, {self['times_s'][-1]:.1f} s), R² "
                f"{self['fit_r2'][0]:.2f}/{self['fit_r2'][1]:.2f}"
                + ("" if rotation is None else f", scan rotation {rotation:.1f}°")
                )

    def __repr__(self) -> str:
        return self.summary()

    def _repr_pretty_(self, printer, cycle) -> None:
        printer.text(self.summary())

    @classmethod
    def from_shifts(cls, picked, names, started, shifts_A, sampling_A, rotations, time_source):
        """Fit registered image displacements over one interval of constant commanded velocity."""

        if len(started) < 3 or any(t is None for t in started):
            raise ValueError("Measure drift from at least three timed, registered scans.")
        seconds = np.asarray([(t - started[0]).total_seconds() for t in started])
        if not np.isfinite(seconds).all() or not (np.diff(seconds) > 0).all():
            raise ValueError("Every fitted scan needs its own increasing time; see phases.report().")
        times = seconds - seconds[0]
        sampling = np.asarray(sampling_A, dtype=float)[:2]
        if not np.isclose(sampling[0], sampling[1], rtol=1e-3):
            raise ValueError(f"Square scan steps only: sampling_A={tuple(sampling)}.")
        shift_A = np.asarray(shifts_A, dtype=float)
        shift_px = (shift_A - shift_A[0]) / sampling
        frames = np.asarray(picked, dtype=float)
        per_s = np.polyfit(times, shift_px, 1)                 # (2, 2): slope and intercept per axis
        fitted = np.outer(times, per_s[0]) + per_s[1]
        spread = ((shift_px - shift_px.mean(axis=0)) ** 2).sum(axis=0)
        r2 = [1.0 if spread[axis] == 0 else float(1 - ((shift_px[:, axis] - fitted[:, axis]) ** 2).sum() / spread[axis])
              for axis in (0, 1)]
        pixel_nm = float(sampling[0]) / 10
        rotations = {round(r, 3) for r in rotations if r is not None}
        if len(rotations) > 1:
            raise ValueError(f"The fitted scans ran at different scan rotations {sorted(rotations)}°: fit one rotation.")
        result = {
            "frames": picked, "scans": names,
            "shift_px": shift_px.tolist(), "times_s": times.tolist(),
            "velocity_px_per_frame": np.polyfit(frames, shift_px, 1)[0].tolist(),
            "velocity_px_per_s": per_s[0].tolist(), "fit_r2": r2,
            "velocity": (per_s[0] * pixel_nm).tolist(), "velocity_unit": "nm/s",
            "pixel_size": pixel_nm, "pixel_unit": "nm",
            "frame_interval_s": float(times[-1] / (picked[-1] - picked[0])),
            "scan_rotation_deg": rotations.pop() if len(rotations) == 1 else None,
            "scans_started_utc": [None if when is None else when.isoformat() for when in started],
            "time_source": time_source, "backend": "directptycho",
        }
        return cls(result)


def _scan_label(name: str) -> str:
    """Use the scan number and any suffix as the report label."""
    return re.sub(r"^series_(?=[0-9])", "", name)


def _locked(method):
    """Keep live additions and public result reads on the same completed frame."""
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            return method(self, *args, **kwargs)
    return locked


class _FrameStep:
    """The per-frame work of ``series``: one recorded or resident frame at a time.

    For each frame: open a session on its counts with the reference calibration, refit the
    three low-order coordinates (C10 and the two C12 components) from the previous frame's
    values with every other optic held at ``fit``'s, reconstruct each requested method at
    those optics, and register the direct ptychography phase against the last confidently placed frame onto
    one combined canvas per method. Both entry points call these methods, so a live frame
    and a recorded frame are processed by the same code.
    """

    def __init__(self, ptycho, fit: DirectPtychoResult, methods, *, bounded=False, neural_model=None, annulus_mrad=None):
        self.fit = fit
        self.methods = methods
        self.neural_model = neural_model
        self.annulus_mrad = annulus_mrad
        # Direct ptychography first: its phase is what each frame is registered on.
        self.runs = ("phase_of_mean", *(name for name in methods if name not in ("phase_of_mean", "neural")))
        self.reference = np.array(fit.optimizer["coordinates"])
        self.bounds = np.array(fit.optimizer["bounds"])[VARIED]
        self.start = self.reference[VARIED].copy()
        self.full_bounds = np.array(fit.optimizer["bounds"], dtype=float)
        self.latest = self.reference.copy()         # the last scan's coordinates: where a full refit starts
        self.kind = type(ptycho)
        self.settings = {
            "backend": ptycho.backend, "voltage_kV": ptycho.voltage_kV, "semiangle_mrad": ptycho.semiangle_mrad,
            "scan_sampling_A": ptycho.scan_sampling_A, "detector_sampling_mrad": ptycho.detector_sampling_mrad,
            "bright_field_center_px": ptycho.bright_field_center_px,
            "bright_field_radius_px": ptycho.bright_field_radius_px,
            "scan_detector_rotation_deg": fit.scan_detector_rotation_deg,
            "scan_detector_rotation_flipped": fit.scan_detector_rotation_flipped,
        }
        self.lattice = self.canvases = self.anchor = None
        self.bounded = bounded
        self.placed = deque(maxlen=2) if bounded else []

    def open(self, data):
        """A session on one frame's counts with the reference calibration, so frames differ only in counts."""
        return self.kind(data, **self.settings)

    def refit(self, session, clock, began):
        """Maximize the normalized model agreement over C10, C12 and phi12 from the previous frame's values.

        ``began`` is when the frame's setup started (before its session opened), so ``setup_s`` covers both.
        """
        objective = _objective(session, gradients=True)
        clock["setup_s"] = time.perf_counter() - began
        began = time.perf_counter()
        coordinates, evaluations, stop = _refit(objective, self.reference, self.start, self.bounds)
        clock["refit_s"] = time.perf_counter() - began
        optics, tilt, depth = public_params(objective, coordinates, 5)
        return objective, coordinates, evaluations, stop, optics, tilt, depth

    def full(self, session, clock, began):
        """Refine every aberration through fifth order, tilt and depth from the last scan's (rotation kept).

        The optics move little between scans, so this converges in a few evaluations where a fresh fit searches 200
        trials first (11-17, 512 x 512 scans: 0.07 s against 1.5 s, the same agreement). A refinement that ends on a
        search bound the start was not on falls back to the fresh fit, ``aberrations()``.
        """
        objective = _objective(session, gradients=True)
        clock["setup_s"] = time.perf_counter() - began
        began = time.perf_counter()
        low, high = self.full_bounds[:, 0], self.full_bounds[:, 1]
        start = np.clip(self.latest, low, high)
        record = _refine_with_gradients(objective, start, self.full_bounds, float(objective.values(start, 1)[0]),
                                        EVALUATION_CAP)
        coordinates = np.asarray(record["coordinates"], dtype=float)
        if (_on_bound(coordinates, low, high) & ~_on_bound(start, low, high)).any():
            fitted = session.aberrations(check_rotation=False, compute_loss=False, show=False, verbose=False)
            clock["refit_s"] = time.perf_counter() - began
            return (objective, np.array(fitted.optimizer["coordinates"], dtype=float), fitted.optimizer.get("evaluations"),
                    "full fit (the refinement from the last scan ended on a search bound)",
                    fitted.aberrations, fitted.sample_tilt_mrad, fitted.depth_spread_nm)
        clock["refit_s"] = time.perf_counter() - began
        optics, tilt, depth = public_params(objective, coordinates, 5)
        return objective, coordinates, record["objectives"], f"full refit from the last scan: {record['stop']}", \
            optics, tilt, depth

    def run(self, session, optics, tilt, depth, upsample, strengths, scan):
        """Every requested method at the frame's optics; returns the fit copy that carries them."""
        chosen = copy.copy(self.fit)
        chosen.aberrations, chosen.sample_tilt_mrad, chosen.depth_spread_nm = optics, tilt, depth
        reconstructed, sampling, seconds = _run(session, chosen, self.runs, upsample, strengths,
                                                       neural=self.neural_model is not None)
        if self.neural_model is not None:
            began = time.perf_counter()
            guide = annular_counts(session, scan, self.neural_model.annulus_mrad)
            self.neural_model._check(session, upsample)
            prepared = session._prepared_direct[1]["phase"]
            neural = self.neural_model._apply(prepared, reconstructed["phase"], sampling, guide)
            reconstructed["neural"] = cp.from_dlpack(neural)
            cp.cuda.get_current_stream().synchronize()
            seconds["neural_s"] = time.perf_counter() - began
            if self.annulus_mrad == self.neural_model.annulus_mrad:
                reconstructed["annular_counts"] = cp.from_dlpack(guide)
        if self.annulus_mrad is not None and "annular_counts" not in reconstructed:
            began = time.perf_counter()
            counts = annular_counts(session, scan, self.annulus_mrad)
            reconstructed["annular_counts"] = cp.from_dlpack(counts)
            seconds["annular_s"] = time.perf_counter() - began
        return chosen, reconstructed, sampling, seconds

    def place(self, index, reconstructed, sampling, saved=None):
        """Register the frame's direct ptychography phase and add every method's image to its canvas in register.

        Frame 0 starts the canvases and has no pair to score (infinite confidence). Later frames are
        registered against the last confidently placed frame unless ``saved`` gives the shift and
        confidence already measured; a frame below ``CONFIDENCE`` stays out of every combined image.
        """
        if index == 0:
            self.lattice = _lattice(reconstructed["phase_of_mean"], sampling)
            if self.bounded:
                self.anchor = SimpleNamespace(last=SimpleNamespace(
                    whole=(0, 0), piece=cp.asarray(reconstructed["phase_of_mean"], dtype=cp.float64)))
                self.placed.append((0, (0.0, 0.0)))
                return (0.0, 0.0), float("inf")
            # The direct ptychography canvas registers the frames; every other image only follows its shifts.
            self.canvases = {key: _start(reconstructed[key]) for key in ("phase_of_mean", *_keys(self.methods)) if key in reconstructed}
            self.placed = [(0, (0.0, 0.0))]
            return (0.0, 0.0), float("inf")
        canvas = self.anchor if self.bounded else self.canvases["phase_of_mean"]
        if saved is None:
            shift, score = _place(canvas, reconstructed["phase_of_mean"], self.lattice, sampling, REACH_A,
                                  _guess(self.placed, index), accumulate=not self.bounded)
        else:
            shift, score = saved
            if score >= CONFIDENCE:
                if self.bounded:
                    canvas.last = _positioned(reconstructed["phase_of_mean"], shift)
                else:
                    _add(canvas, reconstructed["phase_of_mean"], shift)
        if score >= CONFIDENCE:
            self.placed.append((index, shift))
            if not self.bounded:
                for key, canvas in self.canvases.items():
                    if key != "phase_of_mean":
                        _add(canvas, reconstructed[key], shift)
        return shift, score

    def untrusted(self, coordinates, optics, previous) -> str:
        """Why this frame's refit is not used (empty when it is): C10 moved more than ``MAX_DEFOCUS_STEP_NM`` from
        the last frame's, or the refit ended on a search bound of C10 or C12."""
        varied = np.asarray(coordinates, dtype=float)[VARIED]
        span = self.bounds[:, 1] - self.bounds[:, 0]
        edge = (np.abs(varied - self.bounds[:, 0]) < 1e-6 * span) | (np.abs(varied - self.bounds[:, 1]) < 1e-6 * span)
        if edge.any():
            return "the refit ended on its search bound"
        if previous is not None and "C10_nm" in optics and "C10_nm" in previous:
            jump = abs(float(optics["C10_nm"]) - float(previous["C10_nm"]))
            if jump > MAX_DEFOCUS_STEP_NM:
                return f"defocus moved {jump:.0f} nm from the last frame (more than {MAX_DEFOCUS_STEP_NM:g} nm)"
        return ""

    def advance(self, coordinates):
        """The next frame's refit starts from this frame's low-order values."""
        self.start = coordinates[VARIED].copy()

    def rebase(self, coordinates, optics, tilt, depth):
        """A periodic full refit becomes the reference: later frames refit defocus and astigmatism with its
        higher orders, tilt and depth held, starting from its low orders."""
        fitted = copy.copy(self.fit)
        fitted.aberrations, fitted.sample_tilt_mrad, fitted.depth_spread_nm = dict(optics), tilt, depth
        fitted.optimizer = {**self.fit.optimizer, "coordinates": np.asarray(coordinates, dtype=float).tolist()}
        self.fit = fitted
        self.reference = np.array(coordinates, dtype=float)
        self.start = self.reference[VARIED].copy()


def _fit_band(session):
    """While a frame's optics are refitted: the whole-scan fit band of an encoded scan the device cannot hold densely
    (``DirectPtycho._whole_scan_for_fit``, as ``aberrations()`` fits it); nothing for a session with its spectrum."""
    streamed = getattr(session, "_streamed", None)
    if streamed is None or not streamed.full_scan_only:
        return nullcontext()
    placement = session._whole_scan_band(False)
    # no room for the band either: the refit says so itself (the session holds the encoded scan only)
    return nullcontext() if placement is None else session._whole_scan_for_fit(placement, False)


def _on_bound(coordinates, low, high):
    """Which coordinates sit on their search bound; a coordinate held fixed (no span) never does."""
    span = high - low
    return (span > 0) & ((np.abs(coordinates - low) < 1e-6 * span) | (np.abs(coordinates - high) < 1e-6 * span))


def series(ptycho, sources, fit: DirectPtychoResult, *, refit="defocus", method="phase_of_mean", upsample="auto", save_dir=None,
           max_frames: int | None = None, neural_model=None, annulus_mrad=None, full_refit_every: int | None = None,
           show: bool = True, verbose: bool = True, **strengths) -> "DirectPtychoSeries":
    """Refit C10, C12 and phi12 on each source with ``fit``'s higher orders, tilt and depth held.

    Each source, a recorded file or a scan already resident as an ANS dataset (``ArinaListener.datasets``), is
    read compressed onto the reference session's GPU and opened with the reference
    calibration (voltage, semiangle, scan step, fitted detector sampling and bright-field disk, rotation),
    so frames differ only in their counts. Frame ``k`` starts from frame ``k - 1``'s low-order values and
    maximizes the normalized model agreement ``A(z) / A(z_start)`` over the three coordinates; its
    conventional direct ptychography phase is reconstructed with the result, and so is each ``method`` (``"phase_of_mean"``,
    ``"phase"``, ``"complex"`` or a tuple of them) at the same optics, the regularized ones with
    ``strengths`` (``run``'s ``phase_damp``, ``amplitude_damp``, ``smoothness_inv_A``,
    ``detector_weighting``). ``fit`` must be a fifth-order fit (``search="standard"`` or ``"broad"``) of
    the reference session. ``refit="full"`` instead refines every aberration through fifth order, tilt and depth on
    every frame, starting from the frame before (the first from ``fit``; the reference rotation kept), and falls back
    to a fresh ``aberrations()`` when that refinement ends on a search bound.
    ``refit="none"`` holds every aberration, sample tilt and depth at the initial fit, without fitting.
    ``full_refit_every=5`` (with ``refit="defocus"``) fits every aberration through fifth order on scans 5, 10, ...
    (refined from the scan before, the reference rotation kept); the scans between refit defocus and astigmatism with that
    fit's higher orders, tilt and depth held, so slow changes of the higher orders are followed too.

    Each direct ptychography phase is then registered against the last confidently placed frame (``_place``: lattice-safe
    band registration with frame 0's Bragg spots), whatever the methods: the regularized images move by
    the shift measured on it, so every combined image shares one registration. With ``show`` in a
    notebook, one figure (latest frame and combined image of the first method, drift) refreshes at most
    twice a second.

    With ``save_dir``, ``<save_dir>/stream/<frame>.json`` records each frame's optics, shift, confidence
    and timings. A later call with the same ``fit`` and sources reconstructs a recorded frame from its
    saved optics and places it at its saved shift, then refits the first unrecorded frame from the last
    recorded one, so the series equals one uninterrupted run (``_recorded`` says what must match). The
    records hold no images, so a resumed call may ask for other methods or strengths.

    The frames are added one at a time (``DirectPtychoSeries.add``), so a series given no sources is the same
    series built while scans arrive: each ``add`` is one more frame of this loop.
    ``max_frames=N`` retains the latest N results and combines only accepted frames within that
    window. Absolute frame indices and drift against the first scan are preserved. The default
    ``None`` retains the complete history. Input counts remain the caller's responsibility.
    """
    # Files are read one at a time and freed after their frame; scans already resident (a live stream's
    # encoded datasets) are used in place and stay the caller's.
    sources = [Path(source) if isinstance(source, (str, Path)) else source for source in sources]
    result = DirectPtychoSeries._begin(ptycho, fit, refit=refit, method=method, upsample=upsample, save_dir=save_dir,
                              show=show, strengths=strengths, frames=len(sources), max_frames=max_frames,
                              full_refit_every=full_refit_every, neural_model=neural_model,
                              annulus_mrad=annulus_mrad)
    if show and not sources and result._state.panel.display is not None:
        try:
            view = result.show(interactive=True)
        except ModuleNotFoundError as error:
            if error.name not in {"quantem.widget", "ipywidgets"}:
                raise
        else:
            result._state.panel.display(view)
            result._state.panel.display = None  # the interactive view updates on each add
    iterator = sources
    if verbose and sources:
        from tqdm.auto import tqdm

        description = {"full": "Fitting every frame", "none": "Reconstructing with fixed optics",
                       "defocus": "Refitting defocus and astigmatism"}[refit]
        iterator = tqdm(sources, desc=description,
                        unit="frame")
    for index, source in enumerate(iterator):
        result._add(source, final=index == len(sources) - 1)
    # The registration's torch blocks are reused frame to frame; return them once the series is done.
    torch.cuda.empty_cache()
    if verbose:
        result._announce_flagged()
    return result


@dataclass(frozen=True, slots=True, eq=False)
class PtychoFrame:
    """Reconstruction and registration for one completed scan.

    ``phase`` is the phase-only direct solution. ``neural_phase`` is the full
    phase after the frozen neural phase model of this scan. Both are in radians
    and share the series' GPU storage. Images are None for methods that were
    not run. ``displacement_A`` is the measured (row, column) displacement
    relative to frame zero. ``placed``
    records whether registration accepted the frame for the combined image.
    ``aberrations`` contains the coefficients used on this scan. ``annular_counts`` is the
    measured sum on the native scan grid over ``annulus_mrad`` (inner inclusive,
    outer exclusive). Both annular fields are None when no band was requested
    and no model supplied. The series keeps only the latest annular image;
    holding this result keeps its arrays alive as the rolling window advances.
    """

    index: int
    name: str
    direct_phase: "cp.ndarray" = field(repr=False)
    phase: "cp.ndarray | None" = field(repr=False)
    neural_phase: "cp.ndarray | None" = field(repr=False)
    complex_phase: "cp.ndarray | None" = field(repr=False)
    amplitude: "cp.ndarray | None" = field(repr=False)
    displacement_A: tuple[float, float]
    placed: bool
    aberrations: dict[str, float] = field(default_factory=dict, repr=False)
    annular_counts: "cp.ndarray | None" = field(default=None, repr=False)
    annulus_mrad: tuple[float, float] | None = None
    object_sampling_A: tuple[float, float] | None = None
    phase_damp: float | None = None
    amplitude_damp: float | None = None

    def show(self, *, size="medium", cmap: str = "gray"):
        """Show this scan's phase and, when available, its measured annular image.

        The phase is neural when fitted, otherwise direct phase, complex-fit
        phase or direct ptychography in that order. Images have independent contrast and
        calibrated scale bars. Returns a Matplotlib figure.
        """
        import matplotlib.pyplot as plt

        from quantem.gpu.display._layout import panel_figure, panel_inches

        for key, values in (("neural", self.neural_phase), ("phase", self.phase),
                            ("complex", self.complex_phase), ("phase_of_mean", self.direct_phase)):
            if values is not None:
                break
        image = host_array(values)
        sampling = self.object_sampling_A
        if sampling is None:
            raise ValueError("Display a reconstruction with calibrated object_sampling_A in Å per pixel.")
        title = f"{_NAMES[key]} (rad)"
        if self.phase_damp is not None:
            title += f"\nphase damping {self.phase_damp:g}"
            if key == "complex" and self.amplitude_damp is not None:
                title += f" · amplitude damping {self.amplitude_damp:g}"
        panels = [(image, title, sampling)]
        if self.annular_counts is not None:
            counts = host_array(self.annular_counts)
            native_sampling = tuple(pixel * n / m for pixel, n, m in zip(sampling, image.shape, counts.shape))
            inner, outer = self.annulus_mrad
            panels.append((counts, f"Measured annular counts\n{inner:g}–{outer:g} mrad", native_sampling))
        width = panel_inches(size)
        figure, axes = panel_figure(1, len(panels), width, width, title_lines=2)
        for axis, (values, label, pitch) in zip(axes.flat, panels, strict=True):
            _panel(figure, axis, values, label, np.percentile(values, (1, 99)), pitch, width, cmap)
            axis.set_aspect(pitch[0] / pitch[1])
        plt.close(figure)
        return figure


@dataclass
class DirectPtychoSeries:
    """A recorded series: per frame the low-order optics (``aberrations``, higher orders, tilt and depth
    are ``reference``'s), the exact parameters each reconstruction received (``fits``), the refit's
    bookkeeping (``refits``: evaluations, stop, resumed from a record), the direct ptychography phase every frame is
    registered on (``phase``), one stack per requested image (``images``: each method's phase in rad,
    and ``"amplitude"`` with ``"complex"``), each image combined in register (``combined``) and how
    many frames reach each of its pixels (``cover``); after ``align``, ``sigma_A`` holds the pairwise
    solve's σ per frame (row, col, Å).

    By default, image stacks and per-frame records retain the complete series. ``max_frames`` keeps
    only the latest results and their combined footprint, with a separate last-confident anchor.
    A caller's resident-count budget does not bound these results or reconstruction workspaces.
    """

    frames: tuple[str, ...]
    phase: object = field(repr=False)
    images: dict = field(repr=False)
    methods: tuple[str, ...]
    aberrations: tuple[dict, ...]
    refits: tuple[dict, ...] = field(repr=False)
    fits: tuple[DirectPtychoResult, ...] = field(repr=False)
    timings: tuple[dict, ...] = field(repr=False)
    reference: DirectPtychoResult = field(repr=False)
    object_sampling_A: tuple[float, float]
    shifts_A: np.ndarray = field(repr=False)
    confidence: tuple[float, ...] = field(repr=False)
    placed: tuple[bool, ...] = field(repr=False)
    combined: dict = field(repr=False)
    cover: object = field(repr=False)
    sources: tuple = field(repr=False)  # recorded files (Path) or resident ANS datasets
    session: dict = field(repr=False)
    max_frames: int | None = None
    sigma_A: np.ndarray | None = field(default=None, repr=False)
    # Every frame since the first, also those that left a rolling window: scan name, start time (UTC), shift (Å),
    # whether it was placed, and the piezo position and scan rotation its scan recorded at Go. A few numbers a frame.
    timeline: tuple = field(default=(), repr=False)
    # What adding the next frame needs: the frame step, the record chain and the growing image stacks.
    _state: SimpleNamespace | None = field(default=None, repr=False)
    _latest_annular_counts: object = field(default=None, init=False, repr=False)
    _lock: object = field(default_factory=threading.RLock, init=False, repr=False, compare=False)

    @classmethod
    def _begin(cls, ptycho, fit, *, refit, method, upsample, save_dir, show, strengths,
               frames=0, max_frames=None, full_refit_every=None, neural_model=None, annulus_mrad=None):
        """An empty series on ``ptycho``'s calibration; ``frames`` sizes the image stacks when known."""
        if refit not in ("none", "defocus", "full"):
            raise ValueError(f'refit={refit!r}: use "defocus" (C10, C12, phi12 from the frame before) or "full" '
                             '(aberrations on every frame), or "none" (the complete initial fit, unchanged).')
        if max_frames is not None and (isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1):
            raise ValueError(f"max_frames must be a positive integer or None for complete history; got {max_frames!r}.")
        if full_refit_every is not None:
            if isinstance(full_refit_every, bool) or not isinstance(full_refit_every, int) or full_refit_every < 1:
                raise ValueError(f"full_refit_every must be a positive integer or None; got {full_refit_every!r}.")
            if refit != "defocus":
                raise ValueError(f'full_refit_every refits in between with refit="defocus"; got refit="{refit}".')
            if save_dir is not None:
                raise ValueError("save_dir resumes defocus refits from the initial fit; leave it unset with full_refit_every.")
        records = None if save_dir is None else Path(save_dir).expanduser() / "stream"
        if records is not None and refit != "defocus":
            raise ValueError(f'save_dir resumes defocus refits; refit="{refit}" keeps no frame records.')
        methods = (method,) if isinstance(method, str) else tuple(dict.fromkeys(method))
        if neural_model is not None:
            if ptycho.backend != "cuda":
                raise ValueError("A series with a frozen neural phase model requires a CUDA reference session.")
            # Keep the current phase and its neural companion available together.
            methods = tuple(dict.fromkeys(("neural", "phase", *methods)))
            _check_neural_strengths(strengths)
        elif "neural" in methods:
            raise ValueError("Pass neural_model=DirectPtycho.load_neural_phase(checkpoint) for a neural phase image.")
        if annulus_mrad is not None:
            annulus_mrad = annular_limits(annulus_mrad)
        elif neural_model is not None:
            annulus_mrad = neural_model.annulus_mrad
        step = _FrameStep(ptycho, fit, methods, bounded=max_frames is not None,
                          neural_model=neural_model, annulus_mrad=annulus_mrad)
        device = f"cuda:{cp.cuda.runtime.getDevice()}"
        # Every frame has the reference calibration, so "auto" is resolved (and a capped factor announced) once.
        factor = ptycho._resolve_upsample(upsample)
        if neural_model is not None:
            neural_model._check(ptycho, factor)
        # What every frame's record shares: the reference fit it refits from and the code that ran it.
        shared = None if records is None else {
            "reference": {"coordinates": fit.optimizer["coordinates"], "bounds": fit.optimizer["bounds"],
                          "signature": fit.metadata.get("signature")},
            "settings": {**step.settings, "upsample": upsample}, "software": software_signature(),
        }
        regularization = {key: _regularization(key, strengths) for key in _keys(methods)}
        state = SimpleNamespace(
            step=step, refit=refit, full_refit_every=full_refit_every, strengths=strengths, factor=factor,
            records=records, shared=shared,
            resuming=records is not None, previous=None, panel=_LivePanel(reference_phase_limits(fit), methods[0],
                damping=_damping_caption(regularization[methods[0]]), enabled=show),
            # What each load did with the detector's flagged pixels, announced once for the series.
            flagged={} if max_frames is None else deque(maxlen=max_frames),
            capacity=frames, stacks=None, scan=None, views=[], blank=weakref.WeakSet(), frozen=False, count=0, shifts_px=(),
        )
        session = {"kind": type(ptycho), "settings": step.settings, "upsample": factor, "device": device,
                   "regularization": regularization}
        if annulus_mrad is not None:
            session["annulus_mrad"] = annulus_mrad
        if neural_model is not None:
            session["phase_checkpoint_sha256"] = neural_model.checkpoint_sha256
        return cls(frames=(), phase=None, images={}, methods=methods, aberrations=(), refits=(), fits=(), timings=(),
                   reference=fit, object_sampling_A=None, shifts_A=np.zeros((0, 2)), confidence=(), placed=(),
                   combined={}, cover=None, sources=(),
                   session=session,
                   max_frames=max_frames, _state=state)

    @property
    @_locked
    def total_frames(self) -> int:
        """Number of processed frames, including results that left the rolling window."""
        return len(self.frames) if self._state is None else self._state.count

    @property
    @_locked
    def frame_indices(self) -> tuple[int, ...]:
        """Absolute zero-based indices of the retained frames, in chronological order."""
        return tuple(range(self.total_frames - len(self.frames), self.total_frames))

    @_locked
    def drift(self) -> DriftVelocity:
        """Image drift in (row, col) nm/s, a line through the retained frames' shifts against their start times.

        With ``max_frames=3`` that is the newest three scans: the scans since the last piezo jog when the jog
        follows every third scan.

        Examples
        --------
        >>> series.drift()  # doctest: +SKIP
        DirectPtycho drift 0.0371 nm/s (row +0.0300, col -0.0218) over series_4 to series_6 (3 scans, 9.1 s), R² 0.99/0.98
        """
        from datetime import datetime, timezone

        if not all(self.placed):
            raise ValueError("Only successfully registered phases can determine a drift velocity.")
        times, rotations = [], []
        for source in self.sources:
            metadata = getattr(source, "metadata", {})
            stamp = metadata.get("received_utc")
            if not stamp:
                raise ValueError("A drift rate requires an acquisition timestamp for each scan.")
            when = datetime.fromisoformat(stamp)
            times.append(when if when.tzinfo else when.replace(tzinfo=timezone.utc))
            rotations.append((metadata.get("optics") or {}).get("scan_rotation_deg"))
        return DriftVelocity.from_shifts(list(self.frame_indices), list(self.frames), times, self.shifts_A,
                                         self.object_sampling_A, rotations, "scan start")

    @property
    @_locked
    def latest(self) -> PtychoFrame | None:
        """Reconstruction of the most recent completed scan, or None before the first scan.

        Read once to get matching images and displacement even if another scan
        arrives. The zero-based index includes frames evicted from a rolling
        window. Images are GPU views; copy an image before editing it.

        Examples
        --------
        >>> series.add(scan)  # doctest: +SKIP
        >>> reconstruction = series.latest
        >>> phase = reconstruction.phase
        >>> neural_phase = reconstruction.neural_phase
        """
        if not self.frames:
            return None
        slot = len(self.frames) - 1
        images = {name: stack[slot] for name, stack in self.images.items()}
        row, col = self.shifts_A[slot]
        display_key = next((key for key in ("neural", "phase", "complex") if key in images), "phase_of_mean")
        damping = self.session.get("regularization", {}).get(display_key, {})
        return PtychoFrame(
            index=self.total_frames - 1, name=self.frames[slot], direct_phase=self.phase[slot],
            phase=images.get("phase"), neural_phase=images.get("neural"),
            complex_phase=images.get("complex"), amplitude=images.get("amplitude"),
            displacement_A=(float(row), float(col)), placed=bool(self.placed[slot]),
            aberrations=dict(self.aberrations[slot]) if self.aberrations else {},
            annular_counts=self._latest_annular_counts, annulus_mrad=self.session.get("annulus_mrad"),
            object_sampling_A=self.object_sampling_A,
            phase_damp=damping.get("phase_damp"), amplitude_damp=damping.get("amplitude_damp"),
        )

    @_locked
    def add(self, scan) -> dict:
        """Add a completed scan: apply its selected fit policy, reconstruct, place it and return its report row.

        ``scan`` is a recorded file or a resident ANS dataset (one ``ArinaListener`` scan); it is processed
        exactly as ``series`` processes its next frame, so a series built scan by scan as scans arrive
        equals ``series`` of the same scans. A resident scan is named by its acquisition (``series``
        metadata). Open interactive views (``show(interactive=True)``) are redrawn with it. Pass
        ``series.add`` as an ``ArinaListener`` ``process`` to reconstruct every scan while reception continues.
        """
        with cp.cuda.Device(int(self.session["device"].split(":")[1])):
            self._add(Path(scan) if isinstance(scan, (str, Path)) else scan, final=True)
        key = self.frames[-1] if self.max_frames is None else self.total_frames - 1
        return {"Frame": self.frames[-1], **self.report(to_dict=True)[key]}

    @_locked
    def _add(self, source, *, final):
        """One frame of the series: load (a file), open the session with the reference calibration, refit,
        reconstruct each method, store the images, place the direct ptychography phase, refresh the views, write the record."""
        state, step, methods = self._state, self._state.step, self.methods
        if state.frozen:
            raise RuntimeError("This series was aligned or reconstructed again; start a new series to add scans.")
        index = self.total_frames
        if self.max_frames is not None:
            # Keep the published anchor/window intact if the next frame cannot finish.
            step = copy.copy(step)
            step.placed = deque(step.placed, maxlen=2)
            step.anchor = None if step.anchor is None else copy.copy(step.anchor)
        resident = not isinstance(source, Path)
        if (resident and step.neural_model is not None and hasattr(source, "device")
                and str(source.device) != self.session["device"]):
            raise ValueError(f"Scan belongs to {source.device}, series belongs to {self.session['device']}. "
                             "Use a series on the scan's owning device.")
        if resident and state.records is not None:
            raise ValueError("save_dir resumes a series of recorded files; resident scans have no file to identify "
                             "them by. Leave save_dir unset, or save the scans first and pass their paths.")
        if resident:
            name = str(source.metadata.get("series") or f"scan {index + 1}")
        else:
            name = source.name.removesuffix("_master.h5")
        clock = {}
        began = time.perf_counter()
        data = session = objective = reconstructed = band = None
        try:
            data = source if resident else io.load(source, device=self.session["device"], verbose=False)
            clock["load_s"] = time.perf_counter() - began
            flagged = (hot_pixel_outcome(data.metadata["hot_pixel_correction"])
                       if "hot_pixel_correction" in data.metadata else None)
            if flagged is not None and self.max_frames is None:
                state.flagged.setdefault(flagged, []).append(name)
            scan = tuple(data.shape[:2])
            if state.scan is None:
                state.scan = scan
            elif scan != state.scan:
                # Frames are placed by shifting whole images onto one canvas; another scan size is another field.
                raise ValueError(f"{name} has scan shape {scan}, the series began with {state.scan}: "
                                 "pass frames of one scan shape")
            began = time.perf_counter()
            session = step.open(data)
            saved = objective = None
            band = ExitStack()                      # an encoded scan's fit band, held only while its optics are refitted
            if state.records is not None:
                # A frame's refit starts from the frame before and its placement from the frames placed
                # before it, so its identity holds the SHA-256 of the previous frame's record, which holds
                # the one before it: a recomputed frame invalidates every later record, also when the run
                # stopped before rewriting them, and only an unbroken chain from the first frame is reused.
                identity = {**state.shared, "index": index, "previous": state.previous, "source": acquisition_identity(
                    source, hot_pixel_correction=data.metadata.get("hot_pixel_correction"))}
                saved = _recorded(state.records / f"{name}.json", identity) if state.resuming else None
                state.resuming = saved is not None
            if saved is not None:
                clock["setup_s"], clock["refit_s"] = time.perf_counter() - began, 0.0
                coordinates, evaluations, stop = np.array(saved["coordinates"]), saved["evaluations"], saved["stop"]
                optics, tilt, depth = saved["aberrations"], tuple(saved["sample_tilt_mrad"]), saved["depth_spread_nm"]
            elif state.refit == "none":
                clock["setup_s"], clock["refit_s"] = time.perf_counter() - began, 0.0
                coordinates, evaluations, stop = step.reference.copy(), 0, "fixed initial fit"
                optics = dict(step.fit.aberrations)
                tilt, depth = step.fit.sample_tilt_mrad, step.fit.depth_spread_nm
            elif state.refit == "full" or (state.full_refit_every and index and index % state.full_refit_every == 0):
                # The reference rotation is kept: the session is opened with it and a flipped frame is another calibration.
                band.enter_context(_fit_band(session))
                objective, coordinates, evaluations, stop, optics, tilt, depth = step.full(session, clock, began)
                if state.refit == "defocus":
                    step.rebase(coordinates, optics, tilt, depth)
            else:
                band.enter_context(_fit_band(session))
                objective, coordinates, evaluations, stop, optics, tilt, depth = step.refit(session, clock, began)
                kept = step.untrusted(coordinates, optics, self.aberrations[-1] if self.aberrations else None)
                if kept:
                    coordinates = np.array(step.reference, dtype=float)
                    coordinates[VARIED] = step.start
                    optics, tilt, depth = public_params(objective, coordinates, 5)
                    stop = f"kept the last frame's optics: {kept}"
                    print(f"{name}: {stop}", flush=True)
            band.close()                            # the reconstruction has the device without the band spectrum
            chosen, reconstructed, sampling, seconds = step.run(session, optics, tilt, depth, state.factor,
                                                                        state.strengths, data)
            clock.update(seconds)
            began = time.perf_counter()
            phase, images = self._store(index, reconstructed)
            shift, score = step.place(index, reconstructed, sampling,
                                      None if saved is None or index == 0 else (tuple(saved["shift_px"]), saved["confidence"]))
            window = slice(None) if self.max_frames is None else slice(-self.max_frames, None)
            shifts = np.vstack([self.shifts_A, np.array(shift) * np.array(sampling)])[window]
            placed = (*self.placed, score >= CONFIDENCE)[window]
            if self.max_frames is not None:
                stacks = {"phase_of_mean": phase, **images}
                shifts_px = (*state.shifts_px, tuple(shift))[window]
                previous_canvases = step.canvases or {}
                step.canvases = {key: _window_canvas(stack, np.array(shifts_px), placed,
                                                    start_index=index + 1 - len(phase),
                                                    previous=previous_canvases.get(key))
                                 for key, stack in stacks.items()}
            cp.cuda.Device().synchronize()
            clock["align_s"] = time.perf_counter() - began
            clock["display_s"] = clock["total_s"] = 0.0
            # The series lock keeps report/show reads out until these fields and the count agree.
            (self.phase, self.images, self.object_sampling_A, self.frames, self.sources, self.shifts_A, self.confidence,
             self.placed, self.combined, self.cover, self.aberrations, self.refits, self.fits, self.timings) = (
                phase, images, tuple(float(value) for value in sampling), (*self.frames, name)[window],
                (*self.sources, source)[window], shifts, (*self.confidence, float(score))[window], placed,
                {key: _combined(step.canvases[key]) for key in images}, step.canvases["phase_of_mean"].cover,
                (*self.aberrations, dict(optics))[window],
                (*self.refits, {"evaluations": evaluations, "stop": stop, "resumed": saved is not None})[window],
                (*self.fits, chosen)[window], (*self.timings, clock)[window])
            self._latest_annular_counts = reconstructed.get("annular_counts")
            optics_at_go = (getattr(source, "metadata", None) or {}).get("optics") or {}
            self.timeline = (*self.timeline, {
                "scan": name, "started_utc": (getattr(source, "metadata", None) or {}).get("received_utc"),
                "shift_A": [float(value) for value in shifts[-1]], "placed": bool(placed[-1]),
                "piezo_nm": optics_at_go.get("piezo_nm"), "scan_rotation_deg": optics_at_go.get("scan_rotation_deg")})
            state.count = index + 1
            if self.max_frames is not None:
                state.step, state.stacks, state.shifts_px = step, stacks, shifts_px
                state.flagged.append(flagged)
            began = time.perf_counter()
            state.panel.update(name, images[methods[0]][-1], step.canvases[methods[0]], self.shifts_A, sampling,
                               sum(self.placed), final=final, frame_indices=self.frame_indices)
            self._redraw()
            clock["display_s"] = time.perf_counter() - began
            clock["total_s"] = sum(clock.values())
            if state.records is not None and saved is None:
                # Frame 0 has no pair to score (its confidence is infinite); strict JSON has no Infinity.
                record = json_value({
                    "schema": RECORD_SCHEMA, "identity": identity, "frame": name, "aberrations": optics,
                    "sample_tilt_mrad": tilt, "depth_spread_nm": depth, "coordinates": coordinates,
                    "evaluations": evaluations, "stop": stop, "shift_px": shift,
                    "shift_A": np.array(shift) * np.array(sampling), "confidence": None if index == 0 else score,
                    "object_sampling_A": sampling, "timings": clock,
                })
                _write_atomically(state.records / f"{name}.json", "w",
                                  lambda handle: json.dump(record, handle, indent=1, allow_nan=False), encoding="utf-8")
            if state.records is not None:
                state.previous = hashlib.sha256(json.dumps(saved or record, sort_keys=True, allow_nan=False).encode()).hexdigest()
            if state.refit == "defocus":
                step.advance(coordinates)
            step.latest = np.asarray(coordinates, dtype=float)
        finally:
            # Close the frame's workspace even if reconstruction, registration or a view fails.
            # Resident counts belong to the caller; only file inputs were opened by this step.
            try:
                if session is not None:
                    if band is not None:
                        band.close()
                    session.close()
            finally:
                if not resident and data is not None:
                    data.close()
                data = session = objective = reconstructed = band = None
                pool = getattr(cp, "get_default_memory_pool", None)
                if pool is not None:
                    pool().free_all_blocks()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

    def _store(self, index, reconstructed):
        """Write frame ``index``'s images into one stack per image, filled in place (stacking a list at the end
        held every frame twice), and return the direct ptychography stack and the images through this frame; a series of
        unknown length doubles its stacks when full."""
        state = self._state
        if self.max_frames is not None:
            count = min(index + 1, self.max_frames)
            stacks = {}
            for key in ("phase_of_mean", *[key for key in _keys(self.methods) if key != "phase_of_mean"]):
                stack = cp.empty((count, *reconstructed[key].shape), dtype=cp.float32)
                if count > 1:
                    stack[:-1] = state.stacks[key][-(count - 1):]
                stack[-1] = reconstructed[key]
                stacks[key] = stack
            return stacks["phase_of_mean"], {key: stacks[key] for key in _keys(self.methods)}
        if state.stacks is None:
            phase = cp.empty((max(state.capacity, 1), *reconstructed["phase_of_mean"].shape), dtype=cp.float32)
            state.stacks = {"phase_of_mean": phase, **{key: cp.empty_like(phase) for key in _keys(self.methods) if key != "phase_of_mean"}}
        elif index == len(state.stacks["phase_of_mean"]):
            grown = {}
            for key, stack in state.stacks.items():
                grown[key] = cp.empty((2 * len(stack), *stack.shape[1:]), dtype=stack.dtype)
                grown[key][:index] = stack
            state.stacks = grown
        for key, stack in state.stacks.items():
            stack[index] = reconstructed[key]
        phase = state.stacks["phase_of_mean"][:index + 1]
        return phase, {key: phase if key == "phase_of_mean" else state.stacks[key][:index + 1] for key in _keys(self.methods)}

    def _announce_flagged(self):
        counts = ({outcome: len(names) for outcome, names in self._state.flagged.items()}
                  if self.max_frames is None else Counter(value for value in self._state.flagged if value is not None))
        for outcome, count in counts.items():
            print(f"Series: {count} of {len(self.frames)} frames, {outcome}.")


    @_locked
    def align(self):
        """The final pass: every pair of frames up to three apart by its own lattice-safe search,
        solved by least squares, which outvotes a pair that took a wrong
        lattice image where the live pass, one frame against the last, cannot. Measured on the direct ptychography
        phase; replaces shifts_A (specimen displacement against frame 0, Å), places every frame and
        rebuilds each combined image with it; returns the Drift with its pairs, closure and σ. Frames
        go to drift by index, so Drift.plot draws a numeric frame axis."""
        if self.max_frames is not None:
            raise RuntimeError(f"align() needs complete history; this series retains max_frames={self.max_frames}. "
                               "Build a new series from saved scans with max_frames=None for post-hoc alignment.")
        from quantem.gpu.direct_ptycho._register import drift

        found = drift(torch.from_dlpack(self.phase), list(range(len(self.frames))), sampling_A=self.object_sampling_A)
        self._freeze()
        self.shifts_A, self.sigma_A, self.placed = found.displacement_A, found.sigma_A, (True,) * len(self.frames)
        for key in self.images:
            self.combined[key], self.cover = self._combine(key)
        return found

    @_locked
    def run(self, method, **strengths):
        """Reconstruct ``method`` again on every frame after the series, at its refitted optics.

        For trying other strengths without refitting or registering: each source is read again (a resident
        scan is used in place, so it must still be held, not released) with
        the series' calibration and upsample, ``method`` runs at ``fits[k]`` with ``strengths`` (they
        apply to the regularized methods only), and the result is placed at ``shifts_A`` (the live
        shifts, or align()'s after align). Replaces
        ``images`` and ``combined`` for the method (and ``"amplitude"`` for ``"complex"``) and returns
        those combined images by name."""
        session = self.session
        model = self._state.step.neural_model if self._state is not None else None
        if method == "neural" and model is None:
            raise ValueError("Start a series with neural_model=DirectPtycho.load_neural_phase(checkpoint) to reconstruct neural phase.")
        if method == "neural":
            _check_neural_strengths(strengths)
        self._freeze()
        stacks = {}
        with cp.cuda.Device(int(session["device"].split(":")[1])):
            for index, (source, chosen) in enumerate(zip(self.sources, self.fits, strict=True)):
                resident = not isinstance(source, Path)
                data = frame = reconstructed = None
                try:
                    data = source if resident else io.load(source, device=session["device"], verbose=False)
                    frame = session["kind"](data, **session["settings"])
                    method_name = "phase" if method == "neural" else method
                    reconstructed, sampling, _ = _run(frame, chosen, (method_name,), session["upsample"], strengths)
                    if method == "neural":
                        guide = annular_counts(frame, data, model.annulus_mrad)
                        prepared = frame._prepared_direct[1]["phase"]
                        image = model._apply(prepared, reconstructed["phase"], sampling, guide)
                        reconstructed["neural"] = cp.from_dlpack(image)
                    for key, image in reconstructed.items():
                        if index == 0:
                            stacks[key] = cp.empty((len(self.frames), *image.shape), dtype=cp.float32)
                        stacks[key][index] = image
                finally:
                    try:
                        if frame is not None:
                            frame.close()
                    finally:
                        if not resident and data is not None:
                            data.close()
                        data = frame = reconstructed = None
                        pool = getattr(cp, "get_default_memory_pool", None)
                        if pool is not None:
                            pool().free_all_blocks()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
            self.images.update(stacks)
            # phase is the direct ptychography stack registration and align read; it stays the array images["phase_of_mean"] is
            self.phase = stacks.get("phase_of_mean", self.phase)
            if method not in self.methods:
                self.methods = (*self.methods, method)
            for key in stacks:
                self.combined[key], self.cover = self._combine(key)
                session.setdefault("regularization", {})[key] = _regularization(key, strengths)
        return {key: self.combined[key] for key in stacks}

    @_locked
    def _view(self, keys):
        """The interactive view's panels: the latest scan's first image, labelled with its acquisition and fitted
        defocus and astigmatism, then each combined image; Show2D takes finite pixels only, so pixels no frame
        reaches hold the median of the covered pixels, a flat field."""
        covered = self.cover > 0
        has_coverage = bool(covered.any())
        latest, optics = self.frames[-1], self.aberrations[-1]
        reference = reference_phase_limits(self.reference) or _symmetric(self.images[keys[0]][-1])
        limits = [reference, *(_limits(self.combined[key], covered) if key == "amplitude" else reference
                               for key in keys)]
        images = [host_array(self.images[keys[0]][-1]), *(host_array(
            cp.where(covered, self.combined[key], cp.median(self.combined[key][covered])) if has_coverage
            else cp.full_like(self.combined[key], sum(limits[index + 1]) / 2)) for index, key in enumerate(keys))]
        shift = self.shifts_A[-1]
        confidence = "reference" if self.frame_indices[-1] == 0 else f"confidence {self.confidence[-1]:.3f}"
        placement = "accepted, combined" if self.placed[-1] else "rejected, not combined"
        policies = self.session.get("regularization", {})
        latest_damping = _damping_caption(policies.get(keys[0], {}))
        labels = [f"{latest}: C10 {optics['C10_nm']:.2f} nm, C12 {optics['C12_nm']:.2f} nm, "
                  f"phi12 {optics['phi12_deg']:.1f} deg\n"
                  f"shift row {shift[0]:.2f}, col {shift[1]:.2f} Å from scan 0; {placement}; {confidence}"
                  + (f"\n{latest_damping}" if latest_damping else ""),
                  *(f"{_NAMES[key]}, {'combined' if has_coverage else 'no accepted scans'}"
                    + ("\n" + _damping_caption(policies[key]) if policies.get(key) else "") for key in keys)]
        title = f"{len(self.frames)} scans, {sum(self.placed)} combined"
        if self.max_frames is not None:
            title = f"scans {self.frame_indices[0]}–{self.frame_indices[-1]} of {self.total_frames}; " + title
        return images, labels, title, limits

    def _redraw(self):
        """Refresh every open interactive view with the scan just added."""
        alive = []
        for ref, keys in self._state.views:
            view = ref()
            if view is None:
                continue
            alive.append((ref, keys))
            images, labels, title, limits = self._view(keys)
            view.set_image(images, labels=labels)
            view.title = title
            if view in self._state.blank:
                # Opened before the first scan: its scale and contrast are known only now.
                self._state.blank.discard(view)
                view.pixel_size, view.pixel_unit = float(self.object_sampling_A[1]), "Å"
                view.vmins, view.vmaxs = [low for low, _ in limits], [high for _, high in limits]
        self._state.views = alive

    def _freeze(self):
        """align and reconstruct replace stacks and shifts that adding a frame extends; no frame is added after."""
        if self._state is not None:
            self._state.frozen = True

    def _combine(self, key):
        """images[key] in register and its cover: frame 0 at the origin, every placed frame at its
        shift (shifts_A over the sampling, px), the frames reaching each pixel averaged."""
        stack = self.images[key]
        if self.max_frames is not None:
            canvas = _window_canvas(stack, np.array(self._state.shifts_px), self.placed,
                                    start_index=self.frame_indices[0])
            return _combined(canvas), canvas.cover
        canvas = _start(stack[0])
        for image, shift, placed in zip(stack[1:], self.shifts_A[1:], self.placed[1:]):
            if placed:
                _add(canvas, image, tuple(shift / np.array(self.object_sampling_A)))
        return _combined(canvas), canvas.cover

    @_locked
    def report(self, *, to_dict: bool = False):
        """One row per frame: fitted C10, C12, phi12, refit evaluations, whether the frame came from
        its saved record (its evaluations are then the original refit's), the shift against frame 0,
        the live pass's pair confidence (below CONFIDENCE: measured, not added), and seconds per stage
        and per method. Before align, Near threshold marks a confidence within 10% above CONFIDENCE
        (placed, worth a look); after align the shifts are the pairwise solve's, so its σ per frame
        replaces that flag and the live confidence stays only as a record of the live pass.

        The table displays numbered scans as labels such as ``7`` or ``8_rot90``.
        Keep the original labels if shortening them would create duplicate index entries.
        Use ``to_dict=True`` for the original acquisition IDs.
        """
        rows = {}
        piezo = any(entry.get("piezo_nm") is not None for entry in self.timeline)
        if self.max_frames is not None:             # frames that left the window: what was kept of them
            for index, entry in enumerate(self.timeline[:self.total_frames - len(self.frames)]):
                rows[index] = {"Frame": entry["scan"], "Shift row (Å)": entry["shift_A"][0],
                               "Shift col (Å)": entry["shift_A"][1], "Placed": entry["placed"],
                               **_piezo_columns(entry, piezo)}
        sigma = [None] * len(self.frames) if self.sigma_A is None else self.sigma_A
        values = zip(self.frames, self.aberrations, self.refits, self.timings, self.shifts_A,
                     self.confidence, sigma, strict=True)
        for index, (frame, optics, refit, clock, shift, score, spread) in enumerate(
                values, start=self.total_frames - len(self.frames)):
            methods = {f"{_METHODS[name]} (s)": clock[f"{name}_s"] for name in _METHODS if f"{name}_s" in clock}
            placement = ({"Near threshold": bool(CONFIDENCE <= score < 1.1 * CONFIDENCE)} if spread is None
                         else {"σ row (Å)": spread[0], "σ col (Å)": spread[1]})
            rows[frame if self.max_frames is None else index] = {
                **({"Frame": frame} if self.max_frames is not None else {}),
                "C10 (nm)": optics["C10_nm"], "C12 (nm)": optics["C12_nm"], "phi12 (deg)": optics["phi12_deg"],
                "Refit evaluations": refit["evaluations"], "Resumed": refit["resumed"],
                "Shift row (Å)": shift[0], "Shift col (Å)": shift[1],
                **({"Placed": bool(self.placed[index - (self.total_frames - len(self.frames))])}
                   if self.max_frames is not None else {}),
                **_piezo_columns(self.timeline[index] if index < len(self.timeline) else {}, piezo),
                "Live confidence": score, **placement,
                "Load (s)": clock["load_s"], "Setup (s)": clock["setup_s"], "Refit (s)": clock["refit_s"],
                **methods, **({"Annular detector (s)": clock["annular_s"]} if "annular_s" in clock else {}),
                "Align (s)": clock["align_s"], "Display (s)": clock["display_s"], "Total (s)": clock["total_s"],
            }
        if to_dict:
            return rows

        import pandas as pd

        table = pd.DataFrame.from_dict(rows, orient="index")
        if self.max_frames is None:
            labels = [_scan_label(frame) for frame in table.index]
            counts = Counter(labels)
            table.index = [
                label if counts[label] == 1 else frame
                for frame, label in zip(table.index, labels, strict=True)
            ]
            return table.rename_axis("Frame")
        if "Frame" in table:
            table["Frame"] = table["Frame"].map(_scan_label)
        return table.rename_axis("Frame index")

    @_locked
    def show(self, method=None, *, interactive: bool = False, size="medium", cmap: str = "gray"):
        """The combined image of each requested method (or of ``method``), with the drift.

        Phase images share the reference phase contrast; the amplitude gets its own, the 1st and 99th
        percentiles of its covered pixels. Pixels no frame reaches are no data: masked in a neutral
        blue-gray in the static figure; Show2D takes finite pixels only, so there they hold the
        median of the covered pixels, a flat field. Static: images wrap after two columns, with scale bars and
        colour bars over a strip of the displacement against frame 0 (row, column, Å) with C10 and
        C12 (nm) on a second axis. Interactive returns a Show2D of the latest scan (labelled with its
        acquisition and fitted C10, C12, phi12) and the combined images at full resolution, redrawn with
        every scan ``add`` brings; ``size`` is a preset name or a panel width in pixels for either.
        """
        keys = ((list(self.combined) or _keys(self.methods)) if method is None
                else [method, *(["amplitude"] if method == "complex" else [])])
        if method is None and "phase" in keys and "neural" in keys:
            keys.remove("neural")
            keys.insert(keys.index("phase") + 1, "neural")
        if interactive:
            from quantem.widget import Show2D

            width = {"size": size} if isinstance(size, str) else {"panel_width_px": size}
            if not self.frames:
                if self._state is None:
                    raise ValueError("This series has no scans to show.")
                # A series started empty, its scans still to come: a blank view the first add fills in.
                blank = np.zeros((2, 2), dtype=np.float32)
                view = Show2D([blank] * (1 + len(keys)), labels=["waiting for the first scan"] * (1 + len(keys)),
                              title="0 scans", cmap=cmap, link_contrast=False, columns=min(2, 1 + len(keys)),
                              display_bin=1, verbose=False, **width)
                self._state.views.append((weakref.ref(view), keys))
                self._state.blank.add(view)
                return view
            images, labels, title, limits = self._view(keys)
            view = Show2D(images, labels=labels, title=title, cmap=cmap, sampling=self.object_sampling_A[1], units="Å",
                          vmin=[low for low, _ in limits], vmax=[high for _, high in limits], link_contrast=False,
                          columns=min(2, len(images)), display_bin=1, verbose=False, **width)
            if self._state is not None:
                # A series still growing redraws this view with every added scan.
                self._state.views.append((weakref.ref(view), keys))
            return view
        if not self.frames:
            raise ValueError("This series has no scans yet: show(interactive=True) opens a view the scans fill in.")
        covered = self.cover > 0
        reference = reference_phase_limits(self.reference) or _symmetric(self.images[keys[0]][-1])
        limits = [_limits(self.combined[key], covered) if key == "amplitude" else reference for key in keys]
        import matplotlib.pyplot as plt

        from quantem.gpu.display._layout import panel_figure, panel_inches, resolve_columns

        width = panel_inches(size)
        # The drift strip sits under the image panels, with room for both y axes and the x label.
        has_series = len(self.frames) > 1
        strip = .6 * width
        columns = resolve_columns(len(keys))
        rows = (len(keys) + columns - 1) // columns
        figure, axes = panel_figure(rows, columns, width, width, title_lines=3,
                                    bottom_in=strip + 1.4 if has_series else .2)
        figure_width, figure_height = figure.get_size_inches()
        uncovered = host_array(~covered)
        accepted = sum(self.placed)
        description = f"combined, {accepted} frames" if has_series else ("single scan" if accepted else "no accepted scans")
        for unused in axes.flat[len(keys):]:
            figure.delaxes(unused)
        policies = self.session.get("regularization", {})
        for axis, key, (low, high) in zip(axes.flat, keys, limits):
            caption = _damping_caption(policies.get(key, {}))
            title = f"{_NAMES[key]}\n{description}{'' if key == 'amplitude' else ', rad'}"
            if caption:
                title += f"\n{caption}"
            _panel(figure, axis, host_array(self.combined[key]), title, (low, high), self.object_sampling_A, width, cmap,
                   uncovered=uncovered)
        if not has_series:
            plt.close(figure)
            return figure
        drift = figure.add_axes((.9 / figure_width, .6 / figure_height,
                                 1 - 1.9 / figure_width, strip / figure_height))
        index = self.frame_indices
        drift.plot(index, self.shifts_A[:, 0], "o-", ms=3, color="C0", label="row (Å)")
        drift.plot(index, self.shifts_A[:, 1], "s-", ms=3, color="C1", label="column (Å)")
        held = ("all initial optics, tilt, depth" if self._state is not None and self._state.refit == "none"
                else "orders 2-5, tilt, depth")
        drift.set(xlabel="Frame index", ylabel="Displacement against frame 0 (Å)",
                  title=f"Drift, defocus and astigmatism\nheld: {held}")
        optics = drift.twinx()
        optics.plot(index, [values["C10_nm"] for values in self.aberrations], "^--", ms=3, color="C2", label="C10 (nm)")
        optics.plot(index, [values["C12_nm"] for values in self.aberrations], "v--", ms=3, color="C3", label="C12 (nm)")
        optics.set_ylabel("nm")
        drift.legend(handles=drift.get_lines() + optics.get_lines(), fontsize=8)
        plt.close(figure)
        return figure


# Each method and image as a microscopist names it: report columns, figure titles, viewer labels.
_METHODS = {"neural": "Learned correction", "phase_of_mean": "Phase of the mean", "phase": "Smoothed phase", "complex": "Phase and amplitude"}
_NAMES = {"neural": "Neural phase", "phase_of_mean": "Direct ptycho", "phase": "Direct phase", "complex": "Complex-fit phase",
          "amplitude": "Relative amplitude"}
# Pixels no frame reaches: a colour no gray value takes.
_UNCOVERED = "#b9c7d6"


def _piezo_columns(entry, shown):
    """The piezo (x, y) nm a scan recorded at Go, as two report columns; none when no scan recorded one."""
    if not shown:
        return {}
    position = entry.get("piezo_nm") or (None, None)
    return {"Piezo x (nm)": position[0], "Piezo y (nm)": position[1]}


def _check_neural_strengths(strengths):
    for key, default in (("phase_damp", 0.03), ("smoothness_inv_A", 1.0), ("detector_weighting", "uniform")):
        if strengths.get(key) not in (None, default):
            raise ValueError(f"The frozen neural phase model requires {key}={default!r} for its trained diffraction model.")


def _keys(methods):
    """The images a series keeps: each method's phase, then the complex method's amplitude."""
    return [key for name in methods for key in ((name, "amplitude") if name == "complex" else (name,))]


def _run(session, chosen, methods, upsample, strengths, *, neural=False):
    """Run each method once on one frame at ``chosen``: the images by name (phase in rad, and the
    complex method's amplitude), the object sampling (Å per pixel) and seconds per method. Direct ptychography takes
    no strengths; force rebuilds a regularized method's prepared equations for this frame's counts."""
    images, seconds, sampling = {}, {}, None
    for name in methods:
        began = time.perf_counter()
        options = {} if name == "phase_of_mean" else strengths
        if neural and name == "phase" and "complex" in methods:
            options = {key: value for key, value in options.items() if key != "amplitude_damp"}
        result = session.run(chosen, method=name, upsample=upsample, compute_loss=False, save_calibration=False,
                                     force=True, verbose=False, **options)
        images[name] = cp.asarray(result.phase, dtype=cp.float32)
        if name == "complex":
            images["amplitude"] = cp.asarray(result.amplitude, dtype=cp.float32)
        sampling = sampling or result.object_sampling_A
        cp.cuda.Device().synchronize()
        seconds[f"{name}_s"] = time.perf_counter() - began
    return images, sampling, seconds


def _symmetric(phase) -> tuple[float, float]:
    """Phase limits symmetric about zero that hold every pixel of ``phase``, as ``DirectPtychoResult.phase_limits``."""
    limit = float(abs(phase).max()) or 1.0
    return (-limit, limit)


def _limits(image, covered):
    """Display limits of an amplitude: its 1st and 99th percentiles over the pixels a frame reaches
    (the empty canvas margin is zero and would set the lower limit)."""
    if not bool(covered.any()):
        return 0.0, 1.0
    low, high = cp.percentile(image[covered], (1, 99)).get()
    return float(low), float(high)


class _LivePanel:
    """The series' live view, only in a notebook kernel: the latest frame and the combined image of
    the first requested method and the drift so far in one figure, redrawn at most twice a second (as
    FitDisplay.progress) so drawing stays a small part of each frame's time."""

    def __init__(self, phase_limits, method, *, enabled, damping=""):
        self.damping = damping
        self.phase_limits, self.method, self.display, self.handle, self.last_update = phase_limits, method, None, None, 0.0
        if not enabled:
            return
        from IPython import get_ipython
        from IPython.display import display

        shell = get_ipython()
        if shell is not None and getattr(shell, "kernel", None) is not None:
            self.display = display

    def update(self, frame, phase, canvas, shifts_A, sampling_A, placed, *, final, frame_indices=None):
        if self.display is None or (not final and time.perf_counter() - self.last_update < 0.5):
            return
        import io

        import matplotlib.pyplot as plt
        from IPython.display import Image

        figure = _live_figure(frame, self.method, phase, canvas, shifts_A, sampling_A, placed, self.phase_limits,
                              frame_indices=frame_indices, damping=self.damping)
        # One PNG render: the inline backend's tight bounding box draws the figure twice.
        buffer = io.BytesIO()
        figure.savefig(buffer, format="png")
        plt.close(figure)
        if self.handle is None:
            self.handle = self.display(Image(data=buffer.getvalue()), display_id=True)
        else:
            self.handle.update(Image(data=buffer.getvalue()))
        self.last_update = time.perf_counter()


def _live_figure(frame, method, phase, canvas, shifts_A, sampling_A, placed, phase_limits, size="medium",
                 *, frame_indices=None, damping=""):
    """The latest frame and the combined image of the placed frames under the reference contrast, with
    scale bars, beside each frame's displacement against frame 0 (row and column, Å)."""
    from quantem.gpu.display._layout import panel_figure, panel_inches

    width = panel_inches(size)
    strip = .5 * width
    figure, axes = panel_figure(1, 2, width, width, title_lines=3, bottom_in=strip + 1.25)
    titles = [f"{_NAMES[method]}\n{frame}, rad", f"{_NAMES[method]}\ncombined, {placed} of {len(shifts_A)} frames, rad"]
    if damping:
        titles = [f"{title}\n{damping}" for title in titles]
    if canvas is None:
        # A live run's first frame, shown while its rows arrive: nothing is combined yet.
        _panel(figure, axes[0, 0], host_array(phase), titles[0], phase_limits, sampling_A, width, "gray")
        axes[0, 1].set_axis_off()
        axes[0, 1].set_title("combined image\nafter the first frame", fontsize=min(14, max(8, width * 2.2)))
    else:
        images, uncovered = (host_array(phase), host_array(_combined(canvas))), (None, host_array(canvas.cover == 0))
        for axis, image, title, empty in zip(axes[0, :2], images, titles, uncovered):
            _panel(figure, axis, image, title, phase_limits, sampling_A, width, "gray", uncovered=empty)
    fw, fh = figure.get_size_inches()
    trace = figure.add_axes((.8 / fw, .5 / fh, 1 - 1.6 / fw, strip / fh))
    indices = np.arange(len(shifts_A)) if frame_indices is None else frame_indices
    trace.plot(indices, shifts_A[:, 0], "o-", ms=3, label="row")
    trace.plot(indices, shifts_A[:, 1], "s-", ms=3, label="column")
    trace.set(xlabel="Frame index", title="Displacement against\nframe 0 (Å)")
    trace.legend(fontsize=8, frameon=False)
    return figure


def _panel(figure, axis, image, title, limits, sampling_A, width, cmap, *, uncovered=None):
    """One image with its colour bar and scale bar, pixels in uncovered (no frame reaches them) masked
    in _UNCOVERED. Plain imshow at full resolution: show_2d builds a float64 RGBA copy of each image
    first, 3.5 s for two of these, longer than a frame."""
    import matplotlib.pyplot as plt
    from quantem.gpu.display._compat import add_scalebar_to_ax

    from quantem.gpu.display._layout import scalebar

    # Antialias on the values, not on colours: Matplotlib's automatic choice smooths the RGBA image
    # when it shrinks this much, 3 to 4 s a figure in a notebook against 0.2 s.
    image = image if uncovered is None else np.ma.masked_array(image, uncovered)
    if limits is None:                              # a fit loaded from a calibration: this image's own contrast
        limits = _symmetric(image)
    shown = axis.imshow(image, cmap=plt.get_cmap(cmap).with_extremes(bad=_UNCOVERED), vmin=limits[0], vmax=limits[1],
                        interpolation_stage="data")
    figure.colorbar(shown, ax=axis, fraction=.046, pad=.02)
    bar = scalebar(sampling_A[1], "Å", image.shape[0], width)
    add_scalebar_to_ax(axis, image.shape[1], bar["sampling"], None, "Å", bar["width_px"], 0.5, "white",
                       "lower right", bar["fontsize"])
    axis.set(xticks=[], yticks=[])
    axis.set_title(title, fontsize=min(14, max(8, width * 2.2)))


def _combined(canvas):
    """The frames in register averaged where they reach: total over cover, zero where none does."""
    return (canvas.total / cp.maximum(canvas.cover, 1)).astype(cp.float32)


def _window_canvas(stack, shifts_px, placed, *, start_index=0, previous=None):
    """Combine only accepted retained images, in their original global drift coordinates.

    When ``previous`` is supplied, cached per-frame ``(whole, piece)`` entries are reused so
    only newly entered frames run a Fourier shift and only added/evicted frames update the canvas.
    """
    accepted = np.flatnonzero(placed)
    rows, cols = stack.shape[1:]
    if not len(accepted):
        return SimpleNamespace(total=cp.zeros((rows, cols), dtype=cp.float64),
                               cover=cp.zeros((rows, cols), dtype=cp.float32), origin=(0, 0), last=None, entries={})
    prev_entries = getattr(previous, "entries", None) or {}
    entries = {}
    for local_i in accepted:
        local_idx = int(local_i)
        abs_idx = int(start_index + local_idx)
        cached = prev_entries.get(abs_idx)
        if cached is not None and cached[1].shape == (rows, cols):
            entries[abs_idx] = cached
        elif abs_idx == 0:
            # Frame zero is unshifted in the original series, without a Fourier round trip.
            entries[abs_idx] = ((0, 0), cp.asarray(stack[local_idx], dtype=cp.float64))
        else:
            position = _positioned(stack[local_idx], shifts_px[local_idx])
            entries[abs_idx] = (position.whole, position.piece)
    min_r = min(-whole[0] for whole, _ in entries.values())
    min_c = min(-whole[1] for whole, _ in entries.values())
    max_r = max(-whole[0] for whole, _ in entries.values()) + rows
    max_c = max(-whole[1] for whole, _ in entries.values()) + cols
    origin = (-min_r, -min_c)
    shape = (max_r - min_r, max_c - min_c)
    evicted = [k for k in prev_entries if k not in entries]
    added = [k for k in entries if k not in prev_entries]
    if previous is not None and prev_entries and len(evicted) + len(added) < len(entries):
        prev_total = previous.total.copy()
        prev_cover = previous.cover.copy()
        prev_origin = previous.origin
        for k in evicted:
            whole, piece = prev_entries[k]
            top, left = prev_origin[0] - whole[0], prev_origin[1] - whole[1]
            prev_total[top:top + rows, left:left + cols] -= piece
            prev_cover[top:top + rows, left:left + cols] -= 1
        dr, dc = origin[0] - prev_origin[0], origin[1] - prev_origin[1]
        if prev_total.shape == shape and dr == 0 and dc == 0:
            total, cover = prev_total, prev_cover
        else:
            total = cp.zeros(shape, dtype=cp.float64)
            cover = cp.zeros(shape, dtype=cp.float32)
            pr0, pr1 = max(0, -dr), min(prev_total.shape[0], shape[0] - dr)
            pc0, pc1 = max(0, -dc), min(prev_total.shape[1], shape[1] - dc)
            if pr1 > pr0 and pc1 > pc0:
                total[pr0 + dr:pr1 + dr, pc0 + dc:pc1 + dc] = prev_total[pr0:pr1, pc0:pc1]
                cover[pr0 + dr:pr1 + dr, pc0 + dc:pc1 + dc] = prev_cover[pr0:pr1, pc0:pc1]
        for k in added:
            whole, piece = entries[k]
            top, left = origin[0] - whole[0], origin[1] - whole[1]
            total[top:top + rows, left:left + cols] += piece
            cover[top:top + rows, left:left + cols] += 1
        if evicted:
            total = cp.where(cover > 0, total, 0.0)
    else:
        total = cp.zeros(shape, dtype=cp.float64)
        cover = cp.zeros(shape, dtype=cp.float32)
        for whole, piece in entries.values():
            top, left = origin[0] - whole[0], origin[1] - whole[1]
            total[top:top + rows, left:left + cols] += piece
            cover[top:top + rows, left:left + cols] += 1
    return SimpleNamespace(total=total, cover=cover, origin=origin, last=None, entries=entries)


def _recorded(path, identity):
    """A frame's saved record when it was made from this very frame and fit, else None.

    It must carry RECORD_SCHEMA and an identity equal to this call's: the frame's position in the
    series, the SHA-256 of the previous frame's record, the frame's acquisition_identity (its file
    name, size and the SHA-256 of its first MiB and of each linked data file, and how flagged pixels
    were held), the reference fit's coordinates,
    bounds and saved signature, the calibration and upsample, and the direct ptychography source hash. The record
    then holds the exact float64 optics and shift the uninterrupted run would find again. A file cut
    short (a crash while it was copied, a full disk) is no record: the frame is computed again."""
    if not path.is_file():
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    if saved.get("schema") != RECORD_SCHEMA or saved.get("identity") != json.loads(json.dumps(json_value(identity))):
        return None
    return saved


def _refit(objective, reference, start, bounds):
    """The exact-gradient refinement over (C10, C12 components) with the other 25 coordinates held at ``reference``."""
    z = np.array(reference, dtype=float)
    z[VARIED] = np.clip(start, bounds[:, 0], bounds[:, 1])
    box = np.column_stack([z, z])
    box[VARIED] = bounds
    record = _refine_with_gradients(objective, z, box, float(objective.values(z, 1)[0]), EVALUATION_CAP)
    return np.asarray(record["coordinates"]), record["objectives"], record["stop"]


def _lattice(phase, sampling_A, band_A=(50.0, 0.67)):
    """What the live registration balances, from the first frame alone: each lattice's Bragg spots
    (spots) and every other spot to cut from the aperiodic part (peaks: moiré and its harmonics), in
    Å⁻¹, so the bands can be drawn on any crop (bands); drift finds them on the series' mean power
    spectrum, which a series does not have yet."""
    power = torch.fft.fft2(prepared(torch.from_dlpack(phase).float())).abs().square()
    return SimpleNamespace(layers=spots(power, sampling_A), notch=peaks(power, sampling_A, band_A), band_A=band_A)


def _start(phase):
    """The sum of the frames in register, begun with frame 0: total and cover (how many frames reach
    each pixel) on a canvas whose pixel origin is frame 0's top-left corner, grown as the drift
    carries later frames past it; last is the frame added last, moved into register (its whole-pixel
    shift whole, its sub-pixel-shifted copy piece), the reference the next frame is registered to."""
    return SimpleNamespace(total=cp.asarray(phase, dtype=cp.float64), cover=cp.ones(phase.shape, dtype=cp.float32),
                           origin=(0, 0), last=SimpleNamespace(whole=(0, 0), piece=cp.asarray(phase, dtype=cp.float64)))


def _guess(placed, index):
    """Where frame index should sit, px: the last two placed frames' (index, shift_px) extrapolated
    at their velocity, so the residual the registration finds is the drift's change of speed (about
    1 Å a frame on the measured series), not its speed (up to 5 Å a frame)."""
    if len(placed) < 2:
        return placed[-1][1]
    (before, earlier), (after, later) = placed[-2], placed[-1]
    return tuple(late + (late - early) * (index - after) / (after - before) for early, late in zip(earlier, later))


def _place(canvas, phase, lattice, sampling_A, reach_A, guess_px, *, accumulate=True):
    """Register one frame against the frame added last and, when confident, add it in register.

    The frame is expected at n = round(guess_px) px from frame 0 and the last one sits at m. Both are
    cut to the rectangle they share there, so each crop holds content everywhere as the Hann-tapered
    correlation assumes, and the residual d - n between the crops is small, well inside reach_A where
    the whole drift (107 Å over the measured series' 40 frames) would not be. register_spectra with the first
    frame's bands gives it with moving(r) = reference(r - residual), so the frame's shift against
    frame 0 is d = n + residual, px. The reference is the last frame, not the sum of every earlier
    one: on the measured series the specimen changes along the series, and even with every earlier frame placed at
    the pairwise drift the full sum took a wrong lattice image for frames 28 to 34, where the last
    frame alone agrees with the pairwise drift to 0.02 Å. The confidence is drift's pair confidence:
    the lesser of the fine parts' lead over the next lattice image and the coarse part's lead over its
    next region. A frame below CONFIDENCE is measured but not added: a wrong lattice image would smear
    the sum by 3.2 Å, and the next frame is registered to the last confident one."""
    rows, cols = phase.shape
    whole = tuple(round(value) for value in guess_px)
    last = canvas.last.whole
    # Frame 0's pixel r holds what this frame shows at r + n and the last frame's piece at r + m.
    first_row, first_col = max(-whole[0], -last[0]), max(-whole[1], -last[1])
    end_row, end_col = min(-whole[0], -last[0]) + rows, min(-whole[1], -last[1]) + cols
    if end_row - first_row < 2 or end_col - first_col < 2:
        raise RuntimeError(
            f"No usable overlap with the last confidently placed scan: predicted shift {tuple(guess_px)} px, "
            f"anchor {last} px, image shape {phase.shape}. Stop acquisition and inspect drift; "
            "reduce the interval between scans or begin a new series on the current field."
        )
    reference = canvas.last.piece[first_row + last[0]:end_row + last[0], first_col + last[1]:end_col + last[1]]
    moving = phase[first_row + whole[0]:end_row + whole[0], first_col + whole[1]:end_col + whole[1]]
    spectra = [torch.fft.fft2(prepared(torch.from_dlpack(cp.ascontiguousarray(image)).float())) for image in (reference, moving)]
    masks = bands(spectra[0].abs(), sampling_A, lattice.layers, lattice.band_A, notch=lattice.notch)
    found = register_spectra(spectra[0], spectra[1], masks, sampling_A, reach_A)
    shift = tuple(step + value for step, value in zip(whole, found.shift_px))
    confidence = min(found.margin, found.parts["coarse"] - found.best["coarse_second"])
    if confidence >= CONFIDENCE:
        if accumulate:
            _add(canvas, phase, shift)
        else:
            canvas.last = _positioned(phase, shift)
    return shift, confidence


def _positioned(phase, shift_px):
    """The last-confident image and integer placement, independent of combined history."""
    whole = tuple(round(value) for value in shift_px)
    piece = shifted(phase, [whole[0] - shift_px[0], whole[1] - shift_px[1]])
    return SimpleNamespace(whole=whole, piece=piece)


def _add(canvas, phase, shift_px):
    """Add one frame to the sum in register: with d = n + f (n whole pixels, |f| <= 1/2), the frame
    seen at r shows frame 0's specimen at r - d, so its Fourier-shifted copy phase(r + f) (shifted,
    exact for a derived phase image) joins the canvas with its corner at origin - n, whole pixels."""
    whole = tuple(round(value) for value in shift_px)
    top, left = _grow(canvas, whole, phase.shape)
    rows, cols = phase.shape
    piece = shifted(phase, [whole[0] - shift_px[0], whole[1] - shift_px[1]])
    canvas.total[top:top + rows, left:left + cols] += piece
    canvas.cover[top:top + rows, left:left + cols] += 1
    canvas.last = SimpleNamespace(whole=whole, piece=piece)


def _grow(canvas, whole, shape):
    """Pad the canvas with empty pixels until it holds a frame moved by whole pixels; return that
    frame's top-left corner on it."""
    top, left = canvas.origin[0] - whole[0], canvas.origin[1] - whole[1]
    before = (max(0, -top), max(0, -left))
    after = (max(0, top + shape[0] - canvas.total.shape[0]), max(0, left + shape[1] - canvas.total.shape[1]))
    if any(before) or any(after):
        width = ((before[0], after[0]), (before[1], after[1]))
        canvas.total, canvas.cover = cp.pad(canvas.total, width), cp.pad(canvas.cover, width)
        canvas.origin = (canvas.origin[0] + before[0], canvas.origin[1] + before[1])
    return top + before[0], left + before[1]
