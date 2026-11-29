"""Portable reviewed waves for display without the original scan or accelerator."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np

from quantem.gpu.direct_ptycho.results import DirectPtychoResult, host_array

_ARCHIVE_FORMAT = "quantem.gpu.direct_ptycho.review/1"
_TUPLE_FIELDS = (
    "sample_tilt_mrad",
    "object_sampling_A",
    "phase_clim",
    "real_probe_sampling_A",
    "fourier_probe_sampling_mrad",
)


def _to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy scalars, arrays, and tuples to plain JSON values."""
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, tuple):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, list):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _to_jsonable(val) for key, val in value.items()}
    return value


def _as_optional_tuple(value: Any) -> tuple | None:
    if value is None:
        return None
    return tuple(value)


class SavedDirectPtychoResult(DirectPtychoResult):
    """Reviewed reconstruction with its measured sampling and stored model probe."""

    @property
    def phase_limits(self) -> tuple[float, float]:
        """Use the live phase viewer's 1–99% contrast for a reviewed wave."""
        if self.phase_clim is not None:
            return tuple(self.phase_clim)
        low, high = np.nanpercentile(self.phase, [1, 99])
        if low == high:
            return float(low) - 0.5, float(high) + 0.5
        return float(low), float(high)

    def probe(self, space="real"):
        if space == "real":
            return self.real_probe
        if space == "fourier":
            return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(self.real_probe), norm="ortho"))
        raise ValueError("Choose probe space 'real' or 'fourier'.")

    @property
    def probe_sampling_A(self):
        return self.real_probe_sampling_A

    @property
    def probe_sampling_mrad(self):
        return self.fourier_probe_sampling_mrad


def save_review(result: DirectPtychoResult, folder: Path) -> None:
    """Archive the reconstruction and portable optics without a live session."""
    object_wave = host_array(result.object_wave)
    real_probe = host_array(result.probe())
    metadata = _to_jsonable({
        "format": _ARCHIVE_FORMAT,
        "backend": result.backend,
        "aberrations": result.aberrations,
        "sample_tilt_mrad": result.sample_tilt_mrad,
        "depth_spread_nm": result.depth_spread_nm,
        "voltage_kV": result.voltage_kV,
        "semiangle_mrad": result.semiangle_mrad,
        "scan_detector_rotation_deg": result.scan_detector_rotation_deg,
        "scan_detector_rotation_flipped": result.scan_detector_rotation_flipped,
        "upsample": result.upsample,
        "object_sampling_A": result.object_sampling_A,
        "reconstruction_method": result.reconstruction_method,
        "reconstruction_options": result.reconstruction_options,
        "amplitude_estimated": result.amplitude_estimated,
        "phase_clim": result.phase_clim,
        "real_probe_sampling_A": result.probe_sampling_A,
        "fourier_probe_sampling_mrad": result.probe_sampling_mrad,
    })
    array_bytes = io.BytesIO()
    np.savez(array_bytes, object_wave=object_wave, real_probe=real_probe)
    with TemporaryDirectory(dir=folder) as temporary:
        path = Path(temporary) / "result.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("metadata.json", json.dumps(metadata, indent=2))
            archive.writestr("arrays.npz", array_bytes.getvalue())
        path.replace(folder / "result.zip")


def _load_zip_review(path: Path) -> SavedDirectPtychoResult:
    """Read a portable zip written by :func:`save_review` (or a legacy AutoSerialize archive)."""
    if not zipfile.is_zipfile(path):
        raise ValueError(f"{path} does not contain a saved direct ptychography result.")
    with zipfile.ZipFile(path, "r") as archive:
        names = set(archive.namelist())
        if "metadata.json" in names and "arrays.npz" in names:
            record = json.loads(archive.read("metadata.json").decode("utf-8"))
            if record.get("format") != _ARCHIVE_FORMAT:
                raise ValueError(f"{path} does not contain a saved direct ptychography result.")
            with np.load(io.BytesIO(archive.read("arrays.npz")), allow_pickle=False) as arrays:
                object_wave = np.array(arrays["object_wave"], copy=True)
                real_probe = np.array(arrays["real_probe"], copy=True)
            result = SavedDirectPtychoResult(
                object_wave=object_wave,
                backend=record.get("backend"),
                aberrations=record.get("aberrations") or {},
                sample_tilt_mrad=_as_optional_tuple(record.get("sample_tilt_mrad")),
                depth_spread_nm=record.get("depth_spread_nm"),
                voltage_kV=record.get("voltage_kV"),
                semiangle_mrad=record.get("semiangle_mrad"),
                scan_detector_rotation_deg=record.get("scan_detector_rotation_deg"),
                scan_detector_rotation_flipped=bool(record.get("scan_detector_rotation_flipped", False)),
                upsample=record.get("upsample", 1),
                object_sampling_A=_as_optional_tuple(record.get("object_sampling_A")),
                reconstruction_method=record.get("reconstruction_method", "phase"),
                reconstruction_options=record.get("reconstruction_options") or {},
                amplitude_estimated=bool(record.get("amplitude_estimated", False)),
                phase_clim=_as_optional_tuple(record.get("phase_clim")),
            )
            result.real_probe = real_probe
            result.real_probe_sampling_A = _as_optional_tuple(record.get("real_probe_sampling_A"))
            result.fourier_probe_sampling_mrad = _as_optional_tuple(record.get("fourier_probe_sampling_mrad"))
            return result
    try:
        from quantem.core.io.serialize import load as _legacy_load
    except ImportError as exc:
        raise ValueError(f"{path} is a legacy AutoSerialize archive and requires quantem.core to load.") from exc
    loaded = _legacy_load(path)
    if isinstance(loaded, SavedDirectPtychoResult):
        return loaded
    raise ValueError(f"{path} does not contain a saved direct ptychography result.")


def load_review(folder: Path) -> SavedDirectPtychoResult:
    """Read the reviewed result, including folders from the earlier NumPy export."""
    path = folder if folder.is_file() else folder / "result.zip"
    if path.is_file():
        return _load_zip_review(path)
    if not (folder / "waves.npz").is_file():
        raise FileNotFoundError(f"No saved reconstruction in {folder}. Save it with ptycho.save(save_dir=...).")
    with (folder / "calibration.json").open() as stream:
        record = json.load(stream)
    with np.load(folder / "waves.npz", allow_pickle=False) as waves:
        result = SavedDirectPtychoResult(
            object_wave=waves["object_wave"], backend=record.get("backend"), aberrations=record["aberrations"],
            voltage_kV=record["voltage_kV"], semiangle_mrad=record["semiangle_mrad"],
            scan_detector_rotation_deg=record["scan_detector_rotation_deg"],
            scan_detector_rotation_flipped=record["scan_detector_rotation_flipped"],
            sample_tilt_mrad=record["sample_tilt_mrad"], depth_spread_nm=record["depth_spread_nm"],
            upsample=record["upsample"], reconstruction_method=record["reconstruction"]["method"],
            reconstruction_options=record["reconstruction"], object_sampling_A=tuple(waves["object_sampling_A"]),
            amplitude_estimated=record["reconstruction"]["method"] == "complex",
        )
        result.real_probe = waves["probe"]
        result.real_probe_sampling_A = tuple(waves["probe_sampling_A"])
        from quantem.gpu.optics.physics import wavelength_A_from_kV

        result.fourier_probe_sampling_mrad = tuple(
            1000 * wavelength_A_from_kV(result.voltage_kV) / (length * step)
            for length, step in zip(result.real_probe.shape, result.real_probe_sampling_A)
        )
        return result
