"""Private FFT shift and lattice-safe band registration helpers for ``direct_ptycho.stream``.

Internal implementation extracted for ``DirectPtychoSeries`` live placement and pairwise alignment.
"""

from dataclasses import dataclass, field
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch


def prepared(images):
    """Each image less its mean, tapered to zero at its edges by a Hann window, so the transform's
    wrap-around adds no edge of its own to the correlation."""
    return (images - images.mean((-2, -1), keepdim=True)) * hann(images)


def spots(power, sampling_A, *, q_range=(0.25, 0.45), contrast=8.0, count=12):
    """The first-order Bragg spots of each lattice in power (rows, cols), grouped into lattices."""
    q_row, q_col = frequencies(power, sampling_A)
    q = torch.sqrt(q_row**2 + q_col**2)
    shifted_log = torch.fft.fftshift(torch.log(power + power.mean() * 1e-6))
    q = torch.fft.fftshift(q)
    found = standing(shifted_log, contrast) & (q > q_range[0]) & (q < q_range[1])
    rows, cols = torch.nonzero(found, as_tuple=True)
    order = torch.argsort(shifted_log[rows, cols], descending=True)
    rows, cols = rows[order], cols[order]
    centre = torch.tensor(power.shape, device=power.device) // 2
    g = torch.stack([(rows - centre[0]) / (power.shape[0] * sampling_A[0]), (cols - centre[1]) / (power.shape[1] * sampling_A[1])], 1).double().cpu().numpy()
    if len(g) == 0:
        return []
    size = np.linalg.norm(g, axis=1)
    g = g[np.abs(size - size[0]) < 0.1 * size[0]][:count]
    if len(g) < 4:
        return []
    angle = np.degrees(np.arctan2(g[:, 0], g[:, 1])) % 60.0
    ordered = np.sort(angle)
    gaps = np.diff(np.concatenate([ordered, ordered[:1] + 60.0]))
    if np.sort(gaps)[-2] < 10.0:
        return [g]
    cuts = np.argsort(gaps)[-2:]
    bounds = sorted(ordered[(cuts + 1) % len(ordered)])
    first = (angle >= bounds[0]) & (angle < bounds[1])
    return [lattice for lattice in (g[first], g[~first]) if len(lattice) >= 4]


def peaks(power, sampling_A, band_A, *, contrast=6.0, q_min=0.05):
    """Every spot of power (rows, cols), unshifted, within the band and past q_min Å⁻¹."""
    q_row, q_col = frequencies(power, sampling_A)
    q = torch.sqrt(q_row**2 + q_col**2)
    found = standing(torch.log(power + power.mean() * 1e-6), contrast) & (q > max(q_min, 1 / band_A[0])) & (q < 1 / band_A[1])
    rows, cols = torch.nonzero(found, as_tuple=True)
    return torch.stack([q_row[rows, 0], q_col[0, cols]], 1).double().cpu().numpy()


def standing(log_power_map, contrast):
    """Where log_power_map is the 7x7 max and stands contrast times above its 31x31 mean."""
    peak = torch.nn.functional.max_pool2d(log_power_map[None, None], 7, 1, 3)[0, 0]
    local = torch.nn.functional.avg_pool2d(log_power_map[None, None], 31, 1, 15, count_include_pad=False)[0, 0]
    return (log_power_map == peak) & (log_power_map - local > np.log(contrast))


def bands(power, sampling_A, layers, band_A, *, notch=(), radius=4.0):
    """One mask per band of the spectrum of power (rows, cols) that registration balances."""
    shape = power.shape
    q_row, q_col = frequencies(power, sampling_A)
    q = torch.sqrt(q_row**2 + q_col**2)
    in_band = (q > 1 / band_A[0]) & (q < 1 / band_A[1])
    reach = radius * max(1 / (shape[0] * sampling_A[0]), 1 / (shape[1] * sampling_A[1]))
    masks, taken = [], torch.zeros(shape, dtype=torch.bool, device=power.device)
    for lattice in layers:
        mask = disks(q_row, q_col, harmonics(lattice), reach, sampling_A)
        masks.append(mask & in_band)
        taken |= mask
    taken |= disks(q_row, q_col, notch, reach, sampling_A)
    masks.append(in_band & ~taken)
    return masks


def disks(q_row, q_col, centres, reach, sampling_A):
    """Where (q_row, q_col) lies within reach Å⁻¹ of any of centres (spots, 2) Å⁻¹."""
    rows, cols = q_row.shape[0], q_col.shape[1]
    mask = torch.zeros((rows, cols), dtype=torch.bool, device=q_row.device)
    if len(centres) == 0:
        return mask
    centres = torch.as_tensor(np.asarray(centres), device=q_row.device).to(q_row.dtype)
    windows = []
    for axis, size in enumerate((rows, cols)):
        step = 1 / (size * sampling_A[axis])
        half = int(np.ceil(reach / step)) + 1
        nearest = torch.round(centres[:, axis].double() / step).long()
        windows.append((nearest[:, None] + torch.arange(-half, half + 1, device=q_row.device)[None, :]) % size)
    row_index, col_index = windows
    inside = (q_row[row_index, 0][:, :, None] - centres[:, 0, None, None]) ** 2 + (q_col[0, col_index][:, None, :] - centres[:, 1, None, None]) ** 2 < reach**2
    mask[row_index[:, :, None].expand_as(inside)[inside], col_index[:, None, :].expand_as(inside)[inside]] = True
    return mask


def harmonics(lattice):
    """Each spot, its negative, and the sums of neighbouring first-order spots (second order)."""
    first = np.concatenate([lattice, -lattice])
    second = [a + b for index, a in enumerate(first) for b in first[index + 1:] if np.linalg.norm(a + b) > 1.2 * np.linalg.norm(a)]
    return list(first) + second


def _registration_plan(shape, masks, sampling_A, reach_A, coarse_A, device, dtype):
    """Precompute pair-invariant masks and frequency grids shared across all pairs in a series."""
    rows = _signed_shifts(shape[0], device)
    cols = _signed_shifts(shape[1], device)
    q_row = _fftfreq_1d(shape[0], float(sampling_A[0]), dtype, device)[:, None]
    q_col = _fftfreq_1d(shape[1], float(sampling_A[1]), dtype, device)[None, :]
    slow = masks[-1] & (q_row**2 + q_col**2 < 1 / coarse_A**2)
    all_masks = torch.stack([slow, *masks])
    masks_stack = all_masks[1:]
    band = masks_stack.any(0)
    within = ((rows[:, None] * sampling_A[0]) ** 2 + (cols[None, :] * sampling_A[1]) ** 2) < reach_A**2
    names = [f"layer {index}" for index in range(len(masks) - 1)] + ["aperiodic"]
    return SimpleNamespace(
        rows=rows,
        cols=cols,
        all_masks=all_masks,
        masks_stack=masks_stack,
        band=band,
        within=within,
        names=names,
    )


def _register_spectra_tensors(reference, moving, masks, sampling_A, reach_A, *, coarse_A=3.0, fine_A=5.0, upsample=100, _plan=None):
    """Run register_spectra entirely on GPU and return ``(plan, scalars_1d_float64)`` without a host sync."""
    cross = moving * reference.conj()
    shape = cross.shape
    plan = _plan or _registration_plan(shape, masks, sampling_A, reach_A, coarse_A, cross.device, cross.real.dtype)
    rows, cols = plan.rows, plan.cols
    n_cols = shape[1]
    distance = lambda centre: ((rows[:, None] - centre[0]) * sampling_A[0]) ** 2 + ((cols[None, :] - centre[1]) * sampling_A[1]) ** 2

    cross_abs = cross.abs()
    all_masks = plan.all_masks
    weights_all = torch.stack([(cross_abs * mask).sum().clamp(min=1e-30) for mask in all_masks])
    all_maps = torch.fft.ifft2(cross * all_masks).real * (shape[0] * shape[1]) / weights_all[:, None, None]
    coarse_map = all_maps[0]
    maps = all_maps[1:]
    within = plan.within

    coarse_index = torch.argmax(masked(coarse_map, within))
    coarse_r = torch.take(rows, torch.div(coarse_index, n_cols, rounding_mode="floor"))
    coarse_c = torch.take(cols, coarse_index % n_cols)
    far = within & (distance((coarse_r, coarse_c)) > (2 * fine_A) ** 2)
    coarse_second_t = masked(coarse_map, far).max()

    total = maps[0]
    for index in range(1, maps.shape[0]):
        total = total + maps[index]
    near = distance((coarse_r, coarse_c)) < fine_A**2
    scored = masked(total, near)
    fine_index = torch.argmax(scored)
    peak_r = torch.take(rows, torch.div(fine_index, n_cols, rounding_mode="floor"))
    peak_c = torch.take(cols, fine_index % n_cols)
    second = torch.argmax(masked(scored, distance((peak_r, peak_c)) > 1.5**2))
    runner_r = torch.take(rows, torch.div(second, n_cols, rounding_mode="floor"))
    runner_c = torch.take(cols, second % n_cols)

    shift_r, shift_c = _refine_tensor(cross * plan.band, peak_r, peak_c, upsample)
    dft_parts = _dft_at_masks(cross, plan.masks_stack, shift_r, shift_c) / weights_all[1:]
    coarse_val = torch.take(coarse_map, coarse_index)
    best_parts = masked(maps, within).amax(dim=(-2, -1))
    margin_diff = torch.take(total, fine_index) - torch.take(total, second)

    scalars = torch.cat([
        torch.stack([
            shift_r,
            shift_c,
            runner_r.double(),
            runner_c.double(),
            coarse_val.double(),
            coarse_second_t.double(),
            margin_diff.double(),
        ]),
        dft_parts.double(),
        best_parts.double(),
    ])
    return plan, scalars


def _unpack_registration(plan, scalars):
    """Convert one pair's host scalar list into a registration result."""
    n_parts = len(plan.names)
    shift = (scalars[0], scalars[1])
    runner_up = (scalars[2], scalars[3])
    values = {name: scalars[7 + index] for index, name in enumerate(plan.names)}
    values["coarse"] = scalars[4]
    best = {name: scalars[7 + n_parts + index] for index, name in enumerate(plan.names)}
    best["coarse_second"] = scalars[5]
    margin = scalars[6] / n_parts
    return SimpleNamespace(shift_px=shift, parts=values, best=best, runner_up_px=runner_up, margin=margin)


def register_spectra(reference, moving, masks, sampling_A, reach_A, *, coarse_A=3.0, fine_A=5.0, upsample=100, _plan=None):
    """Register two prepared spectra coarse-to-fine, returning shift_px, parts, best, runner_up_px and margin."""
    plan, scalars = _register_spectra_tensors(
        reference, moving, masks, sampling_A, reach_A,
        coarse_A=coarse_A, fine_A=fine_A, upsample=upsample, _plan=_plan,
    )
    return _unpack_registration(plan, scalars.cpu().tolist())


def masked(values, keep):
    """values where keep, -inf elsewhere."""
    return torch.where(keep, values, -torch.inf)


def _dft_at_masks(cross, masks_stack, shift_r, shift_c):
    """Evaluate correlation at (shift_r, shift_c) for every mask in one GPU pass."""
    rows, cols = cross.shape
    k_row = _fftfreq_double(rows, cross.device)
    k_col = _fftfreq_double(cols, cross.device)
    phase_row = torch.exp(2j * torch.pi * k_row * shift_r)
    phase_col = torch.exp(2j * torch.pi * k_col * shift_c)
    phased = (cross.to(torch.complex128) * (phase_row[:, None] * phase_col[None, :])).real
    return (phased * masks_stack).sum(dim=(-2, -1))


def _refine_tensor(spectrum, peak_r, peak_c, upsample, reach=1.5, coarse=10):
    """Two-pass matrix-DFT peak refinement kept entirely on GPU tensors."""
    span, step = round(reach * upsample), upsample // coarse
    units = _arange_int(-span, span + 1, step, spectrum.device)
    offsets = _arange_int(-step, step + 1, 1, spectrum.device)
    spectrum_128 = spectrum.to(torch.complex128)
    best_r, best_c = _upsampled_max_tensor(spectrum_128, peak_r, peak_c, upsample, units, units)
    best_r, best_c = _upsampled_max_tensor(
        spectrum_128, peak_r, peak_c, upsample, best_r + offsets, best_c + offsets
    )
    return peak_r.double() + best_r.double() / upsample, peak_c.double() + best_c.double() / upsample


def _upsampled_max_tensor(spectrum_128, peak_r, peak_c, upsample, row_units, col_units):
    """GPU-resident upsampled peak search returning 0-d integer offset tensors."""
    rows, cols = spectrum_128.shape
    k_row = _fftfreq_double(rows, spectrum_128.device)
    k_col = _fftfreq_double(cols, spectrum_128.device)
    row_kernel = torch.exp(2j * torch.pi * (peak_r + row_units.double() / upsample)[:, None] * k_row[None, :])
    col_kernel = torch.exp(2j * torch.pi * k_col[:, None] * (peak_c + col_units.double() / upsample)[None, :])
    fine = (row_kernel @ spectrum_128 @ col_kernel).real
    power_row = _hann_power(rows, spectrum_128.device)
    power_col = _hann_power(cols, spectrum_128.device)
    fine = fine / ((row_kernel.real @ power_row)[:, None] * (power_col @ col_kernel.real)[None, :])
    index = fine.argmax()
    n_cols = len(col_units)
    return torch.take(row_units, torch.div(index, n_cols, rounding_mode="floor")), torch.take(col_units, index % n_cols)


@lru_cache(maxsize=64)
def _fftfreq_1d(size, step, dtype, device):
    return torch.fft.fftfreq(size, d=step, device=device, dtype=dtype)


@lru_cache(maxsize=64)
def _signed_shifts(size, device):
    return torch.fft.fftfreq(size, 1 / size, device=device)


@lru_cache(maxsize=64)
def _fftfreq_double(size, device):
    return torch.fft.fftfreq(size, device=device).double()


@lru_cache(maxsize=64)
def _hann_1d(size, dtype, device):
    return torch.hann_window(size, periodic=False, dtype=dtype, device=device)


@lru_cache(maxsize=8)
def _hann_2d(rows, cols, dtype, device):
    return _hann_1d(rows, dtype, device)[:, None] * _hann_1d(cols, dtype, device)


@lru_cache(maxsize=64)
def _hann_power(size, device):
    return torch.fft.fft(_hann_1d(size, torch.float64, device)).abs().square()


@lru_cache(maxsize=32)
def _arange_int(start, stop, step, device):
    return torch.arange(start, stop, step, device=device)


def frequencies(grid, sampling=(1.0, 1.0)):
    """Spatial frequencies q_row (rows, 1) and q_col (1, cols) of the last two axes of grid."""
    rows, cols = grid.shape[-2:]
    dtype = grid.real.dtype
    q_row = _fftfreq_1d(rows, float(sampling[0]), dtype, grid.device)
    q_col = _fftfreq_1d(cols, float(sampling[1]), dtype, grid.device)
    return q_row[:, None], q_col[None, :]


def hann(grid):
    """2D separable Hann window over the last two axes of grid."""
    rows, cols = grid.shape[-2:]
    return _hann_2d(rows, cols, grid.real.dtype, grid.device)


def _shifted_fft(image_fft, shift, q_row, q_col):
    """Apply a 2D Fourier shift via separable 1D phase ramps to a precomputed spectrum."""
    import cupy

    exp_r = cupy.exp(-2j * cupy.pi * q_row * shift[0])
    exp_c = cupy.exp(-2j * cupy.pi * q_col * shift[1])
    return cupy.fft.ifft2(image_fft * (exp_r[:, None] * exp_c[None, :])).real


def shifted(image, shift):
    """An image moved by shift (rows, cols) pixels by the Fourier shift theorem, image(r - shift)."""
    import cupy

    rows, cols = image.shape
    return _shifted_fft(cupy.fft.fft2(image), shift, cupy.fft.fftfreq(rows), cupy.fft.fftfreq(cols))


@dataclass
class Drift:
    """Pairwise alignment solution returned by ``DirectPtychoSeries.align``."""

    frames: list
    displacement_A: np.ndarray
    sigma_A: np.ndarray
    pairs: list = field(repr=False)
    closure_A: np.ndarray = field(repr=False)
    pair_rms_A: float = 0.0
    sampling_A: tuple = (1.0, 1.0)
    layers: list = field(default_factory=list, repr=False)

    def plot(self, others=None):
        """Plot row and column displacement against frame with sigma error bars."""
        import matplotlib.pyplot as plt

        frames = self.frames
        figure, axes = plt.subplots(1, 2 if others else 1, figsize=(10 if others else 6, 3.6), layout="constrained", squeeze=False)
        axes = axes[0]
        for axis, label, colour in ((0, "row", "#1f6fb4"), (1, "column", "#d9661f")):
            axes[0].errorbar(frames, self.displacement_A[:, axis], yerr=self.sigma_A[:, axis], fmt="o-", ms=3, color=colour, label=f"{label}, direct ptychography")
        styles = ["--", ":", "-."]
        for (name, values), style in zip((others or {}).items(), styles):
            values = np.asarray(values)
            for axis, colour in ((0, "#1f6fb4"), (1, "#d9661f")):
                axes[0].plot(frames, values[:, axis], style, color=colour, alpha=0.7, label=f"{'row' if axis == 0 else 'column'}, {name}")
            axes[1].plot(frames, np.linalg.norm(values - self.displacement_A, axis=1), "o" + style, ms=3, label=name)
        axes[0].set(xlabel="frame", ylabel="displacement (Å)", title="Where each frame saw the specimen")
        if others:
            axes[1].set(xlabel="frame", ylabel="|difference| from direct ptychography (Å)", title="Other measures against it", yscale="symlog", ylim=(0, None))
            axes[1].axhline(3.16, color="#999999", lw=0.8)
            axes[1].text(frames[0], 3.4, "one lattice vector", fontsize=8, color="#666666")
        for axis in axes:
            axis.legend(frameon=False, fontsize=8)
            axis.spines[["top", "right"]].set_visible(False)
        plt.close(figure)
        return figure

    def corrected(self, images, sampling_A=None):
        """Move every frame back onto frame 0's specimen and crop to the common overlap."""
        images, _, sampling_A = _phases(images, sampling_A=sampling_A, default=self.sampling_A)
        shifts = self.displacement_A / np.asarray(sampling_A)
        rows, cols = _common_region(shifts, images.shape[-2:])
        aligned = torch.stack([_moved(image, -shift)[rows, cols] for image, shift in zip(images, shifts)])
        return aligned, aligned.mean(0)

    def _repr_markdown_(self):
        if self.pairs:
            header = (f"**Drift of {len(self.frames)} frames**, every pair up to {max(pair['j'] - pair['i'] for pair in self.pairs)} apart: pairs rms {self.pair_rms_A:.3f} Å, "
                      f"triple closure up to {np.abs(self.closure_A).max() if len(self.closure_A) else 0:.3f} Å, {sum(not pair['kept'] for pair in self.pairs)} of {len(self.pairs)} pairs rejected")
        elif not np.isnan(self.sigma_A).all():
            header = f"**Drift of {len(self.frames)} frames** of a pairwise drift: σ from every pair of the whole series, pairs rms {self.pair_rms_A:.3f} Å"
        else:
            header = f"**Drift of {len(self.frames)} frames** ({self.sampling_A[0]:.3f} Å a pixel)"
        lines = [header, "", "| frame | row (Å) | col (Å) | σ row | σ col |", "|---|---|---|---|---|"]
        lines += [f"| {frame} | {float(row):+.3f} | {float(col):+.3f} | {float(sigma_row):.3f} | {float(sigma_col):.3f} |".replace("nan", "-")
                  for frame, (row, col), (sigma_row, sigma_col) in zip(self.frames, self.displacement_A, self.sigma_A)]
        return "\n".join(lines)


def drift(images, frames=None, *, sampling_A=None, neighbours=3, band_A=(50.0, 0.67), reach_A=30.0, outlier_A=0.5):
    """Pairwise lattice-safe registration solved by least squares for a phase stack."""
    images, frames, sampling_A = _phases(images, frames, sampling_A)
    images = images.float()
    count = len(images)
    spectrum_bytes = images.shape[-2] * images.shape[-1] * 8
    keep_all = count * spectrum_bytes <= (512 << 20)
    spectra = {}
    power = None
    for index in range(count):
        spectrum = torch.fft.fft2(prepared(images[index]))
        mag2 = spectrum.abs().square()
        power = mag2 if power is None else power + mag2
        if keep_all or index <= neighbours:
            spectra[index] = spectrum
    power = power / count
    layers = spots(power, sampling_A)
    masks = bands(power, sampling_A, layers, band_A, notch=peaks(power, sampling_A, band_A))
    plan = _registration_plan(images.shape[-2:], masks, sampling_A, reach_A, 3.0, images.device, images.dtype)
    pair_indices = []
    pair_scalars = []
    for i in range(count):
        if not keep_all:
            for index in [index for index in spectra if index < i]:
                del spectra[index]
            for index in range(i, min(count, i + neighbours + 1)):
                if index not in spectra:
                    spectra[index] = torch.fft.fft2(prepared(images[index]))
        for j in range(i + 1, min(count, i + neighbours + 1)):
            _, scalars = _register_spectra_tensors(spectra[i], spectra[j], masks, sampling_A, reach_A, _plan=plan)
            pair_indices.append((i, j))
            pair_scalars.append(scalars)
    host_scalars = torch.stack(pair_scalars).cpu().tolist() if pair_scalars else []
    measured = []
    for (i, j), scalars in zip(pair_indices, host_scalars):
        found = _unpack_registration(plan, scalars)
        measured.append({"i": i, "j": j, "frames": (frames[i], frames[j]), "shift_A": tuple(value * step for value, step in zip(found.shift_px, sampling_A)),
                      "parts": found.parts, "best": found.best, "margin": found.margin, "kept": True,
                      "confidence": min(found.margin, found.parts["coarse"] - found.best["coarse_second"]),
                      "runner_up_A": tuple(value * step for value, step in zip(found.runner_up_px, sampling_A))})
    _consistent(measured, count, outlier_A)
    displacement, sigma, residual = _solve(measured, count)
    kept = {(pair["i"], pair["j"]): np.array(pair["shift_A"]) for pair in measured if pair["kept"]}
    closure = []
    for i in range(count - 2):
        if {(i, i + 1), (i + 1, i + 2), (i, i + 2)} <= kept.keys():
            closure.append(kept[i, i + 1] + kept[i + 1, i + 2] - kept[i, i + 2])
    closure = np.array(closure).reshape(-1, 2)
    return Drift(frames, displacement, sigma, measured, closure, residual, sampling_A, layers)


def _phases(images, frames=None, sampling_A=None, default=(1.0, 1.0)):
    if isinstance(images, (list, tuple)) and len(images) and hasattr(images[0], "phase"):
        sampling_A = images[0].object_sampling_A if sampling_A is None else sampling_A
        images = [result.phase for result in images]
    elif hasattr(images, "phase"):
        frames = list(images.frames) if frames is None else frames
        sampling_A = images.object_sampling_A if sampling_A is None else sampling_A
        images = images.phase
    images = torch.stack([_gpu(image) for image in images]) if isinstance(images, (list, tuple)) else _gpu(images)
    frames = list(range(len(images))) if frames is None else list(frames)
    sampling_A = tuple(float(value) for value in np.broadcast_to(default if sampling_A is None else sampling_A, 2))
    return images, frames, sampling_A


def _gpu(array):
    if isinstance(array, np.ndarray):
        return torch.from_numpy(array).to("cuda" if torch.cuda.is_available() else "mps")
    return torch.as_tensor(array)


def _common_region(shifts_px, shape):
    first = np.ceil(np.maximum(0.0, -shifts_px.min(0))).astype(int)
    last = np.floor(np.asarray(shape) - np.maximum(0.0, shifts_px.max(0))).astype(int)
    return slice(first[0], last[0]), slice(first[1], last[1])


def _moved(image, shift_px):
    rows, cols = image.shape
    q_row = _fftfreq_double(rows, image.device)
    q_col = _fftfreq_double(cols, image.device)
    exp_r = torch.exp(-2j * torch.pi * q_row * float(shift_px[0]))
    exp_c = torch.exp(-2j * torch.pi * q_col * float(shift_px[1]))
    return torch.fft.ifft2(torch.fft.fft2(image.double()) * (exp_r[:, None] * exp_c[None, :])).real.float()


def _solve(pairs, count):
    kept = [pair for pair in pairs if pair["kept"]]
    design = np.zeros((len(kept), count))
    for row, pair in enumerate(kept):
        design[row, pair["j"]], design[row, pair["i"]] = 1.0, -1.0
    design = design[:, 1:]
    measured = np.array([pair["shift_A"] for pair in kept])
    solution, *_ = np.linalg.lstsq(design, measured, rcond=None)
    displacement = np.vstack([np.zeros(2), solution])
    errors = measured - design @ solution
    dof = max(1, len(kept) - (count - 1))
    variance = (errors**2).sum(0) / dof
    sigma = np.vstack([np.zeros(2), np.sqrt(np.outer(np.diag(np.linalg.pinv(design.T @ design)), variance))])
    for pair in pairs:
        pair["residual_A"] = tuple(float(value) for value in np.array(pair["shift_A"]) - (displacement[pair["j"]] - displacement[pair["i"]]))
    return displacement, sigma, float(np.sqrt((errors**2).mean()))


def _consistent(pairs, count, outlier_A):
    root, offset = list(range(count)), [np.zeros(2) for _ in range(count)]

    def find(index):
        path = np.zeros(2)
        while root[index] != index:
            path = path + offset[index]
            index = root[index]
        return index, path

    for pair in sorted(pairs, key=lambda pair: -pair["confidence"]):
        (first, to_first), (second, to_second) = find(pair["i"]), find(pair["j"])
        shift = np.array(pair["shift_A"])
        if first == second:
            pair["kept"] = bool(np.hypot(*(to_second - to_first - shift)) <= outlier_A)
        else:
            root[second], offset[second] = first, to_first + shift - to_second
            pair["kept"] = True
