"""Where one image of a specimen sees another's: the shift between two phase images of a crystal, to 1/100 px.

Frame f sees the specimen moved by d_f: its image is frame 0's, I_f(r) = I_0(r - d_f), so the correlation of the two
peaks at d_f, and a matrix DFT around the peak finds it to 1/100 px (Guizar-Sicairos, Thurman and Fienup, Opt. Lett.
33, 156, 2008).

A crystal repeats: the correlation peaks at d_f plus every lattice vector, and noise or a change of the specimen can
raise a wrong lattice image above the true one (classic phase correlation, every frequency whitened, takes a wrong one
on a bilayer with one strong layer). A twisted bilayer has two lattices, and the true shift is where both layers and
the aperiodic rest (defects, edges, contamination) agree. So the cross-power spectrum is split by spatial frequency,
coarse to fine. The aperiodic part, every Bragg and moiré spot cut out, at periods longer than 3 Å, chooses the region:
it cannot take a lattice image, and the moiré must go too, since it repeats every ~11 Å where both layers nearly
repeat. Within 5 Å of it each layer's Bragg spots (first and second order) and the aperiodic part each give a
correlation divided by its own Σ|cross| (a perfect match scores 1), summed with equal weight: for two layers 15.6°
apart the layers alone score 0.7 again only 2.9 Å from the truth (the layers' mean cos 2π g·t, first reaching 0.7
again at 2.885 Å). The plain correlation over the whole band (the least-squares estimate for white noise) then gives
the position to 1/100 px. Each pair's confidence is the lesser of the coarse part's lead over its next region and the
fine parts' lead over the next lattice image."""

from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import torch


def register(reference, moving, *, sampling_A=(1.0, 1.0), band_A=(50.0, 0.67), reach_A=30.0, layers=None):
    """Where moving sees reference's specimen: the shift (row, col) px with moving(r) = reference(r - shift),
    by the part-balanced phase correlation of the module docstring."""
    images = torch.stack([torch.as_tensor(reference, dtype=torch.float32), torch.as_tensor(moving, dtype=torch.float32)])
    spectra = torch.fft.fft2(prepared(images))
    power = spectra.abs().square().mean(0)
    if layers is None:
        layers = spots(power, sampling_A)
    masks = bands(power, sampling_A, layers, band_A, notch=peaks(power, sampling_A, band_A))
    return register_spectra(spectra[0], spectra[1], masks, sampling_A, reach_A)


# ---


def prepared(images):
    """Each image less its mean, tapered to zero at its edges by a Hann window, so the transform's
    wrap-around adds no edge of its own to the correlation."""
    return (images - images.mean((-2, -1), keepdim=True)) * hann(images)


def spots(power, sampling_A, *, q_range=(0.25, 0.45), contrast=8.0, count=12):
    """The first-order Bragg spots of each lattice in power (rows, cols), the mean power spectrum
    of the frames, grouped into lattices: [(spots, 2) Å⁻¹ (row, col), ...]. A spot is a local
    maximum standing contrast times above its neighbourhood's mean within q_range Å⁻¹ (MoS2's
    (100) at 0.365 Å⁻¹); the count strongest on the strongest one's |g| shell are kept and split
    into hexagonal lattices by their angle modulo 60°: one cluster is one lattice, two lattices 15°
    apart form two. A lattice shows two of its three Friedel pairs at least, so fewer than four
    spots are none. One shell and one angle split: a heterobilayer whose lattices differ by 10 % or
    more loses its second, and two lattices under 10° apart read as one."""
    q_row, q_col = frequencies(power, sampling_A)
    q = torch.sqrt(q_row**2 + q_col**2)
    shifted = torch.fft.fftshift(torch.log(power + power.mean() * 1e-6))
    q = torch.fft.fftshift(q)
    found = standing(shifted, contrast) & (q > q_range[0]) & (q < q_range[1])
    rows, cols = torch.nonzero(found, as_tuple=True)
    order = torch.argsort(shifted[rows, cols], descending=True)
    rows, cols = rows[order], cols[order]
    centre = torch.tensor(power.shape, device=power.device) // 2
    g = torch.stack([(rows - centre[0]) / (power.shape[0] * sampling_A[0]), (cols - centre[1]) / (power.shape[1] * sampling_A[1])], 1).double().cpu().numpy()
    if len(g) == 0:
        return []
    size = np.linalg.norm(g, axis=1)
    g = g[np.abs(size - size[0]) < 0.1 * size[0]][:count]  # the strongest spot's |g| shell, as wide as the scan's distortion stretches it (time series: 0.339 to 0.363 Å⁻¹): noise maxima elsewhere are no lattice's, nor take a weak layer's places
    if len(g) < 4:
        return []
    angle = np.degrees(np.arctan2(g[:, 0], g[:, 1])) % 60.0
    # two clusters on the 60° circle: split at the two largest gaps between sorted angles; one lattice's largest gap is the wrap-around between its ends
    ordered = np.sort(angle)
    gaps = np.diff(np.concatenate([ordered, ordered[:1] + 60.0]))
    if np.sort(gaps)[-2] < 10.0:
        return [g]
    cuts = np.argsort(gaps)[-2:]
    bounds = sorted(ordered[(cuts + 1) % len(ordered)])
    first = (angle >= bounds[0]) & (angle < bounds[1])
    return [lattice for lattice in (g[first], g[~first]) if len(lattice) >= 4]


def peaks(power, sampling_A, band_A, *, contrast=6.0, q_min=0.05):
    """Every spot of power (rows, cols), unshifted, within the band and past q_min Å⁻¹: local
    maxima standing contrast times above their neighbourhood's mean. Beside the layers' Bragg
    spots these are the moiré (the layers' difference frequencies, 0.1 Å⁻¹ for 15.6°) and its
    harmonics: periodic content whose correlation repeats every moiré vector, where both layers
    nearly repeat too, so it must not stand in for the aperiodic part."""
    q_row, q_col = frequencies(power, sampling_A)
    q = torch.sqrt(q_row**2 + q_col**2)
    found = standing(torch.log(power + power.mean() * 1e-6), contrast) & (q > max(q_min, 1 / band_A[0])) & (q < 1 / band_A[1])
    rows, cols = torch.nonzero(found, as_tuple=True)
    return torch.stack([q_row[rows, 0], q_col[0, cols]], 1).double().cpu().numpy()


def standing(log_power, contrast):
    """Where log_power (rows, cols) is the maximum of its 7 x 7 neighbourhood and stands more than contrast times above
    the mean of its 31 x 31 one (in log, log contrast above): a spot of a spectrum, not its background."""
    peak = torch.nn.functional.max_pool2d(log_power[None, None], 7, 1, 3)[0, 0]
    local = torch.nn.functional.avg_pool2d(log_power[None, None], 31, 1, 15, count_include_pad=False)[0, 0]
    return (log_power == peak) & (log_power - local > np.log(contrast))


def bands(power, sampling_A, layers, band_A, *, notch=(), radius=4.0):
    """One mask per band of the spectrum of power (rows, cols) the registration balances: each lattice's Bragg spots (disks
    of radius pixels around each spot and its second order), then the aperiodic rest of the band
    with every other spot (notch: moiré and its harmonics) cut out."""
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
    """Where (q_row, q_col) lies within reach Å⁻¹ of any of centres (spots, 2) Å⁻¹: every spot's disk
    at once, each tested only on the window of pixels around it, (q - g)² summed and compared exactly
    as for one spot over the whole grid, so the mask is the same bit for bit. One frame's spectrum
    has thousands of notch spots (2860 on a 1536² frame), which one disk at a time over the whole
    grid took 70 ms a frame; indices wrap, as the unshifted grid does at zero frequency."""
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
    """Each spot, its negative, and the sums of neighbouring first-order spots (the second order):
    all within the band carry the lattice's position."""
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
    # Per-mask 2D .sum() preserves exact float32 reduction order (bit-for-bit confidence parity).
    weights_all = torch.stack([(cross_abs * mask).sum().clamp(min=1e-30) for mask in all_masks])
    all_maps = torch.fft.ifft2(cross * all_masks).real * (shape[0] * shape[1]) / weights_all[:, None, None]
    coarse_map = all_maps[0]
    maps = all_maps[1:]
    within = plan.within

    coarse_index = torch.argmax(masked(coarse_map, within))
    coarse_r = torch.take(rows, torch.div(coarse_index, n_cols, rounding_mode="floor"))
    coarse_c = torch.take(cols, coarse_index % n_cols)
    # the coarse runner-up: the best coarse peak at least 2 fine_A away, a second place the features could fit
    far = within & (distance((coarse_r, coarse_c)) > (2 * fine_A) ** 2)
    coarse_second_t = masked(coarse_map, far).max()

    # Preserve exact left-to-right float32 sum order across parts.
    total = maps[0]
    for index in range(1, maps.shape[0]):
        total = total + maps[index]
    near = distance((coarse_r, coarse_c)) < fine_A**2
    scored = masked(total, near)
    fine_index = torch.argmax(scored)
    peak_r = torch.take(rows, torch.div(fine_index, n_cols, rounding_mode="floor"))
    peak_c = torch.take(cols, fine_index % n_cols)
    # the fine runner-up: the best summed score at least 1.5 Å from the chosen peak within the window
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
    """Convert one pair's host scalar list into the public registration result."""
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
    """register on two prepared spectra, coarse to fine: shift_px (row, col) with moving(r) =
    reference(r - shift), parts each part's normalised correlation there (1 a perfect match, 0
    none), best each part's highest within reach, runner_up_px the best summed peak at least 1.5 Å
    away and margin how far the chosen peak stands above it, per part. Coarse: the aperiodic part
    (the last mask) at periods longer than coarse_A, the plain correlation's highest peak within reach_A; it cannot
    take a lattice or moiré image, those frequencies are cut out of it, and it says where to within
    an Å or two when the specimen's own features (edges, contamination, defects) persist between
    the frames. Fine: within fine_A of it every part's correlation, each divided by its own Σ|cross|
    so a perfect match scores 1, summed; the layers choose among lattice images 2.9 Å apart there.
    Exact: the plain correlation over the whole band near that peak, by a matrix DFT to 1/upsample px."""
    plan, scalars = _register_spectra_tensors(
        reference, moving, masks, sampling_A, reach_A,
        coarse_A=coarse_A, fine_A=fine_A, upsample=upsample, _plan=_plan,
    )
    return _unpack_registration(plan, scalars.cpu().tolist())


def masked(values, keep):
    """values where keep, -inf elsewhere: a maximum taken only over keep."""
    return torch.where(keep, values, -torch.inf)


def _dft_at_masks(cross, masks_stack, shift_r, shift_c):
    """Evaluate dft_at(cross * mask, (shift_r, shift_c)) for every mask in one GPU pass."""
    rows, cols = cross.shape
    k_row = _fftfreq_double(rows, cross.device)
    k_col = _fftfreq_double(cols, cross.device)
    phase_row = torch.exp(2j * torch.pi * k_row * shift_r)
    phase_col = torch.exp(2j * torch.pi * k_col * shift_c)
    # Separable 1D phase factors evaluated once, shared across all part masks.
    phased = (cross.to(torch.complex128) * (phase_row[:, None] * phase_col[None, :])).real
    return (phased * masks_stack).sum(dim=(-2, -1))


def dft_at(spectrum, shift):
    """Σ_q spectrum(q) exp(2πi q·shift), real part: the correlation at a sub-pixel shift (px), each part's score
    at the refined shift without an upsampled map of the whole correlation."""
    rows, cols = spectrum.shape
    k_row = _fftfreq_double(rows, spectrum.device)
    k_col = _fftfreq_double(cols, spectrum.device)
    phase_row = torch.exp(2j * torch.pi * k_row * shift[0])
    phase_col = torch.exp(2j * torch.pi * k_col * shift[1])
    return (phase_row @ spectrum.to(torch.complex128) @ phase_col).real


def _refine_tensor(spectrum, peak_r, peak_c, upsample, reach=1.5, coarse=10):
    """Two-pass matrix-DFT peak refinement kept entirely on GPU tensors (zero intermediate syncs)."""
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
    """GPU-resident upsampled_max returning 0-d integer offset tensors without a host sync."""
    rows, cols = spectrum_128.shape
    k_row = _fftfreq_double(rows, spectrum_128.device)
    k_col = _fftfreq_double(cols, spectrum_128.device)
    row_kernel = torch.exp(2j * torch.pi * (peak_r + row_units.double() / upsample)[:, None] * k_row[None, :])
    col_kernel = torch.exp(2j * torch.pi * k_col[:, None] * (peak_c + col_units.double() / upsample)[None, :])
    fine = (row_kernel @ spectrum_128 @ col_kernel).real
    power_row = _hann_power(rows, spectrum_128.device)
    power_col = _hann_power(cols, spectrum_128.device)
    # power_row and power_col are purely real, so Re(K @ p) == K.real @ p without complex128 casts.
    fine = fine / ((row_kernel.real @ power_row)[:, None] * (power_col @ col_kernel.real)[None, :])
    index = fine.argmax()
    n_cols = len(col_units)
    return torch.take(row_units, torch.div(index, n_cols, rounding_mode="floor")), torch.take(col_units, index % n_cols)


def refine(spectrum, peak, upsample, reach=1.5, coarse=10):
    """The correlation's maximum within reach px of peak, to 1/upsample px, found in two passes: every
    1/coarse px over the reach, then every 1/upsample px within 1/coarse px of the best of those. Each
    pass is the inverse transform of spectrum evaluated only on its grid, so the matrix products
    span 31 + 21 rows instead of the 301 of one 1/100 px grid over ±1.5 px (drift on the 40
    frames of 1536 x 1536: 0.91 s to 0.36 s). A true correlation peak is a pixel wide, so the coarse
    pass lands within 1/coarse px of the fine maximum and every kept pair is unchanged; only a
    flat correlation (a pair matched to a wrong region, which drift rejects) can stop on another
    local maximum. Offsets are counted in whole units of 1/upsample px, so the shift is exactly
    peak plus a multiple of 1/upsample."""
    peak_r = torch.as_tensor(peak[0], dtype=torch.float64, device=spectrum.device)
    peak_c = torch.as_tensor(peak[1], dtype=torch.float64, device=spectrum.device)
    shift_r, shift_c = _refine_tensor(spectrum, peak_r, peak_c, upsample, reach=reach, coarse=coarse)
    return tuple(torch.stack([shift_r, shift_c]).cpu().tolist())


def upsampled_max(spectrum, peak, upsample, row_units, col_units):
    """Where on the grid peak + (row_units, col_units) / upsample px the correlation of spectrum peaks,
    in whole units of 1/upsample px: the inverse transform evaluated only on that grid, as two matrix
    products (rows, then cols), divided by the Hann windows' own autocorrelation a(t_row) a(t_col):
    two images under one window correlate as a(t) R(t - d), whose peak a(t) pulls toward zero shift
    (0.01 px per 10 px of shift); the quotient peaks at d."""
    peak_r = torch.as_tensor(peak[0], dtype=torch.float64, device=spectrum.device)
    peak_c = torch.as_tensor(peak[1], dtype=torch.float64, device=spectrum.device)
    best_r, best_c = _upsampled_max_tensor(spectrum.to(torch.complex128), peak_r, peak_c, upsample, row_units, col_units)
    return tuple(torch.stack([best_r, best_c]).cpu().tolist())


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
    """The spatial frequencies every Fourier-space formula here shares, so shifts and filters agree on one convention:
    q_row (rows, 1) and q_col (1, cols) of the last two axes of grid, unshifted, per unit of sampling, in grid's
    precision and beside its data."""
    rows, cols = grid.shape[-2:]
    dtype = grid.real.dtype
    q_row = _fftfreq_1d(rows, float(sampling[0]), dtype, grid.device)
    q_col = _fftfreq_1d(cols, float(sampling[1]), dtype, grid.device)
    return q_row[:, None], q_col[None, :]


def hann(grid):
    """The window a field is multiplied by before its spectrum is read, so its edges do not ring
    through every frequency: w(r, c) = h(r) h(c) over grid's last two axes, h the Hann window that
    is zero at both ends, in grid's precision and beside its data."""
    rows, cols = grid.shape[-2:]
    return _hann_2d(rows, cols, grid.real.dtype, grid.device)
