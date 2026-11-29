"""Standalone Matplotlib 2-D image and scale-bar helpers (zero quantem.core dependency)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np


def _to_host_2d(value: Any) -> np.ndarray:
    """Convert an array, CuPy array, or PyTorch tensor to a 2-D host NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    elif hasattr(value, "get") and not isinstance(value, (dict, np.ndarray)):
        value = value.get()
    elif hasattr(value, "array") and not isinstance(value, np.ndarray):
        value = value.array
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        arr = np.abs(arr)
    return arr


def estimate_scalebar_length(length: float, sampling: float) -> tuple[float, float]:
    """Choose a clean scale-bar length (0.5, 1, or 2 times a power of ten)."""
    if isinstance(sampling, (tuple, list, np.ndarray)):
        if not np.allclose(sampling, sampling[0], atol=1e-2):
            raise ValueError("Sampling must be a single value or uniform across dimensions.")
        sampling = float(sampling[0])
    d = float(length) * float(sampling) / 2.0
    if d <= 0 or not math.isfinite(d):
        return float(sampling), 1.0
    exp = math.floor(math.log10(d))
    base = d / (10.0 ** exp)
    if base < 2.1:
        spacing = 0.5
    elif base < 4.6:
        spacing = 1.0
    else:
        spacing = 2.0
    spacing = spacing * (10.0 ** exp)
    return spacing, spacing / float(sampling)


def _normalize_length_units(length_units: float, units: str) -> tuple[float, str]:
    """Normalize direct and reciprocal physical units for readable scale-bar labels."""
    inverse_unit_map = {
        "1/A": "$\\mathrm{Å}^{-1}$",
        "1/Å": "$\\mathrm{Å}^{-1}$",
        "A^-1": "$\\mathrm{Å}^{-1}$",
        "1/angstrom": "$\\mathrm{Å}^{-1}$",
        "1/Angstrom": "$\\mathrm{Å}^{-1}$",
        "1/nm": "$\\mathrm{nm}^{-1}$",
        "1/nanometer": "$\\mathrm{nm}^{-1}$",
        "1/nanometre": "$\\mathrm{nm}^{-1}$",
    }
    direct_unit_map = {
        "A": 1.0,
        "Å": 1.0,
        "angstrom": 1.0,
        "Angstrom": 1.0,
        "nm": 10.0,
        "nanometer": 10.0,
        "nanometre": 10.0,
        "um": 1e4,
        "μm": 1e4,
        "micrometer": 1e4,
        "micrometre": 1e4,
        "micron": 1e4,
        "mm": 1e7,
        "millimeter": 1e7,
        "millimetre": 1e7,
        "cm": 1e8,
        "centimeter": 1e8,
        "centimetre": 1e8,
        "m": 1e10,
        "meter": 1e10,
        "metre": 1e10,
    }
    if units in inverse_unit_map:
        mapped = inverse_unit_map[units]
        length_inv_a = length_units if mapped == "$\\mathrm{Å}^{-1}$" else length_units / 10.0
        if length_inv_a < 0.1:
            return length_inv_a * 10.0, "$\\mathrm{nm}^{-1}$"
        if length_inv_a < 100.0:
            return length_inv_a, "$\\mathrm{Å}^{-1}$"
        return length_inv_a / 100.0, "$\\mathrm{pm}^{-1}$"
    if units in direct_unit_map:
        length_a = length_units * direct_unit_map[units]
        if length_a <= 0.1:
            return length_a * 100.0, "pm"
        if length_a < 10.0:
            return length_a, "Å"
        if length_a < 1e4:
            return length_a / 10.0, "nm"
        if length_a < 1e7:
            return length_a / 1e4, "μm"
        if length_a < 1e10:
            return length_a / 1e7, "mm"
        return length_a / 1e10, "m"
    return length_units, units


def add_scalebar_to_ax(
    ax: Any,
    array_size: float,
    sampling: float,
    length_units: float | None,
    units: str,
    width_px: float,
    pad_px: float,
    color: str,
    loc: str | int,
    fontsize: float = 12,
    bold: bool = True,
    box: bool = False,
    box_color: str = "black",
    box_alpha: float = 0.5,
    outline_color: str | None = None,
    outline_width: float = 2.0,
) -> None:
    """Attach a Matplotlib ``AnchoredSizeBar`` to ``ax``."""
    from matplotlib import legend, patheffects
    from matplotlib.font_manager import FontProperties
    from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar

    if length_units is None:
        length_units, length_px = estimate_scalebar_length(array_size, sampling)
    else:
        length_px = float(length_units) / float(sampling)

    length_units, units = _normalize_length_units(float(length_units), units)
    if abs(length_units - round(length_units)) < 1e-9:
        label = f"{round(length_units):.0f} {units}"
    else:
        label = f"{length_units:.2f} {units}"

    if isinstance(loc, int):
        loc_strings = {code: name for name, code in legend.Legend.codes.items()}
        loc = loc_strings[loc]

    fontprops = FontProperties(size=fontsize, weight="bold" if bold else "normal")
    label_top = str(loc)[:3] == "low"
    bar = AnchoredSizeBar(
        ax.transData,
        length_px,
        label,
        loc,
        pad=pad_px,
        color=color,
        frameon=box,
        label_top=label_top,
        size_vertical=max(1, int(width_px)),
        fontproperties=fontprops,
        sep=2 if label_top else int(round(0.3 * fontsize)),
    )
    if box:
        bar.patch.set(facecolor=box_color, edgecolor="none", alpha=box_alpha)
    if outline_color is not None:
        effects = [patheffects.withStroke(linewidth=outline_width, foreground=outline_color)]
        for artist in bar.size_bar.get_children():
            artist.set_path_effects(effects)
        for artist in bar.txt_label.get_children():
            artist.set_path_effects(effects)
    ax.add_artist(bar)


def _normalize_grid(arrays: Any) -> tuple[list[list[np.ndarray]], bool]:
    """Normalize a 2-D array, 1-D list of 2-D arrays, or 2-D nested list into a row-major grid."""
    if isinstance(arrays, np.ndarray) or hasattr(arrays, "detach") or (
        hasattr(arrays, "get") and not isinstance(arrays, (dict, list, tuple))
    ):
        arr = _to_host_2d(arrays)
        if arr.ndim == 2:
            return [[arr]], True
        if arr.ndim == 3:
            return [[arr[i] for i in range(arr.shape[0])]], False
        raise ValueError(f"show_2d expects 2-D arrays, got shape {arr.shape}.")
    if isinstance(arrays, Sequence) and not isinstance(arrays, (str, bytes)):
        if len(arrays) == 0:
            raise ValueError("show_2d received an empty sequence.")
        first = arrays[0]
        is_nested = isinstance(first, Sequence) and not isinstance(first, (str, bytes, np.ndarray))
        if is_nested:
            return [[_to_host_2d(item) for item in row] for row in arrays], False
        return [[_to_host_2d(item) for item in arrays]], False
    return [[_to_host_2d(arrays)]], True


def _pick_param(param: Any, row: int, col: int, nrows: int, ncols: int, *, flat_idx: int) -> Any:
    """Resolve a scalar, 1-D sequence, or 2-D nested sequence parameter for panel ``(row, col)``."""
    if isinstance(param, (list, tuple)):
        if len(param) == 0:
            return None
        first = param[0]
        if isinstance(first, (list, tuple)):
            if row < len(param) and col < len(param[row]):
                return param[row][col]
            return None
        if nrows == 1 and col < len(param):
            return param[col]
        if flat_idx < len(param):
            return param[flat_idx]
        return param[-1]
    return param


def _build_norm_and_scaled(
    arr: np.ndarray,
    norm_spec: Any,
    *,
    vmin: float | None = None,
    vmax: float | None = None,
) -> tuple[np.ndarray, Any]:
    """Compute normalized ``[0, 1]`` display values and a Matplotlib ``Normalize`` for colorbar scaling."""
    from matplotlib.colors import Normalize

    data = np.asarray(arr, dtype=np.float64)
    finite = data[np.isfinite(data)]
    if finite.size == 0:
        return np.zeros_like(data, dtype=np.float64), Normalize(0.0, 1.0)

    stretch = "linear"
    power = 1.0
    log_index = 1000.0
    lo: float | None = vmin
    hi: float | None = vmax

    if isinstance(norm_spec, Normalize):
        lo = float(norm_spec.vmin) if norm_spec.vmin is not None else float(np.min(finite))
        hi = float(norm_spec.vmax) if norm_spec.vmax is not None else float(np.max(finite))
        scaled = np.asarray(norm_spec(data), dtype=np.float64)
        return np.clip(np.nan_to_num(scaled, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0), norm_spec

    if isinstance(norm_spec, dict):
        interval_type = norm_spec.get(
            "interval_type",
            "manual" if ("vmin" in norm_spec or "vmax" in norm_spec) else "quantile",
        )
        stretch = str(norm_spec.get("stretch_type", "linear"))
        power = float(norm_spec.get("power", 1.0))
        log_index = float(norm_spec.get("logarithmic_index", 1000.0))
        if interval_type == "manual":
            if lo is None:
                lo = norm_spec.get("vmin")
            if hi is None:
                hi = norm_spec.get("vmax")
        elif interval_type == "centered":
            vcenter = float(norm_spec.get("vcenter", 0.0))
            half = norm_spec.get("half_range")
            if half is None:
                half = float(np.max(np.abs(finite - vcenter)))
            lo = vcenter - float(half)
            hi = vcenter + float(half)
        else:
            q_lo = float(norm_spec.get("lower_quantile", 0.02))
            q_hi = float(norm_spec.get("upper_quantile", 0.98))
            if lo is None:
                lo = float(np.quantile(finite, q_lo))
            if hi is None:
                hi = float(np.quantile(finite, q_hi))
    elif isinstance(norm_spec, str):
        key = norm_spec.lower()
        if key == "minmax":
            lo = float(np.min(finite)) if lo is None else lo
            hi = float(np.max(finite)) if hi is None else hi
        elif key in ("power_sqrt", "sqrt"):
            stretch = "power"
            power = 0.5
            lo = float(np.quantile(finite, 0.02)) if lo is None else lo
            hi = float(np.quantile(finite, 0.98)) if hi is None else hi
        elif key in ("log_auto", "log"):
            stretch = "logarithmic"
            lo = float(np.quantile(finite, 0.02)) if lo is None else lo
            hi = float(np.quantile(finite, 0.98)) if hi is None else hi
        else:  # linear_auto / quantile
            lo = float(np.quantile(finite, 0.02)) if lo is None else lo
            hi = float(np.quantile(finite, 0.98)) if hi is None else hi
    else:
        if lo is None:
            lo = float(np.quantile(finite, 0.02))
        if hi is None:
            hi = float(np.quantile(finite, 0.98))

    lo_f = float(np.min(finite)) if lo is None else float(lo)
    hi_f = float(np.max(finite)) if hi is None else float(hi)
    if not math.isfinite(lo_f):
        lo_f = float(np.min(finite))
    if not math.isfinite(hi_f):
        hi_f = float(np.max(finite))
    if hi_f <= lo_f:
        hi_f = lo_f + 1.0

    norm_obj = Normalize(vmin=lo_f, vmax=hi_f)
    linear = np.clip((data - lo_f) / (hi_f - lo_f), 0.0, 1.0)
    linear = np.nan_to_num(linear, nan=0.0, posinf=1.0, neginf=0.0)
    if stretch == "power":
        scaled = np.power(linear, power)
    elif stretch == "logarithmic":
        scaled = np.log1p(log_index * linear) / math.log1p(log_index)
    elif stretch == "asinh":
        scaled = np.arcsinh(linear / 0.1) / math.asinh(1.0 / 0.1)
    else:
        scaled = linear
    return scaled, norm_obj


def show_2d(
    arrays: Any,
    *,
    norm: Any = None,
    scalebar: Any = None,
    cmap: Any = "gray",
    cbar: Any = False,
    title: Any = None,
    figax: tuple[Any, Any] | None = None,
    axsize: tuple[float, float] = (4.0, 4.0),
    save: Path | str | None = None,
    vmin: float | None = None,
    vmax: float | None = None,
    title_fontsize: float = 12,
    tight_layout: bool = True,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Display one or more 2-D arrays in a static Matplotlib figure without quantem.core."""
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable

    grid, was_single = _normalize_grid(arrays)
    nrows = len(grid)
    ncols = max(len(row) for row in grid)

    if figax is None:
        figure, axes_raw = plt.subplots(
            nrows,
            ncols,
            figsize=(ncols * float(axsize[0]), nrows * float(axsize[1])),
            squeeze=False,
        )
        axes_grid = axes_raw
    else:
        figure, axes_raw = figax
        arr_ax = np.asarray(axes_raw, dtype=object)
        if arr_ax.ndim == 0:
            axes_grid = arr_ax.reshape(1, 1)
        elif arr_ax.ndim == 1:
            if nrows == 1 and arr_ax.size >= ncols:
                axes_grid = arr_ax[:ncols].reshape(1, ncols)
            else:
                axes_grid = arr_ax.reshape(nrows, ncols)
        else:
            axes_grid = arr_ax

    flat_idx = 0
    for r in range(nrows):
        for c in range(ncols):
            ax = axes_grid[r, c]
            if c >= len(grid[r]):
                ax.set_visible(False)
                continue
            arr = grid[r][c]
            norm_i = _pick_param(norm, r, c, nrows, ncols, flat_idx=flat_idx)
            cmap_i = _pick_param(cmap, r, c, nrows, ncols, flat_idx=flat_idx) or "gray"
            cbar_i = bool(_pick_param(cbar, r, c, nrows, ncols, flat_idx=flat_idx))
            title_i = _pick_param(title, r, c, nrows, ncols, flat_idx=flat_idx)
            sb_i = _pick_param(scalebar, r, c, nrows, ncols, flat_idx=flat_idx)

            scaled, norm_obj = _build_norm_and_scaled(arr, norm_i, vmin=vmin, vmax=vmax)
            cmap_obj = plt.get_cmap(cmap_i) if isinstance(cmap_i, str) else cmap_i
            rgba = cmap_obj(scaled)
            ax.imshow(rgba, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])

            if title_i:
                ax.set_title(str(title_i), fontsize=title_fontsize)
            if cbar_i:
                from mpl_toolkits.axes_grid1 import make_axes_locatable

                mappable = ScalarMappable(norm=norm_obj, cmap=cmap_obj)
                mappable.set_array([])
                cax = make_axes_locatable(ax).append_axes("right", size="5%", pad=0.05)
                figure.colorbar(mappable, cax=cax)
            if sb_i:
                sb = {"sampling": 1.0, "units": "px"} if sb_i is True else dict(sb_i)
                add_scalebar_to_ax(
                    ax,
                    arr.shape[1],
                    float(sb.get("sampling", 1.0)),
                    sb.get("length", None),
                    str(sb.get("units", "px")),
                    float(sb.get("width_px", 1.0)),
                    float(sb.get("pad_px", 0.5)),
                    str(sb.get("color", "white")),
                    sb.get("loc", "lower right"),
                    fontsize=float(sb.get("fontsize", 12)),
                    bold=bool(sb.get("bold", True)),
                    box=bool(sb.get("box", False)),
                    box_color=str(sb.get("box_color", "black")),
                    box_alpha=float(sb.get("box_alpha", 0.5)),
                    outline_color=sb.get("outline_color", None),
                    outline_width=float(sb.get("outline_width", 2.0)),
                )
            flat_idx += 1

    if tight_layout:
        try:
            figure.tight_layout()
        except Exception:
            pass
    if save is not None:
        figure.savefig(save, bbox_inches="tight", pad_inches=0, dpi=300)

    if figax is None and was_single:
        return figure, axes_grid[0, 0]
    return figure, axes_raw if figax is not None else axes_grid


__all__ = ["add_scalebar_to_ax", "estimate_scalebar_length", "show_2d"]
