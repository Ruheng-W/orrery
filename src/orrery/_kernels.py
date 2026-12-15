"""Unified kernel bridge: uses compiled C++17 _native when available, else NumPy fallback."""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from . import _fallback

_FORCE_PURE = os.environ.get("ORRERY_PURE_PYTHON") == "1"

if _FORCE_PURE:
    _native = None
else:
    try:
        from . import _native  # type: ignore[attr-defined]
    except ImportError:
        _native = None

NATIVE_AVAILABLE: bool = _native is not None


def _ptr(a: np.ndarray | None) -> int:
    if a is None:
        return 0
    if not a.flags.c_contiguous:
        raise ValueError("Expected a C-contiguous NumPy array")
    return int(a.ctypes.data)


def build(xy: np.ndarray, keys: np.ndarray, order: np.ndarray) -> int:
    if _native is not None:
        return int(_native.build(len(xy), _ptr(xy), _ptr(keys), _ptr(order)))
    return _fallback.build(xy, keys, order)


def encode(
    keys: np.ndarray,
    rows: np.ndarray,
    xy: np.ndarray,
    colors: np.ndarray,
    ids: np.ndarray | None,
    keep: np.ndarray | None,
    weights: np.ndarray | None,
    z: int,
    tx: int,
    ty: int,
    leaf: bool,
    out: np.ndarray,
) -> int:
    if _native is not None:
        return int(
            _native.encode(
                len(rows),
                _ptr(keys),
                _ptr(rows),
                _ptr(xy),
                _ptr(colors),
                _ptr(ids),
                _ptr(keep),
                _ptr(weights),
                int(z),
                int(tx),
                int(ty),
                1 if leaf else 0,
                _ptr(out),
            )
        )
    return _fallback.encode(keys, rows, xy, colors, ids, keep, weights, z, tx, ty, leaf, out)


def encode_numeric(
    keys: np.ndarray,
    rows: np.ndarray,
    xy: np.ndarray,
    ramp: np.ndarray,
    values: np.ndarray,
    keep: np.ndarray | None,
    weights: np.ndarray | None,
    z: int,
    tx: int,
    ty: int,
    leaf: bool,
    low: float,
    high: float,
    out: np.ndarray,
) -> int:
    if _native is not None:
        return int(
            _native.encode_numeric(
                len(rows),
                _ptr(keys),
                _ptr(rows),
                _ptr(xy),
                _ptr(ramp),
                _ptr(values),
                _ptr(keep),
                _ptr(weights),
                int(z),
                int(tx),
                int(ty),
                1 if leaf else 0,
                float(low),
                float(high),
                _ptr(out),
            )
        )
    return _fallback.encode_numeric(
        keys, rows, xy, ramp, values, keep, weights, z, tx, ty, leaf, low, high, out
    )


def select_rows(
    xy: np.ndarray,
    rows: np.ndarray | None,
    keep: np.ndarray | None,
    bounds: np.ndarray,
    polygon: np.ndarray | None,
    out: np.ndarray,
) -> int:
    if _native is not None:
        n = len(xy) if rows is None else len(rows)
        k = 0 if polygon is None else len(polygon)
        return int(
            _native.select_rows(
                n,
                _ptr(xy),
                _ptr(rows),
                _ptr(keep),
                _ptr(bounds),
                k,
                _ptr(polygon),
                _ptr(out),
            )
        )
    return _fallback.select_rows(xy, rows, keep, bounds, polygon, out)


def summarize(
    xy: np.ndarray,
    values: np.ndarray,
    weights: np.ndarray | None,
    rows: np.ndarray | None,
    stats: np.ndarray,
    nearest: np.ndarray,
) -> None:
    if _native is not None:
        n = len(xy) if rows is None else len(rows)
        _native.summarize(
            n,
            _ptr(rows),
            _ptr(xy),
            _ptr(values),
            _ptr(weights),
            _ptr(stats),
            _ptr(nearest),
        )
        return
    _fallback.summarize(xy, values, weights, rows, stats, nearest)


def rasterize(
    pixels: np.ndarray,
    src: np.ndarray,
    off_x: int,
    off_y: int,
    side: int,
    factor: float,
    glow: float,
) -> int:
    if _native is not None:
        return int(
            _native.rasterize(
                _ptr(pixels),
                int(pixels.shape[0]),
                _ptr(src),
                len(src),
                int(off_x),
                int(off_y),
                int(side),
                float(factor),
                float(glow),
            )
        )
    return _fallback.rasterize(pixels, src, off_x, off_y, side, factor, glow)


def pack8(points: np.ndarray, out: np.ndarray) -> tuple[int, int]:
    if _native is not None:
        unit, mass = _native.pack8(_ptr(points), len(points), _ptr(out))
        return int(unit), int(mass)
    return _fallback.pack8(points, out)


def density(
    rgb: np.ndarray,
    keys: np.ndarray,
    sorted_codes: np.ndarray,
    palette: np.ndarray,
    z: int,
    scale: float,
    cell: float,
) -> int:
    if _native is not None:
        return int(
            _native.density(
                _ptr(rgb),
                _ptr(keys),
                _ptr(sorted_codes),
                _ptr(palette),
                len(keys),
                int(z),
                float(scale),
                float(cell),
            )
        )
    return _fallback.density(rgb, keys, sorted_codes, palette, z, scale, cell)


def build_views(
    n: int,
    xy: np.ndarray,
    keys: np.ndarray,
    order: np.ndarray,
    weights: np.ndarray | None,
    z: int,
    columns: Sequence[np.ndarray],
    sizes: Sequence[int],
    filenames: Sequence[bytes | str],
) -> int:
    if _native is None:
        return -1
    return int(
        _native.build_views(
            int(n),
            _ptr(xy),
            _ptr(keys),
            _ptr(order),
            _ptr(weights),
            int(z),
            [_ptr(c) for c in columns],
            [int(s) for s in sizes],
            list(filenames),
        )
    )


def view_stats(
    n: int,
    xy: np.ndarray,
    keys: np.ndarray,
    order: np.ndarray,
    weights: np.ndarray | None,
    z: int,
    columns: Sequence[np.ndarray],
    sizes: Sequence[int],
    data: Sequence[np.ndarray],
    bounds: np.ndarray,
    limit: int,
    output: np.ndarray,
    sorted_xy: np.ndarray | None = None,
    sorted_columns: Sequence[np.ndarray] | None = None,
) -> int:
    if _native is None:
        return -1
    sc_ptrs = [_ptr(c) for c in sorted_columns] if sorted_columns is not None else None
    return int(
        _native.view_stats(
            int(n),
            _ptr(xy),
            _ptr(keys),
            _ptr(order),
            _ptr(weights),
            int(z),
            [_ptr(c) for c in columns],
            [int(s) for s in sizes],
            [_ptr(d) for d in data],
            _ptr(bounds),
            int(limit),
            _ptr(output),
            _ptr(sorted_xy),
            sc_ptrs,
        )
    )


def spatial_bins(
    keys: np.ndarray,
    order: np.ndarray,
    xy: np.ndarray,
    codes: np.ndarray,
    palette: np.ndarray,
    include: np.ndarray | None,
    z: int,
    tx: int,
    ty: int,
    out: np.ndarray,
) -> int:
    if _native is not None:
        return int(
            _native.spatial_bins(
                len(keys),
                _ptr(keys),
                _ptr(order),
                _ptr(xy),
                _ptr(codes),
                _ptr(palette),
                _ptr(include),
                int(z),
                int(tx),
                int(ty),
                _ptr(out),
            )
        )
    return _fallback.spatial_bins(keys, order, xy, codes, palette, include, z, tx, ty, out)


def reorder_points(order: np.ndarray, src: np.ndarray, out: np.ndarray) -> None:
    if _native is not None:
        _native.reorder_points(len(order), _ptr(order), _ptr(src), _ptr(out))
        return
    _fallback.reorder_points(order, src, out)


def reorder_codes(order: np.ndarray, src: np.ndarray, out: np.ndarray) -> None:
    if _native is not None:
        _native.reorder_codes(len(order), _ptr(order), _ptr(src), _ptr(out))
        return
    _fallback.reorder_codes(order, src, out)


def refine_mask(values: np.ndarray, lookup: np.ndarray, out: np.ndarray, first: bool) -> None:
    if _native is not None:
        _native.refine_mask(len(values), _ptr(values), _ptr(lookup), _ptr(out), 1 if first else 0)
        return
    _fallback.refine_mask(values, lookup, out, first)


def summarize_signatures(
    n: int,
    keys: np.ndarray,
    order: np.ndarray,
    xy: np.ndarray,
    sig: np.ndarray,
    count: int,
    z: int,
    spans_out: np.ndarray,
    filename: str | bytes,
) -> int:
    if _native is None:
        return -1
    fname = filename.decode() if isinstance(filename, bytes) else str(filename)
    return int(
        _native.summarize_signatures(
            int(n),
            _ptr(keys),
            _ptr(order),
            _ptr(xy),
            _ptr(sig),
            int(count),
            int(z),
            _ptr(spans_out),
            fname,
        )
    )


def filtered_view(
    xy: np.ndarray,
    sorted_xy: np.ndarray | None,
    order: np.ndarray,
    keys: np.ndarray,
    sig: np.ndarray,
    allowed: np.ndarray,
    spans: np.ndarray,
    runs: np.ndarray,
    level: int,
    values: Sequence[np.ndarray],
    sizes: Sequence[int],
    bounds: np.ndarray,
    limit: int,
    out: np.ndarray,
    presence: np.ndarray,
) -> int:
    if _native is None:
        return -1
    return int(
        _native.filtered_view(
            _ptr(xy),
            _ptr(sorted_xy),
            _ptr(order),
            _ptr(keys),
            _ptr(sig),
            _ptr(allowed),
            len(allowed),
            _ptr(spans),
            _ptr(runs),
            int(level),
            [_ptr(v) for v in values],
            [int(s) for s in sizes],
            _ptr(bounds),
            int(limit),
            _ptr(out),
            _ptr(presence),
        )
    )


def filtered_color(
    spans: np.ndarray,
    rows: np.ndarray,
    allow: np.ndarray,
    palette: np.ndarray,
    z: int,
    tx: int,
    ty: int,
    out: np.ndarray,
    order: np.ndarray,
    sig: np.ndarray,
) -> int:
    if _native is None:
        return -1
    return int(
        _native.filtered_color(
            _ptr(spans),
            _ptr(rows),
            _ptr(allow),
            _ptr(palette),
            int(z),
            int(tx),
            int(ty),
            _ptr(out),
            _ptr(order),
            _ptr(sig),
        )
    )


def filter_density(
    spans: np.ndarray | None,
    terms: np.ndarray | None,
    sig: np.ndarray,
    keys: np.ndarray,
    z: int,
    allowed: np.ndarray,
    color: np.ndarray,
    out: np.ndarray,
) -> int:
    if _native is None:
        return -1
    return int(
        _native.filter_density(
            _ptr(spans),
            _ptr(terms),
            _ptr(sig),
            _ptr(keys),
            len(keys),
            int(z),
            _ptr(allowed),
            _ptr(color),
            _ptr(out),
        )
    )
