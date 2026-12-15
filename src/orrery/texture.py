"""Compact hybrid WebP / deflate-point wire packets (Codec 6)."""
from __future__ import annotations

import io
import struct
import zlib
from typing import Any

import numpy as np
from PIL import Image

from . import _kernels as K
from .facets import Predicate, Sparse
from .pyramid import PRECACHE, VTX, Atlas, IndexedFilter

# encoding (u8), edge/4 or bits (u8), count mod 65536 (u16), full mass (u32), payload bytes (u32)
HEADER = struct.Struct("<BBHII")


def compress_webp(rgb: np.ndarray, quality: int, method: int = 0) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="WEBP", quality=int(quality), method=int(method))
    return buf.getvalue()


def put(pix: np.ndarray, vertices: np.ndarray, z: int, offset: tuple[int, int], side: int, factor: float) -> None:
    radius = min(4.8, max(1.1, 1.04 * (side * (1 << z) / 4900.0) ** 0.39))
    if K.rasterize(pix, vertices, offset[0], offset[1], side, factor, radius):
        raise ValueError("Invalid raster bounds")


def rgba(
    vertices: np.ndarray,
    z: int,
    edge: int,
    offset: tuple[int, int] = (0, 0),
    side: int | None = None,
    factor: float = 1.0,
) -> np.ndarray:
    pix = np.zeros((edge, edge, 3), dtype=np.uint8)
    put(pix, vertices, z, offset, side or edge, factor)
    return pix


def prototypes(a: Atlas, by: str, z: int, x: int, y: int, keep: Any = None) -> bytes | None:
    vertices = a.tile(z, x, y, by, keep, individual=True)
    if vertices is None:
        return None
    if not vertices:
        return HEADER.pack(0, 0, 0, 0, 0)
    v = np.frombuffer(vertices, VTX)
    planes = v.view(np.uint8).reshape(-1, VTX.itemsize)[:, :12].T.tobytes()
    payload = zlib.compress(planes, level=1, wbits=-15)
    return HEADER.pack(4, 0, len(v), int(v["mass"].sum()), len(payload)) + payload


def pack_points(v: np.ndarray) -> bytes | None:
    n = len(v)
    buf = np.empty((n, 8), dtype=np.uint8)
    unit, mass = K.pack8(v, buf)
    if not unit:
        return None
    comp = zlib.compressobj(1, zlib.DEFLATED, -15)
    wire = comp.compress(buf.T.tobytes()) + comp.flush()
    return HEADER.pack(2, 0, n & 65535, mass, len(wire)) + wire


def delta(
    a: Atlas,
    by: str,
    z: int,
    x: int,
    y: int,
    keep: Any = None,
    *,
    wide_count: bool = False,
) -> bytes | None:
    lo, hi = a.interval(z, x, y)
    n = hi - lo
    filtered = wide_count and isinstance(keep, Sparse)
    if (n <= 3000 and not filtered) or (n > 56000 and not wide_count) or a.weights is not None or by not in a.columns:
        return None
    order = a.order[lo:hi]
    keys = a.keys[lo:hi]
    if isinstance(keep, IndexedFilter):
        keys, order = keep.block(lo, hi)
        n = len(order)
    elif keep is not None:
        ok = keep[order].astype(bool)
        order = order[ok]
        keys = keys[ok]
        n = len(order)
    if not n:
        return HEADER.pack(0, 0, 0, 0, 0)
    if n <= 3000 and not filtered:
        return None
    bits = min(24 - z, 10)
    mask = (1 << (2 * bits)) - 1
    morton = ((keys >> np.uint64(48 - 2 * z - 2 * bits)) & np.uint64(mask)).astype("<u4")
    deltas = np.diff(morton, prepend=np.uint32(0))
    colors, ids = a.layers[by]
    width = 1 if len(colors) <= 256 else 2
    codes = np.asarray(ids[order], dtype=np.uint8 if width == 1 else "<u2")
    planes = deltas.view(np.uint8).reshape(n, 4).T.tobytes() + codes.view(np.uint8).reshape(n, width).T.tobytes()
    comp = zlib.compressobj(1, zlib.DEFLATED, -15)
    blob = comp.compress(planes) + comp.flush()
    return HEADER.pack(3, bits, n & 65535, n, len(blob)) + blob


def fast_density(a: Atlas, by: str, z: int, x: int, y: int) -> bytes | None:
    lo, hi = a.interval(z, x, y)
    mass = hi - lo
    if mass <= 56000:
        return None
    if by not in a.ordered:
        path = a.root / f"morton_{by}.npy"
        if not path.is_file():
            return None
        a.ordered[by] = np.load(path, mmap_mode="r", allow_pickle=False)
    ordered = a.ordered[by]
    colors = a.layers[by][0]
    if ordered.dtype != np.uint16 or ordered.shape != (a.n,):
        raise ValueError("Color index does not match map")
    pix = np.zeros((256, 256, 3), dtype=np.uint8)
    strength = 1.42
    cell = max(0.0, min(1.0, (1.04 * (256 * (1 << z) / 4900.0) ** 0.39 - 1.1) / 2.2))
    cell = cell * cell * (3.0 - 2.0 * cell)
    if K.density(pix, a.keys[lo:hi], ordered[lo:hi], colors, z, strength, cell):
        raise ValueError("Invalid preordered tile")
    payload = compress_webp(pix, 50)
    return HEADER.pack(1, 64, 0, mass, len(payload)) + payload


def draw_raw(
    a: Atlas,
    by: str,
    z: int,
    x: int,
    y: int,
    keep: Any = None,
    colors: Any = None,
    spatial_mask: Any = None,
) -> list[tuple[np.ndarray, int, int]]:
    def _read(level: int, u: int, v: int) -> np.ndarray:
        if isinstance(keep, Predicate) and colors is None:
            bins = keep.tile(by, level, u, v)
            if bins is not None:
                return bins
        aligned = getattr(a, "aligned", None)
        packed = by in a.packs and keep is None and colors is None and level <= PRECACHE
        if (
            not packed
            and aligned is not None
            and by in a.columns
            and colors is None
            and (keep is None or spatial_mask is not None)
        ):
            lo, hi = a.interval(level, u, v)
            fast = aligned.tile(by, level, u, v, spatial_mask, lo, hi)
            if fast is not None:
                return fast
        raw = a.tile(level, u, v, by, keep, colors)
        return np.frombuffer(raw or b"", VTX)

    wide = not a.point_map and z <= 2 and a.n > 25000 and (by in a.packs or a.n <= 20_000_000 or z >= 1)
    if wide:
        return [(_read(z + 1, 2 * x + i, 2 * y + j), i, j) for j in range(2) for i in range(2)]
    return [(_read(z, x, y), 0, 0)]


def compose(
    a: Atlas,
    by: str,
    z: int,
    x: int,
    y: int,
    keep: Any = None,
    colors: Any = None,
    *,
    tier: int = 0,
    spatial_mask: Any = None,
    uniform: bool = False,
    drawn: dict[tuple[int, int, int], list[tuple[np.ndarray, int, int]]] | None = None,
) -> bytes | None:
    if not uniform and isinstance(keep, Predicate) and by in a.columns and colors is None:
        lo, hi = a.interval(z, x, y)
        if hi - lo > 32768 and z < 14:
            vertices = keep.density(by, z, x, y, lo, hi)
            if not len(vertices):
                return HEADER.pack(0, 0, 0, 0, 0)
            rgb = rgba(vertices, z, 256, factor=1.32 if z < 4 else 1.68)
            payload = compress_webp(rgb, 55)
            return HEADER.pack(1, 64, len(vertices) & 65535, int(vertices["mass"].sum()), len(payload)) + payload

    if (
        not uniform
        and z >= 6
        and tier <= 1
        and by == a.default
        and by in a.columns
        and a.weights is None
        and keep is None
        and colors is None
    ):
        fast = fast_density(a, by, z, x, y)
        if fast:
            return fast

    detail = tier == -1
    if detail:
        if (z >= 5 or isinstance(keep, Sparse)) and colors is None and not a.point_map:
            packet = delta(a, by, z, x, y, keep, wide_count=uniform)
            if packet is not None:
                return packet
        tier = 0

    chunks = drawn.get((z, x, y)) if drawn is not None else None
    if chunks is None:
        chunks = draw_raw(a, by, z, x, y, keep, colors, spatial_mask)
        if drawn is not None:
            drawn[(z, x, y)] = chunks

    count = sum(len(v) for v, _, _ in chunks)
    mass = sum(int(v["mass"].sum()) for v, _, _ in chunks)
    if not count:
        return HEADER.pack(0, 0, 0, 0, 0)

    if len(chunks) == 1 and (not uniform or detail) and (count <= 3000 or (a.point_map and tier == 0)):
        packed = pack_points(chunks[0][0])
        if packed:
            return packed

    if uniform and detail:
        if len(chunks) == 1 and count <= 65535:
            return pack_points(chunks[0][0])
        return None

    wide = len(chunks) == 4
    edge = (
        (512 if z <= 1 else 384 if z <= 4 else 448)
        if not tier
        else (288 if tier == 1 else 224 if tier == 2 else 144)
    )
    if not uniform and not tier and not wide and count > 45000:
        edge = 256
    side = edge // (2 if wide else 1)
    rgb = np.zeros((edge, edge, 3), dtype=np.uint8)
    factor = (side / 256.0) ** 1.1 * (1.32 if z < 4 else 1.68)
    for v, i, j in chunks:
        put(rgb, v, z + int(wide), (i * side, j * side), side, factor)
    q = (74 if z == 0 else 66 if z <= 1 else 54 if z < 5 else 65) if not tier else (50 if tier == 1 else 48 if tier == 2 else 40)
    payload = compress_webp(rgb, q)
    return HEADER.pack(1, edge // 4, count & 65535, mass, len(payload)) + payload
