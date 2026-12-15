"""Tests for Orrery spatial/raster kernels and native <-> pure-Python parity."""
from __future__ import annotations

import numpy as np

from orrery import _fallback as FB
from orrery import _kernels as K
from orrery.pyramid import VTX, color_for_label, continuous_layer, palette_array


def _sample_data(n: int = 2000, seed: int = 42):
    rng = np.random.default_rng(seed)
    xy = np.ascontiguousarray(rng.uniform(0.05, 0.95, size=(n, 2)), dtype="<f4")
    codes = np.ascontiguousarray(rng.integers(0, 8, size=n), dtype="<u2")
    pal = palette_array([color_for_label(f"type_{i}", i) for i in range(8)])
    vals = np.ascontiguousarray(rng.normal(2.0, 1.0, size=n), dtype="<f4")
    vals[0] = np.nan
    return xy, codes, pal, vals


def test_morton_build_parity_and_monotonicity():
    xy, _, _, _ = _sample_data(3000)
    k_nat = np.empty(len(xy), dtype="<u8")
    o_nat = np.empty(len(xy), dtype="<u4")
    assert K.build(xy, k_nat, o_nat) == 0
    assert np.all(k_nat[:-1] <= k_nat[1:])
    assert np.array_equal(np.sort(o_nat), np.arange(len(xy), dtype="<u4"))

    k_fb = np.empty(len(xy), dtype="<u8")
    o_fb = np.empty(len(xy), dtype="<u4")
    assert FB.build(xy, k_fb, o_fb) == 0
    assert np.array_equal(k_nat, k_fb)
    assert np.array_equal(o_nat, o_fb)


def test_encode_categorical_and_numeric_parity():
    xy, codes, pal, vals = _sample_data(2500)
    keys = np.empty(len(xy), dtype="<u8")
    order = np.empty(len(xy), dtype="<u4")
    K.build(xy, keys, order)

    for leaf in (False, True):
        out_k = np.empty(len(xy), dtype=VTX)
        out_f = np.empty(len(xy), dtype=VTX)
        nk = K.encode(keys, order, xy, pal, codes, None, None, 0, 0, 0, leaf, out_k)
        nf = FB.encode(keys, order, xy, pal, codes, None, None, 0, 0, 0, leaf, out_f)
        assert nk == nf > 0
        assert int(out_k[:nk]["mass"].sum()) == len(xy)
        assert np.array_equal(out_k[:nk]["mass"], out_f[:nf]["mass"])
        assert np.array_equal(out_k[:nk]["row"], out_f[:nf]["row"])
        assert np.max(np.abs(out_k[:nk]["x"].astype(int) - out_f[:nf]["x"].astype(int))) <= 1
        assert np.max(np.abs(out_k[:nk]["y"].astype(int) - out_f[:nf]["y"].astype(int))) <= 1

    (ramp, arr, lo, hi), _ = continuous_layer(vals)
    for leaf in (False, True):
        out_k = np.empty(len(xy), dtype=VTX)
        out_f = np.empty(len(xy), dtype=VTX)
        nk = K.encode_numeric(keys, order, xy, ramp, arr, None, None, 0, 0, 0, leaf, lo, hi, out_k)
        nf = FB.encode_numeric(keys, order, xy, ramp, arr, None, None, 0, 0, 0, leaf, lo, hi, out_f)
        assert nk == nf > 0
        assert int(out_k[:nk]["mass"].sum()) == len(xy)
        assert np.array_equal(out_k[:nk]["mass"], out_f[:nf]["mass"])


def test_select_rows_box_and_polygon_parity():
    xy, _, _, _ = _sample_data(4000)
    bounds = np.array([0.2, 0.2, 0.7, 0.8], dtype="<f8")
    poly = np.array([[0.25, 0.25], [0.65, 0.3], [0.55, 0.75], [0.22, 0.65]], dtype="<f8")

    out_k = np.empty(len(xy), dtype="<u4")
    out_f = np.empty(len(xy), dtype="<u4")
    nk = K.select_rows(xy, None, None, bounds, poly, out_k)
    nf = FB.select_rows(xy, None, None, bounds, poly, out_f)
    assert nk == nf > 100
    assert np.array_equal(out_k[:nk], out_f[:nf])


def test_summarize_and_rasterize_parity():
    xy, codes, pal, _ = _sample_data(1500)
    st_k = np.zeros((8, 6), dtype="<f8")
    nr_k = np.zeros(8, dtype="<u4")
    st_f = np.zeros((8, 6), dtype="<f8")
    nr_f = np.zeros(8, dtype="<u4")
    K.summarize(xy, codes, None, None, st_k, nr_k)
    FB.summarize(xy, codes, None, None, st_f, nr_f)
    assert np.allclose(st_k[:, :5], st_f[:, :5], atol=1e-6)
    assert np.array_equal(nr_k, nr_f)

    keys = np.empty(len(xy), dtype="<u8")
    order = np.empty(len(xy), dtype="<u4")
    K.build(xy, keys, order)
    vtx = np.empty(len(xy), dtype=VTX)
    cnt = K.encode(keys, order, xy, pal, codes, None, None, 0, 0, 0, False, vtx)
    pix_k = np.zeros((256, 256, 3), dtype=np.uint8)
    pix_f = np.zeros((256, 256, 3), dtype=np.uint8)
    assert K.rasterize(pix_k, vtx[:cnt], 0, 0, 256, 1.32, 1.4) == 0
    assert FB.rasterize(pix_f, vtx[:cnt], 0, 0, 256, 1.32, 1.4) == 0
    assert int(np.max(np.abs(pix_k.astype(int) - pix_f.astype(int)))) <= 1


def test_pack8_parity():
    xy, codes, pal, _ = _sample_data(500)
    keys = np.empty(len(xy), dtype="<u8")
    order = np.empty(len(xy), dtype="<u4")
    K.build(xy, keys, order)
    vtx = np.empty(len(xy), dtype=VTX)
    cnt = K.encode(keys, order, xy, pal, codes, None, None, 0, 0, 0, True, vtx)
    buf_k = np.empty((cnt, 8), dtype=np.uint8)
    buf_f = np.empty((cnt, 8), dtype=np.uint8)
    uk, mk = K.pack8(vtx[:cnt], buf_k)
    uf, mf = FB.pack8(vtx[:cnt], buf_f)
    assert uk == uf == 1
    assert mk == mf == cnt
    assert np.array_equal(buf_k, buf_f)
