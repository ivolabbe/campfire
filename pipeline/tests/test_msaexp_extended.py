"""msaexp-style extended calibration (``nirspec/msaexp_extended.py``).

Synthetic reference files stand in for the CRDS ones; the numbers checked are the
msaexp constructions (constant flat tables, unit S-flat, repeated D-flat planes,
unit relative response) and the ``1 / sensitivity`` calibration.
"""
import numpy as np
import pytest
from astropy.io import fits
from astropy.table import Table
from campfire_pipeline.nirspec import msaexp_extended as mx


def _sens():
    w = np.linspace(0.5, 5.6, 52)
    s = np.where(w < 5.5, 2.0, 0.0)
    return Table({"wavelength": w, "sensitivity": s, "nrs1_nrs2": np.full(w.size, 0.5),
                  "q1": np.full(w.size, 4.0)})


def test_phot_correction_nrs1_nrs2_quadrant_and_mask():
    sens = _sens()
    wave = np.array([[1.0, 3.0, 5.55, 6.0]])
    c1 = mx.phot_correction(wave, sens, "NRS1")
    np.testing.assert_allclose(c1[0, :2], 0.5)
    assert np.isnan(c1[0, 2]) and np.isnan(c1[0, 3])  # zero sensitivity, outside the table
    c2 = mx.phot_correction(wave, sens, "NRS2")
    np.testing.assert_allclose(c2[0, :2], 0.25)  # sensitivity / nrs1_nrs2 -> 4, factor 1/4
    cq = mx.phot_correction(wave, sens, "NRS1", quadrant=1)
    np.testing.assert_allclose(cq[0, :2], 0.125)  # extra 1 / q1
    c4 = mx.phot_correction(wave, sens, "NRS1", quadrant=4)  # msaexp: no quadrant-4 term
    np.testing.assert_allclose(c4[0, :2], 0.5)


def _photom(path):
    n = 10
    rows = []
    for grat, filt, lo, hi in [("PRISM", "CLEAR", 0.6, 5.3), ("G395M", "F290LP", 2.88, 5.2),
                               ("G395H", "F290LP", 2.88, 5.2)]:
        w = np.zeros(n, "float32"); w[:6] = np.linspace(lo, hi, 6)
        r = np.zeros(n, "float32"); r[:6] = 0.9
        rows.append((filt, grat, 1.0, 0.0, 6, w, r, np.zeros(n, "float32")))
    t = Table(rows=rows, names=["filter", "grating", "photmj", "uncertainty", "nelem", "wavelength",
                                "relresponse", "reluncertainty"])
    fits.HDUList([fits.PrimaryHDU(), fits.table_to_hdu(t)]).writeto(path)


def test_extend_photom(tmp_path):
    src, out = tmp_path / "p.fits", tmp_path / "pe.fits"
    _photom(src)
    mx.extend_photom(src, out, ranges={"CLEAR_PRISM": [0.5, 5.6], "F290LP_G395M": [2.6, 5.6]})
    t = fits.getdata(out, 1)
    for i, (lo, hi) in ((0, (0.5, 5.6)), (1, (2.6, 5.6))):
        n = t["nelem"][i]
        assert n == 6  # column length - 4
        np.testing.assert_allclose(t["wavelength"][i][[0, n - 1]], [lo, hi], rtol=1e-6)
        np.testing.assert_allclose(t["relresponse"][i][:n], 1.0)
    np.testing.assert_allclose(t["relresponse"][2][:6], 0.9)  # G395H not in ranges: unchanged


def _flat_table(nrow, n, error=True):
    cols = {"slit_name": [f"S{i}" for i in range(nrow)], "nelem": np.full(nrow, n, "int32"),
            "wavelength": np.tile(np.linspace(1, 5, n).astype("float32"), (nrow, 1)),
            "data": np.full((nrow, n), 3.0, "float32")}
    if error:
        cols["error"] = np.zeros((nrow, n), "float32")
    h = fits.table_to_hdu(Table(cols))
    h.header["EXTNAME"] = "FAST_VARIATION"
    return h


def test_extend_quad_fflat(tmp_path):
    hdus = [fits.PrimaryHDU()]
    for q in range(4):
        hdus += [fits.ImageHDU(np.full((2, 3, 3), 7.0, "float32"), name="SCI", ver=q + 1),
                 fits.ImageHDU(name="DQ", ver=q + 1), fits.ImageHDU(name="ERR", ver=q + 1),
                 fits.BinTableHDU(Table({"wavelength": [1.0, 2.0]}), name="WAVELENGTH", ver=q + 1),
                 _flat_table(1, 20)]
        hdus[-1].header["EXTVER"] = q + 1
    src, out = tmp_path / "f.fits", tmp_path / "fe.fits"
    fits.HDUList(hdus).writeto(src)
    mx.extend_quad_fflat(src, out, [0.5, 5.6])
    with fits.open(out) as h:
        for num in (5, 10, 15, 20):
            t = h[num].data
            assert h[num].name == "FAST_VARIATION" and t["nelem"][0] == 20
            assert h[num].header["EXTVER"] == num // 5  # jwst reads the quadrants by EXTVER
            np.testing.assert_allclose(t["data"][0], mx.FFLAT_FILL)
            np.testing.assert_allclose(t["wavelength"][0][[0, -1]], [0.5, 5.6], rtol=1e-6)
        np.testing.assert_allclose(h[1].data, 7.0)  # quadrant images kept


def test_extend_sflat(tmp_path):
    sci = fits.ImageHDU(np.full((3, 4, 4), 0.8, "float32"), name="SCI")
    for k, w in enumerate([0.7, 2.0, 5.3], 1):
        sci.header[f"FLAT_{k:02d}"] = w
    dq = fits.ImageHDU(np.full((3, 4, 4), 2**18 | 1, "uint32"), name="DQ")
    planes = fits.BinTableHDU(Table({"wavelength": np.array([0.7, 2.0, 5.3], "float32")}), name="WAVELENGTH")
    src, out = tmp_path / "s.fits", tmp_path / "se.fits"
    fits.HDUList([fits.PrimaryHDU(), sci, dq, fits.ImageHDU(np.zeros((3, 4, 4), "float32"), name="ERR"),
                  planes, _flat_table(2, 30, error=False)]).writeto(src)
    mx.extend_sflat(src, out, [0.5, 5.6])
    with fits.open(out) as h:
        np.testing.assert_allclose(h["SCI"].data, 1.0)
        assert np.all(h["DQ"].data == 0)  # no flat measured (NO_FLAT_FIELD + DO_NOT_USE): both cleared
        assert (h["SCI"].header["FLAT_01"], h["SCI"].header["FLAT_03"]) == (0.5, 5.6)
        np.testing.assert_allclose(h["WAVELENGTH"].data["wavelength"][[0, -1]], [0.5, 5.6], rtol=1e-6)
        np.testing.assert_allclose(h[5].data["data"], mx.SFLAT_FILL)


def test_extend_sflat_clears_do_not_use_only_with_no_flat_field(tmp_path):
    """S-flat 0224 marks pixels without a measurement DQ 262145 (NO_FLAT_FIELD + DO_NOT_USE); a DO_NOT_USE without
    NO_FLAT_FIELD (a flagged pixel) and other bits stay."""
    sci = fits.ImageHDU(np.full((2, 2, 2), 0.8, "float32"), name="SCI")
    for k, w in enumerate([0.7, 5.3], 1):
        sci.header[f"FLAT_{k:02d}"] = w
    dq0 = np.array([[2**18 | 1, 1], [2**18, 2**18 | 1 | 4]], "uint32")
    dq = fits.ImageHDU(np.stack([dq0, dq0]), name="DQ")
    planes = fits.BinTableHDU(Table({"wavelength": np.array([0.7, 5.3], "float32")}), name="WAVELENGTH")
    src, out = tmp_path / "s.fits", tmp_path / "se.fits"
    fits.HDUList([fits.PrimaryHDU(), sci, dq, fits.ImageHDU(np.zeros((2, 2, 2), "float32"), name="ERR"),
                  planes, _flat_table(2, 30, error=False)]).writeto(src)
    mx.extend_sflat(src, out, [0.5, 5.6])
    with fits.open(out) as h:
        np.testing.assert_array_equal(h["DQ"].data[0], [[0, 1], [0, 4]])
        assert (h["DQ"].data.dtype.kind, h["DQ"].data.dtype.itemsize) == ("u", 4)


def test_extend_dflat(tmp_path):
    cube = np.stack([np.full((2, 2), v, "float32") for v in (1.0, 2.0, 3.0)])
    planes = fits.BinTableHDU(Table({"wavelength": np.array([0.6, 3.0, 5.3], "float32")}), name="WAVELENGTH")
    fast = fits.table_to_hdu(Table({"slit_name": ["ANY"], "nelem": [5], "wavelength": [np.linspace(0.5, 6, 5)],
                                    "data": [np.full(5, 0.5)]}))
    fast.header["EXTNAME"] = "FAST_VARIATION"
    src, out = tmp_path / "d.fits", tmp_path / "de.fits"
    fits.HDUList([fits.PrimaryHDU(), fits.ImageHDU(cube, name="SCI"), fits.ImageHDU(np.zeros((2, 2)), name="DQ"),
                  fits.ImageHDU(np.zeros((2, 2)), name="ERR"), planes, fast]).writeto(src)
    mx.extend_dflat(src, out, [0.5, 5.6])
    with fits.open(out) as h:
        np.testing.assert_allclose(h["WAVELENGTH"].data["wavelength"], [0.5, 0.6, 3.0, 5.3, 5.6], rtol=1e-6)
        np.testing.assert_allclose(h["SCI"].data[:, 0, 0], [1, 1, 2, 3, 3])
        assert h["SCI"].header["N_PFLAT"] == 5 and h["SCI"].header["PFLAT_5"] == pytest.approx(5.6)
        np.testing.assert_allclose(h["FAST_VARIATION"].data["data"], 1.0)
        assert h["FAST_VARIATION"].data["nelem"][0] == mx.DFLAT_NELEM


def test_stage1_widening():
    from campfire_pipeline.config import _widen_stage1_ranges_for_msaexp

    cfg = {"override_wavelength_range": {"PRISM": [0.5, 5.6], "G235M": [1.66, 4.0], "G395M": [2.87, 5.5]}}
    out = _widen_stage1_ranges_for_msaexp(cfg)["override_wavelength_range"]
    assert out == {"PRISM": [0.5, 5.6], "G235M": [1.66, 5.3], "G395M": [2.87, 5.6]}
    assert cfg["override_wavelength_range"]["G235M"] == [1.66, 4.0]  # input not modified


def test_packaged_curves():
    for grating, filt in [("PRISM", "CLEAR"), ("G395M", "F290LP"), ("G235M", "F170LP")]:
        path = mx.sensitivity_path(grating, filt)
        assert path is not None
        lo, hi = mx.EXTENDED_RANGES[mx.config_key(grating, filt)]
        w = Table.read(path)["wavelength"]
        assert w.min() <= lo + 0.01 and w.max() >= hi - 0.01


def test_apply_sensitivity(tmp_path):
    datamodels = pytest.importorskip("jwst.datamodels")
    model = datamodels.MultiSlitModel()
    model.meta.instrument.name = "NIRSPEC"
    model.meta.instrument.grating = "PRISM"
    model.meta.instrument.filter = "CLEAR"
    model.meta.instrument.detector = "NRS1"
    slit = datamodels.SlitModel(np.ones((2, 3), "float32"))
    slit.err = np.ones((2, 3), "float32")
    slit.var_rnoise = np.ones((2, 3), "float32")
    slit.wavelength = np.tile(np.array([1.0, 3.0, 5.7], "float32"), (2, 1))
    slit.quadrant = 4
    model.slits.append(slit)
    path = tmp_path / "x_cal.fits"
    model.save(path)
    assert mx.apply_sensitivity(str(path)) == 1
    with datamodels.MultiSlitModel(str(path)) as m:
        s = m.slits[0]
        sens = Table.read(mx.sensitivity_path("PRISM", "CLEAR"))
        expect = 1 / np.interp(3.0, sens["wavelength"], sens["sensitivity"])
        assert s.data[0, 1] == pytest.approx(expect, rel=1e-5)
        assert s.var_rnoise[0, 1] == pytest.approx(expect**2, rel=1e-5)
        assert np.isnan(s.data[0, 2])  # beyond the curve
    assert fits.getheader(path)["CFMSXSEN"] == "msaexp_sensitivity_prism_clear_001.fits"


def test_edge_factors_from_overlap():
    wave = np.tile(np.linspace(5.0, 5.5, 11), (2, 1))  # 0.05 um pixels
    ext = np.full(wave.shape, 2.0)
    crds = np.where(wave <= 5.3 + 1e-9, 2.2, np.nan)  # CRDS 10% higher, stops at 5.3 um
    crds[:, 0] = np.nan  # blue edge at 5.05 um
    lb, lr, kb, kr = mx.edge_factors(crds, ext, wave, nmatch=2)
    assert lb == pytest.approx(5.05) and lr == pytest.approx(5.3)
    assert kb == pytest.approx(1.1) and kr == pytest.approx(1.1)
    lb, lr, kb, kr = mx.edge_factors(np.full(wave.shape, np.nan), ext, wave)
    assert np.isnan([lb, lr, kb, kr]).all()


def test_merge_with_crds_keeps_crds_inside_and_scales_beyond(tmp_path):
    datamodels = pytest.importorskip("jwst.datamodels")
    wave = np.tile(np.linspace(5.0, 5.5, 11, dtype="float32"), (2, 1))
    inside = wave <= 5.3 + 1e-6

    def cal(data, dq):
        model = datamodels.MultiSlitModel()
        slit = datamodels.SlitModel(data.astype("float32"))
        slit.name = "S1"
        slit.err = 0.1 * data.astype("float32")
        slit.var_rnoise = 0.01 * data.astype("float32") ** 2
        slit.dq = dq
        slit.wavelength = wave
        model.slits.append(slit)
        return model

    ext_data = np.where(wave > 5.2, 2.0, 1.0 + wave)  # msaexp shape differs inside
    crds_data = np.where(inside, 2.4, np.nan)  # ratio at the red edge: 2.4 / 2.0
    ext, crds = tmp_path / "x_cal.fits", tmp_path / "x_crdscal.fits"
    cal(ext_data, np.zeros(wave.shape, "uint32")).save(ext)
    cal(crds_data, np.where(inside, 0, 5).astype("uint32")).save(crds)
    rows = mx.merge_with_crds(str(ext), str(crds), nmatch=2)
    name, lb, lr, kb, kr, n_ext = rows[0]
    assert name == "S1" and lr == pytest.approx(5.3, abs=1e-5) and kr == pytest.approx(1.2)
    assert n_ext == 8  # 5.35-5.5 um, two rows
    with datamodels.MultiSlitModel(str(ext)) as m:
        s = m.slits[0]
        np.testing.assert_allclose(s.data[inside], 2.4)  # CRDS values unchanged
        np.testing.assert_allclose(s.data[~inside], 2.4)  # msaexp 2.0 x 1.2
        np.testing.assert_allclose(s.var_rnoise[~inside], 0.01 * 4.0 * 1.44, rtol=1e-5)
        assert (s.dq == 0).all()  # CRDS dq inside, msaexp dq beyond
    assert fits.getheader(ext)["CFMSXHYB"] is True
