"""Extended-wavelength MOS calibration following msaexp (DJA), for the opt-in
``[nirspec.stage2].msaexp_extended`` feature.

The CRDS flats, photom and wavelengthrange stop at the nominal grating ranges
(PRISM 0.6-5.3 um, G395M 2.87-5.27 um, G235M 1.66-3.17 um, ...), while the detectors
record first-order light beyond them. msaexp (G. Brammer, used for the DJA spectra)
replaces the spectral part of the CRDS calibration by a single empirical sensitivity
curve per grating/filter, derived from CALSPEC standards, that covers the extended
range. This module ports that scheme:

1. Spec2 runs with extended reference files built from the active CRDS files
   (cached under ``$CAMPFIRE_ROOT/cache``):

   * ``wavelengthrange``: the ``EXTENDED_RANGES`` limits;
   * ``fflat``: each quadrant's fast-variation table replaced by a constant
     (``FFLAT_FILL``); the per-shutter images are kept;
   * ``sflat``: SCI set to 1, the NO_FLAT_FIELD DQ bit cleared, the fast-variation
     table replaced by a constant (``SFLAT_FILL``);
   * ``dflat``: the first / last image planes repeated at the range limits and the
     fast-variation table set to 1 (the pixel-to-pixel images are kept);
   * ``photom``: relative response 1 over the extended range.

   The constants are msaexp's: with them, the sensitivity curves give fluxes in the
   units of the default calibration.
2. Each calibrated slit is multiplied by ``1 / sensitivity(lambda)``
   (``apply_sensitivity``), with msaexp's NRS2-to-NRS1 and MSA-quadrant corrections;
   pixels without sensitivity become NaN.

3. Hybrid (``merge_with_crds``): Spec2 also runs with the default CRDS references
   on the same widened range. Inside the CRDS range every pixel keeps its CRDS
   calibration unchanged; beyond each end the msaexp-calibrated pixels are kept,
   scaled by the CRDS / msaexp ratio at that end, so only the shape of the msaexp
   curve is used there. (The full msaexp curve fitted the UNCOVER photometry of a
   PRISM test spectrum worse than CRDS: rms 5.6% against 3.2%.)

Not ported: msaexp's ``extend_pathloss`` / ``extend_barshadow``. CAMPFIRE skips the
bar-shadow step, and the in-flight path-loss table (``pathloss_0010``) already spans
0.6-6.0 um; msaexp's extension resets the table start to 0.55 um, which on that table
would shift it by 0.05 um. Fixed-slit sources are left on the default calibration.

Source: msaexp ``pipeline_extended.py`` (``EXTENDED_RANGES``, ``extend_wavelengthrange``,
``extend_quad_fflat``, ``extend_sflat``, ``extend_dflat``, ``extend_photom``) and
``utils/general.py`` (``slit_extended_flux_calibration``), github.com/gbrammer/msaexp
commit 60183c7, MIT license (c) 2022 Gabe Brammer. The ``data/msaexp_sensitivity_*_001.fits``
curves are copied unchanged from ``msaexp/data/extended_sensitivity`` at that commit.
The reference files are rewritten here with astropy instead of ``jwst.datamodels``.
"""

import os

import numpy as np
from astropy.io import fits
from astropy.table import Table

from campfire_pipeline.common.io import log

# Extended limits (um) by "<FILTER>_<GRATING>" (msaexp EXTENDED_RANGES).
EXTENDED_RANGES = {
    "F070LP_G140M": [0.6, 3.3],
    "F100LP_G140M": [0.9, 3.3],
    "F170LP_G235M": [1.5, 5.3],
    "F290LP_G395M": [2.6, 5.6],
    "F070LP_G140H": [0.6, 3.3],
    "F100LP_G140H": [0.9, 3.3],
    "F170LP_G235H": [1.5, 5.3],
    "F290LP_G395H": [2.6, 5.6],
    "CLEAR_PRISM": [0.5, 5.6],
}

# msaexp's fill values for the flattened flat tables (see the module docstring).
FFLAT_FILL = 2.0e20
SFLAT_FILL = 5.0e-10
SFLAT_MAX_NELEM = 50000  # longer S-flat tables are resampled to 1024 samples (msaexp)
DFLAT_NELEM = 1024
NO_FLAT_FIELD = 2**18
DO_NOT_USE = 1

# Version of the construction, part of every cached filename.
_VERSION = 3  # 3: S-flat DO_NOT_USE cleared with NO_FLAT_FIELD

_FFLAT_TABLE_HDUS = (5, 10, 15, 20)
_SFLAT_TABLE_HDU = 5


def config_key(grating, filt):
    """``EXTENDED_RANGES`` key of a grating / filter (``CLEAR_PRISM``, ``F290LP_G395M``)."""
    return f"{filt.upper()}_{grating.upper()}"


def full_dflat_range():
    """Wavelength range of the extended D-flat: the union of ``EXTENDED_RANGES``."""
    lo = min(r[0] for r in EXTENDED_RANGES.values())
    hi = max(r[1] for r in EXTENDED_RANGES.values())
    return [lo, hi]


def _logspace(full_range, n):
    return np.logspace(*np.log10(full_range), n)


def _constant_table(slit_names, nelem, full_range, value):
    """One row per slit name: a log-spaced wavelength grid and a constant ``value``."""
    wave = _logspace(full_range, nelem).astype(np.float32)
    n = len(slit_names)
    return Table({
        "slit_name": slit_names,
        "nelem": np.full(n, nelem, dtype=np.int32),
        "wavelength": np.tile(wave, (n, 1)),
        "data": np.full((n, nelem), value, dtype=np.float32),
        "error": np.full((n, nelem), value * 1.0e-5, dtype=np.float32),
    })


def _replace_hdu(hdul, num, new):
    """Put ``new`` at ``hdul[num]`` with the old HDU's EXTNAME and EXTVER: jwst reads the
    four MOS F-flat quadrants by EXTVER (1-4)."""
    old = hdul[num].header
    for key in ("EXTNAME", "EXTVER"):
        if key in old:
            new.header[key] = old[key]
    hdul[num] = new


def extend_wavelengthrange(src_path, out_path, ranges=EXTENDED_RANGES):
    """Write ``src_path`` (a wavelengthrange ASDF) with the ``ranges`` limits."""
    import asdf

    with asdf.open(src_path) as af:
        selectors = af["waverange_selector"]
        for key, (lo, hi) in ranges.items():
            if key not in selectors:
                raise KeyError(f"{key} not in waverange_selector of {os.path.basename(src_path)}")
            af["wavelengthrange"][selectors.index(key)] = [lo * 1.0e-6, hi * 1.0e-6]
        af["meta"]["description"] = "Extended wavelength ranges (msaexp EXTENDED_RANGES)"
        af.write_to(out_path)


def extend_quad_fflat(src_path, out_path, full_range):
    """Write an MOS F-flat whose four fast-variation tables are the constant ``FFLAT_FILL``
    on ``full_range`` (same number of samples); the quadrant images are kept."""
    with fits.open(src_path) as hdul:
        out = fits.HDUList([hdu.copy() for hdu in hdul])
    for num in _FFLAT_TABLE_HDUS:
        tab = Table(out[num].data)
        nelem = len(tab["wavelength"][0])
        _replace_hdu(out, num, fits.table_to_hdu(
            _constant_table(list(tab["slit_name"]), nelem, full_range, FFLAT_FILL)))
    out.writeto(out_path, overwrite=True)


def extend_sflat(src_path, out_path, full_range):
    """Write an S-flat with SCI = 1 (ERR 1e-3), the NO_FLAT_FIELD DQ bit cleared (with DO_NOT_USE where the two come
    together: no flat measured), the
    first / last plane wavelengths moved to the ``full_range`` limits, and the
    fast-variation table the constant ``SFLAT_FILL``."""
    with fits.open(src_path) as hdul:
        out = fits.HDUList([hdu.copy() for hdu in hdul])
    out["SCI"].data = np.ones_like(out["SCI"].data)
    out["ERR"].data = np.full_like(out["ERR"].data, 1.0e-3)
    # S-flats from 0224 on mark every pixel without a measurement NO_FLAT_FIELD + DO_NOT_USE (DQ 262145, SCI NaN);
    # msaexp clears only NO_FLAT_FIELD (written for S-flats like 0204), which leaves DO_NOT_USE outside the nominal
    # footprint and blanks e.g. G235M NRS2 beyond 3.62 um. Clear DO_NOT_USE where it comes with NO_FLAT_FIELD.
    dq = out["DQ"].data
    no_flat = (dq & NO_FLAT_FIELD) > 0
    dq = np.where(no_flat, dq & ~np.array(DO_NOT_USE, dtype=dq.dtype), dq)
    out["DQ"].data = (dq & ~np.array(NO_FLAT_FIELD, dtype=dq.dtype)).astype(out["DQ"].data.dtype)
    nplanes = out["SCI"].data.shape[0]
    for key, value in (("FLAT_01", full_range[0]), (f"FLAT_{nplanes:02d}", full_range[-1])):
        if key in out["SCI"].header:
            out["SCI"].header[key] = value
    planes = out["WAVELENGTH"].data
    planes["wavelength"][0] = full_range[0]
    planes["wavelength"][-1] = full_range[-1]
    tab = Table(out[_SFLAT_TABLE_HDU].data)
    nelem = len(tab["wavelength"][0])
    if nelem > SFLAT_MAX_NELEM:
        nelem = 1024
    _replace_hdu(out, _SFLAT_TABLE_HDU, fits.table_to_hdu(
        _constant_table(list(tab["slit_name"]), nelem, full_range, SFLAT_FILL)))
    out.writeto(out_path, overwrite=True)


def extend_dflat(src_path, out_path, full_range):
    """Write a D-flat with its last (first) image plane repeated at the red (blue)
    ``full_range`` limit when the cube stops short of it, and the fast-variation table
    set to 1 on ``full_range`` (``DFLAT_NELEM`` samples)."""
    with fits.open(src_path) as hdul:
        out = fits.HDUList([hdu.copy() for hdu in hdul])
    waves = [float(w) for w in np.asarray(out["WAVELENGTH"].data["wavelength"]).ravel()]
    cube = out["SCI"].data
    if waves[-1] < full_range[1]:
        waves.append(full_range[1])
        cube = np.concatenate([cube, cube[-1:]], axis=0)
    if waves[0] > full_range[0]:
        waves.insert(0, full_range[0])
        cube = np.concatenate([cube[:1], cube], axis=0)
    out["SCI"].data = cube
    hdr = out["SCI"].header
    for key in [k for k in hdr if k.startswith("PFLAT_")]:
        del hdr[key]
    hdr["N_PFLAT"] = (len(waves), "Number of monochromatic flats in the p-flat cube")
    for i, w in enumerate(waves):
        hdr[f"PFLAT_{i + 1}"] = (w, "pflat wavelength (micron)")
    wtab = fits.BinTableHDU(Table({"wavelength": np.array(waves, dtype=np.float32)}))
    wtab.columns["wavelength"].unit = "micrometer"
    _replace_hdu(out, out.index_of("WAVELENGTH"), wtab)
    fast = Table(out["FAST_VARIATION"].data)
    n = len(fast)
    new = fits.table_to_hdu(Table({
        "slit_name": list(fast["slit_name"]),
        "nelem": np.full(n, DFLAT_NELEM, dtype=np.int32),
        "wavelength": np.tile(_logspace(full_range, DFLAT_NELEM).astype(np.float32), (n, 1)),
        "data": np.ones((n, DFLAT_NELEM), dtype=np.float32),
    }))
    _replace_hdu(out, out.index_of("FAST_VARIATION"), new)
    out.writeto(out_path, overwrite=True)


def extend_photom(src_path, out_path, ranges=EXTENDED_RANGES):
    """Write an MOS photom whose rows for ``ranges`` have relative response 1 on a
    log-spaced grid over the extended limits (msaexp: ``nelem`` = column length - 4)."""
    with fits.open(src_path) as hdul:
        out = fits.HDUList([hdu.copy() for hdu in hdul])
    tab = out[1].data
    nfull = tab["wavelength"].shape[1]
    nelem = nfull - 4
    for key, wrange in ranges.items():
        filt, grating = key.split("_")
        rows = (np.char.strip(tab["grating"]) == grating) & (np.char.strip(tab["filter"]) == filt)
        if not rows.any():
            continue
        wgrid = np.zeros(nfull, dtype=np.float32)
        wgrid[:nelem] = _logspace(wrange, nelem)
        for i in np.where(rows)[0]:
            tab["nelem"][i] = nelem
            tab["wavelength"][i] = wgrid
            tab["relresponse"][i] = (wgrid > 0).astype(np.float32)
    out.writeto(out_path, overwrite=True)


# ---------------------------------------------------------------------------
# Sensitivity curves
# ---------------------------------------------------------------------------

def sensitivity_path(grating, filt, version="001"):
    """Path of the packaged msaexp sensitivity curve for a grating / filter, or None."""
    from pathlib import Path

    path = Path(__file__).parent.parent / "data" / f"msaexp_sensitivity_{grating}_{filt}_{version}.fits".lower()
    return str(path) if path.exists() else None


def phot_correction(wave, sens, detector, quadrant=None, quadrant_correction=True, threshold=0.0):
    """msaexp's flux calibration of an extended-reference slit: ``1 / sensitivity``.

    Parameters
    ----------
    wave : ndarray
        Wavelengths (um) of the slit pixels.
    sens : `~astropy.table.Table`
        Sensitivity table (``wavelength``, ``sensitivity``, optional ``nrs1_nrs2`` and
        ``q1``-``q4``).
    detector : str
        ``NRS1`` or ``NRS2``; NRS2 is scaled to NRS1 with ``nrs1_nrs2``.
    quadrant : int or None
        MSA quadrant (1-4); quadrants 1-3 get the ``q<N>`` correction if present
        (msaexp applies none to quadrant 4).
    threshold : float
        Pixels with sensitivity below ``threshold`` x its maximum become NaN; 0 keeps
        every pixel with a positive sensitivity (the DJA setting).

    Returns
    -------
    ndarray
        Factor to multiply the slit data by (NaN where there is no calibration).
    """
    s = np.asarray(sens["sensitivity"], float).copy()
    if detector.upper() == "NRS2" and "nrs1_nrs2" in sens.colnames:
        s /= np.asarray(sens["nrs1_nrs2"], float)
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = 1.0 / np.interp(wave, sens["wavelength"], s, left=np.nan, right=np.nan)
        qc = f"q{quadrant}" if quadrant is not None else None
        if quadrant_correction and qc in sens.colnames and quadrant < 4:
            corr = corr / np.interp(wave, sens["wavelength"], sens[qc], left=np.nan, right=np.nan)
    corr[~np.isfinite(corr)] = 0
    valid = corr > 0
    if threshold > 0 and valid.sum() > 1:
        max_sens = np.nanmax(1.0 / corr[valid])
        corr[corr >= 1.0 / (max_sens * threshold)] = np.nan
    corr[~valid] = np.nan
    return corr


def apply_sensitivity(cal_file, threshold=0.0):
    """Multiply every slit of a Spec2 ``cal`` product by its ``phot_correction``.

    ``data`` and ``err`` are scaled by the factor, the variances by its square.
    Stamps ``CFMSXSEN`` (the curve file) in the primary header. Returns the number of
    slits calibrated.
    """
    from jwst.datamodels import MultiSlitModel

    with MultiSlitModel(cal_file) as model:
        grating = model.meta.instrument.grating
        filt = model.meta.instrument.filter
        detector = model.meta.instrument.detector
        path = sensitivity_path(grating, filt)
        if path is None:
            raise FileNotFoundError(f"msaexp_extended: no sensitivity curve for {grating}/{filt}")
        sens = Table.read(path)
        n = 0
        for slit in model.slits:
            wave = np.asarray(slit.wavelength, float)
            if wave.shape != slit.data.shape or not np.any(np.isfinite(wave) & (wave > 0)):
                raise ValueError(f"msaexp_extended: slit {slit.name} of {cal_file} has no wavelength array")
            corr = phot_correction(wave, sens, detector, quadrant=slit.quadrant, threshold=threshold)
            slit.data = slit.data * corr
            slit.err = slit.err * corr
            for var in ("var_poisson", "var_rnoise", "var_flat"):
                arr = getattr(slit, var, None)
                if arr is not None and np.shape(arr) == slit.data.shape:
                    setattr(slit, var, arr * corr**2)
            n += 1
        model.save(cal_file)
    with fits.open(cal_file, mode="update") as hdul:
        hdul[0].header["CFMSXSEN"] = (os.path.basename(path), "msaexp extended sensitivity curve")
        hdul.flush()
    return n


HYBRID_NMATCH = 5  # dispersion pixels at each CRDS edge used to match the msaexp curve
HYBRID_K_RANGE = (0.7, 1.4)  # expected CRDS / msaexp ratio at the edges (msaexp curves track CRDS to ~10%)


def edge_factors(crds, ext, wave, nmatch=HYBRID_NMATCH):
    """Ratio CRDS / msaexp calibration at the blue and red ends of the CRDS coverage.

    Both inputs are the same counts calibrated two ways, so their ratio is the ratio of
    the calibrations, free of noise. The factor at each edge is the median ratio over the
    pixels within ``nmatch`` dispersion pixels of the last CRDS-calibrated wavelength.

    Returns
    -------
    tuple
        ``(lam_blue, lam_red, k_blue, k_red)``: the CRDS limits (um) and the factors;
        all NaN when the slit has no CRDS-calibrated pixel.
    """
    crds = np.asarray(crds, float)
    ext = np.asarray(ext, float)
    wave = np.asarray(wave, float)
    has_crds = np.isfinite(crds) & np.isfinite(wave) & (wave > 0)
    if not has_crds.any():
        return np.nan, np.nan, np.nan, np.nan
    lam_blue, lam_red = wave[has_crds].min(), wave[has_crds].max()
    dlam = np.nanmedian(np.abs(np.diff(wave, axis=-1)))
    width = nmatch * dlam
    both = has_crds & np.isfinite(ext) & (ext != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = crds / ext
    blue = both & (wave <= lam_blue + width)
    red = both & (wave >= lam_red - width)
    k_blue = np.median(ratio[blue]) if blue.any() else np.nan
    k_red = np.median(ratio[red]) if red.any() else np.nan
    return lam_blue, lam_red, k_blue, k_red


def merge_with_crds(cal_file, crds_file, nmatch=HYBRID_NMATCH):
    """Hybrid calibration: CRDS inside its range, the msaexp curve beyond it.

    ``cal_file`` is the msaexp-calibrated product (``apply_sensitivity`` done) and
    ``crds_file`` the same exposure run with the default CRDS references and the same
    widened wavelength range, so the slits share their pixels. Inside the CRDS range
    every slit array (``data``, ``err``, ``dq``, variances) is taken from ``crds_file``,
    unchanged. Beyond each end the msaexp-calibrated pixels are kept, scaled by the
    CRDS / msaexp ratio at that end (``edge_factors``), so the spectrum continues
    without a step. ``cal_file`` is rewritten; stamps ``CFMSXHYB`` in its primary
    header.

    Returns
    -------
    list of tuple
        ``(slit name, lam_blue, lam_red, k_blue, k_red, n_extended)`` per slit.
    """
    from jwst.datamodels import MultiSlitModel

    rows = []
    with MultiSlitModel(cal_file) as model, MultiSlitModel(crds_file) as ref:
        if len(model.slits) != len(ref.slits):
            raise ValueError(f"msaexp_extended: {cal_file} has {len(model.slits)} slits, "
                             f"{crds_file} has {len(ref.slits)}")
        for slit, rslit in zip(model.slits, ref.slits):
            if slit.name != rslit.name or slit.data.shape != rslit.data.shape:
                raise ValueError(f"msaexp_extended: slit {slit.name} {slit.data.shape} does not "
                                 f"match CRDS slit {rslit.name} {rslit.data.shape}")
            wave = np.asarray(slit.wavelength, float)
            both = np.isfinite(wave) & np.isfinite(rslit.wavelength)
            if not np.allclose(wave[both], np.asarray(rslit.wavelength)[both], rtol=0, atol=1e-6):
                raise ValueError(f"msaexp_extended: slit {slit.name} wavelengths differ between runs")
            lam_blue, lam_red, k_blue, k_red = edge_factors(rslit.data, slit.data, wave, nmatch)
            beyond_blue = np.isfinite(wave) & (wave < lam_blue)
            beyond_red = np.isfinite(wave) & (wave > lam_red)
            inside = ~(beyond_blue | beyond_red)
            for k, name, side in ((k_blue, "blue", beyond_blue), (k_red, "red", beyond_red)):
                if side.any() and not (HYBRID_K_RANGE[0] <= k <= HYBRID_K_RANGE[1]):
                    log(f"WARNING msaexp_extended: slit {slit.name} {name} edge factor {k:.3f} outside "
                        f"{HYBRID_K_RANGE} (CRDS and msaexp calibrations should agree to ~10%)")
            scale = np.ones_like(wave)
            scale[beyond_blue] = k_blue
            scale[beyond_red] = k_red
            scale[inside] = np.nan  # placeholder, replaced by the CRDS values below
            for attr, power in (("data", 1), ("err", 1), ("var_poisson", 2),
                                ("var_rnoise", 2), ("var_flat", 2)):
                arr = getattr(slit, attr, None)
                rarr = getattr(rslit, attr, None)
                if arr is None or rarr is None or np.shape(arr) != wave.shape:
                    continue
                out = np.asarray(arr, float) * scale**power
                out[inside] = np.asarray(rarr, float)[inside]
                setattr(slit, attr, out.astype(np.asarray(arr).dtype))
            dq = np.array(slit.dq)
            dq[inside] = np.asarray(rslit.dq)[inside]
            slit.dq = dq
            n_ext = int(np.isfinite(slit.data[beyond_blue | beyond_red]).sum())
            rows.append((slit.name, lam_blue, lam_red, k_blue, k_red, n_ext))
        model.save(cal_file)
    with fits.open(cal_file, mode="update") as hdul:
        hdul[0].header["CFMSXHYB"] = (True, "CRDS calibration, msaexp curve beyond its edges")
        hdul.flush()
    return rows


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _crds_params(hdr):
    return {
        "INSTRUME": "NIRSPEC",
        "DETECTOR": hdr.get("DETECTOR", "NRS1"),
        "EXP_TYPE": hdr.get("EXP_TYPE", "NRS_MSASPEC"),
        "FILTER": hdr.get("FILTER"),
        "GRATING": hdr.get("GRATING"),
        "DATE-OBS": hdr.get("DATE-OBS", "2023-01-01"),
        "TIME-OBS": hdr.get("TIME-OBS", "00:00:00"),
    }


def build_references(rate_files):
    """Build (and cache) the extended reference files for the MOS configs in *rate_files*.

    Run serially in the orchestrator, before the parallel dispatch, so the cache
    writes never race. Returns ``{(detector, grating, filter): {'wavelengthrange',
    'fflat', 'sflat', 'dflat', 'photom'}}`` of absolute paths; configs without an
    ``EXTENDED_RANGES`` entry or a sensitivity curve are left out (they run on the
    default calibration).
    """
    import crds

    from campfire_pipeline.config import _get_campfire_root

    cache_dir = os.path.join(_get_campfire_root(), "cache")
    os.makedirs(cache_dir, exist_ok=True)
    result = {}
    for rate_file in rate_files:
        hdr = fits.getheader(rate_file)
        det, grating, filt = (str(hdr.get(k, "")).strip() for k in ("DETECTOR", "GRATING", "FILTER"))
        key = (det, grating, filt)
        if key in result:
            continue
        ckey = config_key(grating, filt)
        if ckey not in EXTENDED_RANGES or sensitivity_path(grating, filt) is None:
            log(f"msaexp_extended: {grating}/{filt} not extended (no range or sensitivity curve)")
            continue
        reftypes = ["wavelengthrange", "fflat", "sflat", "dflat", "photom"]
        refs = crds.getreferences(_crds_params(hdr), reftypes=reftypes, observatory="jwst")
        entry = {}
        for reftype in reftypes:
            src = refs.get(reftype, "")
            if not src or "N/A" in src.upper():
                raise FileNotFoundError(f"CRDS returned no {reftype} for {det}/{grating}/{filt}")
            stem, ext = os.path.splitext(os.path.basename(src))
            tag = ckey.lower() if reftype in ("fflat", "sflat") else "all"
            out = os.path.join(cache_dir, f"msaexp_ext_v{_VERSION}_{tag}_{stem}{ext}")
            if not os.path.exists(out):
                tmp = out + f".tmp{os.getpid()}"
                if reftype == "wavelengthrange":
                    extend_wavelengthrange(src, tmp)
                elif reftype == "fflat":
                    extend_quad_fflat(src, tmp, EXTENDED_RANGES[ckey])
                elif reftype == "sflat":
                    extend_sflat(src, tmp, EXTENDED_RANGES[ckey])
                elif reftype == "dflat":
                    extend_dflat(src, tmp, full_dflat_range())
                else:
                    extend_photom(src, tmp)
                os.replace(tmp, out)
                log(f"msaexp_extended: wrote {os.path.basename(out)}")
            entry[reftype] = out
        result[key] = entry
        log(f"msaexp_extended: {det}/{grating}/{filt} -> {EXTENDED_RANGES[ckey]} um")
    return result
