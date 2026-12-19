## Problem

In the extended (msaexp) calibration mode, `extend_sflat` writes an S-flat that covers the full detector. It follows
msaexp's rule: clear the `NO_FLAT_FIELD` DQ bit and set SCI to 1 where the CRDS S-flat has no measurement. S-flats
from `jwst_nirspec_sflat_0224` on (context jwst_1614) mark every unmeasured pixel `NO_FLAT_FIELD + DO_NOT_USE`
(DQ 262145) with SCI NaN. msaexp's rule was written for the older S-flats (0204), which set `NO_FLAT_FIELD` alone.
With 0224, `DO_NOT_USE` survives, and `flat_field` blanks these pixels in the calibrated data.

Case: A2744-45924 (8204 G235M, `pl0010_msx`). The slit reaches NRS2 columns >= 1808 at 3.62 um. All 6456 pixels
there have SCI NaN and DQ `DO_NOT_USE + NO_FLAT_FIELD + UNRELIABLE_FLAT`, from planes 10-11 (3.10, 3.26 um) of
S-flat 0224. The extended spectrum has a hole at 3.62-3.85 um. The DJA slitlets of the same data used
`sflat_0204_ext`, where these pixels are finite with DQ 0.

## Fix

`pipeline/campfire_pipeline/nirspec/msaexp_extended.py:164-165`: clear `DO_NOT_USE` where it comes with
`NO_FLAT_FIELD`. A `DO_NOT_USE` without `NO_FLAT_FIELD` stays (a bad pixel the flat measured).

```python
    no_flat = (dq & NO_FLAT_FIELD) > 0
    dq = np.where(no_flat, dq & ~np.array(DO_NOT_USE, dtype=dq.dtype), dq)
```

`msaexp_extended.py:79`: `_VERSION = 3` (was 2), so the cached extended S-flats are rebuilt and old cache files
are not reused.

## Tests

New `test_extend_sflat_clears_do_not_use_only_with_no_flat_field` (`pipeline/tests/test_msaexp_extended.py`): DQ
`[[NO_FLAT_FIELD + DO_NOT_USE, DO_NOT_USE], [NO_FLAT_FIELD, 4]]` must become `[[0, 1], [0, 4]]`, with the DQ dtype
kept. `test_extend_sflat` now expects DQ 0 for its `NO_FLAT_FIELD + DO_NOT_USE` input (it expected the old rule).

Before (`extend` fde3dcc2 code, branch tests):

```
FAILED t_sflat.py::test_extend_sflat - assert np.False_
FAILED t_sflat.py::test_extend_sflat_clears_do_not_use_only_with_no_flat_field
2 failed, 9 passed
```

After: `11 passed`.

Full suite (`pipeline/tests`, jwst 3.0.0, numpy 2.5.5): before (`extend`) 1257 passed, 3 failed; after 1258 passed,
3 failed. The same 3 fail on both and do not touch this code: `test_layout.py::test_cross_package_agreement`
(module missing in the local env), `test_layout_212.py::test_deploy_resolve_obs_dir_has_nirspec_segment`,
`test_nircam_mosaic_golden.py::test_combine_path_matches_golden`.

## Effect

![g235m_sflat](https://raw.githubusercontent.com/ivolabbe/campfire/pr-notes/pr_notes/sflat_no_flat_dnu/g235m_sflat_before_after.png)

Both G235M groups of A2744-45924 (two nods each), `pl0010_msx`, stage 2a + 2b + 3 from the same rate files. Before
and after differ only in the S-flat (both at stage-3 resample pixfrac 0.75). Each spectrum is scaled to the UNCOVER
photometry with one factor; the lower panels show 100 ln(phot / spectrum) per NIRCam band (F070W excluded).

| group | finite pixels 3.62-3.85 um | photometry rms | F360M residual |
|---|---|---|---|
| y+07 before | 1 % | 8.2 % | -18.6 % |
| y+07 after | 100 % | 4.7 % | +9.4 % |
| y-13 before | 1 % | 7.6 % | -18.0 % |
| y-13 after | 100 % | 4.3 % | +9.9 % |

The residuals of F200W-F300M drop from about +5 % to about 0 %: with the hole, the low F360M synthetic flux pulled
the single scale factor down.

## Not validated

- Only G235M was rerun. PRISM and G395M extended spectra of this source have no gaps inside their coverage. Their
  S-flats may still hold `NO_FLAT_FIELD + DO_NOT_USE` pixels, so their outputs can change (pixels that were blank
  now get data with a flat of 1). Not measured.
- The F360M residual after the fix (+9-10 %, spectrum below the photometry at 3.4-3.85 um) is not traced.
- Only S-flat 0224 was checked for this DQ pattern; other S-flats of the same context were not.
- Standard (non-extended) processing does not call `extend_sflat` and is unchanged.
