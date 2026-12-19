## Problem

The optimal extraction (`opt_ext_single_source`, `stage3.py:451` on `main` a7c489fc) weights each pixel by
1 / ERR^2 (`extraction.extract_with_profile(ivw=True)`). ERR holds the Poisson term computed from the data. Where
the source dominates the noise, which is the core of a bright line, the weights follow the true spatial profile of
that column. The extraction uses one median profile for all wavelengths, so any mismatch with the true profile pulls
the estimate down at the line relative to the continuum.

Case: A2744-45924, 8204 G395M (two groups, two nods each), `pl0010_msx`. Halpha line / continuum of the optimal 1D,
relative to the jwst x1d (box sum, no weights):

| group | pixfrac 1 | pixfrac 0.75 |
|---|---|---|
| y-13 | 0.961 | 0.895 |
| y+07 | 0.986 | 0.950 |

The 5 px box gives 0.997-1.006 in all four. Vanilla `extract_with_profile` from `main` reproduces the stored `fnu`
of these products to 3e-7 (`monster/v2/analysis/vanilla_check.py`), so the bias is in the released code. It grows at
pixfrac < 1 because ERR then varies more from pixel to pixel; the drizzle itself conserves the flux (boxes and x1d
agree within 0.5 % between pixfrac 1 and 0.75).

## Fix

Weights "ivm-sky": read noise per pixel plus the Poisson variance of the median sky. Same idea as romancal's
`compute_var_sky` (VAR_RNOISE + VAR_POISSON / data x median(data)), adapted to spectra: the sky is the median of
VAR_POISSON over the rows of each column, because the sky varies with wavelength and the median data level is about
0 after nod subtraction. Neither term depends on the source counts. The error is propagated from the full ERR.

`pipeline/campfire_pipeline/nirspec/extraction.py` new `sky_read_weight_variance`:

```python
    sky = np.nanmedian(var_poisson, axis=0)
    return np.asarray(var_rnoise, dtype=float) + sky[np.newaxis, :]
```

`extraction.py`, `extract_with_profile(..., weight_variance=None)`: with `weight_variance`, the estimate is
sum(P D / Vw) / sum(P^2 / Vw) and the error sqrt(sum((P / Vw)^2 ERR^2)) / sum(P^2 / Vw). Without it, nothing changes.

`stage3.py` (`opt_ext_single_source`): builds the weight variance from the s2d `VAR_RNOISE` and `VAR_POISSON`
(x1e24, the same uJy conversion as SCI), writes header `CMPFROWT` = `'ivm-sky'`, and falls back to 1 / ERR^2 with a
logged warning when the s2d has no such extensions. The box extractions are unchanged.

## Tests

New `pipeline/tests/test_optext_weights.py`, on a mock with ERR computed from the data (as the ramp fit):

- with an extraction profile wider than the true one (sigma 2.0 against 1.3 rows), bright / faint flux ratio is
  0.747 with 1 / ERR^2 weights and 1.005 with ivm-sky (tests assert < 0.97 and within 1 %);
- with a matched profile, ivm-sky is unbiased for a bright and a faint source, and the propagated error matches the
  scatter of the estimates within 10 %;
- the sky term is the masked column median of VAR_POISSON.

Before (`main` code): `ImportError: cannot import name 'sky_read_weight_variance'`. After: `4 passed`.

Full suite (`pipeline/tests`, jwst 3.0.0, numpy 2.5.5): before (`main` a7c489fc) 1247 passed, 3 failed; after 1251 passed (the 4 new tests), 3 failed. The same 3 fail on both and do not touch this code: `test_layout.py::test_cross_package_agreement` (module missing in the local env), `test_layout_212.py::test_deploy_resolve_obs_dir_has_nirspec_segment`, `test_nircam_mosaic_golden.py::test_combine_path_matches_golden`.

## Effect

![optext_ivm_sky](https://raw.githubusercontent.com/ivolabbe/campfire/pr-notes/pr_notes/optext_ivm_sky/optext_ivm_sky.png)

Left: Halpha of G395M y-13 at pixfrac 1, each spectrum scaled to the x1d continuum. Right: line / continuum
relative to x1d for both groups and both pixfrac values. ivm-sky removes the systematic low bias: 0.963-1.022
against 0.895-0.986 with 1 / ERR^2. Continuum level relative to x1d: 1.047-1.055 with ivm-sky, 0.969-0.996 with
1 / ERR^2 (the single profile differs from the true one at 3.6 um; this is a level offset that a flux calibration
against photometry absorbs). Errors grow by 3-6 %, as expected when the weights no longer follow the data.
PRISM [OIII]+Hbeta (2561 v004) moves by less than 1 % (line / x1d 0.999 -> 1.010 at pixfrac 1): there the read
and sky noise dominate the variance.

## Not validated

- One source, two G395M groups and one PRISM group. No other source or grating was rerun.
- The remaining line / continuum spread (0.963-1.022, and the dip on the steep blue side of Halpha in the figure)
  comes with both weightings: a single, wavelength-independent extraction profile. A wavelength-dependent profile
  is a separate change.
- Fixed-slit and BOTS products were not run; their s2d carry the same extensions.
- Products made before this change keep the old weights; `CMPFROWT` marks the new ones.
