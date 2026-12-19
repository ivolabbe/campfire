## What

Optional finer output wavelength grid for stage 3 (`resample_spec`), as a fixed multiple of the native grid, plus
the drizzle drop size. Two new `[nirspec.stage3]` settings:

- `resample_wave_sample` (default 1.0): output wavelength step = native step / this factor. Same meaning as msaexp's
  `wave_sample` relative to its standard grid.
- `resample_pixfrac` (default 1.0): jwst `resample_spec` `pixfrac`, the drop size in input pixels.

Defaults 1.0 / 1.0 are vanilla jwst.

Why: jwst builds the NIRSpec s2d wavelength grid at about one output pixel per input detector column, whatever the
spatial `pixel_scale_ratio`. msaexp reductions are drizzled at `wave_sample` 1.575-2. Comparing CAMPFIRE with msaexp
per visit needs the same sampling.

## Changes

`pipeline/campfire_pipeline/nirspec/resample_sampling.py` (new): `refine_wavelengths` subdivides the native list on
the pixel index (`:37`), and the context manager `wave_sampling` replaces
`jwst.resample.resample_spec._find_nirspec_output_sampling_wavelengths` for the duration of the block (`:61`), in
this process only, and restores it afterwards. With `wave_sample` None or 1, it changes nothing. If the jwst function
does not exist, it raises an error (no silent fallback).

`pipeline/campfire_pipeline/nirspec/stage3.py:273-276`: Spec3 runs inside the block and passes `pixfrac`:

```python
        with wave_sampling(resample_wave_sample):
            Spec3Pipeline.call(asn_file,
                save_results=True,
                steps={'resample_spec': {'pixfrac': float(resample_pixfrac)}},
```

`stage3.py:299`: after the renames, the s2d and x1d products get the header cards `CFRSWS` (wave_sample) and
`CFRSPF` (pixfrac). The stamp is a separate loop because the MSA branch of the rename loop continues early (the
first version of this change missed the MSA products; fixed in a8d0d67e).

`config_default.toml`: the two settings with comments. The settings pass through `run_stage3` and
`combine_per_eg_spectra` to `run_stage3_single_source`.

## Tests

New `pipeline/tests/test_resample_sampling.py`: an integer factor keeps the native points; the step is native /
factor for a non-integer factor (1.575); factor <= 0 raises; `wave_sampling` patches jwst inside the block and
restores it (also for 1.0: no patch).

Before (`extend` code): `ImportError: cannot import name 'resample_sampling'` (module does not exist). After:
`4 passed`.

Full suite (`pipeline/tests`, jwst 3.0.0, numpy 2.5.5): before (`extend`) 1257 passed, 3 failed; after
1261 passed (4 more: the new tests), 3 failed. The 3 failures are the same on both (layout and NIRCam mosaic tests, unrelated).

## Effect

![wave_sample](https://raw.githubusercontent.com/ivolabbe/campfire/pr-notes/pr_notes/drizzle_wave_sample/campfire_wave_sample_before_after.png)

A2744-45924, `pl0010_msx`, stage 3 rerun on the same stage-2b products. Black: native grid, pixfrac 1 (current
CAMPFIRE). Blue: `resample_wave_sample` 2, `resample_pixfrac` 1. Red: wave_sample 2, pixfrac 0.75. Lower panels:
ratio to native in 4-native-pixel bins (plain means). The legend gives the integral over the window relative to
native.

| quantity | native, pixfrac 1 | 2x, pixfrac 1 | 2x, pixfrac 0.75 |
|---|---|---|---|
| PRISM [OIII] 4960+5008 FWHM (2561 v004) | 225 +- 1 A | 207 +- 1 A | 202 +- 1 A |
| G395M y-13 Halpha line flux / native, optimal 1D | 1 | 0.999 | 0.923 |
| G395M y-13 photometry rms | 3.4 % | 3.4 % | 4.2 % |
| lag-1 noise correlation, PRISM / G395M y+07 | +0.54 / +0.16 | +0.66 / +0.55 | -0.10 / +0.49 |

Flux in 0.1 um bins, 2x pixfrac 1 / native: median 0.999-1.000 in three groups; range 0.944-1.021 (PRISM, at the
steep edges of strong lines, where the narrower line profile moves flux between bins) and 0.993-1.002 (G395M).

The optimal 1D (`fnu`) at pixfrac 0.75 shows 8 % less Halpha (table). The drizzle is not the cause: at pixfrac
0.75 the 3/4/5 px boxes give 1.004/1.000/0.996 of pixfrac 1, the jwst x1d 0.999, and a profile-weighted sum
without variance weights 1.007. The loss is in `extraction.extract_with_profile(ivw=True)`: it weights each pixel by
1 / ERR^2, and ERR holds the Poisson term computed from the data, so pixels that scatter high get low weight. With
one variance per column the loss disappears (1.007). The bias is there at pixfrac 1 as well (Halpha optimal / x1d
0.958) and grows at 0.75 (0.877) because ERR varies more from pixel to pixel. It is a separate issue of the
optimal extraction, not of this change.

## Not validated

- Tested with jwst 3.0.0 only. The patched function is private to jwst and can change.
- MSA mode only. FS and BOTS products were not run.
- The finer grid correlates neighboring pixels (table above): per-pixel errors understate the noise of binned
  quantities.
- The `outlier_detection` step resamples internally and is not patched (it still logs pixfrac 1.0).
- Output change at the defaults: the s2d and x1d headers get the two new cards; the data are unchanged.
