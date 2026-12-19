import numpy as np

from campfire_pipeline.nirspec.extraction import extract_with_profile, sky_read_weight_variance


def _gauss(nrow, sigma):
    y = np.arange(nrow) - nrow // 2
    p = np.exp(-0.5 * (y / sigma) ** 2)
    return p / p.sum()


def _mock(flux, true_sigma=1.5, ncol=4000, nrow=21, var_read=25.0, var_sky=25.0, seed=1):
    """Columns of a point source (true profile width ``true_sigma`` rows) on a sky. ERR**2 holds the Poisson term
    of the data, as jwst (gain 1), so it scatters with the data."""
    rng = np.random.default_rng(seed)
    model = flux * _gauss(nrow, true_sigma)[:, None] * np.ones((nrow, ncol))
    data = model + rng.normal(size=model.shape) * np.sqrt(var_read + var_sky + model)
    var_poisson = var_sky + np.clip(data, 0, None)
    var_rnoise = np.full(model.shape, var_read)
    return data, np.sqrt(var_poisson + var_rnoise), var_rnoise, var_poisson


def _bright_over_faint(weights, prof, true_sigma):
    """Mean estimate / true flux of a bright source (a line) over that of a faint one (the continuum)."""
    out = []
    for flux in (5000.0, 50.0):
        data, err, vr, vp = _mock(flux, true_sigma=true_sigma)
        vw = sky_read_weight_variance(vr, vp) if weights == 'ivm-sky' else None
        fnu, _ = extract_with_profile(prof, data.copy(), err.copy(), ivw=True, weight_variance=vw)
        out.append(np.mean(fnu) / flux)
    return out[0] / out[1]


def test_err_weights_bias_bright_features_when_profile_differs():
    # extraction profile wider than the true one (one median profile for all wavelengths): with 1 / ERR**2 weights
    # the bright source comes out low relative to the faint one
    prof = _gauss(21, 2.0)
    assert _bright_over_faint('err', prof, true_sigma=1.3) < 0.97


def test_sky_read_weights_keep_bright_over_faint_when_profile_differs():
    prof = _gauss(21, 2.0)
    assert abs(_bright_over_faint('ivm-sky', prof, true_sigma=1.3) - 1) < 0.01


def test_sky_read_weights_unbiased_with_matched_profile_and_error_matches_scatter():
    prof = _gauss(21, 1.5)
    for flux in (5000.0, 50.0):
        data, err, vr, vp = _mock(flux)
        fnu, fnu_err = extract_with_profile(prof, data.copy(), err.copy(), ivw=True,
                                            weight_variance=sky_read_weight_variance(vr, vp))
        assert abs(np.mean(fnu) / flux - 1) < 4 * np.std(fnu) / flux / np.sqrt(fnu.size), flux
        assert abs(np.median(fnu_err) / np.std(fnu) - 1) < 0.1, (flux, np.median(fnu_err) / np.std(fnu))


def test_sky_read_weight_variance_uses_column_median_of_poisson():
    vr = np.full((3, 2), 1.0)
    vp = np.array([[2.0, 10.0], [4.0, 1000.0], [3.0, 20.0]])  # bright source in the middle row of column 1
    mask = np.array([[False, False], [False, False], [True, False]])
    vw = sky_read_weight_variance(vr, vp, mask=mask)
    np.testing.assert_allclose(vw[:, 0], 1.0 + 3.0)  # median of 2 and 4 (row 3 masked)
    np.testing.assert_allclose(vw[:, 1], 1.0 + 20.0)
