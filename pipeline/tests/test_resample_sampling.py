import numpy as np
import pytest

from campfire_pipeline.nirspec import resample_sampling as rsamp


def test_refine_wavelengths_integer_factor_keeps_native_points():
    ref = np.array([1.0, 1.1, 1.3, 1.6])
    out = rsamp.refine_wavelengths(ref, 2)
    np.testing.assert_allclose(out, [1.0, 1.05, 1.1, 1.2, 1.3, 1.45, 1.6])
    assert len(rsamp.refine_wavelengths(ref, 1)) == 4


def test_refine_wavelengths_step_is_native_over_factor():
    ref = np.linspace(2.0, 3.0, 101)  # step 0.01
    out = rsamp.refine_wavelengths(ref, 1.575)
    np.testing.assert_allclose(np.diff(out), 0.01 / 1.575, rtol=1e-9)
    assert out[0] == 2.0 and out[-1] <= 3.0


def test_refine_wavelengths_rejects_nonpositive():
    with pytest.raises(ValueError):
        rsamp.refine_wavelengths([1.0, 2.0], 0)


def test_wave_sampling_patches_jwst_and_restores():
    rs = pytest.importorskip("jwst.resample.resample_spec")
    native = rs._find_nirspec_output_sampling_wavelengths
    with rsamp.wave_sampling(1.0):
        assert rs._find_nirspec_output_sampling_wavelengths is native
    with rsamp.wave_sampling(2.0):
        assert rs._find_nirspec_output_sampling_wavelengths is not native
    assert rs._find_nirspec_output_sampling_wavelengths is native
