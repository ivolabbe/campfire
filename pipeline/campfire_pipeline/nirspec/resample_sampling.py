"""Optional finer output wavelength sampling for jwst's NIRSpec ``resample_spec``.

jwst builds the output wavelength grid of a NIRSpec rectified (s2d) product from the input
detector columns: about one output pixel per input pixel along the dispersion, whatever the
spatial ``pixel_scale_ratio``. ``wave_sampling(wave_sample)`` subdivides that native grid so
the output step is the input step / ``wave_sample`` (a fixed multiple, as msaexp's
``wave_sample`` relative to its standard grid), while ``ResampleSpecStep`` / ``Spec3Pipeline``
build the output WCS. Together with ``pixfrac`` (drop size in input pixels) it gives a true
drizzle onto a finer wavelength grid.

Flux level: jwst sets the output pixel area from the spatial scale only (one spatial axis), so a
finer wavelength step leaves the surface brightness, and the extracted flux density, unchanged;
msaexp's weighted means of flux densities behave the same way.

Implementation: a context manager replacing the module function
``jwst.resample.resample_spec._find_nirspec_output_sampling_wavelengths`` (jwst 1.16 and 3.0)
for its duration, in this process only.
"""

from contextlib import contextmanager

import numpy as np


def refine_wavelengths(ref_lam, wave_sample):
    """Native wavelength list subdivided so the step is ``1 / wave_sample`` of the native step.

    Linear interpolation on the pixel index: the native wavelengths stay grid points when
    ``wave_sample`` is an integer; the ends are kept.
    """
    ref_lam = np.asarray(ref_lam, float)
    if wave_sample is None or wave_sample == 1 or ref_lam.size < 2:
        return ref_lam
    if wave_sample <= 0:
        raise ValueError(f"resample_sampling: wave_sample must be > 0, got {wave_sample}")
    n = ref_lam.size
    idx = np.arange(0.0, n - 1 + 1e-9, 1.0 / wave_sample)
    return np.interp(idx, np.arange(n), ref_lam)


@contextmanager
def wave_sampling(wave_sample=None):
    """Within the block, jwst NIRSpec resampling uses the native grid / ``wave_sample``.

    ``None`` or 1: no change (vanilla jwst).
    """
    if wave_sample is None or float(wave_sample) == 1.0:
        yield
        return
    import jwst.resample.resample_spec as rs

    name = "_find_nirspec_output_sampling_wavelengths"
    if not hasattr(rs, name):
        raise RuntimeError(f"resample_sampling: jwst {rs.__name__} has no {name}; "
                           "this jwst version is not supported for resample_wave_sample")
    native = getattr(rs, name)

    def finer(wcs_list):
        return refine_wavelengths(native(wcs_list), float(wave_sample)).tolist()

    setattr(rs, name, finer)
    try:
        yield
    finally:
        setattr(rs, name, native)
