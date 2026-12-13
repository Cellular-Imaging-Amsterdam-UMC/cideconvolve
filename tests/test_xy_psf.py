"""Rectangular detector pixels, validated on the physical X and Y axes."""
import numpy as np
import pytest
import torch

from core.deconvolve import generate_psf
from core.deconvolve_ci import ci_generate_psf, _make_circular_pinhole_kernel


def psf(x, y, scope, planes=3, na=1.2):
    return ci_generate_psf(na, 530, x, 240, 25, planes, pixel_size_y_nm=y,
                           microscope_type=scope, excitation_nm=465,
                           n_pupil=49, device="cpu")


@pytest.mark.parametrize("scope", ["confocal", "widefield"])
@pytest.mark.parametrize("na", [0.75, 1.2])
def test_axis_swap(scope, na):
    a = psf(55, 110, scope, na=na)
    b = psf(110, 55, scope, na=na)
    assert a.sum() == pytest.approx(1, abs=1e-6)
    assert np.isfinite(a).all() and a.min() >= 0
    assert a[1, 12, 13] > a[1, 13, 12]
    np.testing.assert_allclose(a, b.transpose(0, 2, 1), atol=1e-7, rtol=2e-5)


def test_pinhole_and_physical_distance():
    kernel = _make_circular_pinhole_kernel(pinhole_airy_units=1, wavelength_nm=520,
        na=1.4, pixel_size_xy_nm=50, pixel_size_y_nm=100, device="cpu", dtype=torch.float64)
    assert kernel.shape == (7, 11)
    assert float(kernel.sum()) == pytest.approx(1)
    a = ci_generate_psf(1.2, 530, 55, 240, 25, 1, pixel_size_y_nm=110,
                        integrate_pixels=False, n_pupil=49, device="cpu")
    assert a[0,12,14] == pytest.approx(a[0,13,12], rel=1e-6)


def test_square_compatibility_and_bad_input():
    np.testing.assert_array_equal(psf(100, None, "widefield"), psf(100, 100, "widefield"))
    for v in (0, -1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            psf(100, v, "widefield")


def test_metadata_to_psf():
    meta = dict(na=1.2, refractive_index=1.515, size_z=1, pixel_size_x=.05, pixel_size_y=.10,
                channels=[dict(emission_wavelength=530)], microscope_type="confocal")
    a = generate_psf(meta, psf_size_xy=25, n_pix_pupil=49)
    meta.update(pixel_size_x=.10, pixel_size_y=.05)
    b = generate_psf(meta, psf_size_xy=25, n_pix_pupil=49)
    np.testing.assert_allclose(a, b.swapaxes(-1,-2), atol=1e-7, rtol=2e-5)
