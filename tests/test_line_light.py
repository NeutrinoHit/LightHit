"""The triangle, the phase function and the glass of the luminous lines (``lighthit.muon.line_light``)."""
import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon import line_light as ll  # noqa: E402
from lighthit.single import hg_phase  # noqa: E402


@pytest.mark.parametrize("g", [0., 1e-7, .5, .95, -.4])
def test_share_and_angle_are_inverse(g):
    u = np.linspace(.001, .999, 50)
    np.testing.assert_allclose(ll.phase_function_share(np.cos(ll.phase_function_angles(u, g)), g), u, atol=1e-9)


def test_the_share_is_the_integral_of_the_phase_function():
    g, limit = .9, .3
    x, weight = np.polynomial.legendre.leggauss(200)
    cosine = -1. + .5 * (limit + 1.) * (x + 1.)
    integral = 2. * np.pi * .5 * (limit + 1.) * np.sum(weight * hg_phase(cosine, g))
    assert ll.phase_function_share(limit, g) == pytest.approx(integral, rel=1e-10)


def test_the_solid_angle_of_the_glass():
    """2 pi (1 - cos of the half-opening) over pi R^2 / rho^2."""
    radius, rho = .2, .5
    opening = 2. * np.pi * (1. - np.cos(np.arcsin(radius / rho)))
    assert ll.glass_solid_angle(rho, radius) == pytest.approx(opening / (np.pi * radius**2 / rho**2), rel=1e-12)


def test_the_mean_depth_of_parallel_light():
    """Rays spread evenly over the disc of the sphere meet it at R sqrt(1 - b^2/R^2) before the centre."""
    b2 = (np.arange(100000) + .5) / 100000
    assert 5. - ll.path_in_water(2., 3., 1.) == pytest.approx(np.sqrt(1. - b2).mean(), rel=1e-6)


def test_photons_that_the_glass_hides():
    radius = .2
    assert ll.hidden_by_glass(5., 4.9, .1, 1., 0., radius)                        # scattered in the glass
    assert ll.hidden_by_glass(5., 8., 3., 1., 0., radius)                         # through the glass
    assert not ll.hidden_by_glass(5., 3., 2., 1., 0., radius)                     # before the glass
    assert not ll.hidden_by_glass(5., 8., 13., -1., 0., radius)                   # away from the OM
    assert not ll.hidden_by_glass(5., 8., np.sqrt(89. - 80. * .8), .8, .6, radius)  # past the OM


def test_the_acceptance_is_the_polynomial():
    coefficients = np.array([.3, -.5, .2, .1])
    assert ll.polynomial_acceptance(coefficients, -.7) == pytest.approx(
        np.polynomial.polynomial.polyval(-.7, coefficients), rel=1e-14)
