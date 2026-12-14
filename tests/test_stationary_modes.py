"""Stationary P_N eigenmodes: limits, photon balance and independent routes."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
from scipy.special import spherical_jn

import lighthit.experimental.stationary_modes as stationary
from lighthit import Medium, SolverSettings, synthetic_medium
from lighthit.angular import angular_components
from lighthit.experimental.stationary_modes import (StationaryModes, single_scalar_current,
                                                    symmetric_off_diagonal)
from lighthit.single import single_spectrum


@pytest.mark.parametrize('radius', [12., 40., 128.])
def test_independent_first_order_scalar(radius):
    medium = synthetic_medium()
    order1 = single_scalar_current(radius, medium)
    reference = single_spectrum(np.array([0.]), radius, None, medium)[0][0].real
    assert order1.fluence_per_m2 == pytest.approx(reference, rel=2e-8)
    assert 0 <= order1.current_per_m2 <= order1.fluence_per_m2


def test_first_order_quadrature_is_converged(monkeypatch):
    """The settings of step 5 against half the nodes, twice the cut and tight tolerances."""
    medium = synthetic_medium()
    for radius in [1., 12., 128., 400.]:
        default = np.array(single_scalar_current(radius, medium))
        half_nodes = np.array(single_scalar_current(radius, medium, angular_order=48))
        np.testing.assert_allclose(half_nodes, default, rtol=1e-14)
        with monkeypatch.context() as patch:
            patch.setattr(stationary, 'EXCESS_PATH_CUT', 80)
            np.testing.assert_array_equal(np.array(single_scalar_current(radius, medium)), default)
        with monkeypatch.context() as patch:
            patch.setattr(stationary, 'EXCESS_PATH_ABSOLUTE_TOLERANCE', 0.0)
            patch.setattr(stationary, 'EXCESS_PATH_RELATIVE_TOLERANCE', 1e-13)
            tight = np.array(single_scalar_current(radius, medium))
            np.testing.assert_allclose(default, tight, rtol=2e-12)


def test_positive_eigensum_converges_and_has_finite_leading_mode():
    medium = synthetic_medium()
    radii = [11, 40, 128, 400, 800]
    low = StationaryModes.build(medium, 128)
    high = StationaryModes.build(medium, 256)
    fluence_low, current_low = low.scalar_current(radii)
    fluence_high, current_high = high.scalar_current(radii)
    np.testing.assert_allclose(fluence_low, fluence_high, rtol=2e-8)
    np.testing.assert_allclose(current_low, current_high, rtol=2e-8)
    assert np.all(fluence_low > 0)
    assert np.all(current_low < fluence_low)
    assert low.isolated_leading_mode
    assert low.leading_attenuation_per_m == pytest.approx(.0780239173344, rel=2e-11)
    assert low.leading_mean_cosine == pytest.approx(.897160798784, rel=2e-11)


def test_radial_balance():
    """r^-2 d(r^2 F)/dr = -mu_a Q outside the origin (step 4)."""
    medium = synthetic_medium()
    modes = StationaryModes.build(medium, 128)
    radii = np.array([20., 80., 150.])
    step = 1e-3
    fluence, _ = modes.scalar_current(radii)
    _, current_plus = modes.scalar_current(radii + step)
    _, current_minus = modes.scalar_current(radii - step)
    divergence = (((radii + step)**2 * current_plus - (radii - step)**2 * current_minus)
                  / (2 * step * radii * radii))
    np.testing.assert_allclose(divergence, -medium.absorption_per_m * fluence, rtol=1e-8)


@pytest.mark.parametrize('degree', [127, 128])
def test_photons_leaving_the_origin(degree):
    """4 pi r^2 F -> 1 - w_0 at r -> 0; w_0 = 0 for an even number of moments."""
    medium = synthetic_medium()
    modes = StationaryModes.build(medium, degree)
    radius = 1e-6 * modes.lengths_m.min()
    _, current = modes.scalar_current([radius])
    lengths, vectors = eigh_tridiagonal(np.zeros(degree + 1), symmetric_off_diagonal(medium, degree))
    zero_weight = vectors[0, np.argmin(np.abs(lengths))]**2 if degree % 2 == 0 else 0.0
    assert 4 * np.pi * radius**2 * current[0] == pytest.approx(1 - zero_weight, rel=1e-10)


def test_default_degree_keeps_every_photon_off_the_origin():
    """An even N leaves a zero mode, a term at the origin (0.94 % on the synthetic
    medium at N = 128); the default must send every photon out: 4 pi r^2 F -> 1."""
    modes = StationaryModes.build(synthetic_medium())
    radius = 1e-6 * modes.lengths_m.min()
    _, current = modes.scalar_current([radius])
    assert 4 * np.pi * radius**2 * current[0] == pytest.approx(1.0, rel=1e-10)


@pytest.mark.parametrize('degree', [127, 128, 255, 256])
def test_zero_eigenvalue_is_separated(degree):
    """A zero eigenvalue lies far below the threshold of step 2, the others far above."""
    lengths, _ = eigh_tridiagonal(np.zeros(degree + 1),
                                  symmetric_off_diagonal(synthetic_medium(), degree))
    scaled = np.sort(np.abs(lengths)) / (np.finfo(float).eps * np.abs(lengths).max())
    if degree % 2 == 0:
        assert scaled[0] < 1
        scaled = scaled[1:]
    assert scaled[0] > 1e13
    assert len(StationaryModes.build(synthetic_medium(), degree).lengths_m) == (degree + 1) // 2


def test_degree_one_is_diffusion():
    """N = 1: lambda^2 = D / mu_a, Q = exp(-r/lambda)/(4 pi D r), F = -D dQ/dr."""
    medium = Medium(absorption_per_m=0.1, scattering_per_m=0.5, g=0.4, group_index=1.35)
    diffusion = 1 / (3 * (medium.absorption_per_m + medium.scattering_per_m * (1 - medium.g)))
    length = np.sqrt(diffusion / medium.absorption_per_m)
    radii = np.array([0.5, 2., 10.])
    fluence, current = StationaryModes.build(medium, 1).scalar_current(radii)
    exact = np.exp(-radii / length) / (4 * np.pi * diffusion * radii)
    np.testing.assert_allclose(fluence, exact, rtol=1e-14)
    np.testing.assert_allclose(current, diffusion * (1 / length + 1 / radii) * exact, rtol=1e-14)


def test_first_order_against_the_three_dimensional_integral():
    """Step 5 against a plain integral over the scattering point in spherical coordinates.

    About the flash, d^3x / (4 pi a^2) = da dcos / 2; at fixed a the cosine
    to the receiver is traded for b, dcos = -b db / (a r), and
    cos theta_s = (r^2 - a^2 - b^2) / (2 a b).
    """
    medium = Medium(absorption_per_m=0.05, scattering_per_m=0.1, g=0.6, group_index=1.35)
    radius = 5.0
    g = medium.g

    def inner(a):
        def density(b):
            cos_scatter = (radius**2 - a * a - b * b) / (2 * a * b)
            phase = (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * cos_scatter)**1.5)
            return np.exp(-medium.extinction_per_m * b) * phase / (a * radius * b)
        return quad(density, abs(a - radius), a + radius, epsabs=0, epsrel=1e-12, limit=200)[0]

    def outer(low, high):
        return quad(lambda a: np.exp(-medium.extinction_per_m * a) * inner(a), low, high,
                    epsabs=0, epsrel=1e-10, limit=400)[0]

    # the integrand is log-singular at a = r (scattering point on the receiver)
    reference = medium.scattering_per_m / 2 * (outer(0, radius) + outer(radius, np.inf))
    order1 = single_scalar_current(radius, medium)
    assert order1.fluence_per_m2 == pytest.approx(reference, rel=1e-12)


def fourier_multipoles(medium, settings, radii):
    """Scattered multipoles M_l(r, omega=0), l = 0, 1, from the k-space solution:

    M_l(r) = i^l sqrt((2l+1)/2) int k^2 j_l(kr) h_l(k) dk / (2 pi^2),
    summed over the collision orders.
    """
    k, k_weight = settings.quadrature()
    ell = np.arange(2)
    _, first, tail = angular_components(k, 0., medium, settings.scattering_degree,
                                        settings.spatial_degree)
    h = (first + tail)[:, :2]
    weight = k_weight * k * k / (2 * np.pi**2)
    bessel = spherical_jn(ell[None, None, :], k[None, :, None] * radii[:, None, None])
    return np.sqrt((2 * ell + 1) / 2) * (1j)**ell * np.einsum('rkl,k,kl->rl', bessel, weight, h)


def test_agrees_with_original_fourier_route():
    medium = synthetic_medium()
    radii = np.array([20., 40., 80.])
    moments = fourier_multipoles(medium, SolverSettings(96, 1, 6, .025, 10), radii)
    unscattered = np.exp(-medium.extinction_per_m * radii) / (4 * np.pi * radii * radii)
    fluence = unscattered + moments[:, 0].real
    current = unscattered + moments[:, 1].real / 3
    fluence_modes, current_modes = StationaryModes.build(medium, 128).scalar_current(radii)
    np.testing.assert_allclose(fluence, fluence_modes, rtol=2e-5)
    np.testing.assert_allclose(current, current_modes, rtol=2e-5)


def test_no_scattering_limit():
    medium = Medium(.04, 0., .7, 1.35)
    radii = np.array([20., 40., 80.])
    fluence, current = StationaryModes.build(medium, 512).scalar_current(radii)
    exact = np.exp(-medium.absorption_per_m * radii) / (4 * np.pi * radii * radii)
    np.testing.assert_allclose(fluence, exact, rtol=2e-7)
    np.testing.assert_allclose(current, exact, rtol=2e-7)
    assert tuple(single_scalar_current(20., medium)) == (0.0, 0.0)


def test_invalid_input_is_refused():
    medium = synthetic_medium()
    with pytest.raises(ValueError, match='at least 1'):
        StationaryModes.build(medium, 0)
    with pytest.raises(ValueError, match='finite, positive'):
        StationaryModes.build(medium, 4).scalar_current([0.0])
    with pytest.raises(ValueError, match='finite and positive'):
        single_scalar_current(-1.0, medium)
    with pytest.raises(ValueError, match='at least 4'):
        single_scalar_current(1.0, medium, angular_order=3)
