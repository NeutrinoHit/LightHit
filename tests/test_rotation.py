"""Rotations of real harmonics: couplings, Wigner d, real rotation rows, frames."""
import numpy as np
import pytest

from lighthit.axial_source import real_spherical_harmonics
from lighthit.rotation import (clebsch_gordan, components_in_frame, pair_frame,
                               real_rotation_rows, rotation_rows_explicit, wigner_small_d)


def test_clebsch_gordan_known_values():
    assert clebsch_gordan(1, 0, 1, 0, 0, 0) == pytest.approx(-1 / np.sqrt(3))
    assert clebsch_gordan(1, 1, 1, -1, 2, 0) == pytest.approx(1 / np.sqrt(6))
    assert clebsch_gordan(2, 0, 2, 0, 1, 0) == 0.0          # forbidden by parity
    assert clebsch_gordan(0, 0, 3, 1, 3, 1) == pytest.approx(1.0)

@pytest.mark.parametrize("degree,max_out,max_in", [(8, 3, 4), (24, 3, 4), (10, 2, 6)])
def test_explicit_real_rotation_matches_the_complex_construction(degree, max_out, max_in):
    rng = np.random.default_rng(3)
    theta = rng.uniform(0.01, np.pi - 0.01, 6)
    phi = rng.uniform(-np.pi, np.pi, 6)
    complex_route = real_rotation_rows(degree, max_out, max_in, np.cos(theta), phi)
    explicit = rotation_rows_explicit(degree, max_out, max_in, np.cos(theta), phi)
    assert np.max(np.abs(complex_route - explicit)) < 1e-13


def test_rotation_rows_carry_harmonics_between_frames():
    degree = 10
    rng = np.random.default_rng(11)
    theta, phi = 0.9, -2.1
    rows = real_rotation_rows(degree, 3, degree, np.array([np.cos(theta)]),
                              np.array([phi]))[0]
    ct, st, cf, sf = np.cos(theta), np.sin(theta), np.cos(phi), np.sin(phi)
    rotation = np.array([[ct * cf, -sf, st * cf], [ct * sf, cf, st * sf],
                         [-st, 0.0, ct]])
    vector = rng.normal(size=3)
    vector /= np.linalg.norm(vector)
    turned = real_spherical_harmonics(degree, (rotation.T @ vector)[None, :])[0]
    straight = real_spherical_harmonics(degree, vector[None, :])[0]
    for l in range(degree + 1):
        for nu in range(-min(l, 3), min(l, 3) + 1):
            value = sum(rows[l, nu + 3, mu + degree] * straight[l * l + l + mu]
                        for mu in range(-l, l + 1))
            assert value == pytest.approx(turned[l * l + l + nu], abs=1e-12)

def test_wigner_start_value_is_finite_at_a_large_degree():
    d = wigner_small_d(70, 3, 4, np.array([0.3, -0.8]))
    assert np.isfinite(d).all()
    assert np.max(np.abs(d)) <= 1.0 + 1e-12

def test_couplings_are_even_in_mu_where_the_parity_is_even():
    """c(lam, l, J, -nu) = c(lam, l, J, nu) for l + lam + J even: the fold of lighthit.directional."""
    for lam in range(4):
        for l in range(7):
            for J in range(abs(l - lam), l + lam + 1, 2):
                for nu in range(1, min(lam, l) + 1):
                    plus = (-1.0) ** nu * clebsch_gordan(lam, nu, l, -nu, J, 0)
                    minus = (-1.0) ** nu * clebsch_gordan(lam, -nu, l, nu, J, 0)
                    assert minus == pytest.approx(plus, abs=1e-15)


def test_wigner_d_of_order_zero_is_a_legendre_polynomial():
    """d^l_00(theta) = P_l(cos theta)."""
    from scipy.special import eval_legendre
    cosine = np.array([-0.7, 0.1, 0.95])
    d = wigner_small_d(12, max_out=0, max_in=0, cos_theta=cosine)
    for l in range(13):
        np.testing.assert_allclose(d[:, l, 0, 0], eval_legendre(l, cosine), rtol=0, atol=1e-13)


def test_the_frame_of_a_vector_carries_it_to_the_polar_axis():
    rng = np.random.default_rng(5)
    vectors = rng.normal(size=(8, 3))
    frame = pair_frame(vectors)
    np.testing.assert_allclose(frame.radius_m, np.linalg.norm(vectors, axis=1), rtol=1e-15)
    local = components_in_frame(vectors, frame.cos_theta, frame.phi)
    np.testing.assert_allclose(local[:, :2], 0.0, atol=1e-14)
    np.testing.assert_allclose(local[:, 2], frame.radius_m, rtol=1e-14)
