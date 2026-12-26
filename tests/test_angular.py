import numpy as np
import pytest
from dataclasses import replace
from scipy.special import roots_legendre, eval_legendre
from lighthit import synthetic_medium
from lighthit.angular import free_moments_and_ratios, angular_components, dense_finite_rank_reference


@pytest.mark.parametrize("omega", [0.0, 0.07, 0.7])
def test_exact_tail_against_dense_resolvent(omega):
    medium = synthetic_medium()
    k = np.array([0.0, 1e-7, 0.03, 0.2, 1.0])
    parts = angular_components(k, omega, medium, scattering_degree=8, output_degree=18)
    for index, ki in enumerate(k):
        reference = dense_finite_rank_reference(ki, omega, medium, scattering_degree=8,
                                                output_degree=18, quadrature_order=1500)
        got = sum(p[index] for p in parts)
        np.testing.assert_allclose(got, reference, atol=4e-10, rtol=3e-10)


@pytest.mark.parametrize("g", [0.0, 0.7, -0.4, 0.9])
def test_zero_k_total_number(g):
    m = replace(synthetic_medium(), g=g)
    for omega in [0.0, 0.1]:
        parts = angular_components([0.0], omega, m, scattering_degree=16, output_degree=24)
        full = sum(p[0] for p in parts)
        expected = np.sqrt(2) / (m.absorption_per_m - 1j * omega / m.speed_m_per_ns)
        np.testing.assert_allclose(full[0], expected, rtol=5e-14)
        np.testing.assert_allclose(full[1:], 0, atol=1e-14)


@pytest.mark.parametrize("omega", [0.0, 0.13, 1.0])
def test_isotropic_scattering_all_orders_closed_form(omega):
    m = replace(synthetic_medium(), g=0.0)
    k = np.r_[0.0, np.geomspace(1e-6, 8, 45)]
    b, one, multi = angular_components(k, omega, m, scattering_degree=0, output_degree=40)
    d0 = m.extinction_per_m - 1j * omega / m.speed_m_per_ns
    A = np.empty_like(k, complex)
    A[0] = 1 / d0
    A[1:] = np.arctan(k[1:] / d0) / k[1:]
    np.testing.assert_allclose(one, m.scattering_per_m * A[:, None] * b, atol=1e-12, rtol=1e-10)
    fac = (m.scattering_per_m * A)**2 / (1 - m.scattering_per_m * A)
    np.testing.assert_allclose(multi, fac[:, None] * b, atol=1e-12, rtol=1e-10)


def test_retained_moments_do_not_depend_on_where_free_tail_is_eliminated():
    m = synthetic_medium()
    k = np.geomspace(1e-5, 6, 60)
    p20 = angular_components(k, 0.12, m, scattering_degree=12, output_degree=20)
    p90 = angular_components(k, 0.12, m, scattering_degree=12, output_degree=90)
    for a, b in zip(p20, p90):
        np.testing.assert_allclose(a, b[:, :21], rtol=3e-10, atol=2e-12)


def test_free_negative_frequency_conjugation():
    m = synthetic_medium()
    k = np.array([0, 0.03, 0.2, 1.0])
    pos = angular_components(k, 0.2, m, scattering_degree=10, output_degree=24)
    neg = angular_components(k, -0.2, m, scattering_degree=10, output_degree=24)
    parity = (-1.0)**np.arange(25)
    for a, b in zip(pos, neg):
        np.testing.assert_allclose(b, a.conj() * parity, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize("k,d0,degree", [([-1], 1, 2), ([1], 0, 2), ([1], 1, -1), ([1], 1, True)])
def test_invalid_free_input(k, d0, degree):
    with pytest.raises(ValueError):
        free_moments_and_ratios(k, d0, degree)


@pytest.mark.parametrize("omega", [0.0, 0.2])
def test_zero_k_orders_are_the_whole_space_integrals(omega):
    """At k = 0 the orders are int G_n d^3x: mu_s/d^2 and mu_s^2/(a d^2), times sqrt(2)."""
    m = synthetic_medium()
    d = m.extinction_per_m - 1j * omega / m.speed_m_per_ns
    a = m.absorption_per_m - 1j * omega / m.speed_m_per_ns
    orders = angular_components([0.0], omega, m, scattering_degree=6, output_degree=6)
    np.testing.assert_allclose(orders.free[0, 0], np.sqrt(2) / d, rtol=1e-15)
    np.testing.assert_allclose(orders.first[0, 0], np.sqrt(2) * m.scattering_per_m / d**2,
                               rtol=1e-14)
    np.testing.assert_allclose(orders.multiple[0, 0],
                               np.sqrt(2) * m.scattering_per_m**2 / (a * d**2), rtol=1e-14)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_free_moments_against_direct_quadrature_in_both_branches(backend):
    """b_l = int p_l/(d0 + i k mu) dmu: forward (small eta) and Miller (large eta) nodes."""
    if backend == "numba":
        pytest.importorskip("numba")
    from lighthit.angular import FORWARD_DECAY_LIMIT, minimal_solution_decay
    d0, degree = 0.092 - 0.05j, 12
    k = np.array([0.01, 0.05, 0.3, 2.0, 8.0])
    _, eta = minimal_solution_decay(1j * d0 / k)
    forward = eta * (degree + 3) < FORWARD_DECAY_LIMIT
    assert forward.any() and (~forward).any()
    mu, weight = roots_legendre(4000)
    ell = np.arange(degree + 1)
    p = eval_legendre(ell[:, None], mu) * np.sqrt((2 * ell + 1) / 2)[:, None]
    direct = np.array([p @ (weight / (d0 + 1j * kk * mu)) for kk in k])
    free = free_moments_and_ratios(k, d0, degree, backend=backend)
    # the sum of the quadrature cancels down to |b_l| << |b_0|: its own error
    # is about 1e-12 |b_0|, so the comparison is absolute in that scale
    scale = np.abs(direct[:, :1])
    np.testing.assert_allclose(free.moments / scale, direct / scale, rtol=0, atol=1e-11)


def test_minimal_solution_solves_the_characteristic_equation():
    """rho^2 - 2 z rho + 1 = 0 with |rho| < 1 on both sides of the cut."""
    from lighthit.angular import minimal_solution_decay
    z = np.array([0.3 + 0.01j, -0.7 + 0.2j, 2.0 + 0j, 5j, -3 - 1j])
    rho, eta = minimal_solution_decay(z)
    np.testing.assert_allclose(rho**2 - 2 * z * rho + 1, 0, atol=1e-14)
    assert np.all(np.abs(rho) < 1)
    np.testing.assert_allclose(eta, -np.log(np.abs(rho)))


def test_the_coupling_of_m_zero_is_the_bonnet_recurrence():
    """a_l = l / sqrt(4 l^2 - 1), and mu p_l = a_{l+1} p_{l+1} + a_l p_{l-1} for the orthonormal p_l."""
    from lighthit.angular import coupling_coefficients
    ell = np.arange(1, 301)
    a = coupling_coefficients(300, 0)
    assert a[0] == 0
    np.testing.assert_allclose(a[1:], ell / np.sqrt(4 * ell * ell - 1), rtol=4e-16, atol=0)
    mu = np.linspace(-0.99, 0.99, 7)
    p = np.stack([np.sqrt(l + 0.5) * np.polynomial.legendre.Legendre.basis(l)(mu) for l in range(12)])
    for l in range(1, 11):
        np.testing.assert_allclose(mu * p[l], a[l + 1] * p[l + 1] + a[l] * p[l - 1], atol=1e-13)


def test_scattering_truncated_at_zero_degree_is_isotropic_scattering():
    """L = 0 keeps only gamma_0 = mu_s: the result does not depend on g."""
    k = np.geomspace(1e-3, 5, 20)
    a = angular_components(k, 0.1, replace(synthetic_medium(), g=0.0), scattering_degree=0,
                           output_degree=10)
    b = angular_components(k, 0.1, replace(synthetic_medium(), g=0.9), scattering_degree=0,
                           output_degree=10)
    for x, y in zip(a, b):
        np.testing.assert_array_equal(x, y)
