"""Analytic checks of the order >= 2 point response, its primitive and the rows of ten looks."""
import numpy as np
import pytest

from lighthit.muon.track_ge2_primitive import (
    ASINH_STEP, MAX_PANEL_M, MONOMIALS, SegmentPrimitive, build_track_ge2_orientation_row, cone_harmonics,
    cone_point_evaluator, look_polynomials, orientation_basis_looks, track_ge2_axial_edges, uniform_ge2_bundle)


def test_moving_phase_and_charge_analytic():
    """A constant response of a moving point: (exp(-i w k a) - exp(-i w k b)) / (-i w k), and a - b at w = 0."""
    omega = np.array([0., .1, .7])
    clock = 3.4
    row = SegmentPrimitive.build(lambda u: np.ones((len(u), len(omega)), complex), np.linspace(-10, 10, 101), omega,
                                 order=8, clock_ns_per_m=clock)
    a, b, t = 7.31, -3.27, 19.5
    expected = np.empty(3, complex)
    expected[0] = a - b
    phase = -1j * omega[1:] * clock
    expected[1:] = (np.exp(phase * a) - np.exp(phase * b)) / phase
    expected *= np.exp(1j * omega * t)
    np.testing.assert_allclose(row.segment(a, b, closest_time_ns=t), expected, rtol=3e-12, atol=2e-12)


def test_off_grid_partition_invariance_and_time_translation():
    """P(a) - P(b) adds over a split point off the edges; t_c is a pure phase; an empty piece is zero."""
    omega = np.array([0., .2, .9])
    row = SegmentPrimitive.build(lambda u: np.exp(-u[:, None]**2 / 4) * np.exp(1j * omega * np.sqrt(3 + u[:, None]**2)),
                                 np.linspace(-8, 8, 65), omega, order=8)
    a, m, b = 6.777, .123, -5.888
    direct = row.segment(a, b)
    np.testing.assert_allclose(row.segment(a, m) + row.segment(m, b), direct, atol=1e-15, rtol=1e-14)
    np.testing.assert_allclose(row.segment(a, b, closest_time_ns=7), direct * np.exp(7j * omega), atol=1e-15)
    np.testing.assert_allclose(row.segment(a, a), 0, atol=0)


def test_legendre_panels_are_exact_for_polynomials_of_degree_below_order():
    """A cubic response on order-4 panels integrates exactly."""
    row = SegmentPrimitive.build(lambda u: (1 + 2 * u - u**3)[:, None].astype(complex), [-2., 0.5, 3.], [0.],
                                 order=4)
    primitive = lambda u: u + u**2 - u**4 / 4
    assert row.segment(2.2, -1.3)[0].real == pytest.approx(primitive(2.2) - primitive(-1.3), rel=1e-13)


def test_radial_domain_is_explicitly_truncated():
    """Ends beyond the edges are clamped; reversed ends are refused."""
    row = SegmentPrimitive.build(lambda u: np.ones((len(u), 2)), [-1, 0, 1], np.array([0., .1]), order=8)
    np.testing.assert_allclose(row.segment(10, -10), row.segment(1, -1))
    np.testing.assert_allclose(row.segment(10, 2), 0, atol=0)
    with pytest.raises(ValueError):
        row.segment(-1, 1)


def test_signed_response_is_preserved():
    row = SegmentPrimitive.build(lambda u: -np.ones((len(u), 2)), [-1, 0, 1], np.array([0., .1]), order=8)
    assert row.segment(.5, -.5)[0].real == pytest.approx(-1.)


def test_cone_harmonics_closed_form_and_threshold():
    """h_bl = sqrt((2l+1)/4pi) P_l(1/(beta n)) (1 - 1/(beta n)^2) / lambda^2, zero below threshold."""
    harmonics = cone_harmonics(np.array([400., 500.]), np.array([1.5, 1.2]), beta=0.8, degree=2)
    cosine = 1 / (0.8 * 1.5)
    yield_ = (1 - cosine**2) / 400.**2
    expected = np.sqrt(np.array([1, 3, 5]) / (4 * np.pi)) * np.array([1, cosine, (3 * cosine**2 - 1) / 2]) * yield_
    np.testing.assert_allclose(harmonics[0], expected, rtol=1e-14)
    np.testing.assert_array_equal(harmonics[1], 0.)


@pytest.mark.parametrize("backend", ["generic", "fused-looks"])
def test_point_response_of_free_spreading_closed_form(backend):
    """Only t_{b,000} = exp(-mu r)/(4 pi r^2) exp(i w r / v): g = A alpha_0 sum_b w eta h_b0 / sqrt(4 pi) t_b."""
    omega = np.array([0., .3])
    absorption = np.array([.02, .05])
    speed = np.array([.22, .21])
    bundle = uniform_ge2_bundle(absorption_per_m=absorption, speed_m_per_ns=speed, omega_per_ns=omega)
    wavelength, weight, index, efficiency = np.array([400., 500.]), np.array([60., 40.]), np.array([1.35, 1.34]), \
        np.array([.3, .2])
    evaluate = cone_point_evaluator(bundle, impact_m=6., look=np.array([.6, 0., .8]), alpha=np.array([2., .4, .1, .01]),
                                    wavelength_nm=wavelength, wavelength_weight_nm=weight, phase_index=index,
                                    efficiency=efficiency, effective_area_m2=1.5, backend=backend)
    u = np.array([-20., -3., 0., 4., 25.])
    r = np.hypot(6., u)
    h0 = cone_harmonics(wavelength, index, beta=1., degree=0)[:, 0]
    table = np.exp(-absorption[None, :, None] * r[:, None, None]) / (4 * np.pi * r[:, None, None]**2) \
        * np.exp(1j * omega[None, None, :] * r[:, None, None] / speed[None, :, None])
    expected = 1.5 * 2. * np.einsum('b,pbf->pf', weight * efficiency * h0 / np.sqrt(4 * np.pi), table)
    np.testing.assert_allclose(evaluate(u), expected, rtol=1e-12)


def test_fused_orientation_contraction_matches_generic_spectral_apply():
    """The compiled ten-look kernel and the generic table apply agree on random tables."""
    rng = np.random.default_rng(123)
    pairs = [(degree, mu) for degree in range(4) for mu in range(degree + 1)]
    shape = (2, 3, 4, 10, 4, 3)
    bundle = dict(degree=3, acceptance_degree=3, omega=np.array([0., .2, .8]),
                  pair_lambda=np.array([p[0] for p in pairs]), pair_mu=np.array([p[1] for p in pairs]),
                  log_r=np.log([3., 10., 100., 300.]),
                  coefficients=(rng.normal(size=shape) + 1j * rng.normal(size=shape)) * 1e-3,
                  absorption=np.array([.05, .03]), speed=np.array([.22, .225]), phase='flight')
    looks = np.array([[0., 0., 1.], [.6, 0., .8], [-.5, np.sqrt(.5), .5]])
    kwargs = dict(impact_m=7., look=looks, alpha=np.array([4., 2., .3, -.04]), wavelength_nm=[400., 500.],
                  wavelength_weight_nm=[100., 100.], phase_index=[1.35, 1.33], efficiency=[.2, .1], beta=1.)
    u = np.array([-50., -3., 0., 10., 250.])
    np.testing.assert_allclose(cone_point_evaluator(bundle, **kwargs)(u),
                               cone_point_evaluator(bundle, backend='fused-looks', **kwargs)(u), rtol=2e-13, atol=1e-22)


def test_ten_looks_reproduce_any_cubic_of_the_look():
    """g(n) = sum_m f_m(n) g^m exactly for a cubic in n_x, n_z; the look matrix is well conditioned."""
    looks = orientation_basis_looks()
    matrix = look_polynomials(looks)
    assert matrix.shape == (MONOMIALS, MONOMIALS)
    # candidates mirrored in n_z have equal norms, so rounding picks the set: 26.96 on macOS, 24.61 on Linux
    assert np.linalg.cond(matrix) < 30
    coefficients = np.linspace(-1, 2, MONOMIALS)
    evaluate = lambda u: np.broadcast_to((matrix @ coefficients)[:, None, None], (MONOMIALS, len(u), 1)).astype(complex)
    row = build_track_ge2_orientation_row(evaluate, np.array([-1., 1.]), np.array([0.]))
    look = np.array([.3, -.4, np.sqrt(.75)])
    value = look_polynomials(look) @ row.prefix[-1].real
    assert value == pytest.approx(2 * look_polynomials(look) @ coefficients, rel=1e-13)


def test_axial_edges_reach_the_radial_window():
    """Edges end on the sphere rho^2 + u^2 = r_max^2, steps at most MAX_PANEL_M and ASINH_STEP in asinh(u/rho)."""
    for rho in [3.01, 25., 100., 299.]:
        edges = track_ge2_axial_edges(rho, 300.)
        assert np.max(np.diff(edges)) <= MAX_PANEL_M + 1e-12
        assert np.max(np.diff(np.arcsinh(edges / rho))) <= ASINH_STEP + 1e-12
        np.testing.assert_allclose(rho * rho + edges[[0, -1]]**2, 300.**2, rtol=2e-15)
    with pytest.raises(ValueError):
        track_ge2_axial_edges(300., 300.)


def test_row_primitive_equals_build_per_monomial_and_row_refuses_bad_clock():
    """Column m W + w of the row is SegmentPrimitive.build of g^m; the row applies the same checks as build."""
    omega = np.array([0., .3])
    edges = np.array([-1., 0.5, 2.])
    looks = orientation_basis_looks()
    inverse = np.linalg.inv(look_polynomials(looks))
    values = lambda u: np.exp(1j * omega[None, :] * u[:, None]) * (1 + looks[:, 0, None, None] * u[None, :, None])
    row = build_track_ge2_orientation_row(values, edges, omega, order=6, clock_ns_per_m=3.3)
    monomial = lambda m: (lambda u: np.einsum('k,kpf->pf', inverse[m], values(u)))
    for m in (0, 3):
        single = SegmentPrimitive.build(monomial(m), edges, omega, order=6, clock_ns_per_m=3.3)
        np.testing.assert_allclose(row.prefix[:, m * 2:(m + 1) * 2], single.prefix, rtol=1e-12, atol=1e-13)
    with pytest.raises(ValueError):
        build_track_ge2_orientation_row(values, edges, omega, clock_ns_per_m=-1.)
