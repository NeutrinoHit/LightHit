"""The cone in delta = 1/beta - 1 and the stopping-tail compiler."""
import numpy as np
import pytest
from scipy.special import eval_legendre

from lighthit import SpectralLightElements
from lighthit.muon.ge2_beta_response import cone_beta_quadratic, cone_beta_taylor, subdivide_tail_elements

WAVELENGTH_NM = np.array([370., 480., 550.])
PHASE_INDEX = np.array([1.36, 1.35, 1.34])


def exact_cone(delta, wavelength_nm=WAVELENGTH_NM, phase_index=PHASE_INDEX, degree=32):
    """h_bl(delta) = sqrt((2l + 1)/4 pi) (1 - x_b^2) P_l(x_b) / lambda_b^2, x_b = (1 + delta)/n_b."""
    ell = np.arange(degree + 1)
    x = (1 + delta) / phase_index[:, None]
    return (1 - x * x) * eval_legendre(ell[None, :], x) * np.sqrt((2 * ell + 1) / (4 * np.pi))[None, :] \
        / wavelength_nm[:, None]**2


def series(modes, delta):
    """h(0) + delta h1 + delta^2 h2."""
    return sum(modes[k] * delta**k for k in range(3))


def test_subdivision_preserves_spectral_weight_and_clock():
    source = SpectralLightElements(start_m=np.array([[1., 2., 3.], [8., 2., 3.]]),
                                   direction=np.array([[1., 0., 0.], [0., 1., 0.]]), length_m=np.array([7., .2]),
                                   coefficient0=np.array([14., .4]), coefficient2=np.array([-15., -.8]),
                                   beta=np.array([.97, .8]), start_ns=np.array([10., 40.]),
                                   end_ns=np.array([38., 41.]), row_index=np.arange(2), uid=np.array([0, 0]),
                                   cone_model='spectral')
    parts = subdivide_tail_elements(source, .125)
    assert parts.length_m.max() <= .125
    np.testing.assert_allclose(parts.coefficient0.sum(), source.coefficient0.sum())
    np.testing.assert_allclose(parts.coefficient2.sum(), source.coefficient2.sum())
    np.testing.assert_allclose(parts.start_m[55] + parts.length_m[55] * parts.direction[55], [8., 2., 3.])
    np.testing.assert_allclose(parts.end_ns[55], 38.)
    np.testing.assert_allclose(parts.end_ns[-1], 41.)
    np.testing.assert_allclose((parts.end_ns[:56] - parts.start_ns[:56]) / parts.length_m[:56], 4.)
    assert np.all(parts.beta[:56] == .97) and np.all(parts.beta[56:] == .8)
    with pytest.raises(ValueError):
        subdivide_tail_elements(source, 0)


def test_cone_response_taylor_remainder_is_cubic():
    """Halving delta divides the remainder of the Taylor series by 8."""
    wavelength, n = np.array([370., 550.]), np.array([1.36, 1.34])
    coefficients = cone_beta_taylor(wavelength, n, 32)
    errors = [np.max(abs(exact_cone(delta, wavelength, n) - series(coefficients, delta))) for delta in [1e-4, 5e-5]]
    assert 7.8 < errors[0] / errors[1] < 8.2


def test_quadratic_cone_keeps_two_modes_and_exact_beta_one():
    coefficients = cone_beta_quadratic(WAVELENGTH_NM, PHASE_INDEX, degree=32, beta_min=.99)
    taylor = cone_beta_taylor(WAVELENGTH_NM, PHASE_INDEX, 32)
    assert coefficients.shape == taylor.shape
    np.testing.assert_array_equal(coefficients[0], taylor[0])
    maximum = 1 / .99 - 1
    for delta in [maximum / 2, maximum]:
        np.testing.assert_allclose(series(coefficients, delta), exact_cone(delta), rtol=1e-12, atol=1e-21)
    # cones between the nodes: the parabola beats the Taylor series
    points = np.linspace(0, maximum, 41)
    parabola_error = max(np.max(abs(series(coefficients, d) - exact_cone(d))) for d in points)
    taylor_error = max(np.max(abs(series(taylor, d) - exact_cone(d))) for d in points)
    assert parabola_error < taylor_error / 4
    np.testing.assert_array_equal(cone_beta_quadratic(WAVELENGTH_NM, PHASE_INDEX, degree=32, beta_min=1.), taylor)


def test_parabola_error_grows_as_delta_cubed_beyond_the_range():
    """Beyond delta_max the error is h'''/6 delta (delta - delta_max/2)(delta - delta_max), ~ delta^3."""
    beta_min = .999
    maximum = 1 / beta_min - 1
    modes = cone_beta_quadratic(WAVELENGTH_NM, PHASE_INDEX, degree=8, beta_min=beta_min)
    scaled = []
    for delta in [2 * maximum, 4 * maximum, 8 * maximum]:
        error = np.max(abs(series(modes, delta) - exact_cone(delta, degree=8)))
        scaled.append(error / (delta * (delta - maximum / 2) * (delta - maximum)))
    np.testing.assert_allclose(scaled, scaled[0], rtol=.03)


def test_tiny_range_falls_back_to_the_taylor_series():
    """For delta_max <= sqrt(eps) the three cones cancel to roundoff: the Taylor series is returned."""
    taylor = cone_beta_taylor(WAVELENGTH_NM, PHASE_INDEX, 8)
    tiny = cone_beta_quadratic(WAVELENGTH_NM, PHASE_INDEX, degree=8, beta_min=1 / (1 + 1e-8))
    np.testing.assert_array_equal(tiny, taylor)
    above = cone_beta_quadratic(WAVELENGTH_NM, PHASE_INDEX, degree=8, beta_min=1 / (1 + 1e-6))
    assert not np.array_equal(above[1:], taylor[1:])


@pytest.mark.parametrize('beta_min', [0., 1.01, .5, np.nan])
def test_quadratic_cone_rejects_unsupported_intervals(beta_min):
    with pytest.raises(ValueError, match='above-threshold'):
        cone_beta_quadratic([480.], [1.35], degree=32, beta_min=beta_min)


def test_cone_modes_agree_with_the_cone_of_the_point_response():
    """h(0) of the series and the parabola at delta_max/2 equal cone_harmonics of track_ge2_primitive."""
    from lighthit.muon.track_ge2_primitive import cone_harmonics
    np.testing.assert_allclose(cone_beta_taylor(WAVELENGTH_NM, PHASE_INDEX, 8)[0],
                               cone_harmonics(WAVELENGTH_NM, PHASE_INDEX, beta=1., degree=8), rtol=1e-13)
    modes = cone_beta_quadratic(WAVELENGTH_NM, PHASE_INDEX, degree=8, beta_min=.99)
    half = (1 / .99 - 1) / 2
    np.testing.assert_allclose(series(modes, half), cone_harmonics(WAVELENGTH_NM, PHASE_INDEX, beta=1 / (1 + half),
                                                                   degree=8), rtol=1e-11, atol=1e-21)


def test_taylor_h0_of_degree_zero_is_the_yield_over_sqrt_four_pi():
    n, wavelength = 1.35, 400.
    h0 = cone_beta_taylor(np.array([wavelength]), np.array([n]), 0, order=0)
    np.testing.assert_allclose(h0[0, 0, 0], (1 - 1 / n**2) / (np.sqrt(4 * np.pi) * wavelength**2), rtol=1e-14)


def test_cone_inputs_are_checked_the_same_way_in_both_functions():
    for bad in ([np.nan], [-400.]):
        with pytest.raises(ValueError, match='optical'):
            cone_beta_taylor(bad, [1.35], 4)
        with pytest.raises(ValueError, match='optical|above-threshold'):
            cone_beta_quadratic(bad, [1.35], 4, .99)
    with pytest.raises(ValueError, match='optical'):
        cone_beta_taylor([400.], [1.], 4)


def test_spectrum_is_referred_to_the_time_origin_with_the_readout_sign():
    from lighthit.muon.ge2_beta_response import _spectrum_relative_to_origin
    from lighthit.readout import inverse_bins
    omega = np.linspace(0., 5., 2001)
    absolute = np.exp(12j * omega)[:, None]
    relative = _spectrum_relative_to_origin(omega, absolute, np.array([9.5]))
    edges = np.array([0., 1., 2., 3.])
    bins = inverse_bins(omega, relative, edges, sigma_ns=.2)
    assert np.argmax(bins[0]) == 2 and bins[0, 2] > .9 * bins[0].sum()  # flash at 12 - 9.5 = 2.5 ns


def test_default_time_origin_is_the_slowest_light_from_the_first_piece():
    from types import SimpleNamespace
    from lighthit.muon.ge2_beta_response import _default_time_origin_ns
    from lighthit.constants import C_VACUUM_M_PER_NS
    kernel = SimpleNamespace(
        medium=SimpleNamespace(sample=lambda w: dict(group_index=np.array([1.38, 1.36]))),
        wavelength=SimpleNamespace(wavelength_nm=np.array([400., 500.])),
        detector=SimpleNamespace(positions_m=np.array([[3., 4., 0.], [0., 0., 10.]])))
    source = SimpleNamespace(start_ns=np.array([7., 2.]), start_m=np.array([[9., 9., 9.], [0., 0., 0.]]))
    origins = _default_time_origin_ns(kernel, source)
    np.testing.assert_allclose(origins, 2. + np.array([5., 10.]) * 1.36 / C_VACUUM_M_PER_NS)


def test_parabola_is_much_closer_than_taylor_over_the_range():
    """Maximum error over [0, delta_max], beta_min = .99, degree 8: about 8e-12 against 1.6e-10 (a factor 20)."""
    degree, beta_min = 8, .99
    deltas = np.linspace(0., 1 / beta_min - 1, 101)
    quadratic = cone_beta_quadratic(WAVELENGTH_NM, PHASE_INDEX, degree=degree, beta_min=beta_min)
    taylor = cone_beta_taylor(WAVELENGTH_NM, PHASE_INDEX, degree)
    error_quadratic = max(np.max(abs(exact_cone(d, degree=degree) - series(quadratic, d))) for d in deltas)
    error_taylor = max(np.max(abs(exact_cone(d, degree=degree) - series(taylor, d))) for d in deltas)
    assert error_taylor / error_quadratic > 15


@pytest.mark.parametrize('wavelength, phase_index, message', [
    ([400., 500.], [1.35], 'shape'),
    ([np.inf], [1.35], 'finite'),
    ([-400.], [1.35], 'positive'),
    ([400.], [1.0], 'exceed 1'),
])
def test_cone_input_errors_name_the_failed_condition(wavelength, phase_index, message):
    with pytest.raises(ValueError, match=message):
        cone_beta_taylor(wavelength, phase_index, 4)


def test_quadratic_errors_name_the_failed_condition():
    with pytest.raises(ValueError, match=r'in \(0, 1\]'):
        cone_beta_quadratic([400.], [1.35], 4, 1.5)
    with pytest.raises(ValueError, match='Cherenkov threshold'):
        cone_beta_quadratic([400.], [1.35], 4, .7)


def test_time_origins_are_checked():
    from lighthit.muon.ge2_beta_response import _checked_time_origins
    default = np.array([1., 2.])
    assert _checked_time_origins(None, default, 2) is default
    np.testing.assert_array_equal(_checked_time_origins([3, 4], default, 2), [3., 4.])
    with pytest.raises(ValueError, match=r'shape \(2,\)'):
        _checked_time_origins([3., 4., 5.], default, 2)
    with pytest.raises(ValueError, match='finite'):
        _checked_time_origins([3., np.nan], default, 2)


def test_subdivision_parts_follow_the_formula():
    """Piece of length 1 m cut by 0.3 m: N = 4, part j starts at j/4 and carries 1/4 of the clock."""
    piece = SpectralLightElements(
        start_m=np.array([[1., 2., 3.]]), direction=np.array([[0., 0., 1.]]), length_m=np.array([1.]),
        coefficient0=np.array([2.]), coefficient2=np.array([-2.]), beta=np.array([.9]),
        start_ns=np.array([10.]), end_ns=np.array([14.]), row_index=np.arange(1), uid=np.zeros(1, int))
    parts = subdivide_tail_elements(piece, .3)
    np.testing.assert_allclose(parts.start_m[:, 2], 3. + np.arange(4) / 4)
    np.testing.assert_allclose(parts.start_ns, [10., 11., 12., 13.])
    np.testing.assert_allclose(parts.end_ns, [11., 12., 13., 14.])
    np.testing.assert_allclose(parts.coefficient2, -.5)
