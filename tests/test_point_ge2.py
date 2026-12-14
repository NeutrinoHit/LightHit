"""The point operator of order >= 2: the complex-field route, the clock, an isotropic pair and the limits."""
import numpy as np
import pytest

from lighthit.axial_fast import harmonic_layout
from lighthit.axial_source import AxialSource, AxisFrame
from lighthit.basis_response import response_per_band
from lighthit.muon.point_ge2 import apply_point_spectral

IDENTITY = AxisFrame(centre_m=np.zeros(3), axis=np.array([0., 0., 1.]),
                     first=np.array([1., 0., 0.]), second=np.array([0., 1., 0.]))


def random_bundle(rng, *, bands, degree, detector_degree, omega, log_r, flight):
    """A table of random complex coefficients for every (band, interval, l, pair, q, omega)."""
    pairs = [(ell, mu) for ell in range(detector_degree + 1) for mu in range(ell + 1)]
    shape = (bands, len(log_r) - 1, degree + 1, len(pairs), 4, len(omega))
    return dict(degree=degree, acceptance_degree=detector_degree, omega=omega, log_r=log_r,
                pair_lambda=np.array([pair[0] for pair in pairs]),
                pair_mu=np.array([pair[1] for pair in pairs]),
                coefficients=rng.normal(size=shape) + 1j * rng.normal(size=shape),
                absorption=np.array([.04, .06]), speed=np.array([.22, .215]),
                phase='flight' if flight else 'absolute')


@pytest.mark.parametrize('degree,m,detector_degree', [(4, 0, 2), (5, 2, 3)])
@pytest.mark.parametrize('flight', [False, True])
def test_point_factorisation_matches_complex_source(degree, m, detector_degree, flight):
    rng = np.random.default_rng(5)
    bands = 2
    omega = np.linspace(0, 1.2, 9)
    bundle = random_bundle(rng, bands=bands, degree=degree, detector_degree=detector_degree,
                           omega=omega, log_r=np.linspace(np.log(3), np.log(300), 6), flight=flight)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    frame = AxisFrame(np.array([3., 5., 7.]), rotation[:, 2], rotation[:, 0], rotation[:, 1])
    points = np.array([[1., 2., 3.], [2., 4., 6.], [-3., 4., 10.], [2., 1., 2000.]])
    receivers = np.array([[40., 1., 20.], [-20., 30., -40.]])
    looks = np.tile([0., 0., 1.], (2, 1))
    times = np.array([1., 30., 5000., 8000.])
    layout = harmonic_layout(degree, m)
    angular = rng.normal(size=(bands, len(points), len(layout.kept)))
    angular[1, 1] = 0
    scale = rng.uniform(.1, 2, size=(bands, 2))
    alpha = rng.uniform(.2, 1, size=detector_degree + 1)

    # the same light as complex channels exp(i omega (t_p - t_0)) of an AxialSource
    local = frame.rotate(points - frame.centre_m)
    reference = times.min()
    sources = []
    for values in angular:
        phase = np.exp(1j * (times - reference)[None, :] * omega[:, None]).T
        channels = values[:, :, None] * phase[:, None, :]
        sources.append(AxialSource(frame, local[:, 2], local[:, :2], channels, layout.kept,
                                   layout.channel_degree, degree, m, reference, {}))
    expected = response_per_band(bundle, sources, receivers, looks, alpha, scale,
                                 channel_dtype=np.complex128, radial_window_m=(3., 300.))
    arguments = dict(bundle=bundle, frame=frame, points_m=points, angular=angular, times_ns=times,
                     receivers_m=receivers, looks=looks, alpha=alpha, out_scale=scale,
                     azimuthal_degree=m)
    actual = apply_point_spectral(**arguments)
    np.testing.assert_allclose(actual, expected, rtol=3e-12, atol=3e-12 * abs(expected).max())

    # Changing the global source clock may only multiply the Fourier spectrum
    # by its exact phase. A 1 ms offset exceeds the cached delay period.
    shifted = apply_point_spectral(**dict(arguments, times_ns=times + 1e6))
    np.testing.assert_allclose(shifted, actual * np.exp(1j * omega * 1e6)[:, None],
                               rtol=3e-9, atol=3e-9 * abs(actual).max())

    with pytest.raises(ValueError, match='must be real'):
        apply_point_spectral(**dict(arguments, angular=angular + 0j))
    with pytest.raises(ValueError, match='three coordinates'):
        apply_point_spectral(**dict(arguments, receivers_m=receivers[:, :2], looks=looks[:, :2]))
    with pytest.raises(ValueError, match='one-dimensional'):
        apply_point_spectral(**dict(arguments, times_ns=times[:, None]))
    with pytest.raises(ValueError, match='scalar or blas'):
        apply_point_spectral(**arguments, backend='gpu')


def isotropic_pair(*, radius_m, absorption_per_m, window, flight=True, offset_m=(0., 0.)):
    """One isotropic point and one isotropic OM with the constant radial coefficient 1."""
    omega = np.array([0., .3])
    coefficients = np.zeros((1, 1, 1, 1, 4, 2), complex)
    coefficients[..., 3, :] = 1.
    bundle = dict(degree=0, acceptance_degree=0, omega=omega, log_r=np.log([1., 50.]),
                  pair_lambda=np.array([0]), pair_mu=np.array([0]), coefficients=coefficients,
                  absorption=np.array([absorption_per_m]), speed=np.array([.2]),
                  phase='flight' if flight else 'absolute')
    return apply_point_spectral(
        bundle, IDENTITY, points_m=np.array([[offset_m[0], offset_m[1], 0.]]),
        angular=np.full((1, 1, 1), 2.), times_ns=np.array([7.]),
        receivers_m=np.array([[0., 0., radius_m]]), looks=np.array([[1., 0., 0.]]),
        alpha=np.array([.5]), out_scale=np.full((1, 1), 3.), radial_window_m=window), omega


@pytest.mark.parametrize('flight', [False, True])
def test_isotropic_pair_is_the_attenuated_inverse_square(flight):
    """G = s alpha_0 S_00 / sqrt(4 pi) exp(-mu_a r) / (4 pi r^2) exp(i omega (t + r/v))."""
    spectrum, omega = isotropic_pair(radius_m=10., absorption_per_m=.05, window=(1., 50.),
                                     flight=flight)
    arrival = 7. + (10. / .2 if flight else 0.)
    expected = (3. * .5 * 2. / np.sqrt(4 * np.pi) * np.exp(-.5) / (4 * np.pi * 100.)
                * np.exp(1j * omega * arrival))
    np.testing.assert_allclose(spectrum[:, 0], expected, rtol=1e-14)


def test_radial_window_keeps_its_edges():
    """A pair exactly at an edge of the window is kept; just outside, it is skipped."""
    inside, _ = isotropic_pair(radius_m=10., absorption_per_m=0., window=(10., 20.))
    upper, _ = isotropic_pair(radius_m=10., absorption_per_m=0., window=(5., 10.))
    outside, _ = isotropic_pair(radius_m=10., absorption_per_m=0., window=(10.5, 20.))
    assert np.all(inside != 0)
    np.testing.assert_array_equal(inside, upper)
    np.testing.assert_array_equal(outside, 0)


def test_polar_axis_is_the_limit_of_nearby_pairs():
    """On the polar axis phi = 0; the result is the limit of pairs slightly off the axis."""
    rng = np.random.default_rng(11)
    omega = np.array([0., .4])
    bundle = random_bundle(rng, bands=2, degree=4, detector_degree=3, omega=omega,
                           log_r=np.log([1., 8., 64.]), flight=True)
    layout = harmonic_layout(4, 3)
    angular = rng.normal(size=(2, 1, len(layout.kept)))
    looks = np.array([[.3, -.5, .8]]) / np.linalg.norm([.3, -.5, .8])

    def spectrum(offset_m):
        return apply_point_spectral(
            bundle, IDENTITY, points_m=np.array([[offset_m, 0., -12.]]), angular=angular,
            times_ns=np.zeros(1), receivers_m=np.zeros((1, 3)), looks=looks,
            alpha=np.array([1., .7, .4, .2]), out_scale=np.ones((2, 1)), azimuthal_degree=3,
            radial_window_m=(1., 64.))

    on_axis = spectrum(0.)
    near_axis = spectrum(1e-7)
    np.testing.assert_allclose(near_axis, on_axis, rtol=1e-7, atol=1e-7 * abs(on_axis).max())


def test_no_points_give_a_zero_spectrum():
    coefficients = np.zeros((1, 1, 1, 1, 4, 2), complex)
    bundle = dict(degree=0, acceptance_degree=0, omega=np.array([0., .3]), log_r=np.log([1., 50.]),
                  pair_lambda=np.array([0]), pair_mu=np.array([0]), coefficients=coefficients,
                  absorption=np.zeros(1), speed=np.array([.2]), phase='flight')
    empty = apply_point_spectral(bundle, IDENTITY, points_m=np.zeros((0, 3)),
                                 angular=np.zeros((1, 0, 1)), times_ns=np.zeros(0),
                                 receivers_m=np.zeros((2, 3)), looks=np.zeros((2, 3)),
                                 alpha=np.ones(1), out_scale=np.ones((1, 2)))
    np.testing.assert_array_equal(empty, np.zeros((2, 2), complex))


def coincident_pair(*, log_r, window, backend):
    """One isotropic point on an OM (r = 0) with the constant radial coefficient 1."""
    coefficients = np.zeros((1, 1, 1, len(log_r) - 1, 4, 2), complex)
    coefficients[..., 3, :] = 1.
    bundle = dict(degree=0, acceptance_degree=0, omega=np.array([0., .3]), log_r=np.asarray(log_r),
                  pair_lambda=np.array([0]), pair_mu=np.array([0]), coefficients=coefficients,
                  absorption=np.zeros(1), speed=np.array([.2]), phase='flight')
    return apply_point_spectral(
        bundle, IDENTITY, points_m=np.zeros((1, 3)), angular=np.full((1, 1, 1), 2.),
        times_ns=np.zeros(1), receivers_m=np.zeros((1, 3)), looks=np.array([[1., 0., 0.]]),
        alpha=np.ones(1), out_scale=np.ones((1, 1)), radial_window_m=window, backend=backend)


@pytest.mark.parametrize('backend', ['scalar', 'blas'])
@pytest.mark.parametrize('log_r', [np.log([1e-10, 4.]), np.array([-800., np.log(4.)])])
def test_a_window_from_zero_is_refused_and_a_point_on_the_om_is_skipped(backend, log_r):
    """r = 0 has no ln r: a window that starts at 0 is refused, also when the first grid
    radius exp(ln r_0) is below 1e-9 m or underflows to 0; inside the grid the pair is skipped."""
    with pytest.raises(ValueError, match='radial window'):
        coincident_pair(log_r=log_r, window=(0., 4.), backend=backend)
    spectrum = coincident_pair(log_r=np.log([1e-10, 4.]), window=(1e-10, 4.), backend=backend)
    np.testing.assert_array_equal(spectrum, 0)


@pytest.mark.parametrize('side', [0, 1])
def test_both_backends_refuse_the_same_windows(side):
    """The scalar and BLAS backends share one window check: just inside the grid ends
    both accept, a relative 1e-12 outside both refuse."""
    log_r = np.log([.5, 4.])
    ends = np.exp(log_r)
    for factor, accepted in [(1., True), (1 + 1e-12 * (1 if side else -1), False)]:
        window = [ends[0], ends[1]]
        window[side] = ends[side] * factor
        outcomes = []
        for backend in ('scalar', 'blas'):
            try:
                coincident_pair(log_r=log_r, window=tuple(window), backend=backend)
                outcomes.append(True)
            except ValueError:
                outcomes.append(False)
        assert outcomes == [accepted, accepted]
