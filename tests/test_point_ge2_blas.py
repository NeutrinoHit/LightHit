"""The BLAS operator retains the scalar operator's full source and spectrum."""
import numpy as np
import pytest
from scipy.interpolate import CubicSpline
from lighthit.axial_source import AxisFrame
from lighthit.axial_fast import harmonic_layout
from lighthit.muon.point_ge2 import apply_point_spectral
import lighthit.muon.point_ge2_blas as blas
from lighthit.muon.point_ge2_blas import apply_point_spectral_blas, coefficient_matrix
from lighthit.readout import inverse_bins
from collections import OrderedDict


def clear_matrix_cache():
    """Empty the persistent coefficient-matrix cache."""
    blas._matrix_cache.clear()
    blas._matrix_cache_bytes = 0


def _case(degree=6, m=4, detector_degree=3, strided=False):
    rng = np.random.default_rng(241)
    nlam = 3
    omega = np.linspace(0., 1.2, 11)
    log_r = np.log([3., 8., 20., 50., 100., 300.])
    pairs = [(ell, mu) for ell in range(detector_degree+1) for mu in range(ell+1)]
    shape = (nlam, len(log_r)-1, degree+1, len(pairs), 4, len(omega))
    coefficients = (rng.normal(size=shape)+1j*rng.normal(size=shape)).astype(np.complex64)
    if strided:
        storage = np.zeros(shape[:-1]+(2*shape[-1],), np.complex64)
        storage[..., ::2] = coefficients
        coefficients = storage[..., ::2]
    bundle = dict(degree=degree, acceptance_degree=detector_degree,
        omega=omega, log_r=log_r, pair_lambda=np.array([p[0] for p in pairs]),
        pair_mu=np.array([p[1] for p in pairs]), coefficients=coefficients,
        absorption=np.array([.03, .04, .06]), speed=np.array([.22, .218, .215]),
        phase='flight')
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    if np.linalg.det(rotation) < 0:
        rotation[:, 0] *= -1
    frame = AxisFrame(np.array([3., 5., 7.]), rotation[:, 2], rotation[:, 0], rotation[:, 1])
    points = rng.normal(size=(31, 3))*30.
    points[-1] = [2000., 2000., 2000.]  # outside the cache window
    points[-2] = [40., 1., 20.]        # coincident with OM0: below radial window
    receivers = np.array([[40., 1., 20.], [-20., 30., -40.], [1., 1., 90.]])
    looks = rng.normal(size=receivers.shape)
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    times = rng.uniform(-20., 4000., len(points))
    kept = harmonic_layout(degree, m).kept
    angular = rng.normal(size=(nlam, len(points), len(kept)))
    angular[1, 1::2] = 0.             # wavelength-specific Cherenkov thresholds
    angular[:, 3] = 0.
    scales = rng.uniform(.1, 2., size=(nlam, len(receivers)))
    scales[2, 1] = 0.
    alpha = rng.uniform(-1., 1., detector_degree+1)
    return bundle, frame, points, angular, times, receivers, looks, alpha, scales


def _check(reference, candidate):
    error = np.max(np.abs(candidate-reference))/max(np.max(np.abs(reference)), 1e-300)
    assert error < 1e-12


@pytest.mark.parametrize('flight', [False, True])
@pytest.mark.parametrize('degree,m,out', [(4, 0, 2), (6, 3, 3)])
@pytest.mark.parametrize('strided', [False, True])
def test_blas_signed_spectrum_and_bins(flight, degree, m, out, strided):
    args = _case(degree, m, out, strided)
    args[0]['phase'] = 'flight' if flight else 'absolute'
    reference = apply_point_spectral(*args, azimuthal_degree=m)
    actual = apply_point_spectral_blas(*args, azimuthal_degree=m,
        block_size=7, pair_budget_bytes=1024)
    _check(reference, actual)
    omega = args[0]['omega']
    fine = np.linspace(0., 1.2, 51)
    edges = np.linspace(-10., 150., 49)
    rb = inverse_bins(fine, CubicSpline(omega, reference, axis=0)(fine), edges)
    ab = inverse_bins(fine, CubicSpline(omega, actual, axis=0)(fine), edges)
    _check(rb, ab)


def test_mutable_pack_and_readonly_view_observe_mutation():
    clear_matrix_cache()
    args = _case()
    first = apply_point_spectral_blas(*args, block_size=11)
    assert len(blas._matrix_cache) == 0
    args[0]['coefficients'] *= 1.3
    second = apply_point_spectral_blas(*args, block_size=11)
    _check(apply_point_spectral(*args), second)
    # A readonly view must not enter the persistent cache while its base is writable.
    view = args[0]['coefficients'].view()
    view.flags.writeable = False
    args[0]['coefficients'] = view
    third = apply_point_spectral_blas(*args, block_size=11)
    assert len(blas._matrix_cache) == 0
    view.base[...] *= 2.
    fourth = apply_point_spectral_blas(*args, block_size=11)
    _check(third*2., fourth)


def test_readonly_cache_bounded_and_distinguishes_pack_layouts(monkeypatch):
    import lighthit.muon.point_ge2_blas as module
    clear_matrix_cache()
    args = _case()
    co = args[0]['coefficients']
    co.flags.writeable = False
    one = coefficient_matrix(co, 0, 0, OrderedDict())
    assert coefficient_matrix(co.view(), 0, 0, OrderedDict()) is one
    limit = one.nbytes*2
    monkeypatch.setattr(module, 'MATRIX_CACHE_BYTES', limit)
    for band in range(3):
        coefficient_matrix(co, band, 1, OrderedDict())
    assert blas._matrix_cache_bytes <= limit
    other = np.array(co*3)
    other.flags.writeable = False
    three = coefficient_matrix(other, 0, 0, OrderedDict())
    np.testing.assert_array_equal(three[:, 0::2], other[0, 0].reshape(-1, 11).real)
    np.testing.assert_array_equal(three[:, 1::2], other[0, 0].reshape(-1, 11).imag)
    clear_matrix_cache()


def test_radial_clip_and_global_clock_shift():
    args = _case()
    reference = apply_point_spectral(*args, radial_window_m=(20., 100.))
    actual = apply_point_spectral_blas(*args, radial_window_m=(20., 100.), block_size=9)
    _check(reference, actual)
    shifted = list(args)
    shifted[4] = args[4]+1e6
    result = apply_point_spectral_blas(*shifted, radial_window_m=(20., 100.), block_size=9)
    np.testing.assert_allclose(result,
        actual*np.exp(1j*args[0]['omega']*1e6)[:, None], rtol=3e-9,
        atol=3e-9*np.abs(actual).max())


def test_empty_and_dark_source():
    args = list(_case())
    args[3][:] = 0.
    np.testing.assert_array_equal(apply_point_spectral_blas(*args), np.zeros((11, 3)))
    args[2] = args[2][:0]
    args[3] = args[3][:, :0]
    args[4] = args[4][:0]
    np.testing.assert_array_equal(apply_point_spectral_blas(*args), np.zeros((11, 3)))


@pytest.mark.parametrize('keyword,value', [('block_size', 0), ('pair_budget_bytes', 0),
    ('azimuthal_degree', -1), ('radial_window_m', (1., 400.))])
def test_invalid_controls(keyword, value):
    with pytest.raises(ValueError):
        apply_point_spectral_blas(*_case(), **{keyword: value})


def test_exact_knots_and_adjacent_floats_discontinuous_coefficients():
    # Discontinuous random interval coefficients make selecting the wrong
    # interval observable; a normal smooth cubic pack could conceal the error.
    args = list(_case(degree=4, m=2, detector_degree=3))
    args[1] = AxisFrame(np.zeros(3), np.array([0., 0., 1.]),
                       np.array([1., 0., 0.]), np.array([0., 1., 0.]))
    knots = np.exp(args[0]['log_r'])
    radii = np.array([adjacent for knot in knots for adjacent in
                     (np.nextafter(knot, 0.), knot, np.nextafter(knot, np.inf))])
    args[2] = np.column_stack((-radii, np.zeros((len(radii), 2))))
    rng = np.random.default_rng(97)
    args[3] = rng.normal(size=(3, len(radii), args[3].shape[2]))
    args[4] = rng.uniform(0., 100., len(radii))
    args[5] = np.zeros((1, 3))
    args[6] = np.array([[0., 0., 1.]])
    args[8] = np.ones((3, 1))
    for window in [(3., 300.), (float(knots[1]), float(knots[-2]))]:
        expected = apply_point_spectral(*args, azimuthal_degree=2, radial_window_m=window)
        actual = apply_point_spectral_blas(*args, azimuthal_degree=2,
            radial_window_m=window, block_size=4)
        _check(expected, actual)


def test_multi_per_item_matches_single_calls():
    from lighthit.muon.point_ge2_blas import apply_point_spectral_blas_multi
    bundle, frame, points, angular, times, receivers, looks, alpha, scales = _case(6, 3, 3)
    items = [(frame, points[:10], angular[:, :10], times[:10], np.array([0, 2])),
             (frame, points[10:25], angular[:, 10:25], times[10:25], np.array([1])),
             (frame, points[25:], angular[:, 25:], times[25:], np.array([0, 1, 2]))]
    per_item = apply_point_spectral_blas_multi(bundle, items, receivers, looks, alpha, scales,
        azimuthal_degree=3, precision='float64', per_item=True)
    summed = apply_point_spectral_blas_multi(bundle, items, receivers, looks, alpha, scales,
        azimuthal_degree=3, precision='float64')
    _check(summed, per_item.sum(0))
    for k, (f, p, a, t, target) in enumerate(items):
        single = apply_point_spectral_blas(bundle, f, p, a, t, receivers[target], looks[target], alpha,
            scales[:, target], azimuthal_degree=3)
        _check(single, per_item[k][:, target])
        others = np.setdiff1d(np.arange(len(receivers)), target)
        assert not per_item[k][:, others].any()


def test_greedy_skip_matches_sequential_choice():
    from lighthit.muon.joint_muon import _greedy_skip
    rng = np.random.default_rng(9)
    for _ in range(50):
        packets, receivers = int(rng.integers(0, 30)), int(rng.integers(1, 8))
        predicted = rng.normal(size=(packets, receivers))*rng.exponential(1., (packets, 1))
        candidate = rng.uniform(size=(packets, receivers)) < .6
        cost = rng.integers(1, 50, packets).astype(float)
        budget = 1e-1*abs(predicted.sum(0)); budget[0] = 0.
        skip, omitted = _greedy_skip(predicted, candidate, cost, budget, 3.)
        for j in range(receivers):
            pool = [n for n in range(packets) if candidate[n, j]]
            expected = np.zeros(packets, bool); used = 0.
            if pool and budget[j] > 0:
                ratio = np.array([cost[n]/max(3.*abs(predicted[n, j]), 1e-300) for n in pool])
                for index in np.argsort(-ratio, kind='stable'):
                    n = pool[index]; charge = 3.*abs(predicted[n, j])
                    if used+charge <= budget[j]:
                        used += charge; expected[n] = True
            np.testing.assert_array_equal(skip[:, j], expected)
            assert omitted[j] == used/3.


def numpy_operator(bundle, frame, points_m, angular, times_ns, receivers_m, looks, alpha, out_scale, *,
                   azimuthal_degree, radial_window_m=(3., 300.)):
    r"""The operator of the module docstring of :mod:`lighthit.muon.point_ge2_blas` as a plain sum.

    .. math::
        G_j(\omega) = \sum_{p,b} s_{bj}\frac{e^{-\mu_{a,b} r}}{4\pi r^2}e^{i\omega(t_p + r/v_b)}
        \sum_{\ell,\kappa} W_{\ell\kappa} \sum_q c^{(q)}_{b i \ell\kappa}(\omega)\tau^{3-q},

    with the geometry, harmonics and rotation rows of :mod:`lighthit.rotation` and
    :func:`lighthit.axial_source.real_spherical_harmonics` (numpy, not the Numba helpers).
    """
    from lighthit.axial_source import real_spherical_harmonics
    from lighthit.rotation import components_in_frame, pair_frame, real_rotation_rows
    degree, detector_degree = int(bundle['degree']), int(bundle['acceptance_degree'])
    max_m = min(degree, azimuthal_degree)
    starts = harmonic_layout(degree, max_m).degree_start
    omega, log_r = bundle['omega'], bundle['log_r']
    points = frame.rotate(points_m - frame.centre_m)
    receivers = frame.rotate(receivers_m - frame.centre_m)
    axes = frame.rotate(looks)
    result = np.zeros((len(omega), len(receivers)), complex)
    for j in range(len(receivers)):
        for p in range(len(points)):
            difference = receivers[j] - points[p]
            radius = float(np.linalg.norm(difference))
            if radius < radial_window_m[0] or radius > radial_window_m[1]:
                continue
            separation = pair_frame(difference[None])
            axis = components_in_frame(axes[j][None], separation.cos_theta, separation.phi)
            harmonics = real_spherical_harmonics(detector_degree, axis)[0]
            rows = real_rotation_rows(degree, max_out=detector_degree, max_in=max_m,
                                      cos_theta=separation.cos_theta, phi=separation.phi)[0]
            interval = min(max(np.searchsorted(log_r, np.log(radius), side='right') - 1, 0), len(log_r) - 2)
            tau = np.log(radius) - log_r[interval]
            for band in range(len(bundle['absorption'])):
                spectrum = np.zeros(len(omega), complex)
                for ell in range(degree + 1):
                    keep = min(ell, max_m)
                    source = np.zeros(2 * max_m + 1)
                    source[max_m - keep:max_m + keep + 1] = angular[band, p, starts[ell]:starts[ell + 1]]
                    turned = rows[ell] @ source
                    for kappa, (out_degree, mu) in enumerate(zip(bundle['pair_lambda'], bundle['pair_mu'])):
                        centre = out_degree * out_degree + out_degree
                        weight = alpha[out_degree] * harmonics[centre + mu] * turned[detector_degree + mu]
                        if mu:
                            weight += alpha[out_degree] * harmonics[centre - mu] * turned[detector_degree - mu]
                        cubic = bundle['coefficients'][band, interval, ell, kappa]
                        spectrum += weight * sum(cubic[q] * tau ** (3 - q) for q in range(4))
                delay = radius / bundle['speed'][band] if bundle['phase'] == 'flight' else 0.
                result[:, j] += (out_scale[band, j] * np.exp(-bundle['absorption'][band] * radius)
                                 / (4 * np.pi * radius ** 2) * np.exp(1j * omega * (times_ns[p] + delay))
                                 * spectrum)
    return result


@pytest.mark.parametrize('flight', [False, True])
@pytest.mark.parametrize('degree,m,out', [(4, 0, 2), (6, 3, 3), (3, 4, 1)])
def test_blas_equals_the_plain_sum_of_the_formula(flight, degree, m, out):
    args = _case(degree, m, out)
    args[0]['phase'] = 'flight' if flight else 'absolute'
    args[0]['coefficients'] = args[0]['coefficients'].astype(complex)
    expected = numpy_operator(*args, azimuthal_degree=m)
    _check(expected, apply_point_spectral_blas(*args, azimuthal_degree=m, block_size=5))


def test_isotropic_point_with_constant_coefficients_is_the_attenuated_inverse_square():
    r"""An isotropic source, :math:`S_{00} = \sqrt{4\pi}`, an isotropic OM, :math:`\alpha_0 = \sqrt{4\pi}`,
    and the coefficient of :math:`\tau^0` equal to 1: :math:`W = \alpha_0 Y_{00} S_{00} = \sqrt{4\pi}`
    with :math:`Y_{00} = 1/\sqrt{4\pi}`, so

    .. math:: G_j(\omega) = \sqrt{4\pi}\, s\, \frac{e^{-\mu_a r}}{4\pi r^2}\, e^{i\omega(t + r/v)} .
    """
    omega = np.linspace(0., 1.2, 7)
    log_r = np.log([3., 10., 30., 100., 300.])
    coefficients = np.zeros((1, len(log_r) - 1, 1, 1, 4, len(omega)), complex)
    coefficients[..., 3, :] = 1.
    bundle = dict(degree=0, acceptance_degree=0, omega=omega, log_r=log_r, pair_lambda=np.array([0]),
                  pair_mu=np.array([0]), coefficients=coefficients, absorption=np.array([.04]),
                  speed=np.array([.22]), phase='flight')
    frame = AxisFrame(np.zeros(3), np.array([0., 0., 1.]), np.array([1., 0., 0.]), np.array([0., 1., 0.]))
    radius = np.array([4., 12.5, 70., 250.])
    receivers = np.column_stack((radius, np.zeros((len(radius), 2))))
    root = np.sqrt(4 * np.pi)
    scale = 2.0
    actual = apply_point_spectral_blas(bundle, frame, np.zeros((1, 3)), np.full((1, 1, 1), root),
                                       np.array([5.]), receivers, np.tile([0., 0., 1.], (len(radius), 1)),
                                       np.array([root]), np.full((1, len(radius)), scale), azimuthal_degree=0)
    expected = (root * scale * np.exp(-.04 * radius) / (4 * np.pi * radius ** 2)
                * np.exp(1j * omega[:, None] * (5. + radius / .22)))
    _check(expected, actual)
