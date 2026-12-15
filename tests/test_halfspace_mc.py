"""Continuous-history reference: exact limits and complete path accounting."""
import numpy as np
import pytest

pytest.importorskip("numba")

from lighthit.medium import Medium
from lighthit.experimental.halfspace import SurfacePort
from lighthit.experimental.halfspace_boundary import HalfSpaceBoundary
from lighthit.experimental.halfspace_mc import sample_halfspace


def test_absorption_only_reference_and_exact_surface_entry():
    medium = Medium(.2, 0., .9, 1.47)
    sample = sample_halfspace(medium, HalfSpaceBoundary(1.4), SurfacePort.pencil(), photons=100, seed=1)
    balance = sample.photon_balance()
    assert balance["specular"] == pytest.approx(1/36)
    assert balance["absorbed"] == pytest.approx(35/36)
    assert balance["escaped"] == 0
    assert balance["residual"] == pytest.approx(0., abs=1e-15)


def test_full_hg_reference_matches_exact_isotropic_first_collision():
    medium = Medium(.2, 1., 0., 1.4)
    sample = sample_halfspace(medium, HalfSpaceBoundary(), SurfacePort.pencil(), photons=150000, seed=2271)
    estimate = sample.spectrum([[0., 0.]], [0.])
    exact = medium.scattering_per_m/(2*medium.extinction_per_m)*(1-np.log(2))
    assert abs(estimate.mean[0, 0, 1].real-exact) < 5*estimate.stderr_real[0, 0, 1]
    assert estimate.mean[0, 0, 0] == 0
    offset = .4
    estimate = sample.spectrum([[0., 0.]], [0.], absorption_offset_per_m=offset)
    exact = medium.scattering_per_m/(2*(medium.extinction_per_m+offset))*(1-np.log(2))
    assert abs(estimate.mean[0, 0, 1].real-exact) < 5*estimate.stderr_real[0, 0, 1]


def test_recorded_cell_lengths_include_reflections_and_time_accounting():
    medium = Medium(.2, 1., .3, 1.4)
    # This cell contains every finite history in this bounded sample.
    cell = np.array([[[-1e8, -1e8, 0.], [1e8, 1e8, 1e8]]])
    sample = sample_halfspace(medium, HalfSpaceBoundary(1.4), SurfacePort.pencil(),
                             photons=5000, seed=391, sensitivity_cells_m=cell)
    np.testing.assert_allclose(sample.cell_path_m[:, 0], sample.path_m, atol=1e-12)
    balance = sample.photon_balance()
    assert abs(balance["residual"]) < 1e-15
    end = sample.path_m.max()/medium.speed_m_per_ns + 1
    bins = sample.time_bins(np.linspace(0., end, 20))
    assert bins.mean.sum() == pytest.approx(balance["escaped"], abs=2e-15)
    derivative = sample.spectrum([[0., 0.]], [0.], absorption_derivative=True)
    assert derivative.mean.sum().real < 0


def test_event_limit_is_an_error_instead_of_a_truncated_reference():
    medium = Medium(.001, 10., 0., 1.4)
    with pytest.raises(RuntimeError, match="no truncated estimate"):
        sample_halfspace(medium, HalfSpaceBoundary(), SurfacePort.pencil(),
                         photons=50, seed=9, max_events=1)


def test_cell_sensitivity_orders_partition_the_total():
    medium = Medium(.2, 1., .3, 1.4)
    cells = np.array([[[0., -.2, .1], [.4, .2, .4]], [[.6, -.2, .1], [1., .2, .4]]])
    sample = sample_halfspace(medium, HalfSpaceBoundary(1.4), SurfacePort.pencil(), photons=20000,
                              seed=17, source_sigma_m=.4, sensitivity_cells_m=cells)
    total = sample.cell_absorption_sensitivity(detector_sigma_m=.4, half_angle_rad=.7)
    orders = sample.cell_absorption_sensitivity(detector_sigma_m=.4, half_angle_rad=.7, by_order=True)
    assert orders.mean.shape == (2, 3) and not orders.mean[:, 0].any()
    np.testing.assert_allclose(orders.mean.sum(axis=1), total.mean, rtol=1e-12)


def test_cell_sensitivity_at_frequency_weights_each_history_by_its_flight_time():
    medium = Medium(.2, 1., .3, 1.4)
    cells = np.array([[[0., -.2, .1], [.4, .2, .4]], [[.6, -.2, .1], [1., .2, .4]]])
    sample = sample_halfspace(medium, HalfSpaceBoundary(1.4), SurfacePort.pencil(), photons=20000,
                              seed=19, source_sigma_m=.4, sensitivity_cells_m=cells)
    omega = .7
    stationary = sample.cell_absorption_sensitivity(detector_sigma_m=.4, half_angle_rad=.7)
    np.testing.assert_array_equal(
        sample.cell_absorption_sensitivity(detector_sigma_m=.4, half_angle_rad=.7, omega_per_ns=0.).mean,
        stationary.mean)
    actual = sample.cell_absorption_sensitivity(detector_sigma_m=.4, half_angle_rad=.7, omega_per_ns=omega,
                                                by_order=True)
    gaussian = np.exp(-((sample.x_m-1.)**2+sample.y_m**2)/(2*.4**2))/(2*np.pi*.4**2)
    phase = np.exp(1j*omega*sample.path_m/sample.speed_m_per_ns)
    volume = np.prod(cells[:, 1]-cells[:, 0], axis=1)
    value = -sample.cell_path_m*(sample._weights(.7)*gaussian*phase)[:, None]/volume
    np.testing.assert_allclose(actual.mean.sum(axis=1), value.mean(axis=0), rtol=1e-12)
    assert np.all(np.abs(actual.mean[:, 2].imag) > 0) and not actual.mean[:, 0].any()


def test_interface_normal_incidence_total_reflection_and_matched_limits():
    from lighthit.experimental.halfspace_mc import _interface
    ratio = 1.4
    assert _interface(1., ratio).reflectance == pytest.approx(((ratio-1)/(ratio+1))**2)
    assert _interface(1., ratio).transmitted_cosine == pytest.approx(1.)
    assert _interface(.3, 1.) == (0., .3)
    # Beyond the critical angle, sin(theta_c) = 1/ratio, the light is reflected totally.
    critical_cosine = np.sqrt(1-1/ratio**2)
    assert _interface(.9*critical_cosine, ratio) == (1., 0.)
    # Snell's law: ratio sin(theta_i) = sin(theta_t).
    incidence = _interface(.8, 1/ratio)
    assert (1/ratio)*np.sqrt(1-.8**2) == pytest.approx(np.sqrt(1-incidence.transmitted_cosine**2))


def test_hg_cosine_has_mean_g_and_isotropic_limit():
    from lighthit.experimental.halfspace_mc import _hg_cosine
    np.random.seed(3)
    for g in (.9, -.5, 0., 1e-14):
        draws = np.array([_hg_cosine(g) for _ in range(200000)])
        assert abs(draws.mean()-g) < 5*draws.std()/np.sqrt(len(draws))
        assert np.all(abs(draws) <= 1)


def test_turn_direction_keeps_unit_length_and_polar_cosine():
    from lighthit.experimental.halfspace_mc import _turn_direction
    for u in ((0., 0., 1.), (.6, 0., .8), (0., 0., -1.), (.36, .48, .8)):
        for phi in (0., 1., 4.):
            new = np.array(_turn_direction(*u, .3, phi))
            assert np.linalg.norm(new) == pytest.approx(1.)
            assert new @ np.array(u) == pytest.approx(.3)


def test_segment_cells_slab_lengths():
    from lighthit.experimental.halfspace_mc import _segment_cells
    cells = np.array([[[0., 0., 0.], [1., 1., 1.]],       # crossed along the diagonal
                      [[5., 5., 5.], [6., 6., 6.]],       # never reached
                      [[-1., 2., 0.], [1., 3., 1.]]])     # parallel to the x axis, y outside
    track = np.zeros(3)
    direction = np.ones(3)/np.sqrt(3)
    _segment_cells(-1., 0., 0., 1., 0., 0., 10., cells, track)
    assert track.tolist() == [1., 0., 0.]
    track = np.zeros(3)
    _segment_cells(0., 0., 0., *direction, 0.5, cells, track)
    assert track[0] == pytest.approx(.5)
    track = np.zeros(3)
    _segment_cells(0., 0., 0., *direction, 100., cells, track)
    assert track[0] == pytest.approx(np.sqrt(3))


@pytest.mark.parametrize("call, message", [
    (lambda s: s.spectrum([[0., 0., 0.]], [0.]), "finite two-vectors"),
    (lambda s: s.spectrum([0., 0.], [0.], absorption_offset_per_m=-1.), "nonnegative"),
    (lambda s: s.radial_density([-1.], detector_sigma_m=1.), "radii"),
    (lambda s: s.time_bins([1., 1.]), "strictly increasing"),
    (lambda s: s.time_bins([0., 1.], half_angle_rad=0.), "half-angle"),
    (lambda s: s.cell_absorption_sensitivity(detector_sigma_m=0.), "detector"),
])
def test_estimators_reject_invalid_input(call, message):
    sample = sample_halfspace(Medium(1., 0., 0., 1.4), HalfSpaceBoundary(), SurfacePort.pencil(), photons=2)
    with pytest.raises(ValueError, match=message):
        call(sample)


@pytest.mark.parametrize("kwargs", [dict(photons=1), dict(photons=True), dict(max_events=0),
                                    dict(seed=-1), dict(source_sigma_m=-1.),
                                    dict(sensitivity_cells_m=[[[1., 1., 1.], [0., 0., 0.]]])])
def test_sample_halfspace_rejects_invalid_input(kwargs):
    with pytest.raises(ValueError):
        sample_halfspace(Medium(1., 0., 0., 1.4), HalfSpaceBoundary(), SurfacePort.pencil(), **kwargs)


def test_hg_cosine_from_uniform_median_and_isotropic_limit():
    from lighthit.experimental.halfspace_mc import _hg_cosine_from_uniform
    # g = 0.9, xi = 1/2: sqrt(q) = 0.19, mu = (1.81 - 0.0361)/1.8.
    assert _hg_cosine_from_uniform(.9, .5) == pytest.approx((1.81-.0361)/1.8, rel=1e-14)
    # xi = 0 and 1 give the end points mu = -1 and 1 for any g.
    for g in (.9, -.5):
        assert _hg_cosine_from_uniform(g, 0.) == pytest.approx(-1.)
        assert _hg_cosine_from_uniform(g, 1.) == pytest.approx(1.)
    assert _hg_cosine_from_uniform(0., .25) == -.5


@pytest.mark.xfail(strict=True, reason="below g = 3e-8 the HG inverse loses digits to the cancellation "
                   "1 + g^2 - q (error eps/(2 g) = 1.4e-6 at g = 1e-10); the isotropic branch "
                   "starts only at 1e-12")
def test_hg_cosine_near_the_isotropic_threshold():
    from decimal import Decimal, getcontext
    from lighthit.experimental.halfspace_mc import _hg_cosine_from_uniform
    getcontext().prec = 60
    g, uniform = 1e-10, .3
    G, X = Decimal(g), Decimal(uniform)
    sqrt_q = (1 - G*G) / (1 - G + 2*G*X)
    exact = (1 + G*G - sqrt_q*sqrt_q) / (2*G)
    assert abs(_hg_cosine_from_uniform(g, uniform) - float(exact)) < 1e-8


def test_draw_ray_index_follows_the_weights():
    from lighthit.experimental.halfspace_mc import _draw_ray_index
    cumulative = np.cumsum([.25, .75])
    draws = np.array([_draw_ray_index(cumulative) for _ in range(20000)])
    fraction = draws.mean()
    assert abs(fraction-.75) < 5*np.sqrt(.75*.25/len(draws))
    assert set(draws.tolist()) == {0, 1}


def test_enter_photon_refracts_and_weights_by_the_fresnel_transmission():
    from lighthit.experimental.halfspace_mc import _enter_photon
    n = 1.4
    normal = _enter_photon(np.array([[0., 0., 1.]]), np.array([1.]), n, 0.)
    assert normal.weight == pytest.approx(1-1/36)
    assert normal.photon == (0., 0., 0., 0., 0., 1.)
    # Snell: sin(theta_t) = sin(theta_0)/n; horizontal components are divided by n.
    direction = np.array([[.6, 0., .8]])
    slanted = _enter_photon(direction, np.array([1.]), n, 0.)
    assert slanted.photon.ux == pytest.approx(.6/n)
    assert slanted.photon.uz == pytest.approx(np.sqrt(1-(.6/n)**2))


def test_meet_plane_total_reflection_reverses_uz_and_keeps_the_photon_in():
    from lighthit.experimental.halfspace_mc import _meet_plane, _Photon
    ratio = 1.4
    # sin(theta_i) = .99 exceeds the critical value 1/1.4, so R = 1.
    ux = .99
    photon = _Photon(.3, -.2, 1e-17, ux, 0., -np.sqrt(1-ux**2))
    crossing = _meet_plane(photon, ratio)
    assert crossing.reflected and crossing.photon.z_m == 0.
    assert crossing.photon.uz == pytest.approx(np.sqrt(1-ux**2))
    assert (crossing.photon.x_m, crossing.photon.y_m) == (.3, -.2)


def test_orders_partition_every_estimator():
    medium = Medium(.2, 1., .3, 1.4)
    sample = sample_halfspace(medium, HalfSpaceBoundary(1.4), SurfacePort.pencil(), photons=5000, seed=3)
    by_order = sample._estimate_by_order(sample.entered_weight)
    assert by_order.mean.shape == (3,)
    assert by_order.mean.sum() + np.mean(sample.entered_weight*(sample.order < 0)) \
        == pytest.approx(sample.entered_weight.mean(), rel=1e-12)
