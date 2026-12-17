"""Geometry, units, unbiased weights and equal-observable Green comparisons."""
from dataclasses import asdict, replace
import numpy as np
import pytest
from scipy.integrate import quad

from lighthit import synthetic_medium, PointGreenSolver, SolverSettings
from lighthit.angular import angular_components
from lighthit.validation import AxisymmetricCell
from lighthit.validation.beam_rte import ballistic_cells, cell_spectra, global_spectra


def test_cell_volume_and_refinement_keep_the_forward_distribution():
    c = AxisymmetricCell(9., 11., .9, 1.)
    assert c.volume_m3 == pytest.approx(2*np.pi/3*.1*(11**3-9**3))
    refined = c.refined()
    assert refined.mu_max == 1.
    assert refined.mu_min == pytest.approx(.95)
    assert refined.r_max_m-refined.r_min_m == 1.
    with pytest.raises(ValueError): AxisymmetricCell(0., 1., -.5, .5)
    with pytest.raises(ValueError): AxisymmetricCell(1., 2., .5, .5)


def test_global_collision_expansion_matches_the_zero_wave_number_resolvent():
    omega = np.array([0., .03, .1])
    for g in (-.4, 0., .9):
        medium = replace(synthetic_medium(), g=g)
        expected = global_spectra(medium, omega)
        for iw, w in enumerate(omega):
            values = angular_components(np.array([0.]), w, medium, 12, 0)
            got = np.array([v[0, 0] for v in values])/np.sqrt(2)
            np.testing.assert_allclose(got, expected[iw], rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(expected.sum(1),
            1/(medium.absorption_per_m-1j*omega/medium.speed_m_per_ns), rtol=1e-14)


def test_cell_average_reduces_to_a_regular_point_away_from_the_axis():
    medium = synthetic_medium()
    settings = SolverSettings(12, 48, 3., .1, 6)
    cell = AxisymmetricCell(9.999, 10.001, .5999, .6001)
    averaged = cell_spectra(medium, [cell], [0., .03], settings=settings,
                           radial_order=4, polar_order=4)
    point = PointGreenSolver(medium, settings).solve([0., .03], cell.centre_m)
    np.testing.assert_allclose(averaged.components[:, 0], point.components[:, 0],
                               rtol=2e-5, atol=1e-14)


def test_full_shell_beam_average_equals_an_isotropic_source():
    medium = synthetic_medium()
    settings = SolverSettings(8, 32, 2., .1, 6)
    cells = [AxisymmetricCell(9., 11., -1., 1.)]
    a = cell_spectra(medium, cells, settings=settings, radial_order=4, polar_order=24)
    b = cell_spectra(medium, cells, settings=settings, source='isotropic', radial_order=4)
    np.testing.assert_allclose(a.components, b.components, rtol=2e-5, atol=1e-12)


@pytest.fixture(scope='module')
def mc():
    pytest.importorskip('numba')
    from lighthit.validation import beam_mc
    return beam_mc


def test_signed_cones_and_two_shell_crossings_against_dense_ray_sampling(mc):
    cases = [
        (np.array([-10., 2., 0.]), np.array([1., 0., 0.]), AxisymmetricCell(3., 5., -.2, .2)),
        (np.array([2., 1., 8.]), np.array([.2, .3, -1.]), AxisymmetricCell(2., 7., -.8, -.1)),
        (np.array([3., -2., -8.]), np.array([-.1, .2, 1.]), AxisymmetricCell(2., 7., .1, .8)),
    ]
    axis = np.array([0., 0., 1.])
    for x, direction, cell in cases:
        direction /= np.linalg.norm(direction)
        bounds, count = mc.chord_intervals(x, direction, axis, 25., np.array([
            cell.r_min_m, cell.r_max_m, cell.mu_min, cell.mu_max]))
        exact = np.sum(bounds[:count, 1]-bounds[:count, 0])
        n = 200000
        step = 25/n
        points = x+((np.arange(n)+.5)*step)[:, None]*direction
        radius = np.linalg.norm(points, axis=1)
        cosine = points[:, 2]/radius
        inside = ((radius >= cell.r_min_m) & (radius <= cell.r_max_m)
                  & (cosine >= cell.mu_min) & (cosine <= cell.mu_max))
        assert abs(exact-inside.sum()*step) < 10*step
    forward = np.array([9., 11., .9, 1.])
    bounds, count = mc.chord_intervals(np.zeros(3), axis, axis, np.inf, forward)
    np.testing.assert_allclose(bounds[:count], [[9., 11.]])
    bounds, count = mc.chord_intervals(np.zeros(3), axis, axis, np.inf,
                                  np.array([9., 11., .5, .9]))
    assert count == 0


def test_weighted_complex_segment_integral_against_quad(mc):
    for rate, frequency in [(0., 0.), (.07, 0.), (.07, .13), (0., .13)]:
        exact = mc.segment_integral(rate, frequency, .22, 13., 2., 27., 7.)
        f = lambda a: np.exp(-rate*a+1j*frequency*(7+(13+a)/.22))
        numeric = quad(lambda x: f(x).real, 2., 27., epsabs=1e-12)[0]
        numeric += 1j*quad(lambda x: f(x).imag, 2., 27., epsabs=1e-12)[0]
        np.testing.assert_allclose(exact, numeric, rtol=1e-12, atol=1e-12)


def test_hg_inverse_poles_and_first_two_moments(mc):
    rng = np.random.default_rng(81)
    uniform = rng.random(40000)
    for g in (-.8, 0., 1e-10, .9):
        cosine = np.array([mc.hg_cosine(u, g) for u in uniform])
        p2 = (3*cosine*cosine-1)/2
        for value, expected in [(cosine, g), (p2, g*g)]:
            assert abs(value.mean()-expected) < 6*value.std(ddof=1)/np.sqrt(len(value))
        for axis in (np.array([0., 0., 1.]), np.array([0., 0., -1.]), np.array([1., 0., 0.])):
            out = mc.turn(axis, .7, .3)
            assert np.linalg.norm(out) == pytest.approx(1., abs=2e-15)
            assert np.dot(out, axis) == pytest.approx(.7, abs=2e-15)


def test_no_scattering_is_exact_including_axis_frequency_clock_and_bins(mc):
    medium = replace(synthetic_medium(), scattering_per_m=0.)
    cells = [AxisymmetricCell(9., 11., .9, 1.), AxisymmetricCell(9., 11., .5, .9)]
    omega = np.array([0., .05])
    r = mc.estimate_cells(medium, cells, omega_per_ns=omega, photons_per_batch=20,
                         batches=3, emission_time_ns=7., time_edges_ns=[-10., 7., 30., 1000.])
    exact = ballistic_cells(medium, cells, omega, emission_time_ns=7.)
    np.testing.assert_allclose(r.components[:, :, 0], exact, rtol=1e-14, atol=1e-17)
    np.testing.assert_array_equal(r.components[:, :, 1:], 0.)
    np.testing.assert_allclose(r.batch_global.mean(0)[:, 0],
        global_spectra(medium, omega)[:, 0]*np.exp(1j*omega*7), rtol=1e-14)
    np.testing.assert_array_equal(r.batch_bins[:, :, :2], 0.)
    np.testing.assert_allclose(r.batch_bins.mean(0).sum(1)[:, 0], exact[0].real, rtol=1e-14)
    np.testing.assert_allclose(r.effective_histories()[0, 0], 60., rtol=1e-14)


def test_partition_and_correlated_total_uncertainty(mc):
    cells = [AxisymmetricCell(8., 12., -1., 1.)]
    edges = [-1., -.6, 0., .6, 1.]
    cells += [AxisymmetricCell(8., 12., a, b) for a, b in zip(edges[:-1], edges[1:])]
    r = mc.estimate_cells(synthetic_medium(), cells, photons_per_batch=400, batches=5)
    volumes = np.array([c.volume_m3 for c in cells])
    np.testing.assert_allclose(r.batch_components[:, :, 0]*volumes[0],
        (r.batch_components[:, :, 1:]*volumes[None, None, 1:, None]).sum(2),
        rtol=2e-13, atol=1e-14)
    expected = r.batch_components.sum(-1).real.std(0, ddof=1)/np.sqrt(5)
    np.testing.assert_allclose(r.standard_error(total=True)[..., 0], expected)
    np.testing.assert_array_equal(r.standard_error()[..., 1], 0.)
    assert np.all(r.history_standard_error() >= 0)


@pytest.mark.parametrize('mode', ['implicit', 'analog'])
def test_global_normalization_and_frequency_phase_with_independent_batches(mc, mode):
    medium = synthetic_medium()
    omega = np.array([0., .03])
    r = mc.estimate_cells(medium, [AxisymmetricCell(9., 11., .4, .8)],
        omega_per_ns=omega, photons_per_batch=1200, batches=10, seed=812,
        absorption_mode=mode, roulette_weight=.001)
    difference = r.batch_global.mean(0)-global_spectra(medium, omega)
    error = r.standard_error(global_space=True)
    assert np.all(abs(difference.real) <= 6*error[..., 0]+1e-12)
    assert np.all(abs(difference.imag) <= 6*error[..., 1]+1e-12)


def test_analog_and_weighted_estimators_and_roulette_thresholds_agree(mc):
    medium = synthetic_medium()
    cells = [AxisymmetricCell(8., 12., -.5, .5)]
    result = [mc.estimate_cells(medium, cells, photons_per_batch=2000, batches=10,
              seed=seed, absorption_mode=mode, roulette_weight=threshold)
              for mode, threshold, seed in [('analog', .001, 192),
                  ('implicit', .01, 193), ('implicit', 1e-5, 194)]]
    for r in result[1:]:
        difference = r.components.real-result[0].components.real
        se = np.sqrt(r.standard_error()[..., 0]**2+result[0].standard_error()[..., 0]**2)
        assert np.all(abs(difference) <= 6*se+1e-12)


def test_isotropic_direction_proposal_keeps_global_collision_normalization(mc):
    medium = synthetic_medium()
    result = mc.estimate_cells(medium, [AxisymmetricCell(9., 11., -.8, -.4)],
        photons_per_batch=2000, batches=12, isotropic_fraction=.3, seed=195)
    exact = global_spectra(medium, [0.])
    error = result.standard_error(global_space=True)[..., 0]
    assert np.all(abs(result.batch_global.mean(0).real-exact.real) < 6*error+1e-12)
    assert result.components[0, 0, 0] == 0.


def test_local_generator_reproducibility_and_readable_backend(mc):
    cells = [AxisymmetricCell(8., 12., -.5, .5)]
    options = dict(photons_per_batch=20, batches=2, seed=196)
    state = np.random.get_state()
    a = mc.estimate_cells(synthetic_medium(), cells, **options)
    b = mc.estimate_cells(synthetic_medium(), cells, **options)
    c = mc.estimate_cells(synthetic_medium(), cells, backend='python', **options)
    np.testing.assert_array_equal(a.batch_components, b.batch_components)
    np.testing.assert_allclose(a.batch_components, c.batch_components, rtol=1e-12, atol=1e-15)
    after = np.random.get_state()
    np.testing.assert_array_equal(state[1], after[1])
    assert state[2:] == after[2:]


@pytest.mark.parametrize('option', [dict(batches=1), dict(photons_per_batch=True),
    dict(roulette_weight=0), dict(axis=[0, 0, 2]), dict(omega_per_ns=[.1, 0.]),
    dict(source='cone'), dict(absorption_mode='cutoff'), dict(time_edges_ns=[0.]),
    dict(seed=-1), dict(isotropic_fraction=1.), dict(isotropic_fraction=-.1)])
def test_invalid_monte_carlo_options_are_explicit(mc, option):
    with pytest.raises(ValueError):
        mc.estimate_cells(synthetic_medium(), [AxisymmetricCell(9., 11., .5, .9)], **option)


def test_cached_histories_reject_changed_inputs_and_interrupted_files(mc, tmp_path):
    from lighthit.validation.pencil_experiment import _cached_mc
    cells = [AxisymmetricCell(8., 12., .8, 1.)]
    options = dict(medium=synthetic_medium(), cells=cells, omega=[0.], photons=20, batches=2)
    first = _cached_mc(tmp_path, 'cache', **options, seed=310, resume=False)
    repeated = _cached_mc(tmp_path, 'cache', **options, seed=310, resume=True)
    np.testing.assert_array_equal(first.batch_components, repeated.batch_components)
    assert repeated.diagnostics['cache_reused'] is True
    changed = _cached_mc(tmp_path, 'cache', **options, seed=311, resume=True)
    assert not np.array_equal(first.batch_components, changed.batch_components)
    (tmp_path/'mc-cache.npz').write_bytes(b'interrupted')
    recovered = _cached_mc(tmp_path, 'cache', **options, seed=310, resume=True)
    np.testing.assert_array_equal(first.batch_components, recovered.batch_components)
    assert recovered.diagnostics['cache_reused'] is False


def test_cached_rte_rejects_changed_medium(mc, tmp_path):
    from lighthit.validation.pencil_experiment import _cached_rte
    medium = replace(synthetic_medium(), scattering_per_m=0.)
    cells = [AxisymmetricCell(8., 12., .8, 1.)]
    settings = SolverSettings(0, 0, 1., .1, 4)
    options = dict(cells=cells, omega=[0.], settings=settings, radial_order=2, polar_order=2)
    a = _cached_rte(tmp_path, 'cache', medium=medium, **options, resume=False)
    b = _cached_rte(tmp_path, 'cache', medium=replace(medium, absorption_per_m=.08),
                    **options, resume=True)
    assert a.components[0, 0, 0] != b.components[0, 0, 0]


def test_roots_of_a_quadratic_inside_an_interval(mc):
    cuts = np.zeros(4)
    # t^2 - 6 t + 8 = (t - 2)(t - 4), written as a t^2 + 2 b t + c
    assert mc.add_roots(cuts, 0, 1., -3., 8., 0., 5.) == 2
    np.testing.assert_allclose(np.sort(cuts[:2]), [2., 4.], rtol=1e-14)
    assert mc.add_roots(cuts, 0, 1., -3., 8., 2.5, 3.5) == 0
    # a tangent, (t - 3)^2, has no path length; a linear equation 2 t - 4 = 0 has one root
    assert mc.add_roots(cuts, 0, 1., -3., 9., 0., 5.) == 0
    assert mc.add_roots(cuts, 0, 0., 1., -4., 0., 5.) == 1
    assert cuts[0] == pytest.approx(2.)


def test_roulette_keeps_the_mean_weight(mc):
    rng = np.random.default_rng(4)
    weights = np.array([mc.roulette(rng, .2, 1.)[:2] for _ in range(20000)])
    survived = weights[:, 1] > 0
    assert set(weights[survived, 0]) == {1.}
    # binomial error of the surviving fraction: sqrt(0.2 * 0.8 / 20000) = 0.0028
    assert survived.mean() == pytest.approx(.2, abs=4*.0028)
    assert mc.roulette(rng, .5, .5) == (.5, True, False)


def test_mixture_proposal_weight_is_the_density_ratio(mc):
    g, fraction = .9, .3
    rng = np.random.default_rng(5)
    for _ in range(50):
        cosine, factor = mc.scattering_cosine(rng, g, fraction)
        hg = (1-g*g)/(1+g*g-2*g*cosine)**1.5
        assert factor == pytest.approx(hg/((1-fraction)*hg+fraction), rel=1e-12)
    assert mc.scattering_cosine(rng, g, 0.)[1] == 1.


def test_time_bins_of_a_chord_add_up_to_its_integral(mc):
    histogram = np.zeros(7)
    edges = np.linspace(0., 70., 8)
    mc.score_time_bins(histogram, .5, .07, .22, 1., 2., 9., 3., edges)
    whole = .5*mc.segment_integral(.07, 0., .22, 1., 2., 9., 3.).real
    assert histogram.sum() == pytest.approx(whole, rel=1e-13)
    # the chord is crossed between 3 + 3/0.22 = 16.6 ns and 3 + 10/0.22 = 48.5 ns
    assert np.flatnonzero(histogram).tolist() == [1, 2, 3, 4]


def test_history_moments_square_the_summed_orders(mc):
    second = np.zeros((1, 1, 4, 2))
    mc.add_history_moments(second, np.array([[[1.+2.j, 3., -1.j]]]))
    np.testing.assert_array_equal(second[0, 0, :, 0], [1., 9., 0., 16.])
    np.testing.assert_array_equal(second[0, 0, :, 1], [4., 0., 1., 1.])


def test_row_status_in_the_order_of_its_tests():
    from lighthit.validation.pencil_experiment import row_status
    row = dict(observed=1., expected=1.02, sigma=.01, effective=4000., sensitivity=.001, target=.03)
    assert row_status(**row)[1] == 'consistent'
    assert row_status(**{**row, 'expected': 1.05}) == (pytest.approx(5.), 'discrepancy')
    assert row_status(**{**row, 'sensitivity': .05})[1] == 'resolution_limited'
    assert row_status(**{**row, 'sigma': .05})[1] == 'statistics_limited'
    assert row_status(**{**row, 'effective': 49.})[1] == 'insufficient_histories'
    assert row_status(**{**row, 'observed': 0.})[1] == 'insufficient_histories'
    assert row_status(**{**row, 'observed': 0., 'expected': 0., 'sigma': 0.}) == (None, 'structural_zero')


def test_profiles_are_fixed_before_the_run():
    from lighthit.validation.pencil_experiment import experiment_profile
    quick, full = experiment_profile('quick'), experiment_profile('full')
    assert (quick.photons_per_batch, quick.batches, quick.isotropic_fraction) == (5000, 12, 0.)
    assert (full.photons_per_batch, full.batches, full.isotropic_fraction) == (50000, 32, .25)
    assert list(full.rte_settings) == ['baseline', 'scattering', 'spatial', 'cutoff', 'panels', 'reference',
                                       'event_bandwidth', 'verify_scattering', 'verify_spatial', 'verification']
    assert quick.rte_settings['reference'] == SolverSettings(48, 256, 6., .025, 8)
    assert full.rte_settings['verification'] == SolverSettings(96, 512, 10., .025, 10)
    # the period of the frequency grid exceeds the 1000 ns of the time histogram
    for profile in (quick, full):
        assert 2*np.pi/np.diff(profile.time_omega_per_ns)[0] > 1000.
    assert experiment_profile('quick', photons_per_batch=7, batches=3).photons_per_batch == 7
    with pytest.raises(ValueError):
        experiment_profile('fast')


def test_rte_at_zero_wave_number_is_the_global_spectrum(mc):
    from lighthit.validation.beam_rte import global_spectra
    from lighthit.validation.pencil_experiment import rte_global_spectra
    medium, omega = synthetic_medium(), np.array([0., .03, .1])
    np.testing.assert_allclose(rte_global_spectra(medium, omega, 24), global_spectra(medium, omega), rtol=1e-9)


def test_histogram_spectrum_is_the_sum_of_bin_phases():
    from lighthit.validation.pencil_experiment import histogram_spectrum
    bins = np.array([[1., 0., 2.], [3., 0., 0.]])
    spectrum = histogram_spectrum(np.array([0., .2]), bins, np.array([5., 10.]))
    np.testing.assert_allclose(spectrum[0], [4., 0., 2.])
    np.testing.assert_allclose(spectrum[1], [np.exp(1j)+3*np.exp(2j), 0., 2*np.exp(1j)])


def _clean_report():
    return dict(no_scattering_maximum_absolute_error=0.0,
                global_check=dict(maximum_pull=1.0, rte_zero_k_relative_error=0.0),
                first_order_independent_quadrature=[dict(relative_difference=0.0)],
                status_counts=dict(discrepancy=0, insufficient_histories=0,
                                   statistics_limited=0, resolution_limited=0))


def test_strict_status_is_zero_for_a_clean_report():
    from lighthit.examples.pencil_validation import strict_status
    assert strict_status(_clean_report()) == 0


def test_strict_status_returns_one_for_each_failed_check():
    from lighthit.examples.pencil_validation import strict_status
    for change in (lambda r: r.update(no_scattering_maximum_absolute_error=1e-9),
                   lambda r: r["global_check"].update(maximum_pull=6.5),
                   lambda r: r["global_check"].update(rte_zero_k_relative_error=1e-9),
                   lambda r: r["first_order_independent_quadrature"].append(dict(relative_difference=-1e-6)),
                   lambda r: r["status_counts"].update(discrepancy=1)):
        report = _clean_report()
        change(report)
        assert strict_status(report) == 1


def test_strict_status_returns_two_for_unresolved_precision_only():
    from lighthit.examples.pencil_validation import strict_status
    report = _clean_report()
    report["status_counts"]["statistics_limited"] = 3
    assert strict_status(report) == 2
    report["status_counts"]["discrepancy"] = 1
    assert strict_status(report) == 1


def test_report_quotes_the_target_of_the_run():
    from types import SimpleNamespace
    from lighthit.validation.pencil_experiment import _markdown, control_check
    mean = np.ones((1, 2, 3))
    sample = SimpleNamespace(components=mean, standard_error=lambda: np.full((1, 2, 3, 1), .1),
                             history_standard_error=lambda: np.full((1, 2, 4, 1), .1))
    check = asdict(control_check(sample, mean[0]))
    assert set(check) == {'maximum_pull', 'maximum_relative_standard_error'}
    report = dict(profile='quick', mc=dict(photons=1), comparison_reference='reference', comparisons=[],
                  medium=dict(absorption_per_m=.1, scattering_per_m=.2, g=.9),
                  global_check=dict(maximum_pull=0., rte_zero_k_relative_error=0.),
                  first_order_independent_quadrature=[dict(relative_difference=0.)], rte_runs={},
                  control_checks=dict(analog=check), target_relative_error=.05)
    text = _markdown(report)
    assert 'main tolerance of 5%' in text and '3%' not in text


@pytest.mark.parametrize("factor", [1.0, 0.5, 0.25, 1e-3])
def test_refining_a_cell_over_all_cosines_gives_a_backward_cap(factor):
    # a cell that touches both poles is refined as a backward cap: its bounds
    # stay ordered and its width in mu is the old one times the factor
    refined = AxisymmetricCell(1., 2., -1., 1.).refined(factor)
    assert refined.mu_min == -1.
    assert refined.mu_max == pytest.approx(-1. + 2.*factor)
    assert refined.r_min_m < refined.r_max_m


def test_strict_status_fails_a_check_that_is_not_a_number():
    from lighthit.examples.pencil_validation import strict_status
    for change in (lambda r: r.update(no_scattering_maximum_absolute_error=float("nan")),
                   lambda r: r["global_check"].update(maximum_pull=float("nan")),
                   lambda r: r["global_check"].update(rte_zero_k_relative_error=float("nan")),
                   lambda r: r["first_order_independent_quadrature"].append(dict(relative_difference=float("nan")))):
        report = _clean_report()
        change(report)
        assert strict_status(report) == 1


def test_strict_status_limit_is_inclusive():
    from lighthit.examples.pencil_validation import StrictTolerances, strict_status
    report = _clean_report()
    report["global_check"]["maximum_pull"] = StrictTolerances().maximum_pull
    assert strict_status(report) == 0


def test_control_checks_select_the_reference_cells_by_label():
    from types import SimpleNamespace
    from lighthit.validation.pencil_experiment import control_checks
    near, far = AxisymmetricCell(9., 11., .5, .9, "near"), AxisymmetricCell(99., 101., .5, .9, "far")
    components = np.zeros((1, 2, 3))
    components[0, 0], components[0, 1] = 1., 5.
    reference = SimpleNamespace(omega_per_ns=np.array([0.]), cells=(far, near), components=components + 0j)
    # the control has only the cell "near", which is the second cell of the reference
    sample = SimpleNamespace(cells=(near,), components=np.full((1, 1, 3), 5.),
                             standard_error=lambda: np.full((1, 1, 3, 1), .1),
                             history_standard_error=lambda: np.full((1, 1, 4, 1), .1))
    assert control_checks(dict(analog=sample), {}, reference)['analog'].maximum_pull == 0.
