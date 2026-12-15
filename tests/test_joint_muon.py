"""Complete-event composition, independent selection and Fourier contracts.

Transport primitives are replaced by known responses so these tests isolate
composition bugs rather than duplicate their numerical physics tests.
"""
from types import SimpleNamespace

import numpy as np
import pytest

from lighthit import KernelConfig
from lighthit.muon import joint_muon
from lighthit.model import DetectorArray, SpectralMedium
from lighthit.receiver import SphereSurface
from lighthit.transport import TransportKernel


@pytest.fixture
def composed_case(monkeypatch):
    from lighthit.muon import universal_primary

    medium = SpectralMedium(np.array([350., 610.]), np.full(2, .05), np.full(2, .015),
        np.full(2, 1.34), np.full(2, 1.37), g=.9)
    detector = DetectorArray(np.array([[0., 0., 20.], [10., 0., 20.], [20., 0., 20.]]),
        np.tile([0., 0., 1.], (3, 1)), 1., lambda cosine: 1.+.2*cosine,
        lambda wavelength: np.ones_like(wavelength),
        identifiers={'cluster_id': np.ones(3, int), 'string_id': np.arange(3)},
        receiver_surface=SphereSurface(.216))
    omega = np.array([0., .1, .2, .3])
    kernel = TransportKernel(medium, detector, KernelConfig(omega_per_ns=omega,
        readout_omega_per_ns=np.linspace(0., .3, 7), relative_time_edges_ns=np.array([0., 5., 10.]),
        threshold_pe=.01, cache_policy='require'))
    source = SimpleNamespace(start_m=np.zeros((2, 3)), direction=np.tile([0., 0., 1.], (2, 1)),
        length_m=np.ones(2), start_ns=np.zeros(2))
    kernel.source_elements = lambda value: value
    origins = np.array([100., 101., 102.])
    q0 = np.array([.002, .0001, .015])
    b0 = np.column_stack((q0, np.zeros(3)))
    preview = SimpleNamespace(charge_components_pe=np.array([[0., .005, .002], [.999, .00001, .00001], [0., .005, .002]]),
        charge_pe=np.array([0., .999, 0.]), forced=np.zeros(3, bool),
        angular_scattered_pe=np.array([[.004, .001], [.000004, .000006], [.003, .001]]))
    calls = dict(ballistic=0, primary=[], secondary=[])
    def ballistic(*args, **kwargs):
        calls['ballistic'] += 1
        return q0.copy(), b0.copy(), {}
    monkeypatch.setattr('lighthit.direct_ring.direct_ring', ballistic)
    monkeypatch.setattr('lighthit.basis_response.earliest_element_arrival', lambda **kwargs: origins.copy())
    original_kernel, original_source = kernel, source
    def primary(kernel, source, first_store, ge2_store, **options):
        local, elements = kernel, source
        ids = (local.detector.positions_m[:, 0]/10).astype(int)
        calls['primary'].append(ids.copy())
        assert elements is original_source
        assert options['skip_ballistic'] is True
        assert local.config.threshold_pe == 0.
        np.testing.assert_array_equal(options['time_origin_ns'], origins[ids])
        charge = np.tile([999., .004, .002], (len(ids), 1))
        bins = np.zeros((len(ids), 2, 3)); bins[:, 0, :] = charge
        spectrum = .002*np.exp(1j*omega[:, None]*origins[ids][None, :])
        return SimpleNamespace(charge_orders_pe=charge, bins_orders_pe=bins,
            spectrum_ge2_pe=spectrum, metadata={'primary_only': True})
    monkeypatch.setattr(universal_primary, 'transport_universal_primary', primary)
    def secondary(kernel, source, ancestry, receiver_indices, **options):
        ids = receiver_indices
        assert kernel is original_kernel
        assert source is original_source
        calls['secondary'].append(ids.copy())
        np.testing.assert_array_equal(options['time_origin_ns'], origins[ids])
        q1 = np.full(len(ids), .005); q2 = np.full(len(ids), .001)
        b1 = np.column_stack((q1, np.zeros(len(ids))))
        b2 = np.column_stack((q2, np.zeros(len(ids))))
        spectrum = .001*np.exp(1j*omega[:, None]*origins[ids][None, :])
        return joint_muon.SecondaryLight(first_charge_pe=q1, first_bins_pe=b1, ge2_charge_pe=q2,
                                        ge2_bins_pe=b2, metadata={'all_secondary_families': True},
                                        spectrum_ge2_pe=spectrum)
    monkeypatch.setattr(joint_muon, 'secondary_joint_transport', secondary)
    stores = dict(primary_first_store=object(), primary_ge2_store=SimpleNamespace(omega_per_ns=omega.copy()),
                  ge2_store=object())
    return kernel, source, preview, stores, origins, q0, b0, calls


def test_all_orders_conserved_without_primary_ballistic_double_count(composed_case):
    kernel, source, preview, stores, origins, q0, b0, calls = composed_case
    before = preview.charge_components_pe.copy()
    response = joint_muon.transport_joint_muon(kernel, source, {}, preview=preview, **stores)
    assert calls['ballistic'] == 1
    selected = np.concatenate(calls['primary'])
    np.testing.assert_array_equal(selected, [0, 2])
    np.testing.assert_array_equal(selected, np.concatenate(calls['secondary']))
    assert len(np.unique(selected)) == len(selected)
    np.testing.assert_allclose(response.charge_components_pe[selected],
        np.column_stack((q0[selected], np.full(2, .009), np.full(2, .003))), rtol=0, atol=3e-18)
    np.testing.assert_array_equal(response.components_pe[:, :, 0], b0)
    np.testing.assert_allclose(response.components_pe[selected].sum(1), response.charge_components_pe[selected])
    np.testing.assert_allclose(response.spectrum_ge2_pe[:, selected],
        .003*np.exp(1j*kernel.config.omega_per_ns[:, None]*origins[selected][None, :]), atol=1e-18)
    np.testing.assert_array_equal(response.active, [True, False, True])
    # The misleading preview direct charge on OM1 must be replaced globally.
    assert response.charge_components_pe[1, 0] == q0[1]
    np.testing.assert_array_equal(preview.charge_components_pe, before)


def test_uncomputed_scatter_is_labelled_and_keeps_zero_frequency_charge(composed_case):
    kernel, source, preview, stores, origins, q0, b0, calls = composed_case
    response = joint_muon.transport_joint_muon(kernel, source, {}, preview=preview, **stores)
    assert response.metadata['fine_charge_mask'] == [True, False, True]
    assert response.metadata['inactive_order1_charge_may_be_coarse']
    assert response.metadata['inactive_ge2_charge_may_be_coarse']
    np.testing.assert_array_equal(response.charge_components_pe[1, 1:],
                                  preview.angular_scattered_pe[1])
    assert 'inactive_isotropic_acceptance_factor' not in response.metadata
    assert response.spectrum_ge2_pe[0, 1] == response.charge_components_pe[1, 2]
    np.testing.assert_array_equal(response.spectrum_ge2_pe[1:, 1], 0.)
    np.testing.assert_array_equal(response.components_pe[1, :, 1:], 0.)


def test_unselected_response_requires_directional_moments(composed_case):
    kernel, source, preview, stores, *_ = composed_case
    preview.angular_scattered_pe = None
    with pytest.raises(ValueError, match='arrival-direction moments'):
        joint_muon.transport_joint_muon(kernel, source, {}, preview=preview, **stores)


@pytest.mark.parametrize('grid', [np.array([0., .1]), np.array([0., .11, .2, .3])])
def test_primary_and_secondary_frequency_grids_cannot_silently_mix(composed_case, grid):
    kernel, source, preview, stores, origins, q0, b0, calls = composed_case
    stores['primary_ge2_store'] = SimpleNamespace(omega_per_ns=grid)
    with pytest.raises(ValueError, match='frequency grids'):
        joint_muon.transport_joint_muon(kernel, source, {}, preview=preview, **stores)
    assert calls['ballistic'] == 0
    assert not calls['primary'] and not calls['secondary']


def test_the_kernel_frequency_grid_starts_at_zero_where_the_spectrum_is_the_charge(composed_case):
    """Q>=2 is read as the first row of the spectrum (and the skip plan reads index 0); KernelConfig
    guarantees omega_0 = 0, also when the grid is replaced."""
    from dataclasses import replace
    kernel = composed_case[0]
    assert kernel.config.omega_per_ns[0] == 0
    shifted = kernel.config.omega_per_ns + .05
    with pytest.raises(ValueError, match='increase from zero'):
        replace(kernel.config, omega_per_ns=shifted, readout_omega_per_ns=shifted)


def test_threshold_is_applied_after_primary_and_all_secondary_charges(composed_case):
    kernel, source, preview, stores, origins, q0, b0, calls = composed_case
    response = joint_muon.transport_joint_muon(kernel, source, {}, preview=preview, **stores)
    assert .004 < kernel.config.threshold_pe and .005 < kernel.config.threshold_pe
    assert response.active[0]
    assert response.charge_components_pe[0].sum() > kernel.config.threshold_pe


def test_primary_cannot_skip_ballistic_during_its_own_receiver_selection():
    from lighthit.muon.universal_primary import transport_universal_primary
    kernel = SimpleNamespace(config=SimpleNamespace(threshold_pe=.01))
    with pytest.raises(ValueError, match='externally selected'):
        transport_universal_primary(kernel, None, None, None, skip_ballistic=True)


class IsotropicPointStore:
    """Free spreading with absorption in the isotropic channel."""

    def bundle(self, kernel, indices):
        from lighthit.constants import C_VACUUM_M_PER_NS
        from lighthit.muon.track_ge2_primitive import uniform_ge2_bundle

        water = kernel.medium.sample(kernel.wavelength.wavelength_nm)
        return uniform_ge2_bundle(
            absorption_per_m=water['absorption_per_m'],
            speed_m_per_ns=C_VACUUM_M_PER_NS / water['group_index'],
            omega_per_ns=kernel.config.omega_per_ns[indices],
            acceptance_degree=len(kernel.acceptance()['alpha']) - 1,
            radial_window_m=kernel.config.radial_range_m)


def test_muon_with_no_secondaries_equals_universal_primary():
    from dataclasses import replace
    from lighthit.direct_ring import example_kernel
    from lighthit.muon.universal_primary import transport_universal_primary
    from test_universal_primary import First, Ge2, setup

    _, primary = setup()
    kernel = example_kernel([[10., 0., 25.]])
    kernel.detector.spectral_efficiency.wavelength_knots_nm = kernel.medium.wavelength_nm
    kernel.config = replace(kernel.config, omega_per_ns=Ge2.omega_per_ns, threshold_pe=0.)
    first, ge2 = First(.2), Ge2(kernel, .3)
    ancestry = dict(element_family=primary.uid, uid=np.empty(0, int))
    preview = SimpleNamespace(charge_components_pe=np.zeros((1, 3)), charge_pe=np.zeros(1),
                              forced=np.zeros(1, bool))
    expected = transport_universal_primary(kernel, primary, first_store=first, ge2_store=ge2)
    actual = joint_muon.transport_joint_muon(
        kernel, primary, ancestry, preview=preview, primary_first_store=first, primary_ge2_store=ge2,
        ge2_store=IsotropicPointStore(), time_origin_ns=expected.time_origin_ns)
    np.testing.assert_array_equal(actual.charge_components_pe, expected.charge_orders_pe)
    np.testing.assert_array_equal(actual.components_pe, expected.bins_orders_pe)
    np.testing.assert_array_equal(actual.spectrum_ge2_pe, expected.spectrum_ge2_pe)
    assert np.all(actual.charge_components_pe > 0.)


def test_one_joint_packet_equals_separate_order_calls(tmp_path, secondary_glass):
    from lighthit.axial_source import AxisFrame
    from lighthit.muon.joint_source import compile_joint_source
    from lighthit.muon.muon_packets import PacketConfig, SourcePacket, example_muon_event
    from lighthit.muon.point_ge2 import apply_point_spectral
    from lighthit.muon.secondary_first import evaluate_secondary_first
    from lighthit.readout import inverse_bins
    from test_secondary_first import case

    kernel, _, _ = case(tmp_path, secondary_glass)
    event, ancestry = example_muon_event()
    selected = ancestry['element_family'] <= 2
    event = event.subset(selected)
    ancestry = dict(ancestry, element_family=ancestry['element_family'][selected])
    # Include the delayed step in the same packet so the route must use this partition.
    packet_settings = PacketConfig(prompt_delay_ns=float(event.start_ns.max()))
    settings = joint_muon.JointMuonConfig(
        primary_uid=1, packet_config=packet_settings, first_skip_epsilon=0., ge2_skip_epsilon=0.,
        ge2_operator='scalar', ge2_batch_points=0, ge2_blas_precision='float64')
    primary = SourcePacket('primary', np.flatnonzero(event.uid == 1), 1)
    shower = SourcePacket(kind='shower', indices=np.flatnonzero(event.uid != 1),
                          family_uid=2, root_energy_GeV=5.)
    ids, origins = np.array([1, 0]), np.array([.7, -.3])
    store = IsotropicPointStore()
    result = joint_muon.secondary_joint_transport(
        kernel=kernel, source=event, ancestry=ancestry, receiver_indices=ids,
        time_origin_ns=origins, ge2_store=store, config=settings)

    first = evaluate_secondary_first(
        kernel=kernel, full_source=event, packets=[primary, shower], receiver_indices=ids,
        time_origin_ns=origins, config=settings.first_prompt, radius_m=settings.prompt_radius_m,
        fuse_bands=settings.first_fuse_bands)
    waves = kernel.wavelength
    phase = kernel.medium.sample(waves.wavelength_nm)['phase_index']
    part = shower.source(event)
    frame = AxisFrame.of(part.field(0, phase_index=phase.max()))
    omega = kernel.config.omega_per_ns
    bundle = store.bundle(kernel, np.arange(len(omega)))
    source = compile_joint_source(
        part, waves.wavelength_nm, phase, frame=frame, degree=bundle['degree'],
        azimuthal_degree=kernel.config.azimuthal_degree, z_step_m=settings.ge2_z_step_m, mu_step=np.inf,
        tau_step_ns=settings.ge2_tau_step_ns, transverse_step_m=settings.ge2_transverse_step_m)
    scale = (waves.weight_nm[:, None] * kernel.detector.spectral_weight(waves.wavelength_nm)[:, None]
             * kernel.detector.effective_area_m2[ids][None, :])
    spectrum = apply_point_spectral(
        bundle=bundle, frame=frame, points_m=source.points_m, angular=source.angular,
        times_ns=source.times_ns, receivers_m=kernel.detector.positions_m[ids],
        looks=-kernel.detector.orientations[ids], alpha=kernel.acceptance()['alpha'], out_scale=scale,
        azimuthal_degree=kernel.config.azimuthal_degree, radial_window_m=kernel.config.radial_range_m,
        backend=settings.ge2_operator)
    bins = inverse_bins(omega, spectrum * np.exp(-1j * omega[:, None] * origins),
                        kernel.config.relative_time_edges_ns)

    assert len(result.metadata['packets']) == 1
    assert np.any(first.charge_pe > 0.) and np.all(spectrum[0].real > 0.)
    np.testing.assert_array_equal(result.first_charge_pe, first.charge_pe)
    np.testing.assert_array_equal(result.first_bins_pe, first.bins_pe)
    np.testing.assert_array_equal(result.spectrum_ge2_pe, spectrum)
    np.testing.assert_array_equal(result.ge2_charge_pe, spectrum[0].real)
    np.testing.assert_array_equal(result.ge2_bins_pe, bins)


def test_ge2_skip_keeps_omitted_charge_inside_its_budget_for_coincident_packets(tmp_path):
    from dataclasses import replace
    from lighthit.muon.muon_packets import SourcePacket, example_muon_event
    from test_secondary_first import case

    kernel, _, _ = case(tmp_path)
    event, _ = example_muon_event()
    # Coincident copies have the same centroid. With r = epsilon / (2 * safety),
    # s*r < epsilon*(1 + r) for the weak copy, while s > epsilon*(1 + r)
    # for the strong copy at the default settings.
    settings = joint_muon.JointMuonConfig(ge2_blas_precision='float64')
    step = event.subset(event.uid == 2)
    weak_to_strong = settings.ge2_skip_epsilon / (2 * settings.ge2_skip_safety)
    source = replace(
        step, start_m=np.repeat(step.start_m, 2, axis=0),
        direction=np.repeat(step.direction, 2, axis=0), length_m=np.repeat(step.length_m, 2),
        coefficient0=step.coefficient0 * np.array([1., weak_to_strong]),
        coefficient2=step.coefficient2 * np.array([1., weak_to_strong]),
        beta=np.repeat(step.beta, 2), start_ns=np.repeat(step.start_ns, 2), end_ns=np.repeat(step.end_ns, 2),
        row_index=np.arange(2), uid=np.array([2, 3]))
    packets = [SourcePacket('shower', np.array([i]), i + 2) for i in range(2)]
    store = IsotropicPointStore()
    optics = joint_muon._secondary_optics(kernel, np.arange(3), np.zeros(3), ge2_store=store)
    plan = joint_muon._ge2_skip_plan(kernel, source, packets, optics=optics, ge2_store=store, config=settings)

    total = np.asarray(plan.metadata['predicted_total_charge_pe'])
    omitted = np.asarray(plan.metadata['predicted_omitted_charge_pe'])
    np.testing.assert_array_equal(plan.keep[0], [True, True, True])
    np.testing.assert_array_equal(plan.keep[1], [False, False, True])
    assert plan.metadata['skipped_pairs'] == 2
    np.testing.assert_allclose(omitted, total * weak_to_strong / (1 + weak_to_strong), rtol=1e-12)
    assert np.all(settings.ge2_skip_safety * omitted <= settings.ge2_skip_epsilon * np.abs(total))

    options = dict(optics=optics, folded=joint_muon._FoldedBatch(), first_metadata={'packets': []},
                   config=settings, progress=None)
    complete = joint_muon._secondary_ge2(kernel, source, packets, skip=joint_muon._SkipPlan(), **options)
    pruned = joint_muon._secondary_ge2(kernel, source, packets, skip=plan, **options)
    full_charge_pe = complete.spectrum_pe[0].real
    lost_charge_pe = full_charge_pe - pruned.spectrum_pe[0].real
    assert np.all(lost_charge_pe[:2] > 0)
    assert np.all(settings.ge2_skip_safety * np.abs(lost_charge_pe)
                  <= settings.ge2_skip_epsilon * np.abs(full_charge_pe))


def test_greedy_skip_passes_over_a_pair_that_does_not_fit_and_continues():
    # Costs per charge 10, 5, 2 (safety 1). Budget 2.5: the first pair (charge 1)
    # fits, the second (1 + 2 = 3 > 2.5) does not, the third (1 + .5 = 1.5) does.
    predicted = np.array([[1.], [2.], [.5]])
    skip, omitted = joint_muon._greedy_skip(
        predicted, np.ones((3, 1), bool), np.array([10., 10., 1.]), np.array([2.5]), 1.)
    np.testing.assert_array_equal(skip[:, 0], [True, False, True])
    assert omitted[0] == 1.5


def test_greedy_skip_omits_nothing_without_budget_or_candidates():
    predicted = np.array([[1.], [2.]])
    cost = np.array([5., 5.])
    skip, omitted = joint_muon._greedy_skip(predicted, np.ones((2, 1), bool), cost, np.array([0.]), 3.)
    assert not skip.any() and omitted[0] == 0.
    skip, omitted = joint_muon._greedy_skip(predicted, np.zeros((2, 1), bool), cost, np.array([9.]), 3.)
    assert not skip.any() and omitted[0] == 0.


def test_greedy_skip_zero_predicted_charge_is_omitted_first_at_no_cost():
    skip, omitted = joint_muon._greedy_skip(
        np.array([[0.], [1.]]), np.ones((2, 1), bool), np.array([1., 1.]), np.array([.5]), 1.)
    np.testing.assert_array_equal(skip[:, 0], [True, False])
    assert omitted[0] == 0.


def test_greedy_skip_docstring_example_and_numpy_reference():
    predicted = np.array([[1.], [2.]])
    candidate = np.ones((2, 1), bool)
    cost = np.array([10., 10.])
    skip, omitted = joint_muon._greedy_skip(predicted, candidate, cost, np.array([3.5]), 1.)
    np.testing.assert_array_equal(skip[:, 0], [True, True])
    assert omitted[0] == 3.
    skip, omitted = joint_muon._greedy_skip(predicted, candidate, cost, np.array([2.5]), 1.)
    np.testing.assert_array_equal(skip[:, 0], [True, False])
    assert omitted[0] == 1.


def test_require_zero_frequency_refuses_a_grid_not_starting_at_zero():
    from types import SimpleNamespace
    bad = SimpleNamespace(config=SimpleNamespace(omega_per_ns=np.array([.1, .2])))
    with pytest.raises(ValueError, match='omega_per_ns'):
        joint_muon._require_zero_frequency(bad)


def test_require_direction_moments_refuses_a_preview_without_them():
    from types import SimpleNamespace
    with pytest.raises(ValueError, match='arrival-direction moments'):
        joint_muon._require_direction_moments(SimpleNamespace())


def test_cpu_timer_adds_to_the_key():
    row = {'t': 1.}
    with joint_muon._cpu_timer(row, 't'):
        sum(range(10000))
    assert row['t'] > 1.


def test_cherenkov_threshold_is_beta_n_above_one():
    beta = np.array([1 / 1.35 - 1e-9, 1 / 1.35 + 1e-9])
    np.testing.assert_array_equal(joint_muon._above_cherenkov_threshold(beta, 1.35), [False, True])


def test_secondary_fold_without_directory_gives_reason_by_attribute():
    result = joint_muon.secondary_fold(object(), None, {})
    assert result.bundle is None and result.fold is None
    assert result.reason == 'no prepared band fold'


@pytest.mark.parametrize('name, value', [
    ('ge2_skip_safety', .5), ('ge2_skip_near_factor', .5), ('ge2_skip_epsilon', 1.),
    ('first_source', 'rings'), ('ge2_fold_tolerance', 0.), ('ge2_z_step_m', 0.)])
def test_config_refuses_invalid_settings(name, value):
    with pytest.raises(ValueError, match=name if name != 'ge2_z_step_m' else 'grid'):
        joint_muon.JointMuonConfig(**{name: value})
