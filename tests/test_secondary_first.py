"""The secondary order-1 case shared by the packet tests; receiver index checks."""
import numpy as np
import pytest

import lighthit as lh
from lighthit.muon.muon_packets import SourcePacket
from lighthit.muon.secondary_first import evaluate_secondary_first
from test_prompt import config, spectral_medium


def case(tmp_path, first_entry_tables=None):
    """Three glass OMs and six secondary steps; order 1 needs ``first_entry_tables``
    (see :mod:`lighthit.examples.glass_tables`) when it is evaluated."""
    detector = lh.DetectorArray(np.array([[11., 4., 10.], [-9., 5., 12.], [700., 0., 10.]]),
        np.array([[0., 0., 1.], [1., .5, .3], [.1, -.4, 1.]]), .05,
        lambda c: 1.+.2*c+.1*c**2+.03*c**3,
        lambda w: .17+.11*(np.asarray(w)-350.)/260.,
        receiver_surface=lh.SphereSurface(.216))
    kernel = lh.TransportKernel(spectral_medium(), detector,
        config(tmp_path, wavelength_nodes=9, relative_time_edges_ns=np.arange(-20., 201., 10.),
               first_entry_tables=first_entry_tables))
    phase = kernel.medium.sample(kernel.wavelength.wavelength_nm)['phase_index']
    beta = np.array([1., 1., .5*(1/phase.min()+1/phase.max()), .4, .92, 1.])
    direction = np.array([[0., 0., 1.], [1., 0., .4], [-.3, 1., .2],
                          [0., .4, 1.], [.2, -.7, 1.], [0., 1., .2]])
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    start = np.array([[1., 2., 0.], [0., 0., 1.], [.2, 0., 1.],
                      [-1., 1., 0.], [0., .5, 2.], [.1, .2, 1.]])
    times = np.array([0., 1., 2., 3., 4., 1e6])
    c0 = np.array([2e7, 1e7, 8e6, 5e6, 6e6, 7e6])
    source = lh.SpectralLightElements(start_m=start, direction=direction,
        length_m=np.full(6, .15), coefficient0=c0, coefficient2=-c0/beta**2,
        beta=beta, start_ns=times, end_ns=times+.15/.299792458,
        row_index=np.arange(6), uid=np.array([0, 1, 1, 1, 2, 3]), cone_model='spectral')
    packets = [SourcePacket('primary', np.array([0]), 0),
               SourcePacket('shower', np.array([3, 2, 1]), 1),
               SourcePacket('general', np.array([4]), 2),
               SourcePacket('late', np.array([5]), 3)]
    return kernel, source, packets


@pytest.mark.parametrize('indices', [[0, 0], [-1], [3], [0.5]])
def test_invalid_receivers_raise_before_indexing(tmp_path, indices):
    kernel, source, packets = case(tmp_path)
    with pytest.raises(ValueError, match='receiver indices'):
        evaluate_secondary_first(kernel, source, packets, indices, np.zeros(len(indices)))


def test_one_packet_equals_grouped_order1_of_its_steps(tmp_path, secondary_glass):
    # q_1 of a packet = sum over the bands b of grouped_order1 of its steps above threshold at n_b,
    # cone frozen at n_b, budget eps/B * C0(packet)/C0_b, one common charge for the packet
    from dataclasses import replace
    from lighthit import prompt
    from lighthit.muon.muon_packets import support_sphere
    from lighthit.order1_unit import LightUnit, OMGeometry
    from lighthit.receiver_prompt import grouped_order1
    kernel, source, packets = case(tmp_path, secondary_glass)
    ids, origins = np.array([1, 0, 2]), np.array([.7, -.3, 0.])
    settings = lh.PromptConfig(element_method='grouped', screen=False, batch_charge_tolerance_pe=1e-6)
    shower = packets[1]
    q, bins, metadata = evaluate_secondary_first(kernel, source, [packets[0], shower], ids, origins,
                                                 config=settings)

    tables = prompt.spectral_tables(kernel)
    positions = kernel.detector.positions_m[ids]
    common = source.beta*tables['phase_index'].max() > 1
    expected_q, expected_bins = np.zeros(3), np.zeros_like(bins)
    receivers = OMGeometry(
        positions_m=positions, looks=-kernel.detector.orientations[ids],
        areas_m2=kernel.detector.effective_area_m2[ids], origins_ns=origins,
        edges_ns=np.asarray(kernel.config.relative_time_edges_ns, float),
        polynomial=prompt.acceptance_polynomial(kernel.acceptance()['alpha']))
    packet_charge = np.zeros(3)
    for b, phase in enumerate(tables['phase_index']):
        valid = common & (source.beta*phase > 1)
        steps = np.sort(shower.indices[valid[shower.indices]])
        if not len(steps):
            continue
        part = replace(source.subset(np.isin(np.arange(len(source)), steps)), cone_model='frozen',
                       reference_phase_index=float(phase))
        budget = 1e-6/len(tables['phase_index'])*float(part.coefficient0.sum()/source.coefficient0[valid].sum())
        work = np.flatnonzero(support_sphere(part).distance_m(positions) <= 400.)
        unit = LightUnit(elements=part, segments=prompt.Segments.of_elements(part),
                         tables={key: value[b:b + 1] for key, value in tables.items()},
                         config=replace(settings, batch_charge_tolerance_pe=budget))
        result = grouped_order1(kernel, unit, receivers, work, full_spectrum_charge_pe=packet_charge,
                                reuse_geometry=True)
        expected_q += result.charge
        expected_bins += result.bins
    assert np.any(q > 0)
    np.testing.assert_array_equal(q, expected_q)
    np.testing.assert_array_equal(bins, expected_bins)
    assert metadata['packets'][0]['prompt_receivers'] == 2


def test_budgets_of_the_parts_add_to_at_most_epsilon(tmp_path):
    # sum_{p,u} eps_{p,u} = sum_b eps/B sum_p C0(E_{p,b})/C0_b <= eps
    from lighthit.muon.secondary_first import packet_part, secondary_receivers, secondary_spectrum
    kernel, source, packets = case(tmp_path)
    settings = lh.PromptConfig(element_method='grouped', screen=False, batch_charge_tolerance_pe=1e-6)
    receivers = secondary_receivers(kernel, np.arange(3), np.zeros(3))
    for fuse in (False, True):
        spectrum = secondary_spectrum(kernel, source, fuse_bands=fuse)
        total = 0.
        for packet in packets[1:]:
            for unit in spectrum.units:
                selected = np.sort(packet.indices[unit.valid[packet.indices]])
                if len(selected):
                    total += packet_part(source, packet, unit, selected, receivers=receivers, spectrum=spectrum,
                                         config=settings, radius_m=400.).budget_pe
        # the primary (step 0) carries the rest of every band's light
        share = [source.coefficient0[valid & (source.uid != 0)].sum()/source.coefficient0[valid].sum()
                 for valid in spectrum.band_valid]
        np.testing.assert_allclose(total, 1e-6*np.mean(share), rtol=1e-12)
        assert total < 1e-6


def test_far_oms_are_outside_the_support_of_every_packet(tmp_path):
    from lighthit.muon.secondary_first import packet_part, secondary_receivers, secondary_spectrum
    kernel, source, packets = case(tmp_path)
    receivers = secondary_receivers(kernel, np.arange(3), np.zeros(3))
    spectrum = secondary_spectrum(kernel, source, fuse_bands=False)
    settings = lh.PromptConfig(element_method='grouped', screen=False)
    for radius, expected in [(400., [0, 1]), (1000., [0, 1, 2])]:
        part = packet_part(source, packets[1], spectrum.units[0], np.sort(packets[1].indices), receivers=receivers,
                           spectrum=spectrum, config=settings, radius_m=radius)
        assert part.receivers.tolist() == expected


def test_steps_in_unit_keep_the_order_of_the_packet_and_only_valid_steps():
    from lighthit.muon.secondary_first import steps_in_unit
    packet = SourcePacket('shower', np.array([5, 1, 3, 0]), 1)
    valid = np.array([True, False, False, True, False, True])
    assert steps_in_unit(packet, valid).tolist() == [5, 3, 0]
    assert steps_in_unit(packet, np.zeros(6, bool)).tolist() == []


@pytest.mark.parametrize('changes, message', [
    (dict(radius_m=0.), 'radius'), (dict(radius_m=np.inf), 'radius'),
    (dict(skip_epsilon=1.), 'skip_epsilon'), (dict(skip_epsilon=-.1), 'skip_epsilon'),
    (dict(skip_seed_fraction=0.), 'skip_seed_fraction'), (dict(skip_seed_fraction=1.5), 'skip_seed_fraction')])
def test_check_call_rejects_values_outside_the_method(tmp_path, changes, message):
    from lighthit.muon.secondary_first import check_call
    _, source, _ = case(tmp_path)
    options = dict(radius_m=400., skip_epsilon=0., skip_seed_fraction=.5)
    check_call(source, **options)
    with pytest.raises(ValueError, match=message):
        check_call(source, **{**options, **changes})


def test_grouped_settings_reject_other_element_methods_and_switch_the_screen_off():
    from lighthit.muon.secondary_first import grouped_config
    settings = grouped_config(lh.PromptConfig(element_method='auto', screen=True))
    assert settings.element_method == 'grouped' and not settings.screen
    with pytest.raises(ValueError, match='grouped'):
        grouped_config(lh.PromptConfig(element_method='pencils'))


def test_certificate_limits_zero_seed_charge_and_slack():
    from lighthit.muon.secondary_skip import CERTIFICATE_ROUNDOFF, check_certificate
    seed = np.array([10., 0.])
    assert check_certificate(np.array([1., 0.]), seed, epsilon=.1) == pytest.approx(.1)
    # exactly at the bound the roundoff slack lets the check pass; beyond the slack it fails
    assert check_certificate(np.array([1. + 1e-12, 0.]), seed, epsilon=.1) > .1
    with pytest.raises(RuntimeError):
        check_certificate(np.array([1. * (1 + 10 * CERTIFICATE_ROUNDOFF), 0.]), seed, epsilon=.1)
    with pytest.raises(RuntimeError):  # an omitted bound at an OM without a seed charge
        check_certificate(np.array([0., 1e-30]), seed, epsilon=.1)


def test_part_budget_of_all_the_light_of_a_unit_is_epsilon_over_bands(tmp_path):
    from lighthit.muon.secondary_first import part_budget_pe, secondary_spectrum
    kernel, source, _ = case(tmp_path)
    spectrum = secondary_spectrum(kernel, source, fuse_bands=False)
    for unit in spectrum.units:
        whole = source.subset(unit.valid)
        assert part_budget_pe(whole, unit, spectrum, batch_charge_tolerance_pe=1e-6) == pytest.approx(
            1e-6 / spectrum.bands)


def test_metadata_lists_charges_without_changing_the_sums_and_keeps_one_entry_format(tmp_path):
    from lighthit.muon.secondary_first import example_secondary_case
    from lighthit.muon.secondary_skip import units_with_skips
    case = example_secondary_case()
    result = evaluate_secondary_first(case.kernel, case.event, case.packets, np.arange(2), np.zeros(2))
    assert isinstance(result.metadata['wavelengths'][0]['charge_pe_per_om'], list)
    assert 'wavelength_yield_applied_twice' not in result.metadata
    skipped = example_secondary_case()
    outcome = units_with_skips(skipped.kernel, skipped.event, skipped.packets, receivers=skipped.receivers,
                               spectrum=skipped.spectrum, config=skipped.config, radius_m=skipped.radius_m,
                               sums=skipped.sums, epsilon=0., seed_fraction=.5)
    plain = [entry for record in result.metadata['packets'] for entry in record['wavelengths']]
    staged = [entry for record in outcome.rows for entry in record['wavelengths']]
    assert all('stage' not in entry for entry in plain) and all(entry['stage'] == 'seed' or entry['stage'] == 'rest' for entry in staged)
    assert {key for entry in plain for key in entry} - {'prompt_metadata'} == {key for entry in staged for key in entry} - {'prompt_metadata', 'stage'}


@pytest.mark.parametrize("fuse_bands", [False, True])
def test_budgets_of_all_parts_add_up_to_epsilon_and_secondaries_alone_stay_below(fuse_bands):
    """sum_{p,u} eps_{p,u} = eps over all packets, primary included: a step emits in band b in exactly
    one unit holding b, so each band contributes eps/B."""
    from lighthit.muon.secondary_first import example_secondary_case, packet_part, steps_in_unit
    case = example_secondary_case(fuse_bands=fuse_bands)
    epsilon = case.config.batch_charge_tolerance_pe
    total_pe = {'all': 0., 'secondary': 0.}
    for packet in case.packets:
        for unit in case.spectrum.units:
            selected = steps_in_unit(packet, unit.valid)
            if not len(selected):
                continue
            part = packet_part(case.event, packet, unit, selected=selected, receivers=case.receivers,
                               spectrum=case.spectrum, config=case.config, radius_m=case.radius_m)
            total_pe['all'] += part.budget_pe
            if packet.kind != 'primary':
                total_pe['secondary'] += part.budget_pe
    assert total_pe['all'] == pytest.approx(epsilon, rel=1e-12)
    assert total_pe['secondary'] < epsilon


def test_part_order1_is_step_three_then_step_four():
    from lighthit.muon.secondary_first import (add_part_to_sums, example_secondary_case, order1_of_part,
                                               packet_part, part_order1, steps_in_unit)
    split, whole = example_secondary_case(), example_secondary_case()
    unit = split.spectrum.units[0]
    packet = split.packets[2]
    part = packet_part(split.event, packet, unit, selected=steps_in_unit(packet, unit.valid),
                       receivers=split.receivers, spectrum=split.spectrum, config=split.config,
                       radius_m=split.radius_m)
    options = dict(unit=unit, packet_number=2, targets=part.receivers, receivers=split.receivers,
                   spectrum=split.spectrum)
    order = order1_of_part(split.kernel, part, common_charge=split.sums.common_charge, **options)
    assert not split.sums.charge_pe.any()
    add_part_to_sums(split.sums, unit, order)
    part_order1(whole.kernel, part, sums=whole.sums, **options)
    assert np.array_equal(split.sums.charge_pe, whole.sums.charge_pe)
    assert np.array_equal(split.sums.bins_pe, whole.sums.bins_pe)
    assert split.sums.charge_pe[0] > 0
