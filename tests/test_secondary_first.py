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


def test_the_omission_without_a_budget_gives_the_same_light_as_the_packets_in_turn():
    """Seeds and rest are every part, only the order of the sum differs."""
    from lighthit.muon.secondary_parts import example_secondary_call
    call = example_secondary_call()
    args = (call.kernel, call.full_source, call.packets, np.arange(2), np.zeros(2))
    turn = evaluate_secondary_first(*args)
    seeds = evaluate_secondary_first(*args, skip_epsilon=1e-300)
    np.testing.assert_allclose(seeds.charge_pe, turn.charge_pe, rtol=1e-14)
    np.testing.assert_allclose(seeds.bins_pe, turn.bins_pe, rtol=1e-13, atol=1e-300)
    assert 'packet_skip' in seeds.metadata and 'packet_skip' not in turn.metadata


def test_metadata_has_one_row_per_packet_and_the_charge_of_every_band():
    from lighthit.muon.secondary_parts import example_secondary_call
    call = example_secondary_call()
    result = evaluate_secondary_first(call.kernel, call.full_source, call.packets, np.arange(2), np.zeros(2))
    bands = np.array([row['charge_pe_per_om'] for row in result.metadata['wavelengths']])
    np.testing.assert_allclose(bands.sum(0), result.charge_pe, rtol=1e-13)
    assert [row['packet'] for row in result.metadata['packets']] == [1, 2, 3, 4]
    entry = result.metadata['packets'][1]['wavelengths'][0]
    assert set(entry) == {'wavelength_nm', 'fused', 'source_elements', 'receivers', 'batch_charge_tolerance_pe',
                          'prompt_metadata'}
    assert result.metadata['wall_s'] > 0.
