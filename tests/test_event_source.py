"""Elements, clock and direct light of one muon event."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.direct_ring import example_kernel, example_step  # noqa: E402
from lighthit.muon import event_source  # noqa: E402
from lighthit.muon.muon_packets import example_muon_event  # noqa: E402


def test_selected_oms_are_all_computed_and_a_call_without_a_selection_keeps_the_kernel():
    kernel = example_kernel([[3., 0., 0.], [9., 0., 0.], [0., 7., 0.]])
    kernel.config = replace(kernel.config, threshold_pe=.5)
    steps, ancestry = example_muon_event()
    every = event_source.muon_source(kernel, steps, ancestry, primary_uid=1, cells=None)
    assert every.kernel is kernel and every.record == dict(emission_cells=None)
    some = event_source.muon_source(kernel, steps, ancestry, primary_uid=1, cells=None, receivers=[2, 0])
    assert some.kernel.detector.positions_m.tolist() == [[0., 7., 0.], [3., 0., 0.]]
    assert some.kernel.config.threshold_pe == 0. and kernel.config.threshold_pe == .5


def test_the_clock_is_the_flight_of_the_fastest_light_from_the_nearest_point():
    from lighthit.constants import C_VACUUM_M_PER_NS
    kernel = example_kernel([[0., 0., 30.]])
    step = replace(example_step(), start_ns=np.array([5.]), end_ns=np.array([5.]))
    end_m = step.start_m[0] + step.length_m[0] * step.direction[0]
    index = float(np.min(kernel.medium.sample(kernel.wavelength.wavelength_nm)["group_index"]))
    expected = 5. + np.linalg.norm([0., 0., 30.] - end_m) * index / C_VACUUM_M_PER_NS
    assert event_source.event_clock(kernel, step)[0] == pytest.approx(expected, rel=1e-12)
    slower = event_source.event_clock(kernel, step, group_index=2 * index)[0]
    assert slower - 5. == pytest.approx(2 * (expected - 5.), rel=1e-12)


def test_a_given_clock_is_kept_and_must_have_one_finite_value_per_om():
    kernel = example_kernel([[3., 0., 0.], [9., 0., 0.]])
    assert event_source.event_clock(kernel, example_step(), [5., 6.]).tolist() == [5., 6.]
    for wrong in ([5.], [5., np.nan]):
        with pytest.raises(ValueError, match="one finite origin per OM"):
            event_source.event_clock(kernel, example_step(), wrong)


def test_direct_light_is_the_direct_ring_of_the_steps():
    from lighthit.direct_ring import direct_ring
    kernel = example_kernel([[6.65, 0., 7.47]])
    light = event_source.direct_light(kernel, example_step(), np.zeros(1))
    charge_pe, bins_pe, _ = direct_ring(kernel, example_step(), np.zeros(1), kernel.config.relative_time_edges_ns)
    np.testing.assert_array_equal(light.charge_pe, charge_pe)
    np.testing.assert_array_equal(light.bins_pe, bins_pe)
    assert light.charge_pe[0] > 0.


def test_a_streamed_event_brings_its_clock_direct_light_and_family_table():
    from lighthit.streamed import StreamedMuon
    kernel = example_kernel([[3., 0., 0.]])
    edges_ns = np.asarray(kernel.config.relative_time_edges_ns)
    bins = len(edges_ns) - 1
    sink = StreamedMuon(elements=example_step(), direct_charge=np.array([2.]),
                        direct_bins_provisional=np.full((1, bins), 2. / bins), provisional_origin_ns=np.zeros(1),
                        bin_width_ns=float(edges_ns[1] - edges_ns[0]), margin_bins=0, n_bins=bins,
                        time_origin_ns=np.zeros(1), original_coefficient=0., info=dict(steps=7), primary_uid=4)
    event = event_source.muon_source(kernel, sink, None, primary_uid=0, cells=None)
    assert event.ancestry is sink.ancestry and event.primary_uid == 4
    assert event.origins_ns.tolist() == [0.] and event.direct.charge_pe.tolist() == [2.]
    assert event.record["streamed"] == dict(steps=7) and "streamed" in event.direct.metadata["ring"]["method"]


def test_cells_need_family_steps_and_keep_the_stored_steps_otherwise():
    kernel = example_kernel([[6.65, 0., 7.47]])
    from lighthit.emission_cells import EmissionCells
    event, ancestry = example_muon_event()
    own = event.uid == 1
    steps, ancestry = event.subset(own), dict(ancestry, element_family=ancestry["element_family"][own])
    event = event_source.muon_source(kernel, steps, ancestry, primary_uid=1, cells=EmissionCells())
    assert event.elements is steps and event.direct is None
    assert event.record["emission_cells"]["used"] is False
