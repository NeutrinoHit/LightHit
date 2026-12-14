"""Settings and plumbing of the muon route entry point (lighthit.muon.api)."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from lighthit.muon import api


def test_frequency_grids_are_uniform_up_to_the_cutoff():
    for grid, nodes in ((api.FREQUENCIES_PER_NS, 65), (api.READOUT_PER_NS, 321)):
        assert len(grid) == nodes
        assert grid[0] == 0. and grid[-1] == api.OMEGA_MAX_PER_NS
        np.testing.assert_allclose(np.diff(grid), api.OMEGA_MAX_PER_NS / (nodes - 1))


def test_route_config_carries_the_documented_first_entry_settings():
    prompt = api.route_config().first_prompt
    assert prompt.fine_covariance_tolerance == api.FIRST_COVARIANCE_TOLERANCE == 1e-3
    assert prompt.fine_parent_pixel_face == 16
    assert prompt.batch_charge_tolerance_pe == 1e-6
    assert not prompt.screen


def test_event_receivers_without_a_selection_keep_the_kernel_and_find_no_stream():
    kernel = SimpleNamespace(config=SimpleNamespace(threshold_pe=1.))
    selected = api._event_receivers(kernel, source=object(), receivers=None)
    assert selected.kernel is kernel and selected.streamed is None


def test_event_clock_keeps_a_given_origin_and_uses_the_fastest_light_otherwise(monkeypatch):
    kernel = SimpleNamespace(detector=SimpleNamespace(positions_m=np.zeros((2, 3))))
    steps = SimpleNamespace(start_m=None, direction=None, length_m=None, start_ns=None)
    sample = {'group_index': np.array([1.36, 1.40])}
    assert api._event_clock_ns(kernel, steps, sample, [5., 6.]).tolist() == [5., 6.]
    seen = {}
    import lighthit.basis_response as basis
    monkeypatch.setattr(basis, 'earliest_element_arrival',
                        lambda **options: seen.update(options) or np.zeros(2))
    api._event_clock_ns(kernel, steps, sample, None)
    assert seen['group_index'] == 1.36


def test_tables_are_opened_once_and_reused():
    opened = object()
    calls = []
    stub = SimpleNamespace(_tables=None, _open_tables=lambda: calls.append(1) or opened)
    assert api.MuonTransport.tables(stub) is opened
    assert api.MuonTransport.tables(stub) is opened
    assert len(calls) == 1


def test_table_spacing_is_the_cutoff_over_the_intervals():
    assert api.FREQUENCIES_PER_NS[1] == api.OMEGA_MAX_PER_NS / 64
    assert api.READOUT_PER_NS[1] == api.OMEGA_MAX_PER_NS / 320


def test_streamed_direct_light_is_a_named_pair_and_goes_to_the_joint_call_as_a_tuple():
    charge, bins = np.ones(2), np.ones((2, 3))
    light = api._DirectLight(charge_pe=charge, bins_pe=bins, metadata={'ring': 1})
    event = api._EventSource(elements=None, ancestry={}, origins_ns=None, direct=light)
    assert event.direct.charge_pe is charge and event.direct.bins_pe is bins
    assert event.direct.metadata == {'ring': 1}
