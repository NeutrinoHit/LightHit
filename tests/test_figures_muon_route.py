"""The muon route plots draw source, order and packet labels."""
import numpy as np
import pytest

pytest.importorskip('matplotlib')

from lighthit.figures import muon_route as figures


def test_charge_and_time_draw_all_source_and_order_pairs():
    light = figures.example_light()
    charge = figures.order_charge(light).axes[0]
    time = figures.order_time(light).axes[0]
    assert len(charge.containers) == len(time.patches) == 6
    np.testing.assert_array_equal([bar[0].get_height() for bar in charge.containers],
                                  np.stack((light.primary_charge_pe[0], light.secondary_charge_pe[0]),
                                           axis=1).ravel())
    np.testing.assert_array_equal(time.patches[0].get_data().values, light.primary_bins_pe[0, 0])


def test_packet_batches_preserve_call_order_and_band_queues():
    batches = [figures.MuonPointBatch((1, 3), 'folded'), figures.MuonPointBatch((3, 4), 'full')]
    ax = figures.packet_batches(batches).axes[0]
    full, folded = ax.collections
    np.testing.assert_array_equal(full.get_offsets(), [[3, 2], [4, 2]])
    np.testing.assert_array_equal(folded.get_offsets(), [[1, 1], [3, 1]])


def test_light_converts_lists_and_rejects_wrong_shapes():
    light = figures.MuonOrderLight(receivers=('a',), edges_ns=[0., 1.], primary_charge_pe=[[1., 2., 3.]],
                                   secondary_charge_pe=[[0., 0., 0.]], primary_bins_pe=[[[1.], [2.], [3.]]],
                                   secondary_bins_pe=[[[0.], [0.], [0.]]])
    assert light.primary_bins_pe.shape == (1, 3, 1)
    with pytest.raises(ValueError, match='primary_bins_pe must have shape'):
        figures.MuonOrderLight(receivers=('a',), edges_ns=[0., 1., 2.], primary_charge_pe=[[1., 2., 3.]],
                               secondary_charge_pe=[[0., 0., 0.]], primary_bins_pe=[[[1.], [2.], [3.]]],
                               secondary_bins_pe=[[[0.], [0.], [0.]]])


def test_point_batch_rejects_unknown_band_queue():
    with pytest.raises(ValueError, match='bands must be one of'):
        figures.MuonPointBatch((1,), 'half')
