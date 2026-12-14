"""Draw the shower route and streamed-source figures on synthetic inputs."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.direct_ring import example_step
from lighthit.figures import shower_route as figures
from lighthit.streamed import StreamedMuon, StreamedShower


def test_step_light_accumulates_light_in_time_order():
    later = example_step(start_ns=2.0)
    earlier = example_step()
    steps = type(later).joined(later, earlier)
    curve, = figures.step_light(steps).axes[0].lines
    np.testing.assert_array_equal(curve.get_xdata(), [0.0, 2.0])
    np.testing.assert_array_equal(curve.get_ydata(), np.cumsum(steps.light_at_reference_index()))


def test_order_profiles_draws_the_orders_and_their_sum():
    response = SimpleNamespace(
        components_pe=np.arange(12).reshape(2, 2, 3), relative_time_edges_ns=np.arange(3))
    figure = figures.order_profiles(response, [1, 0])
    assert [ax.get_title() for ax in figure.axes] == ["OM 1", "OM 0"]
    for ax, row in zip(figure.axes, [1, 0]):
        np.testing.assert_array_equal(ax.patches[-1].get_data().values, response.components_pe[row].sum(axis=1))


def test_stream_parts_distinguishes_steps_and_cells():
    steps = example_step()
    fields = dict(elements=steps, direct_charge=np.ones(1), direct_bins_provisional=np.ones((1, 2)),
                  provisional_origin_ns=np.zeros(1), bin_width_ns=1., margin_bins=1, n_bins=1,
                  time_origin_ns=np.zeros(1), original_coefficient=float(steps.coefficient0.sum()), info={})
    shower = StreamedShower(**fields)
    muon = StreamedMuon(**fields, primary_uid=int(steps.uid[0]))
    figure = figures.stream_parts([shower, muon])
    assert [line.get_label() for line in figure.axes[0].lines] == [
        "Shower 0 cells", "Muon 1 steps", "Muon 1 family cells"]
