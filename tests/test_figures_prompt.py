"""The figures of orders 0 and 1 draw."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

import lighthit as lh  # noqa: E402
from lighthit import prompt  # noqa: E402
from lighthit.direct_ring import example_kernel  # noqa: E402
from lighthit.figures import prompt as figures  # noqa: E402
from lighthit.medium import synthetic_medium  # noqa: E402
from lighthit.prompt_response import PromptTransportResponse  # noqa: E402
from lighthit.prompt_units import Order1Screen  # noqa: E402


def response():
    """Two OMs, one with the fine pass and one with the screen only."""
    return PromptTransportResponse(
        detector=None, relative_time_edges_ns=np.array([0.0, 1.0, 2.0]), time_origin_ns=np.zeros(2),
        charge_orders_pe=np.array([[2.0, 1.0], [0.0, 0.01]]),
        bins_orders_pe=np.array([[[2.0, 0.6], [0.0, 0.4]], [[0.0, 0.0], [0.0, 0.0]]]),
        active=np.array([True, False]), computed=np.ones(2, bool), method="prompt",
        metadata={"order1_level": [2, 1], "threshold_pe": 0.25})


def test_every_step_draws():
    kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    settings = prompt.PromptConfig()
    tables = prompt.spectral_tables(kernel)
    oms = prompt.PromptOMs.of(kernel)
    track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    prepared = prompt.prepare_source(kernel, track, settings, tables=tables, positions_m=oms.positions_m)
    chosen = prompt.select_oms(kernel, prepared, settings, tables=tables, oms=oms)
    screen = Order1Screen(coarse_pe=np.array([1.0, 0.01]), base_pe=np.zeros(2), work=np.arange(2),
                          fine=np.array([0]), margin=3.0, tolerance_pe=0.0, threshold_pe=0.25,
                          omission=np.zeros((2, 2)), timings={})
    drawn = [figures.order1_in_y(10.0, synthetic_medium()),
             figures.optics(tables),
             figures.source(prepared),
             figures.selection(chosen, threshold_pe=oms.threshold_pe),
             figures.order0(chosen, np.array([2.0, 0.0])),
             figures.screened_oms(screen, np.array([5.0, 40.0])),
             figures.time_profiles(response(), 0)]
    for figure in drawn:
        assert figure.axes and figure.axes[0].get_title()
