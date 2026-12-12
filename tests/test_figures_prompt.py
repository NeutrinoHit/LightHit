"""The figures of orders 0 and 1 draw."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import prompt as figures
from lighthit.medium import synthetic_medium
from lighthit.prompt import PromptTransportResponse


def response():
    """Two OMs, one with the fine pass and one with the screen only."""
    return PromptTransportResponse(
        detector=None, relative_time_edges_ns=np.array([0.0, 1.0, 2.0]), time_origin_ns=np.zeros(2),
        charge_orders_pe=np.array([[2.0, 1.0], [0.0, 0.01]]),
        bins_orders_pe=np.array([[[2.0, 0.6], [0.0, 0.4]], [[0.0, 0.0], [0.0, 0.0]]]),
        active=np.array([True, False]), computed=np.ones(2, bool), method="prompt",
        metadata={"order1_level": [2, 1], "threshold_pe": 0.25})


def test_every_step_draws():
    drawn = [figures.order1_in_y(10.0, synthetic_medium()),
             figures.screened_oms(response(), np.array([5.0, 40.0]), extra_pe=np.array([0.0, 0.1])),
             figures.time_profiles(response(), 0)]
    for figure in drawn:
        assert figure.axes and figure.axes[0].get_title()
