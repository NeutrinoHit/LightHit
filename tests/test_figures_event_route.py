"""Draw both event-route figures with synthetic water and steps."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.direct_ring import example_kernel, example_step
from lighthit.event import SourceComponent
from lighthit.figures.event_route import component_charges, event_components


def test_event_figures():
    detector = example_kernel([[3., 0., 0.], [5., 0., 2.]]).detector
    step = example_step(length_m=2.)
    components = [SourceComponent("shower", step),
                  SourceComponent("muon", replace(step, start_m=np.ones((1, 3))),
                                  ancestry={}, primary_uid=1)]
    geometry = event_components(components, detector)
    geometry.canvas.draw()
    assert [artist.get_label() for artist in geometry.axes[0].collections] == [
        "OMs", "shower", "muon"]
    charges = component_charges(detector, [[1., 2.], [3., 4.]], ["shower", "muon"])
    charges.canvas.draw()
    assert [(bar.get_y(), bar.get_height()) for bar in charges.axes[0].patches] == [
        (0., 1.), (0., 2.), (1., 3.), (2., 4.)]
