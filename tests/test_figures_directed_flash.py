"""Figures of the directed flash show the numbers they are given."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from matplotlib.backends.backend_agg import FigureCanvasAgg

import lighthit as lh
from lighthit.figures import directed_flash as figures


def test_directed_flash_figures_draw():
    law = lh.LambertianEmission()
    laws = figures.emission_laws({"matte": law})
    line = laws.axes[0].lines[0]
    assert line.get_ydata()[0] == pytest.approx(4.0)
    assert np.isnan(line.get_ydata()[-1])

    charges = np.array([[1.0, 0.5, 0.25], [1e-20, 0.2, 0.1], [0.0, 0.1, 0.1]])
    bins = np.stack([charges, 0.5 * charges], axis=1)
    response = SimpleNamespace(charge_components_pe=charges, components_pe=bins,
                               relative_time_edges_ns=np.array([0.0, 5.0, 10.0]))
    around = figures.charge_around([0.0, 90.0, 180.0], response)
    for order, line in enumerate(around.axes[0].lines):
        np.testing.assert_array_equal(line.get_ydata(), np.where(charges[:, order] > 0, charges[:, order], np.nan))
    assert around.axes[0].get_ylim()[0] == pytest.approx(0.01)

    waveform = figures.waveforms(response, om=0)
    np.testing.assert_allclose(waveform.axes[0].patches[3].get_data().values, [1.75, 0.875])

    charge_pe = np.array([[np.nan, 2.0], [3.0, 4.0]])
    charge_map = figures.charge_map([-1.0, 1.0], [-1.0, 1.0], charge_pe, largest_pe=100.0)
    image = charge_map.axes[0].collections[0]
    np.testing.assert_array_equal(np.ma.getmaskarray(image.get_array()).reshape(2, 2), np.isnan(charge_pe))
    assert image.norm.vmax == 100.0
    for figure in (laws, around, waveform, charge_map):
        FigureCanvasAgg(figure).draw()
