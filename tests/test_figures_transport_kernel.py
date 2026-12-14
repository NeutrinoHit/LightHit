"""Transport figures on synthetic table coverage and a flash response."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from matplotlib.backends.backend_agg import FigureCanvasAgg

from lighthit.direct_ring import example_kernel
from lighthit.figures import transport_kernel as figures


def test_transport_figures_draw():
    radii = np.array([3., 6., 12.])
    tables = [figures.TableCoverage(wavelength_nm=450., radii_m=radii, kind=kind)
              for kind in ("Directional", "Packed ≥2")]
    coverage = figures.table_store(tables)
    assert len(coverage.axes[0].lines) == len(tables)
    for table, line in zip(tables, coverage.axes[0].lines):
        np.testing.assert_array_equal(line.get_xdata(), table.radii_m)
        np.testing.assert_array_equal(line.get_ydata(), np.full(len(radii), table.wavelength_nm))

    kernel = example_kernel(np.column_stack((radii, np.zeros((len(radii), 2)))))
    charge = radii[:, None] ** -2 * np.array([1., .5, .25])
    count = len(kernel.config.relative_time_edges_ns) - 1
    response = kernel.response(spectrum=charge[None], components=np.zeros((len(radii), count, 3)),
                               charge=charge, origins=np.zeros(len(radii)), active=radii > 0,
                               method="flash", metadata={})
    flash = figures.flash_orders(radii, response)
    for order, line in enumerate(flash.axes[0].lines):
        np.testing.assert_array_equal(line.get_ydata(), charge[:, order])
    for figure in (coverage, flash):
        FigureCanvasAgg(figure).draw()
