"""Draw radial table coverage and separated orders of an isotropic flash."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import cycle
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..transport import TransportResponse


@dataclass(frozen=True)
class TableCoverage:
    """Wavelength (nm), radial knots (m) and transport orders served by a table."""

    wavelength_nm: float
    radii_m: ArrayLike
    kind: str


def table_store(tables: Sequence[TableCoverage], *, ax: Axes | None = None) -> Figure:
    """Show the radial knots of each stored band, grouped by table kind.

    Parameters
    ----------
    tables : sequence of TableCoverage
        One record per band and table representation.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.figure.Figure
        Table coverage on a logarithmic radius axis.

    Example
    -------
    >>> tables = [TableCoverage(wavelength_nm=450., radii_m=[3., 6., 12.],
    ...                         kind="Directional (orders 1 and ≥2)")]
    >>> table_store(tables).axes[0].get_xscale()
    'log'
    """
    fig, ax = new_axes(ax)
    kinds = dict.fromkeys(table.kind for table in tables)
    for kind, marker in zip(kinds, cycle(("o", "s", "D"))):
        radii, bands = [], []
        for table in tables:
            if table.kind == kind:
                radii.extend(table.radii_m)
                bands.extend(np.full(len(table.radii_m), table.wavelength_nm))
        ax.plot(radii, bands, linestyle="none", marker=marker,
                markerfacecolor="none", label=kind)
    ax.set(xscale="log", xlabel="Radius (m)", ylabel="Wavelength (nm)", title="Table store")
    if tables:
        ax.legend()
    return fig


def flash_orders(distance_m: ArrayLike, response: TransportResponse, *,
                 ax: Axes | None = None) -> Figure:
    """Plot expected flash charge by collision order and source-to-OM distance.

    Parameters
    ----------
    distance_m : (D,) array
        Positive source-to-OM centre distances, in response order, m.
    response : TransportResponse
        One flash response with three separate charge columns, pe.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.figure.Figure
        Charge versus distance. Nonpositive charges are omitted on the log scale.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
    >>> charge = np.array([[1.0, 0.5, 0.25]])
    >>> count = len(kernel.config.relative_time_edges_ns) - 1
    >>> response = kernel.response(spectrum=charge[None], components=np.zeros((1, count, 3)),
    ...     charge=charge, origins=np.zeros(1), active=np.ones(1, bool), method="flash", metadata={})
    >>> [line.get_label() for line in flash_orders([3.0], response).axes[0].lines]
    ['Order 0', 'Order 1', 'Order ≥2']
    """
    fig, ax = new_axes(ax)
    distance = np.asarray(distance_m, float)
    index = np.argsort(distance)
    for label, charge in zip(("Order 0", "Order 1", "Order ≥2"), response.charge_components_pe.T):
        sorted_charge = charge[index]
        ax.plot(distance[index], np.where(sorted_charge > 0, sorted_charge, np.nan), label=label)
    ax.set(xscale="log", yscale="log", xlabel="Source-to-OM distance (m)",
           ylabel="Charge (pe)", title="Flash at the glass boundary")
    ax.legend()
    return fig
