"""Draw a directed point flash: its angular law, the charge around it and the light in time."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..phase_functions import PhaseFunction
    from ..transport import TransportResponse

#: Labels of the order columns.
ORDER_LABELS = ("Order 0", "Order 1", "Order ≥2")

#: Decades of charge shown below the largest one.
MAP_DECADES = 6


def emission_laws(laws: Mapping[str, PhaseFunction], *, ax: Axes | None = None) -> Figure:
    r"""Brightness of each law over that of an isotropic source, :math:`4\pi f(\theta)`.

    Parameters
    ----------
    laws : mapping of str to PhaseFunction
        Emission laws by their names.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.figure.Figure
        Brightness against the angle to the axis, zero light left out.

    Example
    -------
    >>> from lighthit import HenyeyGreenstein
    >>> line = emission_laws({"isotropic": HenyeyGreenstein(0.0)}).axes[0].lines[0]
    >>> line.get_ydata().round(12).tolist()[:3]
    [1.0, 1.0, 1.0]
    """
    fig, ax = new_axes(ax)
    angle_rad = np.linspace(0.0, np.pi, 721)
    for name, law in laws.items():
        brightness = 4 * np.pi * law.density(angle_rad)
        ax.plot(np.degrees(angle_rad), np.where(brightness > 0, brightness, np.nan), label=name)
    ax.set(yscale="log", ylim=(1e-3, None), xlim=(0, 180), xlabel="Angle to the axis (deg)",
           ylabel="Brightness over isotropic", title="Emission laws")
    ax.legend()
    return fig


def charge_around(angle_deg: ArrayLike, response: TransportResponse, *, ax: Axes | None = None) -> Figure:
    """Charge of OMs at one distance against the angle to the axis of the flash, by order.

    Parameters
    ----------
    angle_deg : (D,) array
        Increasing angles between the axis and the direction to the OMs, in response order, degrees.
    response : TransportResponse
        The response of these OMs, pe.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.figure.Figure
        One line per order, down to a tenth of the dimmest scattered charge.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> response = SimpleNamespace(charge_components_pe=np.array([[1.0, 0.5, 0.25], [0.0, 0.5, 0.25]]))
    >>> figure = charge_around([0.0, 90.0], response)
    >>> [line.get_label() for line in figure.axes[0].lines]
    ['Order 0', 'Order 1', 'Order ≥2']
    """
    fig, ax = new_axes(ax)
    charges = np.asarray(response.charge_components_pe)
    for label, charge in zip(ORDER_LABELS, charges.T):
        ax.plot(angle_deg, np.where(charge > 0, charge, np.nan), label=label)
    # the direct light of a beam falls by many decades below the scattered light
    dimmest = charges[:, 1:].min()
    ax.set(yscale="log", ylim=(0.1 * dimmest if dimmest > 0 else None, None), xlim=(0, 180),
           xlabel="Angle to the axis (deg)", ylabel="Charge (pe)",
           title="Charge around the laser")
    ax.legend()
    return fig


def charge_map(x_m: ArrayLike, z_m: ArrayLike, charge_pe: ArrayLike, *, title: str = "Charge map",
               largest_pe: float | None = None, ax: Axes | None = None) -> Figure:
    """Charge in the plane of the axis; the laser is at the origin and shines up.

    Parameters
    ----------
    x_m, z_m : (X,), (Z,) arrays
        Positions of the OMs across and along the axis, m.
    charge_pe : (Z, X) array
        Charge, all orders, pe; NaN where there is no OM.
    title : str
        Title of the axes.
    largest_pe : float, optional
        Top of the colour scale, the largest charge when omitted; equal tops make two maps comparable.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.figure.Figure
        Six decades of charge in colour.

    Example
    -------
    >>> figure = charge_map([-1.0, 1.0], [-1.0, 1.0], [[1.0, 2.0], [3.0, 4.0]])
    >>> figure.axes[0].get_title()
    'Charge map'
    """
    from matplotlib.colors import LogNorm
    fig, ax = new_axes(ax)
    charge = np.asarray(charge_pe, float)
    top = np.nanmax(charge) if largest_pe is None else largest_pe
    light = np.ma.masked_invalid(charge)
    image = ax.pcolormesh(x_m, z_m, light, norm=LogNorm(top / 10**MAP_DECADES, top), cmap="magma", shading="nearest")
    ax.set(aspect="equal", xlabel="Across the axis (m)", ylabel="Along the axis (m)", title=title)
    fig.colorbar(image, ax=ax, label="Charge (pe)")
    return fig


def waveforms(response: TransportResponse, om: int, *, window_ns: tuple[float, float] = (-10.0, 200.0),
              title: str = "Light in time", ax: Axes | None = None) -> Figure:
    """Light of one OM in time, by order and in total.

    Parameters
    ----------
    response : TransportResponse
        A response with time bins, pe per bin.
    om : int
        Index of the OM.
    window_ns : (float, float)
        Part of the readout shown, relative to the first possible arrival at the centre of the OM, ns.
    title : str
        Title of the axes.
    ax : matplotlib.axes.Axes, optional
        Axes to draw on.

    Returns
    -------
    matplotlib.figure.Figure
        Steps of photoelectrons per bin.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> response = SimpleNamespace(components_pe=np.ones((1, 2, 3)), relative_time_edges_ns=np.array([0.0, 5.0, 10.0]))
    >>> len(waveforms(response, om=0).axes[0].patches)
    4
    """
    fig, ax = new_axes(ax)
    bins_pe = response.components_pe[om]
    for label, light in zip(ORDER_LABELS, bins_pe.T):
        ax.stairs(light, response.relative_time_edges_ns, label=label)
    ax.stairs(bins_pe.sum(axis=1), response.relative_time_edges_ns, color="black", linewidth=0.8, label="All orders")
    largest = bins_pe.sum(axis=1).max()
    ax.set(yscale="log", ylim=(1e-4 * largest, 2 * largest), xlim=window_ns, xlabel="Time after the first arrival (ns)",
           ylabel="Photoelectrons per bin", title=title)
    ax.legend()
    return fig
