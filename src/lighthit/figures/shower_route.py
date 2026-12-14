r"""Figures of the shower route and the stream plan.

Why
---
The route converts Geant4 steps into time-resolved charge on each optical
module (OM). The source plots show which elements give that light; the OM
plots show how each order contributes.

Notation
--------
=====     ==================  ====
symbol    code                unit
=====     ==================  ====
t         time_ns             ns
Q_s       charge_pe           pe
x, z      start_m             m
=====     ==================  ====

Method
------
1. Plot the reference-index light of the Geant4 steps along the emission clock.
2. Plot the bin charge of orders 0, 1 and >=2 on each selected OM clock,
   together with their sum.
3. Project the streamed shower cells, muon steps and muon family cells onto
   the event's xz plane.

See docs/shower-route.md and docs/streamed-showers.md.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from . import new_axes
from ..streamed import StreamedMuon

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..sources import SpectralLightElements
    from ..streamed import StreamedShower
    from ..transport import HybridTransportResponse


def step_light(steps: SpectralLightElements, *, ax: Axes | None = None) -> Figure:
    r"""Cumulative light of the steps at the reference phase index.

    At each emission start time :math:`t_i`, add
    :math:`c_{0i}+c_{2i}/n_{\rm ref}^2` for an open cone.

    Parameters
    ----------
    steps : SpectralLightElements
        Source steps, with emission start time in ns.
    ax : Axes, optional
        Axes for the light curve.

    Returns
    -------
    Figure
        Reference-index light versus emission start time.

    Example
    -------
    >>> from lighthit.direct_ring import example_step
    >>> step_light(example_step()).axes[0].get_xlabel()
    'Emission start time (ns)'
    """
    figure, ax = new_axes(ax)
    order = np.argsort(steps.start_ns)
    light = np.maximum(steps.light_at_reference_index(), 0.0)
    ax.step(steps.start_ns[order], np.cumsum(light[order]), where="post")
    ax.set(xlabel="Emission start time (ns)", ylabel="Cumulative light (photons nm)",
           title="Light of the shower steps")
    return figure


def order_profiles(response: HybridTransportResponse, receivers: ArrayLike) -> Figure:
    r"""Plot bin charges by scattering order and their sum on selected OMs.

    Parameters
    ----------
    response : HybridTransportResponse
        Time edges in ns and bin charges in pe, indexed by OM, bin and order.
    receivers : (M,) array
        Row indices of active OMs to plot, in the desired order.

    Returns
    -------
    Figure
        One panel per OM with the three order profiles and their sum.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> response = SimpleNamespace(components_pe=np.ones((1, 2, 3)),
    ...                            relative_time_edges_ns=np.arange(3))
    >>> order_profiles(response, [0]).axes[0].get_title()
    'OM 0'
    """
    from matplotlib.figure import Figure

    rows = np.asarray(receivers, int)
    if not len(rows):
        figure, ax = new_axes()
        ax.set(title="No active OMs", xlabel="Time from OM origin (ns)", ylabel="Charge (pe/bin)")
        return figure
    figure = Figure(layout="constrained")
    panel = figure.subplots(len(rows), 1, sharex=True, squeeze=False)
    edges = response.relative_time_edges_ns
    for row, ax in zip(rows, panel[:, 0]):
        bins_pe = response.components_pe[row]
        for order, label in enumerate(("Direct", "One scattering", "Multiple scattering")):
            ax.stairs(bins_pe[:, order], edges, label=label)
        ax.stairs(bins_pe.sum(axis=1), edges, label="Total", color="black", linestyle="--")
        ax.set(ylabel="Charge (pe/bin)", title=f"OM {row}")
    panel[0, 0].legend()
    panel[-1, 0].set_xlabel("Time from OM origin (ns)")
    return figure


def stream_parts(sources: list[StreamedShower | None], *, ax: Axes | None = None) -> Figure:
    """Draw the streamed components in the xz plane.

    Parameters
    ----------
    sources : list of StreamedShower, StreamedMuon or None
        Components returned by :func:`lighthit.streamed.streamed_sources`.
        Coordinates are emission starts in m.
    ax : Axes, optional
        Axes for the event projection.

    Returns
    -------
    Figure
        Primary steps and cell elements, distinguished by component and origin.

    Example
    -------
    >>> stream_parts([None]).axes[0].get_title()
    'Streamed sources'
    """
    figure, ax = new_axes(ax)
    for component, source in enumerate(sources):
        if source is None:
            continue
        positions = source.elements.start_m
        if isinstance(source, StreamedMuon):
            own = source.elements.uid == source.primary_uid
            ax.plot(positions[own, 0], positions[own, 2], ".", label=f"Muon {component} steps")
            ax.plot(positions[~own, 0], positions[~own, 2], ".", label=f"Muon {component} family cells")
        else:
            ax.plot(positions[:, 0], positions[:, 2], ".", label=f"Shower {component} cells")
    ax.set(xlabel="x (m)", ylabel="z (m)", title="Streamed sources", aspect="equal")
    if ax.lines:
        ax.legend()
    return figure
