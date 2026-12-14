"""Stored event components and their order-summed charge at selected OMs."""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..event import SourceComponent
    from ..model import DetectorArray


def event_components(components: Sequence[SourceComponent], detector: DetectorArray,
                     *, ax: Axes | None = None) -> Figure:
    """Draw the stored component chords and OM centres in the x–z plane.

    Pass the detector subset used to compute the charges in
    :func:`component_charges` so the two figures show the same OMs.

    Returns
    -------
    Figure
        Event geometry, with one colour per component.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> from lighthit.event import SourceComponent
    >>> detector = example_kernel([[3., 0., 0.]]).detector
    >>> event_components([SourceComponent("shower", example_step())], detector).axes[0].get_xlabel()
    'x (m)'
    """
    from matplotlib.collections import LineCollection

    figure, ax = new_axes(ax)
    positions_m = detector.positions_m
    ax.scatter(positions_m[:, 0], positions_m[:, 2], color="black", marker="x", label="OMs")
    for index, component in enumerate(components):
        starts_m = component.source.start_m
        ends_m = starts_m + component.source.length_m[:, None] * component.source.direction
        chords_m = np.stack((starts_m, ends_m), axis=1)
        ax.add_collection(LineCollection(chords_m[:, :, (0, 2)], colors=f"C{index % 10}",
                                         label=component.label or component.kind))
    ax.autoscale_view()
    ax.set(xlabel="x (m)", ylabel="z (m)", title="Event components")
    ax.set_aspect("equal")
    ax.legend()
    return figure


def component_charges(detector: DetectorArray, charges_pe: ArrayLike, labels: Sequence[str],
                      *, ax: Axes | None = None) -> Figure:
    """Stack component charges, each summed over scattering orders.

    ``charges_pe`` has shape (components, OMs) in photoelectrons. Its OM axis
    follows the detector subset, in distance order if nearest OMs were selected.

    Returns
    -------
    Figure
        One bar per OM, with height equal to the total expected charge.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> detector = example_kernel([[3., 0., 0.]]).detector
    >>> figure = component_charges(detector, [[1.], [2.]], ["shower", "muon"])
    >>> [bar.get_height().item() for bar in figure.axes[0].patches]
    [1.0, 2.0]
    """
    charges_pe = np.asarray(charges_pe, float)
    count = len(detector.positions_m)
    if charges_pe.shape != (len(labels), count):
        raise ValueError("charges_pe must have one row per label and one column per OM")
    figure, ax = new_axes(ax)
    indices = np.arange(count)
    identifiers = detector.identifiers.get("uid", indices + 1)
    bottom_pe = np.zeros(count)
    for charge_pe, label in zip(charges_pe, labels):
        ax.bar(indices, charge_pe, bottom=bottom_pe, label=label)
        bottom_pe += charge_pe
    ax.set(xticks=indices, xticklabels=identifiers, xlabel="OM", ylabel="Charge (pe)",
           title="Charge by event component")
    ax.legend()
    return figure
