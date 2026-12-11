r"""Figures of the steps of :mod:`lighthit.emission_cells`.

One function per step of the method of :mod:`lighthit.emission_cells`:

==========================  ==================================================
step                        figure
==========================  ==================================================
1, 2. frame, coordinates    :func:`steps_in_frame`: the steps in the plane
                            (:math:`z`, :math:`\rho`), coloured by light
3, 4. keys, levels          :func:`cells_per_level`: cells kept at every level
5. sums                     :func:`light_per_cell`: the share of the light of
                            every cell, with ``min_fraction``
6. stencil                  :func:`direction_of_light`: light against the
                            cosine to the axis, steps and elements
7. elements                 :func:`light_along_axis`: light per slice of the
                            axis, steps and elements
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..emission_cells import CellAssignment, CellCoordinates, CellMeans, FrameVectors
from ..sources import SpectralLightElements
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _light(elements: SpectralLightElements) -> np.ndarray:
    """Light :math:`c_0 + c_2/n^2` of every element at its reference index."""
    n = float(elements.reference_phase_index)
    return elements.coefficient0 + elements.coefficient2 / n ** 2


def steps_in_frame(coordinates: CellCoordinates, light: np.ndarray, *,
                   ax: Axes | None = None) -> Figure:
    r"""Steps 1-2: the steps in the plane of the axis coordinate and the distance from the axis.

    Each step is a point (:math:`z`, :math:`\rho = \sqrt{x_u^2 + x_v^2}`)
    with the colour of its light.

    Parameters
    ----------
    coordinates : lighthit.emission_cells.CellCoordinates
        The steps in the frame.
    light : (N,) array
        Light of the steps.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.emission_cells import CellCoordinates
    >>> point = CellCoordinates(*[np.array([0.1, 0.2]) for _ in range(7)])
    >>> len(steps_in_frame(point, np.array([1.0, 2.0])).axes)
    2
    """
    figure, ax = new_axes(ax)
    radiating = light > 0
    rho_m = np.hypot(coordinates.u_m, coordinates.v_m)
    points = ax.scatter(coordinates.z_m[radiating], rho_m[radiating], c=light[radiating], s=2,
                        cmap="viridis", norm="log")
    figure.colorbar(points, ax=ax, label="light of a step")
    ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel(r"$z$ along the axis, m")
    ax.set_ylabel(r"$\rho$ from the axis, m")
    ax.set_title("Steps in the frame of the cells")
    return figure


def cells_per_level(assignment: CellAssignment, *, ax: Axes | None = None) -> Figure:
    """Steps 3-4: number of cells kept at every level, fine to coarse.

    Parameters
    ----------
    assignment : lighthit.emission_cells.CellAssignment
        The cells.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.emission_cells import CellAssignment
    >>> len(cells_per_level(CellAssignment(np.zeros(3, int), 4, [3, 0, 0, 1])).axes)
    1
    """
    figure, ax = new_axes(ax)
    levels = np.arange(len(assignment.per_level))
    ax.bar(levels, assignment.per_level)
    ax.set_xticks(levels)
    ax.set_yscale("log")
    ax.set_xlabel("level (0 the finest)")
    ax.set_ylabel("cells kept")
    ax.set_title(f"{assignment.count} cells from {len(assignment.cell)} steps")
    return figure


def light_per_cell(means: CellMeans, *, min_fraction: float, ax: Axes | None = None) -> Figure:
    r"""Step 5: share :math:`W/\sum W` of the light of every cell.

    The cells of all levels but the last hold at least ``min_fraction``; the
    cells of the last level may hold less.

    Parameters
    ----------
    means : lighthit.emission_cells.CellMeans
        The cells.
    min_fraction : float
        The limit of :class:`lighthit.emission_cells.EmissionCells`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.emission_cells import cell_means
    >>> sums = np.array([[2.0, -5.0, 0.0, 0.0, 2.0, 0.0, 0.0, 2.0, 2.0, 0.2, 0.002]] * 2)
    >>> len(light_per_cell(cell_means(sums), min_fraction=1e-5).axes)
    1
    """
    figure, ax = new_axes(ax)
    share = means.light / means.light.sum()
    lowest = min(share.min(), min_fraction) / 2
    ax.hist(share, bins=np.geomspace(lowest, share.max() * 2, 61), histtype="step")
    ax.axvline(min_fraction, color="tab:red", label=f"min_fraction = {min_fraction:g}")
    ax.set_xscale("log")
    ax.set_xlabel(r"share of the light $W/\sum W$")
    ax.set_ylabel("cells")
    ax.set_title("Light of the cells")
    ax.legend()
    return figure


def direction_of_light(steps: SpectralLightElements, merged: SpectralLightElements,
                       frame: FrameVectors, *, bins: int = 100, ax: Axes | None = None) -> Figure:
    r"""Step 6: light against the cosine of the direction to the axis, steps and elements.

    The stencil keeps the mean and the covariance of the directions of a
    cell, so the two histograms agree on the scale of the cells (2-20
    degrees, :data:`lighthit.emission_cells.DEFAULT_LEVELS`).

    Parameters
    ----------
    steps : SpectralLightElements
        The steps.
    merged : SpectralLightElements
        The elements of the cells.
    frame : lighthit.emission_cells.FrameVectors
        The frame, for the axis.
    bins : int
        Bins in :math:`\cos\theta` over [-1, 1] (100: 0.02 per bin).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.emission_cells import frame_of_steps, merge
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5).to_elements(step_m=0.05)
    >>> len(direction_of_light(steps, merge(steps)[0], frame_of_steps(steps)).axes)
    1
    """
    figure, ax = new_axes(ax)
    edges = np.linspace(-1.0, 1.0, bins + 1)
    for elements, label in ((steps, f"{len(steps)} steps"), (merged, f"{len(merged)} elements")):
        ax.hist(elements.direction @ frame.axis, bins=edges, weights=_light(elements),
                histtype="step", label=label)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\cos\theta$ of the direction to the axis")
    ax.set_ylabel("light")
    ax.set_title("Directions of the light")
    ax.legend(loc="upper left")
    return figure


def light_along_axis(steps: SpectralLightElements, merged: SpectralLightElements,
                     frame: FrameVectors, *, slice_m: float = 0.25, ax: Axes | None = None) -> Figure:
    r"""Step 7: light per slice of the axis, steps and elements.

    Parameters
    ----------
    steps : SpectralLightElements
        The steps.
    merged : SpectralLightElements
        The elements of the cells.
    frame : lighthit.emission_cells.FrameVectors
        The frame.
    slice_m : float
        Width of a slice, m; the axial size of the finest level.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.emission_cells import frame_of_steps, merge
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.5).to_elements(step_m=0.05)
    >>> len(light_along_axis(steps, merge(steps)[0], frame_of_steps(steps)).axes)
    1
    """
    figure, ax = new_axes(ax)
    along = [(e.midpoints_m - frame.centre_m) @ frame.axis for e in (steps, merged)]
    low = np.floor(min(a.min() for a in along) / slice_m)
    high = np.floor(max(a.max() for a in along) / slice_m) + 2
    edges_m = np.arange(low, high) * slice_m
    for elements, along_m, label in ((steps, along[0], "steps"), (merged, along[1], "elements")):
        ax.hist(along_m, bins=edges_m, weights=_light(elements), histtype="step", label=label)
    ax.set_xlabel(r"$z$ along the axis, m")
    ax.set_ylabel(f"light per {slice_m:g} m")
    ax.set_title("Light along the axis")
    ax.legend()
    return figure
