r"""Figures of the steps of :mod:`lighthit.axial_slices`, :mod:`lighthit.transverse_stencil` and :mod:`lighthit.basis_response`.

One function per step with an intermediate result, with the step numbers of
the module docstring of :mod:`lighthit.axial_slices`:

==============================  ===================================================
step                            figure
==============================  ===================================================
1-3                             :func:`slices_on_shower`: light of the chord
                                midpoints in the plane (:math:`z`, :math:`x`) and
                                the slices :math:`z_r` that hold light
3-4                             :func:`interpolation_weights`: the weight of a
                                slice or tick against the distance of a point
5, 8                            :func:`stencil_slice`: the light of one slice
                                across the axis, its points and their weights
7-8                             :func:`slice_coefficients`:
                                :math:`|\sum_{p \in r} A_{p,\ell 0}(0)|` against
                                slice and degree
response                        :func:`om_response`: :math:`|N_d(\omega)|` of a
                                few OMs against :math:`\omega`
==============================  ===================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..axial_source import AxialSource, AxisCoordinates

#: Bins of the two-dimensional histogram of :func:`slices_on_shower`, per axis.
HISTOGRAM_BINS = 120

#: Samples of the distance in :func:`interpolation_weights`.
INTERPOLATION_SAMPLES = 1001

#: Half width of the view of :func:`stencil_slice` about the centre of the
#: slice, in stencil arms :math:`s`, and the distance of a label from its point.
STENCIL_VIEW = 2.5
STENCIL_LABEL_POINTS = 10


def slices_on_shower(coordinates: AxisCoordinates, photons: np.ndarray, source: AxialSource, *,
                     ax: Axes | None = None) -> Figure:
    r"""Steps 1-3: the light of the chord midpoints in (:math:`z`, :math:`x`) and the slices.

    The colour is the light per bin on a logarithmic scale; the vertical lines
    are the slices :math:`z_r` that have a point of the basis.

    Parameters
    ----------
    coordinates : lighthit.axial_source.AxisCoordinates
        The midpoints in the axis frame (:meth:`AxisFrame.coordinates`).
    photons : (N,) array
        :math:`Q_i`.
    source : lighthit.axial_source.AxialSource
        The basis of :func:`lighthit.axial_slices.compile_axial_slices`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.axial_slices import compile_axial_slices
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.1).field(0)
    >>> source = compile_axial_slices(track, 2, [0.0], stencil_threshold_m=0.03,
    ...                               azimuthal_degree=0)
    >>> len(slices_on_shower(source.frame.coordinates(track), track.photons, source).axes)
    2
    """
    figure, ax = new_axes(ax)
    x_m = coordinates.offset_m @ source.frame.first
    _, _, _, image = ax.hist2d(coordinates.z_m, x_m, bins=HISTOGRAM_BINS, weights=photons,
                               cmin=np.finfo(float).tiny, norm="log", cmap="viridis")
    figure.colorbar(image, ax=ax, label=r"light $\sum Q$ per bin")
    for z_m in np.unique(source.z_m):
        ax.axvline(z_m, color="0.6", linewidth=0.4)
    ax.set_xlabel(r"$z$ along the axis, m")
    ax.set_ylabel(r"$x$ across the axis, m")
    ax.set_title(f"Slices every {source.summary['cell_m']:g} m on the light")
    return figure


def interpolation_weights(*, ax: Axes | None = None) -> Figure:
    r"""Steps 3-4: the weight that a slice or a tick gives to a chord point at distance :math:`u` from it.

    :math:`u` is in units of :math:`h` for a slice and of :math:`\Delta t` for a
    tick. The linear and cubic curves are the Lagrange weights of
    :func:`lighthit.axial_slices.lagrange_weights` (``axial_order`` 1 and 3,
    ``time_deposit`` ``"linear"`` and ``"cubic"``); ``"nearest"`` gives the
    whole point to the nearest tick. The cubic weight is negative for
    :math:`1 < |u| < 2`.

    Parameters
    ----------
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(interpolation_weights().axes)
    1
    """
    from ..axial_slices import lagrange_weights

    figure, ax = new_axes(ax)
    distance = np.linspace(-2.5, 2.5, INTERPOLATION_SAMPLES)
    position = -distance
    base = np.floor(position)
    for order, label in ((1, "linear"), (3, "cubic")):
        weights = lagrange_weights(position - base, order)
        node_weight = np.zeros_like(distance)
        for shift, weight in zip(weights.shifts, weights.weights):
            node_weight += np.where(base + shift == 0, weight, 0.0)
        ax.plot(distance, node_weight, label=label)
    ax.plot(distance, (np.rint(position) == 0).astype(float), linestyle="--",
            label="nearest tick")
    ax.axhline(0.0, color="0.6", linewidth=0.5)
    ax.set_xlabel(r"distance $u$ of the chord point, in $h$ or $\Delta t$")
    ax.set_ylabel("weight of the slice or tick")
    ax.set_title("Weights of a slice or a tick")
    ax.legend()
    return figure


def stencil_slice(coordinates: AxisCoordinates, photons: np.ndarray, source: AxialSource, *,
                  slice_z_m: float | None = None, ax: Axes | None = None) -> Figure:
    r"""Steps 5 and 8: the light of one slice across the axis, with its points and their weights.

    The cloud is the light :math:`Q_i` of the chord midpoints within
    :math:`h/2` of the slice, in (:math:`x`, :math:`y`) across the axis. The
    points of the slice (five for a wide slice, its centre and four arms at
    :math:`\pm s`; one for a thin slice) are labelled with their light
    :math:`a_p = \sqrt{4\pi}\,\mathrm{Re}\,A_{p,00}` at the first frequency
    (:math:`\omega = 0` on the route grid), relative to the light
    :math:`M_0 = \sum_p a_p` of the slice; the weights may be negative. The
    view is :data:`STENCIL_VIEW` arms about the centre of the points. The
    points are found by their :math:`z`, so a basis with ``point_selection``
    shows the points it kept. A slice with no midpoint within :math:`h/2`
    (the outer slices of the cubic weights) has no cloud and no colour bar.

    Parameters
    ----------
    coordinates : lighthit.axial_source.AxisCoordinates
        The midpoints in the axis frame (:meth:`AxisFrame.coordinates`).
    photons : (N,) array
        :math:`Q_i`.
    source : lighthit.axial_source.AxialSource
        The basis.
    slice_z_m : float, optional
        :math:`z_r` of the slice; by default the slice of most light among
        those with five points (or among all, if none has five).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.axial_slices import compile_axial_slices
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.1).field(0)
    >>> source = compile_axial_slices(track, 2, [0.0], stencil_threshold_m=0.03,
    ...                               azimuthal_degree=0)
    >>> len(stencil_slice(source.frame.coordinates(track), track.photons, source).axes)
    2
    """
    figure, ax = new_axes(ax, size=(5.5, 4.5))
    column = int(np.flatnonzero(source.kept == 0)[0])
    light = np.sqrt(4 * np.pi) * source.channels[:, column, 0].real
    z_slice, slice_of_point = np.unique(source.z_m, return_inverse=True)
    if slice_z_m is None:
        counts = np.bincount(slice_of_point, minlength=len(z_slice))
        slice_light = np.bincount(slice_of_point, weights=light, minlength=len(z_slice))
        candidates = counts == counts.max()
        chosen = int(np.flatnonzero(candidates)[np.argmax(slice_light[candidates])])
    else:
        chosen = int(np.argmin(np.abs(z_slice - slice_z_m)))
    z_r = float(z_slice[chosen])

    # the cloud of the chord midpoints of the slice
    inside = np.abs(coordinates.z_m - z_r) <= 0.5 * source.summary["cell_m"]
    inside &= photons > 0
    x_m = coordinates.offset_m[inside] @ source.frame.first
    y_m = coordinates.offset_m[inside] @ source.frame.second
    if inside.any():
        image = ax.scatter(x_m, y_m, c=photons[inside], s=4, norm="log", cmap="viridis")
        figure.colorbar(image, ax=ax, label=r"light $Q_i$ of a chord")

    # the points and their weights relative to the light of the slice, labels pointing outward
    points = np.flatnonzero(slice_of_point == chosen)
    position = source.transverse_m[points]
    centre = position.mean(axis=0)
    slice_light = light[points].sum()
    ax.scatter(position[:, 0], position[:, 1], marker="x", s=60, color="crimson",
               label="points of the slice")
    for point, at in zip(points, position):
        outward = at - centre
        length = np.hypot(*outward)
        offset = (0.0, -1.0) if length == 0 else outward / length
        side = "left" if offset[0] > 0.5 else "right" if offset[0] < -0.5 else "center"
        ax.annotate(f"{light[point] / slice_light:.3f}", at,
                    xytext=(STENCIL_LABEL_POINTS * offset[0], STENCIL_LABEL_POINTS * offset[1]),
                    textcoords="offset points", ha=side, va="center", color="crimson",
                    bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none",
                              alpha=0.8))
    reach = STENCIL_VIEW * (source.summary["stencil_m"] or float(np.ptp(position)) or 1.0)
    ax.set_xlim(centre[0] - reach, centre[0] + reach)
    ax.set_ylim(centre[1] - reach, centre[1] + reach)
    ax.set_aspect("equal")
    ax.set_xlabel(r"$x$, m")
    ax.set_ylabel(r"$y$, m")
    ax.set_title(f"Slice at z = {z_r:.2f} m: {len(points)} points, $a_p / M_0$")
    ax.legend(loc="upper right")
    return figure


def slice_coefficients(source: AxialSource, *, frequency: int = 0,
                       ax: Axes | None = None) -> Figure:
    r"""Steps 7-8: :math:`|\sum_{p \in r} A_{p,\ell 0}(\omega)|` of every slice :math:`r` and degree :math:`\ell`.

    The points of one slice are summed (the stencil keeps their sum, the
    light of the slice); the colour is on a logarithmic scale.

    Parameters
    ----------
    source : lighthit.axial_source.AxialSource
        The basis.
    frequency : int
        Index of :math:`\omega` in the channels; 0 (the first, :math:`\omega = 0`
        on the route grid) by default.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.axial_slices import compile_axial_slices
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.1).field(0)
    >>> len(slice_coefficients(compile_axial_slices(track, 4, [0.0], stencil_threshold_m=0.03,
    ...                               azimuthal_degree=0)).axes)
    2
    """
    figure, ax = new_axes(ax)
    degree = np.arange(source.degree + 1)
    columns = [int(np.flatnonzero(source.kept == ell * ell + ell)[0]) for ell in degree]
    z_slice, row = np.unique(source.z_m, return_inverse=True)
    table = np.zeros((len(degree), len(z_slice)), complex)
    for ell, column in enumerate(columns):
        table[ell] = np.bincount(row, source.channels[:, column, frequency].real,
                                 minlength=len(z_slice))
        table[ell] += 1j * np.bincount(row, source.channels[:, column, frequency].imag,
                                       minlength=len(z_slice))
    size = np.abs(table)
    floor = size.max() * 1e-6 if size.max() > 0 else 1.0
    image = ax.pcolormesh(z_slice, degree, np.maximum(size, floor), norm="log", shading="nearest",
                          cmap="viridis")
    figure.colorbar(image, ax=ax, label=r"$|\sum_{p\in r} A_{p,\ell 0}|$")
    ax.set_xlabel(r"$z_r$ of the slice, m")
    ax.set_ylabel(r"degree $\ell$ ($m = 0$)")
    ax.set_title("Channels of the slices")
    return figure


def om_response(omega_per_ns: np.ndarray, responses: dict[str, np.ndarray], *,
                ax: Axes | None = None) -> Figure:
    r"""The order :math:`\ge 2` response :math:`|N_d(\omega)|` of a few OMs against :math:`\omega`.

    Parameters
    ----------
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    responses : dict of label to (W,) complex array
        :math:`N_d(\omega)` of :func:`lighthit.basis_response.response_two_fields`, one
        per OM, in the unit that its ``out_scale`` gives (pe with the effective
        area of the OM).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> omega = np.linspace(0.0, 1.0, 5)
    >>> len(om_response(omega, {"OM 1": np.exp(-omega)}).axes)
    1
    """
    figure, ax = new_axes(ax)
    for label, response in responses.items():
        ax.semilogy(omega_per_ns, np.abs(response), marker=".", label=label)
    ax.set_xlabel(r"$\omega$, rad/ns")
    ax.set_ylabel(r"$|N_d(\omega)|$")
    ax.set_title(r"Order $\geq 2$ response of the OMs")
    ax.legend()
    return figure
