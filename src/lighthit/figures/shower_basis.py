r"""Figures of the steps of :mod:`lighthit.axial_slices`, :mod:`lighthit.transverse_stencil` and :mod:`lighthit.basis_response`.

One function per step with an intermediate result, with the step numbers of
the module docstring of :mod:`lighthit.axial_slices`:

==============================  ===================================================
step                            figure
==============================  ===================================================
1-3                             :func:`slices_on_shower`: light of the chord
                                midpoints in the plane (:math:`z`, :math:`x`) and
                                the slices :math:`z_r` that hold light
5, 8                            :func:`stencil_points`: the points of the basis
                                across the axis, centres and arms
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
    >>> source = compile_axial_slices(track, 2, [0.0], azimuthal_degree=0)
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


def stencil_points(source: AxialSource, *, ax: Axes | None = None) -> Figure:
    r"""Steps 5 and 8: the points of the basis across the axis, coloured by :math:`z`.

    A thin slice has one point at the centroid of its light (circles); a wide
    slice has its centre and four arms at :math:`\pm s` (crosses).

    Parameters
    ----------
    source : lighthit.axial_source.AxialSource
        The basis.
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
    >>> len(stencil_points(compile_axial_slices(track, 2, [0.0], azimuthal_degree=0)).axes)
    2
    """
    figure, ax = new_axes(ax, size=(5.0, 4.5))
    slices = int(source.summary["slices"])
    centres, arms = slice(0, slices), slice(slices, None)
    scale = (source.z_m.min(), source.z_m.max())
    image = ax.scatter(source.transverse_m[centres, 0], source.transverse_m[centres, 1],
                       c=source.z_m[centres], vmin=scale[0], vmax=scale[1], marker="o", s=14,
                       label="slice centres")
    ax.scatter(source.transverse_m[arms, 0], source.transverse_m[arms, 1], c=source.z_m[arms],
               vmin=scale[0], vmax=scale[1], marker="+", s=30, label="arms of the stencil")
    figure.colorbar(image, ax=ax, label=r"$z$ of the slice, m")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xlabel(r"$x$, m")
    ax.set_ylabel(r"$y$, m")
    ax.set_title(f"{source.summary['stencil_slices']} of {slices} slices with a stencil")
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
    >>> len(slice_coefficients(compile_axial_slices(track, 4, [0.0], azimuthal_degree=0)).axes)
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
