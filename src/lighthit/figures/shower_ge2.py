r"""Figures of the steps of :mod:`lighthit.shower.ge2`: node sources, predictor and the time profiles of order :math:`\ge 2`.

One function per step with an intermediate result, with the step numbers of
the module docstring of :mod:`lighthit.shower.ge2`:

=====  ========================================================================
step   figure
=====  ========================================================================
1      :func:`step_delays`: the delay of every step behind the light front,
       with the prompt limit and the cells of the delayed groups
2      :func:`node_points`: the points of the basis of each node band in
       (:math:`z`, :math:`\rho`), sized by their light
3      :func:`predictor_cubes`: the points of one node band and the points of
       the predictor, one per cube of side :math:`h_c`
3-4    :func:`predicted_charge`: exact over predicted order :math:`\ge 2`
       charge of every OM against its distance; the OMs left out of the
       measured range are drawn open
4      :func:`time_profiles`: order :math:`\ge 2` bins of a few OMs, node
       bands with folded kernels against every band with its own kernel
=====  ========================================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..axial_source import AxialSource

#: Area, points\ :sup:`2`, of the marker of the point with the most light in
#: :func:`node_points` and :func:`predictor_cubes`; the others scale with
#: their light.
MARKER_AREA = 60.0


def _light(source: AxialSource) -> np.ndarray:
    r"""Light of each point, :math:`\sqrt{4\pi}\, |A_{p,00}(0)|`."""
    return np.sqrt(4 * np.pi) * np.abs(source.channels[:, 0, 0])


def step_delays(delay_ns: np.ndarray, *, prompt_delay_ns: float, cell_ns: float,
                ax: Axes | None = None) -> Figure:
    r"""Step 1: steps per delay :math:`\delta_i` behind the light front, with the prompt limit and the delayed cells.

    Parameters
    ----------
    delay_ns : (N,) array
        :math:`\delta_i = t_i - t_0 - |\mathbf x_i - \mathbf x_0|/c`, ns.
    prompt_delay_ns : float
        Steps up to this delay are prompt, ns.
    cell_ns : float
        Width of a delayed group, ns.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(step_delays(np.array([0.0, 1.0, 45.0]), prompt_delay_ns=20.0, cell_ns=20.0).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    largest = max(float(np.max(delay_ns, initial=0.0)), prompt_delay_ns + cell_ns)
    edges = np.linspace(min(float(np.min(delay_ns, initial=0.0)), 0.0), largest, 101)
    ax.hist(delay_ns, bins=edges, color="C0")
    ax.axvline(prompt_delay_ns, color="C3", label=f"prompt up to {prompt_delay_ns:g} ns")
    for boundary in np.arange(prompt_delay_ns + cell_ns, largest, cell_ns):
        ax.axvline(boundary, color="C3", ls=":", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel(r"delay $\delta_i$ behind the light front, ns")
    ax.set_ylabel("steps")
    ax.set_title("Delay groups")
    ax.legend()
    return figure


def node_points(sources: list[AxialSource], bands: tuple[int, ...], wavelength_nm: np.ndarray, *,
                ax: Axes | None = None) -> Figure:
    r"""Step 2: the points of the basis of every node band, :math:`\rho = |\mathbf t|` against :math:`z`.

    Parameters
    ----------
    sources : list of lighthit.axial_source.AxialSource
        :func:`lighthit.shower.ge2.node_sources`.
    bands : tuple of int
        The node bands (``BandFold.bands``), in the order of ``sources``.
    wavelength_nm : (B,) array
        Wavelengths of all bands, nm.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from types import SimpleNamespace
    >>> source = SimpleNamespace(z_m=np.array([0.0, 1.0]), transverse_m=np.zeros((2, 2)),
    ...                          channels=np.ones((2, 1, 1)))
    >>> len(node_points([source], (0,), np.array([400.0])).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    largest = max(float(_light(item).max(initial=0.0)) for item in sources) or 1.0
    for band, item in zip(bands, sources):
        ax.scatter(item.z_m, np.linalg.norm(item.transverse_m, axis=1),
                   s=MARKER_AREA * _light(item) / largest, alpha=0.5,
                   label=f"band {band}, {wavelength_nm[band]:.0f} nm, {len(item.z_m)} points")
    ax.set_xlabel(r"$z$ along the axis, m")
    ax.set_ylabel(r"$\rho$ from the axis, m")
    ax.set_title("Basis points of the node bands")
    ax.legend()
    return figure


def predictor_cubes(source: AxialSource, collapsed: AxialSource, cell_m: float, *,
                    ax: Axes | None = None) -> Figure:
    r"""Step 3: the points of one node band and the points of the predictor in (:math:`z`, :math:`\rho`).

    The grid lines are the faces of the cubes in :math:`z`.

    Parameters
    ----------
    source : lighthit.axial_source.AxialSource
        One node source.
    collapsed : lighthit.axial_source.AxialSource
        The same after :func:`lighthit.shower.ge2.collapse`.
    cell_m : float
        :math:`h_c`, m.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from types import SimpleNamespace
    >>> source = SimpleNamespace(z_m=np.array([0.0, 1.0, 2.5]), transverse_m=np.zeros((3, 2)),
    ...                          channels=np.ones((3, 1, 1)))
    >>> reduced = SimpleNamespace(z_m=np.array([0.5, 2.5]), transverse_m=np.zeros((2, 2)),
    ...                           channels=np.array([[[2.0]], [[1.0]]]))
    >>> len(predictor_cubes(source, reduced, 2.0).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    largest = float(_light(collapsed).max(initial=0.0)) or 1.0
    ax.scatter(source.z_m, np.linalg.norm(source.transverse_m, axis=1), s=4, color="0.6",
               label=f"basis, {len(source.z_m)} points")
    ax.scatter(collapsed.z_m, np.linalg.norm(collapsed.transverse_m, axis=1),
               s=MARKER_AREA * _light(collapsed) / largest, color="C3",
               label=f"predictor, {len(collapsed.z_m)} points")
    low = np.floor(np.min(source.z_m) / cell_m) * cell_m
    for face in np.arange(low, np.max(source.z_m) + cell_m, cell_m):
        ax.axvline(face, color="0.85", lw=0.8, zorder=0)
    ax.set_xlabel(r"$z$ along the axis, m")
    ax.set_ylabel(r"$\rho$ from the axis, m")
    ax.set_title(f"Predictor: one point per {cell_m:g} m cube")
    ax.legend()
    return figure


def predicted_charge(distance_m: np.ndarray, exact_pe: np.ndarray, predicted_pe: np.ndarray, *,
                     counted: np.ndarray | None = None, ax: Axes | None = None) -> Figure:
    r"""Steps 3-4: exact over predicted order :math:`\ge 2` charge of every OM against its distance.

    Parameters
    ----------
    distance_m : (D,) array
        Distance of each OM from the shower, m.
    exact_pe, predicted_pe : (D,) arrays
        Charge of the basis and of the predictor, pe.
    counted : (D,) bool array, optional
        The OMs of the measured range, drawn filled; the others open. All
        when None.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(predicted_charge(np.array([10.0, 20.0]), np.array([1.0, 0.5]),
    ...                      np.array([1.01, 0.49])).axes)
    1
    """
    figure, ax = new_axes(ax)
    counted = np.ones(len(distance_m), bool) if counted is None else np.asarray(counted, bool)
    ratio = exact_pe / predicted_pe
    ax.plot(distance_m[counted], ratio[counted], "o", color="C0", label="counted OMs")
    if not counted.all():
        ax.plot(distance_m[~counted], ratio[~counted], "o", mfc="none", color="C0",
                label="left out: negative or below 1e-2 of the largest charge")
        ax.legend()
    ax.axhline(1.0, color="0.6", lw=0.8)
    ax.set_xlabel("distance of the OM, m")
    ax.set_ylabel("exact / predicted")
    ax.set_title(r"Order $\geq 2$ charge: basis over predictor")
    return figure


def time_profiles(edges_ns: np.ndarray, profiles: dict[str, tuple[np.ndarray, np.ndarray]], *,
                  ax: Axes | None = None) -> Figure:
    r"""Step 4: order :math:`\ge 2` bins of a few OMs, folded node bands (lines) and every band (dots).

    Parameters
    ----------
    edges_ns : (B + 1,) array
        Bin edges after the readout origin, ns.
    profiles : dict of label to two (B,) arrays
        Per OM the bins of the route (node bands, folded kernels) and of the
        reference (every band with its own kernel), pe.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> edges = np.arange(0.0, 11.0, 2.0)
    >>> bins = np.exp(-edges[:-1] / 4.0)
    >>> len(time_profiles(edges, {"OM 1": (bins, 1.01 * bins)}).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.5))
    centre = 0.5 * (edges_ns[1:] + edges_ns[:-1])
    width = np.diff(edges_ns)
    for number, (label, (route, reference)) in enumerate(profiles.items()):
        colour = f"C{number}"
        ax.step(edges_ns[:-1], route / width, where="post", color=colour, label=label)
        ax.plot(centre, reference / width, "o", color=colour, ms=3, mfc="white", zorder=3)
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel("time after the readout origin, ns")
    ax.set_ylabel("pe/ns")
    ax.set_title(r"Order $\geq 2$: node bands (lines), every band (dots)")
    ax.legend()
    return figure
