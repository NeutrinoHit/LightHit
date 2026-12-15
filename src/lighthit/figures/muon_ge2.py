r"""Figures of the primary muon: the atlas of order :math:`\ge 2`, its :math:`\beta < 1` modes, and the time response between :math:`\beta` anchors.

Why
---
The charge of a straight piece of the muon track is read from tables rather
than integrated: an atlas of rows at fixed impact distances :math:`\rho_r`
for :math:`\beta = 1` (order :math:`\ge 2`), two modes in :math:`\delta` for
:math:`\beta < 1`, and, for the order-1 time response, atlases at
:math:`\beta` anchors with a line in :math:`s` between them. Each figure
checks one such table against a direct integral of the exact cone, or shows
what the table stores (``docs/muon-ge2.md``).

Notation
--------
=====================  ==============================  =============================================================
symbol                 code                            meaning
=====================  ==============================  =============================================================
:math:`u`              ``edges_m``                     position along the track of
                                                       the OM minus the emitter, m
:math:`\rho_r`         ``impact_m`` (manifest)         impact distance of row
                                                       :math:`r`, m
:math:`N_r`            ``normalization`` (manifest)    normalisation of row
                                                       :math:`r`
:math:`\hat n`         ``look``                        unit look of the OM
:math:`f_m`            ``look_weights``                look polynomials
                                                       (:func:`~lighthit.muon.track_ge2_primitive.look_polynomials`)
:math:`\tilde\Pi^m_k`  ``row.prefix``                  cumulative primitive of
                                                       mode :math:`m` at edge
                                                       :math:`u_k`
:math:`c_0'`           --                              source unit of the atlas
                                                       (``docs/muon-ge2.md``)
:math:`\delta`         ``1 / beta - 1``                slowness of the modes
                                                       (:mod:`lighthit.muon.ge2_charge_beta_atlas`)
:math:`s`              ``1 / beta**2 - 1``             abscissa of the line
                                                       between anchors
                                                       (:mod:`lighthit.muon.first_time_beta`)
:math:`w`              --                              weight of the upper anchor,
                                                       :math:`(s - s_k)/(s_{k+1} - s_k)`
=====================  ==============================  =============================================================

Method
------
One function per step:

==========================  ==================================================
step                        figure
==========================  ==================================================
1. rows of the atlas        :func:`atlas_rows`: the charge per unit
                            :math:`u/\rho` of every row of
                            :mod:`lighthit.muon.track_ge2_atlas` at one look
2. interpolation in radius  :func:`atlas_against_direct`: the atlas between
                            its nodes against direct primitives
3. beta modes               :func:`beta_modes_against_direct`: the charge of
                            :mod:`lighthit.muon.ge2_charge_beta_atlas` against
                            direct primitives of the exact cone
4. time between anchors     :func:`time_between_anchors`: the order-1 bins of
                            :mod:`lighthit.muon.first_time_beta` between two
                            anchors (order 1, not :math:`\ge 2`; it is drawn
                            here because it belongs to the same
                            :math:`\beta < 1` page of the documentation)
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..muon.track_ge2_atlas import DiskTrackGe2Atlas
from ..muon.track_ge2_primitive import SegmentPrimitive, look_polynomials
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["atlas_rows", "atlas_against_direct", "beta_modes_against_direct", "time_between_anchors"]

#: More rows than this make the legend cover the curves, so it is not drawn.
MAX_ROWS_IN_LEGEND = 12

#: Largest distance of the largest ``beta`` from 1 for which it stands for :math:`q(1)`.
BETA_ONE_TOLERANCE = 1e-12


def charge_per_unit_u(row: SegmentPrimitive, manifest_row: dict, look_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Centres :math:`u/\rho_r` and charge per unit :math:`u/\rho_r` of one row of the atlas.

    .. math::
        \frac{dq_r}{d(u/\rho_r)} = \rho_r N_r \sum_m f_m(\hat n)\,
            \frac{\tilde\Pi^m_{k+1} - \tilde\Pi^m_k}{u_{k+1} - u_k}

    Parameters
    ----------
    row : SegmentPrimitive
        Edges :math:`u_k` (``edges_m``) and :math:`\tilde\Pi^m_k` (``prefix``).
    manifest_row : dict
        Record of the row: ``impact_m`` (:math:`\rho_r`) and ``normalization`` (:math:`N_r`).
    look_weights : (M,) array
        :math:`f_m(\hat n)`.

    Returns
    -------
    centres : (K,) array
        Panel centres over :math:`\rho_r`.
    charge : (K,) array
        :math:`dq_r/d(u/\rho_r)`.

    Example
    -------
    One panel of length 2 m at :math:`\rho_r = 4` m, with a single mode whose
    primitive grows by 6 over it and :math:`N_r = 0.5`: the density is
    :math:`6/2 \cdot 0.5 = 1.5` per m, so :math:`1.5 \cdot 4 = 6` per unit :math:`u/\rho_r`.

    >>> from types import SimpleNamespace
    >>> row = SimpleNamespace(edges_m=np.array([0.0, 2.0]), prefix=np.array([[0.0], [6.0]]))
    >>> centres, charge = charge_per_unit_u(row, {"impact_m": 4.0, "normalization": 0.5}, np.array([1.0]))
    >>> float(centres[0]), float(charge[0])
    (0.25, 6.0)
    """
    rho_r_m = manifest_row["impact_m"]
    n_r = manifest_row["normalization"]
    edges_m = row.edges_m
    centres_over_rho = 0.5 * (edges_m[1:] + edges_m[:-1]) / rho_r_m
    prefix_on_look = row.prefix @ look_weights
    per_metre = np.diff(prefix_on_look) / np.diff(edges_m) * n_r
    return centres_over_rho, per_metre * rho_r_m


def atlas_rows(atlas: DiskTrackGe2Atlas, look: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Rows of the atlas: the charge per unit :math:`u/\rho_r` of every row at one look.

    .. math::
        \frac{dq_r}{d(u/\rho_r)} = \rho_r N_r \sum_m f_m(\hat n)\,
            \frac{\tilde\Pi^m_{k+1} - \tilde\Pi^m_k}{u_{k+1} - u_k},

    from the charge rows, pe per unit :math:`c_0'`, against the panel
    centre over :math:`\rho_r`. Rows that look alike in :math:`u/\rho` are
    why the atlas scales :math:`u` by :math:`\rho_r/\rho`. The symbols
    :math:`u`, :math:`\rho_r`, :math:`N_r`, :math:`f_m`, :math:`\tilde\Pi^m_k`
    and :math:`c_0'` are defined in the module docstring; one row is computed
    by :func:`charge_per_unit_u`.

    Parameters
    ----------
    atlas : DiskTrackGe2Atlas
        Order :math:`\ge 2` atlas of the primary muon on disk, whose charge rows are drawn.
    look : (3,) array
        Unit look :math:`\hat n`.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> import tempfile
    >>> from lighthit.muon.track_ge2_atlas import write_example_atlas
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     figure = atlas_rows(DiskTrackGe2Atlas(write_example_atlas(directory)), np.array([0.0, 0.0, 1.0]))
    >>> len(figure.axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    look_weights = look_polynomials(np.asarray(look, float))
    for row, manifest_row in zip(atlas.charge_rows, atlas.manifest['rows']):
        centres_over_rho, charge = charge_per_unit_u(row, manifest_row, look_weights)
        ax.plot(centres_over_rho, charge, lw=1, label=fr"$\rho_r$ = {manifest_row['impact_m']:.3g} m")
    ax.set_yscale("log")
    ax.set_xlabel(r"$u/\rho_r$ (OM minus emitter)")
    ax.set_ylabel(r"$dq/d(u/\rho_r)$, pe per unit $c_0'$")
    if len(atlas.charge_rows) <= MAX_ROWS_IN_LEGEND:
        ax.legend(loc="best", fontsize="small")
    ax.set_title("Atlas rows: charge along the track")
    return figure


def atlas_against_direct(rho_m: np.ndarray, atlas_charge: np.ndarray, direct_charge: np.ndarray,
                         nodes_m: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Interpolation in radius: the relative difference of the atlas and the direct primitive of one piece.

    .. math::
        100\,\Big(\frac{q_\text{atlas}(\rho)}{q_\text{direct}(\rho)} - 1\Big)\ \%,

    at the distances :math:`\rho` of the checks; between the nodes
    :math:`\rho_r` the atlas interpolates in radius, at a node it reproduces
    its row, so the error is largest half way between nodes.

    Parameters
    ----------
    rho_m : (P,) array
        Distances :math:`\rho` of the checks, m.
    atlas_charge, direct_charge : (P,) arrays
        Charge of the same piece from the atlas and from a direct primitive.
    nodes_m : (R,) array
        :math:`\rho_r`, drawn as vertical lines.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The atlas is 0.5 % above the direct value at :math:`\rho = 2` m
    (:math:`2.01/2 - 1 = 0.005`) and equal to it at :math:`\rho = 1` m:

    >>> figure = atlas_against_direct(np.array([1.0, 2.0]), np.array([1.0, 2.01]), np.array([1.0, 2.0]),
    ...                               np.array([1.0, 3.0]))
    >>> [round(float(y), 6) for y in figure.axes[0].lines[-2].get_ydata()]
    [0.0, 0.5]
    """
    figure, ax = new_axes(ax)
    error = np.asarray(atlas_charge) / np.asarray(direct_charge) - 1
    for node in nodes_m:
        ax.axvline(node, color="0.8", lw=0.8)
    ax.plot(rho_m, 100 * error, "o-", ms=4)
    ax.axhline(0.0, color="k", lw=0.8)
    ax.set_xlabel(r"$\rho$, m (grey: nodes $\rho_r$)")
    ax.set_ylabel("atlas / direct - 1, %")
    ax.set_title("Interpolation in radius")
    return figure


def beta_modes_against_direct(beta: np.ndarray, modes_charge: np.ndarray, direct_charge: np.ndarray, *,
                              beta_min: float, ax: Axes | None = None) -> Figure:
    r"""Beta modes: :math:`q(\beta)/q(1)` from the two modes and from the exact cone.

    The modes give the charge of a piece with :math:`\beta < 1` as a series in
    :math:`\delta = 1/\beta - 1`,
    :math:`q = q^{(0)} + \delta q^{(1)} + \delta^2 q^{(2)}`, where
    :math:`q^{(0)}` is the :math:`\beta = 1` atlas charge
    (:mod:`lighthit.muon.ge2_charge_beta_atlas`). Below :math:`\beta_{min}`
    the modes are refused (NaN) and only the direct curve is drawn. Both
    curves are divided by the direct charge at the largest :math:`\beta`,
    which is :math:`q(1)` because that :math:`\beta` is 1.

    Parameters
    direct_charge : (B,) array
        Direct primitive of the cone of :math:`\beta`.
    beta_min : float
        :math:`\beta_{min}` of the modes, drawn as a vertical line.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        If the largest ``beta`` is not 1: the ratio would not be :math:`q(\beta)/q(1)`.

    Example
    -------
    The direct curve is normalised to 1 at :math:`\beta = 1`; the modes agree
    with it at :math:`\beta = 0.99` and are absent (NaN) at 0.98:

    >>> beta = np.array([0.98, 0.99, 1.0])
    >>> figure = beta_modes_against_direct(beta, np.array([np.nan, 0.9, 1.0]), np.array([0.8, 0.9, 1.0]),
    ...                                    beta_min=0.99)
    >>> [float(y) for y in figure.axes[0].lines[0].get_ydata()]
    [0.8, 0.9, 1.0]
    """
    if abs(float(np.max(beta)) - 1.0) > BETA_ONE_TOLERANCE:
        raise ValueError(f"beta must include 1 to normalise by q(1), largest is {float(np.max(beta))!r}")
    figure, ax = new_axes(ax)
    reference = direct_charge[np.argmax(beta)]
    ax.plot(beta, direct_charge / reference, "k-", lw=1, label="direct, exact cone")
    ax.plot(beta, modes_charge / reference, "o", ms=5, mfc="none", label="modes in $\\delta$")
    ax.axvline(beta_min, color="0.6", ls="--", lw=0.8, label=r"$\beta_{min}$")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$q(\beta)/q(1)$")
    ax.legend(loc="best", fontsize="small")
    ax.set_title("Beta modes against direct")
    return figure


def time_between_anchors(edges_ns: np.ndarray, anchor_bins: list, between_bins: np.ndarray, *,
                         anchor_beta: list, beta: float, direct_bins: np.ndarray | None = None,
                         ax: Axes | None = None) -> Figure:
    r"""Time between anchors: the bins of the two anchors, of a :math:`\beta` between them and of direct order 1.

    The bins between the anchors lie on a line in :math:`s = 1/\beta^2 - 1`
    (:mod:`lighthit.muon.first_time_beta`), with
    :math:`w = (s - s_k)/(s_{k+1} - s_k)`. Every bin is divided by its width,
    so the curves are rates in pe/ns.

    Parameters
    ----------
    edges_ns : (T + 1,) array
        Time edges, ns.
    anchor_bins : list of two (T,) arrays
        Bins of the two anchors :math:`\beta_k`, :math:`\beta_{k+1}`, pe.
    between_bins : (T,) array
        :math:`(1 - w)\,\text{bins}_k + w\,\text{bins}_{k+1}`, pe.
    anchor_beta : list of two floats
        :math:`\beta_k`, :math:`\beta_{k+1}`.
    beta : float
        :math:`\beta` between them.
    direct_bins : (T,) array, optional
        Direct order 1 of the piece of :math:`\beta`, pe.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    Bins of 1 pe and 2 pe in bins 2 ns wide are 0.5 and 1 pe/ns:

    >>> edges = np.array([0.0, 2.0, 4.0])
    >>> figure = time_between_anchors(edges, [np.ones(2), 2 * np.ones(2)], 1.5 * np.ones(2),
    ...                               anchor_beta=[0.999, 1.0], beta=0.9995)
    >>> [float(y) for y in figure.axes[0].patches[1].get_data().values]
    [1.0, 1.0]
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    widths = np.diff(edges_ns)
    for bins, anchor in zip(anchor_bins, anchor_beta):
        ax.stairs(np.asarray(bins) / widths, edges_ns, lw=1, label=fr"anchor $\beta$ = {anchor:g}")
    ax.stairs(np.asarray(between_bins) / widths, edges_ns, lw=1.5, ls="--", color="k",
              label=fr"$\beta$ = {beta:g}, line in $s$")
    if direct_bins is not None:
        ax.plot(0.5 * (edges_ns[1:] + edges_ns[:-1]), np.asarray(direct_bins) / widths, "o", ms=3, mfc="none",
                color="k", label=fr"$\beta$ = {beta:g}, direct")
    ax.set_xlabel("time, ns")
    ax.set_ylabel("pe/ns")
    ax.legend(loc="best", fontsize="small")
    ax.set_title("Time response between anchors")
    return figure
