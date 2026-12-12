r"""Figures of order :math:`\ge 2` of the primary muon and of its :math:`\beta < 1` corrections.

One function per step (``docs/muon-ge2.md``):

==========================  ==================================================
step                        figure
==========================  ==================================================
rows of the atlas           :func:`atlas_rows`: the charge per unit
                            :math:`u/\rho` of every row of
                            :mod:`lighthit.muon.track_ge2_atlas` at one look
interpolation in radius     :func:`atlas_against_direct`: the atlas between
                            its nodes against direct primitives
beta modes                  :func:`beta_modes_against_direct`: the charge of
                            :mod:`lighthit.muon.ge2_charge_beta_atlas` against
                            direct primitives of the exact cone
time between anchors        :func:`time_between_anchors`: the bins of
                            :mod:`lighthit.muon.first_time_beta` between two
                            anchors
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..muon.track_ge2_atlas import DiskTrackGe2Atlas
from ..muon.track_ge2_primitive import look_polynomials
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["atlas_rows", "atlas_against_direct", "beta_modes_against_direct", "time_between_anchors"]


def atlas_rows(atlas: DiskTrackGe2Atlas, look: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Rows of the atlas: the charge per unit :math:`u/\rho_r` of every row at one look.

    .. math::
        \frac{dq_r}{d(u/\rho_r)} = \rho_r N_r \sum_m f_m(\hat n)\,
            \frac{\tilde\Pi^m_{k+1} - \tilde\Pi^m_k}{u_{k+1} - u_k},

    from the charge rows, pe per unit :math:`c_0'`, against the panel
    centre over :math:`\rho_r`. Rows that look alike in :math:`u/\rho` are
    why the atlas scales :math:`u` by :math:`\rho_r/\rho`.

    Parameters
    ----------
    atlas : DiskTrackGe2Atlas
    look : (3,) array
        Unit look :math:`\hat n`.
    ax : matplotlib axes, optional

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
    angular = look_polynomials(np.asarray(look, float))
    for row, item in zip(atlas.charge_rows, atlas.manifest['rows']):
        radius = item['impact_m']
        centres = 0.5 * (row.edges_m[1:] + row.edges_m[:-1])
        per_metre = np.diff(row.prefix @ angular) / np.diff(row.edges_m) * item['normalization']
        ax.plot(centres / radius, per_metre * radius, lw=1, label=fr"$\rho_r$ = {radius:.3g} m")
    ax.set_yscale("log")
    ax.set_xlabel(r"$u/\rho_r$ (OM minus emitter)")
    ax.set_ylabel(r"$dq/d(u/\rho_r)$, pe per unit $c_0'$")
    if len(atlas.charge_rows) <= 12:
        ax.legend(loc="best", fontsize="small")
    ax.set_title("Atlas rows: charge along the track")
    return figure


def atlas_against_direct(rho_m: np.ndarray, atlas_charge: np.ndarray, direct_charge: np.ndarray,
                         nodes_m: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Interpolation in radius: the relative difference of the atlas and the direct primitive of one piece.

    Parameters
    ----------
    rho_m : (P,) array
        Distances :math:`\rho` of the checks, m.
    atlas_charge, direct_charge : (P,) arrays
        Charge of the same piece from the atlas and from a direct primitive.
    nodes_m : (R,) array
        :math:`\rho_r`, drawn as vertical lines.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(atlas_against_direct(np.array([1.0, 2.0]), np.array([1.0, 2.01]), np.array([1.0, 2.0]),
    ...                          np.array([1.0, 3.0])).axes)
    1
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

    Parameters
    ----------
    beta : (B,) array
        :math:`\beta` of the checks; those below ``beta_min`` only for the direct curve.
    modes_charge : (B,) array
        :math:`q^{(0)} + \delta q^{(1)} + \delta^2 q^{(2)}`, NaN where refused.
    direct_charge : (B,) array
        Direct primitive of the cone of :math:`\beta`.
    beta_min : float
        :math:`\beta_{min}` of the modes, drawn as a vertical line.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> beta = np.array([0.98, 0.99, 1.0])
    >>> len(beta_modes_against_direct(beta, np.array([np.nan, 0.9, 1.0]), np.array([0.8, 0.9, 1.0]),
    ...                               beta_min=0.99).axes)
    1
    """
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

    Parameters
    ----------
    edges_ns : (T + 1,) array
        Time edges, ns.
    anchor_bins : list of two (T,) arrays
        Bins of the anchors, pe.
    between_bins : (T,) array
        :math:`(1 - w)\,\text{bins}_k + w\,\text{bins}_{k+1}`, pe.
    anchor_beta : list of two floats
        :math:`\beta_k`, :math:`\beta_{k+1}`.
    beta : float
        :math:`\beta` between them.
    direct_bins : (T,) array, optional
        Direct order 1 of the piece of :math:`\beta`, pe.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> edges = np.array([0.0, 1.0, 2.0])
    >>> len(time_between_anchors(edges, [np.ones(2), 2 * np.ones(2)], 1.5 * np.ones(2), anchor_beta=[0.999, 1.0],
    ...                          beta=0.9995).axes)
    1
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
