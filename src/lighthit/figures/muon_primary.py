r"""Figures of order 1 of the primary muon: polyline, order 1 per piece, atlas, bound.

One function per step of the order-1 route of the primary (``docs/muon-primary.md``):

==========================  ==================================================
step                        figure
==========================  ==================================================
polyline                    :func:`polyline_over_track`: the steps and the
                            pieces of :mod:`lighthit.muon.primary_polyline`,
                            off the straight line in mm
chord errors                :func:`piece_errors`: the four errors of every
                            piece over their tolerances
order 1 of a piece          :func:`order1_per_piece`: order 1 of every piece
                            at every OM next to that of its steps
                            (:mod:`lighthit.muon.muon_integral`)
atlas                       :func:`atlas_charge_slices` and
                            :func:`atlas_time_slices`: the rows of
                            :mod:`lighthit.muon.track_first_atlas` at one look
bound                       :func:`bound_against_charge`: the bound of
                            :mod:`lighthit.muon.track_first_bounds` against
                            order 1
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..muon.primary_polyline import PrimaryPolylineConfig, PrimaryPolylineFit
from ..muon.track_first_atlas import TrackFirstQueries, acceptance_features
from ..sources import SpectralLightElements
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

__all__ = ["polyline_over_track", "piece_errors", "order1_per_piece", "atlas_charge_slices",
           "atlas_time_slices", "bound_against_charge"]


def polyline_over_track(steps: SpectralLightElements, fit: PrimaryPolylineFit, *,
                        ax: Axes | None = None) -> Figure:
    r"""Polyline: the steps and the pieces, off the line from the first to the last point.

    With :math:`\hat e_z` from the start of the first step to the end of the
    last, the starts and ends of the steps and the ends of the pieces are
    drawn as their two offsets :math:`(x_\perp, y_\perp)` from that line, in
    mm, against the coordinate :math:`z` along it, m. A straight piece is a
    straight line in both panels of offsets.

    Parameters
    ----------
    steps : lighthit.sources.SpectralLightElements
        The steps of the primary, in time order.
    fit : lighthit.muon.primary_polyline.PrimaryPolylineFit
        Their pieces.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.primary_polyline import example_track, fit_primary_polyline
    >>> steps = example_track()
    >>> len(polyline_over_track(steps, fit_primary_polyline(steps)).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    step_ends = steps.start_m + steps.length_m[:, None] * steps.direction
    points = np.vstack((steps.start_m, step_ends[-1:]))
    pieces = fit.elements
    corners = np.vstack((pieces.start_m, pieces.start_m[-1:] + pieces.length_m[-1] * pieces.direction[-1:]))
    # frame of the line from the first to the last point
    origin = points[0]
    axis = (points[-1] - origin) / np.linalg.norm(points[-1] - origin)
    first = np.cross(axis, [1., 0., 0.] if abs(axis[0]) < 0.9 else [0., 1., 0.])
    first /= np.linalg.norm(first)
    second = np.cross(axis, first)
    for name, direction, colour in [(r"$x_\perp$", first, "tab:blue"), (r"$y_\perp$", second, "tab:orange")]:
        ax.plot((points - origin) @ axis, 1e3 * (points - origin) @ direction, ".", ms=1.5, color=colour,
                label=f"steps, {name}")
        ax.plot((corners - origin) @ axis, 1e3 * (corners - origin) @ direction, "-o", ms=4, lw=1,
                color=colour, mfc="none", label=f"pieces, {name}")
    ax.set_xlabel(r"$z$ along the line, m")
    ax.set_ylabel("offset from the line, mm")
    ax.legend(loc="best", fontsize="small")
    ax.set_title(f"{len(steps)} steps, {len(pieces)} pieces")
    return figure


def piece_errors(fit: PrimaryPolylineFit, config: PrimaryPolylineConfig, *, ax: Axes | None = None) -> Figure:
    r"""Chord errors: the four errors of every piece over their tolerances.

    :math:`\delta_x / \delta_x^{max}`, :math:`\delta_t / \delta_t^{max}`,
    :math:`\delta_u / \delta_u^{max}` and :math:`\delta_\beta / \delta_\beta^{max}`.

    The four ratios at most 1 are necessary for a piece; step 4 of
    :mod:`lighthit.muon.primary_polyline` (:func:`~lighthit.muon.primary_polyline.chord_accepted`)
    also bounds its length, the spread of the light per metre and the
    consistency of :math:`c_2` with :math:`\beta`, and refuses a chord
    whose steps lie on both sides of the threshold of a wavelength node.
    A single step is a piece with all errors 0.

    Parameters
    ----------
    fit : lighthit.muon.primary_polyline.PrimaryPolylineFit
        The pieces.
    config : lighthit.muon.primary_polyline.PrimaryPolylineConfig
        Their tolerances.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.primary_polyline import example_track, fit_primary_polyline
    >>> fit = fit_primary_polyline(example_track())
    >>> len(piece_errors(fit, PrimaryPolylineConfig()).axes)
    1
    """
    figure, ax = new_axes(ax)
    limits = {"position_m": (config.position_tolerance_m, r"$\delta_x$"),
              "time_ns": (config.time_tolerance_ns, r"$\delta_t$"),
              "direction_rms_rad": (config.direction_rms_tolerance_rad, r"$\delta_u$"),
              "beta_range": (config.beta_tolerance, r"$\delta_\beta$")}
    pieces = np.arange(len(fit.errors))
    width = 0.8 / len(limits)
    for k, (name, (tolerance, label)) in enumerate(limits.items()):
        ratio = np.array([getattr(error, name) for error in fit.errors]) / tolerance
        ax.bar(pieces + (k - 1.5) * width, ratio, width=width, label=label)
    ax.axhline(1.0, color="k", lw=0.8)
    ax.set_xlabel("piece")
    ax.set_ylabel("error / tolerance")
    ax.set_xticks(pieces)
    ax.legend(loc="best", fontsize="small")
    ax.set_title("Errors of the chords")
    return figure


def order1_per_piece(piece_charge_pe: np.ndarray, step_charge_pe: np.ndarray, *,
                     ax: Axes | None = None) -> Figure:
    r"""Order 1 of a piece: the charge of every piece at every OM, and that of the steps it replaces.

    Parameters
    ----------
    piece_charge_pe : (P, J) array
        Order 1 of piece :math:`p` at OM :math:`j`, pe
        (:func:`lighthit.muon.muon_integral.order1_integrals` of one piece).
    step_charge_pe : (P, J) array
        Order 1 of the steps of piece :math:`p`, pe.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(order1_per_piece(np.ones((2, 3)), np.ones((2, 3))).axes)
    1
    """
    figure, ax = new_axes(ax, size=(7.0, 4.0))
    oms = np.arange(piece_charge_pe.shape[1])
    for p, (piece, steps) in enumerate(zip(piece_charge_pe, step_charge_pe)):
        line, = ax.plot(oms, piece, "o", ms=5, mfc="none", label=f"piece {p}")
        ax.plot(oms, steps, "x", ms=4, color=line.get_color())
    ax.set_yscale("log")
    ax.set_xlabel("OM")
    ax.set_ylabel(r"order 1 $q_1$, pe")
    ax.legend(loc="best", fontsize="small", title="o piece, x its steps")
    ax.set_title("Order 1 per piece")
    return figure


def atlas_charge_slices(atlas: TrackFirstQueries, look: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Atlas: the charge per unit :math:`x = u/\rho` of every radius node at one look.

    .. math::
        \frac{dq_j}{dx} = \frac{\sum_m f_m(\hat n)\,[Q^m_L(r_j, x_{k+1}) - Q^m_L(r_j, x_k)]}{x_{k+1} - x_k},

    in pe at one photon-nm of :math:`c_0` per metre, against the centre of
    the cell :math:`k`.

    Parameters
    ----------
    atlas : TrackFirstAtlas or TrackFirstAtlasStore
        The atlas.
    look : (3,) array
        Unit look :math:`\hat n` of the OM in the frame of the track.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.track_first_atlas import example_atlas
    >>> len(atlas_charge_slices(example_atlas(), np.array([0.0, 0.0, 1.0])).axes)
    1
    """
    figure, ax = new_axes(ax)
    features = acceptance_features(np.asarray(look, float), atlas.powers)
    centres = 0.5 * (atlas.x_edges[1:] + atlas.x_edges[:-1])
    for j, radius in enumerate(atlas.radii_m):
        per_cell = np.diff(atlas.charge_left[j] @ features) / np.diff(atlas.x_edges)
        ax.step(centres, per_cell, where="mid", label=fr"$r_j$ = {radius:g} m")
    ax.set_yscale("log")
    ax.set_xlabel(r"$x = u/\rho$")
    ax.set_ylabel(r"$dq/dx$, pe")
    ax.legend(loc="best", fontsize="small")
    ax.set_title("Atlas rows: charge along the track")
    return figure


def atlas_time_slices(atlas: TrackFirstQueries, look: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Atlas: the time profile of the whole row of every radius node at one look.

    .. math::
        \frac{dq_j}{dy} = \frac{\sum_m f_m(\hat n)\,[C^m_L(r_j, x_{end}, y_{i+1})
                                 - C^m_L(r_j, x_{end}, y_i)]}{y_{i+1} - y_i},

    against :math:`y = \tau/\rho` (time edges :math:`y_i`), ns/m.

    Parameters
    ----------
    atlas : TrackFirstAtlas
        An atlas in memory (a store reads its time rows on first use).
    look : (3,) array
        Unit look :math:`\hat n`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.muon.track_first_atlas import example_atlas
    >>> len(atlas_time_slices(example_atlas(), np.array([0.0, 0.0, 1.0])).axes)
    1
    """
    figure, ax = new_axes(ax)
    features = acceptance_features(np.asarray(look, float), atlas.powers)
    y = atlas.time_over_rho_edges
    for j, radius in enumerate(atlas.radii_m):
        density = np.diff(atlas.cdf_left[j][-1] @ features) / np.diff(y)
        ax.stairs(np.maximum(density, 0.0), y, label=fr"$r_j$ = {radius:g} m")
    ax.set_yscale("log")
    ax.set_xlabel(r"$y = \tau/\rho$, ns/m")
    ax.set_ylabel(r"$dq/dy$, pe m/ns")
    ax.legend(loc="best", fontsize="small")
    ax.set_title("Atlas rows: time profile")
    return figure


def bound_against_charge(charge_pe: np.ndarray, bound_pe: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Bound: the bound of order 1 of every OM against its order 1.

    Every point lies on or above the line :math:`B = q_1` when the bound
    holds.

    Parameters
    ----------
    charge_pe : (J,) array
        Order 1 :math:`q_1` of every OM, pe.
    bound_pe : (J,) array
        Its bound :math:`B`, the sum over the pieces of
        :func:`lighthit.muon.track_first_bounds.combined_first_scattering_segment_bounds`, pe.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(bound_against_charge(np.array([1.0, 2.0]), np.array([3.0, 4.0])).axes)
    1
    """
    figure, ax = new_axes(ax)
    ax.loglog(charge_pe, bound_pe, "o", ms=4)
    low = min(charge_pe.min(), bound_pe.min())
    high = max(charge_pe.max(), bound_pe.max())
    ax.plot([low, high], [low, high], "k-", lw=0.8, label=r"$B = q_1$")
    ax.set_xlabel(r"order 1 $q_1$, pe")
    ax.set_ylabel(r"bound $B$, pe")
    ax.legend(loc="best", fontsize="small")
    ax.set_title(f"Bound against order 1, min B/q1 = {np.min(bound_pe / charge_pe):.3g}")
    return figure
