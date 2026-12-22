r"""Figures of the primary-muon transport: :mod:`lighthit.muon.universal_primary`, :mod:`lighthit.muon.first_charge_only`, :mod:`lighthit.muon.cone_line`, :mod:`lighthit.muon.filon_ge2` and :mod:`lighthit.near_field`.

The method is in ``docs/muon-primary-transport.md``.

Why
---
The primary muon is a polyline of straight pieces. At one OM the order-1
charge of a piece, at impact :math:`\rho` and of length :math:`L`, is read
from the :math:`\beta = 1` atlas, from the :math:`\beta` mode, or integrated
directly, depending on :math:`\rho` and on the part of the piece that each
table covers. The part of a piece behind the OM, which oscillates in the
phase :math:`e^{i\omega\tau}`, needs an explicit Filon integral whose
accuracy must be shown. Order :math:`\ge 2` of the light that starts inside
the radial minimum of the RTE table is computed separately. The figures show
each of these choices.

Notation
--------
===================  ==================  ====  ===============================
symbol               code                unit  meaning
===================  ==================  ====  ===============================
:math:`\rho`         ``rho_m``,          m     impact of the track at the OM
                     ``impacts_m``
:math:`L_\text{atlas}`, ``atlas_m``,      m     length of a piece covered by
:math:`L_\text{mode}`,  ``mode_m``,                the :math:`\beta = 1` atlas,
:math:`L_\text{direct}` ``direct_m``               by the :math:`\beta` mode, and
                                                left to the direct integral
:math:`Q`            ``charge_pe``       pe    charge
:math:`n`            ``node_counts``     --    Gauss nodes on one Filon panel
:math:`r_\text{min}` ``table_radial_minimum_m``  m  smallest distance of the RTE
                                                table
===================  ==================  ====  ===============================

Method
------
1. Draw impact and lengths accepted by each order-1 representation.
2. Compare direct stationary charge with the integrated time response.
3. Draw where along the track the nodes of the cone line collect the light,
   and the line against the rays through the glass tables.
4. Draw the error of the Filon phase integral on a known amplitude.
5. Show the near part of order >=2 on each OM.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from ..muon.cone_line import ConeNodes
    from ..muon.first_charge_only import StationaryCharge
    from ..muon.universal_primary import FirstCoverage, PieceFrame
    from ..near_field import NearFieldGe2

#: Colours of the representations, the same in every figure of the module.
COLORS = {"atlas": "#21618c", "mode": "#239b83", "direct": "#e99542", "reference": "#242936"}


def piece_coverage(frame: PieceFrame, coverage: FirstCoverage, *, ax: Axes | None = None) -> Figure:
    r"""Show the available order-1 integrals along the primary (step 1).

    The bar of a piece is stacked from :math:`L_\text{atlas}`,
    :math:`L_\text{mode}` and :math:`L_\text{direct}`; its height is the
    length :math:`L` of the piece (the direct length is the remainder
    :math:`L - L_\text{atlas} - L_\text{mode}`), and the line is the impact :math:`\rho` of the piece
    at the OM.

    Parameters
    ----------
    frame : PieceFrame
        Axial distance ``z_m``, radial displacement ``radial_m`` and impact ``rho_m``
        of one OM for each piece, m, shape (N,); ``rho_m`` is drawn.
    coverage : FirstCoverage
        ``atlas_m``, ``mode_m``, ``direct_m``: length of each piece covered by
        the :math:`\beta = 1` atlas, by the :math:`\beta` mode and left to
        the direct integral, m, shape (N,); their sum is the length :math:`L` of the piece.
    ax : Axes, optional
        Target axes; a new figure is made when ``None``.

    Returns
    -------
    Figure
        Stacked lengths with the OM impact overlaid, both in m.

    Example
    -------
    One piece at impact 1 m, covered by 1 m of atlas, 2 m of mode and 3 m of
    direct integral, is a bar of height 1 + 2 + 3 = 6 m:

    >>> from lighthit.muon.universal_primary import FirstCoverage, PieceFrame
    >>> one = np.ones(1)
    >>> frame = PieceFrame(z_m=one, radial_m=one, rho_m=one)
    >>> coverage = FirstCoverage(atlas_m=one, mode_m=2 * one, direct_m=3 * one)
    >>> figure = piece_coverage(frame, coverage)
    >>> float(figure.axes[0].patches[-1].get_y() + figure.axes[0].patches[-1].get_height())
    6.0
    """
    figure, ax = new_axes(ax)
    pieces = np.arange(len(frame.rho_m))
    bottom = np.zeros_like(pieces, float)
    for lengths, label, color in ((coverage.atlas_m, "Atlas", COLORS["atlas"]),
                                  (coverage.mode_m, r"$\beta$ mode", COLORS["mode"]),
                                  (coverage.direct_m, "Direct", COLORS["direct"])):
        ax.bar(pieces, lengths, bottom=bottom, label=label, color=color)
        bottom += lengths
    ax.plot(pieces, frame.rho_m, "o-", color=COLORS["reference"], label=r"Impact $\rho$")
    ax.set(xlabel="Piece along the muon", ylabel="Length or impact (m)", title="Order 1 at one OM")
    ax.legend(ncols=2)
    return figure


def stationary_charge(charge: StationaryCharge, timed_pe: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Compare two integrations over all arrival times (step 2).

    The order-1 charge of the explicit segments is :math:`Q = \int q(t)\,dt`.
    The stationary integral of :mod:`lighthit.muon.first_charge_only` computes
    it directly; the time response integrated over :math:`t` (its
    :math:`\omega = 0` value) must give the same :math:`Q` on every OM.

    Parameters
    ----------
    charge : StationaryCharge
        Explicit order-1 charge ``charge_pe`` of each OM, pe, shape (N,).
    timed_pe : (N,) array
        The same charge from the time response integrated over all times, pe.
    ax : Axes, optional
        Target axes; a new figure is made when ``None``.

    Returns
    -------
    Figure
        Order-1 charge on each OM, in input order.

    Example
    -------
    Two OMs with a stationary charge of 1 pe each; the time integral is
    drawn as one marker per OM at the same height:

    >>> from lighthit.muon.first_charge_only import StationaryCharge
    >>> charge = StationaryCharge(charge_pe=np.ones(2), metadata={})
    >>> figure = stationary_charge(charge, charge.charge_pe)
    >>> [float(y) for y in figure.axes[0].lines[0].get_ydata()]
    [1.0, 1.0]
    """
    figure, ax = new_axes(ax)
    om = np.arange(len(timed_pe))
    ax.bar(om, charge.charge_pe, color=COLORS["atlas"], label="Stationary")
    ax.plot(om, timed_pe, "o", color=COLORS["direct"], label="Time integral")
    ax.set(xticks=om, xlabel="OM index", ylabel="Order 1 (pe)", title="Charge of explicit segments")
    ax.legend()
    return figure


def cone_nodes(around: ConeNodes, along: ConeNodes, *, ax: Axes | None = None) -> Figure:
    r"""Show where along the track the nodes of the cone line collect the light (step 3).

    The weight of the nodes in cells of :math:`z`, without extinction. The
    nodes around the photon resolve the point from which the photons fly
    straight at the OM, :math:`z_{OM} - z = \rho_\perp\cot\theta_C`; the nodes
    along the line hold the far track.

    Parameters
    ----------
    around, along : ConeNodes
        The two charts (:func:`lighthit.muon.cone_line.nodes_around_the_photon`,
        :func:`lighthit.muon.cone_line.nodes_along_the_line`).
    ax : Axes, optional
        Target axes; a new figure is made when ``None``.

    Returns
    -------
    Figure
        Weight per unit of :math:`z/\rho_\perp`, stacked over the charts.

    Example
    -------
    >>> from lighthit.muon.cone_line import nodes_along_the_line, nodes_around_the_photon
    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> water = HenyeyGreenstein(.9)
    >>> len(cone_nodes(nodes_around_the_photon(.72, water), nodes_along_the_line(.72, water)).axes)
    1
    """
    figure, ax = new_axes(ax)
    cells = np.linspace(-6., 4., 101)
    ax.hist([-around.behind, -along.behind], bins=cells, weights=[around.weight / .1, along.weight / .1], stacked=True,
            color=[COLORS["atlas"], COLORS["direct"]], label=["Around the photon", "Along the line"])
    ax.axvline(0., color=COLORS["reference"], ls=":", lw=1)
    ax.set(xlabel=r"Point of the track from the OM, $(z - z_{OM})/\rho_\perp$", ylabel=r"Weight per unit of $z/\rho_\perp$",
           title="Where the line collects its light")
    ax.legend()
    return figure


def cone_against_rays(impacts_m: np.ndarray, line_pe: np.ndarray, rays_pe: np.ndarray, *,
                      ax: Axes | None = None) -> Figure:
    r"""Compare the cone line with the rays through the glass tables (step 3).

    Parameters
    ----------
    impacts_m : (N,) array
        Distance :math:`\rho` of every OM from the track, m.
    line_pe : (N,) array
        Order 1 of the line (:func:`lighthit.muon.cone_line.cone_line_order1`), pe.
    rays_pe : (N,) array
        Order 1 of the same pieces ray by ray
        (:func:`lighthit.muon.muon_integral.order1_integrals`), pe.
    ax : Axes, optional
        Target axes; a new figure is made when ``None``.

    Returns
    -------
    Figure
        Both charges against the impact.

    Example
    -------
    >>> cone_against_rays(np.array([2., 4.]), np.array([1., .51]), np.array([1., .5])).axes[0].get_title()
    'The cone line, largest difference 2.0 %'
    """
    figure, ax = new_axes(ax)
    ax.plot(impacts_m, rays_pe, "-", color=COLORS["reference"], label="Rays through the glass tables")
    ax.plot(impacts_m, line_pe, "o", color=COLORS["direct"], label="One line, no tables")
    largest = np.max(np.abs(np.asarray(line_pe) / np.asarray(rays_pe) - 1.))
    ax.set(xlabel=r"Impact $\rho$ (m)", ylabel="Order 1 (pe)", yscale="log",
           title=f"The cone line, largest difference {100. * largest:.1f} %")
    ax.legend()
    return figure


def panel_error(node_counts: np.ndarray, errors: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Show the largest absolute complex error for each number of Gauss nodes on a Filon panel (step 4).

    On a dimensionless panel :math:`[-1, 1]` the Filon integral is

    .. math::
        I(\omega) = \int_{-1}^{1} A(x)\,e^{i\omega x}\,dx,

    with :math:`A` interpolated on :math:`n` Gauss nodes. The notebook uses
    :math:`A(x) = e^x`, whose exact integral is
    :math:`2\sinh(1 + i\omega)/(1 + i\omega)`; the error is
    :math:`\max_\omega |I_n(\omega) - I(\omega)|`.

    Parameters
    ----------
    node_counts : (P,) array
        Gauss nodes :math:`n` on one panel.
    errors : (P,) array
        Maximum absolute error of the dimensionless integral for each :math:`n`.
    ax : Axes, optional
        Target axes; a new figure is made when ``None``.

    Returns
    -------
    Figure
        Error on a logarithmic scale for positive errors.

    Example
    -------
    All errors are positive, so the axis is logarithmic:

    >>> figure = panel_error(np.array([2, 4]), np.array([0.1, 0.01]))
    >>> figure.axes[0].get_yscale()
    'log'
    """
    figure, ax = new_axes(ax)
    ax.plot(node_counts, errors, "o-", color=COLORS["atlas"])
    if np.all(errors > 0):
        ax.set_yscale("log")
    ax.set(xticks=node_counts, xlabel="Gauss nodes on one panel", ylabel="Maximum absolute error",
           title="Filon integral of a smooth amplitude")
    return figure


def near_charge(near: NearFieldGe2, impacts_m: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Draw the clamped order >=2 charge against impact (step 5).

    Light that starts closer to the OM than the smallest distance
    :math:`r_\text{min}` of the RTE table cannot be read from the table. Its
    order :math:`\ge 2` Green function is taken at :math:`r_\text{min}`
    along the same directions (the clamp of :mod:`lighthit.near_field`),
    with the flight time of the actual distance. The curve is the charge of
    this part against the impact :math:`\rho` of the track at the OM; the
    dashed line is :math:`r_\text{min}`.

    Parameters
    ----------
    near : NearFieldGe2
        Near contribution ``charge_pe`` on all OMs, pe, and the metadata with
        ``table_radial_minimum_m``, m.
    impacts_m : (N,) array
        Impact :math:`\rho` of the track at each OM, m.
    ax : Axes, optional
        Target axes; a new figure is made when ``None``.

    Returns
    -------
    Figure
        Charge in pe and the radial boundary of the RTE table.

    Example
    -------
    One OM at impact 1 m with a near charge of 1 pe, inside a radial minimum of 2 m:

    >>> from lighthit.near_field import NearFieldGe2
    >>> near = NearFieldGe2(oms=np.array([0]), charge_pe=np.ones(1), spectrum_pe=np.ones((1, 1)),
    ...                     metadata={"table_radial_minimum_m": 2.})
    >>> figure = near_charge(near, np.ones(1))
    >>> [float(x) for x in figure.axes[0].lines[1].get_xdata()]
    [2.0, 2.0]
    """
    figure, ax = new_axes(ax)
    order = np.argsort(impacts_m)
    ax.plot(impacts_m[order], near.charge_pe[order], "o-", color=COLORS["mode"])
    ax.axvline(near.metadata["table_radial_minimum_m"], ls="--", color=COLORS["reference"], label="Table minimum")
    ax.set(xlabel=r"Impact $\rho$ (m)", ylabel=r"Near charge, order $\geq 2$ (pe)",
           title="Light from inside the radial minimum")
    ax.legend()
    return figure
