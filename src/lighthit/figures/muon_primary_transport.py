r"""Primary transport in docs/muon-primary-transport.md.

Why
---
Geometry selects the available primitives. The remaining intervals need
an explicit integral and an estimate of its numerical accuracy.

Notation
--------
rho is impact in m, Q charge in pe and S the corresponding spectrum.

Method
------
1. Draw impact and lengths accepted by each order-1 representation.
2. Compare direct stationary charge with the integrated time response.
3. Draw the error of the Filon phase integral on a known amplitude.
4. Show the near part of order >=2 on each receiver.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure
    from ..muon.first_charge_only import StationaryCharge
    from ..muon.universal_primary import FirstCoverage, PieceFrame
    from ..near_field import NearFieldGe2


def piece_coverage(frame: PieceFrame, coverage: FirstCoverage, *, ax: Axes | None = None) -> Figure:
    """Show the available order-1 integrals along the primary (step 1).

    Parameters
    ----------
    frame, coverage : PieceFrame, FirstCoverage
        Impact and three lengths per piece at one OM, m.
    ax : Axes, optional
        Target axes.

    Returns
    -------
    Figure
        Stacked lengths with the OM impact overlaid, both in m.

    Example
    -------
    >>> from lighthit.muon.universal_primary import FirstCoverage, PieceFrame
    >>> one = np.ones(1)
    >>> frame = PieceFrame(one, np.array([[1., 0., 0.]]), one)
    >>> len(piece_coverage(frame, FirstCoverage(one, one, one)).axes)
    1
    """
    figure, ax = new_axes(ax)
    pieces = np.arange(len(frame.rho_m))
    bottom = np.zeros_like(pieces, float)
    for lengths, label, color in ((coverage.atlas_m, "Atlas", "#21618c"),
                                  (coverage.mode_m, r"$\beta$ mode", "#239b83"),
                                  (coverage.direct_m, "Direct", "#e99542")):
        ax.bar(pieces, lengths, bottom=bottom, label=label, color=color)
        bottom += lengths
    ax.plot(pieces, frame.rho_m, "o-", color="#242936", label=r"Impact $\rho$")
    ax.set(xlabel="Piece along the muon", ylabel="Length or impact (m)", title="Order 1 at one receiver")
    ax.legend(ncols=2)
    return figure


def stationary_charge(charge: StationaryCharge, timed_pe: np.ndarray, *, ax: Axes | None = None) -> Figure:
    """Compare two integrations over all arrival times (step 2).

    Parameters
    ----------
    charge, timed_pe : StationaryCharge, (N,) array
        Explicit charge and the all-time term from time transport, pe.
    ax : Axes, optional
        Target axes.

    Returns
    -------
    Figure
        Order-1 charge on each OM, in input order.

    Example
    -------
    >>> from lighthit.muon.first_charge_only import StationaryCharge
    >>> charge = StationaryCharge(np.ones(2), {})
    >>> len(stationary_charge(charge, charge.charge_pe).axes)
    1
    """
    figure, ax = new_axes(ax)
    om = np.arange(len(timed_pe))
    ax.bar(om, charge.charge_pe, color="#21618c", label="Stationary")
    ax.plot(om, timed_pe, "o", color="#e99542", label="Time integral")
    ax.set(xticks=om, xlabel="Receiver index", ylabel="Order 1 (pe)", title="Charge of explicit segments")
    ax.legend()
    return figure


def panel_error(orders: np.ndarray, errors: np.ndarray, *, ax: Axes | None = None) -> Figure:
    """Show the largest absolute complex error at each interpolation order (step 3).

    Parameters
    ----------
    orders, errors : (P,) arrays
        Node counts and maximum absolute errors for a dimensionless integral.
    ax : Axes, optional
        Target axes.

    Returns
    -------
    Figure
        Error on a logarithmic scale for positive errors.

    Example
    -------
    >>> len(panel_error(np.array([2, 4]), np.array([0.1, 0.01])).axes)
    1
    """
    figure, ax = new_axes(ax)
    ax.plot(orders, errors, "o-", color="#21618c")
    if np.all(errors > 0):
        ax.set_yscale("log")
    ax.set(xticks=orders, xlabel="Gauss nodes on one panel", ylabel="Maximum absolute error",
           title="Filon integral of a smooth amplitude")
    return figure


def near_charge(near: NearFieldGe2, impacts_m: np.ndarray, *, ax: Axes | None = None) -> Figure:
    """Draw the clamped order >=2 charge against impact (step 4).

    Parameters
    ----------
    near, impacts_m : NearFieldGe2, (N,) array
        Near contribution on all OMs and impact of the track in m.
    ax : Axes, optional
        Target axes.

    Returns
    -------
    Figure
        Charge in pe and the radial boundary of the RTE table.

    Example
    -------
    >>> from lighthit.near_field import NearFieldGe2
    >>> near = NearFieldGe2(oms=np.array([0]), charge_pe=np.ones(1), spectrum_pe=np.ones((1, 1)),
    ...                     metadata={"table_radial_minimum_m": 2.})
    >>> len(near_charge(near, np.ones(1)).axes)
    1
    """
    figure, ax = new_axes(ax)
    order = np.argsort(impacts_m)
    ax.plot(impacts_m[order], near.charge_pe[order], "o-", color="#239b83")
    ax.axvline(near.metadata["table_radial_minimum_m"], ls="--", color="#242936", label="Table minimum")
    ax.set(xlabel=r"Impact $\rho$ (m)", ylabel=r"Near charge, order $\geq 2$ (pe)",
           title="Light from inside the radial minimum")
    ax.legend()
    return figure
