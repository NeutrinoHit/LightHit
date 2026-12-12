r"""Figures of orders 0 and 1 in physical time.

One function per step of :func:`lighthit.prompt.transport_prompt`:

==========================  ==================================================
step                        figure
==========================  ==================================================
order 1 of one pencil       :func:`order1_in_y`: the integrand of order 1 in
                            :math:`y = \tan(\chi/2)` for a few angles
                            :math:`\theta` (:func:`lighthit.prompt.order1_integrand`)
5a-b. screen                :func:`screened_oms`: the OMs against their
                            distance, by ``order1_level``, with the threshold
7-8. bins                   :func:`time_profiles`: orders 0 and 1 of one OM
                            in the time bins
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..medium import Medium
from ..prompt import PromptTransportResponse, order1_integrand
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Angles :math:`\theta` of :func:`order1_in_y`, rad: near the pencil, across and behind.
ANGLES = (0.3, 1.0, 2.5)

#: Points of :math:`y` per curve of :func:`order1_in_y`.
CURVE_POINTS = 400

#: Colours of the levels of :func:`screened_oms`: not computed, screen only, fine.
LEVEL_COLOURS = ("lightgrey", "tab:orange", "tab:blue")


def order1_in_y(r_m: float, medium: Medium, *, angles: tuple = ANGLES, ax: Axes | None = None) -> Figure:
    r"""Order 1 of one pencil: :math:`dN_1/dy` over :math:`y - \tan(\theta/2)` for a few :math:`\theta`.

    The excess path is :math:`S - r = r\sin\theta\,(y - \tan(\theta/2))`, so the
    integrand falls at least as :math:`e^{-\mu_t (S - r)}`; the forward peak of
    the HG function sits at the start, :math:`y = \tan(\theta/2)`.

    Parameters
    ----------
    r_m : float
        Distance of the OM from the pencil, m.
    medium : lighthit.medium.Medium
        Water.
    angles : tuple of float
        :math:`\theta`, rad.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> len(order1_in_y(10.0, synthetic_medium()).axes)
    1
    """
    figure, ax = new_axes(ax)
    for theta in angles:
        start = np.tan(theta / 2)
        # up to an excess path S - r = r sin(theta) (y - tan(theta/2)) of 30 extinction lengths
        excess = np.geomspace(1e-4, 30.0 / (medium.extinction_per_m * r_m * np.sin(theta)), CURVE_POINTS)
        density = order1_integrand(start + excess, r_m=r_m, theta=theta, medium=medium)
        ax.loglog(excess, density, label=fr"$\theta$ = {theta:g} rad")
    ax.set_xlabel(r"$y - \tan(\theta/2)$")
    ax.set_ylabel(r"$dN_1/dy$, m$^{-2}$")
    ax.set_title(f"order-1 integrand, r = {r_m:g} m")
    ax.legend()
    return figure


def screened_oms(response: PromptTransportResponse, distance_m: np.ndarray, *,
                 extra_pe: np.ndarray | None = None, ax: Axes | None = None) -> Figure:
    r"""Screen: the charge :math:`q_0 + q_1 + q_e` of every OM against its distance, by ``order1_level``.

    An OM with the screen only (level 1) shows :math:`\tilde q_1` in place of
    :math:`q_1`. The line is the threshold of the kernel.

    Parameters
    ----------
    response : lighthit.prompt.PromptTransportResponse
        A call with ``selection_extra_charge``.
    distance_m : (N,) array
        Distance of every OM from the source, m.
    extra_pe : (N,) array, optional
        :math:`q_e`, pe; 0 if omitted.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> response = PromptTransportResponse(
    ...     detector=None, relative_time_edges_ns=np.array([0.0, 1.0]), time_origin_ns=np.zeros(2),
    ...     charge_orders_pe=np.array([[2.0, 1.0], [0.0, 0.01]]), bins_orders_pe=np.zeros((2, 1, 2)),
    ...     active=np.array([True, False]), computed=np.ones(2, bool), method="prompt",
    ...     metadata={"order1_level": [2, 1], "threshold_pe": 0.25})
    >>> len(screened_oms(response, np.array([5.0, 40.0])).axes)
    1
    """
    figure, ax = new_axes(ax)
    extra_pe = np.zeros(len(distance_m)) if extra_pe is None else np.asarray(extra_pe, float)
    level = np.asarray(response.metadata["order1_level"])
    charge = response.charge_pe + extra_pe
    labels = ("not computed", "screen only", "fine pass")
    for value, (label, colour) in enumerate(zip(labels, LEVEL_COLOURS)):
        chosen = (level == value) & (charge > 0)
        if np.any(chosen):
            ax.scatter(distance_m[chosen], charge[chosen], s=8, color=colour, label=f"{label} ({int(chosen.sum())})")
    ax.axhline(response.metadata["threshold_pe"], color="black", lw=0.8, ls="--", label="threshold")
    ax.set_yscale("log")
    ax.set_xlabel("distance from the source, m")
    ax.set_ylabel(r"$q_0 + q_1 + q_e$, pe")
    ax.set_title("OMs of the screen")
    ax.legend()
    return figure


def time_profiles(response: PromptTransportResponse, om: int, *, ax: Axes | None = None) -> Figure:
    """Bins: orders 0 and 1 of the OM ``om`` from its clock origin.

    Parameters
    ----------
    response : lighthit.prompt.PromptTransportResponse
    om : int
        Index of the OM; it must have bins (``active``, or every computed OM
        with ``compute_bins_for_all``).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> response = PromptTransportResponse(
    ...     detector=None, relative_time_edges_ns=np.array([0.0, 1.0, 2.0]), time_origin_ns=np.zeros(1),
    ...     charge_orders_pe=np.array([[2.0, 1.0]]), bins_orders_pe=np.array([[[2.0, 0.6], [0.0, 0.4]]]),
    ...     active=np.ones(1, bool), computed=np.ones(1, bool), method="prompt", metadata={})
    >>> len(time_profiles(response, 0).axes)
    1
    """
    figure, ax = new_axes(ax)
    edges = response.relative_time_edges_ns
    width = np.diff(edges)
    for order, colour in ((0, "tab:blue"), (1, "tab:orange")):
        rate = response.bins_orders_pe[om, :, order] / width
        ax.stairs(rate, edges, color=colour,
                  label=f"order {order}: {response.charge_orders_pe[om, order]:.3g} pe")
    ax.set_yscale("log")
    ax.set_xlabel("time from the clock origin, ns")
    ax.set_ylabel("pe/ns")
    ax.set_title(f"orders 0 and 1 of OM {om}")
    ax.legend()
    return figure
