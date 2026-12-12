r"""Figures of orders 0 and 1 in physical time.

One function per step of :func:`lighthit.prompt.transport_prompt`:

==========================  ==================================================
step                        figure
==========================  ==================================================
order 1 of one pencil       :func:`order1_in_y`: the integrand of order 1 in
                            :math:`y = \tan(\chi/2)` for a few angles
                            :math:`\theta` (:func:`lighthit.prompt.order1_integrand`)
1. optics                   :func:`optics`: scattering, absorption and the
                            weights of the two Cherenkov fields on the
                            wavelength nodes
2. source                   :func:`source`: the elements of the source
                            projected on a plane, by emission time
3. OMs                      :func:`selection`: the estimate of every OM
                            against its distance, computed or not
4. order 0                  :func:`order0`: order 0 of the computed OMs
                            against their distance
5a-b. screen                :func:`screened_oms`: the selection charge of
                            every OM against its distance, fine or screen
                            only, with the threshold
7-8. bins                   :func:`time_profiles`: orders 0 and 1 of one OM
                            in the time bins
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..medium import Medium
from ..prompt import OMSelection, PromptSource, order1_integrand
from ..prompt_response import PromptTransportResponse
from ..prompt_units import Order1Screen
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Angles :math:`\theta` of :func:`order1_in_y`, rad: near the pencil, across and behind.
ANGLES = (0.3, 1.0, 2.5)

#: Points of :math:`y` per curve of :func:`order1_in_y`.
CURVE_POINTS = 400

#: Colours of :func:`selection`: not computed, computed within ``max_distance_m``, computed beyond it.
SELECTION_COLOURS = ("lightgrey", "tab:blue", "tab:green")

#: Colours of :func:`screened_oms`: screen only, fine pass.
SCREEN_COLOURS = ("tab:orange", "tab:blue")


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


def optics(tables: dict, *, ax: Axes | None = None) -> Figure:
    r"""Step 1: :math:`\mu_s`, :math:`\mu_a` and the weights :math:`s_{0,b}`, :math:`s_{2,b}` on the wavelength nodes.

    Parameters
    ----------
    tables : dict
        :func:`lighthit.prompt.spectral_tables`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.prompt import spectral_tables
    >>> len(optics(spectral_tables(example_kernel([[3.0, 0.0, 0.0]]))).axes)
    2
    """
    figure, ax = new_axes(ax)
    wavelength_nm = tables["wavelength_nm"]
    ax.plot(wavelength_nm, tables["mus"], marker=".", label=r"$\mu_s$")
    ax.plot(wavelength_nm, tables["mua"], marker=".", label=r"$\mu_a$")
    ax.set_xlabel("wavelength, nm")
    ax.set_ylabel("1/m")
    ax.legend(loc="upper left")
    weights = ax.twinx()
    weights.plot(wavelength_nm, tables["s0w"], color="tab:green", ls="--", label=r"$s_{0,b}$")
    weights.plot(wavelength_nm, tables["s2w"], color="tab:red", ls="--", label=r"$s_{2,b}$")
    weights.set_ylabel("1/nm")
    weights.legend(loc="upper right")
    ax.set_title("optics of the wavelength nodes")
    return figure


def source(prepared: PromptSource, *, ax: Axes | None = None) -> Figure:
    """Step 2: the elements of the source on the plane x-z, coloured by their emission time.

    Parameters
    ----------
    prepared : lighthit.prompt.PromptSource
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prompt.prepare_source(kernel, track, prompt.PromptConfig(), tables=prompt.spectral_tables(kernel),
    ...                                  positions_m=kernel.detector.positions_m)
    >>> len(source(prepared).axes)
    2
    """
    from matplotlib.collections import LineCollection
    figure, ax = new_axes(ax)
    elements = prepared.elements
    start_m = np.asarray(elements.start_m, float)
    end_m = start_m + np.asarray(elements.length_m, float)[:, None] * np.asarray(elements.direction, float)
    lines = LineCollection(np.stack([start_m[:, [0, 2]], end_m[:, [0, 2]]], axis=1), cmap="viridis")
    lines.set_array(np.asarray(elements.start_ns, float))
    ax.add_collection(lines)
    ax.autoscale()
    ax.set_aspect("equal", adjustable="datalim")
    figure.colorbar(lines, ax=ax, label="emission time, ns")
    ax.set_xlabel("x, m")
    ax.set_ylabel("z, m")
    ax.set_title(f"elements of the source ({len(elements)}, {prepared.algorithm})")
    return figure


def selection(chosen: OMSelection, *, threshold_pe: float, ax: Axes | None = None) -> Figure:
    r"""Step 3: the estimate :math:`q_{est}` of every OM against its distance, computed or not.

    Parameters
    ----------
    chosen : lighthit.prompt.OMSelection
    threshold_pe : float
        :math:`T`, pe.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.prompt import OMSelection
    >>> chosen = OMSelection(distance_m=np.array([5.0, 400.0]), estimate_pe=np.array([10.0, 1e-9]),
    ...                      computed=np.array([True, False]), extended=np.zeros(2, bool), max_distance_m=300.0)
    >>> len(selection(chosen, threshold_pe=0.01).axes)
    1
    """
    figure, ax = new_axes(ax)
    kinds = (~chosen.computed, chosen.computed & ~chosen.extended, chosen.extended)
    labels = ("not computed", "computed", "computed beyond max distance")
    for kind, label, colour in zip(kinds, labels, SELECTION_COLOURS):
        if np.any(kind):
            ax.scatter(chosen.distance_m[kind], chosen.estimate_pe[kind], s=10, color=colour,
                       label=f"{label} ({int(kind.sum())})")
    ax.axhline(threshold_pe, color="black", lw=0.8, ls="--", label="threshold")
    ax.axvline(chosen.max_distance_m, color="grey", lw=0.8, ls=":", label="max distance")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("distance from the nearest element, m")
    ax.set_ylabel(r"$q_{est}$, pe")
    ax.set_title("estimate of the OMs")
    ax.legend()
    return figure


def order0(chosen: OMSelection, order0_pe: np.ndarray, *, ax: Axes | None = None) -> Figure:
    """Step 4: order 0 of the computed OMs against their distance.

    Parameters
    ----------
    chosen : lighthit.prompt.OMSelection
    order0_pe : (N,) array
        :func:`lighthit.prompt_order0.order0_charge`, pe.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.prompt import OMSelection
    >>> chosen = OMSelection(distance_m=np.array([5.0, 400.0]), estimate_pe=np.array([10.0, 1e-9]),
    ...                      computed=np.array([True, False]), extended=np.zeros(2, bool), max_distance_m=300.0)
    >>> len(order0(chosen, np.array([3.0, 0.0])).axes)
    1
    """
    figure, ax = new_axes(ax)
    lit = chosen.computed & (order0_pe > 0)
    ax.scatter(chosen.distance_m[lit], order0_pe[lit], s=10, label=f"order 0 ({int(lit.sum())} OMs)")
    dark = chosen.computed & (order0_pe <= 0)
    if np.any(dark):
        ax.scatter(chosen.distance_m[dark], np.full(int(dark.sum()), np.min(order0_pe[lit], initial=1.0) / 10),
                   s=10, marker="v", color="lightgrey", label=f"no cone root on the source ({int(dark.sum())})")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("distance from the nearest element, m")
    ax.set_ylabel(r"$q_0$, pe")
    ax.set_title("order 0 of the OMs")
    ax.legend()
    return figure


def screened_oms(screen: Order1Screen, distance_m: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Steps 5a-b: the selection charge :math:`q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0)` of every OM against its distance.

    The OMs at or above the threshold (the line) get the fine pass.

    Parameters
    ----------
    screen : lighthit.prompt_units.Order1Screen
    distance_m : (N,) array
        Distance of every OM from the source, m.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.prompt_units import Order1Screen
    >>> screen = Order1Screen(coarse_pe=np.array([1.0, 0.01]), base_pe=np.zeros(2), work=np.arange(2),
    ...                       fine=np.array([0]), margin=3.0, tolerance_pe=0.0, threshold_pe=0.25,
    ...                       omission=np.zeros((2, 2)), timings={})
    >>> len(screened_oms(screen, np.array([5.0, 40.0])).axes)
    1
    """
    figure, ax = new_axes(ax)
    work = screen.work
    selected = screen.base_pe[work] + screen.margin * np.maximum(screen.coarse_pe[work] + screen.tolerance_pe, 0.0)
    fine = np.isin(work, screen.fine)
    for kind, label, colour in zip((~fine, fine), ("screen only", "fine pass"), SCREEN_COLOURS):
        shown = kind & (selected > 0)
        if np.any(shown):
            ax.scatter(distance_m[work][shown], selected[shown], s=8, color=colour,
                       label=f"{label} ({int(kind.sum())})")
    ax.axhline(screen.threshold_pe, color="black", lw=0.8, ls="--", label="threshold")
    ax.set_yscale("log")
    ax.set_xlabel("distance from the source, m")
    ax.set_ylabel(r"$q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0)$, pe")
    ax.set_title("OMs of the screen")
    ax.legend()
    return figure


def time_profiles(response: PromptTransportResponse, om: int, *, ax: Axes | None = None) -> Figure:
    """Bins: orders 0 and 1 of the OM ``om`` from its clock origin.

    Parameters
    ----------
    response : lighthit.prompt_response.PromptTransportResponse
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
