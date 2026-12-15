r"""Figures of orders 0 and 1 in physical time.

Why
---
:func:`lighthit.prompt.transport_prompt` computes the prompt light of a source
(orders 0 and 1) in steps: optics of the wavelength nodes, the elements of the
source, the choice of the OMs, order 0, a coarse screen of order 1, a fine
pass for the selected OMs, and the time bins. Each figure shows what one step
produces, so that a reader can check that the optics are smooth, that the OMs
are selected by their estimated charge, and that the screen keeps every OM
above the threshold.

Notation
--------
=============================  ==============================  =========================================  ===================================================================================================
symbol                         code                            unit                                       meaning
=============================  ==============================  =========================================  ===================================================================================================
:math:`\theta`                 ``theta``, ``angles``           rad                                        angle between the pencil and the direction from the pencil to the OM
:math:`\chi`                   --                              rad                                        scattering angle, :math:`y = \tan(\chi/2)`
:math:`r`                      ``r_m``                         m                                          distance of the OM from the pencil
:math:`S`                      --                              m                                          path pencil to scattering point to OM
:math:`\mu_s,\ \mu_a,\ \mu_t`  ``mus``, ``mua``, ``mut``       1/m                                        scattering, absorption, extinction
:math:`s_{0,b}`                ``s0w``                         1/nm                                       weight of the first Cherenkov field on the wavelength node :math:`b`, :math:`w_b\eta_b/\lambda_b^2`
:math:`s_{2,b}`                ``s2w``                         1/nm                                       weight of the second field, :math:`s_{0,b}/n_b^2`
:math:`q_{est}`                ``estimate_pe``                 pe                                         estimate of the charge of an OM that selects it
:math:`T`                      ``threshold_pe``                pe                                         threshold of the selection
:math:`q_0`                    ``order0_pe``                   pe                                         order 0
:math:`q_e`                    ``base_pe`` minus :math:`q_0`   pe                                         the other term of the base charge
:math:`\tilde q_1`             ``coarse_pe``                   pe                                         coarse order 1 of the screen
:math:`m,\ \epsilon`           ``margin``, ``tolerance_pe``    --, pe margin and tolerance of the screen
=============================  ==============================  =========================================  ===================================================================================================

Method
------
One function per step of :func:`lighthit.prompt.transport_prompt` (the step
numbers are those of ``lighthit.prompt``). Step 6, the repeat of the call
near the threshold with the tolerance 0, has no figure of its own: it only
repeats steps 5a-b. :func:`order1_in_y` shows the integrand that steps 5a-b
integrate:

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
ANGLES: tuple[float, ...] = (0.3, 1.0, 2.5)

#: Start of the logarithmic axis of :func:`order1_in_y` in :math:`y - \tan(\theta/2)`,
#: far below the width of the forward peak of the HG function. A display range only.
SMALLEST_EXCESS_Y = 1e-4

#: End of the axis of :func:`order1_in_y`, in extinction lengths of the excess path
#: :math:`S - r`: there the integrand has fallen by :math:`e^{-30}`. A display range only.
EXCESS_EXTINCTION_LENGTHS = 30.0

#: Points of :math:`y` per curve of :func:`order1_in_y`.
CURVE_POINTS = 400

#: Height of the dark OMs of :func:`order0`, as a fraction of the smaller of the smallest lit charge and 1 pe.
#: They have no order 0, so the height is made up, only to show them on the logarithmic axis.
DARK_MARKER_FRACTION = 0.1

#: Colours of :func:`selection`: not computed, computed within ``max_distance_m``, computed beyond it.
SELECTION_COLOURS = ("lightgrey", "tab:blue", "tab:green")

#: Colours of :func:`screened_oms`: screen only, fine pass.
SCREEN_COLOURS = ("tab:orange", "tab:blue")


def order1_in_y(r_m: float, medium: Medium, *, angles: tuple[float, ...] = ANGLES, ax: Axes | None = None) -> Figure:
    r"""Order 1 of one pencil: :math:`dN_1/dy` over :math:`y - \tan(\theta/2)` for a few :math:`\theta`.

    Here :math:`\theta` is the angle between the pencil and the direction from
    the pencil to the OM, and :math:`\chi` the scattering angle, with
    :math:`y = \tan(\chi/2)`; the scattering point runs from the start of the
    pencil, :math:`y = \tan(\theta/2)`, to infinity. The excess path is
    :math:`S - r = r\sin\theta\,(y - \tan(\theta/2))`, so the integrand falls
    at least as :math:`e^{-\mu_t (S - r)}`; the forward peak of the HG function
    sits at the start, :math:`y = \tan(\theta/2)`. The abscissa is the excess
    :math:`y - \tan(\theta/2)` on a logarithmic axis, from
    :data:`SMALLEST_EXCESS_Y` to :data:`EXCESS_EXTINCTION_LENGTHS` extinction lengths.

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
    One curve per angle, on a logarithmic axis that starts at
    :data:`SMALLEST_EXCESS_Y`:

    >>> from lighthit.medium import synthetic_medium

    >>> figure = order1_in_y(10.0, synthetic_medium())
    >>> len(figure.axes[0].lines), float(figure.axes[0].lines[0].get_xdata()[0])
    (3, 0.0001)
    """
    figure, ax = new_axes(ax)
    for theta in angles:
        start = np.tan(theta / 2)
        # excess path S - r = r sin(theta) (y - tan(theta/2)) up to EXCESS_EXTINCTION_LENGTHS / mu_t
        largest_excess = EXCESS_EXTINCTION_LENGTHS / (medium.extinction_per_m * r_m * np.sin(theta))
        excess = np.geomspace(SMALLEST_EXCESS_Y, largest_excess, CURVE_POINTS)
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
        :func:`lighthit.prompt.spectral_tables`: ``wavelength_nm``, ``mus`` and
        ``mua`` (1/m), and ``s0w``, ``s2w`` (1/nm), the weights
        :math:`s_{0,b} = w_b\eta_b/\lambda_b^2` and :math:`s_{2,b} = s_{0,b}/n_b^2`
        of the two Cherenkov fields (quantum weight :math:`w_b`, OM efficiency
        :math:`\eta_b`, wavelength :math:`\lambda_b`, phase index :math:`n_b`).
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    :math:`\mu_s` and :math:`\mu_a` on the left axis, the weights on the right one
    (two axes):

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.prompt import spectral_tables

    >>> tables = spectral_tables(example_kernel([[3.0, 0.0, 0.0]]))
    >>> figure = optics(tables)
    >>> len(figure.axes), len(figure.axes[0].lines) + len(figure.axes[1].lines)
    (2, 4)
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
        The source of step 2: elements with ``start_m`` (N, 3), ``direction`` (N, 3),
        ``length_m`` (N,) and ``start_ns`` (N,); each is drawn as a segment from
        its start to ``start_m + length_m * direction``, projected on x-z.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The figure has the plane and the colour bar, and one segment per element:

    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prompt.prepare_source(kernel, track, prompt.PromptConfig(), tables=prompt.spectral_tables(kernel),
    ...                                  positions_m=kernel.detector.positions_m)
    >>> figure = source(prepared)
    >>> len(figure.axes), len(figure.axes[0].collections[0].get_segments()) == len(prepared.elements)
    (2, True)
    """
    from matplotlib.collections import LineCollection
    figure, ax = new_axes(ax)
    elements = prepared.elements
    start_m = np.asarray(elements.start_m, float)
    end_m = start_m + np.asarray(elements.length_m, float)[:, None] * np.asarray(elements.direction, float)
    # (N, 2, 2): start and end of each element in the plane x-z
    segments_xz_m = np.stack([start_m[:, [0, 2]], end_m[:, [0, 2]]], axis=1)
    lines = LineCollection(segments_xz_m, cmap="viridis")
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
        The choice of step 3: ``distance_m`` of every OM from the nearest element,
        its estimate ``estimate_pe``, and the masks ``computed`` and ``extended``
        (computed beyond ``max_distance_m``).
    threshold_pe : float
        :math:`T`, pe: an OM whose estimate reaches it is computed.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    Of the two OMs, one is computed (legend entry "computed (1)") and one is not:

    >>> from lighthit.prompt import OMSelection
    >>> chosen = OMSelection(distance_m=np.array([5.0, 400.0]), estimate_pe=np.array([10.0, 1e-9]),
    ...                      computed=np.array([True, False]), extended=np.zeros(2, bool), max_distance_m=300.0)

    >>> figure = selection(chosen, threshold_pe=0.01)
    >>> [text.get_text() for text in figure.axes[0].get_legend().get_texts()][:2]
    ['not computed (1)', 'computed (1)']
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

    A computed OM with :math:`q_0 = 0` has no cone root on the source. It is
    drawn as a triangle at a made-up height, :data:`DARK_MARKER_FRACTION` of
    the smaller of the smallest lit charge and 1 pe (so 0.1 pe when no OM is lit), only so that it is
    visible on the logarithmic axis; the height carries no information.

    Parameters
    ----------
    chosen : lighthit.prompt.OMSelection
        The choice of step 3 (distances and the mask ``computed``).
    order0_pe : (N,) array
        :math:`q_0` of every OM, :func:`lighthit.prompt_order0.order0_charge`, pe.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The first OM is lit with 3 pe; the second is computed but dark, and is
    drawn at the height :data:`DARK_MARKER_FRACTION` times min(3 pe, 1 pe) = 0.1 pe:

    >>> from lighthit.prompt import OMSelection
    >>> chosen = OMSelection(distance_m=np.array([5.0, 400.0]), estimate_pe=np.array([10.0, 1e-9]),
    ...                      computed=np.array([True, False]), extended=np.zeros(2, bool), max_distance_m=300.0)

    >>> both = OMSelection(distance_m=chosen.distance_m, estimate_pe=chosen.estimate_pe,
    ...                    computed=np.ones(2, bool), extended=np.zeros(2, bool), max_distance_m=500.0)
    >>> figure = order0(both, np.array([3.0, 0.0]))
    >>> [text.get_text() for text in figure.axes[0].get_legend().get_texts()]
    ['order 0 (1 OMs)', 'no cone root on the source (1)']
    >>> round(float(figure.axes[0].collections[1].get_offsets()[0, 1]), 12)
    0.1
    """
    figure, ax = new_axes(ax)
    lit = chosen.computed & (order0_pe > 0)
    ax.scatter(chosen.distance_m[lit], order0_pe[lit], s=10, label=f"order 0 ({int(lit.sum())} OMs)")
    dark = chosen.computed & (order0_pe <= 0)
    if np.any(dark):
        dark_height_pe = np.min(order0_pe[lit], initial=1.0) * DARK_MARKER_FRACTION
        ax.scatter(chosen.distance_m[dark], np.full(int(dark.sum()), dark_height_pe),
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

    Here :math:`q_0 + q_e` is ``screen.base_pe``, :math:`\tilde q_1` the coarse
    order 1 ``screen.coarse_pe``, :math:`m` the ``margin`` and :math:`\epsilon` the
    ``tolerance_pe``. The OMs at or above the threshold :math:`T` (the line)
    get the fine pass. OMs whose selection charge is 0 cannot be drawn on the
    logarithmic axis and are left out of the points; the legend counts all
    OMs of its kind.

    Parameters
    ----------
    screen : lighthit.prompt_units.Order1Screen
        The coarse order 1 and the OMs it selects (steps 5a-b).
    distance_m : (N,) array
        Distance of every OM from the source, m.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The two OMs have the selection charge :math:`0 + 3 \max(1 + 0, 0) = 3` pe and
    :math:`3 \cdot 0.01 = 0.03` pe; the first is above the threshold 0.25 pe and
    gets the fine pass:

    >>> from lighthit.prompt_units import Order1Screen
    >>> screen = Order1Screen(coarse_pe=np.array([1.0, 0.01]), base_pe=np.zeros(2), work=np.arange(2),
    ...                       fine=np.array([0]), margin=3.0, tolerance_pe=0.0, threshold_pe=0.25,
    ...                       omission=np.zeros((2, 2)), timings={})

    >>> figure = screened_oms(screen, np.array([5.0, 40.0]))
    >>> [round(float(offset[1]), 6) for collection in figure.axes[0].collections
    ...  for offset in collection.get_offsets()]
    [0.03, 3.0]
    """
    figure, ax = new_axes(ax)
    work = screen.work
    selection_charge_pe = (screen.base_pe[work]
                           + screen.margin * np.maximum(screen.coarse_pe[work] + screen.tolerance_pe, 0.0))
    fine = np.isin(work, screen.fine)
    for kind, label, colour in zip((~fine, fine), ("screen only", "fine pass"), SCREEN_COLOURS):
        shown = kind & (selection_charge_pe > 0)
        if np.any(shown):
            ax.scatter(distance_m[work][shown], selection_charge_pe[shown], s=8, color=colour,
                       label=f"{label} ({int(kind.sum())})")
    ax.axhline(screen.threshold_pe, color="black", lw=0.8, ls="--", label="threshold")
    ax.set_yscale("log")
    ax.set_xlabel("distance from the source, m")
    ax.set_ylabel(r"$q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0)$, pe")
    ax.set_title("OMs of the screen")
    ax.legend()
    return figure


def time_profiles(response: PromptTransportResponse, om: int, *, ax: Axes | None = None) -> Figure:
    """Steps 7-8: the rate of orders 0 and 1 of the OM ``om`` from its clock origin.

    The curves are the bin charge divided by the bin width, in pe/ns; the
    legend gives the total charge of each order, in pe.

    Parameters
    ----------
    response : lighthit.prompt_response.PromptTransportResponse
        The response of step 8: ``relative_time_edges_ns`` (E,), and for each OM the
        charge ``charge_orders_pe`` (N, 2) and the bins ``bins_orders_pe`` (N, E - 1, 2).
    om : int
        Index of the OM; it must have bins (``active``, or every computed OM
        with ``compute_bins_for_all``).
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    The bins of order 0 are 2 and 0 pe, those of order 1 are 0.6 and 0.4 pe, in bins
    1 ns wide, so the rate of order 0 starts at 2 pe/ns:

    >>> response = PromptTransportResponse(
    ...     detector=None, relative_time_edges_ns=np.array([0.0, 1.0, 2.0]), time_origin_ns=np.zeros(1),
    ...     charge_orders_pe=np.array([[2.0, 1.0]]), bins_orders_pe=np.array([[[2.0, 0.6], [0.0, 0.4]]]),
    ...     active=np.ones(1, bool), computed=np.ones(1, bool), method="prompt", metadata={})

    >>> figure = time_profiles(response, 0)
    >>> [float(y) for y in figure.axes[0].patches[0].get_data().values]
    [2.0, 0.0]
    """
    figure, ax = new_axes(ax)
    edges = response.relative_time_edges_ns
    width_ns = np.diff(edges)
    for order, colour in ((0, "tab:blue"), (1, "tab:orange")):
        rate = response.bins_orders_pe[om, :, order] / width_ns
        ax.stairs(rate, edges, color=colour,
                  label=f"order {order}: {response.charge_orders_pe[om, order]:.3g} pe")
    ax.set_yscale("log")
    ax.set_xlabel("time from the clock origin, ns")
    ax.set_ylabel("pe/ns")
    ax.set_title(f"orders 0 and 1 of OM {om}")
    ax.legend()
    return figure
