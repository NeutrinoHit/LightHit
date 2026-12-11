r"""Figures of the Green function: :mod:`lighthit.angular`, :mod:`lighthit.single`, :mod:`lighthit.green`.

One function per step that has an intermediate result:

==================================  ==============================================
step                                figure
==================================  ==============================================
angular 4. free moments             :func:`free_moments`: :math:`|b_\ell(k)|`
angular 5-6. orders, tail           :func:`angular_orders`: :math:`|h_\ell|` of the
                                    three orders against :math:`\ell`
green 1. quadrature in :math:`k`    :func:`k_quadrature`: weights and taper
green 2-3. inverse transform        :func:`k_integrand`: contribution of each
                                    :math:`k` to :math:`G_{\ge2}`
green 4. order 1 (single)           :func:`first_order_rate`:
                                    :math:`d\Phi_1/dt`
green 3-5. spectra                  :func:`spectrum`: :math:`|G_n(\omega)|` by
                                    order and distance
readout 6. time bins                :func:`time_response`: the orders in time
readout 6. two media                :func:`media_comparison`: all orders in
                                    time, one line style per medium
==================================  ==============================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..single import single_scattering_rate
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..angular import AngularOrders, FreeMoments
    from ..green import GreenResult, KQuadrature
    from ..medium import Medium
    from ..readout import TimeProfile

#: The light axis of :func:`time_response` is linear below this fraction of its
#: largest value, so the small signed ringing of order >= 2 stays visible.
SYMLOG_FRACTION = 1e-4

#: Names of the orders of scattering, in the order of ``components``.
ORDER_NAMES = ("order 0", "order 1", r"order $\geq 2$")


def free_moments(free: "FreeMoments", k_per_m: np.ndarray, *,
                 degrees: tuple[int, ...] = (0, 1, 4, 16, 64),
                 ax: "Axes | None" = None) -> "Figure":
    r"""Angular step 4: free moments :math:`|b_\ell(k)|` against :math:`k` for a few degrees.

    Parameters
    ----------
    free : lighthit.angular.FreeMoments
        Moments of :func:`lighthit.angular.free_moments_and_ratios`.
    k_per_m : (K,) array
        Their wave numbers, 1/m.
    degrees : sequence of int
        The degrees :math:`\ell` drawn (those not computed are skipped).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.angular import free_moments_and_ratios
    >>> k = np.geomspace(1e-3, 5.0, 50)
    >>> len(free_moments(free_moments_and_ratios(k, 0.09 + 0j, 8), k).axes)
    1
    """
    figure, ax = new_axes(ax)
    for ell in degrees:
        if ell < free.moments.shape[1]:
            ax.plot(k_per_m, np.abs(free.moments[:, ell]), label=rf"$\ell = {ell}$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"wave number $k$, 1/m")
    ax.set_ylabel(r"$|b_\ell|$, m")
    ax.set_title(r"Free moments $b_\ell(k)$")
    ax.legend()
    return figure


def angular_orders(orders: "AngularOrders", k_per_m: np.ndarray, *, scattering_degree: int,
                   ax: "Axes | None" = None) -> "Figure":
    r"""Angular steps 5-6: :math:`|h_\ell|` of the three orders against :math:`\ell` at a few :math:`k`.

    Above the truncation :math:`L` of the scattering (dashed line) every
    order continues with the free ratios.

    Parameters
    ----------
    orders : lighthit.angular.AngularOrders
        Coefficients of :func:`lighthit.angular.angular_components` at the
        wave numbers ``k_per_m``.
    k_per_m : (K,) array
        A few wave numbers, 1/m.
    scattering_degree : int
        :math:`L`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.angular import angular_components
    >>> from lighthit.medium import synthetic_medium
    >>> k = np.array([0.1, 1.0])
    >>> orders = angular_components(k, 0.0, synthetic_medium(), scattering_degree=8,
    ...                             output_degree=20)
    >>> len(angular_orders(orders, k, scattering_degree=8).axes)
    1
    """
    figure, ax = new_axes(ax)
    ell = np.arange(orders.free.shape[1])
    styles = ("-", "--", ":")
    for i, wave_number in enumerate(k_per_m):
        for name, values, style in zip(ORDER_NAMES, orders, styles, strict=True):
            ax.plot(ell, np.abs(values[i]), linestyle=style, color=f"C{i}",
                    label=f"{name}, k = {wave_number:g} /m")
    ax.axvline(scattering_degree, color="0.5", linewidth=0.8, linestyle="-.")
    ax.set_yscale("log")
    ax.set_xlabel(r"Legendre degree $\ell$")
    ax.set_ylabel(r"$|h_\ell|$, m")
    ax.set_title("Angular coefficients by order")
    ax.legend(fontsize="small", ncol=len(k_per_m))
    return figure


def k_quadrature(quadrature: "KQuadrature", *, ax: "Axes | None" = None) -> "Figure":
    r"""Green step 1: weights :math:`w_k` of the integral over :math:`k`, with the taper above :math:`k_{max}/2`.

    Parameters
    ----------
    quadrature : lighthit.green.KQuadrature
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.green import SolverSettings
    >>> len(k_quadrature(SolverSettings.quick().quadrature()).axes)
    1
    """
    figure, ax = new_axes(ax)
    ax.plot(quadrature.k_per_m, quadrature.weight_per_m, marker=".", markersize=2, linewidth=0.6)
    ax.set_xlabel(r"wave number $k$, 1/m")
    ax.set_ylabel(r"weight $w_k$, 1/m")
    ax.set_title(r"Quadrature in $k$ with its taper")
    return figure


def k_integrand(weights: np.ndarray, multiple: np.ndarray, k_per_m: np.ndarray, *,
                radius_m: np.ndarray, ax: "Axes | None" = None) -> "Figure":
    r"""Green steps 2-3: contribution of each :math:`k` node to :math:`G_{\ge2}` at each detector.

    The curve of detector :math:`d` is
    :math:`\mathrm{Re}\sum_\ell W_{dk\ell}\, h^{(\ge2)}_\ell(k)`; its sum over
    :math:`k` is :math:`G_{\ge2}(\mathbf r_d)`. It oscillates with the period
    :math:`2\pi/r_d` of :math:`j_\ell(kr)`; each curve is divided by the
    largest magnitude of its terms.

    Parameters
    ----------
    weights : (D, K, J + 1) complex array
        :func:`lighthit.green.spatial_weights`.
    multiple : (K, >= J + 1) complex array
        :math:`h^{(\ge2)}_\ell(k)`.
    k_per_m : (K,) array
        Nodes, 1/m.
    radius_m : (D,) array
        Distances of the detectors, m.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.angular import angular_components
    >>> from lighthit.green import SolverSettings, spatial_weights
    >>> from lighthit.medium import synthetic_medium
    >>> nodes = SolverSettings.quick().quadrature()
    >>> weights = spatial_weights(nodes, radius_m=np.array([10.0]), cosine=None, output_degree=0)
    >>> orders = angular_components(nodes.k_per_m, 0.0, synthetic_medium(),
    ...                             scattering_degree=24, output_degree=0)
    >>> len(k_integrand(weights, orders.multiple, nodes.k_per_m, radius_m=np.array([10.0])).axes)
    1
    """
    figure, ax = new_axes(ax)
    degree = weights.shape[2]
    terms = np.einsum("dkj,kj->dk", weights, multiple[:, :degree]).real
    for d, radius in enumerate(radius_m):
        ax.plot(k_per_m, terms[d] / np.max(np.abs(terms[d])), linewidth=0.8,
                label=f"r = {radius:g} m")
    ax.axhline(0.0, color="0.5", linewidth=0.5)
    ax.set_xlabel(r"wave number $k$, 1/m")
    ax.set_ylabel("contribution to $G_{\\geq 2}$, scaled")
    ax.set_title(r"Inverse Fourier transform: the integrand in $k$")
    ax.legend()
    return figure


def first_order_rate(medium: "Medium", radius_m: float, *,
                     cosines: tuple[float | None, ...] = (None, -0.5, 0.5, 0.9),
                     excess_ns: np.ndarray | None = None,
                     ax: "Axes | None" = None) -> "Figure":
    r"""Green step 4: rate of order 1, :math:`d\Phi_1/dt`, against the time after the front.

    Directed photons at several cosines :math:`c = \hat r\cdot\hat s_0` and
    the isotropic flash (logarithmic peak at the front), with the full HG
    phase function (:func:`lighthit.single.single_scattering_rate`).

    Parameters
    ----------
    medium : lighthit.medium.Medium
    radius_m : float
        Distance of the detector, m.
    cosines : sequence of float or None
        ``None`` draws the isotropic flash.
    excess_ns : array, optional
        Times after the front, ns; 1e-3 to 300 ns by default.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> len(first_order_rate(synthetic_medium(), 20.0).axes)
    1
    """
    figure, ax = new_axes(ax)
    if excess_ns is None:
        excess_ns = np.geomspace(1e-3, 300.0, 300)
    front_ns = radius_m / medium.speed_m_per_ns
    for cosine in cosines:
        label = "isotropic flash" if cosine is None else f"directed, $c = {cosine:g}$"
        rate = single_scattering_rate(front_ns + excess_ns, radius_m=radius_m, cosine=cosine,
                                      medium=medium)
        ax.plot(excess_ns, rate, label=label)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"time after the front $t - r/v$, ns")
    ax.set_ylabel(r"$d\Phi_1/dt$, m$^{-2}$ ns$^{-1}$")
    ax.set_title(f"Order 1 at r = {radius_m:g} m")
    ax.legend()
    return figure


def spectrum(result: "GreenResult", *, ax: "Axes | None" = None) -> "Figure":
    r"""Green steps 3-5: :math:`|G_n(\omega)|` of the three orders at every detector of a solve.

    Colours are the detectors, line styles the orders; order 0 is absent for
    a directed photon.

    Parameters
    ----------
    result : lighthit.green.GreenResult
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.green import PointGreenSolver, SolverSettings
    >>> from lighthit.medium import synthetic_medium
    >>> result = PointGreenSolver(synthetic_medium(), SolverSettings.quick()).solve(
    ...     [0.0, 0.1], [[10.0, 0, 0], [20.0, 0, 0]], direction=None)
    >>> len(spectrum(result).axes)
    1
    """
    figure, ax = new_axes(ax)
    styles = ("-", "--", ":")
    for d, radius in enumerate(result.radii_m):
        for n, (name, style) in enumerate(zip(ORDER_NAMES, styles, strict=True)):
            values = np.abs(result.components[:, d, n])
            if np.any(values > 0):
                ax.plot(result.omega_per_ns, values, linestyle=style, color=f"C{d}",
                        label=f"{name}, r = {radius:g} m")
    ax.set_yscale("log")
    ax.set_xlabel(r"angular frequency $\omega$, rad/ns")
    ax.set_ylabel(r"$|G_n(\omega)|$, m$^{-2}$")
    source = "isotropic flash" if result.direction is None else "directed photon"
    ax.set_title(f"Green function in frequency, {source}")
    ax.legend(fontsize="small")
    return figure


def time_response(profile: "TimeProfile", radius_m: np.ndarray, *,
                  ax: "Axes | None" = None) -> "Figure":
    r"""Readout step 6: the three orders per ns against time, at every detector.

    Parameters
    ----------
    profile : lighthit.readout.TimeProfile
        Bins of :meth:`lighthit.green.GreenResult.readout`.
    radius_m : (D,) array
        Distances of the detectors, m (for the labels).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.green import PointGreenSolver, SolverSettings
    >>> from lighthit.medium import synthetic_medium
    >>> result = PointGreenSolver(synthetic_medium(), SolverSettings.quick()).solve(
    ...     np.linspace(0.0, 0.3, 7), [10.0, 0, 0], direction=None)
    >>> profile = result.readout(np.arange(0.0, 400.0, 5.0), 2.0)
    >>> len(time_response(profile, result.radii_m).axes)
    1
    """
    figure, ax = new_axes(ax)
    styles = ("-", "--", ":")
    width_ns = np.diff(profile.edges_ns)
    for d, radius in enumerate(radius_m):
        for n, (name, style) in enumerate(zip(ORDER_NAMES, styles, strict=True)):
            values = profile.components[d, :, n] / width_ns
            if np.any(values != 0):
                ax.step(profile.centers_ns, values, where="mid", linestyle=style,
                        color=f"C{d}", label=f"{name}, r = {radius:g} m")
    # linear within 1e-4 of the peak, so the small signed ringing stays visible
    peak = np.max(np.abs(profile.components) / width_ns[None, :, None])
    ax.set_yscale("symlog", linthresh=SYMLOG_FRACTION * peak if peak > 0 else 1.0)
    ax.set_xlabel("time after the emission, ns")
    ax.set_ylabel(r"light per ns, m$^{-2}$ ns$^{-1}$")
    ax.set_title(f"Green function in time, readout $\\sigma$ = {profile.sigma_ns:g} ns")
    ax.legend(fontsize="small")
    return figure


def media_comparison(profiles: dict[str, "TimeProfile"], radius_m: np.ndarray, *,
                     ax: "Axes | None" = None) -> "Figure":
    r"""Readout step 6 in several media: the sum of the orders per ns against time.

    Colours are the detectors, line styles the media.

    Parameters
    ----------
    profiles : dict of str to lighthit.readout.TimeProfile
        Bins of the same detectors and edges, by the name of the medium.
    radius_m : (D,) array
        Distances of the detectors, m (for the labels).
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from dataclasses import replace
    >>> from lighthit.green import PointGreenSolver, SolverSettings
    >>> from lighthit.medium import synthetic_medium
    >>> edges_ns = np.arange(0.0, 400.0, 5.0)
    >>> profiles = {}
    >>> for name, medium in (("g = 0.9", synthetic_medium()),
    ...                      ("g = 0.5", replace(synthetic_medium(), g=0.5))):
    ...     result = PointGreenSolver(medium, SolverSettings.quick()).solve(
    ...         np.linspace(0.0, 0.3, 7), [10.0, 0, 0], direction=None)
    ...     profiles[name] = result.readout(edges_ns, 2.0)
    >>> len(media_comparison(profiles, result.radii_m).axes)
    1
    """
    figure, ax = new_axes(ax)
    styles = ("-", "--", ":", "-.")
    for (name, profile), style in zip(profiles.items(), styles):
        for d, radius in enumerate(radius_m):
            ax.step(profile.centers_ns, profile.rate_per_m2_ns[d], where="mid", linestyle=style,
                    color=f"C{d}", label=f"{name}, r = {radius:g} m")
    # bins with signed ringing below zero are left out of the logarithmic axis
    ax.set_yscale("log", nonpositive="mask")
    ax.set_xlabel("time after the emission, ns")
    ax.set_ylabel(r"light per ns, m$^{-2}$ ns$^{-1}$")
    ax.set_title("Green function in time, all orders")
    ax.legend(fontsize="small")
    return figure
