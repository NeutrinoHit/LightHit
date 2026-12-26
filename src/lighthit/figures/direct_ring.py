r"""Figures of the steps of :mod:`lighthit.direct_ring`.

One function per step of the method, with the step number of the module
docstring of :mod:`lighthit.direct_ring`:

==========================  ==================================================
step                        figure
==========================  ==================================================
2. candidate OMs            :func:`string_search`: the angle of every OM from
                            the step against height, the widened cone band and
                            the candidates of the string search
3, 4. cap and crossing      :func:`ring_on_cap`: the cap of the OM sphere and
                            the cones of the crossing interval
5. spectral integral        :func:`spectral_integrand`: :math:`dQ/d\lambda`
                            over the crossing interval
5. far limit                :func:`charge_against_distance`: the charge over
                            its closed-form far limit against :math:`r`
6. arrival time             :func:`arrival_times`: the time bins of one OM
7. direction spread         :func:`spread_density`: :math:`p(\alpha)` of a
                            spread cone for several :math:`\kappa`
7. narrow spread            :func:`chord_table`: the smeared chord
                            :math:`c(x, y)`
7. wide spread              :func:`sub_band_light`: the light of the
                            sub-bands of the spectrum against :math:`r`
8. bounds                   :func:`bounds_against_distance`: the charge and the
                            bound of a pair against :math:`r`
5, 7. ring across the cone  :func:`charge_against_angle`: charge of OMs
                            across the cone, sharp and spread
1-9. a shower at a cluster  :func:`cluster_charge`: charge of every OM of a
                            cluster, string by string
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..direct_ring import spread_cone_density
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..direct_ring import ChordTable, RingLight, RingSpectrum, SubBands

#: Wavelengths whose cones :func:`ring_on_cap` draws across the crossing interval.
CONES_ON_CAP = 7
#: Smallest charge of the colour scale of :func:`cluster_charge` over the largest one.
CHARGE_SCALE_RANGE = 1e-6


def ring_on_cap(spectrum: RingSpectrum, *, ax: Axes | None = None) -> Figure:
    r"""Steps 3-4: the cap of the OM sphere and the cones that cross it.

    In the plane of the step direction and the central ray, near the cap,
    the angle from the step is the horizontal axis. The cap is the circle of
    radius :math:`\rho` about :math:`\alpha`; the cone of wavelength
    :math:`\lambda` is the vertical line at :math:`\theta(\lambda)`, and its
    chord inside the cap is :math:`2\sqrt{\rho^2 - (\theta - \alpha)^2}`.
    ``CONES_ON_CAP`` cones are drawn over the crossing interval.

    Parameters
    ----------
    spectrum : lighthit.direct_ring.RingSpectrum
        One piece at one OM (:func:`lighthit.direct_ring.ring_spectrum`).
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax, size=(5.0, 5.0))
    alpha_deg, rho_deg = np.degrees(spectrum.alpha_rad), np.degrees(spectrum.rho_rad)
    around = np.linspace(0.0, 2.0 * np.pi, 361)
    ax.plot(alpha_deg + rho_deg * np.cos(around), rho_deg * np.sin(around), color="black",
            label=rf"cap, $\rho$ = {rho_deg:.2f} deg")
    ax.plot([alpha_deg], [0.0], "k+", label=rf"central ray, $\alpha$ = {alpha_deg:.2f} deg")
    if len(spectrum.wavelength_nm):
        picks = np.linspace(0, len(spectrum.wavelength_nm) - 1, CONES_ON_CAP).astype(int)
        from matplotlib import colormaps
        colors = colormaps["viridis"](np.linspace(0.0, 1.0, CONES_ON_CAP))
        for color, i in zip(colors, picks):
            theta_deg = np.degrees(spectrum.cone_angle_rad[i])
            half_chord = np.sqrt(max(rho_deg ** 2 - (theta_deg - alpha_deg) ** 2, 0.0))
            ax.plot([theta_deg, theta_deg], [-half_chord, half_chord], color=color,
                    label=rf"$\lambda$ = {spectrum.wavelength_nm[i]:.0f} nm")
    ax.set_aspect("equal")
    ax.set_xlabel("angle from the step, deg")
    ax.set_ylabel("across, deg")
    ax.set_title("Cones of the crossing interval on the cap")
    ax.legend(fontsize="small", loc="upper left", bbox_to_anchor=(1.0, 1.0))
    return figure


def spectral_integrand(spectrum: RingSpectrum, *, ax: Axes | None = None) -> Figure:
    r"""Step 5: the charge per nm over the crossing interval.

    .. math::
        \frac{dQ}{d\lambda} = P\, S\,\varepsilon g\, e^{-\mu_t r}\,
        \frac{\sqrt{\rho^2 - (\theta - \alpha)^2}}{\sin\theta};

    its integral is the charge of the pair. Where the edge of the cap sets
    an end of the interval, the chord goes to zero there as a square root;
    an OM near the step takes in the whole band, and the interval is the
    wavelength range.

    Parameters
    ----------
    spectrum : lighthit.direct_ring.RingSpectrum
        One piece at one OM.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax)
    charge_pe = np.trapezoid(spectrum.charge_per_nm, spectrum.wavelength_nm) if len(spectrum.wavelength_nm) else 0.0
    ax.plot(spectrum.wavelength_nm, spectrum.charge_per_nm, label=f"Q = {charge_pe:.4g} pe")
    for edge_nm, name in ((spectrum.lambda_a_nm, r"$\lambda_a$"), (spectrum.lambda_b_nm, r"$\lambda_b$")):
        ax.axvline(edge_nm, color="gray", linestyle=":")
        ax.annotate(name, (edge_nm, 0.0), textcoords="offset points", xytext=(3, 3))
    ax.set_xlabel(r"$\lambda$, nm")
    ax.set_ylabel(r"$dQ/d\lambda$, pe/nm")
    ax.set_title("Spectral integrand of the ring")
    ax.legend()
    return figure


def charge_against_distance(distance_m: np.ndarray, light: RingLight, central_ray_pe: np.ndarray, *,
                            ax: Axes | None = None) -> Figure:
    r"""Step 5, far limit: the charge of OMs along one direction over the central ray.

    For :math:`\rho \to 0` the charge tends to that of the central ray,
    :math:`Q_\infty = \frac{dN}{d\Omega}(\alpha)\, A\, a\, \varepsilon\, g\, e^{-\mu_t r}/r^2`
    (:func:`lighthit.direct_ring.central_ray_charge`), so :math:`Q/Q_\infty`
    tends to 1 far from the step; near it the cap is wider than the cone band.

    Parameters
    ----------
    distance_m : (J,) array
        Distance of every OM from the step, m.
    light : lighthit.direct_ring.RingLight
        The ring at these OMs.
    central_ray_pe : (J,) array
        :math:`Q_\infty` of every OM, pe; the OMs off the cone band (0) are left out.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax)
    on_cone = central_ray_pe > 0
    ax.plot(distance_m[on_cone], light.charge_pe[on_cone] / central_ray_pe[on_cone], marker="o", label="ring")
    ax.axhline(1.0, color="gray", linestyle=":", label=r"central ray, $Q_\infty$")
    ax.set_xscale("log")
    ax.set_xlabel("$r$, m")
    ax.set_ylabel(r"$Q/Q_\infty$")
    ax.set_title("Charge against distance: the far limit")
    ax.legend()
    return figure


def near_field(distance_radii: np.ndarray, ring_over_rays: np.ndarray, *, near_radii: float,
               ax: Axes | None = None) -> Figure:
    r"""Step 5 near an OM: the charge of the ring over that of the rays.

    The ring takes the cap of the OM flat and its rays parallel; the pairs closer
    than ``RingConfig.near_radii`` sphere radii are integrated ray by ray.

    Parameters
    ----------
    distance_radii : (J,) array
        Distance :math:`r/R` of the OMs from the step, sphere radii.
    ring_over_rays : (J,) array
        Charge of the ring over the charge of the rays, summed over the OMs at
        this distance.
    near_radii : float
        Distance below which the package takes the rays, sphere radii.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax)
    ax.plot(distance_radii, ring_over_rays, marker="o", label="ring over rays")
    ax.axhline(1.0, color="gray", linestyle=":")
    ax.axvline(near_radii, color="gray", linestyle="--", label="rays to the left, ring to the right")
    ax.set_xscale("log")
    ax.set_xlabel("$r/R$")
    ax.set_ylabel("charge of the ring over the rays")
    ax.set_title("Near an OM: the ring against the rays")
    ax.legend()
    return figure


def arrival_times(light: RingLight, edges_ns: np.ndarray, om_index: int, *, ax: Axes | None = None) -> Figure:
    r"""Step 6: the time bins of one OM.

    Each wavelength arrives at :math:`t_e + r/v_g(\lambda)`; the light that
    enters the glass before the start of its bin goes to the bin before.

    Parameters
    ----------
    light : lighthit.direct_ring.RingLight
        The ring at the OMs.
    edges_ns : (B + 1,) array
        Bin edges relative to the origin of the OM, ns.
    om_index : int
        The OM.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax)
    bins_pe = light.bins_pe[om_index]
    ax.stairs(bins_pe, edges_ns, fill=True, alpha=0.6, label=f"Q = {light.charge_pe[om_index]:.4g} pe")
    lit = np.flatnonzero(bins_pe > 0)
    if len(lit):
        ax.set_xlim(edges_ns[max(lit[0] - 3, 0)], edges_ns[min(lit[-1] + 4, len(edges_ns) - 1)])
    ax.set_xlabel("time from the origin of the OM, ns")
    ax.set_ylabel("charge per bin, pe")
    ax.set_title(f"Arrival time at OM {om_index}")
    ax.legend()
    return figure


def spread_density(kappas: list[float], theta_rad: float, *, ax: Axes | None = None) -> Figure:
    r"""Step 7: photon directions per sr of a cone with a spread direction.

    .. math::
        p(\alpha) = \frac{\kappa}{4\pi\sinh\kappa}\, e^{\kappa\cos\alpha\cos\theta}
                    I_0(\kappa\sin\alpha\sin\theta)

    for each :math:`\kappa` (:func:`lighthit.direct_ring.spread_cone_density`);
    the sharp cone is :math:`\delta(\cos\alpha - \cos\theta)/(2\pi)`.

    Parameters
    ----------
    kappas : list of float
        Concentrations of the direction spread.
    theta_rad : float
        Cone angle :math:`\theta`, rad.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax)
    alpha_rad = np.linspace(0.0, np.pi, 1801)
    highest = 0.0
    for kappa in kappas:
        density = np.array([spread_cone_density(float(kappa), float(a), float(theta_rad)) for a in alpha_rad])
        highest = max(highest, density.max())
        ax.plot(np.degrees(alpha_rad), density, label=rf"$\kappa$ = {kappa:g}")
    ax.axvline(np.degrees(theta_rad), color="gray", linestyle=":", label=r"sharp cone $\theta$")
    ax.set_yscale("log")
    # four decades below the highest density show the tails
    ax.set_ylim(1e-4 * highest, 2.0 * highest)
    ax.set_xlabel(r"$\alpha$ from the step, deg")
    ax.set_ylabel(r"$p(\alpha)$, 1/sr")
    ax.set_title("Cone with a spread direction")
    ax.legend()
    return figure


def chord_table(table: ChordTable, *, rows: int = 6, ax: Axes | None = None) -> Figure:
    r"""Step 7, narrow spread: the chord of the unit cap smeared by a Gaussian.

    .. math::
        c(x, y) = \int_{-1}^{1} \sqrt{1 - t^2}\, N(t - x; y)\, dt

    against the offset :math:`x` of the cone from the cap centre, for
    ``rows`` spreads :math:`y` of the table; :math:`y \to 0` is the sharp
    chord :math:`\sqrt{1 - x^2}`.

    Parameters
    ----------
    table : lighthit.direct_ring.ChordTable
        The table (:func:`lighthit.direct_ring.band_table`).
    rows : int
        How many rows to draw, spread evenly over the table; six keep the
        curves apart.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax)
    count, columns = table.values.shape
    x_sharp = np.linspace(0.0, 1.0, 201)
    ax.plot(x_sharp, np.sqrt(1.0 - x_sharp ** 2), color="black", linestyle="--", label=r"sharp, $y = 0$")
    for row in np.linspace(0, count - 1, rows).astype(int):
        y = table.y0 * np.exp(row * table.log_step)
        x = np.linspace(0.0, 1.0 + table.x_over_sigmas * y, columns)
        ax.plot(x, table.values[row], label=f"$y$ = {y:.3g}")
    ax.set_xlim(0.0, 3.0)
    ax.set_xlabel(r"$x = (\theta - \alpha)/\rho$")
    ax.set_ylabel(r"$c(x, y)$")
    ax.set_title("Smeared chord of the cap")
    ax.legend(fontsize="small")
    return figure


def string_search(positions_m: np.ndarray, string_id: np.ndarray, point_m: np.ndarray, direction: np.ndarray, *,
                  band_rad: tuple[float, float], candidates: np.ndarray, ax: Axes | None = None) -> Figure:
    r"""Step 2: the candidate OMs of a piece, found string by string.

    Every OM at its angle :math:`\psi` from the step direction against its
    height; the OMs of one string lie on one curve. The cone band
    :math:`[\theta_{min}, \theta_{max}]` is shaded. The string search
    (:func:`lighthit.direct_ring.candidate_oms`) widens the band by the angle
    of an OM sphere about each string line and keeps the OMs within the
    height intervals where the line crosses it: the filled markers.

    Parameters
    ----------
    positions_m : (J, 3) array
        OM centres, m.
    string_id : (J,) int array
        String of every OM.
    point_m, direction : (3,) arrays
        Emission point (m) and unit direction of the piece.
    band_rad : (float, float)
        :math:`\theta_{min}, \theta_{max}`, rad.
    candidates : (C,) int array
        The OMs the search returned.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax, size=(7.0, 5.0))
    to_om = positions_m - np.asarray(point_m, float)
    psi = np.degrees(np.arccos(np.clip(to_om @ direction / np.linalg.norm(to_om, axis=1), -1.0, 1.0)))
    chosen = np.zeros(len(positions_m), bool)
    chosen[np.asarray(candidates, int)] = True
    ax.axvspan(*np.degrees(band_rad), color="gold", alpha=0.4, label="cone band")
    for k, string in enumerate(np.unique(string_id)):
        on = string_id == string
        color = f"C{k % 10}"
        ax.plot(psi[on], positions_m[on, 2], color=color, linewidth=0.6)
        ax.scatter(psi[on & chosen], positions_m[on & chosen, 2], color=color, s=22)
        ax.scatter(psi[on & ~chosen], positions_m[on & ~chosen, 2], facecolors="none", edgecolors=color, s=10)
    ax.set_xlabel(r"angle $\psi$ of the OM from the step, deg")
    ax.set_ylabel("$z$, m")
    ax.set_title(f"String search: {chosen.sum()} of {len(chosen)} OMs tested")
    ax.legend()
    return figure


def sub_band_light(bands: SubBands, edges_nm: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Step 7, wide spread: the light of each sub-band of the spectrum against distance.

    .. math::
        L_{0k}(r) = \int_k \frac{\varepsilon g\, e^{-\mu_t r}}{\lambda^2}\, d\lambda

    (:func:`lighthit.direct_ring.sub_band_tables`), one curve per band with
    its light-weighted phase index :math:`n_k`; the sum over the bands is
    the dashed curve.

    Parameters
    ----------
    bands : lighthit.direct_ring.SubBands
        The tables.
    edges_nm : (K + 1,) array
        Wavelength edges of the bands, nm.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax)
    r_m = bands.dr_m * np.arange(bands.light0.shape[1])
    for k in range(len(bands.n)):
        ax.plot(r_m, bands.light0[k], label=f"{edges_nm[k]:.0f}-{edges_nm[k + 1]:.0f} nm, $n_k$ = {bands.n[k]:.4f}")
    ax.plot(r_m, bands.light0[-1], color="black", linestyle="--", label="all bands")
    ax.set_yscale("log")
    ax.set_xlabel("$r$, m")
    ax.set_ylabel(r"$L_{0k}(r)$, 1/nm")
    ax.set_title("Light of the sub-bands against distance")
    ax.legend(fontsize="small")
    return figure


def bounds_against_distance(distance_m: np.ndarray, charge_pe: np.ndarray, bound_pe: np.ndarray, *,
                            tolerance_pe: float, ax: Axes | None = None) -> Figure:
    r"""Step 8: the charge of a pair and its bound against distance.

    A pair is skipped when its bound falls below ``pair_tolerance_pe``; the
    bound of a sharp pair,
    :math:`P\rho\, w_0 \max(\varepsilon g/\lambda^2)\, e^{-\mu_{min} r}
    (\lambda_b - \lambda_a)/\sin\theta_{min}`, stays above its charge.

    Parameters
    ----------
    distance_m : (J,) array
        Distance of every OM from the piece, m.
    charge_pe, bound_pe : (J,) arrays
        Charge and bound of every pair, pe.
    tolerance_pe : float
        ``pair_tolerance_pe``.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax)
    ax.plot(distance_m, charge_pe, marker="o", label="charge")
    ax.plot(distance_m, bound_pe, marker="s", label="bound")
    ax.axhline(tolerance_pe, color="gray", linestyle=":", label="pair_tolerance_pe")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$r$, m")
    ax.set_ylabel("pe")
    ax.set_title("Bound of a pair")
    ax.legend()
    return figure


def charge_against_angle(alpha_rad: np.ndarray, charges_pe: dict[str, np.ndarray], *,
                         ax: Axes | None = None) -> Figure:
    r"""Steps 5 and 7: charge of OMs at one distance across the cone.

    A sharp ring lights the OMs whose cap the cone band
    :math:`[\theta_{min}, \theta_{max}]` crosses; a spread direction
    spreads the same light over a wider range of angles.

    Parameters
    ----------
    alpha_rad : (J,) array
        Angle :math:`\alpha` of every OM from the step, rad.
    charges_pe : dict of str to (J,) array
        Charge of the OMs for each case (label to charge, pe).
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax)
    for label, charge_pe in charges_pe.items():
        ax.plot(np.degrees(alpha_rad), charge_pe, label=label)
    ax.set_yscale("log")
    ax.set_xlabel(r"$\alpha$ of the OM, deg")
    ax.set_ylabel("charge, pe")
    ax.set_title("Charge across the cone")
    ax.legend()
    return figure


def cluster_charge(positions_m: np.ndarray, string_id: np.ndarray, light: RingLight, *,
                   ax: Axes | None = None) -> Figure:
    """Steps 1-9: charge of every OM of a cluster, string by string against depth.

    Parameters
    ----------
    positions_m : (J, 3) array
        OM centres, m.
    string_id : (J,) int array
        String of every OM.
    light : lighthit.direct_ring.RingLight
        The ring at these OMs.
    ax : matplotlib axes, optional
        Where to draw; new axes if omitted.

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``.
    """
    figure, ax = new_axes(ax, size=(7.0, 5.0))
    strings = np.unique(string_id)
    column = np.searchsorted(strings, string_id)
    lit = light.charge_pe > 0
    ax.scatter(column[~lit], positions_m[~lit, 2], s=6, color="lightgray")
    from matplotlib.colors import LogNorm
    largest_pe = light.charge_pe.max(initial=np.finfo(float).tiny)
    points = ax.scatter(column[lit], positions_m[lit, 2], c=light.charge_pe[lit], s=24, cmap="viridis",
                        norm=LogNorm(CHARGE_SCALE_RANGE * largest_pe, largest_pe))
    figure.colorbar(points, ax=ax, label="charge, pe")
    ax.set_xticks(np.arange(len(strings)), [str(s) for s in strings])
    ax.set_xlabel("string")
    ax.set_ylabel("$z$, m")
    ax.set_title(f"Direct light at the cluster: {light.charge_pe.sum():.4g} pe")
    return figure
