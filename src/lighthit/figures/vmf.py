r"""Figures of the von Mises-Fisher distribution (:mod:`lighthit.vmf`).

=========================  ======================================================
step                       figure
=========================  ======================================================
1. density, 6. sampling    :func:`densities`: :math:`f(\alpha)` for several
                           :math:`\kappa`, with a histogram of sampled angles
5. Legendre coefficients   :func:`legendre_coefficients`: :math:`A_\ell(\kappa)`
                           for several :math:`\ell`
=========================  ======================================================
"""
from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from .. import vmf
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

#: Number of points of a drawn curve.
CURVE_POINTS = 721


def densities(kappas: Sequence[float], *, samples: int = 0, seed: int = 0,
              ax: Axes | None = None) -> Figure:
    r"""Density per steradian :math:`f(\alpha)` against the angle, for several concentrations.

    The angle is drawn on a logarithmic axis from 0.01 to 180 degrees, so that
    the narrow peaks of large :math:`\kappa` are seen next to the wide ones.

    Parameters
    ----------
    kappas : sequence of float
        Concentrations :math:`\kappa > 0`; one curve each.
    samples : int
        If positive, the angles of this many directions sampled with
        :func:`lighthit.vmf.sample_cosine` are histogrammed for each
        :math:`\kappa`, as a density per steradian, over the curve.
    seed : int
        Seed of the uniform numbers.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``, or a new one.

    Example
    -------
    Two curves, two histograms and the isotropic line:

    >>> len(densities([1.0, 100.0], samples=1000).axes[0].get_lines())
    5
    """
    figure, ax = new_axes(ax)
    alpha_deg = np.geomspace(1e-2, 180.0, CURVE_POINTS)
    edges_deg = np.geomspace(1e-2, 180.0, 81)
    rng = np.random.default_rng(seed)
    peak = 1 / (4 * np.pi)
    for kappa in kappas:
        density = np.exp(vmf.log_density(kappa, np.cos(np.radians(alpha_deg))))
        peak = max(peak, float(density.max()))
        line, = ax.plot(alpha_deg, density, label=fr"$\kappa = {kappa:g}$")
        if samples > 0:
            alpha = np.degrees(np.arccos(vmf.sample_cosine(kappa, rng.random(samples))))
            counts, _ = np.histogram(alpha, edges_deg)
            # a bin of angles covers the solid angle 2 pi (cos alpha_low - cos alpha_high)
            solid_angle = 2 * np.pi * -np.diff(np.cos(np.radians(edges_deg)))
            per_sr = counts / (samples * solid_angle)
            filled = counts > 0
            centre_deg = np.sqrt(edges_deg[1:] * edges_deg[:-1])
            ax.plot(centre_deg[filled], per_sr[filled], linestyle="none", marker=".",
                    markersize=4, color=line.get_color())
    ax.axhline(1 / (4 * np.pi), color="0.5", linewidth=0.8, linestyle=":",
               label=r"isotropic $1/4\pi$")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(1e-4, 3 * peak)
    ax.set_xlabel(r"angle $\alpha$ to the mean direction, degrees")
    ax.set_ylabel(r"$f(\alpha)$, 1/sr")
    ax.set_title("von Mises-Fisher density")
    ax.legend(loc="lower left")
    return figure


def legendre_coefficients(degrees: Sequence[int], *,
                          kappa_range: tuple[float, float] = (1e-2, 1e4),
                          ax: Axes | None = None) -> Figure:
    r"""Legendre coefficients :math:`A_\ell(\kappa) = \langle P_\ell(\cos\alpha)\rangle` against :math:`\kappa`.

    Parameters
    ----------
    degrees : sequence of int
        Degrees :math:`\ell \ge 1`; one curve each.
    kappa_range : (float, float)
        Range of :math:`\kappa`, drawn on a logarithmic axis. The default
        spans the nearly isotropic (:math:`A_\ell \approx 0`) and the nearly
        sharp (:math:`A_\ell \approx 1`) ends for :math:`\ell \le 20`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``, or a new one.

    Example
    -------
    >>> line = legendre_coefficients([1, 2]).axes[0].get_lines()[0]
    >>> round(float(line.get_ydata()[-1]), 4)
    0.9999
    """
    figure, ax = new_axes(ax)
    kappa = np.geomspace(*kappa_range, CURVE_POINTS)
    coefficients = vmf.legendre(kappa, max(degrees))
    for ell in degrees:
        ax.plot(kappa, coefficients[ell], label=fr"$\ell = {ell}$")
    ax.set_xscale("log")
    ax.set_xlabel(r"concentration $\kappa$")
    ax.set_ylabel(r"$A_\ell(\kappa)$")
    ax.set_title("Legendre coefficients of the vMF distribution")
    ax.legend()
    return figure
