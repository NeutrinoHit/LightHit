r"""Figures of the water model (:mod:`lighthit.medium`, :mod:`lighthit.model`) and of the OM response.

One function per step of the module docstrings:

==============================  ==================================================
step                            figure
==============================  ==================================================
medium 1. attenuation           :func:`attenuation_lengths`: :math:`1/\mu_a` and
                                :math:`1/\mu_s` against :math:`\lambda`
medium 2. scattering            :func:`phase_function`: Henyey-Greenstein
                                :math:`p(\cos\theta)` against :math:`\theta`;
                                :func:`phase_functions`: several functions,
                                :math:`p` and the share of the light scattered
                                by more than an angle
medium 3. refractive indices    :func:`refractive_indices`: :math:`n` and
                                :math:`n_g` against :math:`\lambda`
model 2. spectral quadrature    :func:`quadrature_nodes`: the nodes and weights
                                over the tables of the water
model 3. response of an OM      :func:`angular_acceptance`: :math:`a(\cos\eta)`;
                                :func:`spectral_efficiency`:
                                :math:`\varepsilon(\lambda)`
==============================  ==================================================
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..phase_functions import hg_phase
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..model import DetectorArray, SpectralMedium, WavelengthQuadrature
    from ..phase_functions import PhaseFunction

#: Number of points of a drawn curve.
CURVE_POINTS = 401

#: Smallest angle of :func:`phase_functions`, degrees: the core of the
#: Fournier-Forand function starts at 0.01.
LEAST_ANGLE_DEG = 0.01


def attenuation_lengths(medium: SpectralMedium, *, ax: Axes | None = None) -> Figure:
    r"""Absorption length :math:`1/\mu_a` and scattering length :math:`1/\mu_s` against the wavelength.

    Parameters
    ----------
    medium : lighthit.model.SpectralMedium
        The water; its table nodes are marked.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``, or a new one.

    Example
    -------
    >>> from lighthit.model import SpectralMedium
    >>> water = SpectralMedium(
    ...     wavelength_nm=[400., 500.], absorption_per_m=[0.04, 0.06],
    ...     scattering_per_m=[0.02, 0.02], phase_index=[1.34, 1.33], group_index=[1.38, 1.36])
    >>> attenuation_lengths(water).axes[0].get_title()
    'Absorption and scattering lengths'
    """
    figure, ax = new_axes(ax)
    wavelength_nm = medium.wavelength_nm
    ax.plot(wavelength_nm, 1.0 / medium.absorption_per_m, marker="o", markersize=3,
            label=r"absorption $1/\mu_a$")
    scattering = medium.scattering_per_m > 0
    ax.plot(wavelength_nm[scattering], 1.0 / medium.scattering_per_m[scattering],
            marker="s", markersize=3, label=r"scattering $1/\mu_s$")
    ax.set_xlabel(r"wavelength $\lambda$, nm")
    ax.set_ylabel("length, m")
    ax.set_title("Absorption and scattering lengths")
    ax.legend()
    return figure


def phase_function(g: float | Sequence[float], *, ax: Axes | None = None) -> Figure:
    r"""Henyey-Greenstein phase function :math:`p(\cos\theta)` per steradian against the angle.

    Parameters
    ----------
    g : float or sequence of float
        Anisotropy (or several); one curve each.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``, or a new one.

    Example
    -------
    >>> len(phase_function([0.0, 0.9]).axes[0].get_lines())
    3
    """
    figure, ax = new_axes(ax)
    theta_deg = np.linspace(0.0, 180.0, CURVE_POINTS)
    for value in np.atleast_1d(g):
        ax.plot(theta_deg, hg_phase(np.cos(np.radians(theta_deg)), float(value)),
                label=f"$g = {float(value):g}$")
    ax.axhline(1 / (4 * np.pi), color="0.5", linewidth=0.8, linestyle=":",
               label=r"isotropic $1/4\pi$")
    ax.set_yscale("log")
    ax.set_xlabel(r"scattering angle $\theta$, degrees")
    ax.set_ylabel(r"$p(\cos\theta)$, 1/sr")
    ax.set_title("Henyey-Greenstein phase function")
    ax.legend()
    return figure


def phase_functions(functions: Mapping[str, PhaseFunction]) -> Figure:
    r"""Phase functions on a logarithmic angle axis, and the light they scatter by more than an angle.

    Parameters
    ----------
    functions : mapping of str to PhaseFunction
        Labels and functions; one curve each in both panels.

    Returns
    -------
    matplotlib.figure.Figure
        Left :math:`p(\cos\theta)` per steradian; right the share
        :math:`u(\theta)` scattered by more than :math:`\theta`.

    Example
    -------
    >>> from lighthit.phase_functions import HenyeyGreenstein, Rayleigh
    >>> figure = phase_functions({"HG": HenyeyGreenstein(0.9), "Rayleigh": Rayleigh()})
    >>> [len(ax.get_lines()) for ax in figure.axes]
    [2, 2]
    """
    from matplotlib.figure import Figure

    figure = Figure(figsize=(10.0, 4.0), layout="constrained")
    density, share = figure.subplots(1, 2, sharex=True)
    theta_deg = np.geomspace(LEAST_ANGLE_DEG, 180.0, CURVE_POINTS)
    theta_rad = np.radians(theta_deg)
    for label, function in functions.items():
        density.plot(theta_deg, function.density(theta_rad), label=label)
        share.plot(theta_deg, function.share_beyond(theta_rad), label=label)
    density.set_yscale("log")
    density.set_ylabel(r"$p(\cos\theta)$, 1/sr")
    density.set_title("Phase functions")
    share.set_ylabel(r"share of the light beyond $\theta$")
    share.set_ylim(0.0, 1.02)
    share.set_title("Scattered by more than an angle")
    for ax in (density, share):
        ax.set_xscale("log")
        ax.set_xlabel(r"scattering angle $\theta$, degrees")
    density.legend()
    return figure


def refractive_indices(medium: SpectralMedium, *, ax: Axes | None = None) -> Figure:
    r"""Phase index :math:`n` and group index :math:`n_g = n - \lambda\, dn/d\lambda` against the wavelength.

    Parameters
    ----------
    medium : lighthit.model.SpectralMedium
        The water.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``, or a new one.

    Example
    -------
    >>> from lighthit.model import SpectralMedium
    >>> water = SpectralMedium(
    ...     wavelength_nm=[400., 500.], absorption_per_m=[0.04, 0.06],
    ...     scattering_per_m=[0.02, 0.02], phase_index=[1.34, 1.33], group_index=[1.38, 1.36])
    >>> refractive_indices(water).axes[0].get_title()
    'Phase and group index'
    """
    figure, ax = new_axes(ax)
    ax.plot(medium.wavelength_nm, medium.phase_index, marker="o", markersize=3,
            label=r"phase index $n$")
    ax.plot(medium.wavelength_nm, medium.group_index, marker="s", markersize=3,
            label=r"group index $n_g$")
    ax.set_xlabel(r"wavelength $\lambda$, nm")
    ax.set_ylabel("refractive index")
    ax.set_title("Phase and group index")
    ax.legend()
    return figure


def quadrature_nodes(quadrature: WavelengthQuadrature, medium: SpectralMedium, *,
                     ax: Axes | None = None) -> Figure:
    r"""Nodes :math:`\lambda_i` and weights :math:`w_i` of a spectral quadrature over the water tables.

    Parameters
    ----------
    quadrature : lighthit.model.WavelengthQuadrature
        The rule.
    medium : lighthit.model.SpectralMedium
        The water; its table wavelengths are drawn as thin lines.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``, or a new one.

    Example
    -------
    >>> from lighthit.model import SpectralMedium
    >>> water = SpectralMedium(
    ...     wavelength_nm=[400., 500.], absorption_per_m=[0.04, 0.06],
    ...     scattering_per_m=[0.02, 0.02], phase_index=[1.34, 1.33], group_index=[1.38, 1.36])
    >>> from lighthit.model import WavelengthQuadrature
    >>> rule = WavelengthQuadrature.gauss_legendre(400.0, 500.0, nodes=5)
    >>> quadrature_nodes(rule, water).axes[0].get_title()
    'Spectral quadrature, 5 nodes'
    """
    figure, ax = new_axes(ax)
    for wavelength in medium.wavelength_nm:
        ax.axvline(wavelength, color="0.85", linewidth=0.6)
    ax.stem(quadrature.wavelength_nm, quadrature.weight_nm, basefmt=" ")
    ax.set_xlabel(r"wavelength $\lambda_i$, nm")
    ax.set_ylabel(r"weight $w_i$, nm")
    ax.set_title(f"Spectral quadrature, {len(quadrature.wavelength_nm)} nodes")
    return figure


def angular_acceptance(detector: DetectorArray, *, ax: Axes | None = None) -> Figure:
    r"""Angular acceptance :math:`a(\cos\eta)` of the OMs against the head-on cosine.

    Parameters
    ----------
    detector : lighthit.model.DetectorArray
        The OMs.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``, or a new one.

    Example
    -------
    >>> from lighthit.model import DetectorArray
    >>> oms = DetectorArray(
    ...     positions_m=[[0., 0., 0.]], orientations=[[0., 0., -1.]], effective_area_m2=0.15,
    ...     angular_acceptance=lambda c: 0.5 * (1.0 + c),
    ...     spectral_efficiency=lambda w: np.full(len(w), 0.2))
    >>> angular_acceptance(oms).axes[0].get_lines()[0].get_ydata()[[0, -1]].tolist()
    [0.0, 1.0]
    """
    figure, ax = new_axes(ax)
    cosine = np.linspace(-1.0, 1.0, CURVE_POINTS)
    ax.plot(cosine, detector.angular_acceptance(cosine))
    ax.set_xlabel(r"head-on cosine $\cos\eta$ (+1: light hits the OM head on)")
    ax.set_ylabel(r"acceptance $a(\cos\eta)$")
    ax.set_title("Angular acceptance of an OM")
    return figure


def spectral_efficiency(detector: DetectorArray, wavelength_nm: Sequence[float], *,
                        ax: Axes | None = None) -> Figure:
    r"""Spectral efficiency :math:`\varepsilon(\lambda)` of the OMs.

    Parameters
    ----------
    detector : lighthit.model.DetectorArray
        The OMs.
    wavelength_nm : (2,) sequence
        First and last wavelength drawn, nm.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure
        The figure of ``ax``, or a new one.

    Example
    -------
    >>> from lighthit.model import DetectorArray
    >>> oms = DetectorArray(
    ...     positions_m=[[0., 0., 0.]], orientations=[[0., 0., -1.]], effective_area_m2=0.15,
    ...     angular_acceptance=lambda c: 0.5 * (1.0 + c),
    ...     spectral_efficiency=lambda w: np.full(len(w), 0.2))
    >>> spectral_efficiency(oms, (350.0, 600.0)).axes[0].get_lines()[0].get_xdata()[[0, -1]].tolist()
    [350.0, 600.0]
    """
    figure, ax = new_axes(ax)
    wavelength = np.linspace(float(wavelength_nm[0]), float(wavelength_nm[-1]), CURVE_POINTS)
    ax.plot(wavelength, detector.spectral_weight(wavelength))
    ax.set_xlabel(r"wavelength $\lambda$, nm")
    ax.set_ylabel(r"efficiency $\varepsilon(\lambda)$")
    ax.set_title("Spectral efficiency of an OM")
    return figure
