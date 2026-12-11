r"""Figures of the water model (:mod:`lighthit.medium`, :mod:`lighthit.model`) and of the OM response.

One function per step of the module docstrings:

==============================  ==================================================
step                            figure
==============================  ==================================================
medium 1. attenuation           :func:`attenuation_lengths`: :math:`1/\mu_a` and
                                :math:`1/\mu_s` against :math:`\lambda`
medium 2. scattering            :func:`phase_function`: Henyey-Greenstein
                                :math:`p(\cos\theta)` against :math:`\theta`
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

import numpy as np

from ..single import hg_phase
from . import new_axes

#: Number of points of a drawn curve.
CURVE_POINTS = 401


def attenuation_lengths(medium, *, ax=None):
    r"""Absorption length :math:`1/\mu_a` and scattering length :math:`1/\mu_s` against the wavelength.

    Parameters
    ----------
    medium : lighthit.model.SpectralMedium
        The water; its table nodes are marked.
    ax : matplotlib axes, optional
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


def phase_function(g, *, ax=None):
    r"""Henyey-Greenstein phase function :math:`p(\cos\theta)` per steradian against the angle.

    Parameters
    ----------
    g : float or sequence of float
        Anisotropy (or several); one curve each.
    ax : matplotlib axes, optional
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


def refractive_indices(medium, *, ax=None):
    r"""Phase index :math:`n` and group index :math:`n_g = n - \lambda\, dn/d\lambda` against the wavelength.

    Parameters
    ----------
    medium : lighthit.model.SpectralMedium
        The water.
    ax : matplotlib axes, optional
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


def quadrature_nodes(quadrature, medium, *, ax=None):
    r"""Nodes :math:`\lambda_i` and weights :math:`w_i` of a spectral quadrature over the water tables.

    Parameters
    ----------
    quadrature : lighthit.model.WavelengthQuadrature
        The rule.
    medium : lighthit.model.SpectralMedium
        The water; its table wavelengths are drawn as thin lines.
    ax : matplotlib axes, optional
    """
    figure, ax = new_axes(ax)
    for wavelength in medium.wavelength_nm:
        ax.axvline(wavelength, color="0.85", linewidth=0.6)
    ax.stem(quadrature.wavelength_nm, quadrature.weight_nm, basefmt=" ")
    ax.set_xlabel(r"wavelength $\lambda_i$, nm")
    ax.set_ylabel(r"weight $w_i$, nm")
    ax.set_title(f"Spectral quadrature, {len(quadrature.wavelength_nm)} nodes")
    return figure


def angular_acceptance(detector, *, ax=None):
    r"""Angular acceptance :math:`a(\cos\eta)` of the OMs against the head-on cosine.

    Parameters
    ----------
    detector : lighthit.model.DetectorArray
        The OMs.
    ax : matplotlib axes, optional
    """
    figure, ax = new_axes(ax)
    cosine = np.linspace(-1.0, 1.0, CURVE_POINTS)
    ax.plot(cosine, detector.angular_acceptance(cosine))
    ax.set_xlabel(r"head-on cosine $\cos\eta$ (+1: light hits the OM head on)")
    ax.set_ylabel(r"acceptance $a(\cos\eta)$")
    ax.set_title("Angular acceptance of an OM")
    return figure


def spectral_efficiency(detector, wavelength_nm, *, ax=None):
    r"""Spectral efficiency :math:`\varepsilon(\lambda)` of the OMs.

    Parameters
    ----------
    detector : lighthit.model.DetectorArray
        The OMs.
    wavelength_nm : (2,) sequence
        First and last wavelength drawn, nm.
    ax : matplotlib axes, optional
    """
    figure, ax = new_axes(ax)
    wavelength = np.linspace(float(wavelength_nm[0]), float(wavelength_nm[-1]), CURVE_POINTS)
    ax.plot(wavelength, detector.spectral_weight(wavelength))
    ax.set_xlabel(r"wavelength $\lambda$, nm")
    ax.set_ylabel(r"efficiency $\varepsilon(\lambda)$")
    ax.set_title("Spectral efficiency of an OM")
    return figure
