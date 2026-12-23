r"""Angular laws of a point light source: how a laser with a diffuser shines.

Why
---
A calibration laser sends its light through a diffuser, and the diffuser sets
the brightness of the source in every direction. The law is given by a
formula or by a measurement in the laboratory, is seldom isotropic and may
have a sharp edge: a flat diffuser gives no light backwards. A density on the
sphere around an axis is the same mathematical object as a phase function, so
the laws of this module share the interface of
:class:`lighthit.phase_functions.PhaseFunction`: density, Legendre
coefficients, shares. Every phase function can serve as an emission law;
``HenyeyGreenstein(0.0)`` is the isotropic source.

Notation
--------
=========================  =============================  ======================
symbol                     name in the code               unit
=========================  =============================  ======================
:math:`\theta`             ``angle_rad``, from the axis   rad
                           of the source
:math:`f(\theta)`          ``density``                    1/sr
:math:`h(\theta)`          relative brightness, not       any
                           normalised
:math:`f_\ell`             ``legendre_coefficients``      1
:math:`\sigma`             ``width_deg``                  degrees
:math:`\theta_{1/2}`       ``half_light_rad``, the cone   rad
                           of this half-angle holds half
                           of the light
=========================  =============================  ======================

Method
------
1. **Normalisation.** Every law is divided by its integral over the sphere,

   .. math::
       f(\theta) = \frac{h(\theta)}{2\pi\int_0^\pi h\,\sin\theta\,d\theta},

   so that :math:`N f` photons per steradian leave a source of :math:`N`
   photons (:func:`brightness_integral`).
2. **Laws.** :class:`LambertianEmission`, a flat matte diffuser:
   :math:`f = \cos\theta/\pi` in front, nothing behind.
   :class:`GaussianEmission`: :math:`h = e^{-\theta^2/2\sigma^2}`.
   :class:`EmissionTable`: measured brightness, linear between the angles.
   :class:`EmissionFunction`: any function of the angle.
3. **Harmonics.** The series about the axis :math:`\hat a`,

   .. math::
       f = \sum_\ell \frac{2\ell + 1}{4\pi} f_\ell\,P_\ell(\hat a\cdot\hat\Omega),
       \qquad f_\ell = 2\pi\int_{-1}^{1} f\,P_\ell\,d\cos\theta ,

   comes from the quadrature of :func:`lighthit.phase_functions.angle_rule`,
   whose panels end at the edges of the law (``angle_breaks``).
4. **Compiled loops** take a law as an :class:`EmissionNodes`
   (:func:`emission_nodes`): the density on equal steps of the angle.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from .phase_functions import PhaseFunction, angle_rule

__all__ = ["LambertianEmission", "GaussianEmission", "EmissionTable", "EmissionFunction", "EmissionNodes",
           "emission_nodes", "brightness_integral"]

#: Equal steps of the angle in :class:`EmissionNodes`. One step is 0.022
#: degrees; the line between two nodes misses a Gaussian of width 1 degree by
#: at most :math:`(0.022)^2/8 = 6\cdot10^{-5}` of its maximum.
ANGLE_STEPS = 8192


class EmissionNodes(NamedTuple):
    """An emission law as the compiled loops take it."""

    density_per_sr: np.ndarray    #: f on equal steps of the angle from 0 to pi, (K,), 1/sr
    breaks_rad: np.ndarray        #: angles at which f has an edge or a kink, (E,), rad
    half_light_rad: float         #: half-angle of the cone with half of the light, rad


class _NormalisedEmission(PhaseFunction):
    """A law known up to a factor: the classes give :meth:`brightness`."""

    def brightness(self, angle_rad: np.ndarray) -> np.ndarray:
        r"""Relative brightness :math:`h` at the angles :math:`\theta`."""
        raise NotImplementedError

    def density(self, angle_rad: ArrayLike) -> np.ndarray:
        r""":math:`f(\theta)`, 1/sr (step 1)."""
        return self.brightness(np.asarray(angle_rad, float)) / brightness_integral(self)


@dataclass(frozen=True)
class LambertianEmission(PhaseFunction):
    r"""A flat matte diffuser: :math:`f = \cos\theta/\pi` in front of it, nothing behind.

    Example
    -------
    The mean cosine is :math:`2\int_0^1 \mu^2 d\mu = 2/3`:

    >>> diffuser = LambertianEmission()
    >>> round(diffuser.mean_cosine, 12), round(float(diffuser.density(0.0)) * np.pi, 12)
    (0.666666666667, 1.0)
    """

    def density(self, angle_rad):
        return np.maximum(np.cos(np.asarray(angle_rad, float)), 0.0) / np.pi

    def record(self):
        return {"kind": "lambertian-emission"}

    def angle_breaks(self):
        return np.array([np.pi / 2])


@dataclass(frozen=True)
class GaussianEmission(_NormalisedEmission):
    r"""A cone of light: :math:`f \propto e^{-\theta^2/2\sigma^2}`.

    Attributes
    ----------
    width_deg : float
        :math:`\sigma`, degrees.

    Example
    -------
    A narrow cone is a Gaussian on the plane, :math:`f(0) = 1/2\pi\sigma^2`:

    >>> cone = GaussianEmission(width_deg=1.0)
    >>> round(float(cone.density(0.0) * 2 * np.pi * np.radians(1.0) ** 2), 3)
    1.0
    """
    width_deg: float

    def __post_init__(self):
        if not np.isfinite(self.width_deg) or self.width_deg <= 0:
            raise ValueError("width_deg must be positive")

    def brightness(self, angle_rad):
        return np.exp(-0.5 * (angle_rad / np.radians(self.width_deg)) ** 2)

    def record(self):
        return {"kind": "gaussian-emission", "width_deg": float(self.width_deg)}


@dataclass(frozen=True)
class EmissionTable(_NormalisedEmission):
    """Measured brightness of a diffuser, linear between the angles.

    Before the first angle and after the last one the end values continue.

    Attributes
    ----------
    angle_deg : tuple of float
        Angles to the axis, increasing, 0 to 180 degrees.
    relative : tuple of float
        Brightness at the angles in any unit, nonnegative.

    Example
    -------
    Light of one brightness inside 60 degrees fills the solid angle
    :math:`2\\pi(1 - \\cos 60^\\circ) = \\pi`:

    >>> lamp = EmissionTable(angle_deg=(0.0, 60.0, 60.001, 180.0), relative=(5.0, 5.0, 0.0, 0.0))
    >>> round(float(lamp.density(0.3)) * np.pi, 4)
    1.0
    """
    angle_deg: tuple[float, ...]
    relative: tuple[float, ...]

    def __post_init__(self):
        angle = np.asarray(self.angle_deg, float)
        values = np.asarray(self.relative, float)
        if angle.ndim != 1 or len(angle) < 2 or angle.shape != values.shape:
            raise ValueError("angle_deg and relative must be lists of one length, two values or more")
        if np.any(np.diff(angle) <= 0) or angle[0] < 0 or angle[-1] > 180:
            raise ValueError("angle_deg must increase from 0 to 180 degrees")
        if not np.isfinite(values).all() or np.any(values < 0) or not np.any(values > 0):
            raise ValueError("relative must be nonnegative and not all zero")
        object.__setattr__(self, "angle_deg", tuple(angle.tolist()))
        object.__setattr__(self, "relative", tuple(values.tolist()))

    def brightness(self, angle_rad):
        return np.interp(np.degrees(angle_rad), self.angle_deg, self.relative)

    def record(self):
        return {"kind": "emission-table", "angle_deg": list(self.angle_deg), "relative": list(self.relative)}

    def angle_breaks(self):
        return np.radians(self.angle_deg)


@dataclass(frozen=True)
class EmissionFunction(_NormalisedEmission):
    r"""Any law: a function of the angle to the axis.

    Attributes
    ----------
    function : callable
        Relative brightness, nonnegative, for an array of angles in rad.
    breaks_deg : tuple of float
        Angles at which the function has an edge or a kink, degrees.

    Example
    -------
    A diffuser that is twice as bright along the axis as across it,
    :math:`h = 1 + \cos^2\theta`, has :math:`\int h\,d\Omega = 16\pi/3`:

    >>> diffuser = EmissionFunction(lambda angle: 1 + np.cos(angle) ** 2)
    >>> round(float(diffuser.density(0.0)) * 8 * np.pi / 3, 12)
    1.0
    """
    function: Callable[[np.ndarray], np.ndarray]
    breaks_deg: tuple[float, ...] = ()

    def __post_init__(self):
        object.__setattr__(self, "breaks_deg", tuple(float(angle) for angle in self.breaks_deg))

    def brightness(self, angle_rad):
        values = np.broadcast_to(np.asarray(self.function(angle_rad), float), np.shape(angle_rad))
        if not np.isfinite(values).all() or np.any(values < 0):
            raise ValueError("the emission function must be finite and nonnegative from 0 to pi")
        return values

    def record(self):
        # a function has no name in a file: its values at every degree stand for it
        values = self.density(np.radians(np.arange(181.0)))
        return {"kind": "emission-function", "density_per_sr": values.tolist()}

    def angle_breaks(self):
        return np.radians(self.breaks_deg)


@lru_cache(maxsize=64)
def brightness_integral(law: _NormalisedEmission) -> float:
    r"""Integral :math:`2\pi\int_0^\pi h\,\sin\theta\,d\theta` of the relative brightness (step 1), sr.

    Example
    -------
    >>> ball = EmissionFunction(lambda angle: 1.0)
    >>> round(brightness_integral(ball) / (4 * np.pi), 12)
    1.0
    """
    rule = angle_rule(law, degree=0)
    total = float(rule.solid_angle_sr @ law.brightness(rule.angle_rad))
    if total <= 0:
        raise ValueError("the emission law has no light")
    return total


@lru_cache(maxsize=64)
def emission_nodes(law: PhaseFunction) -> EmissionNodes:
    """The arrays of a law for the compiled loops (step 4).

    Example
    -------
    Half of the light of a matte diffuser is inside 45 degrees:

    >>> nodes = emission_nodes(LambertianEmission())
    >>> round(float(np.degrees(nodes.half_light_rad)), 6)
    45.0
    """
    angle = np.linspace(0.0, np.pi, ANGLE_STEPS + 1)
    return EmissionNodes(density_per_sr=np.ascontiguousarray(law.density(angle), float),
                         breaks_rad=np.asarray(law.angle_breaks(), float),
                         half_light_rad=float(law.angle_of_share(0.5)))
