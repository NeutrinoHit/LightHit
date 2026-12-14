r"""Planar dielectric optics for a scalar half-space transport problem.

Why
---
Water occupies z > 0 and the exterior occupies z < 0. ``n`` is the phase-index ratio inside/outside;
the group index and the volume optical coefficients belong to the medium.
Cosines are unsigned and measured from the normal on the incident side.
The formulas describe a smooth, lossless interface and unpolarized light.

Notation
--------
=================  ============================  ========================================
Symbol             Code                          Meaning
=================  ============================  ========================================
:math:`n`          ``n``                         Inside to outside phase index
:math:`\eta`       ``eta``                       Incident to transmitted phase index
:math:`\mu,\mu_t`  ``mu, mu_t``                  Incident and transmitted cosines
:math:`R,T`        ``reflection, transmission``  Reflected and transmitted flux fractions
=================  ============================  ========================================

Method
------
1. Snell's law gives :math:`s_t = \eta\sqrt{(1-\mu)(1+\mu)}`.
   For :math:`s_t\ge1` the transmitted normal flux vanishes.
2. For each polarization, :math:`R=(a-b)^2/(a+b)^2` and
   :math:`T=4[a/(a+b)][b/(a+b)]`. The pairs :math:`(a,b)` are
   :math:`(\eta\mu,\mu_t)` for s and :math:`(\mu,\eta\mu_t)` for p.
3. Average the two polarizations. Radiance transmits as :math:`I_t=T I_i/\eta^2`
   because lossless refraction preserves :math:`I/n_{\rm phase}^2` apart from
   the flux fraction. See the dielectric boundary derivation in
   ``docs/halfspace.md``.
"""
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


def _cosines(value):
    cosine = np.asarray(value, dtype=float)
    if not np.isfinite(cosine).all() or np.any((cosine < 0) | (cosine > 1)):
        raise ValueError("incident cosines must be finite and lie in [0, 1]")
    return cosine


@dataclass(frozen=True)
class FresnelCoefficients:
    """Flux fractions and the direction of the transmitted ray.

    ``radiance_factor`` multiplies physical incident radiance. Reduced
    radiance I / phase_index**2 instead transmits with ``transmission``.
    ``transmitted_cosine`` is zero under total internal reflection;
    consult ``total_internal_reflection`` before using it as a ray.
    """
    reflection: np.ndarray
    transmission: np.ndarray
    transmitted_cosine: np.ndarray
    radiance_factor: np.ndarray
    total_internal_reflection: np.ndarray


@dataclass(frozen=True)
class _PolarizedFlux:
    reflection: np.ndarray
    transmission: np.ndarray


def _fresnel_pair(a: np.ndarray, b: np.ndarray) -> _PolarizedFlux:
    """Squared amplitude and direct transmitted flux of one polarization."""
    denominator = a + b
    amplitude = np.divide(a - b, denominator, out=np.ones_like(a), where=denominator > 0)
    a_fraction = np.divide(a, denominator, out=np.zeros_like(a), where=denominator > 0)
    b_fraction = np.divide(b, denominator, out=np.zeros_like(a), where=denominator > 0)
    # Direct transmission retains small grazing flux when 1-R
    # would lose it to cancellation.
    return _PolarizedFlux(amplitude * amplitude, 4 * a_fraction * b_fraction)


@dataclass(frozen=True)
class HalfSpaceBoundary:
    """One monochromatic phase-index ratio, n_inside / n_outside.

    n=1 is exactly matched, including the tangent-ray convention. Changing
    n never changes the group velocity. A spectral calculation constructs
    this boundary from the two phase indices at each wavelength.
    """
    n: float = 1.0

    def __post_init__(self) -> None:
        n = float(self.n)
        if not math.isfinite(n) or n <= 0 or not math.isfinite(1.0 / n):
            raise ValueError("n must be a finite positive phase-index ratio")
        object.__setattr__(self, "n", n)

    def coefficients(
        self, cosine: ArrayLike, *, incidence: Literal["inside", "outside"] = "inside",
    ) -> FresnelCoefficients:
        """Return Fresnel coefficients for incidence from either side.

        The transmitted cosine follows Snell's law. No angular integration
        weight or detector aperture is included in these coefficients.

        Parameters
        ----------
        cosine : array_like
            Unsigned incident normal cosine in [0, 1].
        incidence : {"inside", "outside"}
            Side that supplies the incident ray.

        Returns
        -------
        FresnelCoefficients
            Flux fractions, refraction and radiance factor at each cosine.

        Example
        -------
        At normal incidence the amplitude has magnitude (1.5 - 1)/(1.5 + 1).
        >>> round(float(HalfSpaceBoundary(1.5).coefficients(1.).reflection), 12)
        0.04
        """
        if incidence not in ("inside", "outside"):
            raise ValueError("incidence must be 'inside' or 'outside'")
        mu = _cosines(cosine)
        eta = self.n if incidence == "inside" else 1.0 / self.n
        if eta == 1:
            return FresnelCoefficients(
                reflection=np.zeros_like(mu), transmission=np.ones_like(mu),
                transmitted_cosine=mu.copy(), radiance_factor=np.ones_like(mu),
                total_internal_reflection=np.zeros_like(mu, dtype=bool),
            )

        # 1. Snell refraction, including a grazing transmitted ray at criticality.
        sin_transmitted = eta * np.sqrt((1 - mu) * (1 + mu))
        tir = sin_transmitted >= 1
        sine = np.minimum(sin_transmitted, 1)
        mu_t = np.sqrt((1 - sine) * (1 + sine))

        # 2. Resolve the two linear polarizations.
        s = _fresnel_pair(a=eta * mu, b=mu_t)
        p = _fresnel_pair(a=mu, b=eta * mu_t)

        # 3. Average flux fractions and apply the radiance Jacobian.
        reflection = np.where(tir, 1., (s.reflection + p.reflection) / 2)
        transmission = np.where(tir, 0., (s.transmission + p.transmission) / 2)
        return FresnelCoefficients(
            reflection=reflection, transmission=transmission, transmitted_cosine=mu_t,
            radiance_factor=transmission / eta / eta, total_internal_reflection=tir,
        )

    def incoming_radiance(self, cosine: ArrayLike, outgoing_radiance: ArrayLike, *,
                          external_radiance: ArrayLike = 0.) -> np.ndarray:
        """Internal incoming physical radiance at the specular partner.

        External radiance is sampled at the corresponding refracted angle;
        its coefficient includes the squared phase-index ratio. Complex
        frequency-domain fields are supported. Under total reflection the
        external term vanishes. The mirror direction keeps the tangential
        components and reverses the normal component. The result is
        ``R * outgoing_radiance + (T * n * n) * external_radiance``.

        Example
        -------
        A matched interface passes the external radiance at every angle.
        >>> float(HalfSpaceBoundary().incoming_radiance(0.5, 2., external_radiance=3.))
        3.0
        """
        c = self.coefficients(cosine)
        return (c.reflection * np.asarray(outgoing_radiance)
                + (c.transmission * self.n * self.n)
                * np.asarray(external_radiance))

    def incoming_reduced_radiance(self, cosine: ArrayLike, outgoing: ArrayLike, *,
                                  external: ArrayLike = 0.) -> np.ndarray:
        """The same boundary for u=I/n_phase**2, in either solve's units.

        A reciprocal external port injects its angular weight through
        ``transmission`` in these variables. Surface integration uses the
        invariant measure n_phase**2 * mu * dA * dOmega.

        >>> float(HalfSpaceBoundary().incoming_reduced_radiance(0.5, 2., external=3.))
        3.0
        """
        c = self.coefficients(cosine)
        return (c.reflection * np.asarray(outgoing)
                + c.transmission * np.asarray(external))


@dataclass(frozen=True)
class ExternalAperture:
    """A circular angular aperture centred on the external surface normal.

    The half-angle is in the exterior medium. Spatial area and angular
    quadrature weights are supplied separately by the source/receiver port.
    """
    half_angle_rad: float = math.pi / 2

    def __post_init__(self) -> None:
        angle = float(self.half_angle_rad)
        if not math.isfinite(angle) or not 0 <= angle <= math.pi / 2:
            raise ValueError("half_angle_rad must lie in [0, pi/2]")
        object.__setattr__(self, "half_angle_rad", angle)

    def internal_weight(self, boundary: HalfSpaceBoundary, cosine: ArrayLike) -> np.ndarray:
        """T times external acceptance, for reciprocal reduced-radiance ports.

        A receiver integrates ``mu * weight * I_inside`` over internal
        directions and area. Its reversed source injects ``weight`` as
        reduced incoming radiance, with the port's flux normalization.

        Example
        -------
        >>> ExternalAperture(0.).internal_weight(HalfSpaceBoundary(), [0., 1.])
        array([0., 1.])
        """
        c = boundary.coefficients(cosine)
        cutoff = 0. if self.half_angle_rad == math.pi / 2 else math.cos(self.half_angle_rad)
        return c.transmission * (c.transmitted_cosine >= cutoff)

    def escaped_flux_density(self, boundary: HalfSpaceBoundary, cosine: ArrayLike,
                             outward_radiance: ArrayLike) -> np.ndarray:
        """Collected flux per internal solid angle and surface area.

        The refractive angular Jacobian is already accounted for: integrate
        this in internal solid angle, without an additional n**2 factor.
        For time-integrated radiance the result is time-integrated flux.

        Example
        -------
        >>> float(ExternalAperture().escaped_flux_density(
        ...     boundary=HalfSpaceBoundary(), cosine=0.5, outward_radiance=4.))
        2.0
        """
        mu = _cosines(cosine)
        return mu * self.internal_weight(boundary, mu) * np.asarray(outward_radiance)
