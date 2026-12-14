r"""Planar dielectric optics for a scalar half-space transport problem.

Why
---
The half-space references in ``lighthit.experimental`` need the boundary
condition of the transport equation at a flat water surface: which part of the
light leaving the water is reflected back, which part of the outside light
enters, and how much reaches an outside receiver with a limited aperture.

Conventions
-----------
Water occupies z > 0 and the exterior occupies z < 0. ``n`` is the phase-index
ratio inside/outside; the group index and the volume optical coefficients
belong to the medium. Cosines are unsigned and measured from the normal on the
incident side. The formulas describe a smooth, lossless interface and
unpolarized light.

Limits: a matched interface (:math:`\eta=1`) reflects nothing at any angle,
including the tangent ray :math:`\mu=0`, so :math:`R=0`, :math:`T=1`,
:math:`\mu_t=\mu`. A ray that arrives at the critical angle grazes the surface
(:math:`\mu=\mu_t=0`); there :math:`a+b=0` and the Fresnel limit
:math:`R=1,\ T=0` is used.

Notation
--------
=======================  ============================  ===========================================
Symbol                   Code                          Meaning
=======================  ============================  ===========================================
:math:`n`                ``n``                         Inside to outside phase index
:math:`\eta`             ``eta``                       Incident to transmitted phase index
:math:`\mu,\mu_t`        ``mu, mu_t``                  Incident and transmitted cosines
:math:`s_t`              ``s_t``                       Sine of the transmitted angle (Snell)
:math:`a,b`              ``a, b``                      Pair of the Fresnel formula of one
                                                       polarization
:math:`R,T`              ``reflection, transmission``  Reflected and transmitted flux fractions
:math:`I`                ``*_radiance``                Physical radiance
:math:`u=I/n^2`          ``*_reduced_radiance``        Reduced radiance, :math:`n` the phase index
:math:`\alpha`           ``half_angle_rad``            Aperture half-angle in the exterior, rad
=======================  ============================  ===========================================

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
4. Boundary condition for the incoming internal radiance, with
   :math:`\mu_t` the refracted exterior cosine:
   :math:`I_{\rm in}(\mu)=R(\mu)I_{\rm out}(\mu)+n^2T(\mu)I_{\rm ext}(\mu_t)`,
   or in reduced form
   :math:`u_{\rm in}=R\,u_{\rm out}+T\,u_{\rm ext}`. By reciprocity :math:`T`
   for light entering from outside at :math:`\mu_t` equals :math:`T` for light
   leaving from inside at :math:`\mu`, so the inside coefficients serve both
   directions.
5. Flux per internal solid angle and area that leaves through an exterior
   aperture of half-angle :math:`\alpha`:
   :math:`\mu\,T(\mu)\,\Theta(\mu_t\ge\cos\alpha)\,I_{\rm out}(\mu)`.
"""
from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


def _cosines(value: ArrayLike) -> np.ndarray:
    """Unsigned cosines as a float array, refused unless finite and in [0, 1]."""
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

    Attributes
    ----------
    reflection : numpy.ndarray
        Reflected flux fraction R in [0, 1].
    transmission : numpy.ndarray
        Transmitted flux fraction T = 1 - R in [0, 1].
    transmitted_cosine : numpy.ndarray
        Cosine mu_t of the transmitted ray; 0 under total internal reflection.
    radiance_factor : numpy.ndarray
        T / eta**2, the factor applied to physical radiance.
    total_internal_reflection : numpy.ndarray
        Boolean, True where s_t >= 1.

    Every field has the shape of the incident cosine.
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
    r"""Reflected and transmitted flux fractions of one polarization.

    :math:`R=(a-b)^2/(a+b)^2`, :math:`T=4\,[a/(a+b)]\,[b/(a+b)]`.
    Where :math:`a+b=0` (a grazing ray at the critical angle,
    :math:`\mu=\mu_t=0`) the limit :math:`R=1,\ T=0` is returned.

    Example
    -------
    Normal incidence from water, :math:`a=1.5,\ b=1`: R = 0.25/6.25 = 0.04.
    >>> p = _fresnel_pair(a=np.array(1.5), b=np.array(1.0))
    >>> round(float(p.reflection), 12), round(float(p.transmission), 12)
    (0.04, 0.96)
    """
    denominator = a + b
    nonzero = denominator > 0
    # a + b = 0: the Fresnel limit is R = 1, T = 0.
    amplitude = np.divide(a - b, denominator, out=np.ones_like(a), where=nonzero)
    a_fraction = np.divide(a, denominator, out=np.zeros_like(a), where=nonzero)
    b_fraction = np.divide(b, denominator, out=np.zeros_like(a), where=nonzero)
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
            # Matched interface: no reflection at any angle, including the
            # tangent ray mu = 0, where the general formula has a + b = 0.
            return FresnelCoefficients(
                reflection=np.zeros_like(mu), transmission=np.ones_like(mu),
                transmitted_cosine=mu.copy(), radiance_factor=np.ones_like(mu),
                total_internal_reflection=np.zeros_like(mu, dtype=bool),
            )

        # 1. Snell refraction, including a grazing transmitted ray at criticality.
        s_t = eta * np.sqrt((1 - mu) * (1 + mu))
        total_internal_reflection = s_t >= 1
        s_t_clipped = np.minimum(s_t, 1)
        mu_t = np.sqrt((1 - s_t_clipped) * (1 + s_t_clipped))

        # 2. Resolve the two linear polarizations.
        s = _fresnel_pair(a=eta * mu, b=mu_t)
        p = _fresnel_pair(a=mu, b=eta * mu_t)

        # 3. Average flux fractions and apply the radiance Jacobian.
        reflection = np.where(total_internal_reflection, 1., (s.reflection + p.reflection) / 2)
        transmission = np.where(total_internal_reflection, 0., (s.transmission + p.transmission) / 2)
        return FresnelCoefficients(
            reflection=reflection, transmission=transmission, transmitted_cosine=mu_t,
            radiance_factor=transmission / eta / eta,
            total_internal_reflection=total_internal_reflection,
        )

    def incoming_radiance(self, cosine: ArrayLike, outgoing_radiance: ArrayLike, *,
                          external_radiance: ArrayLike = 0.) -> np.ndarray:
        r"""Internal incoming physical radiance at the specular partner.

        :math:`I_{\rm in}(\mu)=R(\mu)\,I_{\rm out}(\mu)+n^2\,T(\mu)\,I_{\rm ext}(\mu_t)`.
        The mirror direction keeps the tangential components and reverses the
        normal component. The external radiance is sampled at the refracted
        cosine :math:`\mu_t`; by reciprocity the inside-incidence :math:`T`
        also gives the transmission of light coming from outside, and its
        coefficient includes the squared phase-index ratio :math:`n^2`.
        Complex frequency-domain fields are supported. Under total reflection
        the external term vanishes.

        Parameters
        ----------
        cosine : array_like
            Internal unsigned cosine of the outgoing ray, in [0, 1].
        outgoing_radiance : array_like
            Internal radiance leaving the water at that cosine.
        external_radiance : array_like
            Exterior radiance at the refracted cosine mu_t.

        Returns
        -------
        numpy.ndarray
            Internal incoming radiance at the mirror direction.

        Example
        -------
        A matched interface passes the external radiance at every angle.
        >>> float(HalfSpaceBoundary().incoming_radiance(0.5, 2., external_radiance=3.))
        3.0

        At normal incidence with n = 1.5: 0.04 I_out + 0.96 * 2.25 I_ext.
        >>> round(float(HalfSpaceBoundary(1.5).incoming_radiance(
        ...     1., 1., external_radiance=1.)), 12)
        2.2
        """
        c = self.coefficients(cosine)
        return (c.reflection * np.asarray(outgoing_radiance)
                + (c.transmission * self.n * self.n)
                * np.asarray(external_radiance))

    def incoming_reduced_radiance(self, cosine: ArrayLike, outgoing: ArrayLike, *,
                                  external: ArrayLike = 0.) -> np.ndarray:
        r"""Incoming internal reduced radiance :math:`u=I/n_{\rm phase}^2`.

        :math:`u_{\rm in}(\mu)=R(\mu)\,u_{\rm out}(\mu)+T(\mu)\,u_{\rm ext}(\mu_t)`.
        In :math:`u` the factor :math:`n^2` of the physical form drops out.
        Surface integrals use the invariant measure
        :math:`n_{\rm phase}^2\,\mu\,dA\,d\Omega`.

        Parameters
        ----------
        cosine : array_like
            Internal unsigned cosine of the outgoing ray, in [0, 1].
        outgoing : array_like
            Internal reduced radiance leaving the water at that cosine.
        external : array_like
            Exterior reduced radiance at the refracted cosine mu_t.

        Returns
        -------
        numpy.ndarray
            Internal incoming reduced radiance at the mirror direction.

        Example
        -------
        A matched interface passes the external radiance at every angle.
        >>> float(HalfSpaceBoundary().incoming_reduced_radiance(
        ...     0.5, 2., external=3.))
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
        r"""Weight :math:`w(\mu)=T(\mu)\,\Theta(\mu_t(\mu)\ge\cos\alpha)`.

        The fraction of internal radiance at cosine :math:`\mu` that leaves
        the water inside the aperture of half-angle :math:`\alpha`. A receiver
        integrates ``mu * weight * I_inside`` over internal directions and
        area; its reversed source injects ``weight`` as reduced incoming
        radiance, with the flux normalization of the caller.

        Parameters
        ----------
        boundary : HalfSpaceBoundary
            The water/exterior interface.
        cosine : array_like
            Internal unsigned cosine, in [0, 1].

        Returns
        -------
        numpy.ndarray
            The weight, with the shape of ``cosine``; 0 where the ray is
            totally reflected or refracts outside the aperture.

        Example
        -------
        >>> ExternalAperture(0.).internal_weight(HalfSpaceBoundary(), [0., 1.])
        array([0., 1.])

        For n = 1.33 the critical cosine is sqrt(1 - 1/1.33**2) = 0.659, so
        an internal cosine 0.5 is totally reflected and the weight is 0.
        >>> float(ExternalAperture().internal_weight(HalfSpaceBoundary(1.33), 0.5))
        0.0
        """
        c = boundary.coefficients(cosine)
        # cos(pi/2) is 6e-17 in floating point; a full aperture must accept
        # the grazing ray mu_t = 0.
        cutoff = 0. if self.half_angle_rad == math.pi / 2 else math.cos(self.half_angle_rad)
        return c.transmission * (c.transmitted_cosine >= cutoff)

    def escaped_flux_density(self, boundary: HalfSpaceBoundary, cosine: ArrayLike,
                             outward_radiance: ArrayLike) -> np.ndarray:
        r"""Collected flux per internal solid angle and surface area.

        :math:`d\Phi/(dA\,d\Omega_{\rm in})=\mu\,T(\mu)\,
        \Theta(\mu_t\ge\cos\alpha)\,I_{\rm out}(\mu)`.
        The refractive angular Jacobian is already accounted for: integrate
        this in internal solid angle, without an additional n**2 factor.
        For time-integrated radiance the result is time-integrated flux.

        Parameters
        ----------
        boundary : HalfSpaceBoundary
            The water/exterior interface.
        cosine : array_like
            Internal unsigned cosine, in [0, 1].
        outward_radiance : array_like
            Internal radiance leaving the water at that cosine.

        Returns
        -------
        numpy.ndarray
            Flux density, with the shape of ``cosine``.

        Example
        -------
        Matched interface, full aperture, mu = 0.5, I_out = 4: 0.5 * 1 * 4.
        >>> float(ExternalAperture().escaped_flux_density(
        ...     boundary=HalfSpaceBoundary(), cosine=0.5, outward_radiance=4.))
        2.0
        """
        mu = _cosines(cosine)
        return mu * self.internal_weight(boundary, mu) * np.asarray(outward_radiance)
