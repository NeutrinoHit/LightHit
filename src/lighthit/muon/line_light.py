r"""Light of a luminous line scattered once into an OM: what the halo and the cone share.

Why
---
Close to an optical module (OM) a muon is a luminous line. Its delta
electrons shine with a broad angular distribution
(:mod:`lighthit.muon.halo_line`), the muon itself with a sharp cone
(:mod:`lighthit.muon.cone_line`). The two lines have different variables of
integration and the same triangle source - scattering point - OM, the same
phase function and the same glass. These common parts are here.

Notation
--------
=============================  ===================================  =========
symbol                         name in the code                     unit
=============================  ===================================  =========
:math:`r`                      ``r_m``, from the source to the OM   m
:math:`s`                      ``s_m``, from the source to the      m
                               scattering point
:math:`\rho`                   ``rho_m``, from the scattering       m
                               point to the OM
:math:`\gamma`                 angle at the source between the      rad
                               photon and the direction to the OM
:math:`\alpha`                 angle at the OM between the source   rad
                               and the scattering point
:math:`\chi`                   ``chi_rad``, scattering angle,       rad
                               :math:`\gamma + \alpha`
:math:`g`                      ``g``, asymmetry of the              1
                               Henyey-Greenstein phase function
:math:`u`                      ``u``, share of the phase function   1
                               at larger scattering angles
:math:`R`                      ``radius_m``, radius of the glass    m
:math:`L`                      optical path in the water            m
:math:`\kappa`                 solid angle of the glass over        1
                               :math:`\pi R^2/\rho^2`
:math:`a(c)`                   ``acceptance``, of the OM at the     1
                               cosine :math:`c` to its look
=============================  ===================================  =========

Method
------
1. **Triangle** (:func:`triangle_sides`). The sines of the triangle give

   .. math::
       s = r\,\frac{\sin\alpha}{\sin\chi}, \qquad
       \rho = r\,\frac{\sin\gamma}{\sin\chi} .

2. **Phase function** (:func:`phase_function_angles`,
   :func:`phase_function_share`). Nodes in the share :math:`u` follow the
   forward peak.
3. **Glass** (:func:`path_in_water`, :func:`glass_solid_angle`,
   :func:`hidden_by_glass`). Parallel light meets the glass at the mean depth
   :math:`R\int_0^1 2c^2 dc = 2R/3` before its centre, so
   :math:`L = s + \rho - 2R/3`. The glass covers the solid angle
   :math:`2\pi(1 - \sqrt{1 - R^2/\rho^2})`, that is

   .. math::
       \kappa = \frac{2}{1 + \sqrt{1 - R^2/\rho^2}} .

4. **OM** (:class:`LineOptics`, :class:`LineReceivers`,
   :func:`polynomial_acceptance`): the acceptance is a polynomial in :math:`c`.

Approximation: photons that would scatter inside the glass or meet it on the
way to the scattering point are left out.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import njit

from .._ring_light_numba import Clock
from ..prompt import acceptance_polynomial, spectral_tables

if TYPE_CHECKING:
    from ..transport import TransportKernel
    from .secondary_first import SecondaryReceivers

__all__ = ["LineOptics", "LineReceivers", "LineOrder1", "phase_function_angles", "phase_function_share",
           "TriangleSides", "triangle_sides", "path_in_water", "glass_solid_angle", "hidden_by_glass",
           "polynomial_acceptance"]

#: Below this :math:`|g|` the phase function is expanded to first order in
#: :math:`g`; the exact formulas divide by :math:`g`.
SMALL_ASYMMETRY = 1e-6


# ---------------------------------------------------------------------------
# Input and result of both lines
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LineOptics:
    """Water, spectrum, acceptance and time bins of one call.

    Attributes
    ----------
    tables : dict of (B,) arrays
        Optics of the wavelength bands (:func:`lighthit.prompt.spectral_tables`).
    acceptance : (K,) array
        Coefficients of :math:`1, c, c^2, \\dots` in :math:`a(c)`.
    edges_ns : (E,) array
        Uniform edges of the time bins from the clock origins, ns.
    g : float
        Asymmetry of the phase function.
    glass_radius_m : float
        Radius of the glass :math:`R`, m.
    """
    tables: dict
    acceptance: np.ndarray
    edges_ns: np.ndarray
    g: float
    glass_radius_m: float

    @classmethod
    def of(cls, kernel: TransportKernel) -> LineOptics:
        """Optics of a transport kernel.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> optics = LineOptics.of(example_kernel([[3., 0., 0.]]))
        >>> len(optics.tables["mus"]), len(optics.edges_ns)
        (32, 100)
        """
        return cls(tables=spectral_tables(kernel), acceptance=acceptance_polynomial(kernel.acceptance()["alpha"]),
                   edges_ns=np.asarray(kernel.config.relative_time_edges_ns, float), g=float(kernel.medium.g),
                   glass_radius_m=float(kernel.receiver_contract()["radius_m"]))

    def receivers(self, receivers: SecondaryReceivers) -> LineReceivers:
        """The OMs as the compiled loops take them."""
        return LineReceivers(position_m=np.ascontiguousarray(receivers.positions_m, float),
                             look=np.ascontiguousarray(receivers.looks, float),
                             area_m2=np.ascontiguousarray(receivers.areas_m2, float),
                             acceptance=np.ascontiguousarray(self.acceptance, float),
                             radius_m=float(self.glass_radius_m))

    def clock(self, receivers: SecondaryReceivers) -> Clock:
        """Clock origins of the OMs and the time bins."""
        return Clock(origin_ns=np.ascontiguousarray(receivers.origins_ns, float),
                     first_edge_ns=float(self.edges_ns[0]),
                     bin_width_ns=float(self.edges_ns[1] - self.edges_ns[0]),
                     bins=len(self.edges_ns) - 1)


class LineReceivers(NamedTuple):
    """The OMs in the compiled loops."""

    position_m: np.ndarray    #: centres, (J, 3), m
    look: np.ndarray          #: unit vectors along which the OMs look at the arriving light, (J, 3)
    area_m2: np.ndarray       #: effective areas, (J,), m^2
    acceptance: np.ndarray    #: coefficients of 1, c, c^2, ... in a(c), (K,)
    radius_m: float           #: radius of the glass, m


class LineOrder1(NamedTuple):
    """Order 1 of a line at the OMs."""

    charge_pe: np.ndarray     #: charge, (J,), pe
    bins_pe: np.ndarray       #: charge in the time bins, (J, E - 1), pe


class TriangleSides(NamedTuple):
    """Two sides of the triangle source - scattering point - OM."""

    before_m: float    #: s, from the source to the scattering point, m
    after_m: float     #: rho, from the scattering point to the OM, m


# ---------------------------------------------------------------------------
# Phase function (step 2)
# ---------------------------------------------------------------------------

def phase_function_angles(u: np.ndarray, g: float) -> np.ndarray:
    r"""Scattering angles beyond which the share ``u`` of the phase function lies.

    .. math::
        \cos\chi = \frac{1}{2g}\left[1 + g^2 -
                   \left(\frac{1 - g^2}{1 - g + 2gu}\right)^2\right],

    and :math:`\cos\chi = 2u - 1` at :math:`g = 0`.

    Parameters
    ----------
    u : array
        Shares between 0 and 1.
    g : float
        Asymmetry of the phase function.

    Returns
    -------
    array
        :math:`\chi`, rad, of the shape of ``u``.

    Example
    -------
    >>> np.degrees(phase_function_angles(np.array([0., .5, 1.]), 0.)).round(6).tolist()
    [180.0, 90.0, 0.0]
    >>> cosine = np.cos(phase_function_angles((np.arange(10000) + .5) / 10000, .9))
    >>> round(float(cosine.mean()), 4)
    0.9
    """
    if abs(g) < SMALL_ASYMMETRY:
        cosine = 2. * u - 1. + 1.5 * g * (1. - (2. * u - 1.)**2)
    else:
        cosine = (1. + g * g - ((1. - g * g) / (1. - g + 2. * g * u))**2) / (2. * g)
    return np.arccos(np.clip(cosine, -1., 1.))


def phase_function_share(cosine: np.ndarray, g: float) -> np.ndarray:
    r"""Share of the phase function at scattering angles beyond :math:`\arccos` ``cosine``.

    The inverse of :func:`phase_function_angles`:

    .. math::
        u = \frac{1}{2g}\left[\frac{1 - g^2}{\sqrt{1 + g^2 - 2g\cos\chi}} - (1 - g)\right].

    Parameters
    ----------
    cosine : array
        :math:`\cos\chi`.
    g : float
        Asymmetry of the phase function.

    Returns
    -------
    array
        :math:`u`, of the shape of ``cosine``.

    Example
    -------
    >>> u = np.array([.1, .5, .9])
    >>> phase_function_share(np.cos(phase_function_angles(u, .9)), .9).round(12).tolist()
    [0.1, 0.5, 0.9]
    """
    if abs(g) < SMALL_ASYMMETRY:
        return .5 * (1. + cosine) - .75 * g * (1. - cosine**2)
    return ((1. - g * g) / np.sqrt(1. + g * g - 2. * g * cosine) - (1. - g)) / (2. * g)


# ---------------------------------------------------------------------------
# Triangle, glass and acceptance (steps 1, 3 and 4), inlined into the compiled loops
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def triangle_sides(r_m: float, sin_gamma: float, sin_alpha: float, sin_chi: float) -> TriangleSides:
    r"""Paths before and after the scattering.

    .. math::
        s = r\,\frac{\sin\alpha}{\sin\chi}, \qquad \rho = r\,\frac{\sin\gamma}{\sin\chi} .

    Parameters
    ----------
    r_m : float
        From the source to the OM, m.
    sin_gamma, sin_alpha, sin_chi : float
        Sines of the angles at the source, at the OM and of the scattering;
        arrays of one shape are allowed.

    Returns
    -------
    TriangleSides

    Example
    -------
    A right angle at the scattering point, 3 - 4 - 5:

    >>> [round(side, 12) for side in triangle_sides(r_m=5., sin_gamma=.8, sin_alpha=.6, sin_chi=1.)]
    [3.0, 4.0]
    """
    return TriangleSides(r_m * sin_alpha / sin_chi, r_m * sin_gamma / sin_chi)


@njit(cache=True, nogil=True, inline="always")
def path_in_water(s_m: float, rho_m: float, radius_m: float) -> float:
    """Path :math:`L = s + \\rho - 2R/3` of the photon to the glass, m.

    Parameters
    ----------
    s_m, rho_m : float
        Paths before and after the scattering, m.
    radius_m : float
        Radius of the glass, m.

    Returns
    -------
    float
        :math:`L`, m.

    Example
    -------
    >>> round(path_in_water(3., 2., .3), 12)
    4.8
    """
    return s_m + rho_m - 2. / 3. * radius_m


@njit(cache=True, nogil=True, inline="always")
def glass_solid_angle(rho_m: float, radius_m: float) -> float:
    """Solid angle :math:`\\kappa` of the glass over :math:`\\pi R^2/\\rho^2`: 1 far away, 2 at the glass.

    Parameters
    ----------
    rho_m : float
        From the scattering point to the centre of the OM, m, not below ``radius_m``.
    radius_m : float
        Radius of the glass, m.

    Returns
    -------
    float
        :math:`\\kappa`.

    Example
    -------
    >>> round(glass_solid_angle(1e3, .2), 6), glass_solid_angle(.2, .2)
    (1.0, 2.0)
    """
    return 2. / (1. + np.sqrt(1. - (radius_m / rho_m)**2))


@njit(cache=True, nogil=True, inline="always")
def hidden_by_glass(r_m: float, s_m: float, rho_m: float, cos_gamma: float, sin_gamma: float,
                    radius_m: float) -> bool:
    r"""True if the photon scatters inside the glass or has to pass through it first.

    The straight photon passes the centre of the OM at the distance
    :math:`r\sin\gamma` after the path :math:`r\cos\gamma`.

    Parameters
    ----------
    r_m, s_m, rho_m : float
        Sides of the triangle, m.
    cos_gamma, sin_gamma : float
        Of the angle :math:`\gamma` at the source.
    radius_m : float
        Radius of the glass, m.

    Returns
    -------
    bool

    Example
    -------
    A photon aimed at the OM 5 m away scatters 1 m behind it, 1 m before it
    and inside it:

    >>> [bool(hidden_by_glass(5., s, abs(s - 5.), 1., 0., .2)) for s in (6., 4., 5.1)]
    [True, False, True]
    """
    if rho_m <= radius_m:
        return True
    return cos_gamma > 0. and r_m * sin_gamma < radius_m and s_m > r_m * cos_gamma


@njit(cache=True, nogil=True, inline="always")
def polynomial_acceptance(acceptance: np.ndarray, cosine: float) -> float:
    """Acceptance :math:`a(c)`, the polynomial with the coefficients ``acceptance`` at ``cosine``.

    Parameters
    ----------
    acceptance : (K,) array
        Coefficients of :math:`1, c, c^2, \\dots`.
    cosine : float
        :math:`c`.

    Returns
    -------
    float
        :math:`a(c)`.

    Example
    -------
    >>> polynomial_acceptance(np.array([1., 2., 4.]), .5)
    3.0
    """
    value = 0.
    for k in range(len(acceptance) - 1, -1, -1):
        value = value * cosine + acceptance[k]
    return value
