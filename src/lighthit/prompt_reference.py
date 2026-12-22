r"""Light scattered exactly once, computed slowly and independently: the reference of the prompt kernels.

Why
---
The prompt route computes the light of scattering order 1 with compiled
kernels, tables and fixed quadratures. A check of such code needs the same
quantity from a formulation that shares no quadrature, no interpolation and
no data layout with it. This module provides two: an adaptive quadrature in
the scattering angle (:func:`pencil_order1_bins`) and a Monte Carlo estimate
that uses neither the scattering angle nor the total path
(:func:`pencil_order1_monte_carlo`). :func:`ring_order1_bins` averages the
first over the azimuth of a Cherenkov cone. Nothing here is used by
:meth:`lighthit.transport.TransportKernel.transport_prompt`.

Notation
--------
One photon (a *pencil*) leaves the point :math:`\vec x` in the direction
:math:`\hat s_0`, scatters once at the distance :math:`l` and reaches a point
module at :math:`\vec R`.

=======================  ================================  =========================================
symbol                   code                              meaning
=======================  ================================  =========================================
:math:`\vec x`           ``position_m``                    emission point, m
:math:`\hat s_0`         ``direction``, ``s0``             direction of the pencil
:math:`\vec R`           ``receiver_m``                    module, m
:math:`\hat n`           ``look``, ``n``                   axis of the module
:math:`r`                ``r``                             :math:`|\vec R - \vec x|`, m
:math:`\hat r`           ``r_hat``                         :math:`(\vec R - \vec x)/r`
:math:`\theta`           ``theta``                         angle between :math:`\hat s_0` and :math:`\hat r`
:math:`\hat e_\perp`     ``e_perp``                        :math:`(\hat r - \cos\theta\,\hat s_0)/\sin\theta`
:math:`\chi`             ``chi``                           scattering angle, :math:`\theta < \chi < \pi`
:math:`l`                ``l``                             path from :math:`\vec x` to the scattering, m
:math:`\rho`             ``rho``                           path from the scattering to the module, m
:math:`S`                ``path``                          total path :math:`l + \rho`, m
:math:`\hat s_1`         ``s1``                            direction after the scattering
:math:`c_1,\ c_3`        ``c1``, ``c3``                    :math:`\hat s_0\cdot\hat n` and :math:`\hat e_\perp\cdot\hat n`
:math:`\mu_s,\ \mu_t`    ``medium.scattering_per_m``,      scattering and extinction, 1/m
                         ``medium.extinction_per_m``
:math:`v`                ``medium.speed_m_per_ns``         group speed, m/ns
:math:`p(\cos\chi)`      ``medium.phase_function``         phase function, 1/sr
:math:`A(x)`             ``acceptance_from_coefficients``  acceptance of the module for a photon with
                                                           :math:`x = \hat s_1\cdot\hat n`, from ``alpha``
:math:`N_1`              ``charge``                        once-scattered fluence times acceptance,
                                                           per emitted photon, 1/m^2
=======================  ================================  =========================================

Method
------
1. **Fluence of order 1.** The photon scatters in :math:`dl` with the
   probability :math:`\mu_s e^{-\mu_t l}\,dl`, into the direction of the
   module with :math:`p(\cos\chi)` per steradian, and arrives attenuated over
   :math:`\rho`:

   .. math::
       N_1 = \mu_s \int_0^\infty e^{-\mu_t (l + \rho)}\,p(\cos\chi)\,
             A(\hat s_1\cdot\hat n)\,\frac{dl}{\rho^2} .

2. **Scattering angle as the variable** (:func:`pencil_geometry`,
   :func:`path_of_chi`). In the triangle (emission, scattering, module) the
   angles are :math:`\theta`, :math:`\pi - \chi` and :math:`\chi - \theta`.
   The law of sines gives

   .. math::
       \rho = \frac{r\sin\theta}{\sin\chi},\qquad
       l = \frac{r\sin(\chi - \theta)}{\sin\chi} = r(\cos\theta - \sin\theta\cot\chi),

   hence

   .. math::
       S(\chi) = l + \rho = r\Big[\cos\theta + \sin\theta\tan\frac\chi 2\Big],
       \qquad dl = \frac{r\sin\theta}{\sin^2\chi}\,d\chi,
       \qquad \frac{dl}{\rho^2} = \frac{d\chi}{r\sin\theta} .

   The direction after the scattering is
   :math:`\hat s_1 = \cos\chi\,\hat s_0 + \sin\chi\,\hat e_\perp`, so
   :math:`\hat s_1\cdot\hat n = c_1\cos\chi + c_3\sin\chi`. The scattering
   at the emission point is :math:`\chi = \theta`, the one at infinity
   :math:`\chi = \pi`:

   .. math::
       N_1 = \frac{\mu_s}{r\sin\theta}\int_\theta^\pi
             e^{-\mu_t S(\chi)}\,p(\cos\chi)\,
             A(c_1\cos\chi + c_3\sin\chi)\,d\chi

   (:func:`order1_integrand`). With :math:`A = 1` this is the density of
   :func:`lighthit.single.single_scattering_rate` after the change of
   variable :math:`dS = (S - r\cos\theta)/\rho\;dl`.

3. **Time bins** (:func:`pencil_order1_bins`). The light arrives at
   :math:`t = t_{emit} + S/v`. A bin :math:`[t_k, t_{k+1}]` is the interval
   of :math:`\chi` between the inverses (:func:`chi_of_path`)

   .. math::
       \chi(S) = 2\arctan\frac{S/r - \cos\theta}{\sin\theta},
       \qquad S = v\,(t - t_{emit}),

   and no light arrives before :math:`S = r`. Each interval is integrated
   by adaptive quadrature. A pencil pointing away from the module
   (:math:`\cos\theta < 0`) is integrated in :math:`l` instead
   (:func:`order1_integrand_of_l`): there :math:`\chi` spans only
   :math:`[\theta, \pi]`, the factor :math:`1/\sin\theta` grows without
   bound, and the quadrature in :math:`\chi` loses accuracy as
   :math:`\theta \to \pi` (relative error 1e-6 at :math:`\sin\theta =`
   1e-11 and 1.6e-3 at 1e-13 for :math:`g = 0.9`, :math:`r = 5` m, against
   the limit :math:`\theta = \pi`; ``tests/test_prompt.py``). In :math:`l`

   .. math::
       \rho^2 = r^2 + l^2 - 2rl\cos\theta,\qquad
       \cos\chi = \frac{r\cos\theta - l}{\rho},\qquad
       \hat s_1\cdot\hat n = \frac{r(c_1\cos\theta + c_3\sin\theta) - l\,c_1}{\rho},

   and the bin edges are :math:`l(S) = (S^2 - r^2)/(2(S - r\cos\theta))`,
   the root of :math:`S = l + \rho`.

4. **Monte Carlo** (:func:`pencil_order1_monte_carlo`): :math:`l` is drawn
   from :math:`\mu_t e^{-\mu_t l}` and the integrand of step 1 divided by
   this density is averaged.

5. **Cherenkov cone** (:func:`ring_order1_bins`): the pencils
   :math:`\hat s_0(\varphi) = \cos\theta_c\,\hat u + \sin\theta_c(\cos\varphi\,
   \hat e_1 + \sin\varphi\,\hat e_2)` of a point of a track are averaged,
   :math:`\frac{1}{2\pi}\int_{-\pi}^{\pi} N_1(\varphi)\,d\varphi`.

Limits. :math:`\theta \to 0` (the pencil aimed at the module): the integral
of step 1 diverges at the module, order 1 is singular. :math:`\theta \to \pi`
(the pencil aimed away): :math:`N_1` is finite, but all scatterings have
:math:`\chi = \pi` and the variable of step 2 cannot be used. Both are
rejected by :func:`pencil_geometry`.

The prompt route and its checks against this module: ``docs/prompt.md``,
``scripts/prompt_algorithms.py``.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad

from .ballistic import acceptance_from_coefficients

__all__ = ["pencil_geometry", "pencil_order1_bins", "pencil_order1_monte_carlo",
           "ring_order1_bins"]

#: :math:`\sin\theta` at or below this value counts as zero: the pencil is
#: aimed at the module or away from it (:func:`pencil_geometry`).
AIMED_SINE = 1e-14

#: Smallest distance (rad) between :math:`\theta` and the break of the
#: quadrature (:func:`forward_peak_break`). It places a break only.
MINIMUM_BREAK = 0.05

#: Lower bound of :math:`|g|` in the width of the forward peak, so that the
#: width stays finite for :math:`g \to 0` (:func:`forward_peak_break`).
MINIMUM_G = 1e-3

#: Largest number of subintervals of the adaptive quadrature in :math:`\chi`.
CHI_SUBINTERVALS = 400

#: Largest number of subintervals of the adaptive quadrature in the azimuth.
AZIMUTH_SUBINTERVALS = 200

#: Relative tolerance of the quadrature in :math:`\chi` inside the average
#: over the azimuth (:func:`ring_order1_bins`); tighter than the default
#: tolerance of the azimuthal rule, whose integrand it is.
RING_CHI_TOLERANCE = 1e-9

#: A module whose lateral distance from the cone axis is below this (m) is
#: taken as lying on the axis (:func:`cone_frame`).
ON_AXIS_M = 1e-12

#: An axis with :math:`|u_z|` below this takes its helper vector along
#: :math:`\hat z`, any other along :math:`\hat x` (:func:`cone_frame`); any
#: value between 0 and 1 keeps the helper away from the axis.
NEAR_Z_AXIS = 0.9


class PencilGeometry(NamedTuple):
    r"""One pencil seen from one module (:func:`pencil_geometry`); unpacks as ``r, theta, c1, c3, e_perp``.

    Attributes
    ----------
    r : float
        Distance from the emission point to the module, m.
    theta : float
        Angle between the pencil and the direction of the module, rad.
    c1 : float
        :math:`\hat s_0\cdot\hat n`.
    c3 : float
        :math:`\hat e_\perp\cdot\hat n`.
    e_perp : (3,) array
        :math:`\hat e_\perp`, the unit vector of the plane of the pencil and
        the module that is perpendicular to the pencil.
    """
    r: float
    theta: float
    c1: float
    c3: float
    e_perp: np.ndarray


class OrderOneBins(NamedTuple):
    """Order 1 of one source at one module; unpacks as ``charge, bins``.

    Attributes
    ----------
    charge : float
        :math:`N_1` over all times, per emitted photon, 1/m^2 times the unit
        of the acceptance.
    bins : (K,) array
        The part of :math:`N_1` that arrives in each time bin.
    """
    charge: float
    bins: np.ndarray


class MonteCarloEstimate(NamedTuple):
    """Result of :func:`pencil_order1_monte_carlo`; unpacks as ``mean, standard_error``.

    Attributes
    ----------
    mean : float
        Estimate of :math:`N_1`.
    standard_error : float
        Its standard error.
    """
    mean: float
    standard_error: float


# ---------------------------------------------------------------------------
# Step 2: geometry of one pencil and one module
# ---------------------------------------------------------------------------

def pencil_geometry(position_m: ArrayLike, direction: ArrayLike, receiver_m: ArrayLike,
                    look: ArrayLike) -> PencilGeometry:
    r"""Distance, angle and acceptance cosines of one pencil and one module (step 2).

    .. math::
        r = |\vec R - \vec x|,\quad \cos\theta = \hat r\cdot\hat s_0,\quad
        \hat e_\perp = \frac{\hat r - \cos\theta\,\hat s_0}{\sin\theta},\quad
        c_1 = \hat s_0\cdot\hat n,\quad c_3 = \hat e_\perp\cdot\hat n .

    Parameters
    ----------
    position_m : (3,) array
        Emission point :math:`\vec x`, m.
    direction : (3,) array
        Direction of the pencil; normalised here.
    receiver_m : (3,) array
        Module :math:`\vec R`, m.
    look : (3,) array
        Axis of the module; normalised here.

    Returns
    -------
    PencilGeometry
        ``(r, theta, c1, c3, e_perp)``.

    Raises
    ------
    ValueError
        :math:`\sin\theta \le` :data:`AIMED_SINE`: the pencil is aimed at the
        module (order 1 is singular) or away from it (the scattering angle
        cannot serve as the variable).

    Example
    -------
    A pencil along :math:`z`, the module 1 m away on the :math:`x` axis,
    looking along :math:`x`:

    >>> r, theta, c1, c3, e_perp = pencil_geometry([0, 0, 0], [0, 0, 1], [1, 0, 0], [1, 0, 0])
    >>> r, round(float(np.degrees(theta)), 9), c1, c3, e_perp
    (1.0, 90.0, 0.0, 1.0, array([1., 0., 0.]))
    """
    x = np.asarray(position_m, float)
    s0 = np.asarray(direction, float)
    s0 = s0 / np.linalg.norm(s0)
    n = np.asarray(look, float)
    n = n / np.linalg.norm(n)
    d = np.asarray(receiver_m, float) - x
    r = float(np.linalg.norm(d))
    r_hat = d / r
    cosine = float(r_hat @ s0)
    perp = r_hat - cosine * s0
    sine = float(np.linalg.norm(perp))
    if sine <= AIMED_SINE:
        if cosine > 0:
            raise ValueError("pencil points exactly at the module; order 1 is singular")
        raise ValueError("pencil points exactly away from the module; "
                         "the scattering angle cannot parametrise order 1")
    e_perp = perp / sine
    theta = float(np.arctan2(sine, cosine))
    return PencilGeometry(r, theta, float(s0 @ n), float(e_perp @ n), e_perp)


def path_of_chi(chi: float, r: float, theta: float) -> float:
    r"""Total path :math:`S(\chi) = r\,[\cos\theta + \sin\theta\tan(\chi/2)]` of a photon scattered by :math:`\chi` (step 2).

    Parameters
    ----------
    chi : float
        Scattering angle, rad, :math:`\theta \le \chi < \pi`.
    r : float
        Distance from the emission point to the module, m.
    theta : float
        Angle between the pencil and the direction of the module, rad.

    Returns
    -------
    float
        m.

    Example
    -------
    :math:`\theta = 60^\circ` and :math:`\chi = 120^\circ`: the triangle is
    equilateral, :math:`S = l + \rho = 2r`. At :math:`\chi = \theta` the
    photon scatters at once and :math:`S = r`.

    >>> round(float(path_of_chi(np.radians(120), 3.0, np.radians(60))), 12)
    6.0
    >>> round(float(path_of_chi(np.radians(60), 3.0, np.radians(60))), 12)
    3.0
    """
    return r * (np.cos(theta) + np.sin(theta) * np.tan(0.5 * chi))


def chi_of_path(path: float, r: float, theta: float) -> float:
    r"""Scattering angle :math:`\chi(S) = 2\arctan[(S/r - \cos\theta)/\sin\theta]`, the inverse of :func:`path_of_chi` (step 3).

    Parameters
    ----------
    path : float
        Total path :math:`S \ge r`, m.
    r : float
        Distance from the emission point to the module, m.
    theta : float
        Angle between the pencil and the direction of the module, rad.

    Returns
    -------
    float
        rad.

    Example
    -------
    >>> round(float(np.degrees(chi_of_path(6.0, 3.0, np.radians(60)))), 9)
    120.0
    """
    sine, cosine = np.sin(theta), np.cos(theta)
    value = (path / r - cosine) / sine
    return 2.0 * np.arctan(value)


def order1_integrand(chi: float, r: float, theta: float, c1: float, c3: float, medium,
                     alpha: ArrayLike) -> float:
    r"""Density of :math:`N_1` in the scattering angle (step 2).

    .. math::
        \frac{dN_1}{d\chi} = \frac{\mu_s}{r\sin\theta}\,e^{-\mu_t S(\chi)}\,
        p(\cos\chi)\,A(c_1\cos\chi + c_3\sin\chi) .

    Parameters
    ----------
    chi : float
        Scattering angle, rad.
    r, theta, c1, c3 : float
        Geometry of the pencil (:class:`PencilGeometry`).
    medium : lighthit.medium.Medium
        Read: ``scattering_per_m``, ``extinction_per_m``, ``g``.
    alpha : (L,) array
        Legendre coefficients of the acceptance.

    Returns
    -------
    float
        1/m^2 per radian, times the unit of the acceptance.

    Example
    -------
    Isotropic scattering (:math:`p = 1/4\pi`) and :math:`A = 1`, at
    :math:`\chi = \theta = 90^\circ` and :math:`r = 1` m, where
    :math:`S = r`: :math:`\mu_s e^{-\mu_t}/(4\pi)`.

    >>> from lighthit.medium import Medium
    >>> medium = Medium(absorption_per_m=0.02, scattering_per_m=0.03, g=0.0, group_index=1.36)
    >>> value = order1_integrand(np.pi / 2, 1.0, np.pi / 2, 0.0, 1.0, medium, [4 * np.pi])
    >>> round(float(value / (0.03 * np.exp(-0.05) / (4 * np.pi))), 12)
    1.0
    """
    sine = np.sin(theta)
    path = path_of_chi(chi, r, theta)
    cos_arrival_look = np.cos(chi) * c1 + np.sin(chi) * c3
    acceptance = float(acceptance_from_coefficients(alpha, np.clip([cos_arrival_look], -1, 1))[0])
    return (medium.scattering_per_m / (r * sine)
            * np.exp(-medium.extinction_per_m * path)
            * float(medium.phase_function(np.cos(chi))) * acceptance)


# ---------------------------------------------------------------------------
# Step 3: quadrature over the scattering angle, total and by time bin
# ---------------------------------------------------------------------------

def order1_integrand_of_l(l: float, r: float, theta: float, c1: float, c3: float, medium,
                          alpha: ArrayLike) -> float:
    r"""Density of :math:`N_1` in the path :math:`l` to the scattering (step 3, pencils pointing away).

    .. math::
        \frac{dN_1}{dl} = \mu_s\,e^{-\mu_t (l + \rho)}\,p(\cos\chi)\,
        A(\hat s_1\cdot\hat n)\,\frac{1}{\rho^2},

    with :math:`\rho`, :math:`\cos\chi` and :math:`\hat s_1\cdot\hat n`
    of step 3; unlike :func:`order1_integrand` it holds at :math:`\theta = \pi`.

    Parameters
    ----------
    l : float
        Path from the emission point to the scattering, m.
    r, theta, c1, c3 : float
        Geometry of the pencil (:class:`PencilGeometry`).
    medium : lighthit.medium.Medium
        Read: ``scattering_per_m``, ``extinction_per_m``, ``g``.
    alpha : (L,) array
        Legendre coefficients of the acceptance.

    Returns
    -------
    float
        1/m^3, times the unit of the acceptance.

    Example
    -------
    At :math:`\theta = \pi` the photon scatters straight back: with
    :math:`l = 1` m and :math:`r = 1` m, :math:`\rho = 2` m and
    :math:`S = 3` m; isotropic scattering and :math:`A = 1` give
    :math:`\mu_s e^{-3\mu_t}/(4\pi \cdot 4)`.

    >>> from lighthit.medium import Medium
    >>> medium = Medium(absorption_per_m=0.02, scattering_per_m=0.03, g=0.0, group_index=1.36)
    >>> value = order1_integrand_of_l(1.0, 1.0, np.pi, 0.0, 1.0, medium, [4 * np.pi])
    >>> round(float(value / (0.03 * np.exp(-0.15) / (16 * np.pi))), 12)
    1.0
    """
    cosine, sine = np.cos(theta), np.sin(theta)
    rho = np.sqrt(r * r + l * l - 2 * r * l * cosine)
    cos_chi = (r * cosine - l) / rho
    cos_arrival_look = (r * (c1 * cosine + c3 * sine) - l * c1) / rho
    acceptance = float(acceptance_from_coefficients(alpha, np.clip([cos_arrival_look], -1, 1))[0])
    return (medium.scattering_per_m * np.exp(-medium.extinction_per_m * (l + rho))
            * float(medium.phase_function(np.clip(cos_chi, -1, 1))) * acceptance / (rho * rho))


def l_of_path(path: float, r: float, theta: float) -> float:
    r"""Path to the scattering :math:`l(S) = (S^2 - r^2)/(2(S - r\cos\theta))` of a total path :math:`S \ge r` (step 3).

    The root of :math:`S = l + \sqrt{r^2 + l^2 - 2rl\cos\theta}`.

    Example
    -------
    :math:`\theta = \pi`: :math:`S = r + 2l`, so :math:`S = 5` m and
    :math:`r = 3` m give :math:`l = 1` m.

    >>> float(l_of_path(5.0, 3.0, np.pi))
    1.0
    """
    return (path * path - r * r) / (2 * (path - r * np.cos(theta)))


def _backward_charges(args: tuple, *, r: float, theta: float, edges_ns: np.ndarray, emission_time_ns: float,
                      speed_m_per_ns: float, epsrel: float) -> OrderOneBins:
    r""":math:`N_1` and its bins by quadrature in :math:`l` from 0 to :math:`\infty`, between :math:`l(S_k)` and :math:`l(S_{k+1})`."""
    charge = quad(order1_integrand_of_l, 0, np.inf, args=args, epsrel=epsrel, epsabs=0,
                  limit=CHI_SUBINTERVALS)[0]
    bins = np.zeros(len(edges_ns) - 1)
    for k in range(len(bins)):
        low_path = speed_m_per_ns * (edges_ns[k] - emission_time_ns)
        high_path = speed_m_per_ns * (edges_ns[k + 1] - emission_time_ns)
        if high_path <= r:
            continue
        low = 0.0 if low_path <= r else l_of_path(low_path, r, theta)
        bins[k] = quad(order1_integrand_of_l, low, l_of_path(high_path, r, theta), args=args,
                       epsrel=epsrel, epsabs=0, limit=CHI_SUBINTERVALS)[0]
    return OrderOneBins(charge, bins)


def forward_peak_break(theta: float, g: float) -> float:
    r"""Where the quadrature in :math:`\chi` is split: one width of the forward peak above :math:`\theta`.

    Near :math:`\chi = 0` the Henyey-Greenstein denominator is
    :math:`1 + g^2 - 2g\cos\chi \approx (1 - g)^2 + g\chi^2`, so the peak has
    the width :math:`\chi_w = (1 - |g|)/\sqrt{|g|}`. The break is

    .. math::
        \chi_b = \min\big(\pi,\ \theta + \max(0.05,\ \chi_w)\big) ,

    with :math:`|g|` bounded from below by :data:`MINIMUM_G`. The break
    separates the steep part of the integrand from the smooth one; it does
    not change the integral.

    Parameters
    ----------
    theta : float
        Lower limit of the integral, rad.
    g : float
        Henyey-Greenstein asymmetry; the mean cosine of any other function.

    Returns
    -------
    float
        rad.

    Example
    -------
    For :math:`g = 0.81`: :math:`\chi_w = 0.19/0.9 = 0.2111`.

    >>> round(float(forward_peak_break(0.5, 0.81)), 4)
    0.7111
    """
    return min(np.pi, theta + max(MINIMUM_BREAK, (1 - abs(g)) / max(abs(g), MINIMUM_G) ** .5))


def _total_charge(args: tuple, theta: float, forward: float, epsrel: float) -> float:
    r""":math:`N_1 = \int_\theta^\pi (dN_1/d\chi)\,d\chi`, in two pieces split at the break ``forward``."""
    charge = quad(order1_integrand, theta, forward, args=args, epsrel=epsrel,
                  epsabs=0, limit=CHI_SUBINTERVALS)[0]
    if forward < np.pi:
        charge += quad(order1_integrand, forward, np.pi, args=args, epsrel=epsrel,
                       epsabs=0, limit=CHI_SUBINTERVALS)[0]
    return charge


def _bin_charges(args: tuple, *, r: float, theta: float, forward: float, edges_ns: np.ndarray,
                 emission_time_ns: float, speed_m_per_ns: float, epsrel: float) -> np.ndarray:
    r"""The part of :math:`N_1` in each time bin: the integral between :math:`\chi(S_k)` and :math:`\chi(S_{k+1})`.

    :math:`S_k = v\,(t_k - t_{emit})`. A bin that ends before :math:`S = r`
    is empty; a bin that starts before it starts at :math:`\chi = \theta`.
    """
    bins = np.zeros(len(edges_ns) - 1)
    for k in range(len(bins)):
        low_path = speed_m_per_ns * (edges_ns[k] - emission_time_ns)
        high_path = speed_m_per_ns * (edges_ns[k + 1] - emission_time_ns)
        if high_path <= r:
            continue
        low = theta if low_path <= r else chi_of_path(low_path, r, theta)
        high = chi_of_path(high_path, r, theta)
        if high <= low:
            continue
        points = [p for p in (forward,) if low < p < high]
        bins[k] = quad(order1_integrand, low, high, args=args, epsrel=epsrel,
                       epsabs=0, limit=CHI_SUBINTERVALS, points=points or None)[0]
    return bins


def pencil_order1_bins(r: float, theta: float, c1: float, c3: float, medium, alpha: ArrayLike,
                       relative_edges_ns: ArrayLike, *,
                       emission_time_ns: float = 0.0, time_origin_ns: float = 0.0,
                       epsrel: float = 1e-10) -> OrderOneBins:
    r"""Order 1 of one pencil at one module by adaptive quadrature: total and by time bin (steps 2 and 3).

    .. math::
        N_1 = \frac{\mu_s}{r\sin\theta}\int_\theta^\pi
              e^{-\mu_t S(\chi)}\,p(\cos\chi)\,A(c_1\cos\chi + c_3\sin\chi)\,d\chi,

    and for a bin the same integral between :math:`\chi(S_k)` and
    :math:`\chi(S_{k+1})`, :math:`S_k = v\,(t_k - t_{emit})`. A pencil
    pointing away from the module (:math:`\cos\theta < 0`) is integrated
    in :math:`l` (:func:`order1_integrand_of_l`), which stays accurate as
    :math:`\theta \to \pi`.

    Parameters
    ----------
    r, theta, c1, c3 : float
        Geometry of the pencil (:func:`pencil_geometry`): m, rad, 1, 1.
    medium : lighthit.medium.Medium
        Read: ``scattering_per_m``, ``extinction_per_m``, ``g``,
        ``speed_m_per_ns``.
    alpha : (L,) array
        Legendre coefficients of the acceptance.
    relative_edges_ns : (K + 1,) array
        Bin edges relative to ``time_origin_ns``, ns.
    emission_time_ns : float
        Time :math:`t_{emit}` at which the photon leaves, ns.
    time_origin_ns : float
        Origin of the bin edges, ns.
    epsrel : float
        Relative tolerance of each quadrature.

    Returns
    -------
    OrderOneBins
        ``(charge, bins)`` per emitted photon and unit effective area.
        ``charge`` is integrated over all times; ``bins`` covers only the
        requested window.

    Example
    -------
    The quadrature and the Monte Carlo of step 4 share no variable and agree
    within the statistical error:

    >>> from lighthit.medium import Medium
    >>> medium = Medium(absorption_per_m=0.02, scattering_per_m=0.03, g=0.9, group_index=1.36)
    >>> geometry = pencil_geometry([0, 0, 0], [0, 0, 1], [1.0, 0, 5.0], [0, 0, 1])
    >>> charge, bins = pencil_order1_bins(geometry.r, geometry.theta, geometry.c1, geometry.c3, medium,
    ...                                   [4 * np.pi], [0.0, 1000.0])
    >>> mean, error = pencil_order1_monte_carlo([0, 0, 0], [0, 0, 1], [1.0, 0, 5.0], [0, 0, 1], medium,
    ...                                         [4 * np.pi], samples=100_000, seed=1)
    >>> bool(abs(charge - mean) < 4 * error)
    True

    No light arrives before the straight flight :math:`r/v`, and almost all
    of it within 1000 ns:

    >>> early = pencil_order1_bins(geometry.r, geometry.theta, geometry.c1, geometry.c3, medium,
    ...                            [4 * np.pi], [0.0, 0.99 * geometry.r / medium.speed_m_per_ns])
    >>> float(early.bins[0]), bool(0.999 * charge < bins[0] <= charge)
    (0.0, True)
    """
    edges = np.asarray(relative_edges_ns, float) + float(time_origin_ns)
    args = (r, theta, c1, c3, medium, alpha)
    if np.cos(theta) < 0:
        return _backward_charges(args, r=r, theta=theta, edges_ns=edges, emission_time_ns=emission_time_ns,
                                 speed_m_per_ns=medium.speed_m_per_ns, epsrel=epsrel)
    forward = forward_peak_break(theta, medium.phase_function.mean_cosine)
    charge = _total_charge(args, theta, forward, epsrel)
    bins = _bin_charges(args, r=r, theta=theta, forward=forward, edges_ns=edges,
                        emission_time_ns=emission_time_ns, speed_m_per_ns=medium.speed_m_per_ns,
                        epsrel=epsrel)
    return OrderOneBins(charge, bins)


# ---------------------------------------------------------------------------
# Step 4: Monte Carlo
# ---------------------------------------------------------------------------

def pencil_order1_monte_carlo(position_m: ArrayLike, direction: ArrayLike, receiver_m: ArrayLike,
                              look: ArrayLike, medium, alpha: ArrayLike, *,
                              samples: int = 200_000, seed: int = 0) -> MonteCarloEstimate:
    r"""Order 1 of one pencil at one module by Monte Carlo (step 4).

    The distance :math:`l` to the first interaction is drawn from
    :math:`\mu_t e^{-\mu_t l}`. The integrand of step 1 divided by this
    density is the score

    .. math::
        w = \frac{\mu_s}{\mu_t}\,p(\hat s_0\cdot\hat s_1)\,
            \frac{e^{-\mu_t\rho}}{\rho^2}\,A(\hat s_1\cdot\hat n),

    with :math:`\vec\rho` from the interaction point to the module and
    :math:`\hat s_1 = \vec\rho/\rho`. Its mean is :math:`N_1`; neither
    :math:`\chi` nor :math:`S` is used.

    Parameters
    ----------
    position_m, direction, receiver_m, look : (3,) arrays
        Emission point (m), direction of the pencil, module (m) and its
        axis; the two directions are normalised here.
    medium : lighthit.medium.Medium
        Read: ``scattering_per_m``, ``extinction_per_m``, ``g``.
    alpha : (L,) array
        Legendre coefficients of the acceptance.
    samples : int
        Number of sampled interactions.
    seed : int
        Seed of the random numbers.

    Returns
    -------
    MonteCarloEstimate
        ``(mean, standard_error)``, 1/m^2 times the unit of the acceptance.

    Example
    -------
    See :func:`pencil_order1_bins`, which this estimate reproduces.
    """
    rng = np.random.default_rng(seed)
    s0 = np.asarray(direction, float)
    s0 = s0 / np.linalg.norm(s0)
    n = np.asarray(look, float)
    n = n / np.linalg.norm(n)
    mu_t = medium.extinction_per_m
    length = rng.exponential(1.0 / mu_t, size=samples)
    point = np.asarray(position_m, float)[None, :] + length[:, None] * s0[None, :]
    towards = np.asarray(receiver_m, float)[None, :] - point
    rho = np.linalg.norm(towards, axis=1)
    s1 = towards / rho[:, None]
    score = ((medium.scattering_per_m / mu_t) * medium.phase_function(s1 @ s0)
             * np.exp(-mu_t * rho) / rho ** 2
             * acceptance_from_coefficients(alpha, np.clip(s1 @ n, -1, 1)))
    return MonteCarloEstimate(float(score.mean()), float(score.std(ddof=1) / np.sqrt(samples)))


# ---------------------------------------------------------------------------
# Step 5: average over the azimuth of a Cherenkov cone
# ---------------------------------------------------------------------------

def cone_frame(axis: ArrayLike, to_receiver_m: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Axis of the cone and two unit vectors across it, the first towards the module (step 5).

    .. math::
        \hat u = \frac{\text{axis}}{|\text{axis}|},\qquad
        \hat e_1 = \frac{\vec d - (\vec d\cdot\hat u)\,\hat u}
                        {|\vec d - (\vec d\cdot\hat u)\,\hat u|},\qquad
        \hat e_2 = \hat u\times\hat e_1 ,

    with :math:`\vec d` the vector to the module. The pencil of the azimuth
    :math:`\varphi = 0` is then the one closest to the direction of the
    module. For a module on the axis (lateral part below :data:`ON_AXIS_M`)
    all azimuths are equivalent and :math:`\hat e_1 = \hat u\times\hat h`
    with a helper :math:`\hat h` away from the axis (:data:`NEAR_Z_AXIS`).

    Parameters
    ----------
    axis : (3,) array
        Direction of the track; normalised here.
    to_receiver_m : (3,) array
        :math:`\vec d = \vec R - \vec x`, m.

    Returns
    -------
    u, e1, e2 : (3,) arrays

    Example
    -------
    >>> u, e1, e2 = cone_frame([0, 0, 2], [3.0, 0.0, 1.0])
    >>> u, e1, e2
    (array([0., 0., 1.]), array([1., 0., 0.]), array([0., 1., 0.]))
    """
    u = np.asarray(axis, float)
    u = u / np.linalg.norm(u)
    helper = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < NEAR_Z_AXIS else np.array([1.0, 0.0, 0.0])
    d = np.asarray(to_receiver_m, float)
    lateral = d - (d @ u) * u
    if np.linalg.norm(lateral) > ON_AXIS_M:
        e1 = lateral / np.linalg.norm(lateral)
    else:
        e1 = np.cross(u, helper)
    e1 = e1 / np.linalg.norm(e1)
    e2 = np.cross(u, e1)
    return u, e1, e2


def ring_order1_bins(position_m: ArrayLike, axis: ArrayLike, cone_cosine: float, receiver_m: ArrayLike,
                     look: ArrayLike, medium, alpha: ArrayLike, relative_edges_ns: ArrayLike, *,
                     emission_time_ns: float = 0.0, time_origin_ns: float = 0.0,
                     phi_nodes: int | None = None, epsrel: float = 1e-8) -> OrderOneBins:
    r"""Order 1 of one point of a Cherenkov cone, averaged over its azimuth (step 5).

    .. math::
        \bar N_1 = \frac{1}{2\pi}\int_{-\pi}^{\pi} N_1\big(\hat s_0(\varphi)\big)\,d\varphi,
        \qquad \hat s_0(\varphi) = \cos\theta_c\,\hat u
        + \sin\theta_c\,(\cos\varphi\,\hat e_1 + \sin\varphi\,\hat e_2),

    with :math:`N_1` of :func:`pencil_order1_bins` and the frame of
    :func:`cone_frame`. By default the azimuth is integrated adaptively, with
    a break at :math:`\varphi = 0`, the pencil closest to the direction of
    the module; the total and every bin are integrated separately. With
    ``phi_nodes`` the average is the midpoint rule on that many equal
    intervals. Intended for small reference problems only: one call takes
    seconds.

    Parameters
    ----------
    position_m : (3,) array
        Emission point, m.
    axis : (3,) array
        Direction of the track; normalised here.
    cone_cosine : float
        :math:`\cos\theta_c`.
    receiver_m, look : (3,) arrays
        Module (m) and its axis.
    medium : lighthit.medium.Medium
        Optical properties.
    alpha : (L,) array
        Legendre coefficients of the acceptance.
    relative_edges_ns : (K + 1,) array
        Bin edges relative to ``time_origin_ns``, ns.
    emission_time_ns, time_origin_ns : float
        Emission time and origin of the edges, ns.
    phi_nodes : int, optional
        Number of midpoint nodes in the azimuth; adaptive quadrature if
        omitted.
    epsrel : float
        Relative tolerance of the adaptive rule in the azimuth. The inner
        quadrature in :math:`\chi` uses :data:`RING_CHI_TOLERANCE`.

    Returns
    -------
    OrderOneBins
        ``(charge, bins)`` per emitted photon and unit effective area.

    Example
    -------
    A module on the axis of the cone with its own axis along it: every
    azimuth gives the same pencil, and the average is the pencil itself.

    >>> from lighthit.medium import Medium
    >>> medium = Medium(absorption_per_m=0.02, scattering_per_m=0.03, g=0.9, group_index=1.36)
    >>> ring = ring_order1_bins([0, 0, 0], [0, 0, 1], 0.6, [0, 0, 5.0], [0, 0, 1], medium, [4 * np.pi],
    ...                         [0.0, 100.0], phi_nodes=3)
    >>> geometry = pencil_geometry([0, 0, 0], [0.8, 0, 0.6], [0, 0, 5.0], [0, 0, 1])
    >>> pencil = pencil_order1_bins(geometry.r, geometry.theta, geometry.c1, geometry.c3, medium,
    ...                             [4 * np.pi], [0.0, 100.0], epsrel=1e-9)
    >>> bool(np.isclose(ring.charge, pencil.charge, rtol=1e-8)), bool(np.allclose(ring.bins, pencil.bins, rtol=1e-8))
    (True, True)
    """
    d = np.asarray(receiver_m, float) - np.asarray(position_m, float)
    u, e1, e2 = cone_frame(axis, d)
    sine = np.sqrt(1 - cone_cosine ** 2)
    edges = np.asarray(relative_edges_ns, float)

    def pencil(phi: float) -> OrderOneBins:
        """Order 1 of the pencil of the azimuth ``phi``."""
        s0 = cone_cosine * u + sine * (np.cos(phi) * e1 + np.sin(phi) * e2)
        r, theta, c1, c3, _ = pencil_geometry(position_m, s0, receiver_m, look)
        return pencil_order1_bins(r, theta, c1, c3, medium, alpha, edges,
                                  emission_time_ns=emission_time_ns,
                                  time_origin_ns=time_origin_ns, epsrel=RING_CHI_TOLERANCE)

    if phi_nodes is not None:
        return _midpoint_average(pencil, phi_nodes)
    return _adaptive_average(pencil, n_bins=len(edges) - 1, epsrel=epsrel)


def _midpoint_average(pencil, phi_nodes: int) -> OrderOneBins:
    r"""Mean of the pencils at :math:`\varphi_j = -\pi + (j + \tfrac12)\,2\pi/J`, :math:`j = 0 \dots J - 1`."""
    nodes = (np.arange(phi_nodes) + 0.5) * 2 * np.pi / phi_nodes - np.pi
    values = [pencil(phi) for phi in nodes]
    charge = float(np.mean([v[0] for v in values]))
    bins = np.mean([v[1] for v in values], axis=0)
    return OrderOneBins(charge, bins)


def _adaptive_average(pencil, *, n_bins: int, epsrel: float) -> OrderOneBins:
    r""":math:`\frac{1}{2\pi}\int_{-\pi}^{\pi}` of the total and of each bin, adaptively, with a break at :math:`\varphi = 0`."""
    charge = quad(lambda phi: pencil(phi)[0], -np.pi, np.pi, points=[0.0],
                  epsrel=epsrel, limit=AZIMUTH_SUBINTERVALS)[0] / (2 * np.pi)
    bins = np.array([
        quad(lambda phi, k=k: pencil(phi)[1][k], -np.pi, np.pi, points=[0.0],
             epsrel=epsrel, limit=AZIMUTH_SUBINTERVALS)[0] / (2 * np.pi)
        for k in range(n_bins)])
    return OrderOneBins(charge, bins)
