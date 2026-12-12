r"""Two angles in place of the Gaussian angular spread of a pencil group, for screening.

Why
---
A pencil group seen from an OM has a mean angle :math:`\theta` to the OM
direction and an angular spread (the spread of its directions and of its
positions seen from the distance :math:`r`). The detailed order 1 integrates
the spread with a 3 x 3 Gauss-Hermite cubature in the plane of the angles
(:func:`lighthit._receiver_first_groups.pencil_groups`). The screening pass,
which only decides which OMs get the detailed pass, uses two angles with
weights instead: two lookups per group in place of nine.

Notation
--------
=======================  =============================  ======================
symbol                   name in the code               unit
=======================  =============================  ======================
:math:`\vec\theta`       angle of a direction to the    rad
                         OM direction, in the plane
:math:`(u, v)`           ``u``, ``v``, mean of          rad
                         :math:`\vec\theta` on the
                         principal axes
:math:`\sigma_u^2,       ``var_u``, ``var_v``           rad\ :sup:`2`
\sigma_v^2`
:math:`\alpha`           ``cap``, angular radius of     rad
                         the glass, :math:`\arcsin R/r`
:math:`\rho`             regularised radius,            rad
                         :math:`\sqrt{|\vec\theta|^2
                         + \alpha^2}`
:math:`p_i,\ \theta_i`   weights and angles of the      1, rad
                         two nodes
=======================  =============================  ======================

Method
------
:math:`\vec\theta` is Gaussian with mean :math:`(u, v)` and variances
:math:`\sigma_u^2, \sigma_v^2`. The order-1 charge of a direction varies
roughly as :math:`1/\rho` near the OM direction, so the rule is built for
the measure :math:`d\nu = dP/\rho`.

1. **Moments of** :math:`\nu` (:func:`radial_rule`). With
   :math:`1/\sqrt{s} = \tfrac{2}{\sqrt\pi}\int_0^\infty e^{-t^2 s}\,dt` and,
   for a Gaussian component of mean :math:`\mu` and variance :math:`\sigma^2`,
   :math:`\langle e^{-t^2 x^2}\rangle = e^{-t^2\mu^2/a}/\sqrt a`,
   :math:`a = 1 + 2t^2\sigma^2`:

   .. math::
       \nu_0 = \Big\langle \frac1\rho \Big\rangle
       = \frac{2}{\sqrt\pi}\int_0^\infty
         \frac{e^{-t^2(u^2/a + v^2/b + \alpha^2)}}{\sqrt{ab}}\,dt ,
       \qquad
       \langle \rho \rangle = \frac{2}{\sqrt\pi}\int_0^\infty
         \frac{e^{-t^2(\dots)}}{\sqrt{ab}}
         \Big(\frac{\sigma_u^2}{a} + \frac{\sigma_v^2}{b}
              + \frac{u^2}{a^2} + \frac{v^2}{b^2} + \alpha^2\Big)\,dt ,

   with :math:`b = 1 + 2t^2\sigma_v^2`, and
   :math:`\langle\rho^2\rangle = u^2 + v^2 + \sigma_u^2 + \sigma_v^2 + \alpha^2`.
   Normalised by :math:`\nu_0`, the moments of :math:`\rho` under
   :math:`\nu` are :math:`m_1 = 1/\nu_0`,
   :math:`m_2 = \langle\rho\rangle/\nu_0` and
   :math:`m_3 = \langle\rho^2\rangle/\nu_0`.
2. **Integral over** :math:`t` (:func:`inverse_angle_rule`): with
   :math:`t = s_0 \tan\tau`, :math:`s_0 = (2(\sigma_u^2 + \sigma_v^2) + u^2
   + v^2 + \alpha^2)^{-1/2}`, the integrals run over
   :math:`\tau \in [0, \pi/2]` with a 48-point Gauss-Legendre rule.
3. **Two nodes**: the Gauss rule of :math:`\nu` with two nodes
   :math:`\rho_\pm` is exact for polynomials of degree 3 in :math:`\rho`. Its
   nodes are the roots of
   :math:`\rho^2 - (m_1 + q)\rho + m_1 q - \mathrm{var} = 0`, where
   :math:`\mathrm{var} = m_2 - m_1^2` and
   :math:`q = (m_3 - 2m_1m_2 + m_1^3)/\mathrm{var}`:

   .. math::
       \rho_\pm = \tfrac12\Big(m_1 + q \pm \sqrt{(m_1 - q)^2 + 4\,\mathrm{var}}\Big) .

4. **Photon weights**: :math:`dP = \rho\, d\nu`, so the nodes carry
   :math:`p_\pm = \nu_0 w_\pm \rho_\pm` of the photons, and their angles are
   :math:`\theta_\pm = \sqrt{\rho_\pm^2 - \alpha^2}`.

The rule is exact for the mean of any :math:`f(\theta)` with
:math:`f\rho` a polynomial of degree 3 in :math:`\rho`; in particular
:math:`p_- + p_+ = 1` and
:math:`p_-\theta_-^2 + p_+\theta_+^2 = u^2 + v^2 + \sigma_u^2 + \sigma_v^2`
(``tests/test_receiver_radial_rule.py``). Only the weights of the photons
are changed; the OM kernel itself is not regularised.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

#: Nodes of the Gauss-Legendre rule in :math:`t`. With 48 nodes the mean of
#: :math:`1/\rho` of an isotropic Gaussian agrees with its closed form
#: :math:`\sqrt{\pi/2}\,\mathrm{erfcx}(\alpha/\sqrt2\sigma)/\sigma` to 2e-8
#: (``tests/test_receiver_radial_rule.py``).
INVERSE_ANGLE_NODES = 48

_LEGENDRE_NODES, _LEGENDRE_WEIGHTS = np.polynomial.legendre.leggauss(INVERSE_ANGLE_NODES)
#: Nodes :math:`\tau_k` of the Gauss-Legendre rule mapped to [0, pi/2].
GAUSS_TAU = 0.25 * math.pi * (_LEGENDRE_NODES + 1.0)
#: Weights of the nodes :math:`\tau_k`.
GAUSS_WEIGHTS = 0.25 * math.pi * _LEGENDRE_WEIGHTS


class InverseAngleRule(NamedTuple):
    r"""The rule in :math:`t = s_0\tan\tau` without the factor :math:`s_0`.

    Attributes
    ----------
    tangent : (K,) array
        :math:`\tan\tau_k`.
    weighted_sec2 : (K,) array
        :math:`w_k (1 + \tan^2\tau_k)`, the weight with
        :math:`dt/d\tau = s_0\sec^2\tau`.
    """
    tangent: np.ndarray
    weighted_sec2: np.ndarray


class RadialNodes(NamedTuple):
    """Two angles and their photon weights (:func:`radial_rule`).

    Attributes
    ----------
    p0, theta0 : float
        Weight and angle (rad) of the lower node.
    p1, theta1 : float
        Weight and angle (rad) of the upper node.
    """
    p0: float
    theta0: float
    p1: float
    theta1: float


@njit(cache=True, nogil=True)
def inverse_angle_rule(tau: np.ndarray, weight: np.ndarray) -> InverseAngleRule:
    r"""Factors of the :math:`t` integrals of :func:`radial_rule` that do not depend on the group.

    Parameters
    ----------
    tau : (K,) array
        Nodes :math:`\tau_k` in [0, pi/2], ``GAUSS_TAU``.
    weight : (K,) array
        Their weights, ``GAUSS_WEIGHTS``.

    Returns
    -------
    InverseAngleRule
        :math:`\tan\tau_k` and :math:`w_k\sec^2\tau_k`.

    Example
    -------
    >>> rule = inverse_angle_rule(GAUSS_TAU, GAUSS_WEIGHTS)
    >>> len(rule.tangent)
    48
    """
    tangent = np.empty(tau.shape[0])
    weighted_sec2 = np.empty(tau.shape[0])
    for k in range(tau.shape[0]):
        t = math.tan(tau[k])
        tangent[k] = t
        weighted_sec2[k] = weight[k] * (1.0 + t * t)
    return InverseAngleRule(tangent, weighted_sec2)


@njit(cache=True)
def radial_rule(u: float, v: float, var_u: float, var_v: float, cap: float, tangent: np.ndarray,
                weighted_sec2: np.ndarray) -> RadialNodes:
    r"""Two angles with photon weights for a Gaussian spread of angles about the OM direction.

    Steps 1-4 of the module docstring. A group without spread keeps its own
    angle, :math:`(1, |(u, v)|, 0, 0)`.

    Parameters
    ----------
    u, v : float
        Mean angle on the principal axes of the spread, rad.
    var_u, var_v : float
        Variances on the principal axes, rad\ :sup:`2`.
    cap : float
        Angular radius :math:`\alpha` of the glass, rad.
    tangent, weighted_sec2 : (K,) arrays
        The rule of :func:`inverse_angle_rule`.

    Returns
    -------
    RadialNodes
        :math:`p_-, \theta_-, p_+, \theta_+`.

    Raises
    ------
    ValueError
        When the moments allow no two-node rule with positive weights and
        :math:`\rho_\pm \ge \alpha`, or :math:`\theta_+ > \pi`; the caller
        then uses the full cubature.

    Example
    -------
    >>> rule = inverse_angle_rule(GAUSS_TAU, GAUSS_WEIGHTS)
    >>> p0, theta0, p1, theta1 = radial_rule(u=0.0, v=0.0, var_u=0.03**2, var_v=0.03**2, cap=0.008,
    ...     tangent=rule.tangent, weighted_sec2=rule.weighted_sec2)
    >>> round(p0 + p1, 10), round(p0 * theta0**2 + p1 * theta1**2, 10)
    (1.0, 0.0018)
    """
    if var_u == 0 and var_v == 0:
        return RadialNodes(1., math.hypot(u, v), 0., 0.)
    scale = 2 * (var_u + var_v) + u * u + v * v + cap * cap
    if scale <= 0:
        return RadialNodes(1., 0., 0., 0.)

    # 1-2. <1/rho> and <rho> by the rule in t = s0 tan(tau)
    s0 = 1 / math.sqrt(scale)
    inverse = 0.
    radial = 0.
    for k in range(len(tangent)):
        t = s0 * tangent[k]
        a = 1 + 2 * t * t * var_u
        b = 1 + 2 * t * t * var_v
        mass = weighted_sec2[k] * math.exp(-t * t * (u * u / a + v * v / b + cap * cap)) / math.sqrt(a * b)
        inverse += mass
        radial += mass * (var_u / a + var_v / b + u * u / (a * a) + v * v / (b * b) + cap * cap)
    multiplier = 2 / math.sqrt(math.pi) * s0
    inverse *= multiplier
    radial *= multiplier
    if inverse <= 0:
        raise ValueError('finite radial quadrature has no positive mass')

    # moments m1, m2 of rho under nu; a point measure needs one node
    mean = 1 / inverse
    second = radial / inverse
    variance = second - mean * mean
    if variance <= 0:
        if mean < cap:
            raise ValueError('finite radial quadrature has invalid support')
        return RadialNodes(1., math.sqrt((mean - cap) * (mean + cap)), 0., 0.)

    # 3. two-node Gauss rule of nu from m1, m2, m3
    third = (u * u + v * v + var_u + var_v + cap * cap) / inverse
    other = (third - 2 * mean * second + mean ** 3) / variance
    disc = math.sqrt((mean - other) ** 2 + 4 * variance)
    low = (mean + other - disc) / 2
    high = (mean + other + disc) / 2
    if low < cap or high <= low:
        raise ValueError('finite radial quadrature has invalid support')
    first_weight = inverse * (high - mean) / (high - low)
    second_weight = inverse - first_weight

    # 4. photon weights p = nu0 w rho and angles theta = sqrt(rho^2 - alpha^2)
    p0 = first_weight * low
    p1 = second_weight * high
    if p0 <= 0 or p1 < 0:
        raise ValueError('finite radial quadrature has invalid weights')
    theta0 = math.sqrt((low - cap) * (low + cap))
    theta1 = math.sqrt((high - cap) * (high + cap))
    if theta1 > math.pi:
        raise ValueError('finite radial quadrature exceeds angular support')
    return RadialNodes(p0, theta0, p1, theta1)
