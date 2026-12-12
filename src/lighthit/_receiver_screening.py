r"""Screening: the order-1 charge of many OMs on coarse groups, two angles per wide group.

Why
---
A shower or muon route first screens the OMs: a cheap order-1 charge of every
OM decides which ones get the detailed pass. The screening groups the
pencils of one OM (:func:`lighthit._receiver_first_groups.pencil_groups`
with ``radial_only``) on one clock cell and reads only the charge tables
(:func:`screen_batch`). A group seen from an OM has a mean angle
:math:`\theta` to the OM direction and an angular spread (the spread of its
directions and of its positions seen from the distance :math:`r`). The
detailed order 1 integrates the spread with a 3 x 3 Gauss-Hermite cubature
in the plane of the angles; the screening uses two angles with weights
instead (:func:`radial_rule`): two lookups per group in place of nine.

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
:math:`\eta`             ``eta``, angle of the          rad
                         substitution
                         :math:`t = s_0\tan\eta`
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
   :math:`t = s_0 \tan\eta`, :math:`s_0 = (2(\sigma_u^2 + \sigma_v^2) + u^2
   + v^2 + \alpha^2)^{-1/2}`, the integrals run over
   :math:`\eta \in [0, \pi/2]` with a 48-point Gauss-Legendre rule.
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
5. **Batch** (:func:`screen_batch`): for every OM its groups and their
   charge, in one compiled loop over the OMs.

The rule is exact for the mean of any :math:`f(\theta)` with
:math:`f\rho` a polynomial of degree 3 in :math:`\rho`; in particular
:math:`p_- + p_+ = 1` and
:math:`p_-\theta_-^2 + p_+\theta_+^2 = u^2 + v^2 + \sigma_u^2 + \sigma_v^2`
(``tests/test_receiver_radial_rule.py``). Only the weights of the photons
are changed; the OM kernel itself is not regularised.
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from numba import njit

# the groups call radial_rule and screen_batch calls the groups: both modules
# import each other as modules, so either may be imported first
from . import _receiver_first_groups as first_groups

#: Nodes of the Gauss-Legendre rule in :math:`\eta`. With 48 nodes the mean of
#: :math:`1/\rho` of an isotropic Gaussian agrees with its closed form
#: :math:`\sqrt{\pi/2}\,\mathrm{erfcx}(\alpha/\sqrt2\sigma)/\sigma` to 2e-8
#: (``tests/test_receiver_radial_rule.py``).
INVERSE_ANGLE_NODES = 48

_LEGENDRE_NODES, _LEGENDRE_WEIGHTS = np.polynomial.legendre.leggauss(INVERSE_ANGLE_NODES)
#: Nodes :math:`\eta_k` of the Gauss-Legendre rule mapped to [0, pi/2].
GAUSS_ETA = 0.25 * math.pi * (_LEGENDRE_NODES + 1.0)
#: Weights of the nodes :math:`\eta_k`.
GAUSS_WEIGHTS = 0.25 * math.pi * _LEGENDRE_WEIGHTS


class InverseAngleRule(NamedTuple):
    r"""The rule in :math:`t = s_0\tan\eta` without the factor :math:`s_0`.

    Attributes
    ----------
    tangent : (K,) array
        :math:`\tan\eta_k`.
    weighted_sec2 : (K,) array
        :math:`w_k (1 + \tan^2\eta_k)`, the weight with
        :math:`dt/d\eta = s_0\sec^2\eta`.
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
def inverse_angle_rule(eta: np.ndarray, weight: np.ndarray) -> InverseAngleRule:
    r"""Factors of the :math:`t` integrals of :func:`radial_rule` that do not depend on the group.

    Parameters
    ----------
    eta : (K,) array
        Nodes :math:`\eta_k` in [0, pi/2], ``GAUSS_ETA``.
    weight : (K,) array
        Their weights, ``GAUSS_WEIGHTS``.

    Returns
    -------
    InverseAngleRule
        :math:`\tan\eta_k` and :math:`w_k\sec^2\eta_k`.

    Example
    -------
    >>> rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
    >>> len(rule.tangent)
    48
    """
    tangent = np.empty(eta.shape[0])
    weighted_sec2 = np.empty(eta.shape[0])
    for k in range(eta.shape[0]):
        t = math.tan(eta[k])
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
    >>> rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
    >>> nodes = radial_rule(u=0.0, v=0.0, var_u=0.03**2, var_v=0.03**2, cap=0.008, tangent=rule.tangent,
    ...     weighted_sec2=rule.weighted_sec2)
    >>> round(nodes.p0 + nodes.p1, 10), round(nodes.p0 * nodes.theta0**2 + nodes.p1 * nodes.theta1**2, 10)
    (1.0, 0.0018)
    """
    if var_u == 0 and var_v == 0:
        return RadialNodes(1., math.hypot(u, v), 0., 0.)
    scale = 2 * (var_u + var_v) + u * u + v * v + cap * cap
    if scale <= 0:
        return RadialNodes(1., 0., 0., 0.)

    # 1-2. <1/rho> and <rho> by the rule in t = s0 tan(eta)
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
    gap = math.sqrt((mean - other) ** 2 + 4 * variance)
    low = (mean + other - gap) / 2
    high = (mean + other + gap) / 2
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


class ScreenCharges(NamedTuple):
    """Charges of the screened OMs (:func:`screen_batch`).

    Attributes
    ----------
    charge : (T,) array
        Order-1 charge of every OM, without its area.
    groups : (T,) int64 array
        Number of groups.
    samples : (T,) int64 array
        Nodes of the width rules.
    """
    charge: np.ndarray
    groups: np.ndarray
    samples: np.ndarray


# not cached: an argument is a compiled function, which the cache cannot key
# across processes (every process compiled anew and grew the index).
# 39-40 ms for the 14,116 pencils of notebooks/order1.ipynb at 32 OMs (7,073 groups; one thread,
# 2026-12-12, loaded machine): NUMBA_NUM_THREADS=1 python scripts/time_order1_kernels.py
@njit(nogil=True)
def screen_batch(positions: np.ndarray, looks: np.ndarray, origins: np.ndarray, targets: np.ndarray,
                 source_arguments: tuple, evaluate: Callable, lookup_arguments: tuple) -> ScreenCharges:
    """Order-1 charge of many OMs on the screening groups, in one compiled loop.

    For each OM ``targets[j]``: its groups
    (:func:`lighthit._receiver_first_groups.pencil_groups` with
    ``source_arguments``), then ``evaluate`` (a charge-only lookup,
    :func:`lighthit._receiver_first_lookup.charge_groups` or
    :func:`lighthit._receiver_band_first.charge_only`) with
    ``lookup_arguments``.

    Parameters
    ----------
    positions, looks : (R, 3) arrays
        OM centres (m) and axes.
    origins : (R,) array
        Clock origins, ns.
    targets : (T,) int64 array
        The OMs to screen.
    source_arguments : tuple
        The arguments of :func:`lighthit._receiver_first_groups.pencil_groups`
        after ``origin``, in their order; Numba passes a tuple by position.
    evaluate : compiled function
        Charge of every group.
    lookup_arguments : tuple
        Its arguments after the radii, angles and moments.

    Returns
    -------
    ScreenCharges

    Example
    -------
    The pencil of :func:`lighthit._receiver_first_groups.pencil_groups`,
    screened with the two-angle rule, on tables of ones: the charge is the
    scale :math:`\\mu_s e^{-\\mu_t(r - R)}/r` at :math:`r = \\sqrt{10}` m:

    >>> from lighthit._prompt_numba import pencil_shape
    >>> from lighthit._receiver_first_lookup import charge_groups
    >>> rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
    >>> direction, major = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])
    >>> source = (np.zeros((1, 3)), direction, np.ones(1), np.zeros(1), np.zeros(1), major, np.zeros(1),
    ...     np.zeros(1), pencil_shape(direction, major, np.zeros((1, 6))), np.array([1.0, 0.0, 0.0, 0.0]),
    ...     0.216, 0.02, 0.5, 2e-3, 0.08, 0.22, rule.tangent, rule.weighted_sec2, 1 / 36, None, True)
    >>> lookup = (np.log(np.array([2.0, 4.0])), 0.216, 0.9, np.array([0.1]), np.array([0.02]), np.ones(1),
    ...     np.zeros(1), 0.22, np.ones((2, 9, 2, 10)), np.ones((2, 33, 2, 10)))
    >>> screened = screen_batch(positions=np.array([[1.0, 0.0, 3.0]]), looks=np.array([[0.0, 0.0, 1.0]]),
    ...     origins=np.zeros(1), targets=np.zeros(1, np.int64), source_arguments=source,
    ...     evaluate=charge_groups, lookup_arguments=lookup)
    >>> screened.charge.round(9).tolist(), screened.groups.tolist()
    ([0.004710584], [1])
    """
    charge = np.empty(len(targets))
    counts = np.empty(len(targets), np.int64)
    samples = np.empty(len(targets), np.int64)
    for j in range(len(targets)):
        om = targets[j]
        groups = first_groups.pencil_groups(positions[om], looks[om], origins[om], *source_arguments)
        charge[j] = evaluate(groups.radii, groups.angles, groups.moments, *lookup_arguments).sum()
        counts[j] = len(groups.radii)
        samples[j] = groups.shape_samples
    return ScreenCharges(charge, counts, samples)
