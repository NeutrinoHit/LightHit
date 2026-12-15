r"""Screening: the order-1 charge of many OMs on coarse groups, two angles per group with an angular spread.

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
.. list-table::
   :header-rows: 1

   * - Symbol
     - Name in the code
     - Unit
   * - :math:`\vec\theta`
     - Angle of a direction to the OM direction, in the plane
     - rad
   * - :math:`(u, v)`
     - ``u``, ``v``, mean of :math:`\vec\theta` on the principal axes
     - rad
   * - :math:`\sigma_u^2,\ \sigma_v^2`
     - ``var_u``, ``var_v``
     - rad\ :sup:`2`
   * - :math:`r,\ R`
     - Distance from the group to the OM centre and glass radius
     - m
   * - :math:`\alpha`
     - ``alpha_rad`` (input ``cap``), angular radius of the glass, :math:`\arcsin(R/r)`
     - rad
   * - :math:`\rho`
     - Regularised radius :math:`\sqrt{|\vec\theta|^2 + \alpha^2}`
     - rad
   * - :math:`p_i,\ \theta_i`
     - Weights and angles of the two nodes
     - 1, rad
   * - :math:`d\nu`
     - Measure :math:`dP/\rho`
     - 1/rad
   * - :math:`\nu_0`
     - ``nu0``, mean of :math:`1/\rho`
     - 1/rad
   * - :math:`\langle\rho\rangle`
     - ``mean_rho``
     - rad
   * - :math:`t,\ s_0`
     - ``t``, ``s0``, variable and scale
     - 1/rad
   * - :math:`a,\ b`
     - ``a``, ``b``, Gaussian factors
     - 1
   * - :math:`m_k`
     - ``m1``, ``m2``, ``m3``, moments under :math:`d\nu/\nu_0`
     - rad\ :sup:`k`
   * - :math:`\mathrm{var}`
     - ``var``, variance under that same measure
     - rad\ :sup:`2`
   * - :math:`q`
     - ``q``, second Jacobi diagonal
     - rad
   * - :math:`\rho_\pm`
     - ``rho_minus``, ``rho_plus``
     - rad
   * - :math:`\nu_0 w_\pm`
     - ``nu0_w_minus``, ``nu0_w_plus``
     - 1/rad
   * - :math:`\eta`
     - ``eta``, angle of the substitution :math:`t = s_0\tan\eta`
     - rad

Method
------
:math:`\vec\theta` is Gaussian with mean :math:`(u, v)` and variances
:math:`\sigma_u^2, \sigma_v^2`. The order-1 charge of a direction varies
roughly as :math:`1/\rho` near the OM direction, so the rule is built for
the measure :math:`d\nu = dP/\rho`.

For a small target and a pencil that passes at impact parameter
:math:`b_\perp = r\sin\theta`, the geometric factor along the pencil is
:math:`1/(x^2+b_\perp^2)` with :math:`x` measured from closest approach
(``docs/order1.md``). Integrating through the closest region gives a
factor proportional to :math:`1/b_\perp` by rescaling :math:`x` by
:math:`b_\perp`. This describes the geometric enhancement at small
:math:`\theta` for a pencil passing outside the glass. The angular
radius supplies a finite scale within the glass cone.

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

   with :math:`b = 1 + 2t^2\sigma_v^2`. The bracket of :math:`\langle\rho\rangle`
   follows from the same tilt: under the weight :math:`e^{-t^2x^2}` a Gaussian
   component has mean :math:`\mu/a` and variance :math:`\sigma^2/a`, so
   :math:`\langle x^2 e^{-t^2x^2}\rangle
   = (\sigma^2/a + \mu^2/a^2)\,e^{-t^2\mu^2/a}/\sqrt a`. The
   second moment needs no integral:
   :math:`\langle\rho^2\rangle = u^2 + v^2 + \sigma_u^2 + \sigma_v^2 + \alpha^2`.
   Normalised by :math:`\nu_0`, the moments of :math:`\rho` under
   :math:`\nu` are :math:`m_1 = 1/\nu_0`,
   :math:`m_2 = \langle\rho\rangle/\nu_0` and
   :math:`m_3 = \langle\rho^2\rangle/\nu_0`.
2. **Integral over** :math:`t` (:func:`inverse_angle_rule`): with
   :math:`t = s_0 \tan\eta`, :math:`s_0 = (2(\sigma_u^2 + \sigma_v^2) + u^2
   + v^2 + \alpha^2)^{-1/2}`, the integrals run over
   :math:`\eta \in [0, \pi/2]` with a 48-point Gauss-Legendre rule. Any
   :math:`s_0 > 0` gives the same integrals; :math:`s_0^{-2}` is of the order
   of :math:`\langle\rho^2\rangle`, so the integrand
   :math:`e^{-t^2\rho^2}` falls off at :math:`\eta` of order :math:`\pi/4` and
   48 nodes resolve it (the 2e-8 accuracy of ``INVERSE_ANGLE_NODES`` is checked
   with this scale in ``tests/test_receiver_radial_rule.py``).
3. **Two nodes**: the Gauss rule of :math:`\nu` with two nodes
   :math:`\rho_\pm` is exact for polynomials of degree 3 in :math:`\rho`. Its
   nodes are the roots of
   :math:`\rho^2 - (m_1 + q)\rho + m_1 q - \mathrm{var} = 0`, where
   :math:`\mathrm{var} = m_2 - m_1^2` and
   :math:`q = (m_3 - 2m_1m_2 + m_1^3)/\mathrm{var}`:

   .. math::
       \rho_\pm = \tfrac12\Big(m_1 + q \pm \sqrt{(m_1 - q)^2 + 4\,\mathrm{var}}\Big) .

   In the orthonormal basis :math:`1,(\rho-m_1)/\sqrt{\mathrm{var}}`,
   multiplication by :math:`\rho` has diagonal :math:`(m_1,q)`
   and off-diagonal :math:`\sqrt{\mathrm{var}}`. The nodes are its
   eigenvalues. Matching mass and mean gives
   :math:`\nu_0w_-=\nu_0(\rho_+-m_1)/(\rho_+-\rho_-)` and
   :math:`\nu_0w_+=\nu_0-\nu_0w_-`.

4. **Photon weights**: :math:`dP = \rho\, d\nu`, so the nodes carry
   :math:`p_\pm = \nu_0 w_\pm \rho_\pm` of the photons, and their angles are
   :math:`\theta_\pm = \sqrt{\rho_\pm^2 - \alpha^2}
   = \sqrt{(\rho_\pm - \alpha)(\rho_\pm + \alpha)}`.
5. **Batch** (:func:`screen_batch`): for every OM its groups and their
   charge, in one compiled loop over the OMs.

With exact input moments, the rule is exact for the mean of any
:math:`f(\theta)` with :math:`f\rho` a polynomial of degree at most 3
in :math:`\rho`; in particular
:math:`p_- + p_+ = 1` and
:math:`p_-\theta_-^2 + p_+\theta_+^2 = u^2 + v^2 + \sigma_u^2 + \sigma_v^2`
(``tests/test_receiver_radial_rule.py``). Only the weights of the photons
are changed; the OM kernel itself is not regularised.
See ``docs/accuracy.md`` (“Coarse order 1”) for the Gaussian angular
source comparison and ``docs/prompt.md`` for the end-to-end screen
measurements (``python scripts/prompt_screen.py``). The latter also
include changes in pencil grouping and angular resolution.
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
# The affine map of [-1, 1] to [0, pi/2] and its Jacobian.
#: Nodes :math:`\eta_k` of the Gauss-Legendre rule mapped to [0, pi/2].
GAUSS_ETA = 0.25 * math.pi * (_LEGENDRE_NODES + 1.0)
#: Weights of the nodes :math:`\eta_k`.
GAUSS_WEIGHTS = 0.25 * math.pi * _LEGENDRE_WEIGHTS


# Compiled functions return named tuples so the results can travel through Numba.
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
    r"""Two angles and their photon weights (:func:`radial_rule`).

    Attributes
    ----------
    p0, theta0 : float
        Weight :math:`p_-` and angle :math:`\theta_-` (rad) of the lower node.
    p1, theta1 : float
        Weight :math:`p_+` and angle :math:`\theta_+` (rad) of the upper node.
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
    >>> at_zero = inverse_angle_rule(eta=np.array([0.0]), weight=np.array([2.0]))
    >>> at_zero.tangent.tolist(), at_zero.weighted_sec2.tolist()
    ([0.0], [2.0])
    """
    tangent = np.empty(eta.shape[0])
    weighted_sec2 = np.empty(eta.shape[0])
    for k in range(eta.shape[0]):
        tan_eta = math.tan(eta[k])
        tangent[k] = tan_eta
        weighted_sec2[k] = weight[k] * (1.0 + tan_eta * tan_eta)
    return InverseAngleRule(tangent, weighted_sec2)


@njit(cache=True)
def radial_rule(u: float, v: float, var_u: float, var_v: float, cap: float, tangent: np.ndarray,
                weighted_sec2: np.ndarray) -> RadialNodes:
    r"""Two angles with photon weights for a Gaussian spread of angles about the OM direction.

    Steps 1-4 of the module docstring. A group without spread keeps its own
    angle, :math:`(1, |(u, v)|, 0, 0)`. If the integrated variance
    :math:`m_2 - m_1^2` is nonpositive in finite precision, the rule uses
    one node at :math:`\sqrt{(m_1-\alpha)(m_1+\alpha)}` provided
    :math:`m_1 \ge \alpha`.

    Parameters
    ----------
    u, v : float
        Mean angle on the principal axes of the spread, rad.
    var_u, var_v : float
        Nonnegative variances on the principal axes, rad\ :sup:`2`.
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
        When a variance is negative. When the moments allow no rule with a
        positive lower weight, a nonnegative upper weight and :math:`\rho_\pm \ge \alpha`, or when
        :math:`\theta_+ > \pi`. The caller then uses the full cubature.

    Example
    -------
    >>> rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
    >>> nodes = radial_rule(u=0.0, v=0.0, var_u=0.03**2, var_v=0.03**2, cap=0.008, tangent=rule.tangent,
    ...     weighted_sec2=rule.weighted_sec2)
    >>> round(nodes.p0 + nodes.p1, 10), round(nodes.p0 * nodes.theta0**2 + nodes.p1 * nodes.theta1**2, 10)
    (1.0, 0.0018)
    >>> radial_rule(u=0.3, v=0.4, var_u=0.0, var_v=0.0, cap=0.008,
    ...             tangent=rule.tangent, weighted_sec2=rule.weighted_sec2)
    RadialNodes(p0=1.0, theta0=0.5, p1=0.0, theta1=0.0)
    """
    # A variance is a second moment; a negative one is an input error, not a point spread.
    if var_u < 0 or var_v < 0:
        raise ValueError('radial quadrature requires nonnegative variances var_u and var_v')
    if var_u == 0 and var_v == 0:
        return RadialNodes(1., math.hypot(u, v), 0., 0.)
    alpha_rad = cap
    scale_rad2 = 2 * (var_u + var_v) + u * u + v * v + alpha_rad * alpha_rad

    # 1-2. Integrate nu0 = <1/rho> and <rho> with t = s0 tan(eta).
    s0 = 1 / math.sqrt(scale_rad2)
    integrals = _radial_integrals(
        u=u, v=v, var_u=var_u, var_v=var_v, alpha_rad=alpha_rad, s0=s0,
        tangent=tangent, weighted_sec2=weighted_sec2,
    )
    nu0 = integrals.nu0
    if nu0 <= 0:
        raise ValueError('radial quadrature requires nu0 = <1/rho> > 0')

    # 3. Two Gauss nodes for nu, with the point-measure limit.
    m1 = 1 / nu0
    m2 = integrals.mean_rho / nu0
    var = m2 - m1 * m1
    if var <= 0:
        if m1 < alpha_rad:
            raise ValueError('radial quadrature point radius m1 is below the glass angular radius')
        return RadialNodes(1., _photon_angle(m1, alpha_rad), 0., 0.)

    m3 = (u * u + v * v + var_u + var_v + alpha_rad * alpha_rad) / nu0
    gauss = _radial_gauss_nodes(nu0=nu0, m1=m1, m2=m2, m3=m3, var=var, alpha_rad=alpha_rad)

    # 4. Recover photon weights and angles.
    return _photon_nodes(gauss, alpha_rad)


class _RadialIntegrals(NamedTuple):
    """Gaussian means of 1/rho and rho in inverse radians and radians."""

    nu0: float
    mean_rho: float


@njit(cache=True, inline='always')
def _radial_integrals(
    u: float, v: float, var_u: float, var_v: float, alpha_rad: float, s0: float,
    tangent: np.ndarray, weighted_sec2: np.ndarray,
) -> _RadialIntegrals:
    """Steps 1-2: integrate the Gaussian means on the transformed t grid."""
    nu0 = 0.
    mean_rho = 0.
    for k in range(len(tangent)):
        t = s0 * tangent[k]
        a = 1 + 2 * t * t * var_u
        b = 1 + 2 * t * t * var_v
        exponent = -t * t * (u * u / a + v * v / b + alpha_rad * alpha_rad)
        mass = weighted_sec2[k] * math.exp(exponent) / math.sqrt(a * b)
        tilted_mean_rho2 = var_u / a + var_v / b + u * u / (a * a) + v * v / (b * b) + alpha_rad * alpha_rad
        nu0 += mass
        mean_rho += mass * tilted_mean_rho2
    multiplier = 2 / math.sqrt(math.pi) * s0
    return _RadialIntegrals(nu0 * multiplier, mean_rho * multiplier)


class _RadialGaussNodes(NamedTuple):
    """Radii of the two Gauss nodes and their masses under nu."""

    rho_minus: float
    rho_plus: float
    nu0_w_minus: float
    nu0_w_plus: float


@njit(cache=True, inline='always')
def _radial_gauss_nodes(
    nu0: float, m1: float, m2: float, m3: float, var: float, alpha_rad: float,
) -> _RadialGaussNodes:
    """Step 3: solve the quadratic for rho and match the mass and mean."""
    q = (m3 - 2 * m1 * m2 + m1 ** 3) / var
    gap = math.sqrt((m1 - q) ** 2 + 4 * var)
    rho_minus = (m1 + q - gap) / 2
    rho_plus = (m1 + q + gap) / 2
    if rho_minus < alpha_rad or rho_plus <= rho_minus:
        raise ValueError('radial quadrature requires alpha <= rho_minus < rho_plus')
    nu0_w_minus = nu0 * (rho_plus - m1) / (rho_plus - rho_minus)
    nu0_w_plus = nu0 - nu0_w_minus
    return _RadialGaussNodes(rho_minus, rho_plus, nu0_w_minus, nu0_w_plus)


@njit(cache=True, inline='always')
def _photon_angle(rho: float, alpha_rad: float) -> float:
    """Recover theta = sqrt((rho - alpha)(rho + alpha)) in radians."""
    return math.sqrt((rho - alpha_rad) * (rho + alpha_rad))


@njit(cache=True, inline='always')
def _photon_nodes(gauss: _RadialGaussNodes, alpha_rad: float) -> RadialNodes:
    """Step 4: convert the radial masses and nodes to photon weights and angles."""
    p_minus = gauss.nu0_w_minus * gauss.rho_minus
    p_plus = gauss.nu0_w_plus * gauss.rho_plus
    if p_minus <= 0 or p_plus < 0:
        raise ValueError('radial quadrature requires p_minus > 0 and p_plus >= 0')
    theta_minus_rad = _photon_angle(gauss.rho_minus, alpha_rad)
    theta_plus_rad = _photon_angle(gauss.rho_plus, alpha_rad)
    if theta_plus_rad > math.pi:
        raise ValueError('radial quadrature requires theta_plus <= pi')
    return RadialNodes(p_minus, theta_minus_rad, p_plus, theta_plus_rad)


class ScreenCharges(NamedTuple):
    """Charges of the screened OMs (:func:`screen_batch`).

    Attributes
    ----------
    charge : (T,) array
        Order-1 charge per unit area of every OM, in the units of the charge
        tables (their entries are charge per area); the OM area is not applied.
    groups : (T,) int64 array
        Number of groups per OM.
    samples : (T,) int64 array
        Number of angular shape samples per OM
        (``shape_samples`` from :func:`lighthit._receiver_first_groups.pencil_groups`).
    """
    charge: np.ndarray
    groups: np.ndarray
    samples: np.ndarray


# The on-disk cache cannot key the compiled lookup argument across processes.
# 39-40 ms for the 14,116 pencils of notebooks/order1.ipynb at 32 OMs (7,073 groups; one thread,
# 2026-12-12, loaded machine): NUMBA_NUM_THREADS=1 python scripts/time_order1_kernels.py
@njit(nogil=True)
def screen_batch(positions: np.ndarray, looks: np.ndarray, origins: np.ndarray, targets: np.ndarray,
                 source_arguments: tuple, evaluate: Callable, lookup_arguments: tuple) -> ScreenCharges:
    r"""Step 5: order-1 charge of many OMs on the screening groups, in one compiled loop.

    For each OM ``targets[j]``: its groups
    (:func:`lighthit._receiver_first_groups.pencil_groups` with
    ``source_arguments``), then ``evaluate`` (a charge-only lookup,
    :func:`lighthit._receiver_first_lookup.charge_groups` or
    :func:`lighthit._receiver_band_first.charge_only`) with
    ``lookup_arguments``. The charge per area for OM :math:`j` is the
    sum :math:`\sum_i Q_{ji}` of the lookup charges of its groups.

    Parameters
    ----------
    positions, looks : (R, 3) arrays
        OM centres (m) and axes.
    origins : (R,) array
        Clock origins, ns.
    targets : (T,) int64 array
        The OMs to screen.
    source_arguments : tuple
        Arguments of :func:`lighthit._receiver_first_groups.pencil_groups`
        after ``origin``, passed by position in the compiled loop. In order:

        * ``position`` (m), ``direction``, ``w0``, ``w2`` (photons nm),
          ``clocks`` (ns), ``major``, ``var_major``, ``var_minor`` (rad²),
          ``shape`` (from :func:`lighthit._prompt_numba.pencil_shape`).
        * ``polynomial``, ``R`` (m), ``radial_log_step``, ``clock_step`` (ns),
          ``theta_min`` (rad), ``theta_ratio``, ``speed_ref`` (m/ns),
          ``gauss_x``, ``gauss_w`` (tangent and weighted secant squared),
          ``covariance_tolerance``, ``selected``, ``radial_only``.
        * Optional trailing arguments, with units as in ``pencil_groups``:
          ``hierarchy_parent``, ``next_node``, ``hierarchy_smoothing``, ``theta_thresholds``,
          ``theta_lut``, ``theta_first``, ``geometry_ids``, ``geometry_count``,
          ``hierarchy_time_var`` and ``hierarchy_time_var_max`` (ns²), ``r_min`` and ``r_max`` (m).
    evaluate : compiled function
        Charge of every group.
    lookup_arguments : tuple
        Its arguments after the radii, angles and moments. For ``charge_groups``:
        ``log_radii``, ``R`` (m), ``g``, arrays ``mu`` and ``mus`` (1/m),
        ``s0w`` and ``s2w`` (1/nm), ``speed_max`` (m/ns), ``hit_charge``,
        ``miss_charge``. For ``charge_only``: ``R`` (m), ``g``, ``log_radii``,
        band scalars ``mu`` and ``mus`` (1/m), ``speed`` (m/ns), ``s0`` and
        ``s2`` (1/nm), ``hit_charge``, ``miss_charge``.

    Returns
    -------
    ScreenCharges
        ``charge`` per unit area of each OM in ``targets``, the number of
        ``groups`` of each, and the angular shape ``samples`` of each.

    Example
    -------
    The pencil of :func:`lighthit._receiver_first_groups.pencil_groups`,
    screened with the two-angle rule, on tables of ones: the charge is the
    scale :math:`\mu_s e^{-\mu_t(r - R)}/r` at :math:`r = \sqrt{10}` m,
    or :math:`0.02 \exp[-0.1(\sqrt{10}-0.216)]/\sqrt{10}`. The tables are ones,
    so the lookup returns this prefactor for a single group of weight 1. The hit
    table has axes (radius, angle, moment, time bin) and shape (2, 9, 2, 10):
    2 radii (``log_radii``), 9 angle nodes, 2 moments, 10 time bins; the miss
    table has 33 angle nodes in place of 9.

    >>> from lighthit._prompt_numba import pencil_shape
    >>> from lighthit._receiver_first_lookup import charge_groups
    >>> rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
    >>> direction, major = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])
    >>> radius_m, g, speed_m_per_ns = 0.216, 0.9, 0.22
    >>> extinction_per_m, scattering_per_m = np.array([0.1]), np.array([0.02])
    >>> radial_log_step, clock_step_ns = 0.02, 0.5
    >>> theta_min_rad, theta_ratio, covariance_tolerance = 2e-3, 0.08, 1 / 36
    >>> shape = pencil_shape(direction=direction, major=major, position_covariance=np.zeros((1, 6)))
    >>> source = (np.zeros((1, 3)), direction, np.ones(1), np.zeros(1), np.zeros(1), major, np.zeros(1),
    ...     np.zeros(1), shape, np.array([1.0, 0.0, 0.0, 0.0]),
    ...     radius_m, radial_log_step, clock_step_ns, theta_min_rad, theta_ratio, speed_m_per_ns,
    ...     rule.tangent, rule.weighted_sec2, covariance_tolerance, None, True)
    >>> lookup = (np.log(np.array([2.0, 4.0])), radius_m, g, extinction_per_m, scattering_per_m,
    ...     np.ones(1), np.zeros(1), speed_m_per_ns, np.ones((2, 9, 2, 10)), np.ones((2, 33, 2, 10)))
    >>> screened = screen_batch(positions=np.array([[1.0, 0.0, 3.0]]), looks=np.array([[0.0, 0.0, 1.0]]),
    ...     origins=np.zeros(1), targets=np.zeros(1, np.int64), source_arguments=source,
    ...     evaluate=charge_groups, lookup_arguments=lookup)
    >>> screened.charge.round(9).tolist(), screened.groups.tolist()
    ([0.004710584], [1])
    """
    charge = np.empty(len(targets))
    group_counts = np.empty(len(targets), np.int64)
    samples = np.empty(len(targets), np.int64)
    for j in range(len(targets)):
        om = targets[j]
        groups = first_groups.pencil_groups(positions[om], looks[om], origins[om], *source_arguments)
        charge[j] = evaluate(groups.radii, groups.angles, groups.moments, *lookup_arguments).sum()
        group_counts[j] = len(groups.radii)
        samples[j] = groups.shape_samples
    return ScreenCharges(charge, group_counts, samples)
