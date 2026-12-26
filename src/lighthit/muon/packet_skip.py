r"""Certified omission of weak packet-receiver pairs in secondary order 1.

Why
---
The order-1 charge of the muon secondaries is computed packet by packet
(:mod:`lighthit.muon.secondary_first`). Most packets are far from a given OM,
or radiate away from it, and bring a negligible charge there. A pair
(packet, OM) can be left out without computing it if an *upper bound* of its
all-time order-1 charge is known and the omitted bounds add up to a small
fraction of what is computed. Then the charge left out is below that fraction
for certain, not by estimate.

This module computes the bounds of one packet at every OM and band
(:func:`packet_first_bounds`), picks the *seed* packets of each OM that are
always computed (:func:`seed_packets`) and chooses the pairs to omit
(:func:`select_skips`). The bounds are those of
:mod:`lighthit.muon.track_first_bounds`, written as numba kernels for many
elements and OMs at once; the derivations are there, the steps below say how
they are put together. The bounds hold for the positive quadrature of the
kernel, not for its error against the continuous integral.

The accuracy of the skipping on the muon route (omitted charge against the
full secondary order 1) is checked by
``tests/test_packet_skip.py::test_skipping_route_is_certified_against_full_secondary_q1``.
The fraction of pairs skipped and the time saved depend on the event; they are
reported per band in ``metadata["packet_skip"]`` of the route.

Notation
--------
===========================  ==========================  =====================
symbol                       name in the code            unit
===========================  ==========================  =====================
:math:`b`                    band (wavelength node)      1
:math:`\mu_s,\ \mu_t`        ``mu_s_per_m``,             1/m
                             ``mu_t_per_m``
:math:`g`                    ``g``, HG anisotropy,       1
                             :math:`0 \le g < 1`
:math:`p_{max}`              ``phase_max``, the HG       1/sr
                             density at angle 0
:math:`p(\cos\delta)`        ``phase_at_separation``,    1/sr
                             the HG density at
                             :math:`\delta`
:math:`A_{max}`              ``acceptance_max``          1
:math:`A_{OM},\ a`           ``areas_m2``,               m\ :sup:`2`, m
                             ``receiver_radius_m``
:math:`N_b`                  ``photons``, photons of     1
                             the element in band
                             :math:`b` (below)
:math:`L`                    ``length_m``                m
:math:`\beta n_b`            ``cone_beta_n``             1
:math:`\theta_c`             ``theta_c`` (and            rad
                             ``sin_theta_c``)
:math:`\rho`                 ``rho_m``, distance of      m
                             the OM centre from the
                             line of the element
:math:`r_{min}`              ``r_min_m``, nearest        m
                             distance of the OM centre
                             from the element
:math:`\theta_-,\theta_+`    ``theta_low``,              rad
                             ``theta_high``, angles
                             between the element and
                             the direction to the OM
                             centre, seen from its
                             start (:math:`\theta_-`)
                             and from its end
                             (:math:`\theta_+`)
:math:`\delta`               ``separation``              rad
:math:`n_b`                  ``n_phase`` (phase index    1
                             of band :math:`b`)
:math:`H(\theta)`            ``_hg_angle_upper``         1/sr
:math:`I(\rho;\mu_1,\mu_2)`  ``_yukawa_upper``           1
:math:`\epsilon`             ``epsilon``                 1
===========================  ==========================  =====================

Method
------
The photons of an element in band :math:`b` follow from the Frank-Tamm
yield (:mod:`lighthit.sources`): :math:`N_b = c_0 s_{0,b} + c_2 s_{2,b}`,
with :math:`c_0, c_2` the spectral coefficients of the element
(:math:`c_2 < 0`, from :math:`1 - 1/(\beta^2 n^2)`) and :math:`s_{0,b},
s_{2,b}` the band weights, :math:`s_{2,b} = s_{0,b}/n_b^2`
(:func:`lighthit.prompt.spectral_tables`).

For one band :math:`b` the all-time order-1 charge of an element at one OM is
bounded, with :math:`r_{min}`, :math:`\rho` and the angles reduced for the
glass sphere of radius :math:`a` (step 5), by

1. **Geometry** (:func:`_element_seen_from_receiver`). With the OM centre at
   :math:`z_+ = d\cdot u` from the start along the unit direction :math:`u`
   and :math:`z_- = z_+ - L` from the end, :math:`\rho = |d - z_+ u|`,
   :math:`r_{min} = \sqrt{\rho^2 + z_{near}^2}` with :math:`z_{near}` the
   distance along the line from the nearest end (0 inside the element),
   :math:`\theta_- = \operatorname{atan2}(\rho, z_+)`, the angle seen from the
   start, and :math:`\theta_+ = \operatorname{atan2}(\rho, z_-) \ge
   \theta_-`, the angle seen from the end.
   The glass is seen under the cap angle
   :math:`\arcsin(a/r_{min})`; for the surface the distances are
   :math:`r_{min} - a` and :math:`\rho - a`.
2. **Cone separation** (:func:`_cone_separation`). The directions from the
   element to the glass lie at least

   .. math::
       \delta = \max\left(0,\ \max(\theta_- - \theta_c,\ \theta_c - \theta_+)
       - \arcsin(a/r_{min})\right)

   from every pencil of the Cherenkov cone, :math:`\cos\theta_c = 1/(\beta
   n_b)`. A frozen cone (one :math:`n` for all bands) has the same
   :math:`\delta` in every band and is computed once per element
   (:func:`_frozen_cone`).
3. **Ray bound** (:func:`_ray_bound`). For :math:`\delta > 0` the smaller of
   two bounds per photon,

   .. math::
       B(\delta, r) = \min\left(
       \frac{\mu_s\, p(\cos\delta)\, e^{-\mu_t r}}{\mu_t (1 - \cos\delta)\, d^2},\
       \frac{\mu_s\, e^{-\mu_t r}}{r}\, H(\delta)\right),
       \qquad d = r \sin\min(\delta, \pi/2),

   with :math:`H` of :func:`_hg_angle_upper` and :math:`p(\cos\delta)` the
   HG density at :math:`\delta`; another phase function enters with its
   largest value at and beyond :math:`\delta` and the integral of that value
   (:class:`lighthit._phase_function_numba.PhaseBound`) (derivation in
   :func:`lighthit.muon.track_first_bounds.first_scattering_segment_bounds`).
   Here :math:`r = r_{min} - a`. With ``azimuth_nodes > 0`` the bound is also
   evaluated per azimuth of the cone photon and averaged
   (:func:`_azimuth_ray_bound`); the smaller of the two is used.
4. **Line bound** (:func:`_line_prefactor`, :func:`_yukawa_upper`). The
   element extended to an infinite line of the same :math:`N_b/L` photons per
   metre,

   .. math::
       \frac{N_b}{L}\,\frac{\mu_s\, p_{max}}{2\sin\theta_c}\,
       I\!\left(\rho - a;\ \frac{\mu_t}{\sin\theta_c},\ \mu_t\right),

   with :math:`I` bounded in closed form by :func:`_yukawa_upper`. It is
   finite also when the cone crosses the OM; it is infinite only for
   :math:`\rho \le a`.
5. **Glass sphere** (:func:`_visible_cap_line_bound`). A bound per point
   receiver is turned into one for the sphere in two ways, the smaller is
   used.

   a. The photons that cross a surface element are at most the scalar
      fluence :math:`\Phi` times its area, so at most :math:`4\pi a^2
      \Phi_{max}` enter the glass. A photon that enters is detected with
      the probability :math:`A_{OM} A(\cos)/(\pi a^2) \le A_{OM}
      A_{max}/(\pi a^2)`. The charge is at most :math:`4 A_{OM} A_{max}
      \Phi_{max}`, hence the factor 4 for ``receiver_radius_m > 0`` (1 for a
      point).
   b. A scattering point at the distance :math:`D \ge a` sends into the
      sphere the fraction :math:`\Omega/4\pi` of its photons with
      :math:`\Omega = 2\pi(1 - \cos\alpha) \le 2\pi a^2/D^2`
      (:math:`\sin\alpha = a/D`, :math:`1 - \cos\alpha \le \sin^2\alpha`).
      The last flight to the glass is at most :math:`a` shorter than to the
      centre, so :math:`e^{-\mu_t(D - a)}` replaces :math:`e^{-\mu_t D}`.
      The line bound of step 4 for the centre, with
      :math:`e^{-\mu_t(\rho - a)}` (:func:`_entry_yukawa_upper`) and the
      area :math:`2\pi a^2/(\pi a^2) = 2` gives
      :math:`2 A_{OM} A_{max}` times it.
6. **Sum** of the elements of the packet, band by band, with the margin
   :data:`ROUNDING_MARGIN` and ``nextafter`` for the rounding of the sums.
   Elements below the Cherenkov threshold in a band
   (:math:`\beta n_b \le 1`) bring 0. For a frozen cone, a band that emits
   (:math:`\beta n_b > 1`) while the reference cone is closed
   (:math:`\beta n_{ref} \le 1`) has no bound (``inf``).
7. **Seeds** (:func:`seed_packets`). At every OM the packets with the
   largest bounds that cover ``seed_fraction`` of the sum of the finite
   bounds are computed in any case, with every packet whose bound is ``inf``.
8. **Omission** (:func:`select_skips`). The others are omitted greedily by
   the largest cost/bound while the sum of the omitted bounds at the OM stays
   at most :math:`\epsilon Q_{seed}`, with :math:`Q_{seed}` the order-1
   charge computed for the seeds. The charge of the grouped solver is a
   nonnegative all-time mass, so the omitted charge is below
   :math:`\epsilon` times the computed one.

Docs: ``docs/muon-secondaries.md``; the derivations of steps 2 to 4:
:mod:`lighthit.muon.track_first_bounds`.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from .._jit import njit, prange

# ``ANTIPODAL_SERIES_RAD``: the angle x = pi - theta, rad, below which
# x/sin(theta) is taken from its series 1 + x^2/6 + 7 x^4/360. Derived in
# :data:`lighthit.muon.track_first_bounds.ANTIPODAL_SERIES_RAD` (1.4e-2): the
# left-out term 31 x^6/15120 and the error eps/x of ``math.pi - theta`` are
# both 1.6e-14 there, below ``ROUNDING_MARGIN``.
# ``CONE_CROSSING_RAD``: angles below it are treated as no separation from the
# cone (1e-12 rad), justified there too.
from .track_first_bounds import ANTIPODAL_SERIES_RAD, CONE_CROSSING_RAD
from .._phase_function_numba import PhaseBound, angle_integral_over_sine_upper, density_upper
from ..phase_functions import HenyeyGreenstein

#: Relative margin that covers the rounding of the bounds and of the sums
#: over the elements of a packet. Every term is a product and quotient of at
#: most about 20 factors with relative error at most ``eps`` each
#: (``eps = 2.2e-16``, see ``track_first_bounds.BOUND_ROUNDOFF``), so
#: below 20 eps; a sequential sum of N positive terms adds at most
#: N eps/2. With 1e-12 the margin holds for N up to about 9000 elements per
#: packet and OM; a packet has far fewer.
ROUNDING_MARGIN = 1e-12

#: Floor of the argument d of the Yukawa bound, so that d = 0 (equal decay
#: rates) does not divide by zero; sqrt(pi/(8 * 1e-300)) is above 1, where
#: the minimum with 1 takes over.
TINY_YUKAWA_DIFFERENCE = 1e-300


class BoundConstants(NamedTuple):
    """Medium and OM constants of the bounds.

    Attributes
    ----------
    g : float
        HG anisotropy, :math:`0 \\le g < 1`; not read with ``phase_bound``.
    acceptance_max : float
        :math:`A_{max} = \\sum_\\ell |\\alpha_\\ell| (2\\ell + 1)/4\\pi`.
    phase_max : float
        :math:`p_{max}`, for HG :math:`(1 + g)/(4\\pi(1 - g)^2)`, 1/sr.
    phase_bound : PhaseBound or None
        Stepwise bounds of any other phase function
        (:meth:`lighthit.phase_functions.PhaseFunction.bound`); None for HG.
    """
    g: float
    acceptance_max: float
    phase_max: float
    phase_bound: PhaseBound | None = None


class AzimuthPartition(NamedTuple):
    """Left endpoints of a partition of the azimuth :math:`[0, \\pi]`.

    Attributes
    ----------
    cos_phi : ndarray
        Cosines of the left endpoints, shape ``(nodes,)``.
    weight : ndarray
        Interval lengths divided by :math:`\\pi`, shape ``(nodes,)``.
    """
    cos_phi: np.ndarray
    weight: np.ndarray


class ElementSeen(NamedTuple):
    r"""One element as seen from one OM (step 1), floats in m and rad.

    Attributes
    ----------
    rho_m : float
        Distance of the OM centre from the line of the element.
    r_min_m : float
        Nearest distance of the OM centre from the element.
    surface_rho_m, surface_r_min_m : float
        The same distances reduced by the glass radius, floored at 0.
    theta_low, theta_high : float
        Angles between the element and the direction to the OM centre:
        :math:`\theta_- = \operatorname{atan2}(\rho, z_+)` seen from the
        start of the element and :math:`\theta_+ =
        \operatorname{atan2}(\rho, z_-) \ge \theta_-` seen from its end.
    cap : float
        :math:`\arcsin(a/r_{min})`, the angle of the glass; 0 for a point.
    """
    rho_m: float
    r_min_m: float
    surface_rho_m: float
    surface_r_min_m: float
    theta_low: float
    theta_high: float
    cap: float


class FrozenCone(NamedTuple):
    r"""Cone of the first band, valid for every band when the cone is frozen.

    Attributes
    ----------
    theta_c, sin_theta_c : float
        :math:`\theta_c` and :math:`\sin\theta_c`, 0 if the cone is closed.
    separation : float
        :math:`\delta` of step 2, rad.
    ray_near_factor, ray_far_factor : float
        The two candidates of the ray bound without the band factors:
        :math:`p(\cos\delta)/((1 - \cos\delta) d^2)` and
        :math:`H(\delta)/r`. The bound of a band is
        :math:`N_b \mu_s e^{-\mu_t r}\min(\text{near}/\mu_t, \text{far})`.

    The tuple form is needed by numba.
    """
    theta_c: float
    sin_theta_c: float
    separation: float
    ray_near_factor: float
    ray_far_factor: float


@njit(cache=True)
def _hg_angle_upper(theta, g):
    r"""Bound :math:`H(\theta)` of the HG integral over :math:`\sin\theta`.

    With :math:`v = \sin(\theta/2)`, :math:`d_0 = \sqrt{(1 - g)^2 + 4gv^2}`,
    :math:`d_1 = 1 + g`,

    .. math::
        H(\theta) = \frac{1 - g^2}{4\pi}\,\frac{\pi - \theta}{\sin\theta}\,
        \frac{1 + v}{d_1 d_0 (d_0 + v d_1)}

    (the same formula as
    :func:`lighthit.muon.track_first_bounds.hg_angle_integral_over_sine_upper`,
    scalar for numba; ``tests/test_packet_skip.py`` compares both). Near
    :math:`\theta = \pi` the quotient :math:`x/\sin x`, :math:`x = \pi -
    \theta`, is taken from its series (:data:`ANTIPODAL_SERIES_RAD`).
    ``inf`` for :math:`\theta \le 0`.
    """
    if not theta > 0.0:
        return np.inf
    backward = math.pi - theta
    if backward <= ANTIPODAL_SERIES_RAD:
        ratio = 1.0 + backward * backward / 6.0 + 7.0 * backward ** 4 / 360.0
    else:
        ratio = backward / math.sin(theta)
    v = math.sin(0.5 * theta)
    d0 = math.sqrt((1.0 - g) ** 2 + 4.0 * g * v * v)
    d1 = 1.0 + g
    norm = (1.0 - g * g) / (4.0 * math.pi)
    return norm * ratio * (1.0 + v) / (d1 * d0 * (d0 + v * d1))


@njit(cache=True)
def _hg_density(cos_theta, g):
    r""":math:`p(\cos\theta) = (1 - g^2)/(4\pi(1 + g^2 - 2g\cos\theta)^{3/2})`, the HG density, 1/sr."""
    return (1.0 - g * g) / (4.0 * math.pi * (1.0 + g * g - 2.0 * g * cos_theta) ** 1.5)


@njit(cache=True)
def _density_beyond(cos_theta, g, phase_bound):
    """Largest density, 1/sr, at and beyond ``cos_theta``: the HG density, or the bound of another function."""
    if phase_bound is None:
        return _hg_density(cos_theta, g)
    return density_upper(1.0 - cos_theta, phase_bound)


@njit(cache=True)
def _angle_upper(theta, g, phase_bound):
    r"""Upper bound of :math:`H` at and beyond ``theta``: :func:`_hg_angle_upper`, or that of another function."""
    if phase_bound is None:
        return _hg_angle_upper(theta, g)
    return angle_integral_over_sine_upper(theta, phase_bound)


@njit(cache=True)
def _yukawa_upper(rho, mu_fast_per_m, mu_slow_per_m):
    r"""Bound of the 2D Yukawa convolution :math:`I(\rho; \mu_1, \mu_2)`, :math:`\mu_1 \ge \mu_2`.

    ``mu_fast_per_m`` :math:`= \mu_1` and ``mu_slow_per_m`` :math:`= \mu_2`
    are the two decay rates, 1/m (the line bound uses :math:`\mu_t/\sin\theta_c`
    and :math:`\mu_t`).

    .. math::
        I \le 2\pi\, e^{-\rho \mu_2}\sqrt{\frac{\pi}{2c}}\,
        \min\left(1, \sqrt{\frac{\pi}{8d}}\right),
        \qquad c = \rho\,\frac{\mu_1 + \mu_2}{2},\ d = \rho\,\frac{\mu_1 - \mu_2}{2}

    (:func:`lighthit.muon.track_first_bounds.yukawa_convolution_elementary_upper`,
    scalar for numba). ``inf`` for :math:`\rho \le 0`.
    """
    if not rho > 0.0:
        return np.inf
    c = 0.5 * rho * (mu_fast_per_m + mu_slow_per_m)
    d = 0.5 * rho * (mu_fast_per_m - mu_slow_per_m)
    angular = min(1.0, math.sqrt(math.pi / (8.0 * max(d, TINY_YUKAWA_DIFFERENCE))))
    return 2.0 * math.pi * math.exp(-rho * mu_slow_per_m) * math.sqrt(math.pi / (2.0 * c)) * angular


@njit(cache=True)
def _entry_yukawa_upper(rho, mu_fast_per_m, mu_slow_per_m, radius):
    r"""The bound of :func:`_yukawa_upper` with the last flight shortened by :math:`a`.

    Same as :func:`_yukawa_upper` with the factor :math:`e^{-\rho \mu_2}`
    replaced by :math:`e^{-\mu_2(\rho - R)}`, :math:`R` = ``radius``: the last
    path to the glass is at most :math:`R` shorter than to its centre
    (step 5b). The caller guarantees :math:`\rho > 0`.
    """
    c = 0.5 * rho * (mu_fast_per_m + mu_slow_per_m)
    d = 0.5 * rho * (mu_fast_per_m - mu_slow_per_m)
    angular = min(1.0, math.sqrt(math.pi / (8.0 * max(d, TINY_YUKAWA_DIFFERENCE))))
    return 2.0 * math.pi * math.exp(-mu_slow_per_m * (rho - radius)) * math.sqrt(math.pi / (2.0 * c)) * angular


@njit(cache=True)
def _ray_bound(delta, r_m, mu_s, mu_t, g, phase_bound=None):
    r"""Order-1 bound per photon of a ray at least :math:`\delta` from the OM (step 3).

    .. math::
        B = \min\left(
        \frac{\mu_s\, p(\cos\delta)\, e^{-\mu_t r}}{\mu_t \kappa d^2},\
        \frac{\mu_s e^{-\mu_t r}}{r} H(\delta)\right),
        \quad \kappa = 1 - \cos\delta = 2\sin^2(\delta/2),\
        d = r\sin\min(\delta, \pi/2),

    with :math:`p(\cos\delta) = (1 - g^2)/(4\pi(1 + g^2 - 2g\cos\delta)^{3/2})`
    the HG density. Both candidates decrease with :math:`\delta` and with
    :math:`r`. ``inf`` if :math:`\delta \le` :data:`CONE_CROSSING_RAD` or
    :math:`r \le 0`.
    """
    if not (delta > CONE_CROSSING_RAD and r_m > 0.0):
        return np.inf
    distance = r_m * math.sin(min(delta, 0.5 * math.pi))
    kappa = 2.0 * math.sin(0.5 * delta) ** 2
    attenuation = math.exp(-mu_t * r_m)
    phase_at_separation = _density_beyond(math.cos(delta), g, phase_bound)
    first = mu_s * phase_at_separation * attenuation / (mu_t * kappa * distance * distance)
    second = mu_s * attenuation / r_m * _angle_upper(delta, g, phase_bound)
    return min(first, second)


@njit(cache=True)
def _azimuth_ray_bound(theta_c, theta_low, theta_high, r_min_m, mu_s, mu_t, g,
                       phi_cos, phi_weight, cap, phase_bound):
    r"""Upper Riemann sum of the cone-azimuth mean of :func:`_ray_bound` (step 3).

    Directions from the element to the OM lie in one plane through the line
    of the element, at polar angles :math:`[\theta_-, \theta_+]`. A cone
    photon with azimuth :math:`\phi` has direction :math:`(\sin\theta_c\cos\phi,
    \cdot, \cos\theta_c)` in that frame; its smallest angle :math:`\psi`
    to any of those directions satisfies

    .. math::
        \cos\psi =
        \begin{cases}
        \sqrt{\cos^2\theta_c + \sin^2\theta_c\cos^2\phi}
          & \theta_- \le \operatorname{atan2}(\sin\theta_c\cos\phi, \cos\theta_c)
            \le \theta_+, \\
        \max_{\theta \in \{\theta_-, \theta_+\}}
          (\cos\theta_c\cos\theta + \sin\theta_c\cos\phi\sin\theta) & \text{else,}
        \end{cases}

    and the separation is :math:`\delta_k = \max(0, \psi_k - \mathrm{cap})`.
    :math:`\psi` increases with :math:`|\phi|` on :math:`[0, \pi]` and
    :func:`_ray_bound` decreases with it, so the left-endpoint values on any
    partition of :math:`[0, \pi]` bound the mean over the uniform azimuth.
    Returns :math:`\sum_k w_k B(\delta_k)` with ``phi_weight`` :math:`w_k`
    (interval lengths over :math:`\pi`); ``inf`` as soon as one node has no
    finite bound.
    """
    cos_cone = math.cos(theta_c)
    sin_cone = math.sin(theta_c)
    total = 0.0
    for k in range(phi_cos.shape[0]):
        cos_phi = phi_cos[k]
        amplitude = math.sqrt(cos_cone * cos_cone + sin_cone * sin_cone * cos_phi * cos_phi)
        centre = math.atan2(sin_cone * cos_phi, cos_cone)
        if theta_low <= centre <= theta_high:
            cos_psi = amplitude
        else:
            cos_psi = max(cos_cone * math.cos(theta_low) + sin_cone * cos_phi * math.sin(theta_low),
                       cos_cone * math.cos(theta_high) + sin_cone * cos_phi * math.sin(theta_high))
        psi = math.acos(min(1.0, max(-1.0, cos_psi)))
        separation = max(0.0, psi - cap)
        value = _ray_bound(separation, r_min_m, mu_s, mu_t, g, phase_bound)
        if not value < np.inf:
            return np.inf
        total += phi_weight[k] * value
    return total


@njit(cache=True)
def _element_seen_from_receiver(start, direction, length_m, receiver, radius_m):
    r"""Geometry of one element relative to one OM (step 1).

    With :math:`d` the vector from the start to the OM centre and :math:`u`
    the unit direction: :math:`z_+ = d\cdot u`, :math:`z_- = z_+ - L`,
    :math:`\rho = |d - z_+ u|`, :math:`z_{near} = z_-` if :math:`z_- > 0`,
    :math:`-z_+` if :math:`z_+ < 0`, else 0, and
    :math:`r_{min} = \sqrt{\rho^2 + z_{near}^2}`. The glass of radius
    :math:`a` = ``radius_m`` is seen under :math:`\arcsin(a/r_{min})` and the
    surface distances are :math:`r_{min} - a`, :math:`\rho - a`, floored at 0.
    """
    dx = receiver[0] - start[0]
    dy = receiver[1] - start[1]
    dz = receiver[2] - start[2]
    ux = direction[0]
    uy = direction[1]
    uz = direction[2]
    z_plus_m = dx * ux + dy * uy + dz * uz
    z_minus_m = z_plus_m - length_m
    px = dx - z_plus_m * ux
    py = dy - z_plus_m * uy
    pz = dz - z_plus_m * uz
    rho = math.sqrt(px * px + py * py + pz * pz)
    if z_minus_m > 0.0:
        z_near_m = z_minus_m
    elif z_plus_m < 0.0:
        z_near_m = -z_plus_m
    else:
        z_near_m = 0.0
    r_min = math.hypot(rho, z_near_m)
    if radius_m > 0 and r_min > 0:
        cap = math.asin(min(1.0, radius_m / r_min))
    else:
        cap = 0.0
    return ElementSeen(rho, r_min, max(0.0, rho - radius_m), max(0.0, r_min - radius_m),
                       math.atan2(rho, z_plus_m), math.atan2(rho, z_minus_m), cap)


@njit(cache=True)
def _cone_separation(theta_c, seen):
    r"""Separation :math:`\delta` of the cone from the glass (step 2), rad.

    :math:`\delta = \max(0,\ \max(\theta_- - \theta_c,\ \theta_c - \theta_+)
    - \arcsin(a/r_{min}))`, floored at 0 after the cap is subtracted.
    """
    return max(0.0, max(seen.theta_low - theta_c, theta_c - seen.theta_high) - seen.cap)


@njit(cache=True)
def _frozen_cone(beta_n, g, seen, phase_bound=None):
    r"""The band-independent part of the ray bound for a frozen cone (steps 2, 3).

    The cone of a frozen source has one :math:`\beta n`, so :math:`\delta`,
    :math:`d = r\sin\min(\delta, \pi/2)`, :math:`p(\cos\delta)` and
    :math:`H(\delta)` are the same in every band; only :math:`\mu_s`,
    :math:`\mu_t` change. This is :func:`_ray_bound` split into
    ``ray_near_factor`` :math:`= p/(\kappa d^2)` and ``ray_far_factor``
    :math:`= H/r`, so that the bound of a band is :math:`\mu_s e^{-\mu_t r}
    \min(\text{near}/\mu_t, \text{far})`.
    The arithmetic is not the same as in :func:`_ray_bound` (a different
    order of the factors), so the two agree to rounding, not bit for bit.
    A closed cone (:math:`\beta n \le 1`) gives zeros.
    """
    if not beta_n > 1.0:
        return FrozenCone(0.0, 0.0, 0.0, 0.0, 0.0)
    theta_c = math.acos(min(1.0, 1.0 / beta_n))
    sin_theta_c = math.sqrt(max(0.0, 1.0 - 1.0 / (beta_n * beta_n)))
    separation = _cone_separation(theta_c, seen)
    ray_near_factor = 0.0
    ray_far_factor = 0.0
    if separation > CONE_CROSSING_RAD and seen.surface_r_min_m > 0.0:
        distance = seen.surface_r_min_m * math.sin(min(separation, 0.5 * math.pi))
        kappa = 2.0 * math.sin(0.5 * separation) ** 2
        phase_at_separation = _density_beyond(math.cos(separation), g, phase_bound)
        ray_near_factor = phase_at_separation / (kappa * distance * distance)
        ray_far_factor = _angle_upper(separation, g, phase_bound) / seen.surface_r_min_m
    return FrozenCone(theta_c, sin_theta_c, separation, ray_near_factor, ray_far_factor)


@njit(cache=True)
def _line_prefactor(photons, length_m, mu_s, phase_max, sin_theta_c):
    r""":math:`(N_b/L)\,\mu_s\, p_{max}/(2\sin\theta_c)` of the line bound (step 4)."""
    return photons / length_m * mu_s * phase_max / (2.0 * sin_theta_c)


@njit(cache=True)
def _band_bound(seen, frozen, same_cone, photons, length_m, mu_s, mu_t,
                cone_beta_n, g, phase_max, scale, area_m2, acceptance_max,
                radius_m, phi_cos, phi_weight, phase_bound):
    r"""Bound of one element at one OM in one open band (steps 2 to 5).

    Parameters are the geometry ``seen`` (step 1), the frozen cone,
    ``photons`` :math:`N_b`, ``length_m``, the band's
    ``mu_s``, ``mu_t`` and :math:`\beta n_b` of its cone, and the factors
    ``scale`` :math:`= A_{OM}A_{max}\cdot(4\text{ or }1)` and
    ``area_m2``. Returns ``inf`` if the cone of this band is closed.
    """
    if cone_beta_n <= 1.0:
        return np.inf
    if same_cone:
        theta_c = frozen.theta_c
        sin_theta_c = frozen.sin_theta_c
        if frozen.separation > CONE_CROSSING_RAD and seen.surface_r_min_m > 0.0:
            ray = (photons * mu_s * math.exp(-mu_t * seen.surface_r_min_m)
                   * min(frozen.ray_near_factor / mu_t, frozen.ray_far_factor))
        else:
            ray = np.inf
    else:
        theta_c = math.acos(min(1.0, 1.0 / cone_beta_n))
        sin_theta_c = math.sqrt(max(0.0, 1.0 - 1.0 / (cone_beta_n * cone_beta_n)))
        separation = _cone_separation(theta_c, seen)
        ray = photons * _ray_bound(separation, seen.surface_r_min_m, mu_s, mu_t, g, phase_bound)
    if phi_cos.shape[0] > 0:
        ray = min(ray, photons * _azimuth_ray_bound(
            theta_c, seen.theta_low, seen.theta_high, seen.surface_r_min_m, mu_s, mu_t, g,
            phi_cos, phi_weight, seen.cap, phase_bound))
    line = np.inf
    if seen.surface_rho_m > 0.0 and sin_theta_c > 0.0:
        line = (_line_prefactor(photons, length_m, mu_s, phase_max, sin_theta_c)
                * _yukawa_upper(seen.surface_rho_m, mu_t / sin_theta_c, mu_t))
    bound = scale * min(ray, line)
    if radius_m > 0.0 and seen.r_min_m > radius_m and seen.rho_m > 0.0 and sin_theta_c > 0.0:
        bound = min(bound, _visible_cap_line_bound(seen, photons, length_m, mu_s, mu_t, sin_theta_c,
                                                   phase_max, area_m2, acceptance_max, radius_m))
    return bound


@njit(cache=True)
def _visible_cap_line_bound(seen, photons, length_m, mu_s, mu_t, sin_theta_c, phase_max,
                            area_m2, acceptance_max, radius_m):
    r"""Line bound of the glass sphere through its visible solid angle (step 5b).

    :math:`2 A_{OM} A_{max}` times the line bound of step 4 for the OM
    centre, with the extinction :math:`e^{-\mu_t(\rho - a)}` of the last
    flight (:func:`_entry_yukawa_upper`). This tightens the bound of the
    charge only; the charge itself is not changed.
    """
    shifted = _entry_yukawa_upper(seen.rho_m, mu_t / sin_theta_c, mu_t, radius_m)
    if math.isfinite(shifted):
        centre = _line_prefactor(photons, length_m, mu_s, phase_max, sin_theta_c) * shifted
    else:
        centre = np.inf
    return 2.0 * area_m2 * acceptance_max * centre


@njit(cache=True, parallel=True)
def _packet_bounds(start_m, direction, length_m, beta, coefficient0, coefficient2, receivers_m,
                   areas_m2, n_phase, n_cone, mu_s_per_m, mu_t_per_m, s0, s2, g, acceptance_max,
                   phase_max, phi_cos, phi_weight, receiver_radius_m, out, phase_bound):
    r"""Add the bound of every element at every OM, per band, into ``out`` (steps 1 to 6).

    For OM ``j`` and element ``e``: the geometry (step 1) and, for a frozen
    cone, its band-independent part (steps 2, 3); then per band
    :func:`_band_bound` with :math:`N_b = c_0 s_{0,b} + c_2 s_{2,b}`
    (``s0``, ``s2`` are :math:`s_{0,b}`, :math:`s_{2,b}`; ``n_phase`` is
    :math:`n_b` of the emission threshold, ``n_cone`` the index of the cone,
    equal to ``n_phase`` unless the cone is frozen).
    Bands below the Cherenkov threshold (:math:`\beta n_b \le 1`), without
    scattering or without photons add nothing. ``out`` has shape
    ``(bands, receivers)`` and is parallel over the OMs.
    """
    n_band = n_phase.shape[0]
    same_cone = np.all(n_cone == n_cone[0])
    for j in prange(receivers_m.shape[0]):
        radius = receiver_radius_m[j]
        scale = areas_m2[j] * acceptance_max * (4.0 if radius > 0 else 1.0)
        for e in range(start_m.shape[0]):
            seen = _element_seen_from_receiver(start_m[e], direction[e], length_m[e],
                                               receivers_m[j], radius)
            if same_cone:
                frozen = _frozen_cone(beta[e] * n_cone[0], g, seen, phase_bound)
            else:
                frozen = FrozenCone(0.0, 0.0, 0.0, 0.0, 0.0)
            for b in range(n_band):
                if beta[e] * n_phase[b] <= 1.0 or mu_s_per_m[b] <= 0.0:
                    continue
                photons = coefficient0[e] * s0[b] + coefficient2[e] * s2[b]
                if photons <= 0.0:
                    continue
                out[b, j] += _band_bound(
                    seen, frozen, same_cone, photons, length_m[e], mu_s_per_m[b], mu_t_per_m[b],
                    beta[e] * n_cone[b], g, phase_max, scale, areas_m2[j], acceptance_max,
                    radius, phi_cos, phi_weight, phase_bound)


def bound_constants(kernel: object) -> BoundConstants:
    r"""Anisotropy, :math:`A_{max}` and :math:`p_{max}` of the bounds (step 3 to 5).

    .. math::
        A_{max} = \sum_\ell |\alpha_\ell|\,\frac{2\ell + 1}{4\pi}
        \ge \max_x |A(x)|, \qquad
        p_{max} = p(1) = \frac{1 + g}{4\pi(1 - g)^2},

    since :math:`A(x) = \sum_\ell \alpha_\ell (2\ell + 1) P_\ell(x)/4\pi` with
    :math:`|P_\ell| \le 1`, and :math:`p_{HG}(1) = (1 - g^2)/(4\pi(1 -
    g)^3)`.

    Parameters
    ----------
    kernel
        A transport kernel; ``kernel.medium.phase_function``, for HG with
        :math:`0 \le g < 1`, and ``kernel.acceptance()['alpha']``, the Legendre coefficients of
        the OM acceptance.

    Returns
    -------
    BoundConstants
        ``(g, acceptance_max, phase_max, phase_bound)``.

    Raises
    ------
    ValueError
        If :math:`g` of HG is outside :math:`[0, 1)`: the bounds use that the
        density decreases with the angle. Another function is replaced by
        its largest value at and beyond every angle, which does decrease.

    Example
    -------
    For :math:`g = 0.9` and an isotropic acceptance :math:`\alpha = (1)`,
    :math:`A_{max} = 1/4\pi` and :math:`p_{max} = 1.9/(4\pi\cdot 0.01) =
    190/4\pi`:

    >>> from types import SimpleNamespace
    >>> kernel = SimpleNamespace(medium=SimpleNamespace(phase_function=HenyeyGreenstein(0.9)),
    ...                          acceptance=lambda: {'alpha': [1.0]})
    >>> constants = bound_constants(kernel)
    >>> round(constants.acceptance_max * 4 * np.pi, 12), round(constants.phase_max * 4 * np.pi, 9)
    (1.0, 190.0)
    """
    alpha = np.asarray(kernel.acceptance()['alpha'], float)
    acceptance_max = float(np.sum(abs(alpha) * (2 * np.arange(len(alpha)) + 1)) / (4 * np.pi))
    phase = kernel.medium.phase_function
    if not isinstance(phase, HenyeyGreenstein):
        return BoundConstants(phase.mean_cosine, acceptance_max, phase.extremes().maximum, phase.bound())
    g = phase.g
    if not 0 <= g < 1:
        raise ValueError('packet bounds need the HG mean cosine 0 <= g < 1 '
                         f'(density decreasing with angle), got {g}')
    phase_max = (1 + g) / (4 * np.pi * (1 - g) ** 2)
    return BoundConstants(g, acceptance_max, phase_max)


def azimuth_partition(nodes: int) -> AzimuthPartition:
    r"""Left endpoints and weights of a partition of the azimuth :math:`[0, \pi]` (step 3).

    The edges are :math:`\pi (k/N)^2`, :math:`k = 0..N`: the spacing grows
    quadratically, so that the steep side near the cone is resolved. The
    nodes are the cosines of the left edges, the weights the interval
    lengths over :math:`\pi`, so they sum to 1. ``nodes = 0`` switches the
    azimuth refinement off (only the worst-azimuth bound is used). The
    azimuth :math:`\phi = 0` is that of the smallest separation, where the
    bound changes fastest, so the fine cells lie there.

    Parameters
    ----------
    nodes : int
        Number of intervals :math:`N`; 0 switches the refinement off.

    Returns
    -------
    AzimuthPartition
        ``cos_phi`` and ``weight``, each of shape ``(N,)`` (empty for 0).

    Example
    -------
    Two nodes: edges :math:`0, \pi/4, \pi`, so the cosines are
    :math:`1, \cos(\pi/4)` and the weights :math:`1/4, 3/4`:

    >>> part = azimuth_partition(2)
    >>> part.cos_phi.round(6).tolist(), part.weight.tolist()
    ([1.0, 0.707107], [0.25, 0.75])
    """
    if nodes == 0:
        return AzimuthPartition(np.empty(0), np.empty(0))
    edges = np.pi * (np.arange(nodes + 1) / nodes) ** 2
    return AzimuthPartition(np.cos(edges[:-1]), np.diff(edges) / np.pi)


def _receiver_radii_m(receiver_radius_m: ArrayLike | None, count: int) -> np.ndarray:
    """Glass radii, shape ``(count,)``: 0 if ``None``, a scalar repeated, else per OM."""
    if receiver_radius_m is None:
        return np.zeros(count)
    radii = np.broadcast_to(np.asarray(receiver_radius_m, float), (count,)).copy()
    if not np.isfinite(radii).all() or np.any(radii < 0):
        raise ValueError('finite nonnegative receiver radii required')
    return radii


def _cone_phase_index(elements: object, phase: np.ndarray) -> np.ndarray:
    """Phase index of the cone per band: the band's own, or the source's reference if frozen."""
    if getattr(elements, 'cone_model', 'spectral') != 'frozen':
        return phase
    reference = float(elements.reference_phase_index)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError('finite positive cone phase index required')
    return np.full_like(phase, reference)


def _kernel_arrays(elements: object, tables: Mapping[str, np.ndarray],
                   areas_m2: ArrayLike) -> dict[str, np.ndarray]:
    """Contiguous float arrays of the elements and band optics, keyed by the kernel arguments."""
    def contiguous(values: ArrayLike) -> np.ndarray:
        return np.ascontiguousarray(values, float)

    n_phase = contiguous(tables['phase_index'])
    return dict(
        start_m=contiguous(elements.start_m),
        direction=contiguous(elements.direction),
        length_m=contiguous(elements.length_m),
        beta=contiguous(elements.beta),
        coefficient0=contiguous(elements.coefficient0),
        coefficient2=contiguous(elements.coefficient2),
        areas_m2=contiguous(areas_m2),
        n_phase=n_phase,
        n_cone=_cone_phase_index(elements, n_phase),
        mu_s_per_m=contiguous(tables['mus']),
        mu_t_per_m=contiguous(tables['mut']),
        s0=contiguous(tables['s0w']),
        s2=contiguous(tables['s2w']))


def packet_first_bounds(elements: object, receivers_m: ArrayLike, areas_m2: ArrayLike,
                        tables: Mapping[str, np.ndarray], constants: BoundConstants, *,
                        azimuth_nodes: int = 0,
                        receiver_radius_m: ArrayLike | None = None) -> np.ndarray:
    r"""All-time order-1 upper bounds of one packet, per band and OM (steps 1 to 6).

    Every band applies its own Cherenkov threshold to the elements. Frozen
    cones use the source's reference phase index for the geometry while each
    band keeps its own emission threshold and spectral yield. For a glass
    sphere, every point of it uses the distances reduced by :math:`a` and the
    angular cap, with the factor 4 (or the visible-cap bound) of step 5. The
    omitted charge then stays below :math:`\epsilon` times the computed one,
    as without the glass. The sum is padded by :data:`ROUNDING_MARGIN` and
    rounded up.

    Parameters
    ----------
    elements : SpectralLightElements
        The elements of one packet, positive lengths.
    receivers_m : array_like
        OM centres, shape ``(M, 3)``, m.
    areas_m2 : array_like
        Collection areas :math:`A_{OM}`, shape ``(M,)``, m\ :sup:`2`.
    tables : mapping of str to ndarray
        ``lighthit.prompt.spectral_tables(kernel)``: ``wavelength_nm``,
        ``phase_index``, ``mus``, ``mut`` (1/m), ``s0w``, ``s2w``, one entry
        per band.
    constants : BoundConstants
        From :func:`bound_constants`.
    azimuth_nodes : int
        Nodes of the azimuth refinement; 0 switches it off.
    receiver_radius_m : float or array_like, optional
        Glass radius, m; ``None`` for point receivers.

    Returns
    -------
    ndarray
        Bound, shape ``(bands, M)``; ``inf`` where no bound exists (the cone
        crosses the OM and the OM lies on the line of the element).

    Example
    -------
    One element of 1 m along :math:`z` in a band with :math:`\beta n = 0.7
    < 1` (below threshold) gives 0 (the rounding
    up by ``nextafter`` makes it the smallest positive number); a band with :math:`\beta n = 1.34` at an
    OM on the axis inside the element (every direction to the OM lies in
    the cone's reach and :math:`\rho = 0`) gives no bound:

    >>> from lighthit.sources import SpectralLightElements
    >>> element = SpectralLightElements(
    ...     start_m=np.zeros((1, 3)), direction=np.array([[0., 0., 1.]]),
    ...     length_m=np.ones(1), beta=np.ones(1), coefficient0=np.ones(1),
    ...     coefficient2=-np.ones(1), start_ns=np.zeros(1), end_ns=np.ones(1),
    ...     row_index=np.zeros(1, int), uid=np.zeros(1, int), cone_model='spectral')
    >>> tables = dict(wavelength_nm=np.array([400., 450.]), phase_index=np.array([0.7, 1.34]),
    ...               mus=np.full(2, 0.02), mut=np.full(2, 0.05),
    ...               s0w=np.ones(2), s2w=np.ones(2) / 1.34 ** 2)
    >>> constants = BoundConstants(0.9, 1 / (4 * np.pi), 190 / (4 * np.pi))
    >>> bound = packet_first_bounds(element, [[0., 0., 0.5]], [1.0], tables, constants)
    >>> bool(bound[0, 0] < 1e-300), bool(np.isinf(bound[1, 0]))
    (True, True)
    """
    constants = BoundConstants(*constants)
    if np.any(np.asarray(elements.length_m) <= 0):
        raise ValueError('positive segment lengths required')
    receivers_m = np.ascontiguousarray(receivers_m, float)
    out = np.zeros((len(tables['wavelength_nm']), len(receivers_m)))
    if len(receivers_m) and len(elements):
        partition = azimuth_partition(int(azimuth_nodes))
        _packet_bounds(
            **_kernel_arrays(elements, tables, areas_m2),
            receivers_m=receivers_m,
            g=constants.g, acceptance_max=constants.acceptance_max,
            phase_max=constants.phase_max,
            phi_cos=partition.cos_phi, phi_weight=partition.weight,
            receiver_radius_m=_receiver_radii_m(receiver_radius_m, len(receivers_m)),
            out=out, phase_bound=constants.phase_bound)
    # Absorb the rounding of the sums; the bounds stay upper bounds.
    return np.nextafter(out * (1 + ROUNDING_MARGIN), np.inf)


def seed_packets(bounds, seed_fraction: float) -> np.ndarray:
    r"""Per OM, the packets with the largest bounds that cover ``seed_fraction`` (step 7).

    Parameters
    ----------
    bounds : array_like
        Shape ``(packets, receivers)``, 0 where a packet does not reach an
        OM, ``inf`` where no bound exists.
    seed_fraction : float
        Fraction of the sum of the finite bounds of an OM, in :math:`[0, 1]`.

    Returns
    -------
    ndarray of bool
        Seed mask, shape ``(packets, receivers)``. Every pair with an
        infinite bound is a seed, and so is the largest bound of every OM
        (a packet with a zero bound is never a seed).

    Example
    -------
    Bounds 5, 3, 2 (sum 10) at one OM and a fraction 0.5: the largest alone
    covers it (5 >= 0.5 x 10):

    >>> seed_packets([[5.0], [3.0], [2.0]], 0.5).ravel().tolist()
    [True, False, False]
    """
    bounds = np.asarray(bounds, float)
    seed = ~np.isfinite(bounds)
    finite = np.where(np.isfinite(bounds), bounds, 0.)
    for j in range(bounds.shape[1]):
        column = finite[:, j]
        total = column.sum()
        if total <= 0:
            continue
        order = np.argsort(-column, kind='stable')
        cumulative = np.cumsum(column[order])
        count = int(np.searchsorted(cumulative, seed_fraction * total) + 1)
        seed[order[:count], j] |= column[order[:count]] > 0
    return seed


def select_skips(bounds, cost, seed, computed_seed_charge, epsilon: float) -> np.ndarray:
    r"""Certified omissions: the pairs left out so that the omitted bounds stay small (step 8).

    A pair with a zero bound is omitted (zero charge: no emitting element or
    no scattering). Non-seed pairs with a finite positive bound are omitted
    greedily by the largest ``cost / bound`` while, at the OM :math:`j`,

    .. math::
        \sum_{p\ \mathrm{omitted}} B_{pj} \le \epsilon\, Q_{seed,j}.

    An OM with :math:`Q_{seed,j} \le 0` omits nothing but zero bounds.

    Parameters
    ----------
    bounds : array_like
        Shape ``(packets, receivers)``.
    cost : array_like
        Work estimate per packet, shape ``(packets,)`` (pencils or elements).
    seed : ndarray of bool
        From :func:`seed_packets`.
    computed_seed_charge : array_like
        :math:`Q_{seed,j}`, the charge computed for the seed packets, shape
        ``(receivers,)``.
    epsilon : float
        Allowed omitted fraction.

    Returns
    -------
    ndarray of bool
        Shape ``(packets, receivers)``.

    Example
    -------
    Budget :math:`0.1 \times 10 = 1`. Bounds 0.6, 0.5, 0.3 at equal cost:
    the largest ``cost/bound`` is that of the packet with bound 0.3 (ratio
    3.3), then 0.5 (ratio 2), 0.8 in total; adding 0.6 would give 1.4 > 1. The seed is the last packet, of bound 9.

    >>> bounds = np.array([[0.6], [0.5], [0.3], [9.0]])
    >>> seed = np.array([[False], [False], [False], [True]])
    >>> select_skips(bounds, np.ones(4), seed, [10.0], 0.1).ravel().tolist()
    [False, True, True, False]
    """
    bounds = np.asarray(bounds, float)
    cost = np.asarray(cost, float)
    skip = (bounds == 0) & ~seed
    for j in range(bounds.shape[1]):
        budget = epsilon * float(computed_seed_charge[j])
        if not budget > 0:
            continue
        candidates = np.flatnonzero(~seed[:, j] & np.isfinite(bounds[:, j]) & (bounds[:, j] > 0))
        if not len(candidates):
            continue
        ratio = cost[candidates] / bounds[candidates, j]
        used = 0.
        for p in candidates[np.argsort(-ratio, kind='stable')]:
            if used + bounds[p, j] <= budget:
                used += bounds[p, j]
                skip[p, j] = True
    return skip
