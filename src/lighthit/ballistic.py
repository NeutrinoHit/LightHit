r"""Unscattered Cherenkov light of straight elements at optical modules with an angular acceptance.

Why
---
The light of scattering order 0 travels from the track to the optical module
(OM) in a straight line. For a straight radiating element it has a closed
form: the photons leave the element on its Cherenkov cone, so an OM is
reached from at most one point of the element. An OM with an angular
acceptance counts the photon according to the direction in which it actually
arrives, the direction from that point; the direction from the middle of the
element differs from it. This module computes the charge and the arrival times
with plain numpy. It is the reference of the compiled kernel in
:mod:`lighthit.ballistic_fast`, which the routes use; ``tests/test_directional_numba.py``
compares the two on shared inputs.

Notation
--------
===========================  =============================  =======================================
symbol                       code                           meaning
===========================  =============================  =======================================
:math:`\vec x_0`             ``elements.start_m``           start of the element, m
:math:`\hat u`               ``elements.direction``, ``u``  its unit direction
:math:`L`                    ``elements.length_m``          its length, m
:math:`N`                    ``elements.photons``           photons it emits
:math:`t_0,\ t_1`            ``start_ns``, ``end_ns``       emission times at its two ends, ns
:math:`\theta_c`             ``cone_cosine``,               Cherenkov angle
                             ``sin_theta_c``
:math:`\vec r`               ``receivers``                  centre of the OM, m
:math:`\hat n`               ``look_directions``            axis of the OM (unit)
:math:`\vec o`               ``offset``                     :math:`\vec r - \vec x_0`, m
:math:`a`                    ``along``                      :math:`\vec o\cdot\hat u`, m
:math:`\rho`                 ``rho``                        distance of the OM from the line of the
                                                            element, m
:math:`a_*`                  ``a_star``                     cone root: emission point along the
                                                            element, m
:math:`d_*`                  ``d_star``                     flight from the cone root to the OM, m
:math:`\hat s`               ``arrival_direction``          direction of travel of the photon
:math:`\mu_t`                ``medium.extinction_per_m``    extinction, 1/m
:math:`v_g`                  ``medium.speed_m_per_ns``      group speed, m/ns
:math:`\alpha_l`             ``alpha``                      Legendre coefficients of the acceptance
:math:`A(x)`                 acceptance                     probability to count a photon with
                                                            :math:`x = \hat s\cdot\hat n`
===========================  =============================  =======================================

Method
------
1. **Cone root** (:func:`cone_roots`). A photon emitted at the point
   :math:`\vec x_0 + a\,\hat u` under the angle :math:`\theta_c` to
   :math:`\hat u` reaches the OM when the OM, seen from that point, is at the
   angle :math:`\theta_c` to the axis. With
   :math:`\rho = |\vec o - (\vec o\cdot\hat u)\,\hat u|`, the length of
   the part of :math:`\vec o` across the element:

   .. math::
       \frac{\rho}{\vec o\cdot\hat u - a_*} = \tan\theta_c
       \quad\Longrightarrow\quad
       a_* = \vec o\cdot\hat u - \rho\,\frac{\cos\theta_c}{\sin\theta_c},
       \qquad d_* = \frac{\rho}{\sin\theta_c} .

   The element lights the OM when :math:`0 \le a_* < L`.

2. **Arrival direction**:
   :math:`\hat s = (\vec o - a_*\hat u)/d_*`.

3. **Fluence**. The element emits :math:`N/L` photons per metre. The photons
   emitted from :math:`da` cross, at the distance :math:`\rho` from the axis,
   a ring of circumference :math:`2\pi\rho`; the cones of the two ends of
   :math:`da` are :math:`da\,\sin\theta_c` apart, measured across the rays.
   The area normal to the rays is :math:`2\pi\rho\,\sin\theta_c\,da`, hence

   .. math::
       \Phi = \frac NL\,\frac{e^{-\mu_t d_*}}{2\pi\rho\,\sin\theta_c}
       \quad [\text{photons/m}^2] .

4. **Charge** (:func:`ballistic_weight`):
   :math:`Q = \Phi\,A(\hat s\cdot\hat n)`, with the acceptance rebuilt from
   its Legendre coefficients (:func:`acceptance_from_coefficients`), the same
   :math:`\alpha_l` that the scattered orders use.

5. **Arrival time** (:func:`arrival_times`). The emission time is linear
   along the element, the light flies with the group speed:

   .. math::
       t = t_0 + \frac{a_*}{L}\,(t_1 - t_0) + \frac{d_*}{v_g} - t_{origin} .

   The charge goes to the bin :math:`e_k \le t < e_{k+1}`. Light outside the
   window stays in :math:`Q` and enters no bin.

Limits. :math:`\sin\theta_c = 0` (no cone, :math:`\beta n \le 1`): the root
is at :math:`-\infty` and the element lights nothing. :math:`\rho \to 0` (the
OM on the line of the element): the fluence of step 3 diverges as
:math:`1/\rho`; the code bounds :math:`\rho` from below by
:math:`10^{-150}` m, which keeps the numbers finite and has no physical
meaning. :math:`\rho` is the length of the perpendicular vector and not
:math:`\sqrt{|\vec o|^2 - a^2}`: that difference cancels and loses
:math:`\rho` below :math:`\sqrt{\epsilon}\,|\vec o|` (about
:math:`10^{-8}|\vec o|`, :math:`\epsilon = 2.2\times 10^{-16}`), so that
an OM within a few nanometres of the line was given the floor
:math:`10^{-150}` m and about :math:`10^{151}` photons/m^2. The perpendicular
vector is accurate to :math:`\epsilon\,|\vec o|`; only an OM exactly on the
line reaches the floor.

The order-0 route that sums this over the wavelengths is described in
``docs/prompt.md`` (:mod:`lighthit.prompt_order0`).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import eval_legendre

__all__ = ["acceptance_from_coefficients", "ballistic_directional"]

#: Lower bound of :math:`\rho^2` (m^2) and of :math:`L` (m): the smallest
#: values that keep the divisions finite. No physical scale; see the limits
#: in the module docstring.
TINY = 1e-300

#: Largest deviation of :math:`|\hat n|` from 1 accepted for a look direction.
UNIT_VECTOR_TOLERANCE = 1e-9


class BallisticResponse(NamedTuple):
    """Order-0 response of the OMs (:func:`ballistic_directional`); unpacks as ``charge, bins``.

    Attributes
    ----------
    charge : (M,) array
        :math:`Q` of each OM: photons/m^2 times the unit of the acceptance.
    bins : (M, K) array or None
        The same charge by arrival-time bin; ``None`` without a time window.
    """
    charge: np.ndarray
    bins: np.ndarray | None


@dataclass(frozen=True)
class ConeRoots:
    r"""The elements that light one OM and the geometry of their light (steps 1 and 2).

    Attributes
    ----------
    lit : (N,) bool array
        Elements with :math:`0 \le a_* < L`. The other arrays hold these
        elements only, :math:`N_{lit}` of them.
    a_star : (N_lit,) array
        Cone root :math:`a_*`, m from the start of the element.
    rho : (N_lit,) array
        Distance :math:`\rho` of the OM from the line of the element, m.
    sin_theta_c : (N_lit,) array
        :math:`\sin\theta_c`.
    d_star : (N_lit,) array
        Flight :math:`d_*`, m.
    arrival_direction : (N_lit, 3) array
        :math:`\hat s`.
    """
    lit: np.ndarray
    a_star: np.ndarray
    rho: np.ndarray
    sin_theta_c: np.ndarray
    d_star: np.ndarray
    arrival_direction: np.ndarray


def acceptance_from_coefficients(alpha: ArrayLike, cosines: ArrayLike) -> np.ndarray:
    r"""Angular acceptance of an OM rebuilt from its Legendre coefficients.

    .. math::
        A(x) = \sum_l \alpha_l\,\frac{2l + 1}{4\pi}\,P_l(x),
        \qquad \alpha_l = 2\pi\int_{-1}^{1} A(x)\,P_l(x)\,dx ,

    exact for an acceptance that is a polynomial of degree ``len(alpha) - 1``
    (:mod:`lighthit.cache`, step 3).

    Parameters
    ----------
    alpha : (L,) array
        Coefficients :math:`\alpha_l`, in the unit of :math:`A`.
    cosines : (K,) array or float
        :math:`x = \hat s\cdot\hat n`, the cosine between the direction of
        travel of the photon and the axis of the OM.

    Returns
    -------
    (K,) array
        :math:`A(x)`.

    Example
    -------
    An isotropic OM of unit efficiency has :math:`\alpha_0 = 4\pi` alone;
    :math:`\alpha = (4\pi, 4\pi/3)` is :math:`A = 1 + x`, because
    :math:`2\pi\int x\cdot x\,dx = 4\pi/3`:

    >>> acceptance_from_coefficients([4 * np.pi], [-1.0, 0.3, 1.0])
    array([1., 1., 1.])
    >>> acceptance_from_coefficients([4 * np.pi, 4 * np.pi / 3], [-1.0, 0.0, 1.0]).round(12) + 0.0
    array([0., 1., 2.])
    """
    alpha = np.asarray(alpha, float)
    ell = np.arange(len(alpha))
    basis = eval_legendre(ell[None, :], np.atleast_1d(cosines)[:, None])
    return basis @ (alpha * (2 * ell + 1)) / (4 * np.pi)


def ballistic_directional(elements, receivers: ArrayLike, look_directions: ArrayLike, medium,
                          cone_cosine: ArrayLike, alpha: ArrayLike, *,
                          time_origin_ns: ArrayLike | None = None,
                          relative_edges_ns: ArrayLike | None = None,
                          element_chunk: int = 65536) -> BallisticResponse:
    r"""Order-0 charge of straight elements at directional OMs, and optionally its arrival-time bins.

    .. math::
        Q = \sum_{\text{elements}} \frac NL\,
        \frac{e^{-\mu_t d_*}}{2\pi\rho\,\sin\theta_c}\,A(\hat s\cdot\hat n),

    over the elements whose cone root lies on them; the five steps of the
    module docstring.

    Parameters
    ----------
    elements : lighthit.g4_source.LightElements
        The emitting elements. Read: ``start_m`` (N, 3), ``direction``
        (N, 3), ``length_m`` (N,), ``photons`` (N,) and, for the time bins,
        ``start_ns``, ``end_ns`` (N,).
    receivers : (M, 3) array
        Centres of the OMs, m.
    look_directions : (M, 3) array
        Unit axes :math:`\hat n` of the OMs.
    medium : lighthit.medium.Medium
        Read: ``extinction_per_m`` (:math:`\mu_t`) and ``speed_m_per_ns``
        (the group speed :math:`v_g`).
    cone_cosine : (N,) array
        :math:`\cos\theta_c` of each element.
    alpha : (L,) array
        Legendre coefficients of the acceptance
        (:func:`acceptance_from_coefficients`).
    time_origin_ns : (M,) array, optional
        Time origin :math:`t_{origin}` of each OM, ns.
    relative_edges_ns : (K + 1,) array, optional
        Increasing bin edges relative to the origin, ns.
    element_chunk : int
        Elements processed at once: bounds the memory of the temporary
        arrays, does not change the result.

    Returns
    -------
    BallisticResponse
        ``(charge, bins)``: ``charge`` (M,), photons/m^2 times the unit of
        :math:`A`; ``bins`` (M, K), or ``None`` unless both
        ``time_origin_ns`` and ``relative_edges_ns`` are given. Arrivals
        outside the requested window stay in the charge and are not folded
        into an edge bin, as in the compiled kernel.

    Raises
    ------
    ValueError
        Arrays of wrong shape, look directions that are not unit vectors,
        edges that do not increase.

    Example
    -------
    One element of 10 m along :math:`z` with 1000 photons and
    :math:`\cos\theta_c = 0.6`; an isotropic OM at :math:`\rho = 4` m,
    :math:`z = 5` m. The root is :math:`a_* = 5 - 4\cdot 0.6/0.8 = 2` m, the
    flight :math:`d_* = 4/0.8 = 5` m, and with :math:`\mu_t = 0.04`/m

    .. math::
        Q = \frac{1000}{10}\,\frac{e^{-0.2}}{2\pi\cdot 4\cdot 0.8} = 4.072033 .

    The photon leaves at :math:`t = 0.2\cdot 50 = 10` ns and flies
    :math:`5/(0.2998/1.5) = 25.02` ns: it arrives in the bin 30-40 ns.

    >>> from lighthit.g4_source import LightElements
    >>> from lighthit.medium import Medium
    >>> one, index = np.ones(1), np.arange(1)
    >>> elements = LightElements(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), 10.0 * one, 1000.0 * one,
    ...                          0.6 * one, 0.0 * one, 50.0 * one, index, index, None, {})
    >>> medium = Medium(absorption_per_m=0.02, scattering_per_m=0.02, g=0.9, group_index=1.5)
    >>> response = ballistic_directional(
    ...     elements, np.array([[4.0, 0.0, 5.0]]), np.array([[0.0, 0.0, 1.0]]), medium,
    ...     elements.cone_cosine, [4 * np.pi], time_origin_ns=np.zeros(1),
    ...     relative_edges_ns=np.array([0.0, 10.0, 20.0, 30.0, 40.0]))
    >>> response.charge.round(6), response.bins.round(6)
    (array([4.072033]), array([[0.      , 0.      , 0.      , 4.072033]]))
    """
    receivers, looks = _check_receivers(receivers, look_directions)
    cone_cosine = np.ascontiguousarray(cone_cosine, dtype=float)
    sine = np.sqrt(np.maximum(1.0 - cone_cosine ** 2, 0.0))
    start, direction, length, photons = _element_arrays(elements, cone_cosine)
    want_bins = time_origin_ns is not None and relative_edges_ns is not None
    if want_bins:
        origins, edges = _check_time_window(time_origin_ns, relative_edges_ns, len(receivers))
        start_ns = np.ascontiguousarray(elements.start_ns, dtype=float)
        end_ns = np.ascontiguousarray(elements.end_ns, dtype=float)
        bins = np.zeros((len(receivers), len(edges) - 1))
    else:
        bins = None
    charge = np.zeros(len(receivers))
    safe_length = np.where(length > TINY, length, TINY)
    for index in range(len(receivers)):
        for first_element in range(0, len(start), element_chunk):
            piece = slice(first_element, first_element + element_chunk)

            # 1, 2. the elements whose cone root lies on them; flight and arrival direction
            roots = cone_roots(offset=receivers[index][None, :] - start[piece], u=direction[piece],
                               cos_theta_c=cone_cosine[piece], sin_theta_c=sine[piece],
                               length=length[piece])
            if not np.any(roots.lit):
                continue

            # 3, 4. fluence times the acceptance at the arrival direction
            weight = ballistic_weight(roots, photons=photons[piece][roots.lit],
                                      length=safe_length[piece][roots.lit],
                                      extinction_per_m=medium.extinction_per_m,
                                      look=looks[index], alpha=alpha)
            charge[index] += float(weight.sum())

            # 5. arrival times into the bins of this OM
            if want_bins:
                arrival = arrival_times(roots, length=safe_length[piece][roots.lit],
                                        start_ns=start_ns[piece][roots.lit],
                                        end_ns=end_ns[piece][roots.lit],
                                        speed_m_per_ns=medium.speed_m_per_ns,
                                        origin_ns=origins[index])
                _add_to_bins(bins[index], edges, arrival, weight)
    return BallisticResponse(charge, bins)


# ---------------------------------------------------------------------------
# The steps
# ---------------------------------------------------------------------------

def cone_roots(*, offset: np.ndarray, u: np.ndarray, cos_theta_c: np.ndarray,
               sin_theta_c: np.ndarray, length: np.ndarray) -> ConeRoots:
    r"""Where the cones of the elements reach one OM (steps 1 and 2).

    .. math::
        a = \vec o\cdot\hat u,\quad \rho = |\vec o - a\,\hat u|,\quad
        a_* = a - \rho\,\frac{\cos\theta_c}{\sin\theta_c},\quad
        d_* = \frac{\rho}{\sin\theta_c},\quad
        \hat s = \frac{\vec o - a_*\hat u}{d_*},

    kept for the elements with :math:`0 \le a_* < L`.

    Parameters
    ----------
    offset : (N, 3) array
        :math:`\vec o = \vec r - \vec x_0`, m.
    u : (N, 3) array
        Unit directions of the elements.
    cos_theta_c, sin_theta_c : (N,) arrays
        Cherenkov angle of each element.
    length : (N,) array
        :math:`L`, m.

    Returns
    -------
    ConeRoots

    Example
    -------
    The 3-4-5 triangle: an OM at :math:`\rho = 4` m, :math:`a = 5` m and
    :math:`\tan\theta_c = 4/3` is lit from :math:`a_* = 2` m over
    :math:`d_* = 5` m, the photon travelling along :math:`(0.8, 0, 0.6)`:

    >>> roots = cone_roots(offset=np.array([[4.0, 0.0, 5.0]]), u=np.array([[0.0, 0.0, 1.0]]),
    ...                    cos_theta_c=np.array([0.6]), sin_theta_c=np.array([0.8]), length=np.array([10.0]))
    >>> roots.a_star.round(12), roots.d_star.round(12), roots.arrival_direction.round(12)
    (array([2.]), array([5.]), array([[0.8, 0. , 0.6]]))

    An element of 1 m ends before the root and lights nothing:

    >>> cone_roots(offset=np.array([[4.0, 0.0, 5.0]]), u=np.array([[0.0, 0.0, 1.0]]),
    ...            cos_theta_c=np.array([0.6]), sin_theta_c=np.array([0.8]), length=np.array([1.0])).lit
    array([False])
    """
    along = np.einsum("ij,ij->i", offset, u)
    # rho from the part of o across the element: |o|^2 - a^2 would cancel
    across = offset - along[:, None] * u
    rho_squared = np.maximum(np.einsum("ij,ij->i", across, across), TINY)
    rho = np.sqrt(rho_squared)
    a_star = along - rho * cos_theta_c / sin_theta_c
    lit = (a_star >= 0.0) & (a_star < length)
    a_star = a_star[lit]
    rho = rho[lit]
    sin_theta_c = sin_theta_c[lit]
    d_star = rho / sin_theta_c
    emitted = offset[lit] - a_star[:, None] * u[lit]
    arrival_direction = emitted / d_star[:, None]
    return ConeRoots(lit=lit, a_star=a_star, rho=rho, sin_theta_c=sin_theta_c, d_star=d_star,
                     arrival_direction=arrival_direction)


def ballistic_weight(roots: ConeRoots, *, photons: np.ndarray, length: np.ndarray,
                     extinction_per_m: float, look: np.ndarray, alpha: ArrayLike) -> np.ndarray:
    r"""Charge of one OM from each element that lights it (steps 3 and 4).

    .. math::
        Q = \frac NL\,\frac{e^{-\mu_t d_*}}{2\pi\rho\,\sin\theta_c}\,
            A(\hat s\cdot\hat n) .

    Parameters
    ----------
    roots : ConeRoots
        Geometry of the lit elements.
    photons, length : (N_lit,) arrays
        :math:`N` and :math:`L` (m) of the lit elements.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.
    look : (3,) array
        Axis :math:`\hat n` of the OM.
    alpha : (L,) array
        Legendre coefficients of the acceptance.

    Returns
    -------
    (N_lit,) array
        Photons/m^2 times the unit of :math:`A`.

    Example
    -------
    The geometry of :func:`cone_roots` without extinction and with
    :math:`A = 1`: :math:`100/(2\pi\cdot 4\cdot 0.8) = 4.973592`.

    >>> roots = cone_roots(offset=np.array([[4.0, 0.0, 5.0]]), u=np.array([[0.0, 0.0, 1.0]]),
    ...                    cos_theta_c=np.array([0.6]), sin_theta_c=np.array([0.8]), length=np.array([10.0]))
    >>> ballistic_weight(roots, photons=np.array([1000.0]), length=np.array([10.0]), extinction_per_m=0.0,
    ...                  look=np.array([0.0, 0.0, 1.0]), alpha=[4 * np.pi]).round(6)
    array([4.973592])
    """
    cosine = np.clip(roots.arrival_direction @ look, -1.0, 1.0)
    return (photons / length
            * np.exp(-extinction_per_m * roots.d_star)
            / (2 * np.pi * roots.rho * roots.sin_theta_c)
            * acceptance_from_coefficients(alpha, cosine))


def arrival_times(roots: ConeRoots, *, length: np.ndarray, start_ns: np.ndarray, end_ns: np.ndarray,
                  speed_m_per_ns: float, origin_ns: float) -> np.ndarray:
    r"""Arrival time of the light of each lit element at one OM (step 5).

    .. math::
        t = t_0 + \frac{a_*}{L}\,(t_1 - t_0) + \frac{d_*}{v_g} - t_{origin} .

    Parameters
    ----------
    roots : ConeRoots
        Geometry of the lit elements.
    length : (N_lit,) array
        :math:`L`, m.
    start_ns, end_ns : (N_lit,) arrays
        Emission times :math:`t_0`, :math:`t_1` at the ends of the elements, ns.
    speed_m_per_ns : float
        Group speed :math:`v_g`, m/ns.
    origin_ns : float
        Time origin of the OM, ns.

    Returns
    -------
    (N_lit,) array
        ns, relative to the origin.

    Example
    -------
    The geometry of :func:`cone_roots`: emitted at
    :math:`0.2\cdot 50 = 10` ns, then 5 m at 0.25 m/ns:

    >>> roots = cone_roots(offset=np.array([[4.0, 0.0, 5.0]]), u=np.array([[0.0, 0.0, 1.0]]),
    ...                    cos_theta_c=np.array([0.6]), sin_theta_c=np.array([0.8]), length=np.array([10.0]))
    >>> arrival_times(roots, length=np.array([10.0]), start_ns=np.array([0.0]), end_ns=np.array([50.0]),
    ...               speed_m_per_ns=0.25, origin_ns=0.0).round(9)
    array([30.])
    """
    fraction = roots.a_star / length
    return (start_ns
            + fraction * (end_ns - start_ns)
            + roots.d_star / speed_m_per_ns - origin_ns)


# ---------------------------------------------------------------------------
# Input checks and bins
# ---------------------------------------------------------------------------

def _check_receivers(receivers: ArrayLike, look_directions: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Centres (M, 3) and unit axes (M, 3) of the OMs as float arrays, or ValueError."""
    receivers = np.ascontiguousarray(receivers, dtype=float)
    looks = np.ascontiguousarray(look_directions, dtype=float)
    if receivers.ndim != 2 or receivers.shape[1] != 3 or not len(receivers):
        raise ValueError("receivers must be a nonempty (n, 3) array")
    if looks.shape != receivers.shape:
        raise ValueError("look_directions must match receivers")
    if not np.allclose(np.linalg.norm(looks, axis=1), 1.0, rtol=0, atol=UNIT_VECTOR_TOLERANCE):
        raise ValueError("look_directions must be unit vectors")
    return receivers, looks


def _element_arrays(elements, cone_cosine: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``start_m``, ``direction``, ``length_m``, ``photons`` of the elements as float arrays of one length."""
    start = np.ascontiguousarray(elements.start_m, dtype=float)
    direction = np.ascontiguousarray(elements.direction, dtype=float)
    length = np.ascontiguousarray(elements.length_m, dtype=float)
    photons = np.ascontiguousarray(elements.photons, dtype=float)
    if not (len(start) == len(direction) == len(length) == len(photons)
            == len(cone_cosine)):
        raise ValueError("elements arrays and cone_cosine must share one length")
    return start, direction, length, photons


def _check_time_window(time_origin_ns: ArrayLike, relative_edges_ns: ArrayLike,
                       receivers: int) -> tuple[np.ndarray, np.ndarray]:
    """One finite origin per OM and finite, strictly increasing edges, as float arrays, or ValueError."""
    origins = np.ascontiguousarray(time_origin_ns, dtype=float)
    edges = np.ascontiguousarray(relative_edges_ns, dtype=float)
    if origins.shape != (receivers,) or not np.isfinite(origins).all():
        raise ValueError("time_origin_ns must contain one finite value per receiver")
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0)):
        raise ValueError("relative_edges_ns must be finite and strictly increasing")
    return origins, edges


def _add_to_bins(bins: np.ndarray, edges: np.ndarray, arrival: np.ndarray, weight: np.ndarray) -> None:
    """Add each weight to the bin ``edges[k] <= arrival < edges[k + 1]``; arrivals outside the edges are skipped."""
    bin_index = np.searchsorted(edges, arrival, side="right") - 1
    inside = (bin_index >= 0) & (bin_index < len(edges) - 1)
    np.add.at(bins, bin_index[inside], weight[inside])
