r"""Unscattered Cherenkov light of straight elements at optical modules: the compiled kernels.

Why
---
The light of scattering order 0 of a straight radiating element has a closed
form (:mod:`lighthit.ballistic`): an optical module (OM) is reached from at
most one point of the element, the root of its Cherenkov cone. A route
evaluates this form for every pair of element and OM, millions of pairs per
event, so the sum over the elements is compiled here as one loop per OM with
no arrays of the size of the element list. Three kernels share the formulas:
the charge of a point receiver, the charge with its arrival-time bins, and
the charge of an OM with an angular acceptance, evaluated at the direction in
which each photon arrives. :mod:`lighthit.ballistic` is the plain numpy
reference of the third; ``tests/test_ballistic_fast.py`` and
``tests/test_directional_numba.py`` compare the kernels with the numpy
formulas.

Notation
--------
=====================  ==============================  ==========================================
symbol                 code                            meaning
=====================  ==============================  ==========================================
:math:`\mathbf r`      ``dx``, ``dy``, ``dz``          OM relative to the start of the element, m
:math:`\hat u`         ``direction``                   unit direction of the element
:math:`L`              ``length``                      its length, m
:math:`N`              ``photons``                     photons it emits
:math:`t_0,\ t_1`      ``start_ns``, ``end_ns``        emission times at its two ends, ns
:math:`\theta_C`       ``cone_cosine``, ``sine``       Cherenkov angle
:math:`a`              ``along``                       :math:`\mathbf r\cdot\hat u`, m
:math:`b`              ``impact``                      distance of the OM from the line of the
                                                       element, m
:math:`a^*`            ``root``                        cone root along the element, m
:math:`d`              ``distance``                    flight from the root to the OM, m
:math:`\hat s`         ``sx``, ``sy``, ``sz``          direction of travel of the photon
:math:`\hat n`         ``looks``                       axis of the OM (unit)
:math:`\mu_t`          ``extinction_per_m``            extinction, 1/m
:math:`v_g`            ``speed_m_per_ns``              group speed, m/ns
:math:`\alpha_l`       ``alpha``                       Legendre coefficients of the acceptance
:math:`t_{origin}`     ``origins``                     time origin of each OM, ns
=====================  ==============================  ==========================================

Method
------
For every OM, a sum over the elements:

1. **Cone root** (:func:`cone_point`):
   :math:`a^* = a - b\cos\theta_C/\sin\theta_C`, :math:`d = b/\sin\theta_C`.
   The element lights the OM when :math:`0 \le a^* < L`.

2. **Fluence** (:func:`cone_fluence`). The :math:`N/L` photons per metre of
   the element cross a cylinder of radius :math:`b` about its axis, of area
   :math:`2\pi b` per metre, at the angle :math:`\theta_C` to the axis: the
   area normal to the rays is :math:`2\pi b\sin\theta_C` per metre. With the
   attenuation over the flight,

   .. math::
       \Phi = \frac NL\,\frac{e^{-\mu_t d}}{2\pi b\,\sin\theta_C}
       \quad [\text{photons/m}^2] .

3. **Acceptance** (directional kernel; :func:`acceptance`): the photon
   travels along :math:`\hat s = (\mathbf r - a^*\hat u)/d`, and the charge is
   :math:`\Phi\,A(\hat s\cdot\hat n)` with
   :math:`A(x) = \sum_l \alpha_l (2l + 1) P_l(x)/(4\pi)`.

4. **Arrival time** (:func:`arrival_time`): the emission time is linear along
   the element and the light flies with the group speed,

   .. math::
       t = t_0 + \frac{a^*}{L}\,(t_1 - t_0) + \frac{d}{v_g} - t_{origin} .

   The charge goes to the bin :math:`e_k \le t < e_{k+1}` (:func:`bin_index`).
   Light outside the window stays in the total charge and enters no bin.

Limits. :math:`\sin\theta_C = 0` (no cone): the root is at :math:`-\infty`
and the element lights nothing. :math:`b \to 0` (the OM on the line of the
element): the fluence diverges as :math:`1/b`; :math:`b` is bounded from
below by :math:`10^{-150}` m, which keeps the numbers finite and has no
physical meaning. :math:`b` is the length of :math:`\mathbf r - a\hat u`;
:math:`\sqrt{|\mathbf r|^2 - a^2}` would cancel and lose :math:`b` below
:math:`\sqrt{\epsilon}\,|\mathbf r| \approx 10^{-8}|\mathbf r|`
(:mod:`lighthit.ballistic`, limits). An element of zero length fails the test of step 1.

The module needs numba. The order-0 route that sums these kernels over the
wavelengths is described in ``docs/prompt.md`` (:mod:`lighthit.prompt_order0`).
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

try:
    from numba import njit, prange
except ImportError as exc:  # pragma: no cover - exercised only without numba
    raise ImportError(
        "ballistic_fast needs numba (pip install 'lighthit[accelerate]'); "
        "the uncompiled formula is the reference of tests/test_ballistic_fast.py"
    ) from exc

__all__ = ["vectorised_ballistic_fast", "vectorised_ballistic_bins_fast",
           "ballistic_directional_fast"]

#: Lower bound of :math:`b^2` (m^2) and of :math:`L` (m): the smallest values
#: that keep the divisions finite. No physical scale; see the limits in the
#: module docstring.
TINY = 1e-300

#: Largest deviation of :math:`|\hat n|` from 1 accepted for a look direction.
UNIT_VECTOR_TOLERANCE = 1e-9


class ElementArrays(NamedTuple):
    r"""The fields of the elements that the kernels read, as contiguous float64 arrays of one length.

    Attributes
    ----------
    start : (N, 3) array
        Start of each element, m.
    direction : (N, 3) array
        Unit direction :math:`\hat u`.
    length : (N,) array
        :math:`L`, m.
    photons : (N,) array
        :math:`N`.
    cone_cosine, sine : (N,) arrays
        :math:`\cos\theta_C` and :math:`\sin\theta_C = \sqrt{\max(1 - \cos^2\theta_C, 0)}`.
    """
    start: np.ndarray
    direction: np.ndarray
    length: np.ndarray
    photons: np.ndarray
    cone_cosine: np.ndarray
    sine: np.ndarray


class BallisticResponse(NamedTuple):
    """Order-0 response of directional OMs (:func:`ballistic_directional_fast`); unpacks as ``charge, bins``.

    Attributes
    ----------
    charge : (M,) array
        Charge of each OM: photons/m^2 times the unit of the acceptance.
    bins : (M, K) array or None
        The same charge by arrival-time bin; ``None`` without a time window.
    """
    charge: np.ndarray
    bins: np.ndarray | None


# ---------------------------------------------------------------------------
# The formulas, inlined into the kernels
# ---------------------------------------------------------------------------
# ``inline="always"``: each kernel keeps its own compiled loop. With
# ``cone_point`` inlined the kernels give the same bytes as with its lines
# written out in each, in the same time (charge, bins, directional: 3.38,
# 3.64, 3.63 and 3.34, 3.51, 3.54 ms against 3.35, 3.60, 3.61 and 3.34, 3.61,
# 3.51 ms, two alternating pairs, 2026-12-13,
# ``NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/time_ballistic_fast.py``).

@njit(cache=True, nogil=True, inline="always")
def cone_point(dx: float, dy: float, dz: float, direction: np.ndarray, cone_cosine: float,
               sine: float) -> tuple[float, float, float]:
    r"""Where an element's cone reaches a receiver: root :math:`a^*`, impact :math:`b`, distance :math:`d` (step 1).

    With :math:`\mathbf r` the receiver relative to the element start,
    :math:`a = \mathbf r\cdot\hat u`, :math:`b = |\mathbf r - a\hat u|`
    (at least :math:`10^{-150}`, so that :math:`b > 0`; the length of the
    perpendicular vector does not cancel as :math:`\sqrt{|\mathbf r|^2 - a^2}` does),

    .. math::
        a^* = a - b\,\frac{\cos\theta_C}{\sin\theta_C}, \qquad
        d = \frac{b}{\sin\theta_C} .

    The receiver seen from the root is at the angle :math:`\theta_C` to the
    axis: :math:`b/(a - a^*) = \tan\theta_C`.

    Parameters
    ----------
    dx, dy, dz : float
        :math:`\mathbf r`, m.
    direction : (3,) array
        :math:`\hat u`, unit.
    cone_cosine, sine : float
        :math:`\cos\theta_C`, :math:`\sin\theta_C > 0`.

    Returns
    -------
    tuple of float
        :math:`a^*` (m, along the element from its start), :math:`b` (m),
        :math:`d` (m).

    Example
    -------
    A receiver 1 m beside the start of an element along z, cone at 45 degrees:

    >>> root, impact, distance = cone_point(dx=1.0, dy=0.0, dz=0.0, direction=np.array([0.0, 0.0, 1.0]),
    ...                                     cone_cosine=np.sqrt(0.5), sine=np.sqrt(0.5))
    >>> round(root, 12), impact, round(distance, 12)
    (-1.0, 1.0, 1.414213562373)
    """
    along = dx * direction[0] + dy * direction[1] + dz * direction[2]
    across_x = dx - along * direction[0]
    across_y = dy - along * direction[1]
    across_z = dz - along * direction[2]
    impact2 = across_x * across_x + across_y * across_y + across_z * across_z
    if impact2 < TINY:
        impact2 = TINY
    impact = np.sqrt(impact2)
    return along - impact * cone_cosine / sine, impact, impact / sine


@njit(cache=True, nogil=True, inline="always")
def cone_fluence(photons: float, length: float, impact: float, distance: float, sine: float,
                 extinction_per_m: float) -> float:
    r"""Fluence of an element at a receiver its cone reaches (step 2).

    .. math::
        \Phi = \frac NL\,\frac{e^{-\mu_t d}}{2\pi b\,\sin\theta_C} .

    Parameters
    ----------
    photons : float
        :math:`N`.
    length : float
        :math:`L`, m; bounded from below by :data:`TINY`.
    impact, distance : float
        :math:`b` and :math:`d`, m.
    sine : float
        :math:`\sin\theta_C`.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.

    Returns
    -------
    float
        Photons/m^2.

    Example
    -------
    1000 photons from 10 m, a receiver at :math:`b = 4` m with
    :math:`\sin\theta_C = 0.8`, no extinction:
    :math:`100/(2\pi\cdot 4\cdot 0.8) = 4.973592`.

    >>> round(cone_fluence(1000.0, 10.0, 4.0, 5.0, 0.8, 0.0), 6)
    4.973592
    """
    two_pi = 2.0 * np.pi
    safe_length = length if length > TINY else TINY
    return (photons / safe_length
            * np.exp(-extinction_per_m * distance)
            / (two_pi * impact * sine))


@njit(cache=True, nogil=True, inline="always")
def arrival_time(root: float, length: float, distance: float, start_ns: float, end_ns: float,
                 speed_m_per_ns: float, origin_ns: float) -> float:
    r"""Arrival time of the light of an element at a receiver (step 4).

    .. math::
        t = t_0 + \frac{a^*}{L}\,(t_1 - t_0) + \frac{d}{v_g} - t_{origin} .

    Parameters
    ----------
    root : float
        :math:`a^*`, m.
    length : float
        :math:`L`, m; bounded from below by :data:`TINY`.
    distance : float
        :math:`d`, m.
    start_ns, end_ns : float
        Emission times :math:`t_0`, :math:`t_1` at the ends of the element, ns.
    speed_m_per_ns : float
        Group speed :math:`v_g`, m/ns.
    origin_ns : float
        Time origin of the receiver, ns.

    Returns
    -------
    float
        ns, relative to the origin.

    Example
    -------
    Emitted at a fifth of an element that is crossed in 50 ns, then 5 m at
    0.25 m/ns: :math:`10 + 20 = 30` ns.

    >>> arrival_time(2.0, 10.0, 5.0, 0.0, 50.0, 0.25, 0.0)
    30.0
    """
    safe_length = length if length > TINY else TINY
    fraction = root / safe_length
    return (start_ns + fraction * (end_ns - start_ns)
            + distance / speed_m_per_ns - origin_ns)


@njit(cache=True, nogil=True, inline="always")
def bin_index(edges: np.ndarray, arrival: float) -> int:
    """``searchsorted(edges, arrival, side="right") - 1``, without a temporary array.

    Parameters
    ----------
    edges : (B + 1,) array
        Increasing bin edges, ns.
    arrival : float
        Arrival time, ns.

    Returns
    -------
    int
        The bin of ``arrival``; -1 before the first edge, ``B`` from the last.

    Example
    -------
    >>> bin_index(np.array([0.0, 1.0, 2.0]), 1.0), bin_index(np.array([0.0, 1.0, 2.0]), -0.5)
    (1, -1)
    """
    left = 0
    right = len(edges)
    while left < right:
        middle = (left + right) // 2
        if arrival < edges[middle]:
            right = middle
        else:
            left = middle + 1
    return left - 1


@njit(cache=True, nogil=True, inline="always")
def acceptance(alpha: np.ndarray, x: float) -> float:
    r"""Angular acceptance of an OM from its Legendre coefficients (step 3).

    .. math::
        A(x) = \sum_l \alpha_l\,\frac{2l + 1}{4\pi}\,P_l(x),

    with :math:`P_l` from the recurrence
    :math:`l\,P_l = (2l - 1)\,x\,P_{l-1} - (l - 1)\,P_{l-2}`. The same
    function as :func:`lighthit.ballistic.acceptance_from_coefficients`.

    Parameters
    ----------
    alpha : (L,) array
        Coefficients :math:`\alpha_l`.
    x : float
        :math:`\hat s\cdot\hat n`: cosine between the direction of travel of
        the photon and the axis of the OM.

    Returns
    -------
    float

    Example
    -------
    :math:`\alpha = (4\pi, 4\pi/3)` is :math:`A = 1 + x`:

    >>> round(acceptance(np.array([4 * np.pi, 4 * np.pi / 3]), 0.5), 12)
    1.5
    """
    total = alpha[0] / (4.0 * np.pi)
    if len(alpha) == 1:
        return total
    previous = 1.0
    current = x
    total += alpha[1] * 3.0 * current / (4.0 * np.pi)
    for ell in range(2, len(alpha)):
        value = ((2 * ell - 1) * x * current - (ell - 1) * previous) / ell
        previous = current
        current = value
        total += alpha[ell] * (2 * ell + 1) * value / (4.0 * np.pi)
    return total


# ---------------------------------------------------------------------------
# The kernels: one compiled loop over the elements per receiver
# ---------------------------------------------------------------------------

@njit(parallel=True, cache=True, fastmath=False)
def _ballistic_kernel(receivers, start, direction, length, photons,
                       cone_cosine, sine, extinction_per_m):
    """Fluence of all elements summed at every receiver (steps 1 and 2); arguments as in the module notation."""
    n_receivers = receivers.shape[0]
    n_elements = start.shape[0]
    total = np.zeros(n_receivers, dtype=np.float64)
    for r in prange(n_receivers):
        charge = 0.0
        for i in range(n_elements):
            dx = receivers[r, 0] - start[i, 0]
            dy = receivers[r, 1] - start[i, 1]
            dz = receivers[r, 2] - start[i, 2]
            # 1. cone root; the element lights the receiver when 0 <= a* < L
            root, impact, distance = cone_point(dx=dx, dy=dy, dz=dz, direction=direction[i],
                                                cone_cosine=cone_cosine[i], sine=sine[i])
            if root < 0.0 or root >= length[i]:
                continue
            # 2. fluence
            charge += cone_fluence(photons[i], length[i], impact, distance, sine[i], extinction_per_m)
        total[r] = charge
    return total


@njit(parallel=True, cache=True, fastmath=False)
def _ballistic_bins_kernel(receivers, start, direction, length, photons,
                           cone_cosine, sine, start_ns, end_ns,
                           extinction_per_m, speed_m_per_ns, origins, edges):
    """Fluence of all elements at every receiver, total and by arrival-time bin (steps 1, 2 and 4)."""
    n_receivers = receivers.shape[0]
    n_elements = start.shape[0]
    n_bins = len(edges) - 1
    total = np.zeros(n_receivers, dtype=np.float64)
    bins = np.zeros((n_receivers, n_bins), dtype=np.float64)
    for r in prange(n_receivers):
        charge = 0.0
        for i in range(n_elements):
            dx = receivers[r, 0] - start[i, 0]
            dy = receivers[r, 1] - start[i, 1]
            dz = receivers[r, 2] - start[i, 2]
            # 1. cone root; the element lights the receiver when 0 <= a* < L
            root, impact, distance = cone_point(dx=dx, dy=dy, dz=dz, direction=direction[i],
                                                cone_cosine=cone_cosine[i], sine=sine[i])
            if root < 0.0 or root >= length[i]:
                continue
            # 2. fluence
            weight = cone_fluence(photons[i], length[i], impact, distance, sine[i], extinction_per_m)
            charge += weight
            # 4. arrival time and its bin
            arrival = arrival_time(root, length[i], distance, start_ns[i], end_ns[i],
                                   speed_m_per_ns, origins[r])
            index = bin_index(edges, arrival)
            if 0 <= index < n_bins:
                bins[r, index] += weight
        total[r] = charge
    return total, bins


@njit(parallel=True, cache=True, fastmath=False)
def _ballistic_directional_kernel(receivers, looks, start, direction, length,
                                  photons, cone_cosine, sine, extinction_per_m,
                                  alpha, speed_m_per_ns, start_ns, end_ns,
                                  origins, edges, want_bins):
    """Charge of directional OMs, total and by arrival-time bin (steps 1 to 4).

    The acceptance is taken at the direction in which the photon of each
    element arrives. With ``want_bins`` false the time arguments are not read
    and ``bins`` has one unused column.
    """
    n_receivers = receivers.shape[0]
    n_elements = start.shape[0]
    n_bins = len(edges) - 1
    total = np.zeros(n_receivers, dtype=np.float64)
    bins = np.zeros((n_receivers, n_bins if want_bins else 1), dtype=np.float64)
    for r in prange(n_receivers):
        nx = looks[r, 0]
        ny = looks[r, 1]
        nz = looks[r, 2]
        charge = 0.0
        for i in range(n_elements):
            dx = receivers[r, 0] - start[i, 0]
            dy = receivers[r, 1] - start[i, 1]
            dz = receivers[r, 2] - start[i, 2]
            # 1. cone root; the element lights the receiver when 0 <= a* < L
            root, impact, distance = cone_point(dx=dx, dy=dy, dz=dz, direction=direction[i],
                                                cone_cosine=cone_cosine[i], sine=sine[i])
            if root < 0.0 or root >= length[i]:
                continue
            # 3. direction of travel of the photon, s = (r - a* u)/d, and its cosine to the OM axis
            sx = (dx - root * direction[i, 0]) / distance
            sy = (dy - root * direction[i, 1]) / distance
            sz = (dz - root * direction[i, 2]) / distance
            cosine = sx * nx + sy * ny + sz * nz
            if cosine > 1.0:
                cosine = 1.0
            elif cosine < -1.0:
                cosine = -1.0
            # 2, 3. fluence times acceptance
            weight = (cone_fluence(photons[i], length[i], impact, distance, sine[i], extinction_per_m)
                      * acceptance(alpha, cosine))
            charge += weight
            # 4. arrival time and its bin
            if want_bins:
                arrival = arrival_time(root, length[i], distance, start_ns[i], end_ns[i],
                                       speed_m_per_ns, origins[r])
                index = bin_index(edges, arrival)
                if 0 <= index < n_bins:
                    bins[r, index] += weight
        total[r] = charge
    return total, bins


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def _element_arrays(elements, cone_cosine: ArrayLike) -> ElementArrays:
    """The element fields and the cone as float64 arrays of one length, or ValueError."""
    cone_cosine = np.ascontiguousarray(cone_cosine, dtype=np.float64)
    sine = np.sqrt(np.maximum(1.0 - cone_cosine ** 2, 0.0))
    start = np.ascontiguousarray(elements.start_m, dtype=np.float64)
    direction = np.ascontiguousarray(elements.direction, dtype=np.float64)
    length = np.ascontiguousarray(elements.length_m, dtype=np.float64)
    photons = np.ascontiguousarray(elements.photons, dtype=np.float64)
    if not (len(start) == len(direction) == len(length) == len(photons)
            == len(cone_cosine)):
        raise ValueError("elements arrays and cone_cosine must share one length")
    return ElementArrays(start=start, direction=direction, length=length, photons=photons,
                         cone_cosine=cone_cosine, sine=sine)


def _emission_times(elements, n_elements: int) -> tuple[np.ndarray, np.ndarray]:
    """``start_ns`` and ``end_ns`` of the elements as float64 arrays of the length of the elements, or ValueError."""
    start_ns = np.ascontiguousarray(elements.start_ns, dtype=np.float64)
    end_ns = np.ascontiguousarray(elements.end_ns, dtype=np.float64)
    if len(start_ns) != n_elements or len(end_ns) != n_elements:
        raise ValueError("elements arrays and cone_cosine must share one length")
    return start_ns, end_ns


def _point_receivers(receivers: ArrayLike) -> np.ndarray:
    """Receiver centres as a float64 (M, 3) array, or ValueError."""
    receivers = np.ascontiguousarray(receivers, dtype=np.float64)
    if receivers.ndim != 2 or receivers.shape[1] != 3:
        raise ValueError("receivers must be (n, 3)")
    return receivers


def _directional_receivers(receivers: ArrayLike, look_directions: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    """Centres (M, 3), M > 0, and unit axes (M, 3) of the OMs as float64 arrays, or ValueError."""
    receivers = np.ascontiguousarray(receivers, dtype=np.float64)
    looks = np.ascontiguousarray(look_directions, dtype=np.float64)
    if receivers.ndim != 2 or receivers.shape[1] != 3 or not len(receivers):
        raise ValueError("receivers must be a nonempty (n, 3) array")
    if looks.shape != receivers.shape:
        raise ValueError("look_directions must match receivers")
    if not np.allclose(np.linalg.norm(looks, axis=1), 1.0, rtol=0, atol=UNIT_VECTOR_TOLERANCE):
        raise ValueError("look_directions must be unit vectors")
    return receivers, looks


def _time_window(time_origin_ns: ArrayLike, relative_edges_ns: ArrayLike,
                 n_receivers: int) -> tuple[np.ndarray, np.ndarray]:
    """One finite origin per receiver and finite, strictly increasing edges, as float64 arrays, or ValueError."""
    origins = np.ascontiguousarray(time_origin_ns, dtype=np.float64)
    edges = np.ascontiguousarray(relative_edges_ns, dtype=np.float64)
    if origins.shape != (n_receivers,) or not np.isfinite(origins).all():
        raise ValueError("time_origin_ns must contain one finite value per receiver")
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0)):
        raise ValueError("relative_edges_ns must be finite and strictly increasing")
    return origins, edges


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------

def vectorised_ballistic_fast(elements, receivers: ArrayLike, medium, cone_cosine: ArrayLike) -> np.ndarray:
    r"""Order-0 fluence of all elements summed at each receiver.

    .. math::
        \Phi = \sum_{\text{elements}} \frac NL\,\frac{e^{-\mu_t d}}{2\pi b\,\sin\theta_C},

    over the elements with :math:`0 \le a^* < L` (method, steps 1 and 2).

    Parameters
    ----------
    elements : lighthit.g4_source.LightElements
        Read: ``start_m`` (N, 3), ``direction`` (N, 3), ``length_m`` (N,),
        ``photons`` (N,).
    receivers : (M, 3) array
        Receiver positions, m.
    medium : lighthit.medium.Medium
        Read: ``extinction_per_m`` (:math:`\mu_t`).
    cone_cosine : (N,) array
        :math:`\cos\theta_C` of each element.

    Returns
    -------
    (M,) array
        Photons/m^2.

    Example
    -------
    One element of 10 m along :math:`z` with 1000 photons and
    :math:`\cos\theta_C = 0.6`; a receiver at :math:`b = 4` m,
    :math:`z = 5` m: :math:`a^* = 5 - 4\cdot 0.6/0.8 = 2` m,
    :math:`d = 4/0.8 = 5` m, and with :math:`\mu_t = 0.04`/m
    :math:`\Phi = 100\,e^{-0.2}/(2\pi\cdot 4\cdot 0.8) = 4.072033`.

    >>> from lighthit.g4_source import LightElements
    >>> from lighthit.medium import Medium
    >>> one, index = np.ones(1), np.arange(1)
    >>> elements = LightElements(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), 10.0 * one, 1000.0 * one,
    ...                          0.6 * one, 0.0 * one, 50.0 * one, index, index, None, {})
    >>> medium = Medium(absorption_per_m=0.02, scattering_per_m=0.02, g=0.9, group_index=1.5)
    >>> vectorised_ballistic_fast(elements, np.array([[4.0, 0.0, 5.0]]), medium, elements.cone_cosine).round(6)
    array([4.072033])
    """
    receivers = _point_receivers(receivers)
    arrays = _element_arrays(elements, cone_cosine)
    return _ballistic_kernel(
        receivers=receivers, start=arrays.start, direction=arrays.direction, length=arrays.length,
        photons=arrays.photons, cone_cosine=arrays.cone_cosine, sine=arrays.sine,
        extinction_per_m=float(medium.extinction_per_m))


def vectorised_ballistic_bins_fast(elements, receivers: ArrayLike, medium, cone_cosine: ArrayLike,
                                   time_origin_ns: ArrayLike,
                                   relative_edges_ns: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    r"""Order-0 fluence of all elements at each receiver, total and by arrival-time bin.

    The fluence of :func:`vectorised_ballistic_fast`, with the arrival time
    of the light of each element (method, step 4)

    .. math::
        t = t_0 + \frac{a^*}{L}\,(t_1 - t_0) + \frac{d}{v_g} - t_{origin} :

    the emission time interpolated linearly along the element plus the flight
    at the group speed. Values outside the requested window remain in the
    returned integrated charge and are not folded into an edge bin.

    Parameters
    ----------
    elements : lighthit.g4_source.LightElements
        Read: ``start_m``, ``direction`` (N, 3); ``length_m``, ``photons``,
        ``start_ns``, ``end_ns`` (N,).
    receivers : (M, 3) array
        Receiver positions, m.
    medium : lighthit.medium.Medium
        Read: ``extinction_per_m`` and ``speed_m_per_ns`` (group speed).
    cone_cosine : (N,) array
        :math:`\cos\theta_C` of each element.
    time_origin_ns : (M,) array
        Time origin of each receiver, ns.
    relative_edges_ns : (K + 1,) array
        Increasing bin edges relative to the origin, ns.

    Returns
    -------
    total : (M,) array
        Photons/m^2.
    bins : (M, K) array
        Photons/m^2 in each bin.

    Example
    -------
    The element and receiver of :func:`vectorised_ballistic_fast`. The photon
    leaves at :math:`0.2\cdot 50 = 10` ns and flies
    :math:`5/(0.2998/1.5) = 25.02` ns: it arrives in the bin 30-40 ns.

    >>> from lighthit.g4_source import LightElements
    >>> from lighthit.medium import Medium
    >>> one, index = np.ones(1), np.arange(1)
    >>> elements = LightElements(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), 10.0 * one, 1000.0 * one,
    ...                          0.6 * one, 0.0 * one, 50.0 * one, index, index, None, {})
    >>> medium = Medium(absorption_per_m=0.02, scattering_per_m=0.02, g=0.9, group_index=1.5)
    >>> total, bins = vectorised_ballistic_bins_fast(
    ...     elements, np.array([[4.0, 0.0, 5.0]]), medium, elements.cone_cosine,
    ...     np.zeros(1), np.array([0.0, 10.0, 20.0, 30.0, 40.0]))
    >>> total.round(6), bins.round(6)
    (array([4.072033]), array([[0.      , 0.      , 0.      , 4.072033]]))
    """
    receivers = _point_receivers(receivers)
    origins, edges = _time_window(time_origin_ns, relative_edges_ns, len(receivers))
    arrays = _element_arrays(elements, cone_cosine)
    start_ns, end_ns = _emission_times(elements, len(arrays.start))
    return _ballistic_bins_kernel(
        receivers=receivers, start=arrays.start, direction=arrays.direction, length=arrays.length,
        photons=arrays.photons, cone_cosine=arrays.cone_cosine, sine=arrays.sine,
        start_ns=start_ns, end_ns=end_ns, extinction_per_m=float(medium.extinction_per_m),
        speed_m_per_ns=float(medium.speed_m_per_ns), origins=origins, edges=edges)


def ballistic_directional_fast(elements, receivers: ArrayLike, look_directions: ArrayLike, medium,
                               cone_cosine: ArrayLike, alpha: ArrayLike, *,
                               time_origin_ns: ArrayLike | None = None,
                               relative_edges_ns: ArrayLike | None = None) -> BallisticResponse:
    r"""Order-0 charge of straight elements at directional OMs, and optionally its arrival-time bins.

    .. math::
        Q = \sum_{\text{elements}} \frac NL\,
        \frac{e^{-\mu_t d}}{2\pi b\,\sin\theta_C}\,A(\hat s\cdot\hat n),

    the four steps of the module docstring. The compiled form of
    :func:`lighthit.ballistic.ballistic_directional`, with the same arguments
    and results.

    Parameters
    ----------
    elements : lighthit.g4_source.LightElements
        Read: ``start_m``, ``direction`` (N, 3); ``length_m``, ``photons``
        (N,) and, for the time bins, ``start_ns``, ``end_ns`` (N,).
    receivers : (M, 3) array
        Centres of the OMs, m; at least one.
    look_directions : (M, 3) array
        Unit axes :math:`\hat n` of the OMs.
    medium : lighthit.medium.Medium
        Read: ``extinction_per_m`` and ``speed_m_per_ns`` (group speed).
    cone_cosine : (N,) array
        :math:`\cos\theta_C` of each element.
    alpha : (L,) array
        Legendre coefficients of the acceptance (:func:`acceptance`).
    time_origin_ns : (M,) array, optional
        Time origin of each OM, ns.
    relative_edges_ns : (K + 1,) array, optional
        Increasing bin edges relative to the origin, ns.

    Returns
    -------
    BallisticResponse
        ``(charge, bins)``: ``charge`` (M,), photons/m^2 times the unit of
        :math:`A`; ``bins`` (M, K), or ``None`` unless both
        ``time_origin_ns`` and ``relative_edges_ns`` are given. Light outside
        the window stays in the charge.

    Example
    -------
    The element of :func:`vectorised_ballistic_fast` and an OM with
    :math:`A = 1 + x` (:math:`\alpha = (4\pi, 4\pi/3)`) that looks along
    :math:`z`. The photon travels along :math:`(0.8, 0, 0.6)`, so
    :math:`A = 1.6` and :math:`Q = 1.6\cdot 4.0720326 = 6.515252`.

    >>> from lighthit.g4_source import LightElements
    >>> from lighthit.medium import Medium
    >>> one, index = np.ones(1), np.arange(1)
    >>> elements = LightElements(np.zeros((1, 3)), np.array([[0.0, 0.0, 1.0]]), 10.0 * one, 1000.0 * one,
    ...                          0.6 * one, 0.0 * one, 50.0 * one, index, index, None, {})
    >>> medium = Medium(absorption_per_m=0.02, scattering_per_m=0.02, g=0.9, group_index=1.5)
    >>> response = ballistic_directional_fast(
    ...     elements, np.array([[4.0, 0.0, 5.0]]), np.array([[0.0, 0.0, 1.0]]), medium,
    ...     elements.cone_cosine, [4 * np.pi, 4 * np.pi / 3])
    >>> response.charge.round(6), response.bins
    (array([6.515252]), None)
    """
    receivers, looks = _directional_receivers(receivers, look_directions)
    arrays = _element_arrays(elements, cone_cosine)
    want_bins = time_origin_ns is not None and relative_edges_ns is not None
    if want_bins:
        origins, edges = _time_window(time_origin_ns, relative_edges_ns, len(receivers))
        start_ns = np.ascontiguousarray(elements.start_ns, dtype=np.float64)
        end_ns = np.ascontiguousarray(elements.end_ns, dtype=np.float64)
    else:
        # placeholders of the right types: the kernel does not read them
        origins = np.zeros(len(receivers))
        edges = np.array([0.0, 1.0])
        start_ns = np.zeros(len(arrays.start))
        end_ns = np.zeros(len(arrays.start))
    charge, bins = _ballistic_directional_kernel(
        receivers=receivers, looks=looks, start=arrays.start, direction=arrays.direction,
        length=arrays.length, photons=arrays.photons, cone_cosine=arrays.cone_cosine, sine=arrays.sine,
        extinction_per_m=float(medium.extinction_per_m), alpha=np.ascontiguousarray(alpha, np.float64),
        speed_m_per_ns=float(medium.speed_m_per_ns), start_ns=start_ns, end_ns=end_ns,
        origins=origins, edges=edges, want_bins=bool(want_bins))
    return BallisticResponse(charge, bins if want_bins else None)
