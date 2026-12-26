r"""Monte Carlo of photon paths: the fluence in probe cells, independent of the transport solution.

Why
---
The tables and kernels of the package come from the radiative transfer
equation (RTE), truncated in scattering degree, in spatial degree and in
wave number. This module checks them with a calculation that shares nothing
with it: photons are followed one by one through absorption and
Henyey-Greenstein scattering, and the length of their paths inside finite
cells (:class:`lighthit.validation.cells.AxisymmetricCell`) is recorded. The
walk is cut neither in path length nor in the number of collisions, and it
uses no quantity of the RTE solution.
:mod:`lighthit.validation.beam_rte` averages the RTE solution over the same
cells.

Notation
--------
The source is at the origin; ``axis`` is the direction of a beam and the axis
of the cells.

=======================  ============================  ==========================================
symbol                   code                          meaning
=======================  ============================  ==========================================
:math:`\mu_a,\ \mu_s`    ``absorption``,               absorption and scattering, 1/m
                         ``scattering``
:math:`g`                ``g``                         Henyey-Greenstein asymmetry
:math:`v`                ``speed``                     group speed, m/ns
:math:`\omega`           ``omega``                     frequency of :math:`\int dt\,e^{i\omega t}`, rad/ns
:math:`t_e`              ``emission_time``             emission time, ns
:math:`S`                ``path``                      path length before the current flight, m
:math:`s`                ``left``, ``right``           path length along the current flight, m
:math:`w`                ``weight``                    statistical weight of the photon
:math:`n`                ``order``                     number of scatterings so far
:math:`w_r`              ``roulette_weight``           weight below which the roulette is played
:math:`f`                ``isotropic_fraction``        fraction of scatterings proposed isotropic
:math:`V_c`              ``volumes``                   volume of cell :math:`c`, m^3
:math:`N`                ``photons``                   histories of a batch
=======================  ============================  ==========================================

Method
------
The fluence averaged over a cell is the path length inside the cell over its
volume. For the frequency :math:`\omega` each element :math:`ds` of the path
carries the phase of the time :math:`t = t_e + (S + s)/v` at which the photon
is there:

.. math::
    \bar\Phi_c(\omega) = \frac{1}{N V_c}\sum_{\text{histories}}\
    \sum_{\text{chords in } c} w \int_{s_l}^{s_r}
    e^{-\mu s}\,e^{i\omega\,(t_e + (S + s)/v)}\,ds .

One history (:func:`walk_batch`):

1. **Launch** (:func:`launch_direction`): along the axis for a beam, uniform
   in direction for an isotropic source.
2. **Flight** (:func:`flight_length`): a length from
   :math:`\mu_s e^{-\mu_s s}`. Absorption is treated in one of two ways,
   which estimate the same fluence. *Implicit*: the photon is never
   absorbed, its contribution is attenuated continuously, :math:`\mu = \mu_a`
   inside the flight and :math:`w \to w\,e^{-\mu_a s}` after it. *Analog*:
   one absorption length is drawn from :math:`\mu_a e^{-\mu_a S}` for the
   history, the walk ends there, and :math:`\mu = 0`.
3. **Chords** (:func:`chord_intervals`): the parts of the flight inside each
   cell, from the intersections of the ray with the two spheres and the two
   cones of the cell.
4. **Score** (:func:`score_chord`, :func:`score_time_bins`): the integral
   above (:func:`segment_integral`) into the column of the order
   :math:`\min(n, 2)` (orders 0, 1 and :math:`\ge 2`), for each frequency,
   and at :math:`\omega = 0` into the time bins that the chord overlaps. The
   whole flight is scored into one more receiver, the whole of space (unit:
   m), which checks the normalisation
   (:func:`lighthit.validation.beam_rte.global_spectra`).
5. **Roulette** (:func:`roulette`, implicit mode): a photon with
   :math:`w < w_r` survives with the probability :math:`w/w_r` and continues
   with :math:`w = w_r`. The mean weight is unchanged; the threshold changes
   only the variance and the cost.
6. **Scattering** (:func:`scattering_cosine`, :func:`turn`): the cosine from
   the Henyey-Greenstein distribution (:func:`hg_cosine`) and a uniform
   azimuth. With :math:`f > 0` the cosine is drawn from the mixture
   :math:`q(\mu) = (1 - f)\,p_{HG}(\mu) + f/2` and the weight is multiplied
   by :math:`p_{HG}/q`; this puts more photons into the backward directions
   without changing the mean.
7. **Moments** (:func:`add_history_moments`): the scores of a history are
   summed over all its flights before they are squared, so the second
   moments include the correlation between the visits of one photon.

The histories are grouped in independent batches (:func:`estimate_cells`);
the spread of the batch means gives the errors and keeps the correlations
between orders, cells, frequencies and time bins.

The experiment that uses this module: ``docs/pencil-validation.md``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from time import perf_counter
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

try:
    from .._jit import njit
except ImportError:  # The readable implementation remains usable without JIT.
    def njit(*args, **kwargs):
        return lambda function: function

from .._phase_function_numba import PhaseTable, phase_density, scattered_cosine
from .cells import AxisymmetricCell, cell_arrays

#: Columns of the scores: scattering orders 0, 1 and :math:`\ge 2`.
N_ORDERS = 3

#: Column of the second moments that holds the sum of the three orders.
TOTAL = 3

#: A quadratic :math:`a u^2 + 2 b u + c` whose :math:`|a|` is below this
#: fraction of its largest coefficient is solved as a linear equation, and
#: likewise a linear one with a negligible :math:`|b|` has no root.
DEGENERATE = 8*np.finfo(np.float64).eps

#: Size of the array of cuts of one flight in one cell. At most 8 are used:
#: the two ends inside the outer sphere, two roots of the inner sphere and
#: two roots of each of the two cones.
MAX_CUTS = 10

#: Size of the array of chords; at most 7 lie between 8 cuts.
MAX_CHORDS = 9

#: A direction with :math:`|s_z|` below this takes its first perpendicular
#: axis from :math:`\hat z\times\hat s`, any other from
#: :math:`\hat x\times\hat s` (:func:`turn`); any value strictly between 0
#: and 1 keeps the cross product away from zero (here at least 0.44).
NEAR_Z_AXIS = .9


class Chords(NamedTuple):
    """Parts of one flight inside one cell (:func:`chord_intervals`); unpacks as ``bounds, count``.

    Attributes
    ----------
    bounds : (MAX_CHORDS, 2) array
        Start and end of each chord, m along the flight; the first ``count``
        rows are set.
    count : int
        Number of chords.
    """
    bounds: np.ndarray
    count: int


class BatchSums(NamedTuple):
    """Sums over the histories of one batch (:func:`walk_batch`).

    Attributes
    ----------
    sums : (W, C + 1, 3) complex array
        Scores by frequency, receiver (the cells, then the whole of space)
        and order, m.
    second : (W, C + 1, 4, 2) array
        Sums of the squared real and imaginary parts of the score of each
        history, for the three orders and their total.
    histogram : (C, T, 3) array
        Path length at :math:`\\omega = 0` by cell, time bin and order, m.
    collisions, roulettes : int
        Number of scatterings and of roulettes played.
    """
    sums: np.ndarray
    second: np.ndarray
    histogram: np.ndarray
    collisions: int
    roulettes: int


# ---------------------------------------------------------------------------
# Step 3: the chords of a flight in a cell
# ---------------------------------------------------------------------------

@njit(cache=True)
def add_roots(cuts: np.ndarray, count: int, a: float, b: float, c: float,
              left: float, right: float) -> int:
    r"""Append the roots of :math:`a t^2 + 2 b t + c = 0` inside :math:`(l, r)` to ``cuts``.

    The equation is solved in the local variable :math:`u`,
    :math:`t = m + h u` with :math:`m = (l + r)/2`, :math:`h = (r - l)/2`:

    .. math::
        a_u u^2 + 2 b_u u + c_u = 0,\qquad
        a_u = a h^2,\quad b_u = h\,(a m + b),\quad c_u = (a m + 2b)\,m + c ,

    with the pair of roots that loses no digits,

    .. math::
        q = -b_u - \operatorname{sign}(b_u)\sqrt{b_u^2 - a_u c_u},\qquad
        u_1 = \frac{q}{a_u},\quad u_2 = \frac{c_u}{q} .

    Roots with :math:`-1 < u < 1` are kept. A tangent
    (:math:`b_u^2 = a_u c_u`) gives no root: it has zero path length. When
    :math:`|a_u|` is negligible (:data:`DEGENERATE`) the equation is linear,
    :math:`u = -c_u/(2 b_u)`.

    Parameters
    ----------
    cuts : array
        Receives the roots :math:`t` from the index ``count`` on.
    count : int
        Number of cuts already stored.
    a, b, c : float
        Coefficients.
    left, right : float
        Interval :math:`(l, r)`, m.

    Returns
    -------
    int
        New number of cuts.

    Example
    -------
    :math:`t^2 - 6t + 8 = 0` (roots 2 and 4) on :math:`(0, 3)`:

    >>> cuts = np.zeros(4)
    >>> add_roots(cuts, 0, 1.0, -3.0, 8.0, 0.0, 3.0), float(cuts[0])
    (1, 2.0)
    """
    middle = (left+right)/2
    half = (right-left)/2
    a_u = a*half*half
    b_u = half*(a*middle+b)
    c_u = (a*middle+2*b)*middle+c
    scale = max(abs(a_u), abs(b_u), abs(c_u))
    if scale == 0.:
        return count
    if abs(a_u) <= DEGENERATE*scale:
        # linear: 2 b_u u + c_u = 0
        if abs(b_u) > DEGENERATE*scale:
            u = -c_u/(2*b_u)
            if -1 < u < 1:
                cuts[count] = middle+half*u
                count += 1
        return count
    discriminant = b_u*b_u-a_u*c_u
    if discriminant <= 0.:  # A tangent has zero path length.
        return count
    q = -b_u-np.copysign(np.sqrt(discriminant), b_u)
    u = q/a_u
    if -1 < u < 1:
        cuts[count] = middle+half*u
        count += 1
    if q != 0.:
        u = c_u/q
        if -1 < u < 1:
            cuts[count] = middle+half*u
            count += 1
    return count


@njit(cache=True)
def chord_intervals(position: np.ndarray, direction: np.ndarray, axis: np.ndarray, flight: float,
                    cell: np.ndarray) -> Chords:
    r"""The parts of a flight that lie inside a cell (step 3).

    The flight is :math:`\vec p + t\,\hat d`, :math:`0 \le t \le` ``flight``.

    1. Outer sphere, :math:`|\vec p + t\hat d|^2 = r_{max}^2`:
       :math:`t^2 + 2(\vec p\cdot\hat d)\,t + |\vec p|^2 - r_{max}^2 = 0`.
       With the impact parameter
       :math:`b^2 = |\vec p - (\vec p\cdot\hat d)\hat d|^2` the flight is
       inside for
       :math:`-\vec p\cdot\hat d \mp \sqrt{r_{max}^2 - b^2}`, cut to the
       flight.
    2. Inner sphere: the roots of the same equation with :math:`r_{min}`.
    3. Cones :math:`\cos\theta = \mu_{min}` and :math:`\mu_{max}`. With
       :math:`z = \vec p\cdot\hat a`, :math:`d_z = \hat d\cdot\hat a`,
       squaring :math:`z + t d_z = \mu\,|\vec p + t\hat d|` gives

       .. math::
           (d_z^2 - \mu^2)\,t^2 + 2\,(z d_z - \mu^2\,\vec p\cdot\hat d)\,t
           + z^2 - \mu^2 |\vec p|^2 = 0 .

       Squaring also adds the opposite cone; the extra cuts do no harm
       because of step 4.
    4. The cuts are sorted, and an interval between two neighbours is a
       chord when its middle point lies inside the cell.

    Parameters
    ----------
    position : (3,) array
        Start :math:`\vec p` of the flight relative to the source, m.
    direction : (3,) array
        Unit direction :math:`\hat d`.
    axis : (3,) array
        Unit axis :math:`\hat a` of the cells.
    flight : float
        Length of the flight, m; may be infinite.
    cell : (4,) array
        ``r_min_m``, ``r_max_m``, ``mu_min``, ``mu_max``.

    Returns
    -------
    Chords
        ``(bounds, count)``.

    Example
    -------
    A flight from the source along the axis crosses the forward cap between
    1 m and 2 m from 1 m to 2 m:

    >>> z = np.array([0.0, 0.0, 1.0])
    >>> bounds, count = chord_intervals(np.zeros(3), z, z, np.inf, np.array([1.0, 2.0, 0.5, 1.0]))
    >>> count, bounds[0]
    (1, array([1., 2.]))
    """
    r_min, r_max, mu_min, mu_max = cell[0], cell[1], cell[2], cell[3]
    bounds = np.empty((MAX_CHORDS, 2))

    # 1. the part of the flight inside the outer sphere
    dot = np.dot(position, direction)
    perpendicular = position-dot*direction
    impact_squared = np.dot(perpendicular, perpendicular)
    discriminant = r_max*r_max-impact_squared
    if discriminant <= 0.:
        return Chords(bounds, 0)
    root = np.sqrt(discriminant)
    left = max(0., -dot-root)
    right = min(flight, -dot+root)
    if right <= left:
        return Chords(bounds, 0)
    cuts = np.empty(MAX_CUTS)
    cuts[0] = left
    cuts[1] = right

    # 2. cuts at the inner sphere
    square = np.dot(position, position)
    count = add_roots(cuts, 2, 1., dot, square-r_min*r_min, left, right)

    # 3. cuts at the two cones
    z = np.dot(position, axis)
    dz = np.dot(direction, axis)
    for mu in (mu_min, mu_max):
        # Squaring also adds the opposite cone. Extra cuts are harmless:
        # the actual signed cosine is checked at every interval midpoint.
        count = add_roots(cuts, count, dz*dz-mu*mu, z*dz-mu*mu*dot,
                          z*z-mu*mu*square, left, right)

    # 4. the intervals whose middle lies in the cell
    ordered = np.sort(cuts[:count])
    used = 0
    for j in range(count-1):
        a = ordered[j]
        b = ordered[j+1]
        if b <= a:
            continue
        point = position+(a+b)/2*direction
        radius = np.sqrt(np.dot(point, point))
        cosine = max(-1., min(1., np.dot(point, axis)/radius))
        if r_min <= radius <= r_max and mu_min <= cosine <= mu_max:
            bounds[used, 0] = a
            bounds[used, 1] = b
            used += 1
    return Chords(bounds, used)


# ---------------------------------------------------------------------------
# Steps 1, 2, 5, 6: the walk
# ---------------------------------------------------------------------------

@njit(cache=True)
def hg_cosine(uniform: float, g: float) -> float:
    r"""Scattering cosine from a uniform number, Henyey-Greenstein distribution, valid at :math:`g = 0`.

    The usual inverse of the cumulative distribution,
    :math:`\mu = \frac{1}{2g}\big[1 + g^2 - \big(\frac{1 - g^2}{1 - g + 2g\xi}\big)^2\big]`,
    divides by :math:`g`. With :math:`u = 2\xi - 1`,
    :math:`1 - g + 2g\xi = 1 + gu`, and the numerator
    :math:`(1 + g^2)(1 + gu)^2 - (1 - g^2)^2
    = 2g\,u\,(1 + g^2) + g^2\,(3 + u^2 + g^2(u^2 - 1))` has the factor
    :math:`2g`:

    .. math::
        \mu = \frac{u\,(1 + g^2) + \tfrac g2\,\big(3 + u^2 + g^2 (u^2 - 1)\big)}{(1 + g u)^2} .

    Limit :math:`g \to 0`: :math:`\mu = u`, isotropic.

    Parameters
    ----------
    uniform : float
        :math:`\xi` in :math:`[0, 1]`.
    g : float
        Mean cosine, :math:`-1 < g < 1`.

    Returns
    -------
    float
        :math:`\mu` in :math:`[-1, 1]`.

    Example
    -------
    The median for :math:`g = 0.9`: :math:`u = 0`,
    :math:`\mu = 0.45\,(3 - 0.81) = 0.9855`.

    >>> round(hg_cosine(0.5, 0.9), 12), hg_cosine(0.25, 0.0)
    (0.9855, -0.5)
    """
    u = 2*uniform-1
    value = (u*(1+g*g)+.5*g*(3+u*u+g*g*(u*u-1)))/(1+g*u)**2
    return max(-1., min(1., value))


@njit(cache=True)
def turn(direction: np.ndarray, cosine: float, phi: float) -> np.ndarray:
    r"""A unit vector at the angle :math:`\theta` to ``direction``, with the azimuth :math:`\varphi` about it.

    .. math::
        \hat d' = \cos\theta\,\hat d
        + \sin\theta\,(\cos\varphi\,\hat e_1 + \sin\varphi\,\hat e_2),
        \qquad \hat e_2 = \hat d\times\hat e_1 ,

    with :math:`\hat e_1 \propto \hat z\times\hat d = (-d_y, d_x, 0)`, or
    :math:`\hat x\times\hat d = (0, -d_z, d_y)` for a direction close to
    :math:`\pm\hat z` (:data:`NEAR_Z_AXIS`). The result is normalised again.

    Parameters
    ----------
    direction : (3,) array
        Unit vector :math:`\hat d`.
    cosine : float
        :math:`\cos\theta`.
    phi : float
        Azimuth, rad.

    Returns
    -------
    (3,) array

    Example
    -------
    From :math:`\hat x` by :math:`90^\circ` with :math:`\varphi = 0`: to
    :math:`\hat e_1 = \hat y`.

    >>> turn(np.array([1.0, 0.0, 0.0]), 0.0, 0.0) + 0.0
    array([0., 1., 0.])
    """
    if abs(direction[2]) < NEAR_Z_AXIS:
        e1 = np.array([-direction[1], direction[0], 0.])
    else:
        e1 = np.array([0., -direction[2], direction[1]])
    e1 /= np.sqrt(np.dot(e1, e1))
    e2 = np.cross(direction, e1)
    sine = np.sqrt(max(0., (1-cosine)*(1+cosine)))
    result = cosine*direction+sine*(np.cos(phi)*e1+np.sin(phi)*e2)
    return result/np.sqrt(np.dot(result, result))


@njit(cache=True)
def launch_direction(rng, axis: np.ndarray, isotropic: bool) -> np.ndarray:
    r"""Direction of a new photon: the axis, or uniform on the sphere (step 1).

    For an isotropic source :math:`\cos\theta = 2\xi_1 - 1` and
    :math:`\varphi = 2\pi\xi_2`.

    Example
    -------
    >>> launch_direction(np.random.default_rng(1), np.array([0.0, 0.0, 1.0]), False)
    array([0., 0., 1.])
    """
    if isotropic:
        return turn(axis, 2*rng.random()-1, 2*np.pi*rng.random())
    return axis.copy()


@njit(cache=True)
def flight_length(rng, scattering: float) -> float:
    r"""Distance to the next scattering, :math:`s = -\ln(1 - \xi)/\mu_s`; infinite without scattering (step 2).

    Example
    -------
    >>> flight_length(np.random.default_rng(1), 0.0)
    inf
    """
    if scattering > 0.:
        return -np.log1p(-rng.random())/scattering
    return np.inf


@njit(cache=True)
def roulette(rng, weight: float, roulette_weight: float) -> tuple:
    r"""Russian roulette of a photon of small weight (step 5).

    A photon with :math:`w < w_r` survives with the probability
    :math:`w/w_r` and then carries :math:`w_r`: the mean weight,
    :math:`(w/w_r)\,w_r = w`, is unchanged.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random numbers; one is drawn when the roulette is played.
    weight : float
        :math:`w`.
    roulette_weight : float
        :math:`w_r`.

    Returns
    -------
    weight : float
        Weight after the roulette.
    alive : bool
        ``False`` when the photon is removed.
    played : bool
        Whether the roulette was played.

    Example
    -------
    A photon above the threshold is not touched:

    >>> roulette(np.random.default_rng(1), 0.5, 1e-5)
    (0.5, True, False)
    """
    if weight >= roulette_weight:
        return weight, True, False
    if rng.random() >= weight/roulette_weight:
        return weight, False, True
    return roulette_weight, True, True


@njit(cache=True)
def scattering_cosine(rng, g: float, isotropic_fraction: float, table: PhaseTable | None = None) -> tuple:
    r"""Cosine of one scattering and the factor of the weight (step 6).

    With :math:`f = 0` the cosine follows the Henyey-Greenstein density
    :math:`p_{HG}(\mu)` and the factor is 1. With :math:`f > 0` it is drawn
    from :math:`q(\mu) = (1 - f)\,p_{HG}(\mu) + f/2` (isotropic with the
    probability :math:`f`), and the weight is multiplied by

    .. math::
        \frac{p_{HG}}{q} = \frac{P}{(1 - f)\,P + f},\qquad
        P = \frac{p_{HG}}{1/2} = \frac{1 - g^2}{(1 + g^2 - 2g\mu)^{3/2}} .

    The denominator :math:`1 + g^2 - 2g\mu` is computed as
    :math:`(1 - g)^2 + 2g\,(1 - \mu)` for :math:`g \ge 0` and as
    :math:`(1 + g)^2 - 2g\,(1 + \mu)` for :math:`g < 0`: sums of positive
    terms, exact at the peak of the distribution.

    Parameters
    ----------
    rng : numpy.random.Generator
        Random numbers.
    g : float
        Henyey-Greenstein asymmetry.
    isotropic_fraction : float
        :math:`f` in :math:`[0, 1)`.
    table : lighthit._phase_function_numba.PhaseTable or None
        Another phase function (:meth:`lighthit.phase_functions.PhaseFunction.kernel`);
        None for Henyey-Greenstein with ``g``.

    Returns
    -------
    cosine : float
        :math:`\mu`.
    factor : float
        :math:`p_{HG}/q`.

    Example
    -------
    For :math:`g = 0` the two densities coincide and the factor is 1 for any
    :math:`f`:

    >>> cosine, factor = scattering_cosine(np.random.default_rng(1), 0.0, 0.3)
    >>> factor
    1.0
    """
    use_isotropic = isotropic_fraction > 0. and rng.random() < isotropic_fraction
    if use_isotropic:
        cosine = 2*rng.random()-1
    elif table is None:
        cosine = hg_cosine(rng.random(), g)
    else:
        cosine = scattered_cosine(rng.random(), table)
    factor = 1.
    if isotropic_fraction > 0. and table is not None:
        over_isotropic = 4*np.pi*phase_density(1-cosine, table)
        factor = over_isotropic/((1-isotropic_fraction)*over_isotropic+isotropic_fraction)
    elif isotropic_fraction > 0.:
        if g >= 0.:
            q = (1-g)**2+2*g*(1-cosine)
        else:
            q = (1+g)**2-2*g*(1+cosine)
        hg_over_isotropic = (1-g)*(1+g)/q**1.5  # HG divided by 1/(4*pi).
        factor = hg_over_isotropic/((1-isotropic_fraction)*hg_over_isotropic+isotropic_fraction)
    return cosine, factor


# ---------------------------------------------------------------------------
# Step 4: scores
# ---------------------------------------------------------------------------

@njit(cache=True)
def segment_integral(rate: float, frequency: float, speed: float, path: float, left: float,
                     right: float, emission_time: float) -> complex:
    r"""Attenuated path length of a piece of a flight, with the phase of its time (step 4).

    .. math::
        \int_{s_l}^{s_r} e^{-\mu s}\,e^{i\omega\,(t_e + (S + s)/v)}\,ds
        = e^{i\omega\,(t_e + S/v)}\;
          \frac{e^{-d s_l}\big(1 - e^{-d (s_r - s_l)}\big)}{d},
        \qquad d = \mu - \frac{i\omega}{v} .

    Special points: :math:`d = 0` gives :math:`s_r - s_l`;
    :math:`s_r = \infty` gives :math:`e^{-d s_l}/d`.

    Parameters
    ----------
    rate : float
        Attenuation :math:`\mu` inside the flight, 1/m (:math:`\mu_a` in
        implicit mode, 0 in analog mode).
    frequency : float
        :math:`\omega`, rad/ns.
    speed : float
        :math:`v`, m/ns.
    path : float
        Path :math:`S` before the flight, m.
    left, right : float
        :math:`s_l`, :math:`s_r` along the flight, m.
    emission_time : float
        :math:`t_e`, ns.

    Returns
    -------
    complex
        m.

    Example
    -------
    Without attenuation and at :math:`\omega = 0` it is the length;
    with :math:`\mu = 0.5`/m from 0 to infinity it is :math:`1/\mu`:

    >>> segment_integral(0.0, 0.0, 0.22, 13.0, 2.0, 27.0, 7.0), segment_integral(0.5, 0.0, 0.22, 0.0, 0.0, np.inf, 0.0)
    ((25+0j), (2+0j))
    """
    d = complex(rate, -frequency/speed)
    phase = np.exp(1j*frequency*(emission_time+path/speed))
    if d == 0.:
        return complex(right-left)*phase
    if np.isinf(right):
        return np.exp(-d*left)/d*phase
    return np.exp(-d*left)*(-np.expm1(-d*(right-left)))/d*phase


@njit(cache=True)
def score_chord(score: np.ndarray, weight: float, rate: float, omega: np.ndarray, speed: float,
                path: float, left: float, right: float, emission_time: float) -> None:
    r"""Add :math:`w\int_{s_l}^{s_r}` of :func:`segment_integral` to the score of every frequency (step 4).

    Parameters
    ----------
    score : (W,) complex array
        Scores of one receiver and one order, updated in place.
    weight : float
        :math:`w`.
    rate, speed, path, left, right, emission_time : float
        As in :func:`segment_integral`.
    omega : (W,) array
        Frequencies, rad/ns.

    Example
    -------
    >>> score = np.zeros(1, complex)
    >>> score_chord(score, 0.5, 0.0, np.array([0.0]), 0.22, 0.0, 1.0, 3.0, 0.0)
    >>> score
    array([1.+0.j])
    """
    for i in range(len(omega)):
        score[i] += weight*segment_integral(rate, omega[i], speed, path, left, right, emission_time)


@njit(cache=True)
def score_time_bins(histogram: np.ndarray, weight: float, rate: float, speed: float, path: float,
                    left: float, right: float, emission_time: float, time_edges: np.ndarray) -> None:
    r"""Add the attenuated path length of a chord to the time bins it overlaps (step 4).

    The photon is at :math:`s` at the time :math:`t = t_e + (S + s)/v`. The
    bin :math:`[t_k, t_{k+1}]` receives the part of the chord between
    :math:`s = v\,(t_k - t_e) - S` and :math:`s = v\,(t_{k+1} - t_e) - S`.

    Parameters
    ----------
    histogram : (T,) array
        Bins of one cell and one order, updated in place; nothing is done
        when there are no bins.
    weight, rate, speed, path, left, right, emission_time : float
        As in :func:`segment_integral`.
    time_edges : (T + 1,) array
        Bin edges, ns.

    Example
    -------
    A chord from 1 m to 3 m at 0.5 m/ns is crossed from 2 ns to 6 ns; bins of
    4 ns get 1 m each:

    >>> histogram = np.zeros(2)
    >>> score_time_bins(histogram, 1.0, 0.0, 0.5, 0.0, 1.0, 3.0, 0.0, np.array([0.0, 4.0, 8.0]))
    >>> histogram
    array([1., 1.])
    """
    n_time_bins = len(histogram)
    if n_time_bins == 0:
        return
    start_bin = max(0, np.searchsorted(time_edges, emission_time+(path+left)/speed, side='right')-1)
    stop_bin = min(n_time_bins, np.searchsorted(time_edges, emission_time+(path+right)/speed, side='left'))
    for k in range(start_bin, stop_bin):
        a = max(left, speed*(time_edges[k]-emission_time)-path)
        b = min(right, speed*(time_edges[k+1]-emission_time)-path)
        if b > a:
            histogram[k] += weight*segment_integral(rate, 0., speed, path, a, b, emission_time).real


@njit(cache=True)
def add_history_moments(second: np.ndarray, score: np.ndarray) -> None:
    r"""Add the squares of the score of one history to the second moments (step 7).

    For every frequency and receiver: the squared real and imaginary parts of
    each of the three orders, and of their sum (column :data:`TOTAL`). The
    sum is formed before it is squared, so it carries the correlation between
    the orders.

    Parameters
    ----------
    second : (W, R, 4, 2) array
        Second moments, updated in place.
    score : (W, R, 3) complex array
        Score of the history.

    Example
    -------
    >>> second = np.zeros((1, 1, 4, 2))
    >>> add_history_moments(second, np.array([[[1.0, 2.0, 3.0j]]]))
    >>> second[0, 0, :, 0], second[0, 0, :, 1]
    (array([1., 4., 0., 9.]), array([0., 0., 9., 9.]))
    """
    for i in range(score.shape[0]):
        for receiver in range(score.shape[1]):
            total = 0j
            for column in range(N_ORDERS):
                value = score[i, receiver, column]
                second[i, receiver, column, 0] += value.real**2
                second[i, receiver, column, 1] += value.imag**2
                total += value
            second[i, receiver, TOTAL, 0] += total.real**2
            second[i, receiver, TOTAL, 1] += total.imag**2


# ---------------------------------------------------------------------------
# One batch of histories
# ---------------------------------------------------------------------------

@njit(cache=True)
def walk_batch(rng, photons, absorption, scattering, g, speed, axis, isotropic,
               cells, omega, time_edges, emission_time, implicit, roulette_weight,
               isotropic_fraction, table=None):
    r"""Follow ``photons`` histories and sum their scores (steps 1 to 7).

    Parameters
    ----------
    rng : numpy.random.Generator
        Random numbers of the batch.
    photons : int
        Number of histories.
    absorption, scattering : float
        :math:`\mu_a`, :math:`\mu_s`, 1/m.
    g : float
        Henyey-Greenstein asymmetry.
    speed : float
        Group speed, m/ns.
    axis : (3,) array
        Unit axis of the beam and of the cells.
    isotropic : bool
        Isotropic source instead of a beam.
    cells : (C, 4) array
        Bounds of the cells (:func:`lighthit.validation.cells.cell_arrays`).
    omega : (W,) array
        Frequencies, rad/ns.
    time_edges : (T + 1,) array
        Edges of the time bins, ns; empty for no bins.
    emission_time : float
        :math:`t_e`, ns.
    implicit : bool
        Implicit absorption (step 2); analog otherwise.
    roulette_weight : float
        :math:`w_r` of step 5.
    isotropic_fraction : float
        :math:`f` of step 6.
    table : lighthit._phase_function_numba.PhaseTable or None
        Another phase function (:meth:`lighthit.phase_functions.PhaseFunction.kernel`);
        None for Henyey-Greenstein with ``g``.

    Returns
    -------
    BatchSums
        Sums over the histories, not yet divided by ``photons`` and by the
        volumes.
    """
    n_cells = len(cells)
    n_time_bins = max(0, len(time_edges)-1)
    # Last receiver is the whole of space (normalization units: metres).
    whole_space = n_cells
    sums = np.zeros((len(omega), n_cells+1, N_ORDERS), np.complex128)
    second = np.zeros((len(omega), n_cells+1, N_ORDERS+1, 2))
    histogram = np.zeros((n_cells, n_time_bins, N_ORDERS))
    score = np.zeros((len(omega), n_cells+1, N_ORDERS), np.complex128)
    collisions = 0
    roulettes = 0
    for photon in range(photons):
        score[:] = 0.
        # 1. launch
        position = np.zeros(3)
        direction = launch_direction(rng, axis, isotropic)
        # analog absorption: the path length at which this photon is absorbed
        death = np.inf if implicit else -np.log1p(-rng.random())/absorption
        path = 0.
        weight = 1.
        order = 0
        # implicit absorption: continuous attenuation inside every flight
        rate = absorption if implicit else 0.
        while True:
            # 2. flight to the next scattering, or to the absorption
            flight = flight_length(rng, scattering)
            flight = min(flight, death-path)
            column = min(order, N_ORDERS-1)

            # 4. the whole flight into the whole of space
            score_chord(score[:, whole_space, column], weight, rate, omega, speed, path,
                        0., flight, emission_time)
            for c in range(n_cells):
                # 3. the parts of the flight inside the cell
                chords = chord_intervals(position, direction, axis, flight, cells[c])
                for j in range(chords.count):
                    left = chords.bounds[j, 0]
                    right = chords.bounds[j, 1]
                    # 4. their path length, by frequency and by time bin
                    score_chord(score[:, c, column], weight, rate, omega, speed, path,
                                left, right, emission_time)
                    score_time_bins(histogram[c, :, column], weight, rate, speed, path,
                                    left, right, emission_time, time_edges)

            if np.isinf(flight) or flight >= death-path:
                break
            position += flight*direction
            path += flight

            # 5. implicit absorption over the flight, then the roulette
            if implicit:
                weight *= np.exp(-absorption*flight)
                weight, alive, played = roulette(rng, weight, roulette_weight)
                if played:
                    roulettes += 1
                if not alive:
                    break

            # 6. scattering
            cosine, factor = scattering_cosine(rng, g, isotropic_fraction, table)
            weight *= factor
            direction = turn(direction, cosine, 2*np.pi*rng.random())
            order += 1
            collisions += 1

        # 7. sums and second moments of the history
        sums += score
        add_history_moments(second, score)
    return BatchSums(sums, second, histogram, collisions, roulettes)


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@dataclass
class BeamMCResult:
    r"""Monte Carlo fluence in the cells, batch by batch (:func:`estimate_cells`).

    Attributes
    ----------
    cells : tuple of AxisymmetricCell
        The cells.
    omega_per_ns : (W,) array
        Frequencies, rad/ns.
    batch_components : (B, W, C, 3) complex array
        Mean fluence of each batch by frequency, cell and order (0, 1,
        :math:`\ge 2`), 1/m^2 per emitted photon.
    batch_global : (B, W, 3) complex array
        The same integrated over all space, m per emitted photon.
    second_moments : (B, W, C + 1, 4, 2) array
        Mean squared score of a history: real and imaginary parts, for the
        three orders and their total; the last receiver is the whole of
        space.
    time_edges_ns : (T + 1,) array
        Edges of the time bins, ns.
    batch_bins : (B, C, T, 3) array
        Fluence at :math:`\omega = 0` by cell, time bin and order, 1/m^2 per
        emitted photon.
    photons_per_batch : int
        Histories :math:`N` of a batch.
    seed : int
        Seed of the random numbers.
    diagnostics : dict
        ``seconds``, ``photons``, ``collisions``, ``roulettes`` and the
        settings of the run. ``finite_path_cutoff`` and
        ``finite_collision_cutoff`` are always ``False``: the walk has no
        such limits.
    """
    cells: tuple
    omega_per_ns: np.ndarray
    batch_components: np.ndarray  # batch, frequency, cell, order
    batch_global: np.ndarray      # batch, frequency, order; units m
    second_moments: np.ndarray    # batch, frequency, cell incl. global, 4 orders, real/imag
    time_edges_ns: np.ndarray
    batch_bins: np.ndarray        # batch, cell, bin, order
    photons_per_batch: int
    seed: int
    diagnostics: dict

    @property
    def components(self) -> np.ndarray:
        """Mean over the batches of ``batch_components``: (W, C, 3) complex array, 1/m^2 per photon."""
        return self.batch_components.mean(axis=0)

    def standard_error(self, *, total: bool = False, global_space: bool = False) -> np.ndarray:
        r"""Standard error of the mean from the spread of the batch means.

        .. math::
            \sigma = \frac{\operatorname{std}_{batches}(x)}{\sqrt B},

        separately for the real and the imaginary part (``ddof = 1``).
        With ``total`` the orders are summed in each batch before the
        spread is taken, which keeps their correlation.

        Parameters
        ----------
        total : bool
            Error of the sum of the orders instead of each order.
        global_space : bool
            The whole of space instead of the cells.

        Returns
        -------
        array
            Shape of the mean with a last axis (real, imaginary).
        """
        values = self.batch_global if global_space else self.batch_components
        if total:
            values = values.sum(axis=-1)
        return np.stack((values.real.std(axis=0, ddof=1),
                         values.imag.std(axis=0, ddof=1)), axis=-1)/np.sqrt(len(values))

    def history_standard_error(self, *, global_space: bool = False) -> np.ndarray:
        r"""Standard error of the mean from the spread of the single histories.

        .. math::
            \sigma = \sqrt{\frac{\langle x^2\rangle - \langle x\rangle^2}{n - 1}},
            \qquad n = N B,

        with :math:`x` the score of one history (all its visits summed),
        separately for the real and the imaginary part, for the three orders
        and for their total (summed before squaring).

        Parameters
        ----------
        global_space : bool
            The whole of space instead of the cells.

        Returns
        -------
        array
            ``(W, C, 4, 2)``, or ``(W, 4, 2)`` for the whole of space.
        """
        values = self.batch_global.mean(0) if global_space else self.components
        mean = np.concatenate((values, values.sum(axis=-1, keepdims=True)), axis=-1)
        moments = (self.second_moments[:, :, -1] if global_space else
                   self.second_moments[:, :, :-1]).mean(axis=0)
        squared_mean = np.stack((mean.real**2, mean.imag**2), axis=-1)
        n = self.photons_per_batch*len(self.batch_components)
        return np.sqrt(np.maximum(0., moments-squared_mean)/(n-1))

    def effective_histories(self) -> np.ndarray:
        r"""Effective number of histories of each cell and order at :math:`\omega = 0`.

        .. math::
            n_{eff} = n\,\frac{\langle x\rangle^2}{\langle x^2\rangle},
            \qquad n = N B,

        with :math:`x \ge 0` the score of one history, all its visits summed.
        It is :math:`n` when every history scores the same and small when few
        histories carry the result.

        Returns
        -------
        (C, 4) array
            For the three orders and their total; zero where nothing was
            scored.

        Raises
        ------
        ValueError
            The frequencies do not contain :math:`\omega = 0` exactly once.
        """
        indices = np.flatnonzero(self.omega_per_ns == 0.)
        if len(indices) != 1:
            raise ValueError("effective histories require omega=0")
        i = indices[0]
        mean = np.concatenate((self.components[i].real,
                               self.components[i].real.sum(axis=-1, keepdims=True)), axis=-1)
        second = self.second_moments[:, i, :-1, :, 0].mean(axis=0)
        n = self.photons_per_batch*len(self.batch_components)
        return np.divide(n*mean**2, second, out=np.zeros_like(mean), where=second > 0)


# ---------------------------------------------------------------------------
# The estimate
# ---------------------------------------------------------------------------

def _count(value, name: str, minimum: int = 1) -> int:
    """``value`` as an int, or ValueError unless it is an integer of at least ``minimum``."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _check_arrays(omega_per_ns: ArrayLike, time_edges_ns: ArrayLike,
                  axis: ArrayLike) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frequencies, time edges and axis as float arrays, or ValueError (see Raises of :func:`estimate_cells`)."""
    omega = np.asarray(omega_per_ns, float)
    edges = np.asarray(time_edges_ns, float)
    axis = np.asarray(axis, float)
    if (omega.ndim != 1 or not len(omega) or not np.isfinite(omega).all()
            or np.any(omega < 0) or np.any(np.diff(omega) <= 0)):
        raise ValueError("frequencies must be finite, nonnegative and increasing")
    if edges.ndim != 1 or not np.isfinite(edges).all() or (len(edges) and (
            len(edges) < 2 or np.any(np.diff(edges) <= 0))):
        raise ValueError("provide no time edges or at least two increasing finite edges")
    if axis.shape != (3,) or not np.isfinite(axis).all() or not np.isclose(np.linalg.norm(axis), 1., atol=1e-12, rtol=0):
        raise ValueError("axis must be a unit 3-vector")
    return omega, edges, axis


def _check_options(*, source: str, absorption_mode: str, roulette_weight: float, emission_time_ns: float,
                   isotropic_fraction: float, backend: str) -> None:
    """ValueError for an unknown source, mode or backend, or a number out of range; ImportError without numba."""
    if source not in ("beam", "isotropic") or absorption_mode not in ("implicit", "analog"):
        raise ValueError("source must be beam/isotropic and absorption_mode implicit/analog")
    if not np.isfinite(roulette_weight) or not 0 < roulette_weight <= 1 or not np.isfinite(emission_time_ns):
        raise ValueError("require 0 < roulette_weight <= 1 and finite emission time")
    if not np.isfinite(isotropic_fraction) or not 0 <= isotropic_fraction < 1:
        raise ValueError("isotropic_fraction must be in [0,1)")
    if backend not in ("python", "numba"):
        raise ValueError("backend must be python or numba")
    if backend == "numba" and not hasattr(walk_batch, "py_func"):
        raise ImportError("install lighthit[accelerate] or use backend='python'")


def estimate_cells(medium, cells: Iterable[AxisymmetricCell], *, omega_per_ns: ArrayLike = (0.,),
                   photons_per_batch: int = 10000,
                   batches: int = 16, seed: int = 78123, axis: ArrayLike = (0., 0., 1.), source: str = "beam",
                   absorption_mode: str = "implicit", roulette_weight: float = 1e-5,
                   isotropic_fraction: float = 0.,
                   time_edges_ns: ArrayLike = (), emission_time_ns: float = 0., backend: str = "numba",
                   progress: Callable[[int, int], None] | None = None) -> BeamMCResult:
    r"""Fluence of a point source averaged over cells, by Monte Carlo, per emitted photon [m^-2].

    .. math::
        \bar\Phi_c(\omega) = \frac{1}{N V_c}\sum_{\text{histories}}\
        \sum_{\text{chords in } c} w \int_{s_l}^{s_r}
        e^{-\mu s}\,e^{i\omega\,(t_e + (S + s)/v)}\,ds ,

    for each of ``batches`` independent batches of :math:`N` histories
    (:func:`walk_batch`, the seven steps of the module docstring).

    ``source='isotropic'`` is a useful additional normalization control.
    Implicit and analog absorption are different estimators of the same field.
    ``isotropic_fraction`` optionally proposes a mixture of physical and
    isotropic directions, dividing each score by the proposal probability.
    This helps resolve backward tails without changing their expectation.
    No arbitrary path/collision limit is imposed. ``roulette_weight`` is an
    unbiased stochastic stopping threshold used only in implicit mode.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Read: ``absorption_per_m``, ``scattering_per_m``, ``phase_function``,
        ``speed_m_per_ns``.
    cells : iterable of AxisymmetricCell
        The cells.
    omega_per_ns : (W,) array
        Frequencies :math:`\omega \ge 0`, increasing, rad/ns.
    photons_per_batch : int
        Histories :math:`N` of a batch, at least 2.
    batches : int
        Number of independent batches, at least 2.
    seed : int
        Seed; batch :math:`b` uses the sequence ``[seed, b]``. The default
        is an arbitrary fixed number, for reproducible results.
    axis : (3,) array
        Unit direction of the beam and axis of the cells.
    source : {"beam", "isotropic"}
        Kind of the source.
    absorption_mode : {"implicit", "analog"}
        Treatment of absorption (method, step 2).
    roulette_weight : float
        :math:`w_r` of step 5, in :math:`(0, 1]`.
    isotropic_fraction : float
        :math:`f` of step 6, in :math:`[0, 1)`.
    time_edges_ns : (T + 1,) array
        Increasing edges of the time bins, ns; empty for no bins.
    emission_time_ns : float
        Emission time :math:`t_e`, ns.
    backend : {"numba", "python"}
        Compiled walk, or the same code interpreted.
    progress : callable, optional
        ``progress(done, total)`` after each batch.

    Returns
    -------
    BeamMCResult

    Raises
    ------
    ValueError
        Counts below 2, frequencies or edges that are not finite and
        increasing, an axis that is not a unit vector, an unknown source,
        mode or backend, or a number out of its range.
    ImportError
        ``backend="numba"`` without numba.

    Example
    -------
    A pure absorber (:math:`\mu_s = 0`) and a beam: every photon goes along
    the axis, and its attenuated path in a cell from 1 m to 2 m is
    :math:`(e^{-\mu_a} - e^{-2\mu_a})/\mu_a` (step 1 of
    :mod:`lighthit.validation.beam_rte`). The implicit walk gives this value
    for every photon, without statistical error:

    >>> from dataclasses import replace
    >>> from lighthit.medium import synthetic_medium
    >>> medium = replace(synthetic_medium(), scattering_per_m=0.0)
    >>> mu_a, cell = medium.absorption_per_m, AxisymmetricCell(1.0, 2.0, 0.5, 1.0)
    >>> result = estimate_cells(medium, [cell], photons_per_batch=2, batches=2, backend="python")
    >>> path = result.components[0, 0, 0].real * cell.volume_m3
    >>> round(float(path / ((np.exp(-mu_a) - np.exp(-2 * mu_a)) / mu_a)), 12)
    1.0
    >>> float(result.standard_error()[0, 0, 0, 0])
    0.0
    """
    cells, bounds = cell_arrays(cells)
    photons = _count(photons_per_batch, "photons_per_batch", 2)
    batches = _count(batches, "batches", 2)
    seed = _count(seed, "seed", 0)
    omega, edges, axis = _check_arrays(omega_per_ns, time_edges_ns, axis)
    _check_options(source=source, absorption_mode=absorption_mode, roulette_weight=roulette_weight,
                   emission_time_ns=emission_time_ns, isotropic_fraction=isotropic_fraction, backend=backend)
    phase = medium.phase_function.kernel()
    walk = walk_batch if backend == "numba" else getattr(walk_batch, "py_func", walk_batch)

    # the whole of space, the last receiver, is not divided by a volume
    volumes = np.r_[[c.volume_m3 for c in cells], 1.]
    samples, moments, histograms = [], [], []
    began = perf_counter()
    collisions = roulettes = 0
    for index in range(batches):
        rng = np.random.default_rng(np.random.SeedSequence([seed, index]))
        values, second, histogram, batch_collisions, batch_roulettes = walk(
            rng, photons, medium.absorption_per_m, medium.scattering_per_m, phase.g,
            medium.speed_m_per_ns, axis, source == "isotropic", bounds, omega,
            edges, float(emission_time_ns), absorption_mode == "implicit", float(roulette_weight),
            float(isotropic_fraction), phase.table)
        # per emitted photon and per unit volume
        samples.append(values/photons/volumes[None, :, None])
        moments.append(second/photons/volumes[None, :, None, None]**2)
        histograms.append(histogram/photons/volumes[:-1, None, None])
        collisions += batch_collisions
        roulettes += batch_roulettes
        if progress is not None:
            progress(index+1, batches)
    samples = np.asarray(samples)
    return BeamMCResult(
        cells=cells, omega_per_ns=omega.copy(), batch_components=samples[:, :, :-1],
        batch_global=samples[:, :, -1], second_moments=np.asarray(moments),
        time_edges_ns=edges.copy(), batch_bins=np.asarray(histograms),
        photons_per_batch=photons, seed=seed,
        diagnostics=dict(seconds=perf_counter()-began, photons=photons*batches,
                         collisions=collisions, roulettes=roulettes,
                         absorption_mode=absorption_mode, source=source,
                         roulette_weight=roulette_weight, backend=backend,
                         isotropic_fraction=isotropic_fraction,
                         finite_path_cutoff=False, finite_collision_cutoff=False))
