r"""Charge and time bins of pencil groups read from the order-1 tables of the glass.

Why
---
Order 1 of a group of pencils (:mod:`lighthit._receiver_first_groups`) is a
lookup: the tables of :class:`lighthit.receiver_first_atlas.FirstEntryAtlas`
hold, on a grid of the distance :math:`r` and the angle :math:`\theta`, the
charge and the cumulative arrival profile of a unit pencil, folded once over
the spectrum. No ray is traced when an event is computed.

Notation
--------
=====================  ===============================  ==================
symbol                 name in the code                 unit
=====================  ===============================  ==================
:math:`r,\ \theta`     ``radii``, ``angles`` of a       m, rad
                       group
:math:`R`              glass radius                     m
:math:`\alpha`         :math:`\arcsin(R/r)`             rad
:math:`v`              ``speed_max``, fastest group     m/ns
                       speed of the spectrum
:math:`g`              HG asymmetry                     1
:math:`t_f,\ w`        ``front``, ``width``             ns
:math:`u`              time coordinate,                 1
                       :math:`\operatorname{asinh}((t
                       - t_f)/w)`
:math:`F(u)`           cumulative arrival profile       charge
:math:`I(u)`           ``integral``, :math:`\int_0^u    charge ns
                       F\,w\cosh u'\,du'`
:math:`\tau,\          ``clock``, ``spread``: clock     ns
\Delta\tau`            and clock window of a group
:math:`\mu_t,\ \mu_s`  ``mu``, ``mus`` per band         1/m
:math:`s_0,\ s_2`      ``s0w``, ``s2w``, weights of     1
                       the two Cherenkov fields
=====================  ===============================  ==================

Method
------
1. **Cell** (:func:`atlas_cell`): the radial row by
   :math:`\ln r`; the angular row by

   .. math::
       x = \frac{2}{\pi}\arcsin\frac{r\sin\theta}{R}\ \ (\theta \le \alpha),
       \qquad
       x = \frac{\operatorname{asinh}(r(\theta - \alpha)/R)}
                {\operatorname{asinh}(r(\pi - \alpha)/R)}\ \ (\theta > \alpha),

   on the grids of the hit (the pencil enters the glass) and miss branches;
   the fractions for a bilinear interpolation; the time map of the row,

   .. math::
       t_f = \frac{r - R}{v}, \qquad
       w = \frac{1}{v}\Big(R + \frac r2\,|\sin\theta|\,\frac{1 - |g|}{1 + |g|}
           + \frac r4\,(1 - \cos\theta)\Big),

   the earliest arrival (straight to the glass at the fastest speed) and a
   time scale of the profile. The grid is uniform in :math:`u` up to
   :math:`u_{max}`; :math:`w` places its nodes, it is no approximation.
2. **Scale** (:func:`_spectral_scale`): the tables store the charge divided
   by :math:`\sum_b s_b\,\mu_{s,b}\,e^{-\mu_{t,b}(r - R)}/r` at their node
   radii; it is restored at the radius of the group.
3. **Charge** (:func:`charge_groups`): :math:`\sum_{f,m} c_{fm}\,q_{fm}`,
   :math:`c_{fm}` = moment :math:`m` of field :math:`f` of the group times the
   scale of the field, :math:`q` the interpolated table.
4. **Time** (:func:`sum_groups`): the coefficients :math:`c_{fm}` contract
   the interpolated profiles into one profile :math:`F_k` per group; a bin
   receives :math:`\bar F(e_{b+1}) - \bar F(e_b)` (:func:`cdf_at_edge`),
   :math:`\bar F` the profile averaged over the clock window, or the
   quadratic panels of :mod:`lighthit.receiver_time` when their bound allows.
5. **Bounds** (:func:`charge_and_time_bounds`): the bound of the bins of a
   group on the coarse time grid, :math:`\sum |c_{fm}|\,e_{fm}`, with the
   stored total variation :math:`e` of the coarse grid against the fine one.

The clock window of a group is uniform: :math:`\bar F(t) =
\frac{1}{\Delta\tau}\int_{t-\Delta\tau/2}^{t+\Delta\tau/2} F(t' - \tau)\,dt'`.
With :math:`F` linear in :math:`u` on a panel and :math:`dt = w\cosh u\,du`,
the integral over a panel from :math:`u_k` to :math:`U` is

.. math::
    \int F\,dt = w\Big[F_k(\sinh U - \sinh u_k)
    + \frac{F_{k+1} - F_k}{\Delta u}\big((U - u_k)\sinh U - \cosh U + \cosh u_k\big)\Big].

The tables and their errors: ``docs/order1.md`` and
``docs/receiver-first-entry.md``.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from .receiver_time import deposit_cdf

#: Moments of the arrival direction per Cherenkov field in the tables.
MOMENTS = 10

#: Below this panel piece :math:`\delta` in :math:`u` the integrals
#: :math:`\delta\sinh\delta - \cosh\delta + 1` and
#: :math:`\delta\cosh\delta - \sinh\delta` are summed as series to
#: :math:`\delta^{10}` and :math:`\delta^{11}`; the first omitted terms,
#: :math:`11\delta^{12}/12!` and :math:`12\delta^{13}/13!`, are below
#: :math:`10^{-16}` of the sums at 0.125, while the closed forms lose
#: :math:`\epsilon/\delta^2` to cancellation.
SERIES_DELTA = .125


class AtlasCell(NamedTuple):
    """Cell of a group in the tables (:func:`atlas_cell`).

    Attributes
    ----------
    hit : bool
        :math:`\\theta \\le \\alpha`: the hit branch.
    i, j : int
        Radial row and angular row (the lower corner).
    fr, fa : float
        Fractions towards rows ``i + 1`` and ``j + 1``.
    front, width : float
        :math:`t_f` and :math:`w` of the time map, ns.
    """
    hit: bool
    i: int
    j: int
    fr: float
    fa: float
    front: float
    width: float


class GroupSum(NamedTuple):
    """Charge and time bins of the groups of one OM (:func:`sum_groups`).

    Attributes
    ----------
    charge : float
        Total charge, without the OM area.
    bins : (E - 1,) array
        Charge per time bin.
    guards : int
        Groups whose quadratic panels failed their bound and were read
        exactly.
    """
    charge: float
    bins: np.ndarray
    guards: int


class ChargeBounds(NamedTuple):
    """Charges and time-grid bounds per group (:func:`charge_and_time_bounds`).

    Attributes
    ----------
    charges : (G,) array
        Charge of every group.
    bounds : (G,) array
        Bound of the bins' L1 error of every group on the coarse grid.
    cells : tuple
        ``(indices, values)``: ``(G, 3)`` int (hit, i, j) and ``(G, 6)``
        (fr, fa, front, width, scale of the two fields), read again by
        :func:`sum_groups`.
    """
    charges: np.ndarray
    bounds: np.ndarray
    cells: tuple


# ---------------------------------------------------------------------------
# 1-2. Cell and scale
# ---------------------------------------------------------------------------

@njit(cache=True)
def atlas_cell(r: float, theta: float, R: float, log_radii: np.ndarray, hit_nodes: int, miss_nodes: int,
               g: float, speed_max: float) -> AtlasCell:
    r"""Cell, interpolation fractions and time map of the direction ``theta`` at the distance ``r`` (step 1).

    Parameters
    ----------
    r : float
        Distance to the OM centre, m.
    theta : float
        Angle to the OM direction, rad.
    R : float
        Glass radius, m.
    log_radii : (I,) array
        :math:`\ln r` of the radial rows.
    hit_nodes, miss_nodes : int
        Nodes of the angular grids of the two branches.
    g : float
        HG asymmetry.
    speed_max : float
        Fastest group speed :math:`v`, m/ns.

    Returns
    -------
    AtlasCell

    Example
    -------
    A pencil 3 m away aimed at the centre of a glass of 0.216 m:

    >>> cell = atlas_cell(r=3.0, theta=0.0, R=0.216, log_radii=np.log(np.array([2.0, 4.0])),
    ...     hit_nodes=9, miss_nodes=33, g=0.9, speed_max=0.22)
    >>> bool(cell.hit), cell.j, round(cell.fr, 6), round(cell.front, 4)
    (True, 0, 0.584963, 12.6545)
    """
    log_r = math.log(r)
    i = np.searchsorted(log_radii, log_r, side='right') - 1
    i = min(max(i, 0), len(log_radii) - 2)
    fr = (log_r - log_radii[i]) / (log_radii[i + 1] - log_radii[i])
    fr = min(1., max(0., fr))
    cap = math.asin(R / r)
    hit = theta <= cap
    if hit:
        x = 2 / math.pi * math.asin(min(1., max(0., r * math.sin(theta) / R)))
        coordinate = x * (hit_nodes - 1)
        size = hit_nodes
    else:
        x = math.asinh(r / R * (theta - cap)) / math.asinh(r / R * (math.pi - cap))
        coordinate = x * (miss_nodes - 1)
        size = miss_nodes
    j = min(max(int(coordinate), 0), size - 2)
    fa = coordinate - j
    fa = min(1., max(0., fa))
    front = (r - R) / speed_max
    hg_width = (1 - abs(g)) / (1 + abs(g))
    width = (R + .5 * r * abs(math.sin(theta)) * hg_width + .25 * r * (1 - math.cos(theta))) / speed_max
    return AtlasCell(hit, i, j, fr, fa, front, width)


@njit(cache=True, inline='always')
def _bilinear(data, i, j, k, field, moment, fr, fa):
    """Table ``data[i:i+2, j:j+2, k, field, moment]`` interpolated with the fractions ``fr``, ``fa``."""
    return ((1 - fr) * ((1 - fa) * data[i, j, k, field, moment] + fa * data[i, j + 1, k, field, moment])
            + fr * ((1 - fa) * data[i + 1, j, k, field, moment] + fa * data[i + 1, j + 1, k, field, moment]))


@njit(cache=True, inline='always')
def _spectral_scale(r, R, mu, mus, s0w, s2w):
    r"""The scale :math:`\sum_b s_{f,b}\,\mu_{s,b}\,e^{-\mu_{t,b}(r - R)}/r` of both fields (step 2).

    Returns
    -------
    tuple of float
        Scales of fields 0 and 2, 1/m^2.
    """
    first = 0.
    second = 0.
    for band in range(len(mu)):
        factor = mus[band] * math.exp(-mu[band] * (r - R)) / r
        first += s0w[band] * factor
        second += s2w[band] * factor
    return first, second


# ---------------------------------------------------------------------------
# 4. Time: the profile at a bin edge
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def outside_time_window(clock: float, spread: float, front: float, width: float, maximum: float,
                        edges: np.ndarray) -> bool:
    r"""Whether the profile, shifted by the clock and widened by its window, misses all bins.

    The profile is zero before :math:`\tau + t_f - \Delta\tau/2` and constant
    after :math:`\tau + t_f + w\sinh u_{max} + \Delta\tau/2`.

    Returns
    -------
    bool

    Example
    -------
    A front at 20 ns misses bins that end at 10 ns:

    >>> outside_time_window(clock=0.0, spread=0.0, front=20.0, width=1.0, maximum=3.0,
    ...     edges=np.array([0.0, 10.0]))
    True
    """
    return (clock + front - spread / 2 >= edges[-1]
            or clock + front + width * math.sinh(maximum) + spread / 2 <= edges[0])


@njit(cache=True, inline='always')
def local_cdf_average(lo: float, hi: float, front: float, width: float, maximum: float,
                      cdf: np.ndarray) -> float:
    r"""Mean of the profile over :math:`[t_{lo}, t_{hi}]`, summed over the few panels it covers.

    The difference of two values of the primitive :math:`I` loses precision
    when the window is short. Here the mean is taken about the value
    :math:`F_0` at the lower end, panel piece by panel piece: a piece of
    :math:`\delta` in :math:`u` from :math:`u` adds

    .. math::
        (F(u) - F_0)\,\Delta t
        + F'\,w\,\big[\cosh u\,(\delta\sinh\delta - \cosh\delta + 1)
        + \sinh u\,(\delta\cosh\delta - \sinh\delta)\big],

    :math:`\Delta t = 2w\sinh(\delta/2)\cosh(u + \delta/2)` and :math:`F'`
    the slope in :math:`u`; the brackets are summed as series below
    ``SERIES_DELTA``. A constant profile gives its value exactly.

    Returns
    -------
    float
        The mean of :math:`F`.

    Example
    -------
    >>> local_cdf_average(lo=10.0, hi=12.0, front=5.0, width=1.0, maximum=4.0, cdf=np.ones(5))
    1.0
    """
    if hi == lo:
        u = min(math.asinh(max(0., lo - front) / width), maximum)
        k = min(int(u / maximum * (len(cdf) - 1)), len(cdf) - 2)
        f = u / maximum * (len(cdf) - 1) - k
        return (1 - f) * cdf[k] + f * cdf[k + 1]
    length = hi - lo
    step = maximum / (len(cdf) - 1)
    if hi <= front:
        return 0.
    a = max(lo, front)
    u = math.asinh((a - front) / width)
    if u >= maximum:
        return cdf[-1]

    # the value at the lower end, and the part of the window before the front
    initial = min(int(u / step), len(cdf) - 2)
    fraction = u / step - initial
    baseline = (1 - fraction) * cdf[initial] + fraction * cdf[initial + 1]
    total = baseline * length
    if lo < front:
        total -= baseline * (min(hi, front) - lo)

    # the panel pieces up to the upper end
    end_u = math.asinh((hi - front) / width)
    while u < min(end_u, maximum):
        k = min(int(u / step), len(cdf) - 2)
        # round-off at a node must move on to the next panel
        if (k + 1) * step <= u and k < len(cdf) - 2:
            k += 1
        stop = min((k + 1) * step, end_u, maximum)
        delta = stop - u
        if delta <= 0:
            break
        dt = width * 2 * math.sinh(delta / 2) * math.cosh(u + delta / 2)
        slope = (cdf[k + 1] - cdf[k]) / step
        first = cdf[k] + slope * (u - k * step)
        if delta < SERIES_DELTA:
            d2 = delta * delta
            A = d2 * (.5 + d2 * (.125 + d2 * (1 / 144 + d2 * (1 / 5760 + d2 / 403200))))
            B = delta * d2 * (1 / 3 + d2 * (1 / 30 + d2 * (1 / 840 + d2 * (1 / 45360 + d2 / 3991680))))
        else:
            A = delta * math.sinh(delta) - math.cosh(delta) + 1
            B = delta * math.cosh(delta) - math.sinh(delta)
        total += (first - baseline) * dt + slope * width * (math.cosh(u) * A + math.sinh(u) * B)
        u = stop

    # after the last node the profile is constant
    if end_u > maximum:
        total += (cdf[-1] - baseline) * (hi - (front + width * math.sinh(maximum)))
    return total / length


@njit(cache=True)
def cdf_at_edge(time: float, clock: float, spread: float, front: float, width: float, maximum: float,
                cdf: np.ndarray, integral: np.ndarray) -> float:
    r"""The profile of one group at a bin edge, averaged over its clock window.

    Without a window, :math:`F` at :math:`u = \operatorname{asinh}((t - \tau - t_f)/w)`,
    clipped at :math:`u_{max}`. With a window,

    .. math::
        \bar F(t) = \frac{w}{\Delta\tau}\,\big[G(t + \Delta\tau/2) - G(t - \Delta\tau/2)\big],
        \qquad
        G = I_k + (\text{first} - \text{second})\,F_k + \text{second}\,F_{k+1}
            + F_{last}\,(z - \sinh u_{clip}),

    :math:`z = (t - \tau - t_f)/w`, first :math:`= \sinh U - \sinh u_k`,
    second :math:`= ((U - u_k)\sinh U - \cosh U + \cosh u_k)/\Delta u`
    (module docstring) and the last term the constant profile after
    :math:`u_{max}`. A window that covers at most three panels is averaged
    directly (:func:`local_cdf_average`), a window over a constant stretch
    gives that constant.

    Parameters
    ----------
    time : float
        Bin edge, ns.
    clock, spread : float
        :math:`\tau` and :math:`\Delta\tau`, ns.
    front, width, maximum : float
        :math:`t_f`, :math:`w` (ns) and :math:`u_{max}`.
    cdf : (K,) array
        :math:`F_k` on the uniform grid in :math:`u`.
    integral : (K,) array
        :math:`I_k / w`, the primitive at the nodes (read only with a wide
        window).

    Returns
    -------
    float

    Example
    -------
    >>> cdf = np.linspace(0.0, 1.0, 5)
    >>> value = cdf_at_edge(time=1.0 + math.sinh(1.0), clock=0.0, spread=0.0, front=1.0, width=1.0,
    ...     maximum=2.0, cdf=cdf, integral=cdf)
    >>> round(value, 12)
    0.5
    """
    t = time - clock
    step = maximum / (len(cdf) - 1)
    if spread == 0.:
        u = min(math.asinh(max(0., t - front) / width), maximum)
        k = min(int(u / step), len(cdf) - 2)
        f = u / step - k
        return (1 - f) * cdf[k] + f * cdf[k + 1]
    lo = t - spread / 2
    hi = t + spread / 2
    lower = math.asinh(max(0., lo - front) / width)
    upper = math.asinh(max(0., hi - front) / width)
    k_lo = min(int(min(lower, maximum) / step), len(cdf) - 2)
    k_hi = min(int(min(upper, maximum) / step), len(cdf) - 2)
    if cdf[k_lo] == cdf[k_hi + 1]:
        return cdf[k_lo]
    if k_hi - k_lo <= 2:
        return local_cdf_average(lo, hi, front, width, maximum, cdf)
    answer = 0.
    for sign in (-1., 1.):
        offset = t + sign * spread / 2
        z = max(0., offset - front) / width
        u = math.asinh(z)
        clipped = min(u, maximum)
        k = min(int(clipped / step), len(cdf) - 2)
        lo = k * step
        sinh_clip = z if u <= maximum else math.sinh(maximum)
        cosh_clip = math.sqrt(1 + z * z) if u <= maximum else math.cosh(maximum)
        second = ((clipped - lo) * sinh_clip - cosh_clip + math.cosh(lo)) / step
        first = sinh_clip - math.sinh(lo)
        value = integral[k] + (first - second) * cdf[k] + second * cdf[k + 1]
        value += cdf[-1] * (z - sinh_clip)
        answer += sign * value
    return width / spread * answer


@njit(cache=True, nogil=True)
def time_cdf_rows(radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
                  log_radii: np.ndarray, R: float, g: float, speed: float, maximum: float, edges: np.ndarray,
                  prepared: tuple | None = None) -> np.ndarray:
    """Branch and radial rows of the profile tables that the groups will read.

    The same cells as :func:`atlas_cell` and the same window test as
    :func:`sum_groups`; the table can then copy only these rows into a
    time-contiguous layout.

    Returns
    -------
    (2, I) bool array
        Rows of the hit (0) and miss (1) branch.

    Example
    -------
    A pencil 3 m away aimed at the glass reads the two hit rows:

    >>> time_cdf_rows(radii=np.array([3.0]), angles=np.zeros(1), clocks=np.zeros(1), spreads=np.zeros(1),
    ...     log_radii=np.log(np.array([2.0, 4.0])), R=0.216, g=0.9, speed=0.22, maximum=4.0,
    ...     edges=np.array([0.0, 100.0])).tolist()
    [[True, True], [False, False]]
    """
    needed = np.zeros((2, len(log_radii)), np.bool_)
    hg_width = (1 - abs(g)) / (1 + abs(g))
    for p in range(len(radii)):
        if prepared is not None:
            indices, values = prepared
            if outside_time_window(clocks[p], spreads[p], values[p, 2], values[p, 3], maximum, edges):
                continue
            branch = 0 if indices[p, 0] else 1
            i = indices[p, 1]
            needed[branch, i] = True
            needed[branch, i + 1] = True
            continue
        r = radii[p]
        theta = angles[p]
        if not math.isfinite(r) or r <= R or not 0 <= theta <= math.pi:
            continue
        front = (r - R) / speed
        width = (R + .5 * r * abs(math.sin(theta)) * hg_width + .25 * r * (1 - math.cos(theta))) / speed
        if outside_time_window(clocks[p], spreads[p], front, width, maximum, edges):
            continue
        i = min(max(np.searchsorted(log_radii, math.log(r), side='right') - 1, 0), len(log_radii) - 2)
        branch = 0 if theta <= math.asin(R / r) else 1
        needed[branch, i] = True
        needed[branch, i + 1] = True
    return needed


# ---------------------------------------------------------------------------
# 3-5. Charge, bins and bounds of the groups of one OM
# ---------------------------------------------------------------------------

# 12.9-14.6 ms for the 2,178 groups and 79 bins of notebooks/order1.ipynb, with the checks of
# FirstEntryAtlas.sum_groups (one thread, 2026-12-12, loaded machine):
# NUMBA_NUM_THREADS=1 python scripts/time_order1.py
@njit(cache=True, nogil=True)
def sum_groups(radii: np.ndarray, angles: np.ndarray, clocks: np.ndarray, spreads: np.ndarray,
               moments: np.ndarray, edges: np.ndarray, log_radii: np.ndarray, R: float, g: float,
               mu: np.ndarray, mus: np.ndarray, s0w: np.ndarray, s2w: np.ndarray, speed_max: float,
               maximum: float, hit_charge: np.ndarray, hit_cdf: np.ndarray, hit_integral: np.ndarray,
               miss_charge: np.ndarray, miss_cdf: np.ndarray, miss_integral: np.ndarray,
               quadratic_time: bool, sinh_u: np.ndarray, quadratic_a: np.ndarray, quadratic_b: np.ndarray,
               quadratic_tv: np.ndarray, time_major: bool = False,
               prepared: tuple | None = None) -> GroupSum:
    r"""Charge and time bins of the groups of one OM (steps 1-4).

    The coefficients :math:`c_{fm}` of a group contract its four corner
    profiles once into one profile :math:`F_k`; every bin edge then reads one
    number. With ``quadratic_time`` the panels of :math:`F` are deposited
    (:func:`lighthit.receiver_time.deposit_cdf`) when
    :math:`\sum_k |F_{k+1} - F_k|\,V_k \le \max_k V_k\,|q|` (:math:`q` the
    charge of the group); a group whose profile varies more (fields or
    moments of opposite sign) is read exactly and counted in ``guards``.

    Parameters
    ----------
    radii, angles, clocks, spreads : (G,) arrays
        Groups: :math:`r` (m), :math:`\theta` (rad), :math:`\tau` and
        :math:`\Delta\tau` (ns).
    moments : (G, 2, 10) array
        Arrival moments of the groups with the OM acceptance.
    edges : (E,) array
        Bin edges, ns; empty for the charge only.
    log_radii : (I,) array
        :math:`\ln r` of the radial rows.
    R, g : float
        Glass radius (m) and HG asymmetry.
    mu, mus, s0w, s2w : (B,) arrays
        Optics of the bands and the weights of the two fields.
    speed_max : float
        Fastest group speed, m/ns.
    maximum : float
        :math:`u_{max}` of the time grid.
    hit_charge, miss_charge : (I, J, 2, 10) arrays
        Charge tables of the two branches.
    hit_cdf, miss_cdf : arrays
        Profiles, ``(I, J, K, 2, 10)``, or ``(I, J, 2, 10, K)`` with
        ``time_major``.
    hit_integral, miss_integral : (I, J, K, 2, 10) arrays
        Primitives :math:`I/w` of the profiles.
    quadratic_time : bool
        Deposit the quadratic panels when their bound allows.
    sinh_u, quadratic_a, quadratic_b, quadratic_tv : (K,) or (K - 1,) arrays
        The panels (:func:`lighthit.receiver_time.quadratic_rule`).
    time_major : bool
        Layout of the profiles; the time-contiguous one lets the inner
        loop run over the nodes without changing the order of the sums.
    prepared : tuple, optional
        Cells and scales from :func:`charge_and_time_bounds`.

    Returns
    -------
    GroupSum

    Example
    -------
    Tables of ones and a profile rising linearly in :math:`u`: the charge
    is the scale :math:`\mu_s e^{-\mu_t(r - R)}/r` and the bins hold it:

    >>> log_radii = np.log(np.array([2.0, 4.0]))
    >>> moments = np.zeros((1, 2, 10))
    >>> moments[0, 0, 0] = 1.0
    >>> profile = np.broadcast_to(np.linspace(0.0, 1.0, 5)[:, None, None], (2, 33, 5, 2, 10))
    >>> result = sum_groups(radii=np.array([3.0]), angles=np.array([0.5]), clocks=np.zeros(1),
    ...     spreads=np.zeros(1), moments=moments, edges=np.array([0.0, 20.0, 40.0, 1000.0]),
    ...     log_radii=log_radii, R=0.216, g=0.9, mu=np.array([0.1]), mus=np.array([0.02]),
    ...     s0w=np.ones(1), s2w=np.zeros(1), speed_max=0.22, maximum=4.0, hit_charge=np.ones((2, 9, 2, 10)),
    ...     hit_cdf=np.ones((2, 9, 5, 2, 10)), hit_integral=np.zeros((2, 9, 5, 2, 10)),
    ...     miss_charge=np.ones((2, 33, 2, 10)), miss_cdf=np.ascontiguousarray(profile),
    ...     miss_integral=np.zeros((2, 33, 5, 2, 10)), quadratic_time=False, sinh_u=np.zeros(5),
    ...     quadratic_a=np.zeros(4), quadratic_b=np.zeros(4), quadratic_tv=np.zeros(4))
    >>> round(result.charge, 9), round(float(result.bins.sum()), 9)
    (0.005046626, 0.005046626)
    """
    charge = 0.
    bins = np.zeros(max(0, len(edges) - 1))
    scale = np.empty(2)
    guards = 0
    nodes = hit_cdf.shape[-1] if time_major else hit_cdf.shape[2]
    scalar_cdf = np.empty(nodes)
    scalar_integral = np.empty(nodes)
    coefficients = np.empty((2, MOMENTS))
    for group in range(len(radii)):
        r = radii[group]
        theta = angles[group]
        if (not math.isfinite(r) or r <= R or not 0 <= theta <= math.pi
                or (prepared is None and (math.log(r) < log_radii[0] or math.log(r) > log_radii[-1]))):
            raise ValueError('pencil geometry outside the first-entry Q1 atlas')

        # 1-2. cell and scale
        if prepared is None:
            hit, i, j, fr, fa, front, width = atlas_cell(r, theta, R, log_radii, hit_charge.shape[1],
                                                         miss_charge.shape[1], g, speed_max)
            scale[:] = _spectral_scale(r, R, mu, mus, s0w, s2w)
        else:
            indices, values = prepared
            hit = indices[group, 0] != 0
            i = indices[group, 1]
            j = indices[group, 2]
            fr = values[group, 0]
            fa = values[group, 1]
            front = values[group, 2]
            width = values[group, 3]
            scale[0] = values[group, 4]
            scale[1] = values[group, 5]
        q = hit_charge if hit else miss_charge
        c = hit_cdf if hit else miss_cdf
        primitive = hit_integral if hit else miss_integral
        scalar_cdf[:] = 0.
        scalar_integral[:] = 0.

        # 3. charge: sum over fields and moments of c_fm q_fm
        local_charge = 0.
        for field in range(2):
            for m in range(MOMENTS):
                coefficient = moments[group, field, m] * scale[field]
                coefficients[field, m] = coefficient
                if coefficient == 0.:
                    continue
                value = ((1 - fr) * ((1 - fa) * q[i, j, field, m] + fa * q[i, j + 1, field, m])
                         + fr * ((1 - fa) * q[i + 1, j, field, m] + fa * q[i + 1, j + 1, field, m]))
                charge += coefficient * value
                local_charge += coefficient * value
        if not len(edges):
            continue
        if outside_time_window(clocks[group], spreads[group], front, width, maximum, edges):
            continue

        # 4. one profile per group; the primitive only for a window wider
        # than the shortest panel, w du
        need_integral = not quadratic_time and spreads[group] > width * maximum / (len(scalar_cdf) - 1)
        if time_major:
            # independent time lanes: the sum over the moments keeps its order
            for field in range(2):
                for m in range(MOMENTS):
                    coefficient = coefficients[field, m]
                    if coefficient == 0.:
                        continue
                    for k in range(nodes):
                        scalar_cdf[k] += coefficient * (
                            (1 - fr) * ((1 - fa) * c[i, j, field, m, k] + fa * c[i, j + 1, field, m, k])
                            + fr * ((1 - fa) * c[i + 1, j, field, m, k] + fa * c[i + 1, j + 1, field, m, k]))
            if need_integral:
                for k in range(nodes):
                    value = 0.
                    for field in range(2):
                        for m in range(MOMENTS):
                            coefficient = coefficients[field, m]
                            if coefficient != 0.:
                                value += coefficient * _bilinear(primitive, i, j, k, field, m, fr, fa)
                    scalar_integral[k] = value
        else:
            for k in range(nodes):
                value = 0.
                antiderivative = 0.
                for field in range(2):
                    for m in range(MOMENTS):
                        coefficient = coefficients[field, m]
                        if coefficient != 0.:
                            value += coefficient * _bilinear(c, i, j, k, field, m, fr, fa)
                            if need_integral:
                                antiderivative += coefficient * _bilinear(primitive, i, j, k, field, m, fr, fa)
                scalar_cdf[k] = value
                scalar_integral[k] = antiderivative

        # quadratic panels when their bound allows
        if quadratic_time:
            error = 0.
            for k in range(len(scalar_cdf) - 1):
                error += abs(scalar_cdf[k + 1] - scalar_cdf[k]) * quadratic_tv[k]
            if error <= np.max(quadratic_tv) * abs(local_charge):
                deposit_cdf(scalar_cdf, clocks[group], spreads[group], front, width, edges, sinh_u,
                            quadratic_a, quadratic_b, bins)
                continue
            guards += 1
            for k in range(len(scalar_cdf)):
                value = 0.
                for field in range(2):
                    for m in range(MOMENTS):
                        value += coefficients[field, m] * _bilinear(primitive, i, j, k, field, m, fr, fa)
                scalar_integral[k] = value

        # the profile at every edge
        previous = cdf_at_edge(edges[0], clocks[group], spreads[group], front, width, maximum,
                               scalar_cdf, scalar_integral)
        for b in range(len(bins)):
            value = cdf_at_edge(edges[b + 1], clocks[group], spreads[group], front, width, maximum,
                                scalar_cdf, scalar_integral)
            bins[b] += value - previous
            previous = value
    return GroupSum(charge, bins, guards)


@njit(cache=True, nogil=True)
def charge_groups(radii: np.ndarray, angles: np.ndarray, moments: np.ndarray, log_radii: np.ndarray,
                  R: float, g: float, mu: np.ndarray, mus: np.ndarray, s0w: np.ndarray, s2w: np.ndarray,
                  speed_max: float, hit_charge: np.ndarray, miss_charge: np.ndarray) -> np.ndarray:
    r"""Charge of every group, without the time tables (step 3; for screening).

    Parameters
    ----------
    radii, angles, moments, log_radii, R, g, mu, mus, s0w, s2w, speed_max
        As in :func:`sum_groups`.
    hit_charge, miss_charge : (I, J, 2, 10) arrays
        Charge tables.

    Returns
    -------
    (G,) array
        Charges, without the OM area.

    Example
    -------
    Tables of ones give the scale :math:`\mu_s e^{-\mu_t(r - R)}/r`:

    >>> log_radii = np.log(np.array([2.0, 4.0]))
    >>> moments = np.zeros((1, 2, 10))
    >>> moments[0, 0, 0] = 1.0
    >>> charge_groups(radii=np.array([3.0]), angles=np.array([0.5]), moments=moments, log_radii=log_radii,
    ...     R=0.216, g=0.9, mu=np.array([0.1]), mus=np.array([0.02]), s0w=np.ones(1), s2w=np.zeros(1),
    ...     speed_max=0.22, hit_charge=np.ones((2, 9, 2, 10)),
    ...     miss_charge=np.ones((2, 33, 2, 10))).round(9).tolist()
    [0.005046626]
    """
    charges = np.zeros(len(radii))
    for group in range(len(radii)):
        r = radii[group]
        theta = angles[group]
        if r <= R or math.log(r) < log_radii[0] or math.log(r) > log_radii[-1]:
            raise ValueError('pencil geometry outside the first-entry Q1 atlas')
        hit, i, j, fr, fa, _, _ = atlas_cell(r, theta, R, log_radii, hit_charge.shape[1],
                                             miss_charge.shape[1], g, speed_max)
        q = hit_charge if hit else miss_charge
        scale = _spectral_scale(r, R, mu, mus, s0w, s2w)
        for field in range(2):
            for m in range(MOMENTS):
                coefficient = moments[group, field, m] * scale[field]
                value = ((1 - fr) * ((1 - fa) * q[i, j, field, m] + fa * q[i, j + 1, field, m])
                         + fr * ((1 - fa) * q[i + 1, j, field, m] + fa * q[i + 1, j + 1, field, m]))
                charges[group] += coefficient * value
    return charges


@njit(cache=True, nogil=True)
def charge_and_time_bounds(radii: np.ndarray, angles: np.ndarray, moments: np.ndarray,
                           log_radii: np.ndarray, R: float, g: float, mu: np.ndarray, mus: np.ndarray,
                           s0w: np.ndarray, s2w: np.ndarray, speed_max: float, hit_charge: np.ndarray,
                           miss_charge: np.ndarray, hit_error: np.ndarray,
                           miss_error: np.ndarray) -> ChargeBounds:
    r"""Charge and the bound of the coarse time grid of every group (steps 3, 5).

    The bound is :math:`\sum_{f,m} |c_{fm}|\,e_{fm}`, :math:`e` the stored
    total variation of the difference between the coarse and the fine
    profile (:class:`lighthit.receiver_first_adaptive.AdaptiveFirstEntry`),
    interpolated like the charge. A positive clock window cannot raise it.

    Parameters
    ----------
    radii, angles, moments, log_radii, R, g, mu, mus, s0w, s2w, speed_max
        As in :func:`sum_groups`.
    hit_charge, miss_charge, hit_error, miss_error : (I, J, 2, 10) arrays
        Charge tables and their time-grid errors.

    Returns
    -------
    ChargeBounds

    Example
    -------
    A negative coefficient gives a negative charge and a positive bound:

    >>> log_radii = np.log(np.array([2.0, 4.0]))
    >>> moments = np.zeros((1, 2, 10))
    >>> moments[0, 0, 0] = 1.0
    >>> result = charge_and_time_bounds(radii=np.array([3.0]), angles=np.array([0.5]), moments=-moments,
    ...     log_radii=log_radii, R=0.216, g=0.9, mu=np.array([0.1]), mus=np.array([0.02]), s0w=np.ones(1),
    ...     s2w=np.zeros(1), speed_max=0.22, hit_charge=np.ones((2, 9, 2, 10)),
    ...     miss_charge=np.ones((2, 33, 2, 10)), hit_error=np.ones((2, 9, 2, 10)),
    ...     miss_error=np.ones((2, 33, 2, 10)))
    >>> result.charges.round(9).tolist(), result.bounds.round(9).tolist()
    ([-0.005046626], [0.005046626])
    """
    charges = np.zeros(len(radii))
    bounds = np.zeros(len(radii))
    indices = np.empty((len(radii), 3), np.int64)
    values = np.empty((len(radii), 6))
    for group in range(len(radii)):
        r = radii[group]
        theta = angles[group]
        if r <= R or math.log(r) < log_radii[0] or math.log(r) > log_radii[-1]:
            raise ValueError('pencil geometry outside the first-entry Q1 atlas')
        hit, i, j, fr, fa, front, width = atlas_cell(r, theta, R, log_radii, hit_charge.shape[1],
                                                     miss_charge.shape[1], g, speed_max)
        q = hit_charge if hit else miss_charge
        e = hit_error if hit else miss_error
        scale = _spectral_scale(r, R, mu, mus, s0w, s2w)
        indices[group, 0] = int(hit)
        indices[group, 1] = i
        indices[group, 2] = j
        values[group, 0] = fr
        values[group, 1] = fa
        values[group, 2] = front
        values[group, 3] = width
        values[group, 4] = scale[0]
        values[group, 5] = scale[1]
        for field in range(2):
            for m in range(MOMENTS):
                coefficient = moments[group, field, m] * scale[field]
                value = ((1 - fr) * ((1 - fa) * q[i, j, field, m] + fa * q[i, j + 1, field, m])
                         + fr * ((1 - fa) * q[i + 1, j, field, m] + fa * q[i + 1, j + 1, field, m]))
                bound = ((1 - fr) * ((1 - fa) * e[i, j, field, m] + fa * e[i, j + 1, field, m])
                         + fr * ((1 - fa) * e[i + 1, j, field, m] + fa * e[i + 1, j + 1, field, m]))
                charges[group] += coefficient * value
                bounds[group] += abs(coefficient) * bound
    return ChargeBounds(charges, bounds, (indices, values))
