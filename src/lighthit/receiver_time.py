r"""Time bins of order 1 from a cumulative arrival profile on a sinh time grid.

Why
---
The order-1 tables of the glass (:mod:`lighthit.receiver_first_atlas`) store
for every pencil geometry the cumulative arrival profile :math:`F` (the
charge that has entered the glass by a time) on a grid uniform in
:math:`u = \operatorname{asinh}((t - t_f)/w)`, linear in :math:`u` between
the nodes. Reading :math:`F` at every bin edge costs one ``asinh`` per edge
and group; a route sums millions of groups. Here every panel of the grid is
put into the bins it overlaps with a quadratic in time that has a known
error bound, and a greedy rule decides which groups may use it.

Notation
--------
=====================  ==============================  ====================
symbol                 name in the code                unit
=====================  ==============================  ====================
:math:`u_j`            node ``j`` of the time grid,    1
                       :math:`u_j = j\,\Delta u`
:math:`s_j`            ``sinh_u[j]``,                  1
                       :math:`\sinh u_j`
:math:`t_f`            ``front``, earliest arrival     ns
:math:`w`              ``width``, time scale           ns
:math:`t_e`            ``clock``, emission clock       ns
:math:`\Delta t`       ``spread``, width of a uniform  ns
                       clock window
:math:`F_j`            ``cdf[j]``, cumulative charge   charge
                       at :math:`u_j`
:math:`x`              time inside a panel,            1
                       normalised to [0, 1]
:math:`A_j,\ B_j`      ``linear``, ``quadratic``       1
                       coefficients of panel ``j``
:math:`V_j`            ``total_variation[j]``          1
=====================  ==============================  ====================

Method
------
Panel :math:`j` spans the times
:math:`t \in [t_f + w s_j,\ t_f + w s_{j+1}]` and carries the charge
:math:`F_{j+1} - F_j`.

1. **Quadratic panels** (:func:`quadratic_rule`). Inside the panel, with
   :math:`x = (t - t_f - w s_j)/(w (s_{j+1} - s_j))`, the stored profile
   (linear in :math:`u`) reaches the fraction

   .. math::
       y(x) = \frac{\operatorname{asinh}(s_j + (s_{j+1} - s_j)\,x) - u_j}
                   {\Delta u}

   of the panel charge. It is replaced by :math:`A_j x + B_j x^2` with
   :math:`y(0) = 0`, :math:`y(1) = 1` and the same value at the middle of the
   panel in time, :math:`y(\tfrac12) = m_j`:

   .. math::
       A_j = 4 m_j - 1, \qquad B_j = 2 - 4 m_j .

   The bound :math:`V_j` is the total variation of the error
   :math:`e(x) = y(x) - A_j x - B_j x^2` on [0, 1]. Bins cut the panel
   anywhere, and a clock window is a positive average, so for every set of
   disjoint bins the error of the panel is at most
   :math:`|F_{j+1} - F_j|\, V_j`.
2. **Deposition** (:func:`deposit_cdf`): each panel charge goes into the
   bins it overlaps, with the quadratic, averaged over the clock window
   (:func:`panel_cdf`).
3. **Levels** (:func:`time_levels`): every group of pencils has a bound of
   its bins for the coarse and for the fine time grid; the groups with the
   largest bounds are moved to the fine grid and then to the exact lookup
   until the sum of the bounds fits the budget.

The exact lookup (the stored profile at every edge) is
:func:`lighthit._receiver_first_lookup.cdf_at_edge`. Measurements of the
time grids: ``docs/order1.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import NamedTuple

import numpy as np
from numba import njit
from numba.extending import register_jitable

#: A root of the quartic of :func:`quadratic_rule` with an imaginary part
#: below this is taken as real. The coefficients of the quartic are of order
#: one; ``numpy.polynomial.polynomial.polyroots`` finds a double root with an
#: imaginary part of about the square root of the round-off, 1e-8.
REAL_ROOT_IMAGINARY = 1e-8

#: Round-off allowance of the bound :math:`V_j`, in units of the machine
#: epsilon times :math:`(1 + |u_j| + |u_{j+1}|)/\Delta u`: the error
#: :math:`e(x)` is a difference of numbers of order :math:`u/\Delta u`.
ROUNDOFF_EPSILONS = 128


@dataclass(frozen=True)
class QuadraticPanels:
    """Quadratic panels of a sinh time grid (:func:`quadratic_rule`).

    Attributes
    ----------
    sinh_u : (J + 1,) array
        :math:`s_j = \\sinh u_j` at the nodes.
    linear, quadratic : (J,) arrays
        :math:`A_j` and :math:`B_j` of every panel.
    total_variation : (J,) array
        :math:`V_j`, the bound of the error per unit panel charge.
    monotone : bool
        Whether every panel quadratic increases on [0, 1] and every
        :math:`V_j` is finite; only then may the panels be deposited.
    """
    sinh_u: np.ndarray
    linear: np.ndarray
    quadratic: np.ndarray
    total_variation: np.ndarray
    monotone: bool


class TimeLevels(NamedTuple):
    """Time grid of every group (:func:`time_levels`).

    Attributes
    ----------
    level : (G,) int8 array
        0: coarse grid, quadratic panels; 1: fine grid, quadratic panels;
        2: fine grid, exact lookup.
    remaining : float
        Sum of the bounds of the chosen levels, at least 0.
    """
    level: np.ndarray
    remaining: float


class GreedyCount(NamedTuple):
    """Result of :func:`greedy_count`.

    Attributes
    ----------
    count : int
        Number of leading values subtracted.
    remaining : float
        What is left after them.
    """
    count: int
    remaining: float


# ---------------------------------------------------------------------------
# 1. Quadratic panels
# ---------------------------------------------------------------------------

@lru_cache(maxsize=16)
def quadratic_rule(nodes: int, maximum: float) -> QuadraticPanels:
    r"""Quadratic panels of the grid :math:`u_j = j\,u_{max}/(J)` and their error bounds.

    For panel :math:`j`, with :math:`\Delta s = s_{j+1} - s_j`, the midpoint
    value is :math:`m_j = (\operatorname{asinh}((s_j + s_{j+1})/2) - u_j)/\Delta u`
    and :math:`A_j = 4m_j - 1`, :math:`B_j = 2 - 4m_j` (module docstring).
    The quadratic increases on [0, 1] if :math:`A_j \ge 0` and
    :math:`A_j + 2B_j \ge 0`.

    The error :math:`e(x) = y(x) - A_j x - B_j x^2` has its extrema where
    :math:`y'(x) = A_j + 2B_j x`. With
    :math:`y'(x) = (\Delta s/\Delta u)/\sqrt{1 + (s_j + \Delta s\,x)^2}`,
    squaring gives the quartic

    .. math::
        (A_j + 2B_j x)^2\,\big(1 + (s_j + \Delta s\, x)^2\big)
        - (\Delta s/\Delta u)^2 = 0 .

    Its real roots in (0, 1) with :math:`A_j + 2B_j x > 0` (squaring adds
    roots of the wrong sign) and the ends 0, 1 cut [0, 1] into pieces on
    which :math:`e` is monotone, so the total variation is the sum of
    :math:`|e|` differences between them, plus the round-off allowance
    ``ROUNDOFF_EPSILONS``.

    Parameters
    ----------
    nodes : int
        Number of nodes :math:`J + 1` of the grid.
    maximum : float
        Last node :math:`u_{max}`.

    Returns
    -------
    QuadraticPanels
        :math:`s_j`, :math:`A_j`, :math:`B_j`, :math:`V_j` and whether the
        panels are monotone.

    Notes
    -----
    The result is cached: the tables of one route use a few grids.
    ``tests/test_receiver_time.py`` checks :math:`V_j` against the error on a
    501-point grid in every panel of three grids.

    Example
    -------
    >>> panels = quadratic_rule(17, 4.0)
    >>> bool(panels.monotone), bool(np.all(panels.linear + panels.quadratic == 1.0))
    (True, True)
    """
    u = np.linspace(0., maximum, nodes)
    sinh_u = np.sinh(u)
    linear = np.empty(nodes - 1)
    quadratic = np.empty(nodes - 1)
    total_variation = np.empty(nodes - 1)
    monotone = True
    for j in range(nodes - 1):
        du = u[j + 1] - u[j]
        sinh_step = sinh_u[j + 1] - sinh_u[j]

        # quadratic through y(0) = 0, y(1) = 1 and y(1/2) = m
        midpoint = (np.arcsinh((sinh_u[j] + sinh_u[j + 1]) / 2) - u[j]) / du
        A = 4 * midpoint - 1
        B = 2 - 4 * midpoint
        linear[j] = A
        quadratic[j] = B
        monotone = monotone and A >= 0 and A + 2 * B >= 0

        # extrema of e(x): (A + 2Bx)^2 (1 + (s + x sinh_step)^2) - (sinh_step/du)^2 = 0, s = sinh u_j
        coefficients = np.polynomial.polynomial.polymul(
            [A * A, 4 * A * B, 4 * B * B],
            [1 + sinh_u[j] * sinh_u[j], 2 * sinh_u[j] * sinh_step, sinh_step * sinh_step])
        coefficients[0] -= (sinh_step / du) ** 2
        roots = np.polynomial.polynomial.polyroots(coefficients)
        interior = sorted(float(x.real) for x in roots
                          if abs(x.imag) < REAL_ROOT_IMAGINARY and 0 < x.real < 1
                          and A + 2 * B * x.real > 0)

        # total variation of e between the monotone pieces
        x = np.array([0., *interior, 1.])
        error = (np.arcsinh(sinh_u[j] + sinh_step * x) - u[j]) / du - (A * x + B * x * x)
        roundoff = (ROUNDOFF_EPSILONS * np.finfo(float).eps
                    * (1 + abs(u[j]) + abs(u[j + 1])) / du)
        total_variation[j] = abs(np.diff(error)).sum() + roundoff
    return QuadraticPanels(sinh_u=sinh_u, linear=linear, quadratic=quadratic,
                           total_variation=total_variation,
                           monotone=bool(monotone and np.isfinite(total_variation).all()))


# ---------------------------------------------------------------------------
# 2. Deposition
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def panel_cdf(t: float, start: float, h: float, spread: float, A: float, B: float) -> float:
    r"""Fraction of a panel charge that has arrived by the time ``t``.

    Without a clock window, with :math:`y = \min(1, \max(0, (t - t_0)/h))`,

    .. math:: P(t) = A y + B y^2 .

    A uniform clock window of width :math:`\Delta t` averages :math:`P`
    over :math:`[t - \Delta t/2,\ t + \Delta t/2]`. With
    :math:`\xi = t - t_0` and the part :math:`[l, l + d]` of the window inside
    the panel, the mean of :math:`\xi` over it is :math:`l + d/2` and that of
    :math:`\xi^2` is :math:`l^2 + l d + d^2/3`, so

    .. math::
        \bar P(t) = \frac{d}{\Delta t}\left[\frac{A}{h}\Big(l + \frac d2\Big)
        + \frac{B}{h^2}\Big(l^2 + l d + \frac{d^2}{3}\Big)\right]
        + \frac{\text{part of the window after the panel}}{\Delta t} .

    A window inside the panel gives
    :math:`A\,\xi/h + B\,(\xi^2/h^2 + \Delta t^2/(12 h^2))`.

    Parameters
    ----------
    t : float
        Time, ns.
    start : float
        Start :math:`t_0` of the panel, ns.
    h : float
        Duration of the panel, ns.
    spread : float
        Width :math:`\Delta t` of the clock window, ns; 0 for none.
    A, B : float
        Coefficients of the panel.

    Returns
    -------
    float
        :math:`P(t)` or :math:`\bar P(t)`, between 0 and 1.

    Example
    -------
    >>> round(panel_cdf(t=0.5, start=0.0, h=1.0, spread=0.0, A=0.5, B=0.5), 6)
    0.375
    """
    x = t - start
    if spread == 0.:
        y = min(1., max(0., x / h))
        return A * y + B * y * y
    lo = x - spread / 2
    hi = x + spread / 2
    if hi <= 0:
        return 0.
    if lo >= h:
        return 1.
    if lo >= 0 and hi <= h:
        y = x / h
        return A * y + B * (y * y + spread * spread / (12 * h * h))
    low = max(lo, 0.)
    high = min(hi, h)
    width = max(0., high - low)
    value = width / spread * (A / h * (low + width / 2)
                              + B / (h * h) * (low * low + low * width + width * width / 3))
    return value + max(0., hi - max(lo, h)) / spread


@njit(cache=True, nogil=True)
def deposit_cdf(cdf: np.ndarray, clock: float, spread: float, front: float, width: float, edges: np.ndarray,
                sinh_u: np.ndarray, A: np.ndarray, B: np.ndarray, bins: np.ndarray) -> None:
    r"""Add the panel charges of one cumulative profile into time bins.

    Panel :math:`j` starts at :math:`t_0 = t_e + t_f + w s_j`, lasts
    :math:`h = w (s_{j+1} - s_j)` and carries :math:`F_{j+1} - F_j`. With the
    clock window it reaches the times
    :math:`[t_0 - \Delta t/2,\ t_0 + h + \Delta t/2]`. A panel inside one
    bin goes into it whole; otherwise bin :math:`b` receives
    :math:`(F_{j+1} - F_j)\,(\bar P(e_{b+1}) - \bar P(e_b))` (:func:`panel_cdf`).
    The panels move forward in time, so the first and last bins they reach
    are found by two pointers that only move forward.

    The charge of all panels is kept: nothing is cut at a tail or
    normalised.

    Parameters
    ----------
    cdf : (J + 1,) array
        :math:`F_j` of one group.
    clock, spread : float
        :math:`t_e` and :math:`\Delta t`, ns.
    front, width : float
        :math:`t_f` and :math:`w`, ns.
    edges : (E,) array
        Increasing bin edges, ns.
    sinh_u, A, B : arrays
        The quadratic panels (:func:`quadratic_rule`).
    bins : (E - 1,) array
        Bins, added to in place.

    Returns
    -------
    None

    Example
    -------
    >>> panels = quadratic_rule(5, 2.0)
    >>> bins = np.zeros(3)
    >>> deposit_cdf(cdf=np.linspace(0, 1, 5), clock=0.0, spread=0.0, front=1.0, width=1.0,
    ...     edges=np.array([0.0, 2.0, 3.0, 10.0]), sinh_u=panels.sinh_u, A=panels.linear,
    ...     B=panels.quadratic, bins=bins)
    >>> float(round(bins.sum(), 12))
    1.0
    """
    bin_count = len(bins)
    left = 0
    right = 0
    for j in range(len(cdf) - 1):
        mass = cdf[j + 1] - cdf[j]
        if mass == 0:
            continue
        start = clock + front + width * sinh_u[j]
        h = width * (sinh_u[j + 1] - sinh_u[j])
        lower = start - spread / 2
        upper = start + h + spread / 2
        if upper <= edges[0]:
            continue
        if lower >= edges[-1]:
            break

        # first and last bin the panel reaches
        while left < bin_count - 1 and edges[left + 1] <= lower:
            left += 1
        right = max(right, left)
        while right < bin_count - 1 and edges[right + 1] < upper:
            right += 1

        # the whole panel in one bin
        if left == right and edges[left] <= lower and upper <= edges[right + 1]:
            bins[left] += mass
            continue

        # the panel cut by the bin edges
        previous = panel_cdf(edges[left], start, h, spread, A[j], B[j])
        for b in range(left, right + 1):
            value = panel_cdf(edges[b + 1], start, h, spread, A[j], B[j])
            bins[b] += mass * (value - previous)
            previous = value


# ---------------------------------------------------------------------------
# 3. Levels
# ---------------------------------------------------------------------------

@njit(cache=True)
def group_sum(values: np.ndarray) -> float:
    r"""Sum group charges or error bounds in the pairwise order of a contiguous float64 reduction.

    The sequence splits at multiples of eight until at most
    128 remain. The eight partial sums of a leaf combine in pairs. A stack
    holds the end of each right half and the sum of its left half.

    >>> group_sum(np.arange(200., dtype=np.float64))
    19900.0
    """
    ends = np.empty(64, np.int64)
    left = np.empty(64)
    start = 0
    stop = len(values)
    depth = 0
    while True:
        while stop - start > 128:
            ends[depth] = stop
            depth += 1
            stop = start + (stop - start) // 16 * 8
        value = 0.
        if stop - start >= 8:
            a, b, c, d = values[start:start + 4]
            e, f, g, h = values[start + 4:start + 8]
            start += 8
            while start + 8 <= stop:
                a += values[start]
                b += values[start + 1]
                c += values[start + 2]
                d += values[start + 3]
                e += values[start + 4]
                f += values[start + 5]
                g += values[start + 6]
                h += values[start + 7]
                start += 8
            value = ((a + b) + (c + d)) + ((e + f) + (g + h))
        for i in range(start, stop):
            value += values[i]
        start = stop
        while depth and ends[depth - 1] == stop:
            depth -= 1
            value = left[depth] + value
        if not depth:
            return value
        left[depth - 1] = value
        stop = ends[depth - 1]


@register_jitable
def greedy_count(values: np.ndarray, remaining: float, budget: float) -> GreedyCount:
    r"""How many leading values must be subtracted from ``remaining`` to reach ``budget``.

    The subtractions :math:`R_k = R_{k-1} - v_k` run in the given order
    and stop at the first :math:`R_k \le` ``budget``.

    Parameters
    ----------
    values : (N,) array
        Values to subtract, in order.
    remaining : float
        :math:`R_0`.
    budget : float
        Target.

    Returns
    -------
    GreedyCount
        The number :math:`k` (all values if the target is not reached) and
        :math:`R_k`.

    Example
    -------
    >>> greedy_count(values=np.array([0.5, 0.25, 0.125]), remaining=1.0, budget=0.3)
    GreedyCount(count=2, remaining=0.25)
    """
    for i in range(len(values)):
        remaining -= float(values[i])
        if remaining <= budget:
            return GreedyCount(i + 1, remaining)
    return GreedyCount(len(values), remaining)


def time_levels(coarse: np.ndarray, fine: np.ndarray, budget: float) -> TimeLevels:
    r"""Choose for every group the coarse grid, the fine grid or the exact lookup.

    Every group starts on the coarse grid; the bins then err by at most
    :math:`\sum_g c_g`, with ``coarse`` :math:`c_g` and ``fine``
    :math:`f_g` the bounds of group :math:`g` on the two grids (the exact
    lookup has none). While the sum exceeds the budget,

    1. groups move to the fine grid in the order of their gain
       :math:`c_g - f_g`, largest first (only groups that gain);
    2. then groups move to the exact lookup in the order of their present
       bound, largest first.

    Parameters
    ----------
    coarse, fine : (G,) arrays
        Bounds of the bins' L1 error of every group, charge units.
    budget : float
        Allowed sum of the bounds; 0 sends every group to the exact lookup.

    Returns
    -------
    TimeLevels
        The level of every group and the remaining sum of bounds.

    Example
    -------
    >>> levels = time_levels(np.array([1.0, 0.1]), np.array([0.2, 0.05]), 0.5)
    >>> levels.level.tolist(), round(levels.remaining, 6)
    ([1, 0], 0.3)
    """
    choice, _ = choose_levels(np.asarray(coarse, float), np.asarray(fine, float), budget)
    return choice


@register_jitable
def choose_levels(coarse, fine, budget):
    """Return the time levels and whether the budget splits a tie.

    The gains and budget are in charge units. Equal gains can be ordered
    differently by different sorts. A split tie calls for the scalar
    ordering of time_levels.

    >>> choose_levels(np.ones(3), np.zeros(3), 2.)[1]
    True
    """
    if budget == 0:
        return TimeLevels(np.full(len(coarse), 2, np.int8), 0.), False
    level = np.zeros(len(coarse), np.int8)
    remaining = group_sum(coarse)
    tied = False

    # 1. fine grid for the largest gains
    if remaining > budget:
        gain = coarse - fine
        order = np.argsort(gain)[::-1]
        order = order[gain[order] > 0.]
        values = gain[order]
        count, remaining = greedy_count(values, remaining, budget)
        level[order[:count]] = 1
        tied = bool(0 < count < len(values) and values[count - 1] == values[count])

    # 2. exact lookup for the largest remaining bounds
    if remaining > budget:
        current = np.where(level == 0, coarse, fine)
        order = np.argsort(current)[::-1]
        values = current[order]
        count, remaining = greedy_count(values, remaining, budget)
        level[order[:count]] = 2
        tied = bool(0 < count < len(values) and values[count - 1] == values[count])
    return TimeLevels(level, max(0., remaining)), tied
