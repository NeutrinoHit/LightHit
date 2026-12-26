r"""Steps of wide direction spread put into cells for order 0.

Why
---
The direct ring (:mod:`lighthit.direct_ring`) takes every step of an event at
every OM, so its time grows with the energy of a shower: 16 million Geant4
rows of an electron of 10 TeV. Most of these steps belong to slow electrons
that scatter strongly inside one step. The cone of such a step is spread over
an angle :math:`\sigma` of 1 to 30 degrees, and its light on an OM is the same
if the direction, the cone angle or the position moves by a small part of
:math:`\sigma`. Steps that agree to that accuracy shine as one. The number of
such cells stops growing with the energy, and so does the time of order 0.

Notation
--------
===========================  =========================  ====================================
symbol                       name in the code           meaning
===========================  =========================  ====================================
:math:`\hat d_i,\ \kappa_i`  ``direction``, ``kappa``   mean direction of step :math:`i` and its vMF concentration
:math:`\sigma_i`             ``sigma_rad``              transverse spread of its direction, rad
:math:`c_{0,i},\ c_{2,i}`    ``c0``, ``c2``             light coefficients of the step, nm
:math:`\mathbf m_i,\ t_i`    ``middle``, ``time``       its midpoint, m, and midpoint time, ns
:math:`\theta_i`             ``cone``                   cone angle at the smallest index, rad
:math:`r_i`                  ``nearest_om_m``           distance to the nearest OM, m
:math:`f`                    ``angle_share``            largest size of a cell in units of :math:`\sigma`
:math:`r'(\kappa)`           ``mean_cosine``            mean cosine of the vMF distribution
===========================  =========================  ====================================

Method
------
:func:`wide_steps_in_cells` reads as these steps.

1. **Which steps** (:func:`step_cell_codes`). A step goes into a cell when
   its spread exceeds ``smallest_sigma_deg``, its whole wavelength band
   radiates (:math:`\beta n_{min} > 1`) and it is shorter than its cell. Every
   other step stays as it is.
2. **Cell of a step.** Steps share a cell when they agree in

   * the class of the spread: :math:`\kappa` within a factor
     :math:`2^{1/2}`; the spread of the class is :math:`\sigma_c`;
   * the direction, on a cubic grid of step :math:`f\sigma_c`;
   * the cone angle :math:`\theta_i`, on a grid of step :math:`f\sigma_c/2`;
   * the position, on a cubic grid of step :math:`h`, the largest power of
     two below :math:`\min(f\sigma_c (r_i - R),\ h_{max})`, :math:`r_i - R`
     the gap to the nearest OM sphere: seen from any point of that sphere the
     cell is then no wider than its direction cell;
   * the time, on a grid of ``time_cell_ns``.

3. **The step that shines for the cell** (:func:`cells_as_steps`). With
   weights :math:`w_i = c_{0,i}`, :math:`W = \sum w_i`,

   .. math::
       \mathbf x = \frac{1}{W}\sum w_i \mathbf m_i, \quad
       t = \frac{1}{W}\sum w_i t_i, \quad
       \beta = \Big(\!-\frac{\sum c_{2,i}}{W}\Big)^{-1/2}, \quad
       R\,\hat d = \frac{1}{W}\sum w_i\, r'(\kappa_i)\,\hat d_i ,

   with the light :math:`W, \sum c_{2,i}` and the concentration
   :math:`\kappa` that solves :math:`r'(\kappa) = R`. The light, the mean
   direction and its spread are those of the steps of the cell, so what is
   lost is of the fourth order in the size of the cell over
   :math:`\sigma`. A cell of one step returns that step.
4. **Use** (``min_reduction``). The cells replace the steps when they are
   fewer by this factor at least; otherwise the steps are returned.

Measured: ``docs/direct-ring.md``, "Cells of the wide steps".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from ._jit import njit, prange

from . import vmf
from .cell_numbering import HASH_MULTIPLIER, HASH_SHIFT, HASH_START, first_seen

if TYPE_CHECKING:
    from ._direct_ring_numba import Steps, Tables

__all__ = ["RingCells", "wide_steps_in_cells", "step_cell_codes", "cells_as_steps", "nearest_om_m"]

#: Classes of the spread per factor of two in :math:`\kappa` (step 2).
CLASSES_PER_OCTAVE = 2.0
#: Code of a step that stays as it is. Two different cells get equal codes with
#: probability :math:`N^2/2^{65}`, 3e-6 for ten million steps.
NO_CELL = 0


@dataclass(frozen=True)
class RingCells:
    r"""Sizes of the cells of the wide steps.

    Attributes
    ----------
    smallest_sigma_deg : float
        Steps of a smaller spread stay as they are, degrees.
    angle_share : float
        :math:`f`, the size of a cell in units of the spread.
    largest_cell_m : float
        :math:`h_{max}`, m.
    time_cell_ns : float
        Size of a cell in time, ns.
    min_reduction : float
        The cells are used when they are fewer than the steps by this factor.
    """
    smallest_sigma_deg: float = 0.5
    angle_share: float = 0.7
    largest_cell_m: float = 0.25
    time_cell_ns: float = 1.0
    min_reduction: float = 1.25

    def __post_init__(self):
        if min(self.smallest_sigma_deg, self.angle_share, self.largest_cell_m, self.time_cell_ns) <= 0:
            raise ValueError("the sizes of the ring cells must be positive")
        if self.min_reduction < 1:
            raise ValueError("min_reduction must be at least 1")


class CellSizes(NamedTuple):
    """:class:`RingCells` as the kernel takes them."""
    smallest_sigma_rad: float
    angle_share: float
    largest_cell_m: float
    time_cell_ns: float


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def wide_steps_in_cells(steps: Steps, tables: Tables, cells: RingCells | None = None) -> Steps:
    """The steps of order 0 with the widely spread ones put into cells (steps 1-4).

    Parameters
    ----------
    steps : lighthit._direct_ring_numba.Steps
        All steps of the source (:func:`lighthit.direct_ring.ring_steps`).
    tables : lighthit._direct_ring_numba.Tables
        Tables of the kernel: the strings and the smallest phase index.
    cells : RingCells, optional
        Sizes of the cells.

    Returns
    -------
    lighthit._direct_ring_numba.Steps
        The steps outside the cells in their order, then the cells in the
        order of their first step; ``steps`` itself when the cells do not
        pay (step 4). Light and mean position are kept:
        ``test_cells_keep_the_light_and_its_centre``.

    Example
    -------
    A thousand equal steps of a wide spread become one:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, example_step, ring_steps, ring_tables
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> one = ring_steps(example_step(kappa=100.0))
    >>> many = type(one)(*[np.repeat(column, 1000, axis=0) for column in one])
    >>> merged = wide_steps_in_cells(many, tables)
    >>> len(merged.c0), round(float(merged.c0[0] / one.c0[0]), 9), round(float(merged.kappa[0]), 6)
    (1, 1000.0, 100.0)
    """
    cells = cells or RingCells()
    # 1-2. the cell of every step
    code = step_cell_codes(steps, tables, CellSizes(np.radians(cells.smallest_sigma_deg), cells.angle_share,
                                                    cells.largest_cell_m, cells.time_cell_ns))
    in_cell = np.flatnonzero(code != NO_CELL)
    if len(steps.c0) < cells.min_reduction * (len(steps.c0) - len(in_cell) + 1):
        # one cell for all of them would still leave too many steps
        return steps
    cell, first = first_seen(code[in_cell, None])
    if len(steps.c0) < cells.min_reduction * (len(steps.c0) - len(in_cell) + len(first)):
        return steps
    # 3. one step per cell
    merged = cells_as_steps(steps, in_cell, cell, first)
    alone = np.flatnonzero(code == NO_CELL)
    return type(steps)(*[np.concatenate((own[alone], new)) for own, new in zip(steps, merged)])


# ---------------------------------------------------------------------------
# Steps 1-2: the cell of a step
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def nearest_om_m(x: float, y: float, z: float, tables: Tables) -> float:
    r"""Distance from a point to the nearest OM, from below, m.

    Per string: the horizontal distance to its line less the largest offset of
    its OMs, and the height difference to the nearest OM of the string
    (bisection of the sorted heights).

    Example
    -------
    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_tables
    >>> tables = ring_tables(example_kernel([[3., 0., 0.], [3., 0., 20.]]), RingConfig())
    >>> nearest_om_m(0., 0., 4., tables)
    5.0
    """
    nearest2 = np.inf
    for s in range(len(tables.string_x_m)):
        across = max(np.hypot(tables.string_x_m[s] - x, tables.string_y_m[s] - y) - tables.string_offset_m[s], 0.0)
        low = tables.string_start[s]
        high = low + tables.string_count[s] - 1
        first, last = low, high
        while low < high:
            middle = (low + high) >> 1
            if tables.om_z_m[middle] < z:
                low = middle + 1
            else:
                high = middle
        along = abs(tables.om_z_m[low] - z)
        if low > first:
            along = min(along, abs(tables.om_z_m[low - 1] - z))
        nearest2 = min(nearest2, across * across + along * along)
    return np.sqrt(nearest2)


@njit(cache=True, nogil=True, inline="always")
def _mixed(code, column: float):
    """The hash ``code`` with one more grid index in it (:mod:`lighthit.cell_numbering`)."""
    code = (code ^ np.uint64(np.int64(np.floor(column)))) * np.uint64(HASH_MULTIPLIER)
    return code ^ (code >> np.uint64(HASH_SHIFT))


@njit(cache=True, nogil=True, parallel=True)
def step_cell_codes(steps: Steps, tables: Tables, sizes: CellSizes) -> np.ndarray:
    r"""64-bit code of the cell of every step, :data:`NO_CELL` for a step that stays (steps 1-2).

    Parameters
    ----------
    steps : lighthit._direct_ring_numba.Steps
    tables : lighthit._direct_ring_numba.Tables
    sizes : CellSizes

    Returns
    -------
    (N,) int64 array

    Example
    -------
    A sharp step has no cell:

    >>> from lighthit.direct_ring import RingConfig, example_kernel, example_step, ring_steps, ring_tables
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> sizes = CellSizes(0.01, 0.5, 0.5, 1.0)
    >>> step_cell_codes(ring_steps(example_step()), tables, sizes).tolist()
    [0]
    """
    codes = np.zeros(len(steps.c0), np.int64)
    for i in prange(len(steps.c0)):
        # 1. a wide spread and a whole band above the threshold
        inverse_index = 1.0 / (steps.beta[i] * tables.n_phase_min)
        if steps.sigma_rad[i] <= sizes.smallest_sigma_rad or inverse_index >= 1.0:
            continue
        # 2. the class of the spread and the angle that it allows
        spread_class = np.floor(CLASSES_PER_OCTAVE * np.log2(steps.kappa[i]))
        angle = sizes.angle_share * min(2.0 ** (-0.5 * spread_class / CLASSES_PER_OCTAVE), 1.0)
        x = steps.start_m[i, 0] + 0.5 * steps.length_m[i] * steps.direction[i, 0]
        y = steps.start_m[i, 1] + 0.5 * steps.length_m[i] * steps.direction[i, 1]
        z = steps.start_m[i, 2] + 0.5 * steps.length_m[i] * steps.direction[i, 2]
        gap_m = nearest_om_m(x, y, z, tables) - tables.radius_m
        if gap_m <= 0.0:
            continue
        widest_m = min(angle * gap_m, sizes.largest_cell_m)
        level = np.floor(np.log2(widest_m))
        cell_m = 2.0 ** level
        if steps.length_m[i] > cell_m:
            continue
        code = _mixed(np.uint64(HASH_START), spread_class)
        code = _mixed(code, level)
        for middle in (x, y, z):
            code = _mixed(code, middle / cell_m)
        for k in range(3):
            code = _mixed(code, steps.direction[i, k] / angle)
        code = _mixed(code, np.arccos(inverse_index) / (0.5 * angle))
        code = _mixed(code, 0.5 * (steps.start_ns[i] + steps.end_ns[i]) / sizes.time_cell_ns)
        codes[i] = max(np.int64(code >> np.uint64(1)), 1)
    return codes


# ---------------------------------------------------------------------------
# Step 3: one step per cell
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def _light_weighted_sums(steps: Steps, chosen: np.ndarray, resultant: np.ndarray, cell: np.ndarray,
                         count: int) -> np.ndarray:
    r"""Sums over the steps of every cell, weights :math:`c_{0,i}` (step 3).

    Columns: :math:`W`, :math:`\sum c_2`, :math:`\sum w\,\mathbf m` (3),
    :math:`\sum w\,t`, :math:`\sum w\,r'\hat d` (3).
    """
    sums = np.zeros((count, 9))
    for j in range(len(chosen)):
        i = chosen[j]
        row = sums[cell[j]]
        light = steps.c0[i]
        row[0] += light
        row[1] += steps.c2[i]
        row[5] += light * 0.5 * (steps.start_ns[i] + steps.end_ns[i])
        for k in range(3):
            row[2 + k] += light * (steps.start_m[i, k] + 0.5 * steps.length_m[i] * steps.direction[i, k])
            row[6 + k] += light * resultant[j] * steps.direction[i, k]
    return sums


def cells_as_steps(steps: Steps, chosen: np.ndarray, cell: np.ndarray, first: np.ndarray) -> Steps:
    r"""The step that shines for every cell (step 3).

    Parameters
    ----------
    steps : lighthit._direct_ring_numba.Steps
        All steps.
    chosen : (K,) int array
        The steps in cells.
    cell : (K,) int array
        Their cells, 0 to ``C - 1``.
    first : (C,) int array
        Position in ``chosen`` of the first step of every cell.

    Returns
    -------
    lighthit._direct_ring_numba.Steps
        ``C`` point steps (zero length and duration); a cell of one step is
        that step with its length.

    Example
    -------
    Two steps of equal light, 0.2 rad apart: the direction is their mean and
    the spread is wider than that of either:

    >>> from lighthit.direct_ring import example_step, ring_steps
    >>> one = ring_steps(example_step(kappa=100.0))
    >>> two = type(one)(*[np.repeat(column, 2, axis=0) for column in one])
    >>> two.direction[:] = [[np.sin(0.1), 0, np.cos(0.1)], [-np.sin(0.1), 0, np.cos(0.1)]]
    >>> cell = cells_as_steps(two, np.arange(2), np.zeros(2, int), np.array([0]))
    >>> cell.direction.round(12).tolist(), bool(cell.kappa[0] < 100)
    ([[0.0, 0.0, 1.0]], True)
    """
    count = len(first)
    sums = _light_weighted_sums(steps, chosen, vmf.mean_cosine(steps.kappa[chosen]), cell, count)
    light, light2 = sums[:, 0], sums[:, 1]
    middle_m, time_ns = sums[:, 2:5] / light[:, None], sums[:, 5] / light
    resultant = sums[:, 6:9] / light[:, None]
    mean_cosine = np.linalg.norm(resultant, axis=1)
    kappa = vmf.kappa_of_spread(1.0 - mean_cosine)
    merged = type(steps)(start_m=middle_m, direction=resultant / mean_cosine[:, None], length_m=np.zeros(count),
                         c0=light, c2=light2, beta=1.0 / np.sqrt(-light2 / light), start_ns=time_ns,
                         end_ns=time_ns.copy(), sigma_rad=np.sqrt(vmf.moments(kappa).transverse_second_moment),
                         kappa=kappa)
    # a cell of one step is that step
    alone = np.bincount(cell, minlength=count) == 1
    for own, new in zip(steps, merged):
        new[alone] = own[chosen[first[alone]]]
    return merged
