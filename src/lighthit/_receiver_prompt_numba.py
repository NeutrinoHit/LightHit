r"""Compiled loop of the grouped order 1: the pencils of a shower read from the glass tables, OM by OM.

Why
---
:func:`lighthit.receiver_prompt.grouped_order1` needs the same four steps at
every OM. Here they run in one compiled loop over the OMs, each OM alone on
its thread, so the answer does not depend on the number of threads. One
unit of light reads one of two sets of tables, and each set has its loop:
:func:`full_spectrum_order1` and :func:`band_order1`.

Notation
--------
=========================  =============================  =======================
symbol                     name in the code               unit
=========================  =============================  =======================
:math:`i`                  group of pencils of an OM      1
:math:`q_i,\ \delta_i`     ``charges``, ``bounds``:       pe/m\ :sup:`2`
                           charge of a group and the
                           bound of the error of its
                           bins on the coarse time grid
:math:`V_c,\ V_f`          ``variation`` of the coarse    1
                           and the fine time table, its
                           largest value
:math:`\delta`             ``budget`` of the bins         pe/m\ :sup:`2`
:math:`\epsilon`           ``Budget.relative``            1
:math:`\delta_{abs}`       ``Budget.absolute``            pe/m\ :sup:`2`
:math:`A`                  ``OMs.areas_m2``               m\ :sup:`2`
=========================  =============================  =======================

Method
------
For every OM:

1. **Groups** (:func:`lighthit._receiver_first_groups.pencil_groups`): the
   pencils seen from the OM, joined where distance, angle and clock agree.
2. **Charge**: the charge of every group from the table and their sum
   :math:`q = \sum_i q_i`.
3. **Time grid** (:func:`lighthit.receiver_time.choose_levels`): each group
   takes the coarse time grid (level 0), the fine one (1) or the exact
   integral on the fine one (2), so that the errors
   :math:`\delta_i + V_c |q_i|` (level 0) and :math:`V_f |q_i|` (level 1)
   stay together within

   .. math::
       \delta = \delta_{abs} + \epsilon\,|q| .

4. **Bins**: the profiles of the groups added on their time grids; charge
   and bins times the area :math:`A`.

The screen of the OMs (:mod:`lighthit._receiver_screening`) has two loops of
its own, :func:`full_spectrum_screen` and :func:`band_screen`.

Numba passes a NamedTuple into a parallel loop only when its fields are
arrays and numbers, so the tables of a unit come as separate tuples. It keeps
no compiled code on disk for a function that takes another function, so each
screen has a loop with its own lookup: a new process then starts without a
compilation (1.7 s for the two on an Apple M4 Pro, 2026-12-22).
See ``docs/prompt.md``.
"""
from typing import NamedTuple

import numpy as np
from ._jit import njit, prange

from ._receiver_band_first import GroupReading, charge_bounds, charge_only, sum_band_groups
from ._receiver_first_groups import (CellGrid, GroupSource, OMPose, ParentPixels, RadialRange, SharedEmission,
                                     SourcePencils, WidthRule, pencil_groups)
from ._receiver_first_lookup import charge_and_time_bounds, charge_groups, sum_groups
from ._receiver_screening import ScreenCharges
from .receiver_time import choose_levels, group_sum

#: Time grid of a group: coarse, fine, exact integral on the fine one (step 3).
COARSE_GRID, FINE_GRID, EXACT_GRID = 0, 1, 2


class OMs(NamedTuple):
    """The OMs: centres (N, 3) in m, unit looks (N, 3), clock origins (N,) in ns, areas (N,) in m²."""
    positions_m: np.ndarray
    looks: np.ndarray
    origins_ns: np.ndarray
    areas_m2: np.ndarray


class Budget(NamedTuple):
    """Error budget of the bins: ``relative`` times the charge and ``absolute`` (T,), pe/m², of each target OM."""
    relative: float
    absolute: np.ndarray


class SpectrumCharge(NamedTuple):
    """Charge tables of the full spectrum with their bounds, and the water of its wavelength nodes.

    ``log_radii`` of m, glass radius ``R`` in m, asymmetry ``g``, extinction ``mu`` and scattering ``mus`` (B,) in
    1/m, spectral weights ``s0w`` and ``s2w`` (B,) in 1/nm, largest group speed in m/ns; ``hit`` for pencils that
    meet the glass, ``miss`` for the others.
    """
    log_radii: np.ndarray
    R: float
    g: float
    mu: np.ndarray
    mus: np.ndarray
    s0w: np.ndarray
    s2w: np.ndarray
    speed_max: float
    hit_charge: np.ndarray
    miss_charge: np.ndarray
    hit_error: np.ndarray
    miss_error: np.ndarray


class SpectrumTime(NamedTuple):
    """One time grid of the full spectrum: its tables and its quadratic panels.

    ``maximum`` is the end of the grid in asinh of the scaled path; ``sinh_u``, ``linear``, ``quadratic`` and
    ``variation`` are the nodes, coefficients and total variation of the panels.
    """
    maximum: float
    hit_charge: np.ndarray
    hit_cdf: np.ndarray
    hit_integral: np.ndarray
    miss_charge: np.ndarray
    miss_cdf: np.ndarray
    miss_integral: np.ndarray
    time_major: bool
    sinh_u: np.ndarray
    linear: np.ndarray
    quadratic: np.ndarray
    variation: np.ndarray


class OMOrder1(NamedTuple):
    """Order 1 of one OM per unit area.

    ``charge`` and ``bins`` (E - 1,) in pe/m²; ``fine_groups`` above level 0, ``exact_groups`` of level 2 and
    ``guards``, groups that the reading itself moved to the exact integral; ``bound`` of the error of the bins and
    its ``budget``, pe/m²; ``split_tie``: the budget ended between groups of equal error.
    """
    charge: float
    bins: np.ndarray
    fine_groups: int
    exact_groups: int
    guards: int
    bound: float
    budget: float
    split_tie: bool


class OMBatch(NamedTuple):
    """Order 1 of the target OMs, a row each: charge and bins in pe, bound and budget of the bins in pe/m².

    ``counts`` (T, 7): groups, samples of the width rule, pencils that start inside the glass, pencils outside the
    radii of the tables, fine groups, exact groups with the guards, guards.
    """
    charge: np.ndarray
    bins: np.ndarray
    counts: np.ndarray
    bounds: np.ndarray
    split_tie: np.ndarray


def empty_batch(target_count: int, bin_count: int) -> OMBatch:
    """The arrays that the loops fill.

    Example
    -------
    >>> batch = empty_batch(2, 5)
    >>> batch.bins.shape, batch.counts.shape, batch.bounds.shape
    ((2, 5), (2, 7), (2, 2))
    """
    return OMBatch(charge=np.empty(target_count), bins=np.empty((target_count, bin_count)),
                   counts=np.empty((target_count, 7), np.int64), bounds=np.empty((target_count, 2)),
                   split_tie=np.empty(target_count, np.bool_))


@njit(cache=True)
def _time_levels(read, coarse_variation, fine_variation, budget):
    """Step 3: the time grid of every group; ``read`` holds the charges and bounds of the groups."""
    size = np.abs(read.charges)
    return choose_levels(read.bounds + coarse_variation * size, fine_variation * size, budget)


@njit(cache=True)
def _spectrum_bins(groups, edges, read, level, water, time, on_grid):
    """Step 4 for the groups of one level of the full spectrum: their profiles on one time grid."""
    return sum_groups(
        groups.radii, groups.angles, groups.clocks, groups.spreads, groups.moments, edges,
        log_radii=water.log_radii, R=water.R, g=water.g, mu=water.mu, mus=water.mus, s0w=water.s0w, s2w=water.s2w,
        speed_max=water.speed_max, maximum=time.maximum,
        hit_charge=time.hit_charge, hit_cdf=time.hit_cdf, hit_integral=time.hit_integral,
        miss_charge=time.miss_charge, miss_cdf=time.miss_cdf, miss_integral=time.miss_integral,
        quadratic_time=on_grid != EXACT_GRID, sinh_u=time.sinh_u, quadratic_a=time.linear,
        quadratic_b=time.quadratic, quadratic_tv=time.variation, time_major=time.time_major,
        prepared=read.cells, levels=level, level=on_grid, charges=read.charges)


@njit(cache=True)
def _spectrum_om(groups, edges, charge, coarse, fine, relative, absolute):
    """Steps 2-4 of one OM for the full spectrum, per unit area."""
    # 2. the charge of every group and their sum
    read = charge_and_time_bounds(
        groups.radii, groups.angles, groups.moments, charge.log_radii, charge.R, charge.g, charge.mu, charge.mus,
        charge.s0w, charge.s2w, charge.speed_max, charge.hit_charge, charge.miss_charge, charge.hit_error,
        charge.miss_error)
    total = group_sum(read.charges)

    # 3. the time grid of every group within delta = delta_abs + epsilon |q|
    budget = absolute + relative * abs(total)
    chosen, tied = _time_levels(read, coarse.variation.max(), fine.variation.max(), budget)
    level = chosen.level

    # 4. the bins, one time grid after another
    bins = np.zeros(len(edges) - 1)
    guards = 0
    for on_grid in (COARSE_GRID, FINE_GRID, EXACT_GRID):
        if not np.any(level == on_grid):
            continue
        if on_grid == COARSE_GRID:
            part = _spectrum_bins(groups, edges, read, level, charge, coarse, on_grid)
        else:
            part = _spectrum_bins(groups, edges, read, level, charge, fine, on_grid)
        bins += part.bins
        guards += part.guards
    return OMOrder1(total, bins, np.sum(level != COARSE_GRID), np.sum(level == EXACT_GRID), guards,
                    chosen.remaining, budget, tied)


@njit(cache=True)
def _band_om(groups, edges, charge, time, relative, absolute):
    """Steps 2-4 of one OM for one band, per unit area."""
    # 2. the charge of every group and their sum
    read = charge_bounds(groups, charge)
    total = group_sum(read.charges)

    # 3. the time grid of every group within delta = delta_abs + epsilon |q|
    budget = absolute + relative * abs(total)
    chosen, tied = _time_levels(read, time.coarse_tv.max(), time.fine_tv.max(), budget)
    level = chosen.level

    # 4. the bins; the fine grid folds the glass geometry with the water of the band
    reading = GroupReading(charges=read.charges, fine=level != COARSE_GRID, quadratic=level != EXACT_GRID)
    part = sum_band_groups(groups, edges, charge, time, reading)
    return OMOrder1(total, part.bins, np.sum(level != COARSE_GRID), np.sum(level == EXACT_GRID), part.guards,
                    chosen.remaining, budget, tied)


@njit(cache=True)
def _store(batch, j, groups, order1, area_m2):
    """Row ``j`` of the batch: charge and bins times the area (step 4), the counts and the bounds."""
    batch.charge[j] = order1.charge * area_m2
    for k in range(len(order1.bins)):
        batch.bins[j, k] = order1.bins[k] * area_m2
    batch.counts[j, 0] = len(groups.radii)
    batch.counts[j, 1] = groups.shape_samples
    batch.counts[j, 2] = groups.inside
    batch.counts[j, 3] = groups.outside
    batch.counts[j, 4] = order1.fine_groups
    batch.counts[j, 5] = order1.exact_groups + order1.guards
    batch.counts[j, 6] = order1.guards
    batch.bounds[j, 0] = order1.bound
    batch.bounds[j, 1] = order1.budget
    batch.split_tie[j] = order1.split_tie


@njit(cache=True, parallel=True, nogil=True)
def full_spectrum_order1(oms, targets, edges, source, charge, coarse, fine, budget, batch):
    """Order 1 of the full spectrum at the OMs ``targets``, written into ``batch`` (steps 1-4).

    Parameters
    ----------
    oms : OMs
    targets : (T,) int array
        The OMs to compute.
    edges : (E,) array
        Time edges from the clock origins, ns.
    source : lighthit._receiver_first_groups.GroupSource
        The pencils and the settings of the groups.
    charge : SpectrumCharge
    coarse, fine : SpectrumTime
    budget : Budget
    batch : OMBatch
        :func:`empty_batch`.

    Example
    -------
    :func:`lighthit.receiver_prompt.grouped_order1` makes the arguments and
    has a complete example; without targets nothing is read.
    ``tests/test_receiver_prompt.py`` compares every OM with the same steps
    written with the table classes.
    """
    # a parallel loop takes only flat tuples made here or given as arguments: the parts of the source one by one
    pencils = SourcePencils(*source.pencils)
    grid = CellGrid(*source.grid)
    width = WidthRule(*source.width)
    parents = ParentPixels(*source.parents)
    shared = SharedEmission(*source.shared)
    radii = RadialRange(*source.radii)
    polynomial = source.polynomial
    for j in prange(len(targets)):
        om = targets[j]
        # 1. the groups of the pencils seen from the OM
        groups = pencil_groups(OMPose(oms.positions_m[om], oms.looks[om], oms.origins_ns[om]),
                               GroupSource(pencils, polynomial, grid, width, parents, shared, radii))
        # 2-4. charge, time grids and bins
        order1 = _spectrum_om(groups, edges, charge, coarse, fine, budget.relative, budget.absolute[j])
        _store(batch, j, groups, order1, oms.areas_m2[om])


@njit(cache=True, parallel=True, nogil=True)
def band_order1(oms, targets, edges, source, charge, time, budget, batch):
    """Order 1 of one band at the OMs ``targets``; as :func:`full_spectrum_order1` with the tables of the band."""
    # a parallel loop takes only flat tuples made here or given as arguments: the parts of the source one by one
    pencils = SourcePencils(*source.pencils)
    grid = CellGrid(*source.grid)
    width = WidthRule(*source.width)
    parents = ParentPixels(*source.parents)
    shared = SharedEmission(*source.shared)
    radii = RadialRange(*source.radii)
    polynomial = source.polynomial
    for j in prange(len(targets)):
        om = targets[j]
        # 1. the groups of the pencils seen from the OM
        groups = pencil_groups(OMPose(oms.positions_m[om], oms.looks[om], oms.origins_ns[om]),
                               GroupSource(pencils, polynomial, grid, width, parents, shared, radii))
        # 2-4. charge, time grids and bins
        order1 = _band_om(groups, edges, charge, time, budget.relative, budget.absolute[j])
        _store(batch, j, groups, order1, oms.areas_m2[om])


# 39-40 ms for the 14,116 pencils of notebooks/order1.ipynb at 32 OMs (7,073 groups; one thread,
# 2026-12-12, loaded machine): NUMBA_NUM_THREADS=1 python scripts/time_order1_kernels.py
@njit(cache=True, nogil=True)
def full_spectrum_screen(positions, looks, origins, targets, source, charge):
    r"""Order-1 charge of the full spectrum at many OMs on the screening groups, without bins.

    For each OM ``targets[j]``: its groups
    (:func:`lighthit._receiver_first_groups.pencil_groups`), then the sum of their charges
    :math:`\sum_i Q_{ji}`, per unit area.

    Parameters
    ----------
    positions, looks : (R, 3) arrays
        OM centres (m) and axes.
    origins : (R,) array
        Clock origins, ns.
    targets : (T,) int64 array
        The OMs to screen.
    source : lighthit._receiver_first_groups.GroupSource
        The screening pencils with the two-angle width rule
        (:meth:`lighthit.receiver_prompt.FirstEntryPrompt.screening_source`).
    charge : SpectrumCharge

    Returns
    -------
    lighthit._receiver_screening.ScreenCharges
        ``charge`` per unit area of each OM in ``targets``, the number of
        ``groups`` of each, and the angular shape ``samples`` of each.

    Example
    -------
    The pencil of :func:`lighthit._receiver_first_groups.pencil_groups`,
    screened with the two-angle rule, on tables of ones: the charge is the
    scale :math:`\mu_s e^{-\mu_t(r - R)}/r` at :math:`r = \sqrt{10}` m,
    or :math:`0.02 \exp[-0.1(\sqrt{10}-0.216)]/\sqrt{10}`. The hit table has
    2 radii (``log_radii``), 9 angles, 2 fields and 10 moments; the miss table
    33 angles.

    >>> from lighthit._prompt_numba import pencil_shape
    >>> from lighthit._receiver_screening import GAUSS_ETA, GAUSS_WEIGHTS, inverse_angle_rule
    >>> direction, major = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])
    >>> pencils = SourcePencils(position=np.zeros((1, 3)), direction=direction, w0=np.ones(1), w2=np.zeros(1),
    ...     clocks=np.zeros(1), major=major, var_major=np.zeros(1), var_minor=np.zeros(1),
    ...     shape=pencil_shape(direction=direction, major=major, position_covariance=np.zeros((1, 6))))
    >>> rule = inverse_angle_rule(eta=GAUSS_ETA, weight=GAUSS_WEIGHTS)
    >>> source = GroupSource(pencils=pencils, polynomial=np.array([1.0, 0.0, 0.0, 0.0]),
    ...     grid=CellGrid(R=0.216, speed_ref=0.22, radial_log_step=0.02, clock_step=0.5, theta_min=2e-3,
    ...                   log_theta_ratio=np.log1p(0.08)),
    ...     width=WidthRule(nodes=rule.tangent, weights=rule.weighted_sec2, covariance_tolerance=1 / 36,
    ...                     radial_only=True))
    >>> hit, miss = np.ones((2, 9, 2, 10)), np.ones((2, 33, 2, 10))
    >>> charge = SpectrumCharge(log_radii=np.log(np.array([2.0, 4.0])), R=0.216, g=0.9, mu=np.array([0.1]),
    ...     mus=np.array([0.02]), s0w=np.ones(1), s2w=np.zeros(1), speed_max=0.22, hit_charge=hit,
    ...     miss_charge=miss, hit_error=hit, miss_error=miss)
    >>> screened = full_spectrum_screen(positions=np.array([[1.0, 0.0, 3.0]]), looks=np.array([[0.0, 0.0, 1.0]]),
    ...     origins=np.zeros(1), targets=np.zeros(1, np.int64), source=source, charge=charge)
    >>> screened.charge.round(9).tolist(), screened.groups.tolist()
    ([0.004710584], [1])
    """
    count = len(targets)
    total, groups_read, samples = np.empty(count), np.empty(count, np.int64), np.empty(count, np.int64)
    for j in range(count):
        om = targets[j]
        groups = pencil_groups(OMPose(positions[om], looks[om], origins[om]), source)
        total[j] = charge_groups(groups, charge).sum()
        groups_read[j] = len(groups.radii)
        samples[j] = groups.shape_samples
    return ScreenCharges(total, groups_read, samples)


@njit(cache=True, nogil=True)
def band_screen(positions, looks, origins, targets, source, charge):
    """Order-1 charge of one band at many OMs; as :func:`full_spectrum_screen` with the tables of the band."""
    count = len(targets)
    total, groups_read, samples = np.empty(count), np.empty(count, np.int64), np.empty(count, np.int64)
    for j in range(count):
        om = targets[j]
        groups = pencil_groups(OMPose(positions[om], looks[om], origins[om]), source)
        total[j] = charge_only(groups, charge).sum()
        groups_read[j] = len(groups.radii)
        samples[j] = groups.shape_samples
    return ScreenCharges(total, groups_read, samples)
