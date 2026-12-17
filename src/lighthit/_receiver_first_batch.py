"""Fine first-entry response of a set of OMs for one spectrum.

Each OM owns its groups, bounds and bins. The common spectrum adds the
three grids in level order. A band deposits groups in their emission order.
"""
from typing import NamedTuple

import numpy as np
from numba import njit, prange

from ._receiver_band_first import charge_bounds, sum_band_groups
from ._receiver_first_groups import pencil_groups
from ._receiver_first_lookup import charge_and_time_bounds, sum_groups
from .receiver_time import choose_levels, group_sum


class FineBatch(NamedTuple):
    """Charge and bins in pe, group counts and error bounds in pe per square metre."""
    charge: np.ndarray
    bins: np.ndarray
    counts: np.ndarray
    bounds: np.ndarray
    split_tie: np.ndarray


@njit(cache=True)
def _common_bins(groups, edges, result, levels, coarse, fine, panels):
    """Sum the three time grids in level order at edges in ns, in pe per square metre.

    The charge lookup supplies the cells. Each pass uses the same group
    indices for the cells and moments. See the example in fine_batch.
    """
    bins = np.zeros(len(edges) - 1)
    guards = 0
    for level in range(3):
        if not np.any(levels == level):
            continue
        grid = coarse if level == 0 else fine
        rule = panels[:4] if level == 0 else panels[4:]
        args = grid[:-1] + (level != 2,) + rule + (grid[-1], result.cells, levels, level, result.charges)
        read = sum_groups(groups.radii, groups.angles, groups.clocks, groups.spreads, groups.moments,
                          edges, *args)
        bins += read.bins
        guards += read.guards
    return bins, guards


@njit(cache=True)
def _fine_om(groups, edges, relative, absolute, lookup, coarse, fine, panels, variation):
    """Read groups for one OM with budget absolute + relative times the absolute charge.

    Edges are in ns. Charges and absolute errors are in pe per square metre.
    The two panel variations multiply the absolute group charges.
    See the example in fine_batch.
    """
    if len(fine):
        result = charge_and_time_bounds(groups.radii, groups.angles, groups.moments, *lookup)
    else:
        result = charge_bounds(groups.radii, groups.angles, groups.moments, *lookup)
    charge = group_sum(result.charges)
    budget = absolute + relative * abs(charge)
    mass = np.abs(result.charges)
    chosen, tied = choose_levels(result.bounds + variation[0] * mass, variation[1] * mass, budget)
    level = chosen.level
    if len(fine):
        bins, guards = _common_bins(groups, edges, result, level, coarse, fine, panels)
    else:
        args = coarse + (level != 2,) + panels
        read = sum_band_groups(groups.radii, groups.angles, groups.clocks, groups.spreads, groups.moments,
                               edges, level != 0, result.charges, *args)
        bins, guards = read.bins, read.guards
    return charge, bins, np.sum(level != 0), np.sum(level == 2), guards, chosen.remaining, budget, tied


@njit(cache=True, parallel=True, nogil=True)
def fine_batch(positions, looks, origins, areas, targets, edges, source, relative, absolute,
               lookup, coarse, fine, panels, variation):
    """Compute Q = A sum(q) and the corresponding bins for each target OM.

    Positions are in m, looks are unit vectors, origins and edges are in ns,
    areas in square metres. Source holds the shared grouping arguments.
    The lookup and grid tuples hold the arguments of the charge and time
    kernels. A band folds its fine rows from geometry and has no separate
    fine atlas. The panels give the quadratic coefficients and variation
    gives their maximum errors. The absolute budget is per target in pe
    per square metre and the relative budget is dimensionless.

    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> from lighthit import CherenkovTrack, PromptConfig
    >>> kernel = example_glass_kernel([[3., 0., 0.]])
    >>> track = CherenkovTrack.centered([0., 0., 0.], [0., 0., 1.], 1., beta=1.)
    >>> response = kernel.transport_prompt(track.to_elements(step_m=0.5), config=PromptConfig(screen=False))
    >>> bool(response.charge_orders_pe[0, 1] > 0)
    True
    """
    n = len(targets)
    charge = np.empty(n)
    bins = np.empty((n, len(edges) - 1))
    counts = np.empty((n, 7), np.int64)
    bounds = np.empty((n, 2))
    split_tie = np.empty(n, np.bool_)
    for j in prange(n):
        om = targets[j]
        groups = pencil_groups(positions[om], looks[om], origins[om], *source)
        q, b, refined, exact, guards, bound, budget, tied = _fine_om(
            groups, edges, relative, absolute[j], lookup, coarse, fine, panels, variation)
        charge[j] = q * areas[om]
        for k in range(len(b)):
            bins[j, k] = b[k] * areas[om]
        counts[j, 0] = len(groups.radii)
        counts[j, 1] = groups.shape_samples
        counts[j, 2] = groups.inside
        counts[j, 3] = groups.outside
        counts[j, 4] = refined
        counts[j, 5] = exact + guards
        counts[j, 6] = guards
        bounds[j, 0] = bound
        bounds[j, 1] = budget
        split_tie[j] = tied
    return FineBatch(charge, bins, counts, bounds, split_tie)
