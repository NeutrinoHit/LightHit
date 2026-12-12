r"""Candidate OMs of a cone band, found through the strings (step 2 of :mod:`lighthit.direct_ring`).

The OMs of a string lie near a vertical line. The cone band of a step,
widened by the angle of an OM sphere about that line, crosses the line in
height intervals that a quadratic gives; only the OMs inside them are
tested, as in NTSim's ``SmartRayTracer``. ``test_string_search_equals_testing_every_om``
checks that the search finds every OM that testing all of them finds.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numba import njit

from ._ring_light_numba import sort_in_place

if TYPE_CHECKING:
    from ._direct_ring_numba import Tables


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

#: Margin of the height search on a string, m: a string closer than its offset
#: plus R plus this margin is taken whole, and the height intervals are widened
#: by it. It changes only how many OMs are tested; each is tested exactly.
STRING_MARGIN_M = 1.0
#: Below this :math:`|A|` the height equation :math:`A z^2 + B z + C = 0` is linear.
LINEAR_EQUATION_A = 1e-14


# ---------------------------------------------------------------------------
# Step 2
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def add_oms_in_heights(om_z: np.ndarray, om_order: np.ndarray, first: int, count: int, z_low_m: float,
                       z_high_m: float, candidates: np.ndarray, found: int) -> int:
    """Append the OMs of one string with height in ``[z_low_m, z_high_m]`` to the candidates (step 2).

    Parameters
    ----------
    om_z, om_order : arrays
        Heights (m) and indices of the OMs, string by string, by height.
    first, count : int
        Where the string starts in them and its number of OMs.
    z_low_m, z_high_m : float
        The heights, m.
    candidates : (J,) int array
        Candidates, written after the first ``found``.
    found : int

    Returns
    -------
    int
        The new number of candidates.

    Example
    -------
    >>> candidates = np.zeros(4, np.int64)
    >>> add_oms_in_heights(om_z=np.array([0.0, 10.0, 20.0]), om_order=np.array([5, 6, 7]), first=0,
    ...                    count=3, z_low_m=5.0, z_high_m=25.0, candidates=candidates, found=0)
    2
    >>> candidates[:2]
    array([6, 7])
    """
    low, high = first, first + count
    while low < high:
        middle = (low + high) >> 1
        if om_z[middle] < z_low_m:
            low = middle + 1
        else:
            high = middle
    i = low
    while i < first + count and om_z[i] <= z_high_m:
        candidates[found] = om_order[i]
        found += 1
        i += 1
    return found


@njit(cache=True, nogil=True)
def candidate_oms(point_m: np.ndarray, direction: np.ndarray, theta_min: float, theta_max: float, radius_m: float,
                  tables: Tables, candidates: np.ndarray, heights: np.ndarray, r_cut_m: float) -> int:
    r"""OMs of the strings that the cone band ``[theta_min, theta_max]`` crosses (step 2).

    A string is a vertical line at horizontal distance :math:`h` from the
    point; its OMs lie within :math:`\delta_s` (``string_offset_m``) of it. Seen from
    the point, such an OM sphere is within the angle
    :math:`\delta = \arcsin\frac{R + \delta_s}{h - \delta_s}` of the line,
    so the band is widened by :math:`\delta`. A point of the line at height
    :math:`z` above the emission point makes the angle :math:`\psi` with the
    step direction,

    .. math::
        \cos\psi(z) = \frac{k_h + z\, d_z}{\sqrt{h^2 + z^2}}, \qquad
        k_h = (\mathbf{c} - \mathbf{x})_\perp \cdot \hat d_\perp ,

    and :math:`\cos\psi = c` for :math:`c` at the two edges of the band
    gives :math:`(d_z^2 - c^2)\, z^2 + 2 k_h d_z\, z + k_h^2 - c^2 h^2 = 0`.
    Between the sorted roots :math:`\cos\psi` is either inside the band or
    not (tested at the middle; squaring added false roots); the OMs within
    the inside intervals, widened by ``STRING_MARGIN_M``, are the candidates.
    ``r_cut_m`` (``inf``: no cut) keeps only heights within that distance.

    Parameters
    ----------
    point_m, direction : (3,) arrays
        Emission point :math:`\mathbf{x}` (m) and :math:`\hat d`.
    theta_min, theta_max : float
        The cone band, rad.
    radius_m : float
        :math:`R`, m.
    tables : Tables
        The strings (``string_*``, ``om_order``, ``om_z_m``).
    candidates : (J,) int array
        Output.
    heights : (6,) array
        Work space for the roots.
    r_cut_m : float
        Largest distance, m.

    Returns
    -------
    int
        The number of candidates written into ``candidates``. Compared with
        testing every OM by ``test_string_search_equals_testing_every_om``.

    Example
    -------
    The OM 10 m away on the cone of a step going up, and an OM on the axis of
    the step: its vertical line passes through the emission point, closer
    than ``STRING_MARGIN_M``, so it is taken whole and rejected later by the
    test of the cone band.

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_tables
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47], [0., 0., 10.]]), RingConfig())
    >>> candidates = np.zeros(2, np.int64)
    >>> candidate_oms(point_m=np.zeros(3), direction=np.array([0., 0., 1.]), theta_min=np.arccos(1 / 1.33),
    ...               theta_max=np.arccos(1 / 1.35), radius_m=tables.radius_m, tables=tables, candidates=candidates,
    ...               heights=np.empty(6), r_cut_m=np.inf)
    2
    """
    sx, sy, sz = point_m[0], point_m[1], point_m[2]
    dx, dy, dz = direction[0], direction[1], direction[2]
    om_z, om_order = tables.om_z_m, tables.om_order
    found = 0
    cut = r_cut_m < np.inf
    for string in range(len(tables.string_x_m)):
        first, count = tables.string_start[string], tables.string_count[string]
        to_line_x, to_line_y = tables.string_x_m[string] - sx, tables.string_y_m[string] - sy
        h = np.sqrt(to_line_x * to_line_x + to_line_y * to_line_y)
        offset = tables.string_offset_m[string]
        if cut and h - offset > r_cut_m:
            continue
        # a string through the near field: all its OMs (within the cut)
        if h <= offset + radius_m + STRING_MARGIN_M:
            if cut:
                found = add_oms_in_heights(om_z=om_z, om_order=om_order, first=first, count=count,
                                           z_low_m=sz - r_cut_m, z_high_m=sz + r_cut_m, candidates=candidates,
                                           found=found)
            else:
                for i in range(count):
                    candidates[found] = om_order[first + i]
                    found += 1
            continue
        # the band widened by delta, as cosines
        delta = np.arcsin(min(1.0, (radius_m + offset) / (h - offset)))
        cos_high = np.cos(max(theta_min - delta, 0.0))
        cos_low = np.cos(min(theta_max + delta, np.pi))
        k_h = to_line_x * dx + to_line_y * dy
        z_low = om_z[first] - sz - STRING_MARGIN_M
        z_high = om_z[first + count - 1] - sz + STRING_MARGIN_M
        if cut:
            z_low = max(z_low, -r_cut_m)
            z_high = min(z_high, r_cut_m)
            if z_high <= z_low:
                continue
        # roots of A z^2 + B z + C = 0 at both edges, inside (z_low, z_high)
        n_heights = 2
        heights[0] = z_low
        heights[1] = z_high
        for edge in range(2):
            c = cos_low if edge == 0 else cos_high
            A = dz * dz - c * c
            B = 2.0 * k_h * dz
            C = k_h * k_h - c * c * h * h
            if abs(A) < LINEAR_EQUATION_A:
                if B != 0.0:
                    z = -C / B
                    if z_low < z < z_high:
                        heights[n_heights] = z
                        n_heights += 1
            else:
                discriminant = B * B - 4.0 * A * C
                if discriminant >= 0.0:
                    root = np.sqrt(discriminant)
                    z = (-B - root) / (2.0 * A)
                    if z_low < z < z_high:
                        heights[n_heights] = z
                        n_heights += 1
                    z = (-B + root) / (2.0 * A)
                    if z_low < z < z_high:
                        heights[n_heights] = z
                        n_heights += 1
        sort_in_place(heights, n_heights)
        # the intervals inside the band, adjacent ones merged
        low_kept, high_kept, open_interval = 0.0, 0.0, False
        for i in range(n_heights - 1):
            low, high = heights[i], heights[i + 1]
            if high <= low:
                continue
            middle = 0.5 * (low + high)
            cos_psi = (k_h + middle * dz) / np.sqrt(h * h + middle * middle)
            if cos_low <= cos_psi <= cos_high:
                if open_interval and low <= high_kept:
                    high_kept = high
                else:
                    if open_interval:
                        found = add_oms_in_heights(om_z=om_z, om_order=om_order, first=first, count=count,
                                                   z_low_m=sz + low_kept - STRING_MARGIN_M,
                                                   z_high_m=sz + high_kept + STRING_MARGIN_M,
                                                   candidates=candidates, found=found)
                    low_kept, high_kept, open_interval = low, high, True
        if open_interval:
            found = add_oms_in_heights(om_z=om_z, om_order=om_order, first=first, count=count,
                                       z_low_m=sz + low_kept - STRING_MARGIN_M,
                                       z_high_m=sz + high_kept + STRING_MARGIN_M, candidates=candidates,
                                       found=found)
    return found
