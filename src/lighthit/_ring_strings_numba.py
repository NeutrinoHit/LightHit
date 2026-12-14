r"""Candidate OMs of a cone band, found through the strings (step 2 of :mod:`lighthit.direct_ring`).

Why
---
The OMs of a string lie near a vertical line. The cone band of a step,
widened by the angle of an OM sphere about that line, crosses the line in
height intervals that a quadratic gives; only the OMs inside them are
tested, as in NTSim's ``SmartRayTracer``. ``test_string_search_equals_testing_every_om``
checks that the search finds every OM that testing all of them finds.
The count of candidate OM tests is returned by
:func:`lighthit._direct_ring_numba.order0`. An exhaustive search tests
every OM for every piece. The example below tests one of five OMs on
a vertical string.

Notation
--------
===========================  ===========================  ============================================================
symbol                       code                         meaning and unit
===========================  ===========================  ============================================================
:math:`\mathbf{x},\ \hat d`  ``point_m``, ``direction``   emission point (m) and direction
:math:`\mathbf{p}_s`         ``string_x_m, string_y_m``   horizontal string position, m
:math:`h,\ \delta_s,\ R`     ``h_m, offset_m, radius_m``  horizontal distance, offset and OM radius, m
:math:`z,\ d_z`              ``z_rel_m``, ``d_z``         height from emission point (m), vertical direction cosine
:math:`k_h`                  ``k_h_m``                    horizontal displacement projected on :math:`\hat d_\perp`, m
:math:`\delta`               ``delta_rad``                band widening, rad
:math:`\cos\psi`             ``cos_psi``                  direction cosine of the line point
:math:`c_e`                  ``cos_edge``                 cosine of a widened band edge
:math:`A,\ B,\ C`            ``A, B_m, C_m2``             height equation coefficients (1, m, m²)
===========================  ===========================  ============================================================

Method
------
2a. Keep the whole near-field string within the height cut, where the
    widening from the line could be large.
2b. For other strings, widen the cone band on both sides by
    :math:`\delta = \arcsin\min(1, (R+\delta_s)/(h-\delta_s))`.
2c. Insert the two height bounds and the roots at both widened edges.
    Each edge :math:`c_e` gives :math:`A z^2+B z+C=0` with
    :math:`A=d_z^2-c_e^2`, :math:`B=2k_hd_z` and
    :math:`C=k_h^2-c_e^2 h^2`.
2d. Test the midpoint between each pair of consecutive heights against
    the unsquared cosine. Pad accepted intervals by the height margin,
    merge those whose padded ranges overlap, then read OMs by height, so
    that each OM is read once.

The angular widening and height padding form a candidate search.
:mod:`lighthit._direct_ring_numba` tests the geometry of each candidate
with its actual centre. See :func:`candidate_oms` and
``docs/direct-ring.md`` for the construction.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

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
#: by it. Each candidate entry is tested at the actual OM centre.
STRING_MARGIN_M = 1.0
#: Below this :math:`|A|` the height solver uses the linear approximation.
LINEAR_EQUATION_A = 1e-14
#: Two height bounds and at most two roots for each of the two cone edges.
STRING_HEIGHT_CAPACITY = 2 + 2 * 2


class _BandCosines(NamedTuple):
    """Low and high cosines of the widened band."""
    low: float
    high: float


class _StringProjection(NamedTuple):
    """Geometry of the vertical line as seen from an emitter."""
    h_m: float
    offset_m: float
    k_h_m: float
    d_z: float


class _StringHeights(NamedTuple):
    """The height-sorted slice of one string in the OM tables."""
    first: int
    count: int
    om_z_m: np.ndarray
    om_order: np.ndarray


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
        Candidates, written after the first ``found``. Provide room for every
        OM under consideration.
    found : int
        Number of candidates already written.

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
    # First OM at or above z_low_m in the height-sorted string slice.
    low = first
    high = first + count
    while low < high:
        middle = (low + high) >> 1
        if om_z[middle] < z_low_m:
            low = middle + 1
        else:
            high = middle
    # Include OMs through the upper endpoint.
    i = low
    while i < first + count and om_z[i] <= z_high_m:
        candidates[found] = om_order[i]
        found += 1
        i += 1
    return found


@njit(cache=True, nogil=True, inline="always")
def _near_field_candidates(string: _StringHeights, point_z_m: float, r_cut_m: float,
                            candidates: np.ndarray, found: int) -> int:
    """Read the whole near-field string within the height cut (step 2a)."""
    if r_cut_m < np.inf:
        return add_oms_in_heights(om_z=string.om_z_m, om_order=string.om_order, first=string.first,
                                  count=string.count, z_low_m=point_z_m - r_cut_m, z_high_m=point_z_m + r_cut_m,
                                  candidates=candidates, found=found)
    for i in range(string.count):
        candidates[found] = string.om_order[string.first + i]
        found += 1
    return found


@njit(cache=True, nogil=True, inline="always")
def _widened_band_cosines(h_m: float, offset_m: float, radius_m: float, theta_min: float,
                           theta_max: float) -> _BandCosines:
    r"""Cosines at the two widened edges (step 2b).

    :math:`\cos` reverses the angle order on :math:`[0,\pi]`.
    """
    delta_rad = np.arcsin(min(1.0, (radius_m + offset_m) / (h_m - offset_m)))
    cos_high = np.cos(max(theta_min - delta_rad, 0.0))
    cos_low = np.cos(min(theta_max + delta_rad, np.pi))
    return _BandCosines(low=cos_low, high=cos_high)


@njit(cache=True, nogil=True, inline="always")
def _append_root(z_rel_m: float, z_rel_low_m: float, z_rel_high_m: float,
                 heights: np.ndarray, n_heights: int) -> int:
    """Append a root strictly inside the two height bounds."""
    if z_rel_low_m < z_rel_m < z_rel_high_m:
        heights[n_heights] = z_rel_m
        n_heights += 1
    return n_heights


@njit(cache=True, nogil=True, inline="always")
def _edge_heights(projection: _StringProjection, cos_edge: float, z_rel_low_m: float,
                  z_rel_high_m: float, heights: np.ndarray, n_heights: int) -> int:
    r"""Append the roots of :math:`A z^2+B z+C=0` inside the limits (step 2c)."""
    d_z = projection.d_z
    k_h_m = projection.k_h_m
    h_m = projection.h_m
    A = d_z * d_z - cos_edge * cos_edge
    B_m = 2.0 * k_h_m * d_z
    C_m2 = k_h_m * k_h_m - cos_edge * cos_edge * h_m * h_m
    if abs(A) < LINEAR_EQUATION_A:
        if B_m != 0.0:
            n_heights = _append_root(z_rel_m=-C_m2 / B_m, z_rel_low_m=z_rel_low_m, z_rel_high_m=z_rel_high_m,
                                     heights=heights, n_heights=n_heights)
        return n_heights

    discriminant_m2 = B_m * B_m - 4.0 * A * C_m2
    if discriminant_m2 >= 0.0:
        root_m = np.sqrt(discriminant_m2)
        n_heights = _append_root(z_rel_m=(-B_m - root_m) / (2.0 * A), z_rel_low_m=z_rel_low_m,
                                 z_rel_high_m=z_rel_high_m, heights=heights, n_heights=n_heights)
        n_heights = _append_root(z_rel_m=(-B_m + root_m) / (2.0 * A), z_rel_low_m=z_rel_low_m,
                                 z_rel_high_m=z_rel_high_m, heights=heights, n_heights=n_heights)
    return n_heights


@njit(cache=True, nogil=True, inline="always")
def _band_heights(string: _StringHeights, projection: _StringProjection, band: _BandCosines,
                  point_z_m: float, r_cut_m: float, heights: np.ndarray) -> int:
    """Sort the relative height bounds and the roots at both band edges (step 2c)."""
    z_rel_low_m = string.om_z_m[string.first] - point_z_m - STRING_MARGIN_M
    z_rel_high_m = string.om_z_m[string.first + string.count - 1] - point_z_m + STRING_MARGIN_M
    if r_cut_m < np.inf:
        z_rel_low_m = max(z_rel_low_m, -r_cut_m)
        z_rel_high_m = min(z_rel_high_m, r_cut_m)
        if z_rel_high_m <= z_rel_low_m:
            return 0

    heights[0] = z_rel_low_m
    heights[1] = z_rel_high_m
    n_heights = 2
    for cos_edge in (band.low, band.high):
        n_heights = _edge_heights(projection=projection, cos_edge=cos_edge, z_rel_low_m=z_rel_low_m,
                                  z_rel_high_m=z_rel_high_m, heights=heights, n_heights=n_heights)
    sort_in_place(heights, n_heights)
    return n_heights


@njit(cache=True, nogil=True, inline="always")
def _append_band_interval(string: _StringHeights, point_z_m: float, z_rel_low_m: float, z_rel_high_m: float,
                          candidates: np.ndarray, found: int) -> int:
    """Read OMs in an accepted interval after padding it in absolute height."""
    return add_oms_in_heights(om_z=string.om_z_m, om_order=string.om_order, first=string.first,
                              count=string.count, z_low_m=point_z_m + z_rel_low_m - STRING_MARGIN_M,
                              z_high_m=point_z_m + z_rel_high_m + STRING_MARGIN_M, candidates=candidates,
                              found=found)


@njit(cache=True, nogil=True, inline="always")
def _add_band_intervals(string: _StringHeights, projection: _StringProjection, band: _BandCosines,
                        point_z_m: float, heights: np.ndarray, n_heights: int, candidates: np.ndarray,
                        found: int) -> int:
    """Keep intervals whose midpoint lies within the cone, merging neighbours (step 2d).

    Two kept intervals are merged when their padded ranges overlap, that is
    when the gap between them is at most ``2 * STRING_MARGIN_M``. Merging
    only touching intervals let an OM inside both padded ranges be read twice.
    The merged range adds no OM: each point of such a gap is within the margin
    of one of the two intervals.
    """
    low_kept_m = 0.0
    high_kept_m = 0.0
    open_interval = False
    h_m = projection.h_m
    for i in range(n_heights - 1):
        low_m = heights[i]
        high_m = heights[i + 1]
        if high_m <= low_m:
            continue
        middle_m = 0.5 * (low_m + high_m)
        cos_psi = (projection.k_h_m + middle_m * projection.d_z) / np.sqrt(h_m * h_m + middle_m * middle_m)
        if not band.low <= cos_psi <= band.high:
            continue
        if open_interval and low_m - STRING_MARGIN_M <= high_kept_m + STRING_MARGIN_M:
            high_kept_m = high_m
            continue
        if open_interval:
            found = _append_band_interval(string=string, point_z_m=point_z_m, z_rel_low_m=low_kept_m,
                                          z_rel_high_m=high_kept_m, candidates=candidates, found=found)
        low_kept_m = low_m
        high_kept_m = high_m
        open_interval = True
    if open_interval:
        found = _append_band_interval(string=string, point_z_m=point_z_m, z_rel_low_m=low_kept_m,
                                      z_rel_high_m=high_kept_m, candidates=candidates, found=found)
    return found


@njit(cache=True, nogil=True)
def candidate_oms(point_m: np.ndarray, direction: np.ndarray, theta_min: float, theta_max: float, radius_m: float,
                  tables: Tables, candidates: np.ndarray, heights: np.ndarray, r_cut_m: float) -> int:
    r"""OMs of the strings that the cone band ``[theta_min, theta_max]`` crosses (step 2).

    A string is a vertical line at horizontal distance :math:`h` from the
    point; its OMs lie within :math:`\delta_s` (``string_offset_m``) of it. Seen from
    the point, the OM sphere lies inside a sphere of radius :math:`R+\delta_s`
    centred on the line at the OM's height. That centre is at distance
    :math:`\sqrt{h^2+z^2}\ge h`. Using the smaller denominator
    :math:`h-\delta_s` widens the band conservatively by
    :math:`\delta = \arcsin\min(1,(R+\delta_s)/(h-\delta_s))`. The
    result is clipped to :math:`\pi/2` when the ratio reaches 1, which
    outside the near-field branch requires :math:`\delta_s` to exceed
    ``STRING_MARGIN_M``. A point of the line at height
    :math:`z` above the emission point makes the angle :math:`\psi` with the
    step direction,

    .. math::
        \cos\psi(z) = \frac{k_h + z\, d_z}{\sqrt{h^2 + z^2}}, \qquad
        k_h = (\mathbf{p}_s - \mathbf{x}_\perp) \cdot \hat d_\perp ,

    where :math:`\mathbf{p}_s` is the horizontal string position.
    Squaring :math:`\cos\psi = c_e` at each band edge gives
    :math:`A z^2 + B z + C = 0`, with :math:`A=d_z^2-c_e^2`,
    :math:`B=2k_h d_z` and :math:`C=k_h^2-c_e^2 h^2`.
    For :math:`|A|` below ``LINEAR_EQUATION_A`` use :math:`z=-C/B`
    if :math:`B\ne 0`. If both coefficients vanish, the equation supplies
    no isolated edge height.
    Between the sorted roots :math:`\cos\psi` is either inside the band or
    not (tested at the middle; squaring added false roots); the OMs within
    the inside intervals, widened by ``STRING_MARGIN_M``, are the candidates.
    ``r_cut_m`` limits the parts of each string examined, before height padding.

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
        Output buffer, with room for every candidate entry.
    heights : (6,) array
        Work space for the two height bounds and up to two roots per edge.
    r_cut_m : float
        Cut on :math:`|z|` and :math:`h-\delta_s`, m. Infinity disables both.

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
    test of the cone band. The first OM is at about 10 m with direction
    cosine :math:`7.47/10\simeq 0.747`, between :math:`1/1.35` and
    :math:`1/1.33` for the example band at :math:`\beta=1`.

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_tables
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47], [0., 0., 10.]]), RingConfig())
    >>> candidates = np.zeros(2, np.int64)
    >>> candidate_oms(point_m=np.zeros(3), direction=np.array([0., 0., 1.]), theta_min=np.arccos(1 / 1.33),
    ...               theta_max=np.arccos(1 / 1.35), radius_m=tables.radius_m, tables=tables, candidates=candidates,
    ...               heights=np.empty(STRING_HEIGHT_CAPACITY), r_cut_m=np.inf)
    2

    On a string 10 m away, the band's centre crosses at about 11 m
    (:math:`z=h/\tan\psi`). Only the OM at 11.2 m is in the widened and
    padded band.

    >>> positions = [[10., 0., z] for z in (0., 8., 11.2, 15., 20.)]
    >>> kernel = example_kernel(positions, identifiers={"string_id": np.zeros(5, dtype=int)})
    >>> tables = ring_tables(kernel, RingConfig())
    >>> candidates = np.zeros(5, np.int64)
    >>> found = candidate_oms(point_m=np.zeros(3), direction=np.array([0., 0., 1.]),
    ...                       theta_min=np.arccos(1 / 1.33), theta_max=np.arccos(1 / 1.35),
    ...                       radius_m=tables.radius_m, tables=tables, candidates=candidates,
    ...                       heights=np.empty(STRING_HEIGHT_CAPACITY), r_cut_m=np.inf)
    >>> candidates[:found]
    array([2])
    """
    point_x_m = point_m[0]
    point_y_m = point_m[1]
    point_z_m = point_m[2]
    d_x = direction[0]
    d_y = direction[1]
    d_z = direction[2]
    found = 0
    for i in range(len(tables.string_x_m)):
        to_line_x_m = tables.string_x_m[i] - point_x_m
        to_line_y_m = tables.string_y_m[i] - point_y_m
        h_m = np.sqrt(to_line_x_m * to_line_x_m + to_line_y_m * to_line_y_m)
        offset_m = tables.string_offset_m[i]
        if r_cut_m < np.inf and h_m - offset_m > r_cut_m:
            continue
        string = _StringHeights(first=tables.string_start[i], count=tables.string_count[i],
                                om_z_m=tables.om_z_m, om_order=tables.om_order)

        # 2a. Read the entire near-field string within the height cut.
        if h_m <= offset_m + radius_m + STRING_MARGIN_M:
            found = _near_field_candidates(string=string, point_z_m=point_z_m, r_cut_m=r_cut_m,
                                           candidates=candidates, found=found)
            continue

        # 2b. Widen the cone band for this string.
        band = _widened_band_cosines(h_m=h_m, offset_m=offset_m, radius_m=radius_m,
                                     theta_min=theta_min, theta_max=theta_max)

        # 2c. Find the heights at which the line crosses either edge.
        projection = _StringProjection(h_m=h_m, offset_m=offset_m, k_h_m=to_line_x_m * d_x + to_line_y_m * d_y,
                                       d_z=d_z)
        n_heights = _band_heights(string=string, projection=projection, band=band, point_z_m=point_z_m,
                                  r_cut_m=r_cut_m, heights=heights)

        # 2d. Read the OMs between the crossings inside the band.
        found = _add_band_intervals(string=string, projection=projection, band=band, point_z_m=point_z_m,
                                    heights=heights, n_heights=n_heights, candidates=candidates, found=found)
    return found
