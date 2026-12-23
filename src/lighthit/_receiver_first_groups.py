r"""Groups of pencils seen from one OM: the sources of order 1 at the glass.

Why
---
Every OM reads the order-1 tables of the glass once per source. The tables
depend on a pencil (:mod:`lighthit._prompt_numba`) only through its distance
:math:`r` to the OM centre, the angle :math:`\theta` between its direction
and the direction to the OM, its clock and the arrival direction moments
weighted by the OM acceptance. Pencils that agree in these within a cell are
summed into one *group*; the tables are then read once per group. The
source of ``notebooks/order1.ipynb`` has 14,116 pencils and 2,178 groups at
its OM.

Notation
--------
========================================================  ==============================================  ================
symbol                                                    name in the code                                unit
========================================================  ==============================================  ================
:math:`\mathbf o`                                         ``receiver``, OM centre                         m
:math:`\hat\ell`                                          ``look``, OM axis (unit)                        1
:math:`R`                                                 ``R``, glass radius                             m
:math:`\mathbf d`                                         :math:`\mathbf o - \mathbf p`,                  m
                                                          pencil to OM
:math:`r,\ \hat h`                                        :math:`|\mathbf d|`,                            m, 1
                                                          :math:`\mathbf d/r`
:math:`\hat s`                                            pencil direction                                1
:math:`\theta`                                            angle of :math:`\hat s` to                      rad
                                                          :math:`\hat h`
:math:`\alpha`                                            ``cap``, :math:`\arcsin(R/r)`                   rad
:math:`t_e`                                               ``t_emit``, emission clock from                 ns
                                                          the clock origin of the OM
:math:`\tau`                                              arrival clock,                                  ns
                                                          :math:`t_e + r/v_{ref}`
:math:`v_{ref}`                                           ``speed_ref``, fastest group                    m/ns
                                                          speed
:math:`(\hat x,\hat y, frame of a pencil: :math:`\hat z`                                                  1
\hat z)`                                                  = :math:`\hat s`, :math:`\hat h`
                                                          in the :math:`xz` plane
:math:`v_m`                                               coefficients of the ten arrival                 1
                                                          moments for the OM axis
                                                          (:mod:`lighthit._receiver_acceptance_moments`)
:math:`C`                                                 angular covariance of a pencil                  rad^2
                                                          seen from the OM
========================================================  ==============================================  ================

Method
------
1. **Geometry** (:func:`pencil_geometry`): :math:`r`, :math:`\hat h`,
   :math:`\alpha`, :math:`t_e`, :math:`\tau` and the radial and clock cells
   :math:`\lfloor \ln r/\delta_r\rfloor`, :math:`\lfloor \tau/\delta_\tau\rfloor`.
   Light after the end of the time bins, :math:`\tau > \tau_{last}`, is
   needed in the charge alone; it takes :math:`\tau = \tau_{last}`, one clock cell.
   Pencils inside the glass (:math:`r \le R`) or outside the radial range of
   the tables are counted and skipped. Pencils of one emission point and
   clock (:mod:`lighthit._receiver_emission_geometry`) compute it once and
   keep it in a store (:func:`_find_geometry`).
2. **Parent pixels** (:func:`parent_stands`): a coarse pencil far from the
   cone of the glass stands for the finer pencils of its pixel,
   which are then skipped. Its children must agree in time, unless all of
   them arrive after :math:`\tau_{last}`.
3. **Frame** (:func:`pencil_frame`): :math:`\theta`, the axis :math:`\hat x`
   (the part of :math:`\hat h` normal to :math:`\hat s`) and the OM axis in
   the frame.
4. **Spread** (:func:`angular_spread`): the angular covariance :math:`C` of
   the pencil seen from the OM, the direction spread plus the position
   spread over :math:`r^2`, in the axes :math:`(\hat x, \hat y)`. A pencil
   is *wide* when :math:`C` exceeds ``covariance_tolerance`` times
   :math:`\theta^2 + (R/r)^2`.
5. **Cell** (:func:`angle_cell`): (radial cell, clock cell,
   :math:`\theta \le \alpha`, angle cell, wide). The angle cell is
   logarithmic (:mod:`lighthit._receiver_angle_cells`): 0 below
   ``theta_min``, then cells of relative width ``theta_ratio``.
6. **Sums** of a cell (:func:`_add_pencil`): for a narrow pencil the ten
   :math:`w\,v_m` of both Cherenkov fields; for a wide one the monomials
   :math:`l_x^i l_y^j l_z^k`, :math:`i + j + k \le 3`, of the OM axis, which
   can be turned into any frame later; the light-weighted sums of
   :math:`r`, of the coordinate (:math:`r\sin\theta/R` inside the cone of the
   glass, :math:`\theta` outside), of :math:`t_e`, of :math:`C`, and the mean
   and variance of :math:`\tau` (:func:`_add_geometry`).
7. **Width** (:func:`_emit_nodes`): a narrow group is one node; the mean
   direction of a wide group (:func:`_emit_cubature`) is tilted by the
   nodes :math:`L\xi` of a Gauss-Hermite rule of :math:`C` (:math:`L` its
   Cholesky factor), each node turned into its own frame
   with its own :math:`\theta` (:func:`tilted_frame`). The screening pass
   uses two angles instead (:func:`_emit_two_angles`,
   :func:`lighthit._receiver_screening.radial_rule`).
8. **Regroup** (:func:`_regroup`): the nodes go back onto the cells of
   step 5, so the width raises the accuracy of the angular integral without
   raising the number of table reads.

A group carries the mean :math:`r`, the angle from the mean coordinate, the
mean :math:`t_e` as its clock and :math:`\sqrt{12\,\mathrm{var}\,\tau}` as the
width of a uniform clock window (a uniform window of width :math:`w` has the
variance :math:`w^2/12`).

Choices
-------
* The means of a group (:math:`r`, coordinate, :math:`t_e`, :math:`C`,
  :math:`\tau`) are weighted with the light of field 0, :math:`|w_0|`, and
  with :math:`|w_2|` only when :math:`w_0 = 0`. The fields of an element are
  proportional, :math:`c_2 = -c_0\langle\beta^{-2}\rangle`
  (:mod:`lighthit.sources`), so the two weights differ only by the spread of
  :math:`\beta` inside a group.
* The means of radii in :math:`[r_{min}, r_{max}]` can leave the range by
  round-off; the radii of the groups are clamped to it, so that the lookup
  stays inside the tables.

Errors of the grouping
----------------------
A group is read at its mean geometry. The linear term of the table in
:math:`\ln r`, the coordinate and the clock cancels in the mean; what is
left is of higher order in the cell widths ``merge_log_r``,
``merge_theta_ratio`` and ``merge_tau_ns`` (``PromptConfig`` in
:mod:`lighthit.prompt`). Measured against single pencils (cells
:math:`10^{-6}` of the default), with all cells scaled by :math:`s`
(``python scripts/order1_accuracy.py``, sections 3 and 4)::

    3000 pencils, blob of 0.15 m and 0.25 rad seen from 3 m, two bands
    s = 0.25: charge +5.1e-07, bins (L1) 2.9e-06
    s = 0.5:  charge -3.3e-05, bins (L1) 5.5e-05
    s = 1:    charge -6.0e-04, bins (L1) 6.2e-04
    s = 2:    charge -3.6e-03, bins (L1) 4.0e-03
    s = 4:    charge -1.3e-02, bins (L1) 1.5e-02

    14,116 pencils of notebooks/order1.ipynb
    s = 0.25: charge +4.2e-05, bins (L1) 1.0e-04
    s = 0.5:  charge -1.8e-04, bins (L1) 3.5e-04
    s = 1:    charge -2.0e-03, bins (L1) 2.5e-03
    s = 2:    charge -5.8e-03, bins (L1) 1.1e-02
    s = 4:    charge -2.4e-02, bins (L1) 2.8e-02

The error falls with the cells at least as fast as their square on
average, by 2.5e4 (charge) and 5.2e3 (bins) for the blob and by 570 and 280
for the notebook source over the factor 16 from :math:`s = 4` to 0.25,
but not steadily: the factor per halving goes from 1.3 to 65 (2.9-18 at
the default). The order-1 kernel is convex in :math:`\theta`; without the
width cubature a wide group carries too little light (0.31-0.40% of the
order 1 of the showers checked at the tolerance 1/36,
``scripts/route_speed/order1_settings.py``).
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from numba import njit

from . import _receiver_screening as screening
from ._receiver_acceptance_moments import add_look_monomials, add_narrow_moments, rotate_weights_into
from ._receiver_angle_cells import theta_cell
from ._receiver_emission_geometry import mix_bits

#: Columns of a group row in :func:`pencil_groups`: ``0-19`` the
#: :math:`w_0`-weighted sums of field 0 (ten moments or 20 monomials),
#: ``20-39`` those of field 2, then ``MASS`` and the sums below.
MASS = 40
SUM_RADIUS = 41
SUM_COORDINATE = 42
SUM_EMISSION = 43
MEAN_ARRIVAL = 44
ARRIVAL_SQUARES = 45
SUM_COVARIANCE_XX = 46
SUM_COVARIANCE_XY = 47
SUM_COVARIANCE_YY = 48
GROUP_COLUMNS = 49

#: A sine of the angle to the OM direction at or below this (zero, or a
#: subnormal float) has no direction to normalise; the frame then takes
#: another axis as :math:`\hat x`. Every larger sine is normalised, even one
#: of round-off size: at :math:`\theta = 0` the tables are symmetric about
#: :math:`\hat z`, so the choice of :math:`\hat x` does not change the charge.
PARALLEL_SINE = 1e-300

#: Largest difference of the flights from two children of one parent pixel to
#: an OM, ns: the diagonal of a position cell of 0.5 m at 0.22 m/ns is 3.9 ns.
CELL_CROSSING_NS = 5.0

#: Columns of a row of the geometry store: :math:`d_x, d_y, d_z, r, h_x, h_y,
#: h_z, \alpha, t_e, \tau`.
STORE_COLUMNS = 10


class PencilGroups(NamedTuple):
    """The groups of one OM (:func:`pencil_groups`).

    Attributes
    ----------
    radii : (G,) array
        Mean distance :math:`r` of the group to the OM centre, m.
    angles : (G,) array
        Angle :math:`\\theta` of the group to the OM direction, rad.
    clocks : (G,) array
        Mean emission clock :math:`t_e`, ns.
    spreads : (G,) array
        Width of the uniform clock window, ns.
    moments : (G, 2, 10) array
        The sums :math:`\\sum w\\,v_m` of the two Cherenkov fields.
    shape_samples : int
        Nodes of the width rules emitted before regrouping.
    inside : int
        Pencils inside the glass, skipped.
    outside : int
        Pencils outside the radial range of the tables, skipped.
    """
    radii: np.ndarray
    angles: np.ndarray
    clocks: np.ndarray
    spreads: np.ndarray
    moments: np.ndarray
    shape_samples: int
    inside: int
    outside: int


class PencilGeometry(NamedTuple):
    r"""Geometry of one pencil seen from the OM (:func:`pencil_geometry`).

    Attributes
    ----------
    dx, dy, dz, r : float
        :math:`\mathbf d` and :math:`r`, m.
    hx, hy, hz : float
        :math:`\hat h`.
    cap : float
        :math:`\alpha`, rad.
    t_emit, tau : float
        :math:`t_e` and :math:`\tau`, ns.
    radial_cell, clock_cell : int
        :math:`\lfloor \ln r/\delta_r\rfloor` and :math:`\lfloor \tau/\delta_\tau\rfloor`.
    """
    dx: float
    dy: float
    dz: float
    r: float
    hx: float
    hy: float
    hz: float
    cap: float
    t_emit: float
    tau: float
    radial_cell: int
    clock_cell: int


class GeometryStore(NamedTuple):
    """Shared emission geometries of one OM (:func:`_store_geometry`).

    Attributes
    ----------
    ready : (K,) bool array
        Shared emission points whose geometry has been computed.
    rows : (K, STORE_COLUMNS) array
        :class:`PencilGeometry` without the cells.
    cells : (K, 2) int64 array
        Radial and clock cells.
    """
    ready: np.ndarray
    rows: np.ndarray
    cells: np.ndarray


class PencilFrame(NamedTuple):
    r"""Frame of one pencil seen from the OM (:func:`pencil_frame`).

    Attributes
    ----------
    sine, theta : float
        :math:`\sin\theta` and :math:`\theta` (rad) of the pencil to the OM direction.
    nx, ny, nz : float
        The axis :math:`\hat x`.
    lx, lz : float
        Components of the OM axis on :math:`\hat x` and :math:`\hat z`.
    """
    sine: float
    theta: float
    nx: float
    ny: float
    nz: float
    lx: float
    lz: float


class AngularSpread(NamedTuple):
    r"""Angular covariance of one pencil seen from the OM (:func:`angular_spread`).

    Attributes
    ----------
    cxx, cyy, cxy : float
        :math:`C_{xx}, C_{yy}, C_{xy}`, rad^2 (zero for a narrow pencil).
    wide : bool
        Whether the pencil is wide.
    """
    cxx: float
    cyy: float
    cxy: float
    wide: bool


class AngleCell(NamedTuple):
    r"""Angular part of the cell of a pencil or node (:func:`angle_cell`).

    Attributes
    ----------
    hit : bool
        :math:`\theta \le \alpha`.
    coordinate : float
        :math:`r\sin\theta/R` for a hit, :math:`\theta` (rad) otherwise.
    index : int
        Logarithmic angle cell.
    """
    hit: bool
    coordinate: float
    index: int


class GroupTable(NamedTuple):
    """Open-addressing table of the groups of one OM (:func:`_group_row`).

    Attributes
    ----------
    slots : (S,) int64 array
        Row of every slot, -1 for an empty one; ``S`` a power of two.
    keys : (N, 5) int64 array
        Cell of every row: radial, clock, hit, angle, wide.
    values : (N, GROUP_COLUMNS) array
        Sums of every row.
    """
    slots: np.ndarray
    keys: np.ndarray
    values: np.ndarray


class GroupSummary(NamedTuple):
    r"""Means of one group before its width rule (:func:`_group_summary`).

    Attributes
    ----------
    mass : float
        Light of the group.
    r, cap : float
        Mean :math:`r` (m) and its :math:`\alpha` (rad).
    clock, spread : float
        Mean :math:`t_e` and the width of the clock window, ns.
    theta : float
        Angle from the mean coordinate, rad.
    cxx, cxy, cyy : float
        Mean covariance, rad^2.
    """
    mass: float
    r: float
    cap: float
    clock: float
    spread: float
    theta: float
    cxx: float
    cxy: float
    cyy: float


class GroupNodes(NamedTuple):
    """Nodes of the width rules of all groups of one OM (step 7).

    Attributes
    ----------
    radii, angles, clocks, spreads : (S,) arrays
        :math:`r` (m), :math:`\\theta` (rad), :math:`t_e` and window width (ns).
    moments : (S, 2, 10) array
        :math:`\\sum w\\,v_m` of both fields.
    masses : (S,) array
        Light of the nodes, for the means of step 8.
    """
    radii: np.ndarray
    angles: np.ndarray
    clocks: np.ndarray
    spreads: np.ndarray
    moments: np.ndarray
    masses: np.ndarray


class RegroupedNodes(NamedTuple):
    """The nodes summed onto the cells (:func:`_regroup`).

    Attributes
    ----------
    radii, angles, clocks, spreads : (G,) arrays
        :math:`r` (m), :math:`\\theta` (rad), :math:`t_e` and window width (ns).
    moments : (G, 2, 10) array
        :math:`\\sum w\\,v_m` of both fields.
    """
    radii: np.ndarray
    angles: np.ndarray
    clocks: np.ndarray
    spreads: np.ndarray
    moments: np.ndarray


# ---------------------------------------------------------------------------
# The table of groups
# ---------------------------------------------------------------------------

@njit(cache=True)
def _empty_table(expected: int) -> GroupTable:
    """Reserve two hash slots per expected group, up to 32768 initial rows.

    The capacity doubles as needed. Only occupied rows need initial sums.

    >>> _empty_table(5).slots.size
    16
    """
    capacity = 4
    while capacity < expected and capacity < 32768:
        capacity *= 2
    return GroupTable(np.full(2 * capacity, -1, np.int64), np.empty((capacity, 5), np.int64),
                      np.empty((capacity, GROUP_COLUMNS)))


@njit(cache=True, inline='always')
def _group_slot(slots, keys, k0, k1, k2, k3, k4):
    """Slot of the cell ``(k0..k4)`` in an open-addressing table, keys compared in full.

    The five keys are mixed with the odd multipliers of splitmix64 and of
    the golden ratio, then by :func:`lighthit._receiver_emission_geometry.mix_bits`.
    """
    code = mix_bits(np.uint64(k0) ^ np.uint64(k1) * np.uint64(0x9e3779b97f4a7c15)
                    ^ np.uint64(k2) * np.uint64(0xbf58476d1ce4e5b9)
                    ^ np.uint64(k3) * np.uint64(0x94d049bb133111eb)
                    ^ np.uint64(k4) * np.uint64(0xd6e8feb86659fd93))
    i = np.int64(code & np.uint64(len(slots) - 1))
    while slots[i] >= 0:
        j = slots[i]
        if keys[j, 0] == k0 and keys[j, 1] == k1 and keys[j, 2] == k2 and keys[j, 3] == k3 and keys[j, 4] == k4:
            break
        i = (i + 1) & (len(slots) - 1)
    return i


@njit(cache=True)
def _grow_groups(table):
    """The table of groups with twice the slots and rows, the cells placed anew."""
    used = len(table.keys)
    fresh = np.full(len(table.slots) * 2, -1, np.int64)
    larger_keys = np.empty((len(table.keys) * 2, 5), np.int64)
    larger_keys[:used] = table.keys[:used]
    larger = np.empty((len(table.values) * 2, table.values.shape[1]))
    larger[:used] = table.values[:used]
    for old in range(used):
        fresh[_group_slot(fresh, larger_keys, larger_keys[old, 0], larger_keys[old, 1],
                         larger_keys[old, 2], larger_keys[old, 3], larger_keys[old, 4])] = old
    return GroupTable(fresh, larger_keys, larger)


@njit(cache=True, inline='always')
def _group_row(table, used, k0, k1, k2, k3, k4):
    """Find the row of a cell, assigning the next unused row on first encounter.

    All five keys and the row count are integers. The caller reserves at
    least one free row. The first occurrence fixes the sum order.

    >>> table = _empty_table(4)
    >>> _group_row(table, 0, 1, 2, 3, 4, 5)
    (1, 0)
    """
    slots = table.slots
    keys = table.keys
    slot = _group_slot(slots, keys, k0, k1, k2, k3, k4)
    if slots[slot] < 0:
        slots[slot] = used
        table.values[used, :] = 0.
        keys[used, 0] = k0
        keys[used, 1] = k1
        keys[used, 2] = k2
        keys[used, 3] = k3
        keys[used, 4] = k4
        used += 1
    return used, slots[slot]


@njit(cache=True, inline='always')
def _angle_of_group(hit, coordinate, r, R):
    r"""Angle of a group from its mean coordinate.

    Inside the cone of the glass the coordinate is the impact parameter in
    glass radii, :math:`b = r\sin\theta/R`, so
    :math:`\theta = \min(\alpha, \arcsin(bR/r))`; outside it is
    :math:`\theta` itself, kept just above :math:`\alpha`.
    """
    cap = math.asin(R / r)
    if hit:
        return min(cap, math.asin(min(1., max(0., coordinate * R / r))))
    if coordinate <= cap:
        return np.nextafter(cap, np.inf)
    return coordinate


# ---------------------------------------------------------------------------
# Steps 1-6 for one pencil
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def _separation(receiver, position):
    r"""Step 1: :math:`\mathbf d = \mathbf o - \mathbf p` and :math:`r = |\mathbf d|`, m."""
    dx = receiver[0] - position[0]
    dy = receiver[1] - position[1]
    dz = receiver[2] - position[2]
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    return dx, dy, dz, r


@njit(cache=True, inline='always')
def pencil_geometry(dx: float, dy: float, dz: float, r: float, t_emit: float, R: float, speed_ref: float,
                    radial_log_step: float, clock_step: float, last_arrival: float = np.inf) -> PencilGeometry:
    r"""Step 1: the geometry of a pencil outside the glass, from :math:`\mathbf d` and :math:`r`.

    Parameters
    ----------
    dx, dy, dz, r : float
        :math:`\mathbf d` and :math:`r > R`, m.
    t_emit : float
        :math:`t_e`, ns.
    R : float
        Glass radius, m.
    speed_ref : float
        :math:`v_{ref}`, m/ns.
    radial_log_step, clock_step : float
        :math:`\delta_r` and :math:`\delta_\tau` (ns).
    last_arrival : float
        :math:`\tau_{last}`, ns: a later arrival counts as this one.

    Returns
    -------
    PencilGeometry

    Example
    -------
    >>> geometry = pencil_geometry(dx=0.0, dy=0.0, dz=2.0, r=2.0, t_emit=1.0, R=0.216, speed_ref=0.2,
    ...     radial_log_step=0.02, clock_step=0.5)
    >>> geometry.hz, geometry.tau, geometry.radial_cell, geometry.clock_cell
    (1.0, 11.0, 34, 22)
    """
    hx = dx / r
    hy = dy / r
    hz = dz / r
    cap = math.asin(R / r)
    tau = min(t_emit + r / speed_ref, last_arrival)
    radial_cell = int(math.floor(math.log(r) / radial_log_step))
    clock_cell = int(math.floor(tau / clock_step))
    return PencilGeometry(dx, dy, dz, r, hx, hy, hz, cap, t_emit, tau, radial_cell, clock_cell)


@njit(cache=True)
def _empty_store(geometry_count):
    """Reserve one row per distinct repeated emission point."""
    return GeometryStore(np.zeros(geometry_count, np.bool_), np.empty((geometry_count, STORE_COLUMNS)),
                         np.empty((geometry_count, 2), np.int64))


@njit(cache=True, inline='always')
def _stored_geometry(store, row):
    """Step 1 from row ``row`` of the store."""
    values = store.rows[row]
    return PencilGeometry(values[0], values[1], values[2], values[3], values[4], values[5], values[6],
                          values[7], values[8], values[9], store.cells[row, 0], store.cells[row, 1])


@njit(cache=True, inline='always')
def _store_geometry(store, shared, geometry):
    """Keep the geometry in the row of the shared emission point."""
    rows = store.rows
    cells = store.cells
    store.ready[shared] = True
    rows[shared, 0] = geometry.dx
    rows[shared, 1] = geometry.dy
    rows[shared, 2] = geometry.dz
    rows[shared, 3] = geometry.r
    rows[shared, 4] = geometry.hx
    rows[shared, 5] = geometry.hy
    rows[shared, 6] = geometry.hz
    rows[shared, 7] = geometry.cap
    rows[shared, 8] = geometry.t_emit
    rows[shared, 9] = geometry.tau
    cells[shared, 0] = geometry.radial_cell
    cells[shared, 1] = geometry.clock_cell


#: Outcomes of :func:`_find_geometry`.
GEOMETRY_FOUND = 0
INSIDE_GLASS = 1
OUTSIDE_TABLES = 2


class FoundGeometry(NamedTuple):
    """Step 1 for one pencil (:func:`_find_geometry`).

    Attributes
    ----------
    status : int
        ``GEOMETRY_FOUND``, ``INSIDE_GLASS`` or ``OUTSIDE_TABLES``.
    geometry : PencilGeometry
        The geometry; zeros but :math:`r` unless found.
    """
    status: int
    geometry: PencilGeometry


@njit(cache=True, inline='always')
def _find_geometry(store, shared, receiver, position, t_emit, R, r_min, r_max, speed_ref, radial_log_step,
                   clock_step, last_arrival):
    r"""Step 1: the geometry of one pencil, read from the store when its emission point ``shared`` has one.

    A pencil inside the glass of the OM (:math:`r \le R`, a particle
    crossing the OM) has no scattered light at this OM. A pencil outside
    the radial range of the tables is counted and has no light either: far
    pencils carry less than :math:`e^{-\mu_a r_{max}}` of their light, near
    ones lie in the thin shell between the glass and the first table radius.
    """
    if shared >= 0 and store.ready[shared]:
        return FoundGeometry(GEOMETRY_FOUND, _stored_geometry(store, shared))
    dx, dy, dz, r = _separation(receiver, position)
    if r <= R or r < r_min or r > r_max:
        status = INSIDE_GLASS if r <= R else OUTSIDE_TABLES
        return FoundGeometry(status, PencilGeometry(0., 0., 0., r, 0., 0., 0., 0., 0., 0., 0, 0))
    geometry = pencil_geometry(dx=dx, dy=dy, dz=dz, r=r, t_emit=t_emit, R=R, speed_ref=speed_ref,
                               radial_log_step=radial_log_step, clock_step=clock_step, last_arrival=last_arrival)
    if shared >= 0:
        _store_geometry(store, shared, geometry)
    return FoundGeometry(GEOMETRY_FOUND, geometry)


@njit(cache=True, inline='always')
def parent_stands(geometry: PencilGeometry, sx: float, sy: float, sz: float, var_major: float,
                  position_trace: float, smoothing: float) -> bool:
    r"""Step 2: whether a parent pencil stands for its children by its angle to the glass.

    A parent at the angle :math:`\theta` from the OM direction is
    :math:`\max(0, \theta - \alpha)` from the cone of the glass. It stands
    for its children when that gap is at least ``smoothing`` times its
    angular spread :math:`\sqrt{\sigma^2_{major} + \operatorname{tr}\Sigma/r^2}`,
    and always when :math:`\theta \ge \pi/2`: such a pencil reaches the OM
    only by scattering through more than a right angle, where the
    Henyey-Greenstein function changes slowly (from :math:`\chi = \pi/2` to
    :math:`\pi` by the factor :math:`((1 + g)^2/(1 + g^2))^{3/2} = 2.8` at
    :math:`g = 0.9`, against 2400 from 0 to :math:`\pi/2`).

    Parameters
    ----------
    geometry : PencilGeometry
        Step 1 of the parent.
    sx, sy, sz : float
        Its direction.
    var_major : float
        Its direction variance on the major axis, rad^2.
    position_trace : float
        :math:`\operatorname{tr}\Sigma` of its positions, m^2.
    smoothing : float
        The gap in spreads.

    Returns
    -------
    bool

    Example
    -------
    A parent 1 rad from the OM direction with a spread of 0.1 rad:

    >>> geometry = pencil_geometry(dx=0.0, dy=0.0, dz=3.0, r=3.0, t_emit=0.0, R=0.216, speed_ref=0.2,
    ...     radial_log_step=0.02, clock_step=0.5)
    >>> direction = np.array([math.sin(1.0), 0.0, math.cos(1.0)])
    >>> parent_stands(geometry=geometry, sx=direction[0], sy=0.0, sz=direction[2], var_major=0.01,
    ...     position_trace=0.0, smoothing=6.0)
    True
    """
    parent_cosine = (geometry.dx * sx + geometry.dy * sy + geometry.dz * sz) / geometry.r
    if parent_cosine <= 0.:
        return True
    parent_theta = math.acos(min(1., parent_cosine))
    extent = var_major + position_trace / (geometry.r * geometry.r)
    gap = max(0., parent_theta - geometry.cap)
    return not (parent_theta < .5 * math.pi and gap * gap < smoothing * smoothing * extent)


@njit(cache=True, inline='always')
def _all_late(clocks, first, last, latest):
    """True when every pencil ``first .. last - 1`` emits after ``latest``, ns."""
    for p in range(first, last):
        if clocks[p] <= latest:
            return False
    return True


@njit(cache=True, inline='always')
def pencil_frame(hx: float, hy: float, hz: float, sx: float, sy: float, sz: float, cosine: float,
                 major: np.ndarray, look: np.ndarray) -> PencilFrame:
    r"""Step 3: :math:`\theta`, the axis :math:`\hat x` and the OM axis components :math:`l_x, l_z`.

    :math:`\hat x` is the part of :math:`\hat h` normal to :math:`\hat s`,
    normalised; for :math:`\hat h \parallel \hat s` (``PARALLEL_SINE``) the
    major axis of the pencil. :math:`\theta = \operatorname{atan2}(\sin\theta, \cos\theta)`.

    Parameters
    ----------
    hx, hy, hz : float
        :math:`\hat h`, unit direction from the pencil to the OM.
    sx, sy, sz : float
        :math:`\hat s`, the pencil direction.
    cosine : float
        :math:`\hat h\cdot\hat s`.
    major : (3,) array
        Major axis of the pencil.
    look : (3,) array
        :math:`\hat\ell`.

    Returns
    -------
    PencilFrame

    Example
    -------
    A pencil along :math:`z` and the OM along :math:`x`:

    >>> frame = pencil_frame(hx=1.0, hy=0.0, hz=0.0, sx=0.0, sy=0.0, sz=1.0, cosine=0.0,
    ...     major=np.array([1.0, 0.0, 0.0]), look=np.array([0.6, 0.0, 0.8]))
    >>> round(frame.theta, 6), frame.lx, frame.lz
    (1.570796, 0.6, 0.8)
    """
    px = hx - cosine * sx
    py = hy - cosine * sy
    pz = hz - cosine * sz
    sine = math.sqrt(px * px + py * py + pz * pz)
    theta = math.atan2(sine, cosine)
    if sine > PARALLEL_SINE:
        nx = px / sine
        ny = py / sine
        nz = pz / sine
    else:
        nx = major[0]
        ny = major[1]
        nz = major[2]
    lx = look[0] * nx + look[1] * ny + look[2] * nz
    lz = look[0] * sx + look[1] * sy + look[2] * sz
    return PencilFrame(sine, theta, nx, ny, nz, lx, lz)


@njit(cache=True, inline='always')
def angular_spread(ax: float, ay: float, az: float, shape: np.ndarray, var_major: float, var_minor: float,
                   r: float, nx: float, ny: float, nz: float, threshold: float) -> AngularSpread:
    r"""Step 4: covariance of the pencil's angles seen from the OM in the axes :math:`(\hat x, \hat y)`.

    On the axes :math:`(\hat a, \hat b)` of the pencil

    .. math::
        m_{aa} = \sigma^2_{major} + \frac{\hat a^T\Sigma\hat a}{r^2}, \quad
        m_{bb} = \sigma^2_{minor} + \frac{\hat b^T\Sigma\hat b}{r^2}, \quad
        m_{ab} = \frac{\hat a^T\Sigma\hat b}{r^2}

    (the position spread :math:`\Sigma` seen at the distance :math:`r`).
    With :math:`c = \hat a\cdot\hat x`, :math:`s = \hat b\cdot\hat x` and
    :math:`\hat y = c\,\hat b - s\,\hat a`:

    .. math::
        C_{xx} = c^2 m_{aa} + 2cs\,m_{ab} + s^2 m_{bb}, \quad
        C_{yy} = s^2 m_{aa} - 2cs\,m_{ab} + c^2 m_{bb}, \quad
        C_{xy} = cs\,(m_{bb} - m_{aa}) + (c^2 - s^2)\,m_{ab} .

    The pencil is wide when :math:`\max(C_{xx}, C_{yy}) + |C_{xy}|` exceeds
    ``threshold``. That sum is at most :math:`\tfrac32\operatorname{tr} m`,
    so a pencil with :math:`\tfrac32(m_{aa} + m_{bb}) \le` ``threshold`` is
    narrow without the projection.

    Parameters
    ----------
    ax, ay, az : float
        Major axis :math:`\hat a` of the pencil.
    shape : (7,) array
        Row of :func:`lighthit._prompt_numba.pencil_shape`.
    var_major, var_minor : float
        Direction variances on :math:`\hat a` and :math:`\hat b`, rad^2.
    r : float
        Distance to the OM, m.
    nx, ny, nz : float
        The axis :math:`\hat x` (:func:`pencil_frame`).
    threshold : float
        ``covariance_tolerance`` times :math:`\theta^2 + (R/r)^2`.

    Returns
    -------
    AngularSpread

    Example
    -------
    A pencil along :math:`z` with the major axis along :math:`\hat x`:

    >>> from lighthit._prompt_numba import pencil_shape
    >>> shape = pencil_shape(direction=np.array([[0.0, 0.0, 1.0]]), major=np.array([[1.0, 0.0, 0.0]]),
    ...     position_covariance=np.zeros((1, 6)))
    >>> angular_spread(ax=1.0, ay=0.0, az=0.0, shape=shape[0], var_major=0.01, var_minor=0.04, r=3.0,
    ...     nx=1.0, ny=0.0, nz=0.0, threshold=0.001)
    AngularSpread(cxx=0.01, cyy=0.04, cxy=0.0, wide=True)
    """
    m11 = max(0., var_major + shape[3] / (r * r))
    m22 = max(0., var_minor + shape[4] / (r * r))
    m12 = shape[5] / (r * r)
    cxx = 0.
    cyy = 0.
    cxy = 0.
    wide = False
    if 1.5 * (m11 + m22) > threshold:
        ca = ax * nx + ay * ny + az * nz
        sa = shape[0] * nx + shape[1] * ny + shape[2] * nz
        cxx = ca * ca * m11 + 2 * ca * sa * m12 + sa * sa * m22
        cyy = sa * sa * m11 - 2 * ca * sa * m12 + ca * ca * m22
        cxy = ca * sa * (m22 - m11) + (ca * ca - sa * sa) * m12
        wide = max(cxx, cyy) + abs(cxy) > threshold
    return AngularSpread(cxx, cyy, cxy, wide)


@njit(cache=True, inline='always')
def angle_cell(theta: float, sine: float, r: float, cap: float, R: float, theta_min: float,
               log_theta_ratio: float, theta_thresholds: np.ndarray | None, theta_lut: np.ndarray | None,
               theta_first: int) -> AngleCell:
    r"""Step 5: the branch, the coordinate and the angle cell.

    Parameters
    ----------
    theta, sine : float
        :math:`\theta` (rad) and its sine.
    r, cap, R : float
        :math:`r` (m), :math:`\alpha` (rad) and the glass radius (m).
    theta_min, log_theta_ratio : float
        :math:`\theta_{lo}` (rad) and :math:`\ln(1 + q)` of the angle cells.
    theta_thresholds, theta_lut, theta_first : optional
        Tables of :mod:`lighthit._receiver_angle_cells`.

    Returns
    -------
    AngleCell

    Example
    -------
    A pencil 0.05 rad from the OM direction 3 m away enters the glass
    (:math:`\alpha = 0.072`):

    >>> cell = angle_cell(theta=0.05, sine=math.sin(0.05), r=3.0, cap=math.asin(0.216 / 3.0), R=0.216,
    ...     theta_min=2e-3, log_theta_ratio=math.log1p(0.08), theta_thresholds=None, theta_lut=None,
    ...     theta_first=0)
    >>> bool(cell.hit), round(cell.coordinate, 6), cell.index
    (True, 0.694155, 42)
    """
    hit = theta <= cap
    coordinate = r * sine / R if hit else theta
    index = theta_cell(theta=theta, theta_lo=theta_min, log_theta_ratio=log_theta_ratio, thresholds=theta_thresholds,
                       lut=theta_lut, first=theta_first)
    return AngleCell(hit, coordinate, index)


@njit(cache=True, inline='always')
def _add_geometry(row, mass, r, coordinate, t_emit, tau, cxx, cxy, cyy):
    r"""Step 6: add the light-weighted geometry of a pencil to its group.

    The mean and the sum of squared deviations of :math:`\tau` are updated
    one pencil at a time (Welford):
    :math:`\bar\tau \mathrel{+}= m(\tau - \bar\tau)/M`,
    :math:`S \mathrel{+}= m(\tau - \bar\tau_{old})(\tau - \bar\tau_{new})`.
    """
    new_mass = row[MASS] + mass
    difference = tau - row[MEAN_ARRIVAL]
    row[MEAN_ARRIVAL] += mass / new_mass * difference
    row[ARRIVAL_SQUARES] += mass * difference * (tau - row[MEAN_ARRIVAL])
    row[MASS] = new_mass
    row[SUM_RADIUS] += mass * r
    row[SUM_COORDINATE] += mass * coordinate
    row[SUM_EMISSION] += mass * t_emit
    row[SUM_COVARIANCE_XX] += mass * cxx
    row[SUM_COVARIANCE_XY] += mass * cxy
    row[SUM_COVARIANCE_YY] += mass * cyy


@njit(cache=True, inline='always')
def _add_pencil(row, w0, w2, sx, sy, sz, look_monomials, frame, look, polynomial, powers, monomials, coordinate,
                geometry, spread):
    r"""Step 6: add one pencil to the sums of its group.

    A wide group (``look_monomials``) sums the monomials of the OM axis
    :math:`(l_x, l_y, l_z)`, with :math:`l_y = \hat\ell\cdot(\hat s\times\hat x)`;
    a narrow one the ten :math:`w\,v_m`. The geometry is weighted by
    :math:`|w_0|`, or :math:`|w_2|` when :math:`w_0 = 0` (module docstring,
    Choices).
    """
    if look_monomials:
        yx = sy * frame.nz - sz * frame.ny
        yy = sz * frame.nx - sx * frame.nz
        yz = sx * frame.ny - sy * frame.nx
        ly = look[0] * yx + look[1] * yy + look[2] * yz
        add_look_monomials(row=row, w0=w0, w2=w2, lx=frame.lx, ly=ly, lz=frame.lz, powers=powers,
                           monomials=monomials)
    else:
        add_narrow_moments(row=row, w0=w0, w2=w2, x=frame.lx, z=frame.lz, polynomial=polynomial)
    mass = abs(w0) if w0 != 0. else abs(w2)
    _add_geometry(row, mass, geometry.r, coordinate, geometry.t_emit, geometry.tau, spread.cxx, spread.cxy,
                  spread.cyy)


# ---------------------------------------------------------------------------
# Steps 7-8: the width of a group and the regrouping
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def _group_summary(row, hit, R):
    """Step 7: the means of a group from its sums."""
    mass = row[MASS]
    r = row[SUM_RADIUS] / mass
    cap = math.asin(R / r)
    clock = row[SUM_EMISSION] / mass
    spread = math.sqrt(12 * max(0., row[ARRIVAL_SQUARES] / mass))
    theta = _angle_of_group(hit, row[SUM_COORDINATE] / mass, r, R)
    cxx = max(0., row[SUM_COVARIANCE_XX] / mass)
    cxy = row[SUM_COVARIANCE_XY] / mass
    cyy = max(0., row[SUM_COVARIANCE_YY] / mass)
    return GroupSummary(mass, r, cap, clock, spread, theta, cxx, cxy, cyy)


@njit(cache=True)
def _empty_nodes(count):
    """Storage for ``count`` nodes of the width rules."""
    return GroupNodes(np.empty(count), np.empty(count), np.empty(count), np.empty(count),
                      np.empty((count, 2, 10)), np.empty(count))


@njit(cache=True, inline='always')
def _set_node(nodes, index, group, theta, mass):
    """Node ``index``: the radius, clock and window of ``group`` at the angle ``theta`` with the light ``mass``."""
    nodes.radii[index] = group.r
    nodes.angles[index] = theta
    nodes.clocks[index] = group.clock
    nodes.spreads[index] = group.spread
    nodes.masses[index] = mass


@njit(cache=True, inline='always')
def _emit_group(nodes, emitted, group, row):
    """Step 7 of a narrow group: one node, the group itself. Returns the nodes emitted so far."""
    _set_node(nodes, emitted, group, group.theta, group.mass)
    for m in range(10):
        nodes.moments[emitted, 0, m] = row[m]
        nodes.moments[emitted, 1, m] = row[20 + m]
    return emitted + 1


@njit(cache=True, inline='always')
def _emit_two_angles(nodes, emitted, group, row, tangent, weighted_sec2):
    r"""Step 7 of the screening: two angles on the principal axes of :math:`C`.

    The principal variances are :math:`\tfrac12(C_{xx} + C_{yy}) \pm
    \sqrt{\tfrac14(C_{xx} - C_{yy})^2 + C_{xy}^2}` and the major axis turns
    by :math:`\psi = \tfrac12\operatorname{atan2}(2C_{xy}, C_{xx} - C_{yy})`
    from :math:`\hat x`; the mean angle :math:`(\theta, 0)` has the
    components :math:`(\theta\cos\psi, -\theta\sin\psi)` on the principal axes.
    Returns the nodes emitted so far.
    """
    half = (group.cxx + group.cyy) / 2
    half_split = math.sqrt(max(0., (group.cxx - group.cyy) ** 2 / 4 + group.cxy * group.cxy))
    psi = .5 * math.atan2(2 * group.cxy, group.cxx - group.cyy)
    rule = screening.radial_rule(u=math.cos(psi) * group.theta, v=-math.sin(psi) * group.theta,
                                 var_u=max(0., half + half_split), var_v=max(0., half - half_split),
                                 cap=group.cap, tangent=tangent, weighted_sec2=weighted_sec2)
    for probability, sample_theta in ((rule.p0, rule.theta0), (rule.p1, rule.theta1)):
        if probability == 0:
            continue
        _set_node(nodes, emitted, group, sample_theta, probability * group.mass)
        nodes.moments[emitted, 0] = probability * row[:10]
        nodes.moments[emitted, 1] = probability * row[20:30]
        emitted += 1
    return emitted


@njit(cache=True, inline='always')
def tilted_frame(h0: float, h2: float, l11: float, l21: float, l22: float, xi0: float,
                 xi1: float, rotation: np.ndarray) -> float:
    r"""Step 7: the direction of a group tilted by :math:`L\xi` and the OM angle seen from it.

    In the frame of the group the OM direction is
    :math:`\hat h = (h_0, 0, h_2) = (\sin\theta, 0, \cos\theta)`. The tilted direction is
    :math:`\hat z' \propto (L_{11}\xi_0,\ L_{21}\xi_0 + L_{22}\xi_1,\ 1)`;
    :math:`\hat x'` is the part of :math:`\hat h` normal to it and
    :math:`\hat y' = \hat z'\times\hat x'`. The columns of ``rotation`` are
    set to :math:`\hat x', \hat y', \hat z'`.

    Parameters
    ----------
    h0, h2 : float
        :math:`\sin\theta`, :math:`\cos\theta` of the group.
    l11, l21, l22 : float
        Cholesky factor :math:`L` of :math:`C`, rad.
    xi0, xi1 : float
        The node :math:`\xi` of the standard normal rule.
    rotation : (3, 3) array
        Written in place.

    Returns
    -------
    float
        The angle between :math:`\hat z'` and :math:`\hat h`, rad.

    Example
    -------
    With no tilt the frame stays and the angle is that of :math:`\hat h`:

    >>> rotation = np.empty((3, 3))
    >>> angle = tilted_frame(h0=1.0, h2=0.0, l11=0.0, l21=0.0, l22=0.0, xi0=0.0, xi1=0.0,
    ...     rotation=rotation)
    >>> round(angle, 6), rotation[:, 2].tolist()
    (1.570796, [0.0, 0.0, 1.0])
    """
    z0 = l11 * xi0
    z1 = l21 * xi0 + l22 * xi1
    z2 = 1.
    norm = math.sqrt(z0 * z0 + z1 * z1 + z2 * z2)
    z0 /= norm
    z1 /= norm
    z2 /= norm
    cosine = min(1., max(-1., h0 * z0 + h2 * z2))
    x0 = h0 - cosine * z0
    x1 = -cosine * z1
    x2 = h2 - cosine * z2
    sine = math.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
    sample_theta = math.atan2(sine, cosine)
    if sine > PARALLEL_SINE:
        x0 /= sine
        x1 /= sine
        x2 /= sine
    else:
        x0 = 1. - z0 * z0
        x1 = -z0 * z1
        x2 = -z0 * z2
        norm = math.sqrt(x0 * x0 + x1 * x1 + x2 * x2)
        x0 /= norm
        x1 /= norm
        x2 /= norm
    rotation[0, 0] = x0
    rotation[1, 0] = x1
    rotation[2, 0] = x2
    rotation[0, 1] = z1 * x2 - z2 * x1
    rotation[1, 1] = z2 * x0 - z0 * x2
    rotation[2, 1] = z0 * x1 - z1 * x0
    rotation[0, 2] = z0
    rotation[1, 2] = z1
    rotation[2, 2] = z2
    return sample_theta


@njit(cache=True, inline='always')
def _emit_cubature(nodes, emitted, group, row, raw, rotation, polynomial, gauss_x, gauss_w):
    r"""Step 7 of a wide group: the Gauss-Hermite nodes :math:`L\xi`, each turned into its own frame.

    :math:`L` is the Cholesky factor of :math:`C`: :math:`L_{11} = \sqrt{C_{xx}}`,
    :math:`L_{21} = C_{xy}/L_{11}`, :math:`L_{22} = \sqrt{C_{yy} - L_{21}^2}`.
    ``raw`` and ``rotation`` are work space. Returns the nodes emitted so far.
    """
    l11 = math.sqrt(group.cxx)
    l21 = group.cxy / l11 if l11 > 0 else 0.
    l22 = math.sqrt(max(0., group.cyy - l21 * l21))
    for m in range(20):
        raw[0, m] = row[m]
        raw[1, m] = row[20 + m]
    h0 = math.sin(group.theta)
    h2 = math.cos(group.theta)
    for first in range(len(gauss_x)):
        for second in range(len(gauss_x)):
            weight = gauss_w[first] * gauss_w[second]
            sample_theta = tilted_frame(h0=h0, h2=h2, l11=l11, l21=l21, l22=l22, xi0=gauss_x[first],
                                        xi1=gauss_x[second], rotation=rotation)
            _set_node(nodes, emitted, group, sample_theta, weight * group.mass)
            rotate_weights_into(out=nodes.moments[emitted], raw=raw, rotation=rotation,
                                polynomial=polynomial, weight=weight)
            emitted += 1
    return emitted


@njit(cache=True)
def _regroup(radii, angles, clocks, spreads, moments, masses, R, radial_log_step, clock_step, theta_min,
             theta_ratio, speed_ref, theta_thresholds=None, theta_lut=None, theta_first=0, last_arrival=np.inf):
    r"""Step 8: sum the nodes of the width rules back onto the cells of step 5.

    The cells are those of :func:`pencil_groups` with :math:`\tau = t_e + r/v_{ref}`
    of the node. The moments add; :math:`r`, the coordinate and :math:`t_e`
    are averaged with the node masses. The variance of :math:`\tau` pools the
    spread of the node means and the windows of the nodes, each of variance
    :math:`w^2/12`: :math:`S \mathrel{+}= m\,((\tau - \bar\tau_{old})(\tau -
    \bar\tau_{new}) + w^2/12)`. The rows use the columns of
    :func:`pencil_groups` (moments of field 0 in 0-9, of field 2 in 20-29).

    Parameters
    ----------
    radii, angles, clocks, spreads : (S,) arrays
        Nodes: :math:`r` (m), :math:`\theta` (rad), :math:`t_e` and window
        width (ns).
    moments : (S, 2, 10) array
        :math:`\sum w\,v_m` of the nodes.
    masses : (S,) array
        Light of the nodes, for the means.
    R : float
        Glass radius, m.
    radial_log_step, clock_step, theta_min, theta_ratio : float
        Cells: :math:`\delta_r` of :math:`\ln r`, :math:`\delta_\tau` (ns),
        :math:`\theta_{lo}` and the relative width of the angle cells.
    speed_ref : float
        :math:`v_{ref}`, m/ns.
    theta_thresholds, theta_lut, theta_first : optional
        Tables of :mod:`lighthit._receiver_angle_cells`.
    last_arrival : float
        :math:`\tau_{last}`, ns, as in :func:`pencil_groups`.

    Returns
    -------
    RegroupedNodes
        In the order of the first node of every group.
    """
    table = _empty_table(len(radii) // 2)
    used = 0
    log_theta = math.log1p(theta_ratio)
    last_r = 0.
    cap = 0.
    radial_cell = 0
    flight = 0.
    for p in range(len(radii)):
        r = radii[p]
        theta = angles[p]
        if p == 0 or r != last_r:
            cap = math.asin(R / r)
            radial_cell = int(math.floor(math.log(r) / radial_log_step))
            flight = r / speed_ref
            last_r = r
        cell = angle_cell(theta=theta, sine=math.sin(theta), r=r, cap=cap, R=R, theta_min=theta_min,
                          log_theta_ratio=log_theta, theta_thresholds=theta_thresholds, theta_lut=theta_lut,
                          theta_first=theta_first)
        tau = min(clocks[p] + flight, last_arrival)
        if used == len(table.keys):
            table = _grow_groups(table)
        used, index = _group_row(table, used, radial_cell, int(math.floor(tau / clock_step)), int(cell.hit),
                                  cell.index, 0)
        row = table.values[index]
        for field in range(2):
            for m in range(10):
                row[field * 20 + m] += moments[p, field, m]
        mass = masses[p]
        new_mass = row[MASS] + mass
        difference = tau - row[MEAN_ARRIVAL]
        row[MEAN_ARRIVAL] += mass / new_mass * difference
        row[ARRIVAL_SQUARES] += mass * (difference * (tau - row[MEAN_ARRIVAL]) + spreads[p] * spreads[p] / 12)
        row[MASS] = new_mass
        row[SUM_RADIUS] += mass * r
        row[SUM_COORDINATE] += mass * cell.coordinate
        row[SUM_EMISSION] += mass * clocks[p]
    out_r = np.empty(used)
    out_theta = np.empty(used)
    out_clock = np.empty(used)
    out_spread = np.empty(used)
    out_moments = np.empty((used, 2, 10))
    for j in range(used):
        row = table.values[j]
        mass = row[MASS]
        r = row[SUM_RADIUS] / mass
        out_r[j] = r
        out_theta[j] = _angle_of_group(table.keys[j, 2], row[SUM_COORDINATE] / mass, r, R)
        out_clock[j] = row[SUM_EMISSION] / mass
        out_spread[j] = math.sqrt(12 * max(0., row[ARRIVAL_SQUARES] / mass))
        out_moments[j, 0] = row[:10]
        out_moments[j, 1] = row[20:30]
    return RegroupedNodes(out_r, out_theta, out_clock, out_spread, out_moments)


class EmittedNodes(NamedTuple):
    """The nodes of step 7 (:func:`_emit_nodes`).

    Attributes
    ----------
    nodes : GroupNodes
        Storage of the nodes.
    count : int
        Nodes emitted.
    shape_samples : int
        Nodes of the wide groups.
    """
    nodes: GroupNodes
    count: int
    shape_samples: int


@njit(cache=True)
def _emit_nodes(table, used, R, radial_only, polynomial, gauss_x, gauss_w):
    """Step 7: one node per narrow group; the nodes of the width rule per wide one, two angles in screening."""
    wide_groups = 0
    for j in range(used):
        if table.keys[j, 4] != 0:
            wide_groups += 1
    nodes_per_wide = 2 if radial_only else len(gauss_x) ** 2
    nodes = _empty_nodes(used + wide_groups * (nodes_per_wide - 1))
    emitted = 0
    shape_samples = 0
    raw = np.empty((2, 20))
    rotation = np.empty((3, 3))
    for j in range(used):
        row = table.values[j]
        group = _group_summary(row, table.keys[j, 2], R)
        if table.keys[j, 4] == 0:
            emitted = _emit_group(nodes, emitted, group, row)
            continue
        before = emitted
        if radial_only:
            emitted = _emit_two_angles(nodes, emitted, group, row, gauss_x, gauss_w)
        else:
            emitted = _emit_cubature(nodes, emitted, group, row, raw, rotation, polynomial, gauss_x, gauss_w)
        shape_samples += emitted - before
    return EmittedNodes(nodes, emitted, shape_samples)


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

# 4.3-4.5 ms for the 14,116 pencils of notebooks/order1.ipynb, with the frame and pencil checks of
# FirstEntryAtlas.pencil_groups (one thread, 2026-12-12, loaded machine):
# NUMBA_NUM_THREADS=1 python scripts/time_order1.py
@njit(cache=True, nogil=True)
def pencil_groups(receiver: np.ndarray, look: np.ndarray, origin: float, position: np.ndarray,
                  direction: np.ndarray, w0: np.ndarray, w2: np.ndarray, clocks: np.ndarray,
                  major: np.ndarray, var_major: np.ndarray, var_minor: np.ndarray, shape: np.ndarray,
                  polynomial: np.ndarray, R: float, radial_log_step: float, clock_step: float,
                  theta_min: float, theta_ratio: float, speed_ref: float, gauss_x: np.ndarray,
                  gauss_w: np.ndarray, covariance_tolerance: float, selected: np.ndarray | None = None,
                  radial_only: bool = False, hierarchy_parent: np.ndarray | None = None,
                  next_node: np.ndarray | None = None, hierarchy_smoothing: float = 6.,
                  theta_thresholds: np.ndarray | None = None, theta_lut: np.ndarray | None = None,
                  theta_first: int = 0, geometry_ids: np.ndarray | None = None, geometry_count: int = 0,
                  hierarchy_time_var: np.ndarray | None = None, hierarchy_time_var_max: float = 0.,
                  r_min: float = 0., r_max: float = np.inf, last_arrival: float = np.inf) -> PencilGroups:
    r"""The groups of the pencils seen from one OM (steps 1-8 of the module docstring).

    Parameters
    ----------
    receiver : (3,) array
        OM centre :math:`\mathbf o`, m.
    look : (3,) array
        OM axis :math:`\hat\ell`.
    origin : float
        Clock origin of the OM, ns; :math:`t_e` = pencil time - ``origin``.
    position, direction, w0, w2, clocks, major, var_major, var_minor
        Pencils (:class:`lighthit._prompt_numba.Pencils`); ``clocks`` is their
        time.
    shape : (P, 7) array
        :func:`lighthit._prompt_numba.pencil_shape` of the pencils.
    polynomial : (4,) array
        OM acceptance :math:`a_0..a_3`.
    R : float
        Glass radius, m.
    radial_log_step, clock_step, theta_min, theta_ratio : float
        Cells: ``merge_log_r``, ``merge_tau_ns`` (ns), ``merge_theta_min``
        (rad), ``merge_theta_ratio`` of ``PromptConfig``.
    speed_ref : float
        :math:`v_{ref}`, the fastest group speed of the tables, m/ns.
    gauss_x, gauss_w : arrays
        The width rule: nodes and weights of the standard normal (cubature
        of step 7); for ``radial_only`` the rule
        :func:`lighthit._receiver_screening.inverse_angle_rule`
        (``tangent``, ``weighted_sec2``).
    covariance_tolerance : float
        Relative angular variance above which a pencil is wide.
    selected : (S,) int64 array, optional
        Only these pencils.
    radial_only : bool
        Screening: two angles per wide group and no spread for pencils
        pointing away from the OM.
    hierarchy_parent, next_node : (P,) int64 arrays, optional
        Pencils in preorder with parents (``-2``) before their children
        (step 2).
    hierarchy_smoothing : float
        The distance of a standing parent from the cone, in spreads.
    theta_thresholds, theta_lut, theta_first : optional
        Tables of the angle cells.
    geometry_ids : (P,) int64 array, optional
        Shared emission geometries
        (:func:`lighthit._receiver_emission_geometry.share_pencil_geometry`).
    geometry_count : int
        Their number.
    hierarchy_time_var : (P,) array, optional
        Variance of the children's times about a parent, ns^2; a parent with
        more than ``hierarchy_time_var_max`` does not stand for them.
    hierarchy_time_var_max : float
        That limit, ns^2.
    r_min, r_max : float
        Radial range of the tables, m.
    last_arrival : float
        :math:`\tau_{last}`, ns: light that arrives later than this after
        the clock of the OM is needed in the charge alone and shares one
        clock cell.

    Returns
    -------
    PencilGroups

    Example
    -------
    One narrow pencil along :math:`z` from the origin, the OM at
    :math:`(1, 0, 3)` m: one group at :math:`r = \sqrt{10}` m and
    :math:`\theta = \arctan(1/3)`, carrying :math:`v_1 = a_0 = 1`. The width
    rule is the 3-node Gauss-Hermite rule of the standard normal:

    >>> from lighthit._prompt_numba import pencil_shape
    >>> nodes, weights = np.polynomial.hermite.hermgauss(3)
    >>> direction, major = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])
    >>> groups = pencil_groups(receiver=np.array([1.0, 0.0, 3.0]), look=np.array([0.0, 0.0, 1.0]),
    ...     origin=0.0, position=np.zeros((1, 3)), direction=direction, w0=np.ones(1), w2=np.zeros(1),
    ...     clocks=np.zeros(1), major=major, var_major=np.zeros(1), var_minor=np.zeros(1),
    ...     shape=pencil_shape(direction=direction, major=major, position_covariance=np.zeros((1, 6))),
    ...     polynomial=np.array([1.0, 0.0, 0.0, 0.0]), R=0.216, radial_log_step=0.02, clock_step=0.5,
    ...     theta_min=2e-3, theta_ratio=0.08, speed_ref=0.22, gauss_x=nodes * np.sqrt(2.0),
    ...     gauss_w=weights / np.sqrt(np.pi), covariance_tolerance=1 / 36)
    >>> groups.radii.round(6).tolist(), groups.angles.round(6).tolist(), float(groups.moments[0, 0, 0])
    ([3.162278], [0.321751], 1.0)
    """
    table = _empty_table(len(w0) // 32)
    used = 0
    log_theta = math.log1p(theta_ratio)
    powers = np.empty((3, 4))
    monomials = 10 if polynomial[3] == 0. else 20
    store = _empty_store(geometry_count)

    count = len(w0) if selected is None else len(selected)
    cursor = 0
    inside = 0
    outside = 0
    while cursor < count:
        index = cursor
        cursor += 1
        p = index if selected is None else selected[index]
        if w0[p] == 0. and w2[p] == 0.:
            continue

        # 1. geometry, from the store when the emission point is shared;
        # a parent inside the glass or outside the tables descends to its children
        found = _find_geometry(store=store, shared=-1 if geometry_ids is None else geometry_ids[p],
                               receiver=receiver, position=position[p], t_emit=clocks[p] - origin, R=R,
                               r_min=r_min, r_max=r_max, speed_ref=speed_ref, radial_log_step=radial_log_step,
                               clock_step=clock_step, last_arrival=last_arrival)
        if found.status == INSIDE_GLASS:
            inside += 1
            continue
        if found.status == OUTSIDE_TABLES:
            outside += 1
            continue
        geometry = found.geometry
        sx = direction[p, 0]
        sy = direction[p, 1]
        sz = direction[p, 2]

        # 2. a parent stands for its children (the next pencils, then
        # skipped) or descends to them (and is skipped itself)
        if hierarchy_parent is not None and hierarchy_parent[p] == -2:
            if not parent_stands(geometry=geometry, sx=sx, sy=sy, sz=sz, var_major=var_major[p],
                                 position_trace=shape[p, 6], smoothing=hierarchy_smoothing):
                continue
            if (hierarchy_time_var is not None and hierarchy_time_var[p] > hierarchy_time_var_max
                    and not _all_late(clocks, p + 1, next_node[p],
                                      origin + last_arrival + CELL_CROSSING_NS - geometry.r / speed_ref)):
                continue
            cursor = next_node[p]

        # 3. frame of the pencil
        cosine = min(1., max(-1., geometry.hx * sx + geometry.hy * sy + geometry.hz * sz))
        frame = pencil_frame(hx=geometry.hx, hy=geometry.hy, hz=geometry.hz, sx=sx, sy=sy, sz=sz,
                             cosine=cosine, major=major[p], look=look)

        # 4. angular spread seen from the OM
        r = geometry.r
        threshold = covariance_tolerance * (frame.theta * frame.theta + (R / r) ** 2)
        spread = angular_spread(ax=major[p, 0], ay=major[p, 1], az=major[p, 2], shape=shape[p],
                                var_major=var_major[p], var_minor=var_minor[p], r=r, nx=frame.nx,
                                ny=frame.ny, nz=frame.nz, threshold=threshold)
        wide = spread.wide and not (radial_only and frame.theta > math.pi / 2)

        # 5. cell of the group
        cell = angle_cell(theta=frame.theta, sine=frame.sine, r=r, cap=geometry.cap, R=R,
                          theta_min=theta_min, log_theta_ratio=log_theta, theta_thresholds=theta_thresholds,
                          theta_lut=theta_lut, theta_first=theta_first)
        if used == len(table.keys):
            table = _grow_groups(table)
        used, row_index = _group_row(table, used, geometry.radial_cell, geometry.clock_cell, int(cell.hit),
                                      cell.index, int(wide))
        row = table.values[row_index]

        # 6. sums of the group
        _add_pencil(row=row, w0=w0[p], w2=w2[p], sx=sx, sy=sy, sz=sz, look_monomials=wide and not radial_only,
                    frame=frame, look=look, polynomial=polynomial, powers=powers, monomials=monomials,
                    coordinate=cell.coordinate, geometry=geometry, spread=spread)

    # 7. one node per narrow group, the nodes of the width rule per wide one
    emitted_nodes = _emit_nodes(table=table, used=used, R=R, radial_only=radial_only, polynomial=polynomial,
                                gauss_x=gauss_x, gauss_w=gauss_w)
    nodes = emitted_nodes.nodes
    emitted = emitted_nodes.count
    shape_samples = emitted_nodes.shape_samples

    # 8. the nodes back onto the cells
    regrouped = _regroup(radii=nodes.radii[:emitted], angles=nodes.angles[:emitted],
                         clocks=nodes.clocks[:emitted], spreads=nodes.spreads[:emitted],
                         moments=nodes.moments[:emitted], masses=nodes.masses[:emitted], R=R,
                         radial_log_step=radial_log_step, clock_step=clock_step, theta_min=theta_min,
                         theta_ratio=theta_ratio, speed_ref=speed_ref, theta_thresholds=theta_thresholds,
                         theta_lut=theta_lut, theta_first=theta_first, last_arrival=last_arrival)
    radii = regrouped.radii
    for k in range(len(radii)):
        radii[k] = min(r_max, max(r_min, radii[k]))
    return PencilGroups(radii, regrouped.angles, regrouped.clocks, regrouped.spreads, regrouped.moments,
                        shape_samples, inside, outside)
