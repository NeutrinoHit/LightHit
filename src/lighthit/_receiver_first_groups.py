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
:math:`\mathbf o`                                         ``OMPose.centre``                               m
:math:`\hat\ell`                                          ``OMPose.look``, OM axis (unit)                 1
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
   keep it in a store (:func:`_shared_geometry`).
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
   ``theta_min``, then cells of relative width ``merge_theta_ratio``.
6. **Sums** of a cell (:func:`_add_pencil`): for a narrow pencil the ten
   :math:`w\,v_m` of both Cherenkov fields; for a wide one the monomials
   :math:`l_x^i l_y^j l_z^k`, :math:`i + j + k \le 3`, of the OM axis, which
   can be turned into any frame later; the light-weighted sums of
   :math:`r`, of the coordinate (:math:`r\sin\theta/R` inside the cone of the
   glass, :math:`\theta` outside), of :math:`t_e`, of :math:`C`, and the mean
   and variance of :math:`\tau` (:func:`_add_geometry`).
7. **Width** (:func:`_emit_group`): a narrow group is one node; the mean
   direction of a wide group (:func:`_emit_cubature`) is tilted by the
   nodes :math:`L\xi` of a Gauss-Hermite rule of :math:`C` (:math:`L` its
   Cholesky factor), each node turned into its own frame
   with its own :math:`\theta` (:func:`tilted_frame`). The screening pass
   uses two angles instead (:func:`_emit_two_angles`,
   :func:`lighthit._receiver_screening.radial_rule`).
8. **Regroup** (:func:`_regroup`): the nodes of one group after another go
   back onto the cells of step 5 (:func:`_add_nodes`), so the width raises
   the accuracy of the angular integral without raising the number of table
   reads; then the means of every cell (:func:`_cell_means`).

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
from ._jit import njit

from . import _receiver_screening as screening
from ._receiver_acceptance_moments import add_look_monomials, add_narrow_moments, rotate_weights_into
from ._receiver_angle_cells import theta_cell
from ._receiver_emission_geometry import mix_bits
from ._receiver_first_lookup import MOMENTS
from ._prompt_numba import minor_axis

#: Monomials of the OM axis up to the third degree and up to the second. An
#: acceptance without :math:`a_3` needs only the second.
MONOMIALS = 20
QUADRATIC_MONOMIALS = 10

#: Columns of a group row in :func:`pencil_groups`: the sums of the geometry,
#: then the :math:`w_0`-weighted sums of field 0 and the :math:`w_2`-weighted
#: ones of field 2 (:func:`_field_columns`). A field takes as many columns as
#: there are monomials in use; a narrow group fills ``MOMENTS`` of them.
MASS = 0
SUM_RADIUS = 1
SUM_COORDINATE = 2
SUM_EMISSION = 3
MEAN_ARRIVAL = 4
ARRIVAL_SQUARES = 5
SUM_COVARIANCE_XX = 6
SUM_COVARIANCE_XY = 7
SUM_COVARIANCE_YY = 8
FIELDS = 9

#: Columns of the keys of a group row: the clock cell, and the other cells
#: packed into one integer (:func:`_packed_cells`).
KEY_CLOCK, KEY_PACKED = range(2)
KEY_COLUMNS = 2

#: Bits of the angle cell in the packed key; the two lowest bits hold ``hit``
#: and ``wide``. An angle cell counts steps of :math:`\ln(1 + q)` from
#: ``theta_min`` up to :math:`\pi`: 96 for the steps of 8 % from 2 mrad.
ANGLE_BITS = 30

#: A sine of the angle to the OM direction at or below this (zero, or a
#: subnormal float) has no direction to normalise; the frame then takes
#: another axis as :math:`\hat x`. Every larger sine is normalised, even one
#: of round-off size: at :math:`\theta = 0` the tables are symmetric about
#: :math:`\hat z`, so the choice of :math:`\hat x` does not change the charge.
PARALLEL_SINE = 1e-300

#: Largest difference of the flights from two children of one parent pixel to
#: an OM, ns: the diagonal of a position cell of 0.5 m at 0.22 m/ns is 3.9 ns.
CELL_CROSSING_NS = 5.0

#: First capacity of the table of groups: a row per ``PENCILS_PER_GROUP``
#: pencils, at most ``FIRST_ROWS``. The table doubles when it is full; the
#: size changes the memory alone, the groups keep the order of their first pencil.
PENCILS_PER_GROUP = 32
FIRST_ROWS = 32768

#: Columns of a row of the geometry store: the fields of
#: :class:`PencilGeometry` before the cells.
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


class OMPose(NamedTuple):
    r"""One OM, from which the pencils are seen.

    Attributes
    ----------
    centre : (3,) array
        :math:`\mathbf o`, m.
    look : (3,) array
        :math:`\hat\ell`.
    origin : float
        Clock origin, ns; :math:`t_e` = pencil time - ``origin``.
    """
    centre: np.ndarray
    look: np.ndarray
    origin: float


class SourcePencils(NamedTuple):
    """The pencils of a source (:func:`source_pencils`), one row each.

    Attributes
    ----------
    position, direction : (P, 3) arrays
        Mean emission point (m) and unit direction :math:`\\hat s`.
    w0, w2 : (P,) arrays
        Light of the two Cherenkov fields, photons nm.
    clocks : (P,) array
        Mean emission time, ns.
    major : (P, 3) array
        Major axis of the direction spread.
    var_major, var_minor : (P,) arrays
        Variances of the direction along the major and minor axes, rad^2.
    shape : (P, 4) array
        :func:`lighthit._prompt_numba.pencil_shape`.
    """
    position: np.ndarray
    direction: np.ndarray
    w0: np.ndarray
    w2: np.ndarray
    clocks: np.ndarray
    major: np.ndarray
    var_major: np.ndarray
    var_minor: np.ndarray
    shape: np.ndarray


class CellGrid(NamedTuple):
    r"""The cells of the groups: what steps 1, 5 and 8 need to place a pencil.

    Attributes
    ----------
    R : float
        Glass radius, m.
    speed_ref : float
        :math:`v_{ref}`, the fastest group speed of the tables, m/ns.
    radial_log_step, clock_step : float
        :math:`\delta_r` of :math:`\ln r` and :math:`\delta_\tau` (ns): ``merge_log_r``
        and ``merge_tau_ns`` of ``PromptConfig``.
    theta_min, log_theta_ratio : float
        :math:`\theta_{lo}` (rad) and :math:`\ln(1 + q)` of the angle cells, from
        ``merge_theta_min`` and :math:`q` = ``merge_theta_ratio``.
    theta_thresholds, theta_lut, theta_first
        Tables of :mod:`lighthit._receiver_angle_cells`; empty arrays take the logarithm.
    last_arrival : float
        :math:`\tau_{last}`, ns: light that arrives later is needed in the
        charge alone and counts as arriving then, in one clock cell.
    """
    R: float
    speed_ref: float
    radial_log_step: float
    clock_step: float
    theta_min: float
    log_theta_ratio: float
    theta_thresholds: np.ndarray = np.empty(0)
    theta_lut: np.ndarray = np.empty(0, np.int64)
    theta_first: int = 0
    last_arrival: float = np.inf


class WidthRule(NamedTuple):
    """How a wide group is spread (steps 4 and 7).

    Attributes
    ----------
    nodes, weights : (K,) arrays
        The rule of the standard normal; for ``radial_only`` the rule
        :func:`lighthit._receiver_screening.inverse_angle_rule`
        (``tangent``, ``weighted_sec2``).
    covariance_tolerance : float
        Relative angular variance above which a pencil is wide.
    radial_only : bool
        Screening: two angles per wide group and no spread for pencils
        pointing away from the OM.
    """
    nodes: np.ndarray
    weights: np.ndarray
    covariance_tolerance: float
    radial_only: bool = False


class ParentPixels(NamedTuple):
    """Coarse pencils that may stand for the finer ones of their pixel (step 2); empty arrays without them.

    Attributes
    ----------
    rows : (K + 1,) int64 array
        Rows of the parents, each before its children, then the number of pencils.
    smoothing : float
        The distance of a standing parent from the cone, in spreads.
    time_var : (K,) array
        Variance of the children's times about their parent, ns^2; empty
        when it does not matter.
    time_var_max : float
        A parent with a larger variance does not stand for its children, ns^2.
    """
    rows: np.ndarray = np.empty(0, np.int64)
    smoothing: float = 6.
    time_var: np.ndarray = np.empty(0)
    time_var_max: float = 0.


class SharedEmission(NamedTuple):
    """Pencils of one emission point and clock (:func:`lighthit._receiver_emission_geometry.share_pencil_geometry`).

    Attributes
    ----------
    ids : (P,) int64 array
        Shared geometry of every pencil, -1 for a single one; empty when none is shared.
    count : int
        Number of shared geometries.
    """
    ids: np.ndarray = np.empty(0, np.int64)
    count: int = 0


class RadialRange(NamedTuple):
    """Radial range of the pencils that are read, :math:`[r_{min}, r_{max}]`, m."""
    r_min_m: float = 0.
    r_max_m: float = np.inf


class GroupSource(NamedTuple):
    """What :func:`pencil_groups` needs besides the OM: a source and the settings of its groups.

    Attributes
    ----------
    pencils : SourcePencils
    polynomial : (4,) array
        OM acceptance :math:`a_0..a_3`.
    grid : CellGrid
    width : WidthRule
    parents : ParentPixels
    shared : SharedEmission
    radii : RadialRange
        Distances that the tables cover.
    """
    pencils: SourcePencils
    polynomial: np.ndarray
    grid: CellGrid
    width: WidthRule
    parents: ParentPixels = ParentPixels()
    shared: SharedEmission = SharedEmission()
    radii: RadialRange = RadialRange()


class CellKey(NamedTuple):
    """The cell of a group: five integers, compared in full.

    Attributes
    ----------
    radial, clock : int
        Radial and clock cells (:class:`PencilGeometry`).
    hit : int
        1 when the pencil meets the glass.
    angle : int
        Angle cell (:class:`AngleCell`).
    wide : int
        1 for a group of wide pencils.
    """
    radial: int
    clock: int
    hit: int
    angle: int
    wide: int


class OMAcceptance(NamedTuple):
    """The OM axis and acceptance that weight the pencils of a group (step 6).

    Attributes
    ----------
    look : (3,) array
        :math:`\\hat\\ell`.
    polynomial : (4,) array
        :math:`a_0..a_3`.
    monomials : int
        Monomials of the OM axis in use: ``QUADRATIC_MONOMIALS`` without :math:`a_3`, else ``MONOMIALS``.
    powers : (3, 4) array
        Work space of :func:`lighthit._receiver_acceptance_moments.add_look_monomials`.
    """
    look: np.ndarray
    polynomial: np.ndarray
    monomials: int
    powers: np.ndarray


class Separation(NamedTuple):
    r"""The OM seen from a pencil: :math:`\mathbf d` and :math:`r = |\mathbf d|`, m (:func:`_separation`)."""
    dx: float
    dy: float
    dz: float
    r: float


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
    slots : (S,) int32 array
        Row of every slot, -1 for an empty one; ``S`` a power of two.
    keys : (N, KEY_COLUMNS) int64 array
        :class:`CellKey` of every row, packed.
    values : (N, FIELDS + 2 F) array
        Sums of every row, ``F`` columns per field.
    """
    slots: np.ndarray
    keys: np.ndarray
    values: np.ndarray


class FilledTable(NamedTuple):
    """A table of groups and the number ``used`` of its rows in use."""
    table: GroupTable
    used: int


class GroupRow(NamedTuple):
    """Where a cell is in a table of groups (:func:`_group_row`).

    Attributes
    ----------
    row : int
        The row of the cell.
    used : int
        Rows of the table in use, a new one included.
    """
    row: int
    used: int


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
    """The nodes of the width rule of one group, written anew for every group (step 7).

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
    """The nodes of all groups summed onto the cells (:func:`_regroup`).

    Attributes
    ----------
    radii, angles, clocks, spreads : (G,) arrays
        :math:`r` (m), :math:`\\theta` (rad), :math:`t_e` and window width (ns).
    moments : (G, 2, 10) array
        :math:`\\sum w\\,v_m` of both fields.
    shape_samples : int
        Nodes of the wide groups.
    """
    radii: np.ndarray
    angles: np.ndarray
    clocks: np.ndarray
    spreads: np.ndarray
    moments: np.ndarray
    shape_samples: int


# ---------------------------------------------------------------------------
# The table of groups
# ---------------------------------------------------------------------------

@njit(cache=True)
def _empty_table(expected: int, field_columns: int) -> GroupTable:
    """Reserve a row and two hash slots per expected group, a power of two of them.

    The capacity doubles as needed. Only occupied rows need initial sums.

    >>> table = _empty_table(expected=5, field_columns=10)
    >>> table.slots.size, table.values.shape
    (16, (8, 29))
    """
    capacity = 4
    while capacity < expected:
        capacity *= 2
    return GroupTable(np.full(2 * capacity, -1, np.int32), np.empty((capacity, KEY_COLUMNS), np.int64),
                      np.empty((capacity, FIELDS + 2 * field_columns)))


@njit(cache=True, inline='always')
def _field_columns(values):
    """First columns of field 0 and of field 2 in the rows ``values`` of a table of groups.

    >>> _field_columns(np.empty((8, 29)))
    (9, 19)
    """
    return FIELDS, FIELDS + (values.shape[1] - FIELDS) // 2


@njit(cache=True, inline='always')
def _packed_cells(key):
    """The cells of a group but the clock in one integer: the radial cell, the angle cell, ``hit`` and ``wide``.

    >>> _packed_cells(CellKey(radial=1, clock=2, hit=1, angle=4, wide=0)) == (1 << 32) + (4 << 2) + 2
    True
    """
    return (((key.radial << ANGLE_BITS) + key.angle) << 2) + 2 * key.hit + key.wide


@njit(cache=True, inline='always')
def _is_hit(packed):
    """Whether the pencils of the cell ``packed`` meet the glass."""
    return packed & 2 != 0


@njit(cache=True, inline='always')
def _is_wide(packed):
    """Whether the cell ``packed`` holds wide pencils."""
    return packed & 1 != 0


@njit(cache=True, inline='always')
def _group_slot(slots, keys, clock, packed):
    """Slot of the cell (``clock``, ``packed``) in an open-addressing table, keys compared in full.

    The two integers are mixed with the multiplier of the golden ratio, then
    by :func:`lighthit._receiver_emission_geometry.mix_bits`.
    """
    code = mix_bits(np.uint64(packed) ^ np.uint64(clock) * np.uint64(0x9e3779b97f4a7c15))
    i = np.int64(code & np.uint64(len(slots) - 1))
    while slots[i] >= 0:
        j = slots[i]
        if keys[j, KEY_PACKED] == packed and keys[j, KEY_CLOCK] == clock:
            break
        i = (i + 1) & (len(slots) - 1)
    return i


@njit(cache=True)
def _grow_groups(table):
    """The table of groups with twice the slots and rows, the cells placed anew."""
    used = len(table.keys)
    fresh = np.full(len(table.slots) * 2, -1, np.int32)
    larger_keys = np.empty((len(table.keys) * 2, KEY_COLUMNS), np.int64)
    larger_keys[:used] = table.keys[:used]
    larger = np.empty((len(table.values) * 2, table.values.shape[1]))
    larger[:used] = table.values[:used]
    for old in range(used):
        fresh[_group_slot(fresh, larger_keys, larger_keys[old, KEY_CLOCK], larger_keys[old, KEY_PACKED])] = old
    return GroupTable(fresh, larger_keys, larger)


@njit(cache=True, inline='always')
def _group_row(table, used, key):
    """Find the row of a cell, assigning the next unused row on first encounter.

    The caller reserves at least one free row. The first occurrence fixes
    the sum order.

    >>> table = _empty_table(expected=4, field_columns=10)
    >>> _group_row(table, 0, CellKey(radial=1, clock=2, hit=1, angle=4, wide=0))
    GroupRow(row=0, used=1)
    """
    slots = table.slots
    keys = table.keys
    packed = _packed_cells(key)
    slot = _group_slot(slots, keys, key.clock, packed)
    if slots[slot] < 0:
        slots[slot] = used
        table.values[used, :] = 0.
        keys[used, KEY_CLOCK] = key.clock
        keys[used, KEY_PACKED] = packed
        used += 1
    return GroupRow(row=slots[slot], used=used)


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
def _separation(centre, position):
    r"""Step 1: :math:`\mathbf d = \mathbf o - \mathbf p` and :math:`r = |\mathbf d|`, m."""
    dx = centre[0] - position[0]
    dy = centre[1] - position[1]
    dz = centre[2] - position[2]
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    return Separation(dx, dy, dz, r)


@njit(cache=True, inline='always')
def pencil_geometry(separation: Separation, t_emit: float, grid: CellGrid) -> PencilGeometry:
    r"""Step 1: the geometry of a pencil outside the glass, from :math:`\mathbf d` and :math:`r`.

    Parameters
    ----------
    separation : Separation
        :math:`\mathbf d` and :math:`r > R`, m.
    t_emit : float
        :math:`t_e`, ns.
    grid : CellGrid
        The glass, :math:`v_{ref}`, :math:`\tau_{last}` and the radial and clock cells.

    Returns
    -------
    PencilGeometry

    Example
    -------
    >>> grid = CellGrid(R=0.216, speed_ref=0.2, radial_log_step=0.02, clock_step=0.5, theta_min=2e-3,
    ...                 log_theta_ratio=math.log1p(0.08))
    >>> geometry = pencil_geometry(Separation(dx=0.0, dy=0.0, dz=2.0, r=2.0), t_emit=1.0, grid=grid)
    >>> geometry.hz, geometry.tau, geometry.radial_cell, geometry.clock_cell
    (1.0, 11.0, 34, 22)
    """
    dx, dy, dz, r = separation
    hx = dx / r
    hy = dy / r
    hz = dz / r
    cap = math.asin(grid.R / r)
    tau = min(t_emit + r / grid.speed_ref, grid.last_arrival)
    radial_cell = int(math.floor(math.log(r) / grid.radial_log_step))
    clock_cell = int(math.floor(tau / grid.clock_step))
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
    return PencilGeometry(dx=values[0], dy=values[1], dz=values[2], r=values[3], hx=values[4], hy=values[5],
                          hz=values[6], cap=values[7], t_emit=values[8], tau=values[9],
                          radial_cell=store.cells[row, 0], clock_cell=store.cells[row, 1])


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
def _find_geometry(centre, position, t_emit, grid, radii):
    r"""Step 1: the geometry of one pencil.

    A pencil inside the glass of the OM (:math:`r \le R`, a particle
    crossing the OM) has no scattered light at this OM. A pencil outside
    the radial range of the tables is counted and has no light either: far
    pencils carry less than :math:`e^{-\mu_a r_{max}}` of their light, near
    ones lie in the thin shell between the glass and the first table radius.
    """
    separation = _separation(centre, position)
    r = separation.r
    if r <= grid.R or r < radii.r_min_m or r > radii.r_max_m:
        status = INSIDE_GLASS if r <= grid.R else OUTSIDE_TABLES
        return FoundGeometry(status, PencilGeometry(0., 0., 0., r, 0., 0., 0., 0., 0., 0., 0, 0))
    geometry = pencil_geometry(separation=separation, t_emit=t_emit, grid=grid)
    return FoundGeometry(GEOMETRY_FOUND, geometry)


@njit(cache=True, inline='always')
def _shared_geometry(store, shared, centre, position, t_emit, grid, radii):
    """Step 1 for the emission point ``shared``: computed once and kept in the store."""
    if store.ready[shared]:
        return FoundGeometry(GEOMETRY_FOUND, _stored_geometry(store, shared))
    found = _find_geometry(centre=centre, position=position, t_emit=t_emit, grid=grid, radii=radii)
    if found.status == GEOMETRY_FOUND:
        _store_geometry(store, shared, found.geometry)
    return found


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

    >>> grid = CellGrid(R=0.216, speed_ref=0.2, radial_log_step=0.02, clock_step=0.5, theta_min=2e-3,
    ...                 log_theta_ratio=math.log1p(0.08))
    >>> geometry = pencil_geometry(Separation(dx=0.0, dy=0.0, dz=3.0, r=3.0), t_emit=0.0, grid=grid)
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
def angular_spread(direction: np.ndarray, major: np.ndarray, shape: np.ndarray, var_major: float,
                   var_minor: float, r: float, nx: float, ny: float, nz: float, threshold: float) -> AngularSpread:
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
    direction, major : (3,) arrays
        :math:`\hat s` and the major axis :math:`\hat a` of the pencil; the
        minor one is :math:`\hat b = \hat s\times\hat a`.
    shape : (4,) array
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

    >>> angular_spread(direction=np.array([0.0, 0.0, 1.0]), major=np.array([1.0, 0.0, 0.0]), shape=np.zeros(4),
    ...     var_major=0.01, var_minor=0.04, r=3.0, nx=1.0, ny=0.0, nz=0.0, threshold=0.001)
    AngularSpread(cxx=0.01, cyy=0.04, cxy=0.0, wide=True)
    """
    m11 = max(0., var_major + shape[0] / (r * r))
    m22 = max(0., var_minor + shape[1] / (r * r))
    m12 = shape[2] / (r * r)
    cxx = 0.
    cyy = 0.
    cxy = 0.
    wide = False
    if 1.5 * (m11 + m22) > threshold:
        ax, ay, az = major[0], major[1], major[2]
        bx, by, bz = minor_axis(direction[0], direction[1], direction[2], ax, ay, az)
        ca = ax * nx + ay * ny + az * nz
        sa = bx * nx + by * ny + bz * nz
        cxx = ca * ca * m11 + 2 * ca * sa * m12 + sa * sa * m22
        cyy = sa * sa * m11 - 2 * ca * sa * m12 + ca * ca * m22
        cxy = ca * sa * (m22 - m11) + (ca * ca - sa * sa) * m12
        wide = max(cxx, cyy) + abs(cxy) > threshold
    return AngularSpread(cxx, cyy, cxy, wide)


@njit(cache=True, inline='always')
def angle_cell(theta: float, sine: float, r: float, cap: float, grid: CellGrid) -> AngleCell:
    r"""Step 5: the branch, the coordinate and the angle cell.

    Parameters
    ----------
    theta, sine : float
        :math:`\theta` (rad) and its sine.
    r, cap : float
        :math:`r` (m) and :math:`\alpha` (rad).
    grid : CellGrid
        The glass and the angle cells.

    Returns
    -------
    AngleCell

    Example
    -------
    A pencil 0.05 rad from the OM direction 3 m away enters the glass
    (:math:`\alpha = 0.072`):

    >>> grid = CellGrid(R=0.216, speed_ref=0.2, radial_log_step=0.02, clock_step=0.5, theta_min=2e-3,
    ...                 log_theta_ratio=math.log1p(0.08))
    >>> cell = angle_cell(theta=0.05, sine=math.sin(0.05), r=3.0, cap=math.asin(0.216 / 3.0), grid=grid)
    >>> bool(cell.hit), round(cell.coordinate, 6), cell.index
    (True, 0.694155, 42)
    """
    hit = theta <= cap
    coordinate = r * sine / grid.R if hit else theta
    index = theta_cell(theta=theta, theta_lo=grid.theta_min, log_theta_ratio=grid.log_theta_ratio,
                       thresholds=grid.theta_thresholds, lut=grid.theta_lut, first=grid.theta_first)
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
def _add_pencil(row, fields, w0, w2, sx, sy, sz, look_monomials, om, geometry, frame, spread, coordinate):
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
        ly = om.look[0] * yx + om.look[1] * yy + om.look[2] * yz
        add_look_monomials(row=row, fields=fields, w0=w0, w2=w2, lx=frame.lx, ly=ly, lz=frame.lz, powers=om.powers,
                           monomials=om.monomials)
    else:
        add_narrow_moments(row=row, fields=fields, w0=w0, w2=w2, x=frame.lx, z=frame.lz, polynomial=om.polynomial)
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
                      np.empty((count, 2, MOMENTS)), np.empty(count))


@njit(cache=True, inline='always')
def _set_node(nodes, index, group, theta, mass):
    """Node ``index``: the radius, clock and window of ``group`` at the angle ``theta`` with the light ``mass``."""
    nodes.radii[index] = group.r
    nodes.angles[index] = theta
    nodes.clocks[index] = group.clock
    nodes.spreads[index] = group.spread
    nodes.masses[index] = mass


@njit(cache=True, inline='always')
def _emit_group(nodes, group, row, fields):
    """Step 7 of a narrow group: one node, the group itself. Returns the number of nodes."""
    _set_node(nodes, 0, group, group.theta, group.mass)
    for m in range(MOMENTS):
        nodes.moments[0, 0, m] = row[fields[0] + m]
        nodes.moments[0, 1, m] = row[fields[1] + m]
    return 1


@njit(cache=True, inline='always')
def _emit_two_angles(nodes, group, row, fields, tangent, weighted_sec2):
    r"""Step 7 of the screening: two angles on the principal axes of :math:`C`.

    The principal variances are :math:`\tfrac12(C_{xx} + C_{yy}) \pm
    \sqrt{\tfrac14(C_{xx} - C_{yy})^2 + C_{xy}^2}` and the major axis turns
    by :math:`\psi = \tfrac12\operatorname{atan2}(2C_{xy}, C_{xx} - C_{yy})`
    from :math:`\hat x`; the mean angle :math:`(\theta, 0)` has the
    components :math:`(\theta\cos\psi, -\theta\sin\psi)` on the principal axes.
    Returns the number of nodes: an angle of probability 0 has none.
    """
    half = (group.cxx + group.cyy) / 2
    half_split = math.sqrt(max(0., (group.cxx - group.cyy) ** 2 / 4 + group.cxy * group.cxy))
    psi = .5 * math.atan2(2 * group.cxy, group.cxx - group.cyy)
    rule = screening.radial_rule(u=math.cos(psi) * group.theta, v=-math.sin(psi) * group.theta,
                                 var_u=max(0., half + half_split), var_v=max(0., half - half_split),
                                 cap=group.cap, tangent=tangent, weighted_sec2=weighted_sec2)
    emitted = 0
    for probability, sample_theta in ((rule.p0, rule.theta0), (rule.p1, rule.theta1)):
        if probability == 0:
            continue
        _set_node(nodes, emitted, group, sample_theta, probability * group.mass)
        nodes.moments[emitted, 0] = probability * row[fields[0]:fields[0] + MOMENTS]
        nodes.moments[emitted, 1] = probability * row[fields[1]:fields[1] + MOMENTS]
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
def _emit_cubature(nodes, group, row, fields, raw, rotation, polynomial, gauss_x, gauss_w):
    r"""Step 7 of a wide group: the Gauss-Hermite nodes :math:`L\xi`, each turned into its own frame.

    :math:`L` is the Cholesky factor of :math:`C`: :math:`L_{11} = \sqrt{C_{xx}}`,
    :math:`L_{21} = C_{xy}/L_{11}`, :math:`L_{22} = \sqrt{C_{yy} - L_{21}^2}`.
    ``raw`` and ``rotation`` are work space; the monomials that the row does
    not keep are 0 in ``raw``. Returns the number of nodes.
    """
    l11 = math.sqrt(group.cxx)
    l21 = group.cxy / l11 if l11 > 0 else 0.
    l22 = math.sqrt(max(0., group.cyy - l21 * l21))
    for m in range(fields[1] - fields[0]):
        raw[0, m] = row[fields[0] + m]
        raw[1, m] = row[fields[1] + m]
    h0 = math.sin(group.theta)
    h2 = math.cos(group.theta)
    emitted = 0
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
def _add_nodes(cells, nodes, count, grid):
    r"""Step 8: add the first ``count`` nodes of one group to the cells of step 5.

    The cells are those of :func:`pencil_groups` with :math:`\tau = t_e + r/v_{ref}`
    of the node, without the wide key. The moments add; :math:`r`, the
    coordinate and :math:`t_e` are averaged with the node masses. The
    variance of :math:`\tau` pools the spread of the node means and the
    windows of the nodes, each of variance :math:`w^2/12`:
    :math:`S \mathrel{+}= m\,((\tau - \bar\tau_{old})(\tau - \bar\tau_{new}) + w^2/12)`.

    Parameters
    ----------
    cells : FilledTable
        The sums of the cells so far.
    nodes : GroupNodes
        The nodes of one group; they share :math:`r`, :math:`t_e` and the window.
    count : int
        Their number.
    grid : CellGrid

    Returns
    -------
    FilledTable
        The same table, or a larger one when it was full.
    """
    table, used = cells
    fields = _field_columns(table.values)
    r = nodes.radii[0]
    cap = math.asin(grid.R / r)
    radial_cell = int(math.floor(math.log(r) / grid.radial_log_step))
    flight = r / grid.speed_ref
    for p in range(count):
        # the cell of the node
        theta = nodes.angles[p]
        cell = angle_cell(theta=theta, sine=math.sin(theta), r=r, cap=cap, grid=grid)
        tau = min(nodes.clocks[p] + flight, grid.last_arrival)
        key = CellKey(radial=radial_cell, clock=int(math.floor(tau / grid.clock_step)), hit=int(cell.hit),
                      angle=cell.index, wide=0)
        if used == len(table.keys):
            table = _grow_groups(table)
        found = _group_row(table, used, key)
        used = found.used
        row = table.values[found.row]

        # its light added to the sums of the cell
        for m in range(MOMENTS):
            row[fields[0] + m] += nodes.moments[p, 0, m]
            row[fields[1] + m] += nodes.moments[p, 1, m]
        mass = nodes.masses[p]
        window = nodes.spreads[p]
        new_mass = row[MASS] + mass
        difference = tau - row[MEAN_ARRIVAL]
        row[MEAN_ARRIVAL] += mass / new_mass * difference
        row[ARRIVAL_SQUARES] += mass * (difference * (tau - row[MEAN_ARRIVAL]) + window * window / 12)
        row[MASS] = new_mass
        row[SUM_RADIUS] += mass * r
        row[SUM_COORDINATE] += mass * cell.coordinate
        row[SUM_EMISSION] += mass * nodes.clocks[p]
    return FilledTable(table, used)


@njit(cache=True)
def _cell_means(cells, R, shape_samples):
    """Step 8: the mean geometry and the moments of every cell, in the order of its first node."""
    table, used = cells
    fields = _field_columns(table.values)
    groups = RegroupedNodes(radii=np.empty(used), angles=np.empty(used), clocks=np.empty(used),
                            spreads=np.empty(used), moments=np.empty((used, 2, MOMENTS)),
                            shape_samples=shape_samples)
    for j in range(used):
        row = table.values[j]
        mass = row[MASS]
        r = row[SUM_RADIUS] / mass
        groups.radii[j] = r
        groups.angles[j] = _angle_of_group(_is_hit(table.keys[j, KEY_PACKED]), row[SUM_COORDINATE] / mass, r, R)
        groups.clocks[j] = row[SUM_EMISSION] / mass
        groups.spreads[j] = math.sqrt(12 * max(0., row[ARRIVAL_SQUARES] / mass))
        groups.moments[j, 0] = row[fields[0]:fields[0] + MOMENTS]
        groups.moments[j, 1] = row[fields[1]:fields[1] + MOMENTS]
    return groups


@njit(cache=True)
def _regroup(groups, grid, width, polynomial):
    """Steps 7-8: the nodes of every group, summed back onto the cells group by group.

    A narrow group is one node; a wide one the nodes of the width rule, two
    angles in screening. Only the nodes of the group at hand are kept: all of
    them together would take more memory than the groups.

    Parameters
    ----------
    groups : FilledTable
        The groups of step 6.
    grid : CellGrid
    width : WidthRule
    polynomial : (4,) array
        OM acceptance :math:`a_0..a_3`.

    Returns
    -------
    FilledTable
        The sums of the cells, in the order of the first node of every cell.
    int
        Nodes of the wide groups.
    """
    table, used = groups
    fields = _field_columns(table.values)
    nodes = _empty_nodes(2 if width.radial_only else len(width.nodes) ** 2)
    raw = np.zeros((2, MONOMIALS))
    rotation = np.empty((3, 3))
    # nearly always enough rows: growing would hold two copies
    cells = FilledTable(_empty_table(expected=used, field_columns=MOMENTS), 0)
    shape_samples = 0
    for j in range(used):
        # 7. the nodes of the group
        row = table.values[j]
        wide = _is_wide(table.keys[j, KEY_PACKED])
        group = _group_summary(row, _is_hit(table.keys[j, KEY_PACKED]), grid.R)
        if not wide:
            count = _emit_group(nodes, group, row, fields)
        elif width.radial_only:
            count = _emit_two_angles(nodes, group, row, fields, width.nodes, width.weights)
        else:
            count = _emit_cubature(nodes=nodes, group=group, row=row, fields=fields, raw=raw, rotation=rotation,
                                   polynomial=polynomial, gauss_x=width.nodes, gauss_w=width.weights)
        if wide:
            shape_samples += count

        # 8. back onto the cells
        cells = _add_nodes(cells, nodes, count, grid)
    return cells, shape_samples


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def source_pencils(pencils: dict, selected: np.ndarray | None = None) -> SourcePencils:
    """The pencils of :func:`lighthit.prompt_pencils.compress` as the kernel reads them.

    Parameters
    ----------
    pencils : dict
    selected : (P,) bool array, optional
        Only these pencils.

    Returns
    -------
    SourcePencils

    Example
    -------
    >>> names = ("position", "direction", "w0", "w2", "time", "major", "var_major", "var_minor", "shape")
    >>> pencils = {name: np.arange(3.0) for name in names}
    >>> source_pencils(pencils, selected=np.array([True, False, True])).clocks.tolist()
    [0.0, 2.0]
    """
    columns = SourcePencils(
        position=pencils['position'], direction=pencils['direction'], w0=pencils['w0'], w2=pencils['w2'],
        clocks=pencils['time'], major=pencils['major'], var_major=pencils['var_major'],
        var_minor=pencils['var_minor'], shape=pencils['shape'])
    if selected is None:
        return columns
    return SourcePencils(*(column[np.asarray(selected, bool)] for column in columns))


# 4.3-4.5 ms for the 14,116 pencils of notebooks/order1.ipynb, with the frame and pencil checks of
# FirstEntryAtlas.pencil_groups (one thread, 2026-12-12, loaded machine):
# NUMBA_NUM_THREADS=1 python scripts/time_order1.py
@njit(cache=True, nogil=True)
def pencil_groups(om: OMPose, source: GroupSource) -> PencilGroups:
    r"""The groups of the pencils seen from one OM (steps 1-8 of the module docstring).

    Parameters
    ----------
    om : OMPose
    source : GroupSource
        The pencils, the acceptance and the settings of the groups, the same
        for every OM.

    Returns
    -------
    PencilGroups

    Example
    -------
    One narrow pencil along :math:`z` from the origin, the OM at
    :math:`(1, 0, 3)` m: one group at :math:`r = \sqrt{10}` m and
    :math:`\theta = \arctan(1/3)`, carrying :math:`v_1 = a_0 = 1`. The width
    rule is the 3-node Gauss-Hermite rule of the standard normal:

    >>> direction, major = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])
    >>> pencils = SourcePencils(position=np.zeros((1, 3)), direction=direction, w0=np.ones(1), w2=np.zeros(1),
    ...     clocks=np.zeros(1), major=major, var_major=np.zeros(1), var_minor=np.zeros(1), shape=np.zeros((1, 4)))
    >>> grid = CellGrid(R=0.216, speed_ref=0.22, radial_log_step=0.02, clock_step=0.5, theta_min=2e-3,
    ...     log_theta_ratio=math.log1p(0.08))
    >>> nodes, weights = np.polynomial.hermite.hermgauss(3)
    >>> width = WidthRule(nodes=nodes * np.sqrt(2.0), weights=weights / np.sqrt(np.pi), covariance_tolerance=1 / 36)
    >>> source = GroupSource(pencils=pencils, polynomial=np.array([1.0, 0.0, 0.0, 0.0]), grid=grid, width=width)
    >>> om = OMPose(centre=np.array([1.0, 0.0, 3.0]), look=np.array([0.0, 0.0, 1.0]), origin=0.0)
    >>> groups = pencil_groups(om, source)
    >>> groups.radii.round(6).tolist(), groups.angles.round(6).tolist(), float(groups.moments[0, 0, 0])
    ([3.162278], [0.321751], 1.0)
    """
    # the loop reads these arrays pencil by pencil: local names spare the count of a reference at every read
    position, direction, w0, w2, clocks, major, var_major, var_minor, shape = source.pencils
    parent_rows, smoothing, time_var, time_var_max = source.parents
    polynomial, grid, width, radii = source.polynomial, source.grid, source.width, source.radii
    geometry_ids = source.shared.ids
    # the monomials of a wide group; the two angles of the screening keep the moments of a narrow one
    monomials = QUADRATIC_MONOMIALS if polynomial[3] == 0. or width.radial_only else MONOMIALS
    acceptance = OMAcceptance(look=om.look, polynomial=polynomial, monomials=monomials, powers=np.empty((3, 4)))
    table = _empty_table(expected=min(len(w0) // PENCILS_PER_GROUP, FIRST_ROWS), field_columns=monomials)
    fields = _field_columns(table.values)
    used = 0
    store = _empty_store(source.shared.count)
    has_shared = len(geometry_ids) > 0
    has_parents = len(parent_rows) > 0
    has_time_var = len(time_var) > 0

    cursor = 0
    inside = 0
    outside = 0
    parents_met = 0
    while cursor < len(w0):
        p = cursor
        cursor += 1
        # every parent is met: the pencils skipped below end at the next one
        is_parent = has_parents and parent_rows[parents_met] == p
        parents_met += int(is_parent)
        if w0[p] == 0. and w2[p] == 0.:
            continue

        # 1. geometry, from the store when the emission point is shared;
        # a parent inside the glass or outside the tables descends to its children
        if has_shared and geometry_ids[p] >= 0:
            found = _shared_geometry(store=store, shared=geometry_ids[p], centre=om.centre, position=position[p],
                                     t_emit=clocks[p] - om.origin, grid=grid, radii=radii)
        else:
            found = _find_geometry(centre=om.centre, position=position[p], t_emit=clocks[p] - om.origin, grid=grid,
                                   radii=radii)
        if found.status == INSIDE_GLASS:
            inside += 1
            continue
        if found.status == OUTSIDE_TABLES:
            outside += 1
            continue
        geometry = found.geometry
        r = geometry.r
        sx = direction[p, 0]
        sy = direction[p, 1]
        sz = direction[p, 2]

        # 2. a parent stands for its children (the next pencils, then
        # skipped) or descends to them (and is skipped itself)
        if is_parent:
            if not parent_stands(geometry=geometry, sx=sx, sy=sy, sz=sz, var_major=var_major[p],
                                 position_trace=shape[p, 3], smoothing=smoothing):
                continue
            if (has_time_var and time_var[parents_met - 1] > time_var_max
                    and not _all_late(clocks, p + 1, parent_rows[parents_met],
                                      om.origin + grid.last_arrival + CELL_CROSSING_NS - r / grid.speed_ref)):
                continue
            cursor = parent_rows[parents_met]

        # 3. frame of the pencil
        cosine = min(1., max(-1., geometry.hx * sx + geometry.hy * sy + geometry.hz * sz))
        frame = pencil_frame(hx=geometry.hx, hy=geometry.hy, hz=geometry.hz, sx=sx, sy=sy, sz=sz,
                             cosine=cosine, major=major[p], look=om.look)

        # 4. angular spread seen from the OM
        threshold = width.covariance_tolerance * (frame.theta * frame.theta + (grid.R / r) ** 2)
        spread = angular_spread(direction=direction[p], major=major[p], shape=shape[p], var_major=var_major[p],
                                var_minor=var_minor[p], r=r, nx=frame.nx, ny=frame.ny, nz=frame.nz,
                                threshold=threshold)
        wide = spread.wide and not (width.radial_only and frame.theta > math.pi / 2)

        # 5. cell of the group
        cell = angle_cell(theta=frame.theta, sine=frame.sine, r=r, cap=geometry.cap, grid=grid)
        if used == len(table.keys):
            table = _grow_groups(table)
        key = CellKey(radial=geometry.radial_cell, clock=geometry.clock_cell, hit=int(cell.hit), angle=cell.index,
                      wide=int(wide))
        placed = _group_row(table, used, key)
        used = placed.used
        row = table.values[placed.row]

        # 6. sums of the group
        _add_pencil(row=row, fields=fields, w0=w0[p], w2=w2[p], sx=sx, sy=sy, sz=sz,
                    look_monomials=wide and not width.radial_only, om=acceptance, geometry=geometry, frame=frame,
                    spread=spread, coordinate=cell.coordinate)

    # 7-8. one node per narrow group, the nodes of the width rule per wide one, back onto the cells;
    # the table of the groups is let go before the means are written
    cells, shape_samples = _regroup(groups=FilledTable(table, used), grid=grid, width=width, polynomial=polynomial)
    regrouped = _cell_means(cells, grid.R, shape_samples)
    for k in range(len(regrouped.radii)):
        regrouped.radii[k] = min(radii.r_max_m, max(radii.r_min_m, regrouped.radii[k]))
    return PencilGroups(radii=regrouped.radii, angles=regrouped.angles, clocks=regrouped.clocks,
                        spreads=regrouped.spreads, moments=regrouped.moments, shape_samples=regrouped.shape_samples,
                        inside=inside, outside=outside)
