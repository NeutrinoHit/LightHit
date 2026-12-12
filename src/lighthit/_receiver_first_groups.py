r"""Groups of pencils seen from one OM: the sources of order 1 at the glass.

Why
---
A shower gives :math:`10^5`-:math:`10^6` pencils (:mod:`lighthit._prompt_numba`)
and every OM reads the order-1 tables of the glass once per source. The
tables depend on the source only through its distance :math:`r` to the OM
centre, the angle :math:`\theta` between its direction and the direction to
the OM, its clock and the arrival direction moments weighted by the OM
acceptance. Pencils that agree in these within a cell are summed into one
*group*; the tables are then read once per group.

Notation
--------
=====================  ================================  ================
symbol                 name in the code                  unit
=====================  ================================  ================
:math:`\mathbf o`      ``receiver``, OM centre           m
:math:`\hat\ell`       ``look``, OM axis (unit)          1
:math:`R`              ``radius_m``, glass radius        m
:math:`\mathbf d`      :math:`\mathbf o - \mathbf p`,    m
                       pencil to OM
:math:`r,\ \hat h`     :math:`|\mathbf d|`,              m, 1
                       :math:`\mathbf d/r`
:math:`\hat s`         pencil direction                  1
:math:`\theta`         angle of :math:`\hat s` to        rad
                       :math:`\hat h`
:math:`\alpha`         ``cap``, :math:`\arcsin(R/r)`     rad
:math:`t_e`            emission clock from the origin    ns
:math:`\tau`           arrival clock,                    ns
                       :math:`t_e + r/v_{ref}`
:math:`v_{ref}`        ``speed_ref``, fastest group      m/ns
                       speed
:math:`(\hat x,\hat y, frame of a pencil: :math:`\hat z`  1
\hat z)`               = :math:`\hat s`, :math:`\hat h`
                       in the :math:`xz` plane
:math:`a_0..a_3`       ``polynomial``, OM acceptance     1
                       :math:`A(c) = \sum_k a_k c^k`
:math:`M_m`            the ten arrival moments           1
                       1, x, z, xx, xz, zz, xxx, xxz,
                       xzz, zzz of the tables
=====================  ================================  ================

Method
------
The tables (:mod:`lighthit.receiver_first_atlas`) give, for a pencil along
:math:`\hat z` and the OM centre in the :math:`xz` plane at :math:`(r,\theta)`,
the ten moments :math:`M_m` of the arrival direction :math:`\hat u` of the
light that first enters the glass. For an OM axis with components
:math:`(l_x, l_y, l_z)` in this frame the counted charge is
:math:`\int A(\hat\ell\cdot\hat u)\,dN = \sum_m v_m M_m`. Odd powers of
:math:`u_y` vanish by the mirror symmetry in :math:`y = 0` and
:math:`u_y^2 = 1 - u_x^2 - u_z^2`, so (with :math:`y^2 = l_y^2`)

.. math::
    \begin{aligned}
    v_1 &= a_0 + a_2 y^2, &
    v_x &= a_1 l_x + 3a_3 l_x y^2, &
    v_z &= a_1 l_z + 3a_3 l_z y^2,\\
    v_{xx} &= a_2(l_x^2 - y^2), & v_{xz} &= 2a_2 l_x l_z, &
    v_{zz} &= a_2(l_z^2 - y^2),\\
    v_{xxx} &= a_3(l_x^3 - 3l_x y^2), & v_{xxz} &= 3a_3 l_z(l_x^2 - y^2), &
    v_{xzz} &= 3a_3 l_x(l_z^2 - y^2),\\ v_{zzz} &= a_3(l_z^3 - 3l_z y^2) .
    \end{aligned}

1. **Geometry** (:func:`_separation` and :func:`pencil_groups`): :math:`r`, :math:`\hat h`,
   :math:`\alpha`, :math:`t_e`, :math:`\tau` and the radial and clock cells
   :math:`\lfloor \ln r/\delta_r\rfloor`, :math:`\lfloor \tau/\delta_\tau\rfloor`.
   Pencils inside the glass (:math:`r \le R`) or outside the radial range of
   the tables are counted and skipped. Pencils of one emission point and
   clock share it (:func:`share_pencil_geometry`).
2. **Frame** (:func:`pencil_frame`): :math:`\theta`, the axis :math:`\hat x`
   (the part of :math:`\hat h` normal to :math:`\hat s`) and the OM axis
   in the frame.
3. **Spread** (:func:`angular_spread`): the angular covariance of the pencil
   seen from the OM, the direction spread plus the position spread over
   :math:`r^2`, in the axes :math:`(\hat x, \hat y)`. A pencil is *wide*
   when the covariance exceeds ``covariance_tolerance`` times
   :math:`\theta^2 + (R/r)^2`.
4. **Cell**: (radial cell, clock cell, :math:`\theta \le \alpha`, angle cell,
   wide). The angle cell is logarithmic: 0 below ``theta_min``, then
   cells of relative width ``theta_ratio`` (:func:`scalar_theta_index`).
5. **Sums** of a cell: for a narrow pencil the ten :math:`w\,v_m` of both
   Cherenkov fields (:func:`add_narrow_moments`); for a wide one the
   monomials :math:`l_x^i l_y^j l_z^k`, :math:`i + j + k \le 3`, of the OM
   axis, which can be turned into any frame later; the light-weighted
   sums of :math:`r`, of the coordinate (:math:`r\sin\theta/R` inside the
   cone of the glass, :math:`\theta` outside), of :math:`t_e`, of the
   covariance, and the mean and variance of :math:`\tau`.
6. **Width** of a wide group (:func:`spread_samples`): its mean direction is
   tilted by the nodes :math:`L\xi` of a Gauss-Hermite rule of the
   covariance (:math:`L` its Cholesky factor), each node turned into its own
   frame (:func:`rotate_weights_into`) with its own :math:`\theta`. The
   screening pass uses two angles instead
   (:func:`lighthit._receiver_radial_rule.radial_rule`).
7. **Regroup** (:func:`_regroup`): the nodes go back onto the cells of
   step 4, so the width raises the accuracy of the angular integral without
   raising the number of table reads.

A group carries the mean :math:`r`, the angle from the mean coordinate, the
mean :math:`t_e` as its clock and :math:`\sqrt{12\,\mathrm{var}\,\tau}` as the
width of a uniform clock window (a uniform window of width :math:`w` has the
variance :math:`w^2/12`).

Errors of the grouping: a group is read at its mean geometry. The linear
term of the table in :math:`\ln r`, the coordinate and the clock cancels in
the mean; what is left is of second order in the cell widths
``merge_log_r``, ``merge_theta_ratio`` and ``merge_tau_ns``
(``PromptConfig`` in :mod:`lighthit.prompt`). The order-1 kernel is convex in
:math:`\theta`; without the width cubature a wide group carries too little
light (0.31-0.40% of the order 1 of the showers checked at the tolerance
1/36, ``docs/route-speed.md``). Against single pencils, 3000 pencils in a
blob of 0.15 m and 0.25 rad seen from 3 m lose 6.7e-4 of the charge and
7.7e-4 of the bins (L1) at the default cells, and 5-6 times more with cells
twice as wide (``tests/test_order1.py``).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from llvmlite import ir
from numba import njit, types
from numba.extending import intrinsic

from ._receiver_radial_rule import radial_rule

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

#: Exponents :math:`(i, j, k)` of the monomials :math:`l_x^i l_y^j l_z^k` of
#: the OM axis, degree 0 to 3: index 0 is 1; 1-3 x, y, z; 4-9 xx, xy, xz,
#: yy, yz, zz; 10-19 xxx, xxy, xxz, xyy, xyz, xzz, yyy, yyz, yzz, zzz.
EXPONENTS = np.array([(i, j, n - i - j) for n in range(4) for i in range(n, -1, -1)
                      for j in range(n - i, -1, -1)], np.int64)

#: A pencil whose direction is closer than this sine to the OM direction
#: takes its major axis as :math:`\hat x`: the normal part of :math:`\hat h`
#: is then below round-off.
PARALLEL_SINE = 1e-300

#: Initial size of the store of shared emission geometries of one OM; it
#: doubles when full.
GEOMETRY_STORE = 1024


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


class GeometryIds(NamedTuple):
    """Emission geometries of the pencils (:func:`exact_pencil_geometry_ids`).

    Attributes
    ----------
    ids : (P,) int64 array
        Geometry of every pencil, numbered by first occurrence.
    representatives : (K,) int64 array
        First pencil of every geometry.
    """
    ids: np.ndarray
    representatives: np.ndarray


class ScreenCharges(NamedTuple):
    """Charges of the screened OMs (:func:`screen_batch`).

    Attributes
    ----------
    charge : (T,) array
        Order-1 charge of every OM, without its area.
    groups : (T,) int64 array
        Number of groups.
    samples : (T,) int64 array
        Nodes of the width rules.
    """
    charge: np.ndarray
    groups: np.ndarray
    samples: np.ndarray


# ---------------------------------------------------------------------------
# Angle cells
# ---------------------------------------------------------------------------

@intrinsic
def float64_bits(typing_context: object, value: types.Type) -> tuple | None:
    """The 64 bits of one float64 read as uint64, without a memory round trip.

    Returns
    -------
    tuple or None
        The Numba signature ``uint64(float64)`` and its code generator; in
        compiled code the call returns the bits.

    Example
    -------
    >>> from numba import njit
    >>> int(njit(lambda value: float64_bits(value))(1.0))
    4607182418800017408
    """
    if value != types.float64:
        return None
    signature = types.uint64(types.float64)

    def codegen(context, builder, sig, args):
        return builder.bitcast(args[0], ir.IntType(64))

    return signature, codegen


@njit(cache=True, nogil=True, inline='always')
def scalar_theta_index(theta: float, theta_lo: float, log_theta_ratio: float) -> int:
    r"""Angle cell: 0 below :math:`\theta_{lo}`, else :math:`1 + \lfloor\ln(\theta/\theta_{lo})/\ln(1 + q)\rfloor`.

    Parameters
    ----------
    theta : float
        Angle, rad.
    theta_lo : float
        Lowest angle :math:`\theta_{lo}` of the logarithmic cells, rad.
    log_theta_ratio : float
        :math:`\ln(1 + q)`, :math:`q` the relative width of a cell.

    Returns
    -------
    int

    Example
    -------
    >>> scalar_theta_index(0.01, 0.002, math.log1p(0.08))
    21
    """
    if theta < theta_lo:
        return 0
    return 1 + int(math.log(theta / theta_lo) / log_theta_ratio)


@njit(cache=True, nogil=True)
def build_theta_thresholds(theta_lo: float, log_theta_ratio: float, theta_bins: int,
                           max_adjustments: int = 128) -> np.ndarray:
    r"""Smallest float64 angle of every cell of :func:`scalar_theta_index`.

    Threshold :math:`k` starts at :math:`\theta_{lo} e^{k\ln(1+q)}` and is
    moved by single floats until :func:`scalar_theta_index` changes there, so
    a search in the thresholds gives the same cell as the logarithm for every
    float in :math:`[0, \pi]`.

    Parameters
    ----------
    theta_lo, log_theta_ratio : float
        As in :func:`scalar_theta_index`.
    theta_bins : int
        Number of cells up to :math:`\pi`, :math:`2 + \lfloor\ln(\pi/\theta_{lo})/\ln(1+q)\rfloor`.
    max_adjustments : int
        Most float moves per threshold; the default is far above the few
        moves round-off needs (``tests/test_first_theta_thresholds.py``).

    Returns
    -------
    (theta_bins - 1,) array
        The thresholds; empty when the settings are outside the range
        checked here (the logarithm is then used).

    Example
    -------
    >>> build_theta_thresholds(0.5, math.log1p(0.5), 6)[:2].round(6).tolist()
    [0.5, 0.75]
    """
    # at most 4096 cells, the range checked by tests/test_first_theta_thresholds.py
    empty = np.empty(0, dtype=np.float64)
    if (not math.isfinite(theta_lo) or theta_lo <= 0.0 or theta_lo > math.pi
            or not math.isfinite(log_theta_ratio) or log_theta_ratio <= 0.0
            or theta_bins < 2 or theta_bins > 4096 or max_adjustments < 0):
        return empty
    maximum = math.log(math.pi / theta_lo) / log_theta_ratio
    if not math.isfinite(maximum) or maximum < 0.0 or maximum > 4094.0:
        return empty
    # the table must hold every angle up to pi
    if theta_bins != 2 + int(maximum):
        return empty
    thresholds = np.empty(theta_bins - 1, dtype=np.float64)
    thresholds[0] = theta_lo
    for k in range(1, theta_bins - 1):
        value = theta_lo * math.exp(k * log_theta_ratio)
        if not math.isfinite(value) or value <= 0.0:
            return empty
        changes = 0
        # up to the first float of cell k + 1
        while scalar_theta_index(value, theta_lo, log_theta_ratio) < k + 1:
            if changes >= max_adjustments:
                return empty
            value = np.nextafter(value, np.inf)
            changes += 1
        # down while the float below is still in cell k + 1
        previous = np.nextafter(value, -np.inf)
        while scalar_theta_index(previous, theta_lo, log_theta_ratio) >= k + 1:
            if changes >= max_adjustments:
                return empty
            value = previous
            previous = np.nextafter(value, -np.inf)
            changes += 1
        if value < thresholds[k - 1]:
            return empty
        thresholds[k] = value
    return thresholds


@njit(cache=True, nogil=True, inline='always')
def threshold_theta_index(theta: float, theta_lo: float, log_theta_ratio: float,
                          thresholds: np.ndarray) -> int:
    """The cell of :func:`scalar_theta_index` by a binary search in the thresholds.

    Returns
    -------
    int

    Example
    -------
    >>> thresholds = build_theta_thresholds(0.5, math.log1p(0.5), 6)
    >>> threshold_theta_index(theta=0.8, theta_lo=0.5, log_theta_ratio=math.log1p(0.5),
    ...     thresholds=thresholds)
    2
    """
    if (thresholds.shape[0] == 0 or not math.isfinite(theta)
            or theta > math.pi):
        return scalar_theta_index(theta, theta_lo, log_theta_ratio)
    low = 0
    high = thresholds.shape[0]
    while low < high:
        middle = (low + high) // 2
        if theta < thresholds[middle]:
            high = middle
        else:
            low = middle + 1
    return low


#: The float bits above this shift (sign, exponent and the 5 leading
#: mantissa bits) number the buckets of :func:`build_theta_bit_lut`.
BUCKET_SHIFT = 47


@njit(cache=True, nogil=True)
def build_theta_bit_lut(theta_lo: float, thresholds: np.ndarray) -> tuple[np.ndarray, int]:
    """First threshold above the lower end of every bucket of float bits.

    A bucket is the set of floats with the same bits above ``BUCKET_SHIFT``;
    from its entry a cell is found by stepping over the few thresholds of
    the bucket.

    Returns
    -------
    tuple
        The table (empty when it would exceed 4096 buckets) and the bucket
        of :math:`\\theta_{lo}`.

    Example
    -------
    >>> lut, first = build_theta_bit_lut(0.5, build_theta_thresholds(0.5, math.log1p(0.5), 6))
    >>> len(lut), int(first)
    (83, 32704)
    """
    empty = np.empty(0, dtype=np.int64)
    if (thresholds.shape[0] == 0 or not math.isfinite(theta_lo)
            or theta_lo <= 0.0 or theta_lo > math.pi):
        return empty, 0
    first = np.int64(float64_bits(theta_lo) >> np.uint64(BUCKET_SHIFT))
    last = np.int64(float64_bits(math.pi) >> np.uint64(BUCKET_SHIFT))
    count = last - first + 1
    if count < 1 or count > 4096:
        return empty, 0
    bits = thresholds.view(np.uint64)
    lut = np.empty(count, dtype=np.int64)
    position = 0
    for bucket in range(count):
        lower = np.uint64(first + bucket) << np.uint64(BUCKET_SHIFT)
        while position < bits.shape[0] and bits[position] <= lower:
            position += 1
        lut[bucket] = position
    return lut, first


@njit(cache=True, nogil=True, inline='always')
def bit_lut_theta_index(theta: float, theta_lo: float, log_theta_ratio: float, thresholds: np.ndarray,
                        lut: np.ndarray, first: int) -> int:
    """The cell of :func:`scalar_theta_index` from the bucket table and the thresholds.

    Returns
    -------
    int

    Example
    -------
    >>> thresholds = build_theta_thresholds(0.5, math.log1p(0.5), 6)
    >>> lut, first = build_theta_bit_lut(0.5, thresholds)
    >>> bit_lut_theta_index(theta=0.8, theta_lo=0.5, log_theta_ratio=math.log1p(0.5),
    ...     thresholds=thresholds, lut=lut, first=first)
    2
    """
    if (thresholds.shape[0] == 0 or not math.isfinite(theta)
            or theta > math.pi):
        return scalar_theta_index(theta, theta_lo, log_theta_ratio)
    if theta < theta_lo:
        return 0
    if lut.shape[0] == 0:
        return threshold_theta_index(theta, theta_lo, log_theta_ratio, thresholds)
    bucket = np.int64(float64_bits(theta) >> np.uint64(BUCKET_SHIFT)) - np.int64(first)
    if bucket < 0 or bucket >= lut.shape[0]:
        return threshold_theta_index(theta, theta_lo, log_theta_ratio, thresholds)
    index = lut[bucket]
    while index < thresholds.shape[0] and theta >= thresholds[index]:
        index += 1
    return index


@njit(cache=True, inline='always')
def _theta_cell(theta, theta_lo, log_theta_ratio, thresholds, lut, first):
    """Angle cell by the fastest rule given: the bucket table, or the logarithm without thresholds."""
    if thresholds is None:
        return scalar_theta_index(theta, theta_lo, log_theta_ratio)
    return bit_lut_theta_index(theta, theta_lo, log_theta_ratio, thresholds, lut, first)


# ---------------------------------------------------------------------------
# Shared emission geometries
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def _geometry_bit_hash(value):
    """Mix 64 bits (the finaliser of splitmix64)."""
    value = (value ^ (value >> np.uint64(30))) * np.uint64(0xbf58476d1ce4e5b9)
    value = (value ^ (value >> np.uint64(27))) * np.uint64(0x94d049bb133111eb)
    return value ^ (value >> np.uint64(31))


@njit(cache=True, nogil=True)
def exact_pencil_geometry_ids(pencil_pos: np.ndarray, pencil_t: np.ndarray) -> GeometryIds:
    """Number the pencils by their emission point and clock, equal bit for bit.

    The float bits are compared, so -0.0 and 0.0 differ and no two values
    are taken as equal by round-off.

    Parameters
    ----------
    pencil_pos : (P, 3) array
        Emission points, m.
    pencil_t : (P,) array
        Emission clocks, ns.

    Returns
    -------
    GeometryIds

    Example
    -------
    >>> ids = exact_pencil_geometry_ids(np.zeros((3, 3)), np.array([0.0, 1.0, 0.0]))
    >>> ids.ids.tolist(), ids.representatives.tolist()
    ([0, 1, 0], [0, 1])
    """
    n = pencil_pos.shape[0]
    pos_bits = pencil_pos.view(np.uint64)
    time_bits = pencil_t.view(np.uint64)
    capacity = 8
    while capacity < 2 * n:
        capacity *= 2
    slots = np.full(capacity, -1, dtype=np.int64)
    representatives = np.empty(n, dtype=np.int64)
    ids = np.empty(n, dtype=np.int64)
    used = 0
    mask = np.uint64(capacity - 1)
    for p in range(n):
        hashed = _geometry_bit_hash(pos_bits[p, 0])
        hashed = _geometry_bit_hash(hashed ^ pos_bits[p, 1])
        hashed = _geometry_bit_hash(hashed ^ pos_bits[p, 2])
        hashed = _geometry_bit_hash(hashed ^ time_bits[p])
        slot = np.int64(hashed & mask)
        while slots[slot] >= 0:
            q = representatives[slots[slot]]
            if (pos_bits[p, 0] == pos_bits[q, 0]
                    and pos_bits[p, 1] == pos_bits[q, 1]
                    and pos_bits[p, 2] == pos_bits[q, 2]
                    and time_bits[p] == time_bits[q]):
                break
            slot = (slot + 1) & (capacity - 1)
        if slots[slot] < 0:
            slots[slot] = used
            representatives[used] = p
            used += 1
        ids[p] = slots[slot]
    return GeometryIds(ids, representatives[:used])


def share_pencil_geometry(pencils: dict) -> None:
    """Mark the pencils whose emission point and clock repeat, so every OM computes them once.

    Adds ``_first_entry_geometry_ids`` (the shared geometry of every pencil,
    -1 for one used once) and ``_first_entry_geometry_representatives`` to
    ``pencils``; does nothing if they are there.

    Parameters
    ----------
    pencils : dict
        Pencils of :func:`lighthit.prompt.compress`.

    Returns
    -------
    None

    Example
    -------
    >>> pencils = dict(position=np.zeros((3, 3)), time=np.array([0.0, 1.0, 0.0]))
    >>> share_pencil_geometry(pencils)
    >>> pencils['_first_entry_geometry_ids'].tolist()
    [0, -1, 0]
    """
    if '_first_entry_geometry_ids' in pencils:
        return
    ids, representatives = exact_pencil_geometry_ids(pencils['position'], pencils['time'])
    repeated = np.bincount(ids, minlength=len(representatives)) > 1
    rows = np.full(len(representatives), -1, np.int64)
    rows[repeated] = np.arange(int(repeated.sum()))
    pencils['_first_entry_geometry_ids'] = rows[ids]
    pencils['_first_entry_geometry_representatives'] = representatives[repeated]


# ---------------------------------------------------------------------------
# Moments of the OM acceptance
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def add_narrow_moments(row: np.ndarray, w0: float, w2: float, x: float, z: float,
                       polynomial: np.ndarray) -> None:
    r"""Add :math:`w\,v_m` of both fields for an OM axis with :math:`l_x = x`, :math:`l_z = z`.

    :math:`v_m` are the ten coefficients of the module docstring with
    :math:`y^2 = \max(0, 1 - x^2 - z^2)`; field 0 goes to ``row[0:10]``,
    field 2 to ``row[20:30]``.

    Returns
    -------
    None
        ``row`` is changed in place.

    Example
    -------
    An acceptance :math:`A = c` and the OM axis along the pencil count
    :math:`\langle u_z\rangle`:

    >>> row = np.zeros(40)
    >>> add_narrow_moments(row=row, w0=1.0, w2=0.0, x=0.0, z=1.0,
    ...     polynomial=np.array([0.0, 1.0, 0.0, 0.0]))
    >>> row[:10].tolist()
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    """
    a0, a1, a2, a3 = polynomial
    y2 = max(0., 1 - x * x - z * z)
    v0 = a0 + a2 * y2
    v1 = a1 * x + 3 * a3 * x * y2
    v2 = a1 * z + 3 * a3 * z * y2
    v3 = a2 * (x * x - y2)
    v4 = 2 * a2 * x * z
    v5 = a2 * (z * z - y2)
    v6 = a3 * (x * x * x - 3 * x * y2)
    v7 = 3 * a3 * z * (x * x - y2)
    v8 = 3 * a3 * x * (z * z - y2)
    v9 = a3 * (z * z * z - 3 * z * y2)
    for off, w in ((0, w0), (20, w2)):
        row[off] += w * v0
        row[off + 1] += w * v1
        row[off + 2] += w * v2
        row[off + 3] += w * v3
        row[off + 4] += w * v4
        row[off + 5] += w * v5
        row[off + 6] += w * v6
        row[off + 7] += w * v7
        row[off + 8] += w * v8
        row[off + 9] += w * v9


@njit(cache=True, inline='always')
def second_moment(raw: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    r""":math:`\langle(\hat a\cdot\hat\ell)(\hat b\cdot\hat\ell)\rangle` from the monomials ``raw`` (``EXPONENTS``).

    Returns
    -------
    float

    Example
    -------
    For one OM axis :math:`\hat\ell = (0.6, 0, 0.8)`:

    >>> raw = np.prod(np.array([0.6, 0.0, 0.8]) ** EXPONENTS, axis=1)
    >>> round(second_moment(raw, np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])), 12)
    0.48
    """
    return (raw[4] * a[0] * b[0] + raw[7] * a[1] * b[1] + raw[9] * a[2] * b[2]
            + raw[5] * (a[0] * b[1] + a[1] * b[0]) + raw[6] * (a[0] * b[2] + a[2] * b[0])
            + raw[8] * (a[1] * b[2] + a[2] * b[1]))


@njit(cache=True, inline='always')
def third_moment(raw: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    r"""Third moment :math:`\langle(\hat a\cdot\hat\ell)(\hat b\cdot\hat\ell)(\hat c\cdot\hat\ell)\rangle` from ``raw``.

    Returns
    -------
    float

    Example
    -------
    >>> raw = np.prod(np.array([0.6, 0.0, 0.8]) ** EXPONENTS, axis=1)
    >>> z = np.array([0.0, 0.0, 1.0])
    >>> round(third_moment(raw=raw, a=z, b=z, c=z), 12)
    0.512
    """
    return (raw[10] * a[0] * b[0] * c[0] + raw[16] * a[1] * b[1] * c[1] + raw[19] * a[2] * b[2] * c[2]
            + raw[11] * (a[0] * b[0] * c[1] + a[0] * b[1] * c[0] + a[1] * b[0] * c[0])
            + raw[12] * (a[0] * b[0] * c[2] + a[0] * b[2] * c[0] + a[2] * b[0] * c[0])
            + raw[13] * (a[0] * b[1] * c[1] + a[1] * b[0] * c[1] + a[1] * b[1] * c[0])
            + raw[15] * (a[0] * b[2] * c[2] + a[2] * b[0] * c[2] + a[2] * b[2] * c[0])
            + raw[17] * (a[1] * b[1] * c[2] + a[1] * b[2] * c[1] + a[2] * b[1] * c[1])
            + raw[18] * (a[1] * b[2] * c[2] + a[2] * b[1] * c[2] + a[2] * b[2] * c[1])
            + raw[14] * (a[0] * b[1] * c[2] + a[0] * b[2] * c[1] + a[1] * b[0] * c[2]
                         + a[1] * b[2] * c[0] + a[2] * b[0] * c[1] + a[2] * b[1] * c[0]))


@njit(cache=True)
def rotate_weights_into(out: np.ndarray, raw: np.ndarray, rotation: np.ndarray, polynomial: np.ndarray,
                        weight: float) -> None:
    r"""The ten :math:`v_m` of both fields in a turned frame, times ``weight``.

    ``raw[f]`` holds the light-weighted monomials of the OM axis in the old
    frame; the columns :math:`\hat x', \hat y', \hat z'` of ``rotation`` are
    the new axes there. The new components are
    :math:`l_{x'} = \hat x'\cdot\hat\ell` etc., so the sums of
    :math:`l_{x'}`, :math:`l_{x'}^2`, ... are contractions of the monomials
    (:func:`second_moment`, :func:`third_moment`), and :math:`v_m` follows as
    in :func:`add_narrow_moments` with :math:`y^2 \to l_{y'}^2`.

    Parameters
    ----------
    out : (2, 10) array
        Written in place.
    raw : (2, 20) array
        Monomials of both fields (``EXPONENTS``).
    rotation : (3, 3) array
        New axes as columns.
    polynomial : (4,) array
        :math:`a_0..a_3`.
    weight : float
        Factor of all moments.

    Returns
    -------
    None

    Example
    -------
    An OM axis along :math:`\hat z` in an unturned frame with the acceptance
    :math:`A(c) = c`: only :math:`v_z = 1`.

    >>> raw = np.zeros((2, 20))
    >>> raw[0] = np.prod(np.array([0.0, 0.0, 1.0]) ** EXPONENTS, axis=1)
    >>> out = np.empty((2, 10))
    >>> rotate_weights_into(out=out, raw=raw, rotation=np.eye(3),
    ...     polynomial=np.array([0.0, 1.0, 0.0, 0.0]), weight=1.0)
    >>> out[0].tolist()
    [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    """
    a0, a1, a2, a3 = polynomial
    x = rotation[:, 0]
    y = rotation[:, 1]
    z = rotation[:, 2]
    for field in range(2):
        r = raw[field]
        vx = x[0] * r[1] + x[1] * r[2] + x[2] * r[3]
        vz = z[0] * r[1] + z[1] * r[2] + z[2] * r[3]
        yy = second_moment(r, y, y)
        xx = second_moment(r, x, x)
        xz = second_moment(r, x, z)
        zz = second_moment(r, z, z)
        xyy = 0.
        zyy = 0.
        xxx = 0.
        xxz = 0.
        xzz = 0.
        zzz = 0.
        if a3 != 0.:
            xyy = third_moment(r, x, y, y)
            zyy = third_moment(r, z, y, y)
            xxx = third_moment(r, x, x, x)
            xxz = third_moment(r, x, x, z)
            xzz = third_moment(r, x, z, z)
            zzz = third_moment(r, z, z, z)
        out[field, 0] = weight * (a0 * r[0] + a2 * yy)
        out[field, 1] = weight * (a1 * vx + 3 * a3 * xyy)
        out[field, 2] = weight * (a1 * vz + 3 * a3 * zyy)
        out[field, 3] = weight * (a2 * (xx - yy))
        out[field, 4] = weight * (2 * a2 * xz)
        out[field, 5] = weight * (a2 * (zz - yy))
        out[field, 6] = weight * (a3 * (xxx - 3 * xyy))
        out[field, 7] = weight * (3 * a3 * (xxz - zyy))
        out[field, 8] = weight * (3 * a3 * (xzz - xyy))
        out[field, 9] = weight * (a3 * (zzz - 3 * zyy))


# ---------------------------------------------------------------------------
# The table of groups
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def _group_slot(slots, keys, k0, k1, k2, k3, k4):
    """Slot of the cell ``(k0..k4)`` in an open-addressing table, keys compared in full."""
    code = _geometry_bit_hash(np.uint64(k0) ^ np.uint64(k1) * np.uint64(0x9e3779b97f4a7c15)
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
def _grow_groups(slots, keys, values, used):
    """The table of groups with twice the slots and rows, the cells placed anew."""
    fresh = np.full(len(slots) * 2, -1, np.int64)
    larger_keys = np.empty((len(keys) * 2, 5), np.int64)
    larger_keys[:used] = keys[:used]
    larger = np.zeros((len(values) * 2, values.shape[1]))
    larger[:used] = values[:used]
    for old in range(used):
        fresh[_group_slot(fresh, larger_keys, larger_keys[old, 0], larger_keys[old, 1],
                         larger_keys[old, 2], larger_keys[old, 3], larger_keys[old, 4])] = old
    return fresh, larger_keys, larger


@njit(cache=True, inline='always')
def _group_row(slots, keys, values, used, k0, k1, k2, k3, k4):
    """Row of the cell ``(k0..k4)``, a new one if the cell is new; the table grows when half full."""
    if 2 * (used + 1) > len(slots):
        slots, keys, values = _grow_groups(slots, keys, values, used)
    slot = _group_slot(slots, keys, k0, k1, k2, k3, k4)
    if slots[slot] < 0:
        slots[slot] = used
        keys[used, 0] = k0
        keys[used, 1] = k1
        keys[used, 2] = k2
        keys[used, 3] = k3
        keys[used, 4] = k4
        used += 1
    return slots, keys, values, used, slots[slot]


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
# Steps 1-3 for one pencil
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
def pencil_frame(hx: float, hy: float, hz: float, sx: float, sy: float, sz: float, cosine: float,
                 major: np.ndarray, look: np.ndarray) -> PencilFrame:
    r"""Step 2: :math:`\theta`, the axis :math:`\hat x` and the OM axis components :math:`l_x, l_z`.

    :math:`\hat x` is the part of :math:`\hat h` normal to :math:`\hat s`,
    normalised; for :math:`\hat h \parallel \hat s` the major axis of the
    pencil. :math:`\theta = \operatorname{atan2}(\sin\theta, \cos\theta)`.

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
    r"""Step 3: covariance of the pencil's angles seen from the OM in the axes :math:`(\hat x, \hat y)`.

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
    >>> shape = pencil_shape(np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]]), np.zeros((1, 6)))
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
def _add_look_monomials(row, w0, w2, lx, ly, lz, powers, monomials):
    r"""Step 5 of a wide pencil: add :math:`w\,l_x^i l_y^j l_z^k` of both fields (``EXPONENTS``)."""
    for a in range(3):
        powers[a, 0] = 1.
    for k in range(1, 4):
        powers[0, k] = powers[0, k - 1] * lx
        powers[1, k] = powers[1, k - 1] * ly
        powers[2, k] = powers[2, k - 1] * lz
    for m in range(monomials):
        e = EXPONENTS[m]
        factor = powers[0, e[0]] * powers[1, e[1]] * powers[2, e[2]]
        row[m] += w0 * factor
        row[20 + m] += w2 * factor


@njit(cache=True, inline='always')
def _add_geometry(row, mass, r, coordinate, t_emit, tau, cxx, cxy, cyy):
    r"""Step 5: add the light-weighted geometry of a pencil to its group.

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


# ---------------------------------------------------------------------------
# Steps 6-7: the width of a group and the regrouping
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def tilted_frame(h0: np.ndarray, h2: np.ndarray, l11: float, l21: float, l22: float, xi0: float,
                 xi1: float, rotation: np.ndarray) -> float:
    r"""Step 6: the direction of a group tilted by :math:`L\xi` and the OM angle seen from it.

    In the frame of the group the OM direction is
    :math:`\hat h = (h_0, 0, h_2) = (\sin\theta, 0, \cos\theta)`. The tilted direction is
    :math:`\hat z' \propto (L_{11}\xi_0,\ L_{21}\xi_0 + L_{22}\xi_1,\ 1)`;
    :math:`\hat x'` is the part of :math:`\hat h` normal to it and
    :math:`\hat y' = \hat z'\times\hat x'`. The columns of ``rotation`` are
    set to :math:`\hat x', \hat y', \hat z'`.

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


@njit(cache=True)
def _regroup(radii, angles, clocks, spreads, moments, masses, R, radial_log_step,
            clock_step, theta_min, theta_ratio, speed_ref, theta_thresholds=None,
            theta_lut=None, theta_first=0):
    r"""Step 7: sum the nodes of the width rules back onto the cells of step 4.

    The cells are those of :func:`pencil_groups` with :math:`\tau = t_e + r/v_{ref}`
    of the node. The moments add; :math:`r`, the coordinate and :math:`t_e`
    are averaged with the node masses. The clock variance pools the spread of
    the node means and the windows of the nodes, each of variance
    :math:`w^2/12`.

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
        Tables of :func:`build_theta_thresholds` and
        :func:`build_theta_bit_lut`.

    Returns
    -------
    tuple of arrays
        :math:`r`, :math:`\theta`, :math:`t_e`, window width and moments of
        the groups, in the order of their first node.
    """
    slots = np.full(8, -1, np.int64)
    keys = np.empty((4, 5), np.int64)
    values = np.zeros((4, 26))
    used = 0
    log_theta = math.log1p(theta_ratio)
    last_r = 0.
    cap = 0.
    radial_key = 0
    flight = 0.
    for p in range(len(radii)):
        r = radii[p]
        theta = angles[p]
        if p == 0 or r != last_r:
            cap = math.asin(R / r)
            radial_key = int(math.floor(math.log(r) / radial_log_step))
            flight = r / speed_ref
            last_r = r
        hit = theta <= cap
        coordinate = r * math.sin(theta) / R if hit else theta
        cell = _theta_cell(theta, theta_min, log_theta, theta_thresholds, theta_lut, theta_first)
        tau = clocks[p] + flight
        slots, keys, values, used, index = _group_row(
            slots, keys, values, used, radial_key, int(math.floor(tau / clock_step)), int(hit), cell, 0)
        row = values[index]
        for field in range(2):
            for m in range(10):
                row[field * 10 + m] += moments[p, field, m]
        mass = masses[p]
        new_mass = row[20] + mass
        difference = tau - row[24]
        row[24] += mass / new_mass * difference
        row[25] += mass * (difference * (tau - row[24]) + spreads[p] * spreads[p] / 12)
        row[20] = new_mass
        row[21] += mass * r
        row[22] += mass * coordinate
        row[23] += mass * clocks[p]
    out_r = np.empty(used)
    out_theta = np.empty(used)
    out_clock = np.empty(used)
    out_spread = np.empty(used)
    out_m = np.empty((used, 2, 10))
    for j in range(used):
        row = values[j]
        mass = row[20]
        r = row[21] / mass
        out_r[j] = r
        out_theta[j] = _angle_of_group(keys[j, 2], row[22] / mass, r, R)
        out_clock[j] = row[23] / mass
        out_spread[j] = math.sqrt(12 * max(0., row[25] / mass))
        out_m[j, 0] = row[:10]
        out_m[j, 1] = row[10:20]
    return out_r, out_theta, out_clock, out_spread, out_m


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

# 3.7-4.5 ms for the 14,116 pencils of notebooks/order1.ipynb, with the frame and pencil checks of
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
                  r_min: float = 0., r_max: float = np.inf) -> PencilGroups:
    r"""The groups of the pencils seen from one OM (steps 1-7 of the module docstring).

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
        of step 6); for ``radial_only`` the rule of
        :func:`lighthit._receiver_radial_rule.inverse_angle_rule`.
    covariance_tolerance : float
        Relative angular variance above which a pencil is wide.
    selected : (S,) int64 array, optional
        Only these pencils.
    radial_only : bool
        Screening: two angles per wide group (:func:`radial_rule`) and no
        spread for pencils pointing away from the OM.
    hierarchy_parent, next_node : (P,) int64 arrays, optional
        Pencils in preorder with parents (``-2``) before their children: a
        parent far from the cone of the glass, at least
        ``hierarchy_smoothing`` angular spreads, stands for its children,
        which are skipped (``docs/route-speed.md``, parent pixels).
    hierarchy_smoothing : float
        That distance in spreads.
    theta_thresholds, theta_lut, theta_first : optional
        Tables of the angle cells.
    geometry_ids : (P,) int64 array, optional
        Shared emission geometries (:func:`share_pencil_geometry`).
    geometry_count : int
        Their number.
    hierarchy_time_var : (P,) array, optional
        Variance of the children's times about a parent, ns^2; a parent with
        more than ``hierarchy_time_var_max`` does not stand for them.
    hierarchy_time_var_max : float
        That limit, ns^2.
    r_min, r_max : float
        Radial range of the tables, m.

    Returns
    -------
    PencilGroups

    Example
    -------
    One narrow pencil along :math:`z` from the origin, the OM at
    :math:`(1, 0, 3)` m: one group at :math:`r = \sqrt{10}` m and
    :math:`\theta = \arctan(1/3)`, carrying :math:`v_1 = a_0 = 1`:

    >>> from lighthit._prompt_numba import pencil_shape
    >>> from lighthit._receiver_radial_rule import GAUSS_TAU, GAUSS_WEIGHTS, inverse_angle_rule
    >>> nodes, weights = inverse_angle_rule(GAUSS_TAU, GAUSS_WEIGHTS)
    >>> direction, major = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])
    >>> groups = pencil_groups(receiver=np.array([1.0, 0.0, 3.0]), look=np.array([0.0, 0.0, 1.0]),
    ...     origin=0.0, position=np.zeros((1, 3)), direction=direction, w0=np.ones(1), w2=np.zeros(1),
    ...     clocks=np.zeros(1), major=major, var_major=np.zeros(1), var_minor=np.zeros(1),
    ...     shape=pencil_shape(direction, major, np.zeros((1, 6))), polynomial=np.array([1.0, 0.0, 0.0, 0.0]),
    ...     R=0.216, radial_log_step=0.02, clock_step=0.5, theta_min=2e-3, theta_ratio=0.08, speed_ref=0.22,
    ...     gauss_x=nodes, gauss_w=weights, covariance_tolerance=1 / 36)
    >>> groups.radii.round(6).tolist(), groups.angles.round(6).tolist(), float(groups.moments[0, 0, 0])
    ([3.162278], [0.321751], 1.0)
    """
    # the table of groups: keys (radial, clock, hit, angle cell, wide)
    slots = np.full(8, -1, np.int64)
    keys = np.empty((4, 5), np.int64)
    values = np.zeros((4, GROUP_COLUMNS))
    used = 0
    shape_samples = 0
    log_theta = math.log1p(theta_ratio)
    powers = np.empty((3, 4))
    monomials = 10 if polynomial[3] == 0. else 20

    # the store of shared emission geometries of this OM
    geometry_slot = np.full(geometry_count, -1, np.int32)
    slots_used = 0
    geometry = np.empty((min(geometry_count, GEOMETRY_STORE), 10))
    geometry_keys = np.empty((len(geometry), 2), np.int64)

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

        # 1. geometry, from the store when the emission point is shared
        gid = -1 if geometry_ids is None else geometry_ids[p]
        g = geometry_slot[gid] if gid >= 0 else -1
        if g >= 0:
            dx = geometry[g, 0]
            dy = geometry[g, 1]
            dz = geometry[g, 2]
            r = geometry[g, 3]
            hx = geometry[g, 4]
            hy = geometry[g, 5]
            hz = geometry[g, 6]
            cap = geometry[g, 7]
            t_emit = geometry[g, 8]
            tau = geometry[g, 9]
            k0 = geometry_keys[g, 0]
            k1 = geometry_keys[g, 1]
        else:
            dx, dy, dz, r = _separation(receiver, position[p])
            if r <= R:
                # inside this OM's glass (a particle crossing the OM): no
                # scattered light of this OM; a parent descends to its children
                inside += 1
                continue
            if r < r_min or r > r_max:
                # outside the radial range of the tables (counted, no light):
                # far pencils carry less than exp(-mu_a r_max) of their light,
                # near ones lie in the thin shell between the glass and the
                # first table radius; a parent descends to its children
                outside += 1
                continue
            hx = dx / r
            hy = dy / r
            hz = dz / r
            cap = math.asin(R / r)
            t_emit = clocks[p] - origin
            tau = t_emit + r / speed_ref
            k0 = int(math.floor(math.log(r) / radial_log_step))
            k1 = int(math.floor(tau / clock_step))
            if gid >= 0:
                if slots_used == len(geometry):
                    larger = np.empty((2 * len(geometry), 10))
                    larger[:slots_used] = geometry[:slots_used]
                    larger_keys = np.empty((2 * len(geometry), 2), np.int64)
                    larger_keys[:slots_used] = geometry_keys[:slots_used]
                    geometry = larger
                    geometry_keys = larger_keys
                g = slots_used
                slots_used += 1
                geometry_slot[gid] = g
                geometry[g, 0] = dx
                geometry[g, 1] = dy
                geometry[g, 2] = dz
                geometry[g, 3] = r
                geometry[g, 4] = hx
                geometry[g, 5] = hy
                geometry[g, 6] = hz
                geometry[g, 7] = cap
                geometry[g, 8] = t_emit
                geometry[g, 9] = tau
                geometry_keys[g, 0] = k0
                geometry_keys[g, 1] = k1
        sx = direction[p, 0]
        sy = direction[p, 1]
        sz = direction[p, 2]
        cosine = min(1., max(-1., hx * sx + hy * sy + hz * sz))

        # a parent stands for its children when it is far from the cone of
        # the glass and its children's times agree; otherwise the children
        # (the next pencils) are taken
        if hierarchy_parent is not None and hierarchy_parent[p] == -2:
            parent_cosine = (dx * sx + dy * sy + dz * sz) / r
            parent_theta = math.acos(min(1., max(-1., parent_cosine)))
            extent = var_major[p] + shape[p, 6] / (r * r)
            gap = max(0., parent_theta - cap)
            if parent_theta < .5 * math.pi and gap * gap < hierarchy_smoothing * hierarchy_smoothing * extent:
                continue
            if hierarchy_time_var is not None and hierarchy_time_var[p] > hierarchy_time_var_max:
                continue
            cursor = next_node[p]

        # 2. frame of the pencil
        sine, theta, nx, ny, nz, lx, lz = pencil_frame(hx, hy, hz, sx, sy, sz, cosine,
                                                       major[p], look)

        # 3. angular spread seen from the OM
        threshold = covariance_tolerance * (theta * theta + (R / r) ** 2)
        cxx, cyy, cxy, wide = angular_spread(major[p, 0], major[p, 1], major[p, 2], shape[p],
                                             var_major[p], var_minor[p], r, nx, ny, nz, threshold)
        if radial_only and theta > math.pi / 2:
            wide = False

        # 4. cell of the group
        hit = theta <= cap
        coordinate = r * sine / R if hit else theta
        cell = _theta_cell(theta, theta_min, log_theta, theta_thresholds, theta_lut, theta_first)
        slots, keys, values, used, row_index = _group_row(slots, keys, values, used, k0, k1,
                                                         int(hit), cell, int(wide))
        row = values[row_index]

        # 5. sums of the group
        if wide and not radial_only:
            yx = sy * nz - sz * ny
            yy = sz * nx - sx * nz
            yz = sx * ny - sy * nx
            ly = look[0] * yx + look[1] * yy + look[2] * yz
            _add_look_monomials(row, w0[p], w2[p], lx, ly, lz, powers, monomials)
        else:
            add_narrow_moments(row, w0[p], w2[p], lx, lz, polynomial)
        mass = abs(w0[p]) if w0[p] != 0. else abs(w2[p])
        _add_geometry(row, mass, r, coordinate, t_emit, tau, cxx, cxy, cyy)

    # 6. one row per narrow group, the nodes of the width rule per wide one
    wide_groups = 0
    for j in range(used):
        if keys[j, 4] != 0:
            wide_groups += 1
    maximum = used + wide_groups * ((2 if radial_only else len(gauss_x) ** 2) - 1)
    radii = np.empty(maximum)
    angles = np.empty(maximum)
    time = np.empty(maximum)
    spread = np.empty(maximum)
    moments = np.empty((maximum, 2, 10))
    masses = np.empty(maximum)
    emitted = 0
    raw = np.empty((2, 20))
    rotation = np.empty((3, 3))
    for j in range(used):
        row = values[j]
        mass = row[MASS]
        r = row[SUM_RADIUS] / mass
        cap = math.asin(R / r)
        group_time = row[SUM_EMISSION] / mass
        group_spread = math.sqrt(12 * max(0., row[ARRIVAL_SQUARES] / mass))
        theta = _angle_of_group(keys[j, 2], row[SUM_COORDINATE] / mass, r, R)
        cxx = max(0., row[SUM_COVARIANCE_XX] / mass)
        cxy = row[SUM_COVARIANCE_XY] / mass
        cyy = max(0., row[SUM_COVARIANCE_YY] / mass)
        cubature = keys[j, 4] != 0

        # screening: two angles on the principal axes of the covariance
        if radial_only and cubature:
            half = (cxx + cyy) / 2
            disc = math.sqrt(max(0., (cxx - cyy) ** 2 / 4 + cxy * cxy))
            psi = .5 * math.atan2(2 * cxy, cxx - cyy)
            p0, t0, p1, t1 = radial_rule(math.cos(psi) * theta, -math.sin(psi) * theta,
                                         max(0., half + disc), max(0., half - disc), cap,
                                         gauss_x, gauss_w)
            for probability, sample_theta in ((p0, t0), (p1, t1)):
                if probability == 0:
                    continue
                radii[emitted] = r
                angles[emitted] = sample_theta
                time[emitted] = group_time
                spread[emitted] = group_spread
                masses[emitted] = probability * mass
                moments[emitted, 0] = probability * row[:10]
                moments[emitted, 1] = probability * row[20:30]
                emitted += 1
                shape_samples += 1
            continue

        # Cholesky factor L of the covariance
        l11 = math.sqrt(cxx)
        l21 = cxy / l11 if l11 > 0 else 0.
        l22 = math.sqrt(max(0., cyy - l21 * l21))
        if not cubature:
            radii[emitted] = r
            angles[emitted] = theta
            time[emitted] = group_time
            spread[emitted] = group_spread
            for m in range(10):
                moments[emitted, 0, m] = row[m]
                moments[emitted, 1, m] = row[20 + m]
            masses[emitted] = mass
            emitted += 1
            continue

        # the Gauss-Hermite nodes L xi, each turned into its own frame
        for m in range(20):
            raw[0, m] = row[m]
            raw[1, m] = row[20 + m]
        nodes = len(gauss_x)
        h0 = math.sin(theta)
        h2 = math.cos(theta)
        for first in range(nodes):
            for second in range(nodes):
                weight = gauss_w[first] * gauss_w[second]
                sample_theta = tilted_frame(h0, h2, l11, l21, l22, gauss_x[first], gauss_x[second],
                                            rotation)
                shape_samples += 1
                radii[emitted] = r
                angles[emitted] = sample_theta
                time[emitted] = group_time
                spread[emitted] = group_spread
                rotate_weights_into(moments[emitted], raw, rotation, polynomial, weight)
                masses[emitted] = weight * mass
                emitted += 1

    # 7. the nodes back onto the cells
    radii, angles, time, spread, moments = _regroup(
        radii[:emitted], angles[:emitted], time[:emitted], spread[:emitted], moments[:emitted],
        masses[:emitted], R, radial_log_step, clock_step, theta_min, theta_ratio, speed_ref,
        theta_thresholds, theta_lut, theta_first)
    for k in range(len(radii)):
        radii[k] = min(r_max, max(r_min, radii[k]))
    return PencilGroups(radii, angles, time, spread, moments, shape_samples, inside, outside)


# not cached: an argument is a compiled function, which the cache cannot key
# across processes (every process compiled anew and grew the index)
@njit(nogil=True)
def screen_batch(positions: np.ndarray, looks: np.ndarray, origins: np.ndarray, targets: np.ndarray,
                 source_arguments: tuple, evaluate: Callable, lookup_arguments: tuple) -> ScreenCharges:
    """Order-1 charge of many OMs on the screening groups, in one compiled loop.

    For each OM ``targets[j]``: its groups (:func:`pencil_groups` with
    ``source_arguments``), then ``evaluate`` (a charge-only lookup,
    :func:`lighthit._receiver_first_lookup.charge_groups` or
    :func:`lighthit._receiver_band_first.charge_only`) with
    ``lookup_arguments``.

    Parameters
    ----------
    positions, looks : (R, 3) arrays
        OM centres (m) and axes.
    origins : (R,) array
        Clock origins, ns.
    targets : (T,) int64 array
        The OMs to screen.
    source_arguments : tuple
        The arguments of :func:`pencil_groups` after ``origin``.
    evaluate : compiled function
        Charge of every group.
    lookup_arguments : tuple
        Its arguments after the radii, angles and moments.

    Returns
    -------
    ScreenCharges

    Example
    -------
    The pencil of :func:`pencil_groups` on tables of ones: the charge is the
    scale :math:`\\mu_s e^{-\\mu_t(r - R)}/r` at :math:`r = \\sqrt{10}` m:

    >>> from lighthit._prompt_numba import pencil_shape
    >>> from lighthit._receiver_first_lookup import charge_groups
    >>> from lighthit._receiver_radial_rule import GAUSS_TAU, GAUSS_WEIGHTS, inverse_angle_rule
    >>> nodes, weights = inverse_angle_rule(GAUSS_TAU, GAUSS_WEIGHTS)
    >>> direction, major = np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0.0, 0.0]])
    >>> source = (np.zeros((1, 3)), direction, np.ones(1), np.zeros(1), np.zeros(1), major, np.zeros(1),
    ...     np.zeros(1), pencil_shape(direction, major, np.zeros((1, 6))), np.array([1.0, 0.0, 0.0, 0.0]),
    ...     0.216, 0.02, 0.5, 2e-3, 0.08, 0.22, nodes, weights, 1 / 36)
    >>> lookup = (np.log(np.array([2.0, 4.0])), 0.216, 0.9, np.array([0.1]), np.array([0.02]), np.ones(1),
    ...     np.zeros(1), 0.22, np.ones((2, 9, 2, 10)), np.ones((2, 33, 2, 10)))
    >>> screened = screen_batch(positions=np.array([[1.0, 0.0, 3.0]]), looks=np.array([[0.0, 0.0, 1.0]]),
    ...     origins=np.zeros(1), targets=np.zeros(1, np.int64), source_arguments=source,
    ...     evaluate=charge_groups, lookup_arguments=lookup)
    >>> screened.charge.round(9).tolist(), screened.groups.tolist()
    ([0.004710584], [1])
    """
    charge = np.empty(len(targets))
    counts = np.empty(len(targets), np.int64)
    samples = np.empty(len(targets), np.int64)
    for j in range(len(targets)):
        om = targets[j]
        groups = pencil_groups(positions[om], looks[om], origins[om], *source_arguments)
        charge[j] = evaluate(groups.radii, groups.angles, groups.moments, *lookup_arguments).sum()
        counts[j] = len(groups.radii)
        samples[j] = groups.shape_samples
    return ScreenCharges(charge, counts, samples)
