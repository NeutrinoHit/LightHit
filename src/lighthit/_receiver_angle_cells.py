r"""Logarithmic cells of the angle :math:`\theta` of a pencil to the OM direction.

Why
---
Pencils are grouped by their angle :math:`\theta` to the OM direction
(:mod:`lighthit._receiver_first_groups`) on cells of constant relative width,
so that the error of the grouping is the same at every angle. The cell of an
angle is a logarithm; the grouping takes it once per pencil and OM, so the
cells are also found by a search in precomputed thresholds that gives the
same cell for every float.

Notation
--------
=====================  ==============================  ============
symbol                 name in the code                unit
=====================  ==============================  ============
:math:`\theta`         ``theta``, angle                rad
:math:`\theta_{lo}`    ``theta_lo``, lowest angle of   rad
                       the logarithmic cells
:math:`q`              relative width of a cell        1
:math:`\ln(1 + q)`     ``log_theta_ratio``             1
:math:`\theta_k`       ``thresholds[k]``, smallest     rad
                       float of cell :math:`k + 1`
=====================  ==============================  ============

Method
------
1. **Cell** (:func:`scalar_theta_index`): 0 below :math:`\theta_{lo}`, else
   :math:`1 + \lfloor\ln(\theta/\theta_{lo})/\ln(1 + q)\rfloor`.
2. **Thresholds** (:func:`build_theta_thresholds`): the smallest float of
   every cell, found from :math:`\theta_{lo}(1 + q)^k` by moving single
   floats until the cell of step 1 changes; a binary search in them
   (:func:`threshold_theta_index`) gives the cell of step 1 for every float
   in :math:`[0, \pi]`.
3. **Buckets** (:func:`build_theta_bit_lut`): the floats with the same
   leading bits (sign, exponent and the first mantissa bits) form a bucket;
   a table gives the first threshold above every bucket, from which a few
   steps find the cell (:func:`bit_lut_theta_index`).

``tests/test_first_theta_thresholds.py`` checks the three rules against each
other on every cell edge and on random angles.
"""
from __future__ import annotations

import math

import numpy as np
from llvmlite import ir
from numba import types
from ._jit import njit
from numba.extending import intrinsic

#: The float bits above this shift (sign, exponent and the 5 leading
#: mantissa bits) number the buckets of :func:`build_theta_bit_lut`.
BUCKET_SHIFT = 47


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

    Parameters
    ----------
    theta, theta_lo, log_theta_ratio : float
        As in :func:`scalar_theta_index`.
    thresholds : (K,) array
        :func:`build_theta_thresholds`; when empty, or for an angle that is
        not finite or above :math:`\\pi`, the logarithm is taken.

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


@njit(cache=True, nogil=True)
def build_theta_bit_lut(theta_lo: float, thresholds: np.ndarray) -> tuple[np.ndarray, int]:
    """First threshold above the lower end of every bucket of float bits.

    A bucket is the set of floats with the same bits above ``BUCKET_SHIFT``;
    from its entry a cell is found by stepping over the few thresholds of
    the bucket.

    Parameters
    ----------
    theta_lo : float
        :math:`\\theta_{lo}`, rad.
    thresholds : (K,) array
        :func:`build_theta_thresholds`.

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

    Parameters
    ----------
    theta, theta_lo, log_theta_ratio : float
        As in :func:`scalar_theta_index`.
    thresholds : (K,) array
        :func:`build_theta_thresholds`.
    lut : (N,) int64 array
        :func:`build_theta_bit_lut`; when empty, or for a bucket outside
        it, the binary search of :func:`threshold_theta_index` is taken.
    first : int
        Bucket of :math:`\\theta_{lo}`.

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
def theta_cell(theta: float, theta_lo: float, log_theta_ratio: float, thresholds: np.ndarray | None,
               lut: np.ndarray | None, first: int) -> int:
    """The cell of :func:`scalar_theta_index` by the fastest rule given.

    Parameters
    ----------
    theta, theta_lo, log_theta_ratio : float
        As in :func:`scalar_theta_index`.
    thresholds : array or None
        :func:`build_theta_thresholds`; ``None`` takes the logarithm.
    lut, first : array or None, int
        :func:`build_theta_bit_lut`.

    Returns
    -------
    int

    Example
    -------
    >>> theta_cell(theta=0.8, theta_lo=0.5, log_theta_ratio=math.log1p(0.5), thresholds=None, lut=None,
    ...     first=0)
    2
    """
    if thresholds is None:
        return scalar_theta_index(theta, theta_lo, log_theta_ratio)
    return bit_lut_theta_index(theta, theta_lo, log_theta_ratio, thresholds, lut, first)
