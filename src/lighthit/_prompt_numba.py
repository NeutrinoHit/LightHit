r"""Pencils: the Cherenkov rings of the light elements gathered by place and direction.

Why
---
Order 1 sums, for every OM, the light of every emission point and direction
that scatters once into the OM. The Cherenkov ring of every piece of an
element is sampled at ``ring_nodes`` azimuths (96 by default), finely enough
for the forward-peaked scattering of water: the 400 elements of
``notebooks/order1.ipynb`` give 478 pieces and 45,888 (point, direction)
pairs. Pairs close in position and in direction scatter into an OM nearly
alike, so they are summed into *pencils*: the light of one cell of space and
one pixel of directions, with its mean point, time and direction and its
spread. A pencil keeps the spread (second moments) so that the grouping of
:mod:`lighthit._receiver_first_groups` can integrate over it.

Notation
--------
=====================  ==================================  ==================
symbol                 name in the code                    unit
=====================  ==================================  ==================
:math:`\mathbf x_0`    ``start``, element start            m
:math:`\hat u`         ``direction`` of the element        1
:math:`\ell`           ``length`` of the element           m
:math:`c_0,\ c_2`      ``coefficient0``,                   photons nm
                       ``coefficient2``: light
                       :math:`c_0 + c_2/n^2`
:math:`\cos\theta_c`   ``cone_cosine`` of the element      1
:math:`n_a`            sub-segments of an element,         1
                       :math:`\lceil \ell/\Delta a\rceil`
:math:`N`              ``ring_nodes``, azimuths            1
:math:`\mathbf p,\ t`  centre and time of a                m, ns
                       sub-segment
:math:`\hat s`         direction of a ring node            1
:math:`w_0,\ w_2`      shares of :math:`c_0,\ c_2`         photons nm
                       of a node
:math:`\Delta`         ``cell_m``, cell size               m
:math:`F`              ``face_pixels``, pixels along       1
                       a cube face
=====================  ==================================  ==================

Method
------
1. **Sub-segments** (:func:`subsegment_cells`): element :math:`i` is cut into
   :math:`n_a = \lceil \ell/\Delta a\rceil` pieces with
   :math:`\Delta a = \Delta/2`; piece :math:`k` has the centre and time

   .. math::
       \mathbf p = \mathbf x_0 + \frac{k + 1/2}{n_a}\,\ell\,\hat u, \qquad
       t = t_{start} + \frac{k + 1/2}{n_a}\,(t_{end} - t_{start}),

   and lies in the cell :math:`\lfloor(\mathbf p - \mathbf x_{min})/\Delta\rfloor`.
2. **Ring nodes** (:func:`compress_subsegments`): the cone of a piece is
   sampled at :math:`N` azimuths,

   .. math::
       \hat s_q = \cos\theta_c\,\hat u + \sin\theta_c\,(\cos\varphi_q\,\hat e_1
       + \sin\varphi_q\,\hat e_2), \qquad
       \varphi_q = \varphi_i + 2\pi q/N,

   with the phase :math:`\varphi_i = 2\pi\{i\gamma\}/N` (:math:`\gamma` the
   golden ratio) that differs from element to element, so the nodes of
   neighbouring elements do not line up. Each node carries
   :math:`w_{0,2} = c_{0,2}/(n_a N)`.
3. **Bins**: a node goes to the bin (cell of :math:`\mathbf p`, pixel of
   :math:`\hat s` on the equi-angular cube sphere with :math:`6F^2` pixels,
   :func:`cube_sphere_pixel`). A bin sums the moments

   .. math::
       \sum w_0,\ \sum w_2,\ \sum w_0\mathbf p,\ \sum w_0 t,\ \sum w_0\hat s,\
       \sum w_0\big(\hat s\hat s^T + \tfrac{\delta^2}{12}\hat\tau\hat\tau^T\big),\
       \sum w_0\big(\mathbf p\mathbf p^T + \tfrac{(\ell/n_a)^2}{12}\hat u\hat u^T\big),

   where a node stands for an arc of length :math:`\delta = 2\pi\sin\theta_c/N`
   along the ring tangent :math:`\hat\tau` and a piece for a segment of
   length :math:`\ell/n_a` along :math:`\hat u` (a uniform segment of length
   :math:`L` has the variance :math:`L^2/12`).
4. **Pencils** (:func:`finish_pencils`): the mean point, time and the
   direction :math:`\hat d = \mathbf R/|\mathbf R|` of the resultant
   :math:`\mathbf R = \sum w_0\hat s/\sum w_0`; the direction covariance
   :math:`C = \langle\hat s\hat s^T\rangle - \mathbf R\mathbf R^T` projected
   on the plane normal to :math:`\hat d` and diagonalised there, which gives
   the major axis and the variances along the two axes (rad\ :sup:`2`); the
   position covariance.
5. **Shape** (:func:`pencil_shape`): the position covariance projected on
   the major and the minor axis, used by every OM. The six components of the
   covariance are not kept.

:func:`min_distance_to_segments` gives the distance from every OM to the
nearest element; the route uses it to choose the OMs it computes.

The pencils of one bin are summed in the order of the sub-segments listed,
whatever the number of threads (:func:`lighthit.prompt_pencils.compress` cuts the list into
ranges of whole cells). Settings: ``PromptConfig``
in :mod:`lighthit.prompt`; their measurements:
``scripts/route_speed/order1_settings.py``; the method in full:
``docs/order1.md``.
"""
from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np
from ._jit import njit, prange

from .sources import PARALLEL_COSINE

TWO_PI = 2.0 * math.pi

#: Fractional part of the golden ratio: the step of the azimuth phase from one
#: element to the next. Its multiples fill [0, 1) most evenly.
GOLDEN_FRACTION = 0.6180339887498949

#: Columns of the moment table of a bin:
#: ``w0 w2 w0x w0y w0z w0t w0sx w0sy w0sz`` (0-8), the direction second
#: moments ``sxx syy szz sxy sxz syz`` (9-14) and the position second moments
#: ``xx yy zz xy xz yz`` (15-20), all weighted by :math:`w_0`.
N_PENCIL_MOMENTS = 21

#: First columns of the second moments of the direction and of the position.
DIRECTION_MOMENTS = 9
POSITION_MOMENTS = 15

#: An unused slot of the hash table of bins.
EMPTY_SLOT = -1


class SubsegmentCells(NamedTuple):
    """Every sub-segment of every element (step 1).

    Attributes
    ----------
    cell : (S,) int64 array
        Number of the position cell.
    element : (S,) int64 array
        Element of the sub-segment.
    sub : (S,) int64 array
        Its index among the :math:`n_a` pieces of the element.
    """
    cell: np.ndarray
    element: np.ndarray
    sub: np.ndarray


class BinMoments(NamedTuple):
    """The occupied bins of a list of sub-segments (steps 2-3).

    Attributes
    ----------
    keys : (B,) int64 array
        Bin number, ``cell * 6 F^2 + pixel``.
    moments : (B, N_PENCIL_MOMENTS) array
        The sums of the module docstring.
    """
    keys: np.ndarray
    moments: np.ndarray


class Pencils(NamedTuple):
    """Pencils of light (step 4).

    Attributes
    ----------
    position : (P, 3) array
        Mean emission point, m.
    direction : (P, 3) array
        Unit direction :math:`\\hat d`.
    w0, w2 : (P,) arrays
        Light of the two Cherenkov fields, photons nm.
    time : (P,) array
        Mean emission time, ns.
    major : (P, 3) array
        Major axis of the direction spread, normal to ``direction``.
    var_major, var_minor : (P,) arrays
        Variances of the direction along the major and minor axes, rad^2.
    shape : (P, 4) array
        Position spread on the two axes, m^2 (:func:`pencil_shape`).
    """
    position: np.ndarray
    direction: np.ndarray
    w0: np.ndarray
    w2: np.ndarray
    time: np.ndarray
    major: np.ndarray
    var_major: np.ndarray
    var_minor: np.ndarray
    shape: np.ndarray


class PixelTree(NamedTuple):
    """Pencils of two pixel sizes in preorder: every parent is followed by its children.

    Attributes
    ----------
    pencils : Pencils
    parent_rows : (K + 1,) int64 array
        Rows of the parents, then the number of rows: the children of parent
        ``k`` are the rows ``parent_rows[k] + 1 .. parent_rows[k + 1] - 1``.
    parent_time_var : (K,) array
        Variance of the times of the children about their parent, ns^2.
    """
    pencils: Pencils
    parent_rows: np.ndarray
    parent_time_var: np.ndarray


# ---------------------------------------------------------------------------
# Bins: cells, pixels and their hash table
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def cube_sphere_pixel(sx: float, sy: float, sz: float, face_pixels: int) -> int:
    r"""Pixel of a unit vector on the equi-angular cube sphere.

    The face is that of the largest component; on it the two other
    components divided by the largest, :math:`(a, b)`, give the pixel
    :math:`\lfloor (\arctan a + \pi/4)/(\pi/2)\, F\rfloor` along each side.
    Equal steps in :math:`\arctan` make the pixels nearly equal in solid
    angle.

    Parameters
    ----------
    sx, sy, sz : float
        Unit vector.
    face_pixels : int
        Pixels :math:`F` along a side of a face.

    Returns
    -------
    int
        Pixel number in ``0 .. 6 F^2 - 1``.

    Example
    -------
    >>> cube_sphere_pixel(sx=0.0, sy=0.0, sz=1.0, face_pixels=4)
    74
    """
    ax = abs(sx)
    ay = abs(sy)
    az = abs(sz)
    if ax >= ay and ax >= az:
        face = 0 if sx > 0 else 1
        a = sy / ax
        b = sz / ax
    elif ay >= az:
        face = 2 if sy > 0 else 3
        a = sx / ay
        b = sz / ay
    else:
        face = 4 if sz > 0 else 5
        a = sx / az
        b = sy / az
    quarter = 0.25 * math.pi
    i = int((math.atan(a) + quarter) / (2.0 * quarter) * face_pixels)
    j = int((math.atan(b) + quarter) / (2.0 * quarter) * face_pixels)
    i = min(max(i, 0), face_pixels - 1)
    j = min(max(j, 0), face_pixels - 1)
    return (face * face_pixels + i) * face_pixels + j


@njit(cache=True, nogil=True, inline="always")
def _hash_slot(keys, key):
    """Slot of ``key`` in an open-addressing table: its own slot or the first empty one.

    The key is mixed into a slot number, then the slots are probed one by
    one. The table length is a power of two.
    """
    mask = keys.shape[0] - 1
    # the two 31-bit halves of the key times the multipliers of MurmurHash2
    # and MurmurHash3
    mixed = key ^ (key >> 31)
    mixed = (mixed & 0x7FFFFFFF) * 0x5BD1E995 + ((mixed >> 31) & 0x7FFFFFFF) * 0x1B873593
    slot = (mixed ^ (mixed >> 17)) & mask
    while True:
        current = keys[slot]
        if current == key or current == EMPTY_SLOT:
            return slot
        slot = (slot + 1) & mask


@njit(cache=True)
def _grow_table(keys, values):
    """The table of bins with twice as many slots, the keys placed anew."""
    capacity = keys.shape[0] * 2
    new_keys = np.full(capacity, EMPTY_SLOT, dtype=np.int64)
    new_values = np.zeros((capacity, values.shape[1]))
    for slot in range(keys.shape[0]):
        if keys[slot] != EMPTY_SLOT:
            target = _hash_slot(new_keys, keys[slot])
            new_keys[target] = keys[slot]
            new_values[target] = values[slot]
    return new_keys, new_values


@njit(cache=True, nogil=True, inline="always")
def _subsegment_point(start, direction, length, start_ns, end_ns, i, k, pieces):
    r"""Centre and time of piece ``k`` of the ``pieces`` of element ``i`` (step 1).

    Returns
    -------
    tuple of float
        :math:`p_x, p_y, p_z` (m) and :math:`t` (ns).
    """
    fraction = (k + 0.5) / pieces
    px = start[i, 0] + fraction * length[i] * direction[i, 0]
    py = start[i, 1] + fraction * length[i] * direction[i, 1]
    pz = start[i, 2] + fraction * length[i] * direction[i, 2]
    t = start_ns[i] + fraction * (end_ns[i] - start_ns[i])
    return px, py, pz, t


@njit(cache=True, nogil=True, inline="always")
def _cell_number(px, py, pz, cell_m, origin_m, dims):
    """Number of the cubic cell of a point; points outside the grid go to its border cells."""
    cx = min(max(int(math.floor((px - origin_m[0]) / cell_m)), 0), dims[0] - 1)
    cy = min(max(int(math.floor((py - origin_m[1]) / cell_m)), 0), dims[1] - 1)
    cz = min(max(int(math.floor((pz - origin_m[2]) / cell_m)), 0), dims[2] - 1)
    return (cx * dims[1] + cy) * dims[2] + cz


@njit(cache=True, nogil=True, inline="always")
def _pieces_of(length, a_step):
    r"""Number of sub-segments :math:`n_a = \max(1, \lceil \ell/\Delta a\rceil)` of an element."""
    return max(1, int(math.ceil(length / a_step)))


@njit(cache=True, nogil=True, inline="always")
def normal_plane(ux: float, uy: float, uz: float) -> tuple:
    r"""Two unit vectors normal to :math:`\hat u` and to each other.

    .. math::
        \hat e_1 = \frac{\hat u\times\hat h}{|\hat u\times\hat h|}, \qquad \hat e_2 = \hat u\times\hat e_1,

    :math:`\hat h = \hat z`, or :math:`\hat x` when :math:`|u_z| \ge`
    :data:`lighthit.sources.PARALLEL_COSINE`, so that the cross product is
    well conditioned.

    Parameters
    ----------
    ux, uy, uz : float
        Unit vector :math:`\hat u`.

    Returns
    -------
    tuple of float
        :math:`e_{1x}, e_{1y}, e_{1z}, e_{2x}, e_{2y}, e_{2z}`.

    Example
    -------
    >>> normal_plane(ux=1.0, uy=0.0, uz=0.0)
    (0.0, -1.0, 0.0, 0.0, 0.0, -1.0)
    """
    if abs(uz) < PARALLEL_COSINE:
        hx, hy, hz = 0.0, 0.0, 1.0
    else:
        hx, hy, hz = 1.0, 0.0, 0.0
    e1x = uy * hz - uz * hy
    e1y = uz * hx - ux * hz
    e1z = ux * hy - uy * hx
    norm = math.sqrt(e1x * e1x + e1y * e1y + e1z * e1z)
    e1x /= norm
    e1y /= norm
    e1z /= norm
    e2x = uy * e1z - uz * e1y
    e2y = uz * e1x - ux * e1z
    e2z = ux * e1y - uy * e1x
    return e1x, e1y, e1z, e2x, e2y, e2z


# ---------------------------------------------------------------------------
# 1. Sub-segments
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def subsegment_cells(start: np.ndarray, direction: np.ndarray, length: np.ndarray,
                     start_ns: np.ndarray, end_ns: np.ndarray, cell_m: float, a_step: float,
                     origin_m: np.ndarray, dims: np.ndarray) -> SubsegmentCells:
    r"""Cell, element and index of every sub-segment of every element (step 1).

    Parameters
    ----------
    start, direction : (N, 3) arrays
        Start (m) and unit direction of the elements.
    length : (N,) array
        Length of the elements, m.
    start_ns, end_ns : (N,) arrays
        Times at the start and the end, ns.
    cell_m : float
        Cell size :math:`\Delta`, m.
    a_step : float
        Longest sub-segment :math:`\Delta a`, m.
    origin_m : (3,) array
        Lower corner of the cell grid, m.
    dims : (3,) int64 array
        Cells along x, y, z.

    Returns
    -------
    SubsegmentCells
        One row per sub-segment, in the order (element, piece).

    Example
    -------
    >>> cells = subsegment_cells(start=np.zeros((1, 3)), direction=np.array([[0.0, 0.0, 1.0]]),
    ...     length=np.array([1.0]), start_ns=np.zeros(1), end_ns=np.ones(1), cell_m=0.5, a_step=0.25,
    ...     origin_m=np.zeros(3), dims=np.array([1, 1, 4]))
    >>> cells.cell.tolist(), cells.sub.tolist()
    ([0, 0, 1, 1], [0, 1, 2, 3])
    """
    count = 0
    for i in range(length.shape[0]):
        count += _pieces_of(length[i], a_step)
    cells = np.empty(count, dtype=np.int64)
    element = np.empty(count, dtype=np.int64)
    sub = np.empty(count, dtype=np.int64)
    row = 0
    for i in range(length.shape[0]):
        pieces = _pieces_of(length[i], a_step)
        for k in range(pieces):
            px, py, pz, _ = _subsegment_point(start, direction, length, start_ns,
                                             end_ns, i, k, pieces)
            cells[row] = _cell_number(px, py, pz, cell_m, origin_m, dims)
            element[row] = i
            sub[row] = k
            row += 1
    return SubsegmentCells(cells, element, sub)


# ---------------------------------------------------------------------------
# 2-3. Ring nodes into bins
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def _add_second_moments(moments, first, weight, x, y, z, variance, ax, ay, az):
    r"""Add :math:`w(\mathbf v\mathbf v^T + \sigma^2\hat a\hat a^T)` as ``xx yy zz xy xz yz`` (step 3).

    A segment of the length :math:`L` along :math:`\hat a` has the variance :math:`\sigma^2 = L^2/12`.

    Example
    -------
    >>> moments = np.zeros(6)
    >>> _add_second_moments(moments, 0, weight=2.0, x=1.0, y=3.0, z=0.0, variance=0.5, ax=0.0, ay=0.0, az=1.0)
    >>> moments.tolist()
    [2.0, 18.0, 1.0, 6.0, 0.0, 0.0]
    """
    moments[first] += weight * (x * x + variance * ax * ax)
    moments[first + 1] += weight * (y * y + variance * ay * ay)
    moments[first + 2] += weight * (z * z + variance * az * az)
    moments[first + 3] += weight * (x * y + variance * ax * ay)
    moments[first + 4] += weight * (x * z + variance * ax * az)
    moments[first + 5] += weight * (y * z + variance * ay * az)


@njit(cache=True, nogil=True)
def _occupied_bins(keys, values, used):
    """The ``used`` occupied slots of the table of bins, in its order."""
    moments = np.empty((used, N_PENCIL_MOMENTS))
    bin_keys = np.empty(used, dtype=np.int64)
    row = 0
    for slot in range(keys.shape[0]):
        if keys[slot] != EMPTY_SLOT:
            moments[row] = values[slot]
            bin_keys[row] = keys[slot]
            row += 1
    return BinMoments(bin_keys, moments)


# prompt_pencils.compress (steps 1-4, this kernel among them) takes 4.8-5.0 ms for the 478 pieces of
# notebooks/order1.ipynb (one thread, 2026-12-12, loaded machine):
# NUMBA_NUM_THREADS=1 python scripts/time_order1.py
@njit(cache=True, nogil=True)
def compress_subsegments(start: np.ndarray, direction: np.ndarray, length: np.ndarray,
                         coefficient0: np.ndarray, coefficient2: np.ndarray, cone_cosine: np.ndarray,
                         start_ns: np.ndarray, end_ns: np.ndarray, cell_m: float, face_pixels: int,
                         ring_nodes: int, a_step: float, origin_m: np.ndarray, dims: np.ndarray,
                         element: np.ndarray, sub: np.ndarray, capacity: int) -> BinMoments:
    r"""Sum the ring nodes of the listed sub-segments into bins of cell and direction pixel (steps 2-3).

    Parameters
    ----------
    start, direction, length, start_ns, end_ns
        The elements, as in :func:`subsegment_cells`.
    coefficient0, coefficient2 : (N,) arrays
        :math:`c_0` and :math:`c_2` of the elements, photons.
    cone_cosine : (N,) array
        :math:`\cos\theta_c` of the elements.
    cell_m, a_step, origin_m, dims
        The cell grid and the longest sub-segment, as in
        :func:`subsegment_cells`.
    face_pixels : int
        Pixels :math:`F` along a cube face.
    ring_nodes : int
        Azimuths :math:`N` per ring.
    element, sub : (S,) int64 arrays
        The sub-segments to sum, from :func:`subsegment_cells`; a bin sums
        its nodes in this order.
    capacity : int
        Initial number of slots of the hash table of bins, a power of two;
        the table doubles when half full.

    Returns
    -------
    BinMoments
        Keys and moments of the occupied bins, in the order of the table.

    Example
    -------
    One element of 1 m along z, :math:`\cos\theta_c = 0.74`, 8 azimuths:
    the bins hold all the light.

    >>> one = np.zeros(1)
    >>> bins = compress_subsegments(start=np.zeros((1, 3)), direction=np.array([[0.0, 0.0, 1.0]]),
    ...     length=np.ones(1), coefficient0=np.ones(1), coefficient2=one, cone_cosine=np.array([0.74]),
    ...     start_ns=one, end_ns=np.ones(1), cell_m=0.5, face_pixels=4, ring_nodes=8, a_step=0.25,
    ...     origin_m=np.full(3, -1.0), dims=np.array([4, 4, 6]), element=np.zeros(4, np.int64),
    ...     sub=np.arange(4), capacity=64)
    >>> float(round(bins.moments[:, 0].sum(), 12))
    1.0
    """
    keys = np.full(capacity, EMPTY_SLOT, dtype=np.int64)
    values = np.zeros((capacity, N_PENCIL_MOMENTS))
    used = 0
    pixels = 6 * face_pixels * face_pixels
    step_cos = math.cos(TWO_PI / ring_nodes)
    step_sin = math.sin(TWO_PI / ring_nodes)
    for row in range(element.shape[0]):
        i = element[row]
        k = sub[row]
        ux = direction[i, 0]
        uy = direction[i, 1]
        uz = direction[i, 2]

        e1x, e1y, e1z, e2x, e2y, e2z = normal_plane(ux, uy, uz)

        # 2. weights of a node and the variances of its arc and its piece
        cos_c = cone_cosine[i]
        sin_c = math.sqrt(max(1.0 - cos_c * cos_c, 0.0))
        pieces = _pieces_of(length[i], a_step)
        share = 1.0 / (pieces * ring_nodes)
        arc_variance = (TWO_PI * sin_c / ring_nodes) ** 2 / 12.0
        piece_variance = (length[i] / pieces) ** 2 / 12.0
        w0 = coefficient0[i] * share
        w2 = coefficient2[i] * share
        phase = ((i * GOLDEN_FRACTION) % 1.0) * TWO_PI / ring_nodes
        px, py, pz, t = _subsegment_point(start, direction, length, start_ns, end_ns,
                                         i, k, pieces)
        cell = _cell_number(px, py, pz, cell_m, origin_m, dims)

        # the azimuth turns by 2 pi / N from node to node
        cos_phi = math.cos(phase)
        sin_phi = math.sin(phase)
        for q in range(ring_nodes):
            if q > 0:
                cos_phi, sin_phi = (cos_phi * step_cos - sin_phi * step_sin,
                                    sin_phi * step_cos + cos_phi * step_sin)
            sx = cos_c * ux + sin_c * (cos_phi * e1x + sin_phi * e2x)
            sy = cos_c * uy + sin_c * (cos_phi * e1y + sin_phi * e2y)
            sz = cos_c * uz + sin_c * (cos_phi * e1z + sin_phi * e2z)

            # 3. the bin of (cell, pixel)
            key = cell * pixels + cube_sphere_pixel(sx, sy, sz, face_pixels)
            if 2 * (used + 1) > keys.shape[0]:
                keys, values = _grow_table(keys, values)
            slot = _hash_slot(keys, key)
            if keys[slot] == EMPTY_SLOT:
                keys[slot] = key
                used += 1
            moments = values[slot]
            moments[0] += w0
            moments[1] += w2
            moments[2] += w0 * px
            moments[3] += w0 * py
            moments[4] += w0 * pz
            moments[5] += w0 * t
            moments[6] += w0 * sx
            moments[7] += w0 * sy
            moments[8] += w0 * sz
            # the node stands for an arc along the tangent of the ring, the piece for a segment along u
            _add_second_moments(moments, DIRECTION_MOMENTS, weight=w0, x=sx, y=sy, z=sz, variance=arc_variance,
                                ax=-sin_phi * e1x + cos_phi * e2x, ay=-sin_phi * e1y + cos_phi * e2y,
                                az=-sin_phi * e1z + cos_phi * e2z)
            _add_second_moments(moments, POSITION_MOMENTS, weight=w0, x=px, y=py, z=pz, variance=piece_variance,
                                ax=ux, ay=uy, az=uz)
    return _occupied_bins(keys, values, used)


# ---------------------------------------------------------------------------
# 4. Pencils
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True)
def finish_pencils(keys: np.ndarray, rows: np.ndarray, order: np.ndarray) -> Pencils:
    r"""Pencils from the moment tables of one or several ranges of sub-segments (step 4).

    The rows of equal key are summed in the order ``order`` (the rows sorted
    by key). A bin without positive :math:`\sum w_0` gives no pencil. With
    :math:`W = \sum w_0` and the means :math:`\langle\cdot\rangle` weighted
    by :math:`w_0`:

    * position :math:`\langle\mathbf p\rangle`, time :math:`\langle t\rangle`;
    * direction :math:`\hat d = \mathbf R/|\mathbf R|`,
      :math:`\mathbf R = \langle\hat s\rangle`;
    * the covariance :math:`C = \langle\hat s\hat s^T\rangle - \mathbf R\mathbf R^T`
      in the basis :math:`(\hat e_1, \hat e_2)` normal to :math:`\hat d`,
      :math:`C_{ab} = \hat e_a^T C \hat e_b`, diagonalised in closed form:

      .. math::
          \sigma^2_{major,minor} = \frac{C_{11} + C_{22}}{2} \pm
          \sqrt{\frac{(C_{11} - C_{22})^2}{4} + C_{12}^2}, \qquad
          \psi = \tfrac12\operatorname{atan2}(2C_{12},\ C_{11} - C_{22}),

      the major axis :math:`\cos\psi\,\hat e_1 + \sin\psi\,\hat e_2`;
    * the position covariance
      :math:`\langle\mathbf p\mathbf p^T\rangle - \langle\mathbf p\rangle\langle\mathbf p\rangle^T`
      (diagonal clipped at 0) on the two axes (:func:`pencil_shape`).

    Parameters
    ----------
    keys : (B,) int64 array
        Bin keys of the rows.
    rows : (B, N_PENCIL_MOMENTS) array
        Moments of the rows (:func:`compress_subsegments`).
    order : (B,) int64 array
        The rows sorted by key.

    Returns
    -------
    Pencils

    Example
    -------
    Two rows of one bin, two nodes along x and y at the origin:

    >>> rows = np.zeros((2, N_PENCIL_MOMENTS))
    >>> rows[:, 0] = 1.0
    >>> rows[0, 6] = rows[0, 9] = rows[1, 7] = rows[1, 10] = 1.0
    >>> pencils = finish_pencils(np.zeros(2, np.int64), rows, np.arange(2))
    >>> pencils.direction.round(6).tolist(), float(pencils.w0[0])
    ([[0.707107, 0.707107, 0.0]], 2.0)
    """
    rows_count = keys.shape[0]

    # sum the rows of every key in the given order
    count = 0
    for i in range(rows_count):
        if i == 0 or keys[order[i]] != keys[order[i - 1]]:
            count += 1
    sums = np.zeros((count, rows.shape[1]))
    bin_index = -1
    for i in range(rows_count):
        if i == 0 or keys[order[i]] != keys[order[i - 1]]:
            bin_index += 1
        row = rows[order[i]]
        for column in range(rows.shape[1]):
            sums[bin_index, column] += row[column]

    return _pencils_from_sums(sums)


@njit(cache=True)
def _pencils_from_sums(sums):
    """Normalize the moments of each lit row as in finish_pencils.

    Positions are in m, times in ns and the angular variances in radians squared.

    >>> len(_pencils_from_sums(np.zeros((1, N_PENCIL_MOMENTS))).w0)
    0
    """
    count = len(sums)
    # bins with light
    keep = 0
    for p in range(count):
        if sums[p, 0] > 0.0:
            keep += 1
    position = np.empty((keep, 3))
    direction = np.empty((keep, 3))
    w0 = np.empty(keep)
    w2 = np.empty(keep)
    time = np.empty(keep)
    major = np.empty((keep, 3))
    var_major = np.empty(keep)
    var_minor = np.empty(keep)
    position_covariance = np.empty((keep, 6))
    pencil = 0
    for p in range(count):
        row = sums[p]
        w = row[0]
        if w <= 0.0:
            continue

        # mean point, time and light
        mx = row[2] / w
        my = row[3] / w
        mz = row[4] / w
        position[pencil, 0] = mx
        position[pencil, 1] = my
        position[pencil, 2] = mz
        time[pencil] = row[5] / w
        w0[pencil] = w
        w2[pencil] = row[1]

        # direction of the resultant R
        rx = row[6] / w
        ry = row[7] / w
        rz = row[8] / w
        norm = math.sqrt(rx * rx + ry * ry + rz * rz)
        dx = rx / norm
        dy = ry / norm
        dz = rz / norm
        direction[pencil, 0] = dx
        direction[pencil, 1] = dy
        direction[pencil, 2] = dz

        # direction covariance about R
        cxx = row[9] / w - rx * rx
        cyy = row[10] / w - ry * ry
        czz = row[11] / w - rz * rz
        cxy = row[12] / w - rx * ry
        cxz = row[13] / w - rx * rz
        cyz = row[14] / w - ry * rz

        # the normal plane of d
        e1x, e1y, e1z, e2x, e2y, e2z = normal_plane(dx, dy, dz)

        # C in the plane, C_ab = e_a^T C e_b, and its eigen-axes
        c11 = (e1x * (cxx * e1x + cxy * e1y + cxz * e1z)
               + e1y * (cxy * e1x + cyy * e1y + cyz * e1z)
               + e1z * (cxz * e1x + cyz * e1y + czz * e1z))
        c22 = (e2x * (cxx * e2x + cxy * e2y + cxz * e2z)
               + e2y * (cxy * e2x + cyy * e2y + cyz * e2z)
               + e2z * (cxz * e2x + cyz * e2y + czz * e2z))
        c12 = (e1x * (cxx * e2x + cxy * e2y + cxz * e2z)
               + e1y * (cxy * e2x + cyy * e2y + cyz * e2z)
               + e1z * (cxz * e2x + cyz * e2y + czz * e2z))
        half = 0.5 * (c11 + c22)
        half_split = math.sqrt(max(0.25 * (c11 - c22) ** 2 + c12 * c12, 0.0))
        var_major[pencil] = max(half + half_split, 0.0)
        var_minor[pencil] = max(half - half_split, 0.0)
        psi = 0.5 * math.atan2(2.0 * c12, c11 - c22)
        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)
        major[pencil, 0] = cos_psi * e1x + sin_psi * e2x
        major[pencil, 1] = cos_psi * e1y + sin_psi * e2y
        major[pencil, 2] = cos_psi * e1z + sin_psi * e2z

        # position covariance
        position_covariance[pencil, 0] = max(row[15] / w - mx * mx, 0.0)
        position_covariance[pencil, 1] = max(row[16] / w - my * my, 0.0)
        position_covariance[pencil, 2] = max(row[17] / w - mz * mz, 0.0)
        position_covariance[pencil, 3] = row[18] / w - mx * my
        position_covariance[pencil, 4] = row[19] / w - mx * mz
        position_covariance[pencil, 5] = row[20] / w - my * mz
        pencil += 1
    shape = pencil_shape(direction, major, position_covariance)
    return Pencils(position, direction, w0, w2, time, major, var_major, var_minor, shape)


@njit(cache=True, nogil=True)
def hierarchy_keys(keys, face, ratio):
    """Number a pixel by its parent followed by its position in the parent.

    The integer key is parent times ratio squared plus the local row times
    ratio plus the local column. Both pixel counts are dimensionless.

    >>> hierarchy_keys(np.array([0, 1, 4, 5, 2]), 4, 2).tolist()
    [0, 1, 2, 3, 4]
    """
    result = np.empty_like(keys)
    for i in range(len(keys)):
        row, column = divmod(keys[i], face)
        parent = (row // ratio) * (face // ratio) + column // ratio
        result[i] = (parent * ratio + row % ratio) * ratio + column % ratio
    return result


@njit(cache=True, nogil=True)
def hierarchy_pencils(keys, moments, order, ratio, tiny_light, tolerance):
    """Sum child moments into parents in pixel order and emit both in preorder.

    Keys from hierarchy_keys and their sort order are dimensionless. The
    time variance of a parent in ns squared is sum(w (t - mean)**2) divided
    by its weight, floored at tiny_light in photon nm. The relative
    tolerance checks conservation of emission. Returns a PixelTree.

    >>> rows = np.zeros((2, N_PENCIL_MOMENTS))
    >>> rows[:, 0] = rows[:, 8] = 1.
    >>> rows[:, 5] = [1., 3.]
    >>> tree = hierarchy_pencils(np.arange(2), rows, np.arange(2), 2, 1e-300, 1e-10)
    >>> tree.pencils.w0.tolist(), tree.parent_rows.tolist(), tree.parent_time_var.tolist()
    ([2.0, 1.0, 1.0], [0, 3], [1.0])
    """
    size = ratio * ratio
    count = 0
    parent_count = 0
    previous = -1
    for i in order:
        if moments[i, 0] > 0.:
            parent = keys[i] // size
            count += 1 + int(parent != previous)
            parent_count += int(parent != previous)
            previous = parent
    sums = np.zeros((count, N_PENCIL_MOMENTS))
    parent_rows = np.empty(parent_count + 1, np.int64)
    parent_rows[parent_count] = count
    variance = np.zeros(parent_count)
    previous = -1
    row = 0
    first = 0
    parent_count = 0
    for i in order:
        if moments[i, 0] <= 0.:
            continue
        parent = keys[i] // size
        if parent != previous:
            previous = parent
            first = row
            parent_rows[parent_count] = row
            parent_count += 1
            row += 1
        for m in range(N_PENCIL_MOMENTS):
            sums[first, m] += moments[i, m]
            sums[row, m] = moments[i, m]
        row += 1
    pencils = _pencils_from_sums(sums)
    for k in range(parent_count):
        first = parent_rows[k]
        total = 0.
        for child in range(first + 1, parent_rows[k + 1]):
            total += pencils.w0[child]
            offset = pencils.time[child] - pencils.time[first]
            variance[k] += pencils.w0[child] * (offset * offset)
        if abs(total - pencils.w0[first]) > tolerance * pencils.w0[first]:
            raise ValueError("coarse angular hierarchy does not conserve emission")
        variance[k] /= max(pencils.w0[first], tiny_light)
    return PixelTree(pencils, parent_rows, variance)


# ---------------------------------------------------------------------------
# 5. Shape of a pencil
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def minor_axis(dx: float, dy: float, dz: float, ax: float, ay: float, az: float) -> tuple:
    r"""Minor axis :math:`\hat b = \hat d\times\hat a` of a pencil (step 5).

    Computed where it is needed: kept for every pencil it would take 24 bytes.

    Parameters
    ----------
    dx, dy, dz : float
        Direction :math:`\hat d`.
    ax, ay, az : float
        Major axis :math:`\hat a`.

    Returns
    -------
    tuple of float

    Example
    -------
    >>> minor_axis(dx=0.0, dy=0.0, dz=1.0, ax=1.0, ay=0.0, az=0.0)
    (0.0, 1.0, 0.0)
    """
    return dy * az - dz * ay, dz * ax - dx * az, dx * ay - dy * ax


@njit(cache=True, nogil=True)
def pencil_shape(direction: np.ndarray, major: np.ndarray, position_covariance: np.ndarray) -> np.ndarray:
    r"""The position covariance on the two axes of every pencil (step 5).

    With the major axis :math:`\hat a`, the minor axis
    :math:`\hat b = \hat d\times\hat a` (:func:`minor_axis`) and the
    position covariance :math:`\Sigma`, the columns are

    ``0``: :math:`\hat a^T\Sigma\hat a`; ``1``: :math:`\hat b^T\Sigma\hat b`;
    ``2``: :math:`\hat a^T\Sigma\hat b`; ``3``: :math:`\operatorname{tr}\Sigma`.

    An OM at the distance :math:`r` sees the position spread as the angular
    variances :math:`\hat a^T\Sigma\hat a/r^2`, ... (see
    :func:`lighthit._receiver_first_groups.pencil_groups`).

    Parameters
    ----------
    direction, major : (P, 3) arrays
        :math:`\hat d` and :math:`\hat a`.
    position_covariance : (P, 6) array
        :math:`\Sigma` as ``xx yy zz xy xz yz``, m^2.

    Returns
    -------
    (P, 4) array

    Example
    -------
    >>> shape = pencil_shape(direction=np.array([[0.0, 0.0, 1.0]]), major=np.array([[1.0, 0.0, 0.0]]),
    ...     position_covariance=np.array([[4.0, 1.0, 9.0, 0.0, 0.0, 0.0]]))
    >>> shape[0].tolist()
    [4.0, 1.0, 0.0, 14.0]
    """
    projected = np.empty((direction.shape[0], 4))
    for p in range(direction.shape[0]):
        ax, ay, az = major[p]
        dx, dy, dz = direction[p]
        bx, by, bz = minor_axis(dx, dy, dz, ax, ay, az)
        cov = position_covariance[p]
        projected[p, 0] = (ax * (cov[0] * ax + cov[3] * ay + cov[4] * az)
                           + ay * (cov[3] * ax + cov[1] * ay + cov[5] * az)
                           + az * (cov[4] * ax + cov[5] * ay + cov[2] * az))
        projected[p, 1] = (bx * (cov[0] * bx + cov[3] * by + cov[4] * bz)
                           + by * (cov[3] * bx + cov[1] * by + cov[5] * bz)
                           + bz * (cov[4] * bx + cov[5] * by + cov[2] * bz))
        projected[p, 2] = (ax * (cov[0] * bx + cov[3] * by + cov[4] * bz)
                           + ay * (cov[3] * bx + cov[1] * by + cov[5] * bz)
                           + az * (cov[4] * bx + cov[5] * by + cov[2] * bz))
        projected[p, 3] = cov[0] + cov[1] + cov[2]
    return projected


# ---------------------------------------------------------------------------
# Choice of the OMs
# ---------------------------------------------------------------------------

@njit(cache=True, parallel=True)
def min_distance_to_segments(receivers: np.ndarray, start: np.ndarray, direction: np.ndarray,
                             length: np.ndarray) -> np.ndarray:
    r"""Distance from every OM to the nearest point of any element.

    For an element from :math:`\mathbf x_0` along :math:`\hat u` of length
    :math:`\ell`, the nearest point to :math:`\mathbf o` is
    :math:`\mathbf x_0 + a\hat u` with
    :math:`a = \min(\max((\mathbf o - \mathbf x_0)\cdot\hat u, 0), \ell)`.

    Parameters
    ----------
    receivers : (R, 3) array
        OM centres, m.
    start, direction : (N, 3) arrays
        Elements: start (m) and unit direction.
    length : (N,) array
        Lengths, m.

    Returns
    -------
    (R,) array
        Distances, m.

    Example
    -------
    >>> min_distance_to_segments(receivers=np.array([[3.0, 0.0, 0.5], [0.0, 0.0, 5.0]]),
    ...     start=np.zeros((1, 3)), direction=np.array([[0.0, 0.0, 1.0]]), length=np.ones(1)).tolist()
    [3.0, 4.0]
    """
    n_receivers = receivers.shape[0]
    out = np.empty(n_receivers)
    for d in prange(n_receivers):
        best = math.inf
        for i in range(start.shape[0]):
            ox = receivers[d, 0] - start[i, 0]
            oy = receivers[d, 1] - start[i, 1]
            oz = receivers[d, 2] - start[i, 2]
            along = ox * direction[i, 0] + oy * direction[i, 1] + oz * direction[i, 2]
            if along < 0.0:
                along = 0.0
            elif along > length[i]:
                along = length[i]
            dx = ox - along * direction[i, 0]
            dy = oy - along * direction[i, 1]
            dz = oz - along * direction[i, 2]
            value = dx * dx + dy * dy + dz * dz
            if value < best:
                best = value
        out[d] = math.sqrt(best)
    return out
