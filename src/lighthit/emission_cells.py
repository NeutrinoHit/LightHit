"""Emission cells: the steps of one shower merged into cells for orders 1 and >= 2.

The transport is linear in the source, so a cell's photons are the sum of its
steps' photons. A cell is (axial slice, transverse square, polar and azimuthal
bin of the step direction about the shower axis, 1/beta bin, emission-delay
bin) in the shower frame (photon-weighted centroid and principal axis). Each
cell keeps ``sum c0`` and ``sum c2`` exactly, hence the spectrum of its steps and
the effective ``1/beta^2 = -sum c2 / sum c0``; position, emission time, step
length and duration are photon-weighted means.

The levels go from fine to coarse: a cell of a level holding less than
``min_fraction`` of the shower's light passes its steps to the next level; the
last level keeps everything. The number of cells is then bounded by
``(levels - 1) / min_fraction`` plus the occupied cells of the coarsest level,
whatever the number of steps.

With ``stencil`` a cell whose steps have different directions becomes four
elements at ``m +- sqrt(2 lambda_k) e_k`` (``lambda_k``, ``e_k`` the principal
second moments of the step directions about the cell mean ``m`` in its tangent
plane), each with a quarter of the cell's light: the mean direction and the
direction covariance are kept. Elements with ``direction_kappa`` (Geant4 steps:
the spread inside them, :class:`lighthit.g4_source.StepSpread`) carry a von
Mises-Fisher distribution of their direction: the mean ``r' d`` and the second
moments ``(1 - 3 b) d d^T + b I``, ``b = r'/kappa``.

Families (:func:`cell_sums`, :func:`merge_sums`, the streamed muons of
:mod:`lighthit.streamed`): a family number per step is a last key column at
every level, so a cell never holds steps of two families; the elements of the
cells then carry their family as ``uid``. Family 0 everywhere is the shower
case and leaves the cells as they were.

Direct light (order 0) is not computed from cells: its value at one OM depends
on the step directions on the scale of the OM's angular size; the shower route
uses :mod:`lighthit.direct_ring` on the original steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from numba import njit

from .constants import C_VACUUM_M_PER_NS
from . import vmf


@dataclass(frozen=True)
class CellLevel:
    """One level of cells (sizes in m, degrees, 1/beta and ns)."""
    axial_m: float
    transverse_m: float
    angle_deg: float
    inverse_beta: float
    delay_ns: float


def _default_levels():
    return (CellLevel(0.25, 0.10, 2.0, 0.005, 0.1),
            CellLevel(0.50, 0.25, 5.0, 0.02, 0.5),
            CellLevel(1.00, 0.50, 10.0, 0.05, 2.0),
            CellLevel(2.00, 1.00, 20.0, 0.10, 10.0))


@dataclass(frozen=True)
class EmissionCells:
    """Cell levels, light fraction per cell, direction stencil and when cells are used.

    ``min_reduction``: the cells replace the steps only when they have at most
    ``1/min_reduction`` of the steps' elements (otherwise the steps are kept).
    """
    levels: tuple = field(default_factory=_default_levels)
    min_fraction: float = 1e-5
    stencil: bool = True
    min_reduction: float = 2.0

    def __post_init__(self):
        if not self.levels or not 0 < self.min_fraction < 1 or self.min_reduction < 1:
            raise ValueError("levels, 0 < min_fraction < 1 and min_reduction >= 1 required")
        for level in self.levels:
            if min(level.axial_m, level.transverse_m, level.angle_deg,
                   level.inverse_beta, level.delay_ns) <= 0:
                raise ValueError("cell sizes must be positive")


def _frame(elements):
    weight = elements.coefficient0
    centre = elements.centroid_m
    axis = np.asarray(elements.principal_axis, float)
    if np.dot(np.sum(weight[:, None] * elements.direction, axis=0), axis) < 0:
        axis = -axis
    u, v = _basis(axis)
    return centre, axis, u, v


def _basis(axis):
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u)


@dataclass(frozen=True)
class CellFrame:
    """Frame of the cell keys: centre, unit axis and the origin of the emission delay.

    :func:`merge` uses the frame of the steps (:meth:`of`). Steps that are not
    kept (:func:`cell_sums` from a step generator) need a frame fixed before
    the steps exist, for example the vertex and the direction of the primaries:
    the centre and the delay origin only shift the bin boundaries.
    """
    centre_m: tuple
    axis: tuple
    delay_origin_ns: float = 0.0

    def __post_init__(self):
        centre = np.asarray(self.centre_m, float)
        axis = np.asarray(self.axis, float)
        if centre.shape != (3,) or axis.shape != (3,) or not np.isfinite(centre).all() \
                or not np.isfinite(axis).all() or np.linalg.norm(axis) == 0 \
                or not np.isfinite(self.delay_origin_ns):
            raise ValueError("a finite centre, a nonzero axis and a finite delay origin required")
        object.__setattr__(self, "centre_m", tuple(float(x) for x in centre))
        object.__setattr__(self, "axis", tuple(float(x) for x in axis / np.linalg.norm(axis)))
        object.__setattr__(self, "delay_origin_ns", float(self.delay_origin_ns))

    @classmethod
    def of(cls, elements):
        """The frame :func:`merge` uses for ``elements``."""
        centre, axis, _, _ = _frame(elements)
        z = (elements.midpoints_m - centre) @ axis
        delay = 0.5 * (elements.start_ns + elements.end_ns) - z / C_VACUUM_M_PER_NS
        return cls(tuple(centre), tuple(axis), float(delay.min()))

    def vectors(self):
        """Centre, axis and the two transverse unit vectors."""
        axis = np.asarray(self.axis)
        u, v = _basis(axis)
        return np.asarray(self.centre_m), axis, u, v


def _keys(z, u, v, theta, phi, inverse_beta, delay, level):
    step = np.radians(level.angle_deg)
    polar = np.floor(theta / step).astype(np.int64)
    rings = np.maximum(1, np.round(2 * np.pi * np.sin((polar + 0.5) * step) / step)).astype(np.int64)
    azimuth = np.floor((phi + np.pi) / (2 * np.pi) * rings).astype(np.int64) % rings
    return np.stack([np.floor(z / level.axial_m).astype(np.int64),
                     np.floor(u / level.transverse_m + 0.5).astype(np.int64),
                     np.floor(v / level.transverse_m + 0.5).astype(np.int64),
                     polar, azimuth,
                     np.floor(inverse_beta / level.inverse_beta).astype(np.int64),
                     np.floor(delay / level.delay_ns).astype(np.int64)], axis=1)


def _cell_index(key):
    """Index of each row's distinct key, distinct keys in lexicographic order
    (the order of ``np.unique(key, axis=0)``)."""
    key = np.ascontiguousarray(key, np.int64)
    ids, first = _first_seen(key)
    distinct = key[first]
    order = np.lexsort(distinct.T[::-1])
    rank = np.empty(len(first), np.int64)
    rank[order] = np.arange(len(first))
    return rank[ids]


@njit(cache=True)
def _first_seen(key):
    """Hash-table ids of the rows of ``key`` in order of first appearance."""
    rows, columns = key.shape
    size = 1
    while size < 2 * rows + 2:
        size *= 2
    table = np.full(size, -1, np.int64)
    first = np.empty(rows, np.int64)
    ids = np.empty(rows, np.int64)
    used = 0
    for i in range(rows):
        code = np.uint64(0x9E3779B97F4A7C15)
        for c in range(columns):
            code = (code ^ np.uint64(key[i, c])) * np.uint64(0xBF58476D1CE4E5B9)
            code ^= code >> np.uint64(31)
        slot = np.int64(code & np.uint64(size - 1))
        while True:
            j = table[slot]
            if j < 0:
                table[slot] = used
                first[used] = i
                ids[i] = used
                used += 1
                break
            same = True
            row = first[j]
            for c in range(columns):
                if key[row, c] != key[i, c]:
                    same = False
                    break
            if same:
                ids[i] = j
                break
            slot = (slot + 1) & (size - 1)
    return ids, first[:used]


def _step_spread_moments(elements):
    """Mean resultant ``r'`` and transverse second moment ``b`` of the direction of every
    element (vMF of ``direction_kappa``; 1 and 0 for sharp elements). An element then
    contributes ``r' d`` to the mean direction and ``(1 - 3 b) d d^T + b I`` to the
    second moments."""
    kappa = getattr(elements, "direction_kappa", None)
    if kappa is None:
        n = len(elements)
        return np.ones(n), np.zeros(n)
    return vmf.moments(kappa)


def merge(elements, cells: EmissionCells | None = None):
    """``SpectralLightElements`` -> (merged elements, information dict)."""
    import lighthit as lh

    cells = cells or EmissionCells()
    e = elements
    weight = e.coefficient0
    mid = e.midpoints_m
    t_mid = 0.5 * (e.start_ns + e.end_ns)
    centre, axis, ua, va = _frame(e)
    rel = mid - centre
    z, u, v = rel @ axis, rel @ ua, rel @ va
    theta = np.arccos(np.clip(e.direction @ axis, -1, 1))
    phi = np.arctan2(e.direction @ va, e.direction @ ua)
    delay = t_mid - z / C_VACUUM_M_PER_NS
    delay = delay - delay.min()
    inverse_beta = 1.0 / e.beta
    w_min = float(cells.min_fraction) * float(weight.sum())

    group = np.full(len(weight), -1, np.int64)
    count = 0
    pending = np.arange(len(weight))
    per_level = []
    for index, level in enumerate(cells.levels):
        if not len(pending):
            per_level.append(0)
            continue
        key = _keys(z[pending], u[pending], v[pending], theta[pending], phi[pending],
                    inverse_beta[pending], delay[pending], level)
        inverse = _cell_index(key)
        light = np.bincount(inverse, weights=weight[pending])
        keep = (np.ones(len(light), bool) if index == len(cells.levels) - 1 else light >= w_min)
        accepted = keep[inverse]
        ids = np.cumsum(keep) - 1 + count
        group[pending[accepted]] = ids[inverse[accepted]]
        count += int(keep.sum())
        per_level.append(int(keep.sum()))
        pending = pending[~accepted]

    def total(values):
        if values.ndim == 1:
            return np.bincount(group, weights=values, minlength=count)
        return np.stack([np.bincount(group, weights=values[:, k], minlength=count)
                         for k in range(values.shape[1])], axis=1)

    W = total(weight)
    C2 = total(e.coefficient2)
    midpoint = total(weight[:, None] * mid) / W[:, None]
    resultant, transverse = _step_spread_moments(e)
    direction = total((weight * resultant)[:, None] * e.direction)
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    time = total(weight * t_mid) / W
    length = total(weight * e.length_m) / W
    duration = total(weight * (e.end_ns - e.start_ns)) / W
    beta = 1.0 / np.sqrt(-C2 / W)
    if cells.stencil:
        helper = np.where(np.abs(direction[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
        e1 = np.cross(direction, helper)
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(direction, e1)
        p1 = np.einsum("ij,ij->i", e.direction, e1[group])
        p2 = np.einsum("ij,ij->i", e.direction, e2[group])
        along = 1.0 - 3.0 * transverse
        s11, s22, s12 = (total(weight * (along * p1 * p1 + transverse)) / W,
                         total(weight * (along * p2 * p2 + transverse)) / W,
                         total(weight * along * p1 * p2) / W)
        half_trace, det = 0.5 * (s11 + s22), s11 * s22 - s12 ** 2
        disc = np.sqrt(np.maximum(half_trace ** 2 - det, 0.0))
        lam1, lam2 = half_trace + disc, np.maximum(half_trace - disc, 0.0)
        angle = 0.5 * np.arctan2(2 * s12, s11 - s22)
        a1 = np.cos(angle)[:, None] * e1 + np.sin(angle)[:, None] * e2
        a2 = -np.sin(angle)[:, None] * e1 + np.cos(angle)[:, None] * e2
        spread = lam1 > 1e-12
        single = ~spread
        parts = [direction[single]]
        for sign, vector, lam in ((1, a1, lam1), (-1, a1, lam1), (1, a2, lam2), (-1, a2, lam2)):
            d = direction[spread] + sign * np.sqrt(2 * lam[spread])[:, None] * vector[spread]
            parts.append(d / np.linalg.norm(d, axis=1)[:, None])
        take = np.concatenate([np.flatnonzero(single)] + [np.flatnonzero(spread)] * 4)
        share = np.concatenate([np.ones(single.sum())] + [np.full(spread.sum(), 0.25)] * 4)
        direction = np.concatenate(parts)
        midpoint, length, duration, time, beta = (midpoint[take], length[take], duration[take],
                                                  time[take], beta[take])
        W, C2 = W[take] * share, C2[take] * share
    size = len(W)
    merged = lh.SpectralLightElements(
        midpoint - 0.5 * length[:, None] * direction, direction, length, W, C2, beta,
        time - 0.5 * duration, time + 0.5 * duration,
        np.arange(size, dtype=np.int64), np.arange(size, dtype=np.int64),
        e.reference_phase_index, {**(e.provenance or {}), "emission_cells": cells.min_fraction},
        e.cone_model)
    info = dict(steps=len(e), cells=count, elements=size, per_level=per_level,
                min_fraction=float(cells.min_fraction), stencil=bool(cells.stencil))
    return merged, info


# ------------------------------------------------- cells from accumulated sums

#: Columns of :class:`CellSums`: the light ``c0`` and ``c2`` and the ``c0``-weighted
#: midpoint, direction, mid time, length, duration and direction products
#: ``xx yy zz xy xz yz``.
SUM_COLUMNS = ("c0", "c2", "x", "y", "z", "dx", "dy", "dz", "t", "length", "duration",
               "dxx", "dyy", "dzz", "dxy", "dxz", "dyz")


@dataclass(frozen=True)
class CellSums:
    """Sums of the steps of every finest-level cell (one row per cell).

    ``key`` are the cell keys of the finest level in ``frame`` (``_keys``)
    and the family of the cell's steps (last column; a key of seven columns
    is family 0), ``sums`` the columns :data:`SUM_COLUMNS`. A step generator
    can fill them step by step without keeping the steps (lighthit-g4);
    :func:`cell_sums` is the same from stored steps.
    """
    key: np.ndarray
    sums: np.ndarray
    frame: CellFrame
    level: CellLevel

    def __post_init__(self):
        key = np.ascontiguousarray(self.key, np.int64)
        sums = np.ascontiguousarray(self.sums, float)
        if key.ndim == 2 and key.shape[1] == 7:
            key = np.ascontiguousarray(np.column_stack((key, np.zeros(len(key), np.int64))))
        if key.ndim != 2 or key.shape[1] != 8 or sums.shape != (len(key), len(SUM_COLUMNS)):
            raise ValueError(f"key (n, 8) and sums (n, {len(SUM_COLUMNS)}) required")
        object.__setattr__(self, "key", key)
        object.__setattr__(self, "sums", sums)

    def __len__(self):
        return len(self.key)

    @property
    def family(self):
        """The family of every cell (0: none)."""
        return self.key[:, 7]


def _step_quantities(elements, frame):
    """Per step: (z, u, v, theta, phi, 1/beta, delay) in ``frame``."""
    centre, axis, ua, va = frame.vectors()
    mid = elements.midpoints_m
    rel = mid - centre
    z = rel @ axis
    theta = np.arccos(np.clip(elements.direction @ axis, -1, 1))
    phi = np.arctan2(elements.direction @ va, elements.direction @ ua)
    delay = 0.5 * (elements.start_ns + elements.end_ns) - z / C_VACUUM_M_PER_NS - frame.delay_origin_ns
    return z, rel @ ua, rel @ va, theta, phi, 1.0 / elements.beta, delay


def cell_sums(elements, frame: CellFrame | None = None, level: CellLevel | None = None,
              family=None):
    """:class:`CellSums` of stored ``SpectralLightElements`` (finest level by
    default); ``family`` per step (default 0)."""
    frame = frame or CellFrame.of(elements)
    level = level or _default_levels()[0]
    e = elements
    family = np.zeros(len(e), np.int64) if family is None else np.asarray(family, np.int64)
    if family.shape != (len(e),):
        raise ValueError("one family per step required")
    key = np.column_stack((_keys(*_step_quantities(e, frame), level), family))
    ids, first = _first_seen(np.ascontiguousarray(key, np.int64))
    w = e.coefficient0
    mid, d = e.midpoints_m, e.direction
    resultant, transverse = _step_spread_moments(e)
    wr, wa, wb = w * resultant, w * (1.0 - 3.0 * transverse), w * transverse
    columns = (w, e.coefficient2, w * mid[:, 0], w * mid[:, 1], w * mid[:, 2],
               wr * d[:, 0], wr * d[:, 1], wr * d[:, 2], w * 0.5 * (e.start_ns + e.end_ns),
               w * e.length_m, w * (e.end_ns - e.start_ns),
               wa * d[:, 0] * d[:, 0] + wb, wa * d[:, 1] * d[:, 1] + wb, wa * d[:, 2] * d[:, 2] + wb,
               wa * d[:, 0] * d[:, 1], wa * d[:, 0] * d[:, 2], wa * d[:, 1] * d[:, 2])
    sums = np.stack([np.bincount(ids, weights=c, minlength=len(first)) for c in columns], axis=1)
    return CellSums(key[first], sums, frame, level)


def merge_sums(sums: CellSums, cells: EmissionCells | None = None, *, reference_phase_index=1.35,
               provenance=None):
    """Cells of :class:`CellSums`: (``SpectralLightElements``, information dict).

    The levels of ``cells`` as in :func:`merge`, with the finest-level cells in
    place of the steps: a cell of the finest level (``sums.level``, which must be
    ``cells.levels[0]``) is kept when it holds at least ``min_fraction`` of the
    light; the others pass on whole, keyed at the next level by their light-
    weighted position, direction, emission delay and ``1/beta = sqrt(-c2/c0)``,
    and always by their family. With families (any nonzero) the elements carry
    the family of their cell as ``uid``, otherwise ``uid`` numbers the elements.
    """
    import lighthit as lh

    cells = cells or EmissionCells()
    if sums.level != cells.levels[0]:
        raise ValueError("the sums must be taken on the finest level of the cells")
    s = sums.sums
    W = s[:, 0]
    centre, axis, ua, va = sums.frame.vectors()
    mid = s[:, 2:5] / W[:, None]
    rel = mid - centre
    z, u, v = rel @ axis, rel @ ua, rel @ va
    mean_dir = s[:, 5:8] / np.linalg.norm(s[:, 5:8], axis=1)[:, None]
    theta = np.arccos(np.clip(mean_dir @ axis, -1, 1))
    phi = np.arctan2(mean_dir @ va, mean_dir @ ua)
    inverse_beta = np.sqrt(-s[:, 1] / W)
    delay = s[:, 8] / W - z / C_VACUUM_M_PER_NS - sums.frame.delay_origin_ns
    w_min = float(cells.min_fraction) * float(W.sum())

    group = np.full(len(W), -1, np.int64)
    count = 0
    pending = np.arange(len(W))
    per_level = []
    for index, level in enumerate(cells.levels):
        if not len(pending):
            per_level.append(0)
            continue
        key = sums.key[pending] if index == 0 else np.column_stack((_keys(
            z[pending], u[pending], v[pending], theta[pending], phi[pending],
            inverse_beta[pending], delay[pending], level), sums.family[pending]))
        inverse = _first_seen(np.ascontiguousarray(key, np.int64))[0]   # cells in order of appearance
        light = np.bincount(inverse, weights=W[pending])
        keep = (np.ones(len(light), bool) if index == len(cells.levels) - 1 else light >= w_min)
        accepted = keep[inverse]
        ids = np.cumsum(keep) - 1 + count
        group[pending[accepted]] = ids[inverse[accepted]]
        count += int(keep.sum())
        per_level.append(int(keep.sum()))
        pending = pending[~accepted]

    T = np.stack([np.bincount(group, weights=s[:, k], minlength=count)
                  for k in range(s.shape[1])], axis=1)
    family = np.zeros(count, np.int64)
    family[group] = sums.family
    W, C2 = T[:, 0], T[:, 1]
    midpoint = T[:, 2:5] / W[:, None]
    direction = T[:, 5:8] / np.linalg.norm(T[:, 5:8], axis=1)[:, None]
    time = T[:, 8] / W
    length = T[:, 9] / W
    duration = T[:, 10] / W
    beta = 1.0 / np.sqrt(-C2 / W)
    if cells.stencil:
        M = np.empty((count, 3, 3))
        M[:, 0, 0], M[:, 1, 1], M[:, 2, 2] = T[:, 11], T[:, 12], T[:, 13]
        M[:, 0, 1] = M[:, 1, 0] = T[:, 14]
        M[:, 0, 2] = M[:, 2, 0] = T[:, 15]
        M[:, 1, 2] = M[:, 2, 1] = T[:, 16]
        M /= W[:, None, None]
        helper = np.where(np.abs(direction[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
        e1 = np.cross(direction, helper)
        e1 /= np.linalg.norm(e1, axis=1)[:, None]
        e2 = np.cross(direction, e1)
        s11 = np.einsum("ni,nij,nj->n", e1, M, e1)
        s22 = np.einsum("ni,nij,nj->n", e2, M, e2)
        s12 = np.einsum("ni,nij,nj->n", e1, M, e2)
        half_trace, det = 0.5 * (s11 + s22), s11 * s22 - s12 ** 2
        disc = np.sqrt(np.maximum(half_trace ** 2 - det, 0.0))
        lam1, lam2 = half_trace + disc, np.maximum(half_trace - disc, 0.0)
        angle = 0.5 * np.arctan2(2 * s12, s11 - s22)
        a1 = np.cos(angle)[:, None] * e1 + np.sin(angle)[:, None] * e2
        a2 = -np.sin(angle)[:, None] * e1 + np.cos(angle)[:, None] * e2
        spread = lam1 > 1e-12
        single = ~spread
        parts = [direction[single]]
        for sign, vector, lam in ((1, a1, lam1), (-1, a1, lam1), (1, a2, lam2), (-1, a2, lam2)):
            d = direction[spread] + sign * np.sqrt(2 * lam[spread])[:, None] * vector[spread]
            parts.append(d / np.linalg.norm(d, axis=1)[:, None])
        take = np.concatenate([np.flatnonzero(single)] + [np.flatnonzero(spread)] * 4)
        share = np.concatenate([np.ones(single.sum())] + [np.full(spread.sum(), 0.25)] * 4)
        direction = np.concatenate(parts)
        midpoint, length, duration, time, beta = (midpoint[take], length[take], duration[take],
                                                  time[take], beta[take])
        W, C2 = W[take] * share, C2[take] * share
        family = family[take]
    size = len(W)
    merged = lh.SpectralLightElements(
        midpoint - 0.5 * length[:, None] * direction, direction, length, W, C2, beta,
        time - 0.5 * duration, time + 0.5 * duration,
        np.arange(size, dtype=np.int64),
        family if np.any(family != 0) else np.arange(size, dtype=np.int64),
        reference_phase_index, {**(provenance or {}), "emission_cells": cells.min_fraction},
        "spectral")
    info = dict(finest_cells=len(sums), cells=count, elements=size, per_level=per_level,
                min_fraction=float(cells.min_fraction), stencil=bool(cells.stencil),
                cascade="finest-level cells")
    return merged, info
