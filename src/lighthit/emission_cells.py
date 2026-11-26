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
direction covariance are kept.

Direct light (order 0) is not computed from cells: its value at one OM depends
on the step directions on the scale of the OM's angular size; the shower route
uses :mod:`lighthit.direct_ring` on the original steps.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numba import njit

C_M_PER_NS = 0.299792458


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
    helper = np.array([1.0, 0, 0]) if abs(axis[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    return centre, axis, u, np.cross(axis, u)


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
    delay = t_mid - z / C_M_PER_NS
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
    direction = total(weight[:, None] * e.direction)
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
        s11, s22, s12 = (total(weight * p1 * p1) / W, total(weight * p2 * p2) / W,
                         total(weight * p1 * p2) / W)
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
