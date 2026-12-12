r"""Pencils of one emission point and clock, found once for all OMs.

Why
---
The parent pixels of a shower (``docs/route-speed.md``) and the pencils of one
cell often share their emission point and clock exactly. The geometry of a
pencil seen from an OM (its distance, the direction to the OM, its clocks and
cells, :mod:`lighthit._receiver_first_groups`) depends only on these, so every
OM computes it once per shared point.

Notation
--------
=====================  ==============================  ============
symbol                 name in the code                unit
=====================  ==============================  ============
:math:`\mathbf p`      ``pencil_pos``, emission point  m
:math:`t`              ``pencil_t``, emission clock    ns
=====================  ==============================  ============

Method
------
1. **Hash** (:func:`mix_bits`): the 64 bits of the three coordinates and the
   clock are mixed one after another by the finaliser of splitmix64.
2. **Numbering** (:func:`exact_pencil_geometry_ids`): open addressing with
   linear probing in a table of at least twice the pencils; a slot holds the
   first pencil of its geometry, and a pencil joins it only if all four
   floats agree bit for bit.
3. **Marks** (:func:`share_pencil_geometry`): geometries of one pencil are
   dropped, the others numbered from 0.

``tests/test_first_geometry_cache.py`` checks the numbering against a dict of
the float bits.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit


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


@njit(cache=True, nogil=True, inline="always")
def mix_bits(value: np.uint64) -> np.uint64:
    """Mix 64 bits: the finaliser of splitmix64 (its multipliers and shifts).

    Parameters
    ----------
    value : uint64
        Bits to mix.

    Returns
    -------
    uint64

    Example
    -------
    >>> int(mix_bits(np.uint64(1)))
    6238072747940578789
    """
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
    count = pencil_pos.shape[0]
    pos_bits = pencil_pos.view(np.uint64)
    time_bits = pencil_t.view(np.uint64)
    capacity = 8
    while capacity < 2 * count:
        capacity *= 2
    slots = np.full(capacity, -1, dtype=np.int64)
    representatives = np.empty(count, dtype=np.int64)
    ids = np.empty(count, dtype=np.int64)
    used = 0
    mask = np.uint64(capacity - 1)
    for p in range(count):
        hashed = mix_bits(pos_bits[p, 0])
        hashed = mix_bits(hashed ^ pos_bits[p, 1])
        hashed = mix_bits(hashed ^ pos_bits[p, 2])
        hashed = mix_bits(hashed ^ time_bits[p])
        slot = np.int64(hashed & mask)
        while slots[slot] >= 0:
            first = representatives[slots[slot]]
            if (pos_bits[p, 0] == pos_bits[first, 0]
                    and pos_bits[p, 1] == pos_bits[first, 1]
                    and pos_bits[p, 2] == pos_bits[first, 2]
                    and time_bits[p] == time_bits[first]):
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
        Pencils of :func:`lighthit.prompt_pencils.compress`.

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
    geometries = exact_pencil_geometry_ids(pencils['position'], pencils['time'])
    repeated = np.bincount(geometries.ids, minlength=len(geometries.representatives)) > 1
    rows = np.full(len(geometries.representatives), -1, np.int64)
    rows[repeated] = np.arange(int(repeated.sum()))
    pencils['_first_entry_geometry_ids'] = rows[geometries.ids]
    pencils['_first_entry_geometry_representatives'] = geometries.representatives[repeated]
