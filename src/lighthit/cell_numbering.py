r"""Numbering of cells by their integer keys.

Why
---
The emission cells (:mod:`lighthit.emission_cells`) are the distinct rows of
an integer key array of millions of rows. ``np.unique(key, axis=0)`` sorts
all rows; a hash table finds the distinct rows in one pass and only they are
sorted: 3.6 s against 14.6 s for the 4.2 million steps of e- 10 TeV (Mac, one
thread; experiments/ideas/emission-cells.toml, "how-to-run").

Notation
--------
==================  ===================  ==================================
symbol              name in the code     meaning
==================  ===================  ==================================
:math:`x_{ij}`      ``key[i, j]``        column :math:`j` of the key of row :math:`i`
:math:`h`           ``code``             64-bit hash of a row
:math:`h_0`         ``HASH_START``       start of the hash
:math:`M`           ``HASH_MULTIPLIER``  multiplier of the hash
==================  ===================  ==================================

Method
------
1. **Hash** (:func:`first_seen`). The columns of a row are mixed into one
   64-bit code from :math:`h = h_0`, column by column,
   :math:`h \leftarrow (h \oplus x_{ij})\, M`,
   :math:`h \leftarrow h \oplus (h \gg 31)` (arithmetic modulo
   :math:`2^{64}`). The low bits of :math:`h` give the slot in a table of at
   least twice the rows; a slot taken by another key moves the row to the
   next slot (open addressing), so equal keys meet in one slot and distinct
   keys never share a number.
2. **Numbers** (:func:`cell_index`, :func:`cell_order_of_appearance`). The
   distinct rows are numbered in the order of their first appearance, or in
   the lexicographic order of their keys (that of ``np.unique``).
"""
from __future__ import annotations

import numpy as np
from numba import njit

__all__ = ["HASH_START", "HASH_MULTIPLIER", "HASH_SHIFT", "first_seen", "cell_index",
           "cell_order_of_appearance"]


#: Mixing constants of the SplitMix64 generator of S. Vigna (the golden-ratio
#: increment and its first multiplier) for the hash of a key in :func:`first_seen`.
HASH_START = 0x9E3779B97F4A7C15
HASH_MULTIPLIER = 0xBF58476D1CE4E5B9
HASH_SHIFT = 31


@njit(cache=True)
def first_seen(key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number of the distinct row of every row of ``key``, in order of first appearance (step 1).

    A Numba kernel; its numpy reference is
    ``np.unique(key, axis=0, return_index=True, return_inverse=True)``
    renumbered by first index (``tests/test_cell_numbering.py``).

    Parameters
    ----------
    key : (N, C) int64 array, C-contiguous

    Returns
    -------
    ids : (N,) int64 array
        The number of the distinct key of every row.
    first : (D,) int64 array
        The first row of every distinct key.

    Example
    -------
    >>> ids, first = first_seen(np.array([[2, 0], [1, 5], [2, 0]]))
    >>> ids.tolist(), first.tolist()
    ([0, 1, 0], [0, 1])
    """
    rows, columns = key.shape
    size = 1
    while size < 2 * rows + 2:
        size *= 2
    table = np.full(size, -1, np.int64)
    first = np.empty(rows, np.int64)
    ids = np.empty(rows, np.int64)
    used = 0
    for i in range(rows):
        # hash of the row: code = (code ^ key) * M, code ^= code >> 31, column by column
        code = np.uint64(HASH_START)
        for j in range(columns):
            code = (code ^ np.uint64(key[i, j])) * np.uint64(HASH_MULTIPLIER)
            code ^= code >> np.uint64(HASH_SHIFT)
        slot = np.int64(code & np.uint64(size - 1))
        while True:
            known = table[slot]
            if known < 0:
                table[slot] = used
                first[used] = i
                ids[i] = used
                used += 1
                break
            same = True
            row = first[known]
            for j in range(columns):
                if key[row, j] != key[i, j]:
                    same = False
                    break
            if same:
                ids[i] = known
                break
            slot = (slot + 1) & (size - 1)
    return ids, first[:used]


def cell_index(key: np.ndarray) -> np.ndarray:
    """Number of the cell of every row of ``key``, cells in lexicographic order of their keys.

    The order is that of ``np.unique(key, axis=0)``; the hash of
    :func:`first_seen` finds the cells, and only the distinct keys are
    sorted (step 2). 3.6 s for the 4.2 million steps of e- 10 TeV against
    14.6 s with ``np.unique`` (Mac, one thread;
    experiments/ideas/emission-cells.toml, "how-to-run").

    Parameters
    ----------
    key : (N, C) int array

    Returns
    -------
    (N,) int64 array

    Example
    -------
    >>> cell_index(np.array([[2, 0], [1, 5], [2, 0]])).tolist()
    [1, 0, 1]
    """
    key = np.ascontiguousarray(key, np.int64)
    ids, first = first_seen(key)
    distinct = key[first]
    order = np.lexsort(distinct.T[::-1])
    rank = np.empty(len(first), np.int64)
    rank[order] = np.arange(len(first))
    return rank[ids]


def cell_order_of_appearance(key: np.ndarray) -> np.ndarray:
    """Number of the cell of every row of ``key``, cells in the order in which they first appear.

    Parameters
    ----------
    key : (N, C) int array

    Returns
    -------
    (N,) int64 array

    Example
    -------
    >>> cell_order_of_appearance(np.array([[2, 0], [1, 5], [2, 0]])).tolist()
    [0, 1, 0]
    """
    return first_seen(np.ascontiguousarray(key, np.int64))[0]
