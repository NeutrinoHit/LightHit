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
   Many rows are cut into blocks of :data:`BLOCK_ROWS` that run on threads.
   The distinct rows of the blocks, in the order of the blocks, are then
   numbered once more: the first row of a key in this list is its first row
   in the whole array, so the numbers are those of one pass.
2. **Numbers** (:func:`cell_index`, :func:`cell_order_of_appearance`). The
   distinct rows are numbered in the order of their first appearance, or in
   the lexicographic order of their keys (that of ``np.unique``). For the
   sort, neighbouring columns are packed into as few 64-bit words as their
   ranges allow (:func:`packed_columns`), which keeps the order.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

__all__ = ["HASH_START", "HASH_MULTIPLIER", "HASH_SHIFT", "BLOCK_ROWS", "first_seen", "packed_columns", "cell_index",
           "cell_order_of_appearance"]


#: Mixing constants of the SplitMix64 generator of S. Vigna (the golden-ratio
#: increment and its first multiplier) for the hash of a key in :func:`first_seen`.
HASH_START = 0x9E3779B97F4A7C15
HASH_MULTIPLIER = 0xBF58476D1CE4E5B9
HASH_SHIFT = 31


#: Largest value of a signed 64-bit word of :func:`packed_columns`.
LARGEST_WORD = (1 << 63) - 1

#: Rows of one block of :func:`first_seen`: large against the start of a
#: thread, small enough for the table of a block to stay in the cache.
BLOCK_ROWS = 1 << 18


def first_seen(key: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Number of the distinct row of every row of ``key``, in order of first appearance (step 1).

    The numpy reference is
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
    from .prompt import thread_count
    if len(key) <= BLOCK_ROWS or thread_count() == 1:
        return _first_seen_in_block(key)
    # the distinct rows of every block
    starts = range(0, len(key), BLOCK_ROWS)
    with ThreadPoolExecutor(thread_count()) as pool:
        blocks = list(pool.map(lambda start: _first_seen_in_block(key[start:start + BLOCK_ROWS]), starts))
    # their distinct rows, in the order of the blocks
    row = np.concatenate([start + first for start, (_, first) in zip(starts, blocks)])
    number, first_of_list = _first_seen_in_block(key[row])
    ids = np.empty(len(key), np.int64)
    done = 0
    for start, (ids_of_block, first) in zip(starts, blocks):
        ids[start:start + len(ids_of_block)] = number[done:done + len(first)][ids_of_block]
        done += len(first)
    return ids, row[first_of_list]


@njit(cache=True, nogil=True)
def _first_seen_in_block(key):
    """Step 1 in one pass over the rows (:func:`first_seen`)."""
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


def packed_columns(key: np.ndarray) -> list[np.ndarray]:
    r"""The columns of ``key`` packed into few words of the same lexicographic order (step 2).

    Columns :math:`a, b` of ranges :math:`n_a, n_b` become
    :math:`(a - a_{min})\, n_b + (b - b_{min})` while the product of the
    ranges stays below :math:`2^{63}`.

    Parameters
    ----------
    key : (N, C) int64 array

    Returns
    -------
    list of (N,) int64 arrays
        The words, the leading one first.

    Example
    -------
    Ranges 3 and 5: one word :math:`5 (a - 1) + b`.

    >>> [word.tolist() for word in packed_columns(np.array([[2, 0], [1, 4], [3, 1]]))]
    [[5, 4, 11]]
    """
    if not len(key):
        return [key[:, 0]]
    low, high = key.min(axis=0), key.max(axis=0)
    words = []
    states = LARGEST_WORD + 1
    for column, first, last in zip(key.T, low.tolist(), high.tolist()):
        size = last - first + 1
        if size > LARGEST_WORD:
            # a range of 64 bits stays as it is
            words.append(column)
            states = LARGEST_WORD + 1
        elif states * size > LARGEST_WORD:
            words.append(column - first)
            states = size
        else:
            words[-1] = words[-1] * size + (column - first)
            states *= size
    return words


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
    order = np.lexsort(packed_columns(distinct)[::-1])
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
