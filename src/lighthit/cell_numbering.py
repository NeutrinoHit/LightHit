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
2. **Numbers** (:func:`cell_index`). The distinct rows are numbered in the
   lexicographic order of their keys (that of ``np.unique``). For the
   sort, neighbouring columns are packed into as few 64-bit words as their
   ranges allow (:func:`packed_columns`), which keeps the order.
3. **Keys that are not stored** (:func:`order_of_appearance`). The keys of
   tens of millions of rows take gigabytes. They are computed block by
   block on threads, each block is numbered on its own, and one table takes
   the distinct keys of the blocks in their order (:func:`_add_keys`). Only
   the distinct keys and a few blocks are in memory at a time; the numbers
   are those of the order of first appearance in one pass.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import NamedTuple

import numpy as np
from ._jit import njit
from ._memory import map_in_order

__all__ = ["HASH_START", "HASH_MULTIPLIER", "HASH_SHIFT", "BLOCK_ROWS", "first_seen", "packed_columns", "cell_index",
           "order_of_appearance"]


#: Mixing constants of the SplitMix64 generator of S. Vigna (the golden-ratio
#: increment and its first multiplier) for the hash of a key in :func:`first_seen`.
HASH_START = 0x9E3779B97F4A7C15
HASH_MULTIPLIER = 0xBF58476D1CE4E5B9
HASH_SHIFT = 31


#: Largest value of a signed 64-bit word of :func:`packed_columns`.
LARGEST_WORD = (1 << 63) - 1

#: Rows of one block of :func:`first_seen` and :func:`order_of_appearance`: large against the start of a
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
    rows = len(key)
    size = 1
    while size < 2 * rows + 2:
        size *= 2
    table = np.full(size, -1, np.int64)
    first = np.empty(rows, np.int64)
    ids = np.empty(rows, np.int64)
    used = 0
    for i in range(rows):
        slot = np.int64(_hash_of(key[i]) & np.uint64(size - 1))
        while True:
            known = table[slot]
            if known < 0:
                table[slot] = used
                first[used] = i
                ids[i] = used
                used += 1
                break
            if _same_key(key[first[known]], key[i]):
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


class KeyTable(NamedTuple):
    """The distinct keys met so far, in the order of their first appearance (:func:`_add_keys`).

    Attributes
    ----------
    slots : (S,) int64 array
        Number of the key in every slot, -1 for an empty one; ``S`` a power of two.
    keys : (S / 2, C) int64 array
        The keys; only the rows in use are written.
    """
    slots: np.ndarray
    keys: np.ndarray


def order_of_appearance(keys_of_rows: Callable[[slice], np.ndarray], count: int) -> np.ndarray:
    """Number of the cell of each of ``count`` rows, cells in the order in which they first appear (step 3).

    Parameters
    ----------
    keys_of_rows : callable
        ``keys_of_rows(rows)`` gives the ``(len(rows), C)`` int keys of a
        slice of the rows. It is called on several threads.
    count : int
        Number of rows.

    Returns
    -------
    (count,) int64 array

    Example
    -------
    >>> key = np.array([[2, 0], [1, 5], [2, 0]])
    >>> order_of_appearance(lambda rows: key[rows], 3).tolist()
    [0, 1, 0]
    """
    from .prompt import thread_count

    def block(rows: slice) -> tuple[np.ndarray, np.ndarray]:
        """The numbers of the rows inside their block and the distinct keys of the block."""
        key = np.ascontiguousarray(keys_of_rows(rows), np.int64)
        ids, first = _first_seen_in_block(key)
        return ids, key[first]

    if count <= BLOCK_ROWS:
        return block(slice(0, count))[0]
    blocks = [slice(start, min(start + BLOCK_ROWS, count)) for start in range(0, count, BLOCK_ROWS)]
    numbers = np.empty(count, np.int64)
    table, used = None, 0
    with ThreadPoolExecutor(thread_count()) as pool:
        for rows, (ids, distinct) in zip(blocks, map_in_order(pool, block, blocks, ahead=2 * thread_count())):
            table = _table_with_room(table, used, distinct)
            number_of_distinct, used = _add_keys(table, used, distinct)
            numbers[rows] = number_of_distinct[ids]
    return numbers


def _table_with_room(table: KeyTable | None, used: int, distinct: np.ndarray) -> KeyTable:
    """The table with free rows for all keys ``distinct``: itself, or one of twice the slots or more."""
    rows = 0 if table is None else len(table.keys)
    if used + len(distinct) <= rows:
        return table
    size = 2
    while size < 2 * (used + len(distinct)):
        size *= 2
    keys = np.empty((size // 2, distinct.shape[1]), np.int64)
    if table is not None:
        keys[:used] = table.keys[:used]
    larger = KeyTable(np.full(size, -1, np.int64), keys)
    _place_again(larger, used)
    return larger


@njit(cache=True, nogil=True, inline="always")
def _hash_of(key):
    """Step 1 for one key: the columns mixed one after another."""
    code = np.uint64(HASH_START)
    for j in range(len(key)):
        code = (code ^ np.uint64(key[j])) * np.uint64(HASH_MULTIPLIER)
        code ^= code >> np.uint64(HASH_SHIFT)
    return code


@njit(cache=True, nogil=True, inline="always")
def _same_key(one, other):
    """Whether two keys agree in every column."""
    for j in range(len(one)):
        if one[j] != other[j]:
            return False
    return True


@njit(cache=True, nogil=True)
def _place_again(table, used):
    """Put the numbers of the first ``used`` keys, all distinct, into the empty slots of a new table."""
    slots, keys = table
    last_slot = np.uint64(len(slots) - 1)
    for number in range(used):
        slot = np.int64(_hash_of(keys[number]) & last_slot)
        while slots[slot] >= 0:
            slot = (slot + 1) & (len(slots) - 1)
        slots[slot] = number


@njit(cache=True, nogil=True)
def _add_keys(table, used, distinct):
    """The number of every key of ``distinct`` in the table, new keys added after the ``used`` ones."""
    slots, keys = table
    last_slot = np.uint64(len(slots) - 1)
    numbers = np.empty(len(distinct), np.int64)
    for i in range(len(distinct)):
        slot = np.int64(_hash_of(distinct[i]) & last_slot)
        while slots[slot] >= 0 and not _same_key(keys[slots[slot]], distinct[i]):
            slot = (slot + 1) & (len(slots) - 1)
        if slots[slot] < 0:
            slots[slot] = used
            keys[used] = distinct[i]
            used += 1
        numbers[i] = slots[slot]
    return numbers, used
