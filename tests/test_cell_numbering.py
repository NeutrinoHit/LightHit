"""The hash numbering of lighthit.cell_numbering against its numpy reference."""
import numpy as np

from lighthit import cell_numbering
from lighthit.cell_numbering import cell_index, first_seen, order_of_appearance, packed_columns


def keys(seed=3, rows=20000):
    """Integer keys with many repeated rows, negative values and a family column."""
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.integers(-6, 6, rows) for _ in range(7)]
                           + [rng.integers(0, 2, rows) << 62])


def test_first_seen_numbers_the_distinct_rows_in_order_of_appearance():
    key = keys()
    ids, first = first_seen(np.ascontiguousarray(key, np.int64))
    _, first_index, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    order = np.argsort(first_index)                       # distinct rows by first appearance
    rank = np.empty(len(order), np.int64)
    rank[order] = np.arange(len(order))
    np.testing.assert_array_equal(ids, rank[inverse.ravel()])
    np.testing.assert_array_equal(first, np.sort(first_index))
    np.testing.assert_array_equal(order_of_appearance(lambda rows: key[rows], len(key)), ids)


def test_cell_index_is_the_order_of_numpy_unique():
    key = keys(seed=4)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    np.testing.assert_array_equal(cell_index(key), inverse.ravel())


def test_blocks_on_threads_number_the_rows_as_one_pass(monkeypatch):
    # keys that repeat inside a block and across blocks
    key = np.random.default_rng(5).integers(-3, 4, (1000, 3))
    ids, first = first_seen(np.ascontiguousarray(key, np.int64))
    monkeypatch.setattr(cell_numbering, "BLOCK_ROWS", 64)
    ids_of_blocks, first_of_blocks = first_seen(np.ascontiguousarray(key, np.int64))
    np.testing.assert_array_equal(ids_of_blocks, ids)
    np.testing.assert_array_equal(first_of_blocks, first)
    np.testing.assert_array_equal(cell_index(key), np.unique(key, axis=0, return_inverse=True)[1].reshape(-1))


def test_keys_computed_in_blocks_get_the_numbers_of_one_pass(monkeypatch):
    # few keys that every block repeats, then many: the table of keys grows more than once
    rng = np.random.default_rng(7)
    key = np.ascontiguousarray(np.vstack((rng.integers(-3, 4, (500, 3)), rng.integers(-40, 40, (4000, 3)))), np.int64)
    ids, _ = first_seen(key)
    monkeypatch.setattr(cell_numbering, "BLOCK_ROWS", 64)
    asked = []

    def keys_of_rows(rows):
        asked.append(rows)
        return key[rows]

    np.testing.assert_array_equal(order_of_appearance(keys_of_rows, len(key)), ids)
    assert sorted((rows.start, rows.stop) for rows in asked) == [
        (start, min(start + 64, len(key))) for start in range(0, len(key), 64)]


def test_packed_columns_keep_the_lexicographic_order():
    # small ranges share a word; ranges of 40 bits need one each; a 64-bit range is left alone
    rng = np.random.default_rng(6)
    low, high = np.iinfo(np.int64).min, np.iinfo(np.int64).max
    key = np.column_stack((rng.integers(-5, 6, 3000), rng.integers(0, 7, 3000), rng.integers(0, 1 << 40, 3000),
                           rng.integers(-(1 << 39), 1 << 39, 3000), rng.integers(0, 3, 3000)))
    key[:2000, 2:4] = 0
    words = packed_columns(key)
    assert len(words) == 2
    np.testing.assert_array_equal(np.lexsort(words[::-1]), np.lexsort(key.T[::-1]))
    wide = np.array([[1, low, 2], [1, high, 1], [0, high, 5], [1, low, 1]])
    assert np.lexsort(packed_columns(wide)[::-1]).tolist() == [2, 3, 0, 1]
