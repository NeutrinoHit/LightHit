"""The hash numbering of lighthit.cell_numbering against its numpy reference."""
import numpy as np

from lighthit.cell_numbering import cell_index, cell_order_of_appearance, first_seen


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
    np.testing.assert_array_equal(cell_order_of_appearance(key), ids)


def test_cell_index_is_the_order_of_numpy_unique():
    key = keys(seed=4)
    _, inverse = np.unique(key, axis=0, return_inverse=True)
    np.testing.assert_array_equal(cell_index(key), inverse.ravel())
