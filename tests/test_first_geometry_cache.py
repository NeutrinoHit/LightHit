"""Exact position/clock identifiers of pencil geometries."""

import numpy as np
import pytest

numba = pytest.importorskip("numba")
from lighthit import _receiver_emission_geometry as kernels


def _assert_bits(actual, expected):
    np.testing.assert_array_equal(np.asarray(actual, np.float64).view(np.uint64),
                                  np.asarray(expected, np.float64).view(np.uint64))


def test_exact_geometry_ids_preserve_signed_zero_clocks_and_order():
    positions = np.array([[0., 0., 0.], [-0., 0., 0.], [0., -0., 0.],
                          [0., 0., -0.], [0., 0., 0.], [0., 0., 0.],
                          [0., 0., 0.], [1., 2., 3.], [0., 0., 0.],
                          [1., 2., 3.]])
    clocks = np.array([0., 0., 0., 0., -0., 0., 1e300, -1e300, 1e300, -1e300])
    geometries = kernels.exact_pencil_geometry_ids(positions, clocks)
    ids, representatives = geometries.ids, geometries.representatives
    np.testing.assert_array_equal(ids, [0, 1, 2, 3, 4, 0, 5, 6, 5, 6])
    np.testing.assert_array_equal(representatives, [0, 1, 2, 3, 4, 6, 7])


def test_geometry_hash_handles_duplicates_and_nonduplicates():
    rng = np.random.default_rng(934)
    distinct = rng.normal(size=(3000, 4))
    points = np.concatenate([distinct, distinct[rng.integers(0, 3000, 2000)]])
    # Arrays match the solver's contiguous float64 input contract.
    positions, clocks = np.ascontiguousarray(points[:, :3]), np.ascontiguousarray(points[:, 3])
    geometries = kernels.exact_pencil_geometry_ids(positions, clocks)
    ids, representatives = geometries.ids, geometries.representatives
    np.testing.assert_array_equal(representatives, np.arange(3000))
    _assert_bits(points, points[representatives[ids]])
    np.testing.assert_array_equal(ids[:3000], np.arange(3000))
