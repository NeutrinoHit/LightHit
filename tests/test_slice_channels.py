"""The deposit of the axial-slice basis against a plain numpy sum."""
import numpy as np
import pytest

pytest.importorskip("numba")

from lighthit.slice_channels import deposit_on_rows  # noqa: E402


@pytest.mark.parametrize("blocks", [1, 3, 7])
def test_the_deposit_is_the_numpy_sum_over_points_and_links(blocks):
    rng = np.random.default_rng(11)
    points, links, columns, channels, rows_count = 200, 8, 5, 7, 23
    rows = rng.integers(0, rows_count, (points, links))
    weights = rng.normal(size=(points, links))
    weights[rng.random((points, links)) < 0.2] = 0.0
    factors = rng.normal(size=(points, columns))
    factors[rng.random((points, columns)) < 0.2] = 0.0
    harmonics = rng.normal(size=(points, channels))
    out = np.zeros((rows_count, columns, channels))
    deposit_on_rows(rows=rows, weights=weights, factors=factors, harmonics=harmonics, out=out,
                    blocks=blocks)
    expected = np.zeros_like(out)
    # out[row, k, c] = sum over (i, j) with rows[i, j] = row of W_ij F_ik H_ic
    np.add.at(expected, rows.ravel(),
              (weights[:, :, None, None] * factors[:, None, :, None]
               * harmonics[:, None, None, :]).reshape(points * links, columns, channels))
    np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)
