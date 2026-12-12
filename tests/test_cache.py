import numpy as np
import pytest

from lighthit.cache import CacheGrid, acceptance_coefficients, isotropic_acceptance


def test_grid_rejects_unsorted_and_short_axes():
    with pytest.raises(ValueError):
        CacheGrid(np.array([3.0, 1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        CacheGrid(np.array([1.0]), np.array([-1.0]))
    with pytest.raises(ValueError):
        CacheGrid.geometric(8.0, 24.0, 3, [0.0])
    with pytest.raises(ValueError):
        CacheGrid.geometric(24.0, 8.0, 10, [0.0])


def test_isotropic_acceptance_reproduces_the_isotropic_detector():
    alpha = acceptance_coefficients(isotropic_acceptance, 6)
    assert alpha[0] == pytest.approx(4 * np.pi, rel=1e-12)
    assert np.allclose(alpha[1:], 0.0, atol=1e-12)


def test_acceptance_rejects_negative_response():
    with pytest.raises(ValueError):
        acceptance_coefficients(lambda x: x, 4)


def test_acceptance_coefficients_of_a_polynomial_are_exact():
    """A(x) = x^2: alpha_0 = 2 pi * 2/3, alpha_2 = 2 pi * 4/15, the rest zero, to rounding."""
    alpha = acceptance_coefficients(lambda x: np.asarray(x) ** 2, 4)
    np.testing.assert_allclose(alpha, 2 * np.pi * np.array([2 / 3, 0, 4 / 15, 0, 0]),
                               rtol=0, atol=1e-12)


def test_geometric_grid_has_equal_steps_in_log_r():
    grid = CacheGrid.geometric(3.0, 300.0, n_radii=220, omega_per_ns=[0.0])
    steps = np.diff(np.log(grid.radii_m))
    np.testing.assert_allclose(steps, np.log(100.0) / 219, rtol=1e-12)
    assert grid.radii_m[0] == 3.0 and grid.radii_m[-1] == pytest.approx(300.0, rel=1e-15)
