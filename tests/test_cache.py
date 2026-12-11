import numpy as np
import pytest

from lighthit.cache import (CacheGrid, acceptance_coefficients,
                            hemispherical_acceptance, isotropic_acceptance)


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


def test_hemispherical_acceptance_has_two_coefficients():
    alpha = acceptance_coefficients(hemispherical_acceptance, 8)
    assert alpha[0] == pytest.approx(2 * np.pi, rel=1e-12)
    assert alpha[1] == pytest.approx(2 * np.pi / 3, rel=1e-12)
    assert np.allclose(alpha[2:], 0.0, atol=1e-12)


def test_acceptance_rejects_negative_response():
    with pytest.raises(ValueError):
        acceptance_coefficients(lambda x: x, 4)
