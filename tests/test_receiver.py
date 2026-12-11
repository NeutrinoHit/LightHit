"""First entry of a ray into the glass sphere against the geometry of a circle."""
import numpy as np
import pytest

from lighthit.receiver import SphereSurface


def test_entry_distance_of_rays_at_every_impact_parameter():
    # a ray along z from z = -d at impact parameter b enters at d - sqrt(R^2 - b^2)
    radius, d = 0.216, 3.0
    b = np.linspace(0.0, 0.3, 31)
    origin = np.column_stack([b, np.zeros_like(b), np.full_like(b, -d)])
    direction = np.tile([0.0, 0.0, 1.0], (len(b), 1))
    distance = SphereSurface(radius).entry_distance(origin, direction)
    hit = b <= radius
    np.testing.assert_allclose(distance[hit], d - np.sqrt(radius ** 2 - b[hit] ** 2), rtol=1e-14)
    assert np.isinf(distance[~hit]).all()
    # the entry point is on the sphere
    entry = origin[hit] + distance[hit, None] * direction[hit]
    np.testing.assert_allclose(np.linalg.norm(entry, axis=1), radius, rtol=1e-13)


def test_rays_away_from_the_sphere_and_from_inside():
    surface = SphereSurface(1.0)
    origin = np.array([[0.0, 0.0, -3.0], [0.0, 0.0, 0.5], [0.0, 0.0, 1.0]])
    away = np.tile([0.0, 0.0, -1.0], (3, 1))
    assert surface.entry_distance(origin, away).tolist() == [np.inf, 0.0, 0.0]


def test_radius_per_receiver_and_subsets():
    surface = SphereSurface(np.array([0.1, 0.2, 0.3]))
    assert surface.radii(3).tolist() == [0.1, 0.2, 0.3]
    assert surface.subset([2, 0]).radius_m.tolist() == [0.3, 0.1]
    origin, direction = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
    assert float(surface.entry_distance(origin, direction, receiver=1)) == pytest.approx(0.8)
    with pytest.raises(ValueError):
        SphereSurface(-0.1)
    with pytest.raises(ValueError):
        surface.entry_distance(origin, np.array([0.0, 0.0, 2.0]))
