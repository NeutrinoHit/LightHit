"""Geometry and collection area are independent detector inputs."""
from dataclasses import replace
import numpy as np

import lighthit as lh
from test_model_file import model


def test_ray_entry_uses_the_surface_and_retains_misses():
    surface = lh.SphereSurface(2.)
    origin = np.array([[-5., 0., 0.], [-5., 1., 0.], [-5., 3., 0.], [0., 0., 0.]])
    distance = surface.entry_distance(origin, np.tile([1., 0., 0.], (4, 1)))
    np.testing.assert_allclose(distance[:2], [3., 5. - np.sqrt(3.)])
    assert np.isinf(distance[2]) and distance[3] == 0.


def test_surface_roundtrip_and_receiver_subset_keep_physical_radii(tmp_path):
    from dataclasses import replace
    original = model()
    original = replace(original, detector=replace(
        original.detector, receiver_surface=lh.SphereSurface([.216, .20, .25])))
    loaded = lh.load_model(original.save(tmp_path / 'model.npz'))
    np.testing.assert_array_equal(loaded.detector.receiver_surface.radii(3), [.216, .20, .25])
    sub = loaded.detector.subset([2, 0])
    np.testing.assert_array_equal(sub.receiver_surface.radii(2), [.25, .216])
    np.testing.assert_array_equal(sub.positions_m, loaded.detector.positions_m[[2, 0]])
