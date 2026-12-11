"""Centre, extent and radial range of a detector on a hand-made array."""
import numpy as np
import pytest

from lighthit.geometry import GeometryRegion, describe_geometry, point_source_radial_range
from lighthit.model import DetectorArray


def detector(positions, **identifiers):
    positions = np.asarray(positions, float)
    return DetectorArray(positions, np.tile([0.0, 0.0, -1.0], (len(positions), 1)), 0.15,
                         lambda c: np.ones_like(c), lambda w: np.ones(len(w)),
                         identifiers=identifiers)


def test_region_of_the_corners_of_a_box():
    corners = np.array([[x, y, z] for x in (0., 2.) for y in (0., 4.) for z in (0., 6.)])
    region = GeometryRegion.from_positions(corners)
    assert region.centroid_m.tolist() == [1.0, 2.0, 3.0]
    assert region.size_m.tolist() == [2.0, 4.0, 6.0]
    # every corner is at half the diagonal from the centre
    assert region.bounding_radius_m == pytest.approx(np.sqrt(1 + 4 + 9), rel=1e-15)
    assert not region.centroid_m.flags.writeable


def test_clusters_are_regions_of_their_modules():
    oms = detector([[0, 0, 0], [0, 0, 2], [10, 0, 0], [10, 0, 4]], cluster=np.array([3, 3, 7, 7]))
    summary = describe_geometry(oms)
    assert sorted(summary.clusters) == [3, 7]
    assert summary.clusters[7].centroid_m.tolist() == [10.0, 0.0, 2.0]
    assert summary.centroid_m.tolist() == [5.0, 0.0, 1.5]
    with pytest.raises(ValueError):
        describe_geometry(detector([[0, 0, 0]], cluster=np.array([0.5])))


def test_radial_range_covers_the_farthest_module():
    oms = detector([[0, 0, 0], [0, 0, 500]])
    assert point_source_radial_range(oms, [0, 0, -10]) == (3.0, 510 * 1.05)
    # near modules only: the minimum range
    assert point_source_radial_range(detector([[0, 0, 0]]), [0, 0, -10]) == (3.0, 300.0)
    with pytest.raises(ValueError):
        point_source_radial_range(oms, [0, 0, -1])
