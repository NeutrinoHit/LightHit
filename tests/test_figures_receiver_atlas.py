"""The figures of the order-1 tables draw on small tables."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import receiver_atlas as figures
from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig

WATER = synthetic_medium()
TABLES = dict(mut=np.array([WATER.extinction_per_m]), mus=np.array([WATER.scattering_per_m]),
              speed=np.array([WATER.speed_m_per_ns]), s0w=np.ones(1), s2w=np.zeros(1))


def test_every_step_draws():
    surface = SphereSurface(0.216)
    atlas = FirstEntryAtlas.build(radii_m=np.array([2.0, 2.5]), surface=surface, g=WATER.g, tables=TABLES,
                                  config=FirstEntryAtlasConfig(hit_nodes=5, miss_nodes=9, time_nodes=33,
                                                               path_nodes=32))
    geometry = ReceiverGeometry.build(radii_unit=np.array([9.0, 12.0]), g=WATER.g, max_excess_unit=200.0,
                                      config=ReceiverGeometryConfig(hit_nodes=5, miss_nodes=9, path_grid_nodes=33,
                                                                    path_nodes=32))
    edges = np.arange(8.0, 60.0, 1.0)
    profile = geometry.profile(2.2, 0.5, surface)
    folded = geometry.fold(2.2, 0.5, surface, extinction_per_m=WATER.extinction_per_m,
                           scattering_per_m=WATER.scattering_per_m, speed_m_per_ns=WATER.speed_m_per_ns,
                           time_edges_ns=edges)
    u = np.linspace(0.0, 4.0, 33)
    drawn = [
        figures.row_directions(2.0, 0.216, hit_nodes=5, miss_nodes=9),
        figures.row_profiles(atlas, radius_index=0, branch="miss", rows=[1, 4]),
        figures.charge_table(atlas),
        figures.interpolation_error(np.array([0.1, 1.0]), np.array([1.0, 2.0]), np.array([1.01, 2.0])),
        figures.coarse_time_grid(u, 1 - np.exp(-u), 4),
        figures.geometry_fold(profile, folded, edges),
    ]
    assert all(len(figure.axes) >= 1 for figure in drawn)
