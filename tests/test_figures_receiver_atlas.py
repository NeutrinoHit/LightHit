"""The figures of the order-1 tables draw on small tables."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import receiver_atlas as figures
from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_first_adaptive import AdaptiveFirstEntry
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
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
    bands = dict(mut=np.array([0.05, 0.2]), mus=np.array([0.02, 0.03]), speed=np.array([0.22, 0.21]),
                 s0w=np.ones(2), s2w=np.zeros(2))
    spectral = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216, tables=bands,
                                        config=SpectralFirstEntryConfig(time_nodes=17))
    drawn = [
        figures.row_directions(atlas.config, r_m=2.0, radius_m=0.216),
        figures.row_profiles(atlas, radius_index=0, branch="miss", rows=[1, 4]),
        figures.charge_table(atlas),
        figures.clock_primitive(atlas, r_m=2.2, theta=0.5, window_ns=5.0),
        figures.interpolation_error(atlas, surface, radius_index=0, every=3),
        figures.coarse_time_grid(AdaptiveFirstEntry.of(atlas, stride=4), radius_index=0, branch="miss", row=4),
        figures.geometry_fold(profile, folded, edges, speed_m_per_ns=WATER.speed_m_per_ns),
        figures.band_tables(spectral, radius_index=0),
    ]
    assert all(len(figure.axes) >= 1 for figure in drawn)


def test_row_angles_cover_the_hit_branch_up_to_the_edge_and_the_miss_branch_from_it():
    radius_m, r_m = 0.216, 3.0
    edge = np.arcsin(radius_m / r_m)
    x = np.array([0.0, 1.0])
    hit = figures.row_angles_rad(r_m=r_m, radius_m=radius_m, branch="hit", x=x)
    miss = figures.row_angles_rad(r_m=r_m, radius_m=radius_m, branch="miss", x=x)
    assert hit[0] == 0.0 and hit[1] == pytest.approx(edge)
    assert miss[0] == pytest.approx(edge) and miss[1] == pytest.approx(np.pi)


def test_direct_path_of_a_hit_pencil_is_the_tangent_length():
    path = figures.direct_path_extent_m(r_m=5.0, radius_m=3.0, branch="hit", g=0.9, tables={})
    assert path >= 4.0 and path == pytest.approx(4.0, rel=1e-15)


def test_a_branch_other_than_hit_or_miss_is_refused():
    with pytest.raises(ValueError, match="'hit' or 'miss'"):
        figures.check_branch("edge")
