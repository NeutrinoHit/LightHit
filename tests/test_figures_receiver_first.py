"""The figures of the glass receiver draw on small synthetic inputs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import receiver_first as figures
from lighthit.directional import CouplingTable
from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_adjoint import solve_exterior
from lighthit.receiver_first import first_entry_profile
from lighthit.receiver_first_fold import acceptance_moment_weights, fold_first_entry
from lighthit.receiver_vertex import ReceiverVertexConfig, first_entry_vertex, first_return, inward_moments


def test_every_receiver_figure_draws():
    medium = synthetic_medium()
    cosines = np.array([-0.9, 0.0, 0.5, 0.99])
    profiles = [first_entry_profile(SphereSurface(0.216), distance_m=1.0, direction_cosine=c, g=medium.g,
                                    max_path_m=30.0, path_nodes=32) for c in cosines]
    folded = fold_first_entry(profiles[2], extinction_per_m=[medium.extinction_per_m],
                              scattering_per_m=[medium.scattering_per_m],
                              speed_m_per_ns=[medium.speed_m_per_ns], spectral_weights=[[1.0, 0.0]],
                              time_edges_ns=np.geomspace(0.1, 300.0, 30))
    solution = solve_exterior(medium, 0.216, 0, angular_pairs=8, radial_nodes=60, farthest_m=10.0,
                              omega_per_ns=0.0, exterior_relative_bound=1e-8)
    k = np.linspace(0.0, 6.0, 7)
    config = ReceiverVertexConfig(angular_pairs=16, radial_nodes=80, return_angle_nodes=16,
                                  return_path_nodes=32)
    vertex = first_entry_vertex(k=k, omega_per_ns=0.0, medium=medium, surface=SphereSurface(0.216),
                                scattering_degree=16, acceptance_degree=0, config=config)
    table = CouplingTable.build(4, 0)
    local = inward_moments(table, 0.216, velocity_degree=4, acceptance_degree=0)
    local[:, :, 1] = first_return(0.0, medium, glass_radius_m=0.216, table=table, velocity_degree=4,
                                  config=config)
    drawn = [
        figures.pencil(4.6, direction_cosine=0.99),
        figures.pencil(4.6, direction_cosine=-0.5),
        figures.path_grid_nodes(4.6, direction_cosine=0.99, g=medium.g, maximum=40.0),
        figures.path_grid_nodes(4.6, direction_cosine=-0.5, g=medium.g, maximum=40.0),
        figures.entry_profiles(profiles, [f"{c:g}" for c in cosines]),
        figures.profile_over_directions(profiles, cosines),
        figures.path_density(profiles[2], extinction_per_m=medium.extinction_per_m),
        figures.fold_in_time(folded, {"flat": np.eye(10)[0],
                                      "looking up": acceptance_moment_weights(np.array([0., 0., 1.]),
                                                                              [0.5, 0.5])}),
        figures.exterior_orders(solution),
        figures.local_vertex(local),
        figures.wave_frame_vertex(vertex, k),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
