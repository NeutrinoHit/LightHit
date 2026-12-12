"""The figures of the glass receiver draw on small synthetic inputs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import receiver_first as figures
from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_adjoint import solve_exterior
from lighthit.receiver_first import first_entry_profile
from lighthit.receiver_first_fold import acceptance_moment_weights, fold_first_entry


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
    drawn = [
        figures.pencil(4.6, direction_cosine=0.99, g=medium.g, maximum=10.0),
        figures.pencil(4.6, direction_cosine=-0.5, g=medium.g, maximum=10.0),
        figures.entry_profiles(profiles, [f"{c:g}" for c in cosines]),
        figures.profile_over_directions(profiles, cosines),
        figures.path_density(profiles[2], extinction_per_m=medium.extinction_per_m),
        figures.fold_in_time(folded, {"flat": np.eye(10)[0],
                                      "looking up": acceptance_moment_weights(np.array([0., 0., 1.]),
                                                                              [0.5, 0.5])}),
        figures.exterior_orders(solution),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
    assert figures.moment_name(0, 0) == "$1$" and figures.moment_name(1, 2) == "$d_xd_z^2$"
