"""The figures of lighthit.directional draw on a small table of the synthetic medium."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.axial_source import AxialSource, AxisFrame, channel_index
from lighthit.cache import CacheGrid
from lighthit.directional import (CouplingTable, DirectionalCache, angular_rows,
                                  directional_response, fold_azimuthal_blocks)
from lighthit.figures import directional as figures
from lighthit.green import SolverSettings
from lighthit.medium import synthetic_medium


def test_every_step_draws():
    medium = synthetic_medium()
    settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
                              k_panel_per_m=0.25, k_order=4)
    table = CouplingTable.build(source_degree=4, acceptance_degree=2)
    k_per_m = settings.quadrature().k_per_m
    rows = angular_rows(k_per_m, 0.0, medium, settings=settings, table=table, backend="numpy")
    g = fold_azimuthal_blocks(rows, table, len(k_per_m))
    radii = np.geomspace(3.0, 30.0, 7)
    omega = np.array([0.0])
    cache = DirectionalCache.build(medium, settings, CacheGrid(radii, omega), acceptance_degree=2)
    reference = DirectionalCache.build(medium, settings,
                                       CacheGrid(np.sqrt(radii[1:] * radii[:-1]), omega),
                                       acceptance_degree=2)

    angular_channels = channel_index(4, 4)

    kept, channel_degree = angular_channels.flat_index, angular_channels.degree
    channels = np.zeros((1, len(kept), 1), complex)
    channels[0, 2, 0] = 1.0                                  # Y_10: along the axis
    frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
                      first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    source = AxialSource(frame=frame, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
                         channels=channels, kept=kept, channel_degree=channel_degree,
                         degree=4, azimuthal_degree=4, reference_ns=0.0, summary={})
    angle = np.linspace(0.0, np.pi, 7)
    receivers = 10.0 * np.stack((np.sin(angle), np.zeros_like(angle), np.cos(angle)), axis=1)
    alpha = np.array([4 * np.pi, 0.0, 0.0])
    response = directional_response(cache, source, receivers_m=receivers,
                                    look_directions=-receivers / 10.0, alpha=alpha,
                                    source_omega_per_ns=omega)

    drawn = [
        figures.coupling_table(table),
        figures.folded_rows(g, k_per_m, table),
        figures.table_against_distance(cache),
        figures.interpolation_error(cache, reference),
        figures.response_against_direction(np.degrees(angle), {"isotropic": response}),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
