"""The figures of lighthit.direct_ring draw on one synthetic step and a few OMs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.direct_ring import (CapBand, Clock, RingConfig, band_table, candidate_oms,  # noqa: E402
                                  central_ray_charge, direct_ring, example_kernel, example_step, medium_on_grid,
                                  order0, ring_numerics, ring_spectrum, ring_steps, ring_tables, sub_band_tables)
from lighthit.figures import direct_ring as figures  # noqa: E402


def test_every_step_draws():
    alpha_rad = np.radians([40.0, 41.7, 43.0])
    positions = np.stack([10.0 * np.sin(alpha_rad), np.zeros(3), 10.0 * np.cos(alpha_rad)], axis=1)
    kernel = example_kernel(positions)
    edges = kernel.config.relative_time_edges_ns
    spectrum = ring_spectrum(ring_tables(kernel, RingConfig()), point_m=np.zeros(3),
                             direction=np.array([0., 0., 1.]), beta=1.0, om_index=1, light_coefficient=1e4)
    light = direct_ring(kernel, example_step(), 0.0, edges)
    spread = direct_ring(kernel, example_step(kappa=1e3), 0.0, edges)
    tables = ring_tables(kernel, RingConfig())
    up = np.array([0., 0., 1.])
    central = np.array([central_ray_charge(tables, point_m=np.zeros(3), direction=up, beta=1.0, om_index=j,
                                           light_coefficient=1e4) for j in range(3)])
    candidates = np.zeros(3, np.int64)
    band = (np.arccos(1 / tables.n_phase_min), np.arccos(1 / tables.n_phase_max))
    found = candidate_oms(point_m=np.zeros(3), direction=up, theta_min=band[0], theta_max=band[1],
                          radius_m=tables.radius_m, tables=tables, candidates=candidates, heights=np.empty(6),
                          r_cut_m=np.inf)
    config = RingConfig(spread_subbands=3, spread_r_max_m=20.0)
    bands = sub_band_tables(medium_on_grid(kernel, config, radius_m=tables.radius_m), config)
    clock = Clock(origin_ns=np.zeros(3), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    bounds = order0(steps=ring_steps(example_step()), tables=tables, clock=clock,
                    numerics=ring_numerics(RingConfig(pair_tolerance_pe=1e30))).skipped_bound_pe
    distance = np.linalg.norm(positions, axis=1)
    drawn = [
        figures.string_search(positions, np.array([0, 0, 1]), np.zeros(3), up, band_rad=band,
                              candidates=candidates[:found]),
        figures.ring_on_cap(spectrum),
        figures.spectral_integrand(spectrum),
        figures.charge_against_distance(distance, light, central),
        figures.near_field(np.array([1.5, 10.0, 100.0]), np.array([0.7, 0.99, 1.0]), near_radii=30.0),
        figures.arrival_times(light, edges, 1),
        figures.spread_density([10.0, 1e3], np.radians(41.7)),
        figures.chord_table(band_table(CapBand(rows=7, cols=101))),
        figures.sub_band_light(bands, np.linspace(350.0, 610.0, 4)),
        figures.bounds_against_distance(distance, light.charge_pe, bounds, tolerance_pe=1e-9),
        figures.charge_against_angle(alpha_rad, {"sharp": light.charge_pe, "kappa 1000": spread.charge_pe}),
        figures.cluster_charge(positions, np.array([0, 0, 1]), light),
    ]
    assert all(len(figure.axes) >= 1 for figure in drawn)
