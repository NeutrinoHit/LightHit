"""The figures of lighthit.direct_ring draw on one synthetic step and a few OMs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.direct_ring import (CapBand, RingConfig, band_table, direct_ring, example_kernel,  # noqa: E402
                                  example_step, ring_spectrum, ring_tables)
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
    drawn = [
        figures.ring_on_cap(spectrum),
        figures.spectral_integrand(spectrum),
        figures.charge_against_distance(np.linalg.norm(positions, axis=1), light, attenuation_per_m=0.05),
        figures.arrival_times(light, edges, 1),
        figures.spread_density([10.0, 1e3], np.radians(41.7)),
        figures.chord_table(band_table(CapBand(rows=7, cols=101)), x_over_sigmas=CapBand().x_over_sigmas),
        figures.charge_against_angle(alpha_rad, {"sharp": light.charge_pe, "kappa 1000": spread.charge_pe}),
        figures.cluster_charge(positions, np.array([0, 0, 1]), light),
    ]
    assert all(len(figure.axes) >= 1 for figure in drawn)
