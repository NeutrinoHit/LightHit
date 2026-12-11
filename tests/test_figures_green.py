"""The figures of the Green function and of the readout draw on small synthetic inputs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.angular import angular_components, free_moments_and_ratios
from lighthit.figures import green as green_figures
from lighthit.figures import readout as readout_figures
from lighthit.green import PointGreenSolver, SolverSettings, spatial_weights
from lighthit.medium import synthetic_medium


def test_every_green_figure_draws():
    medium = synthetic_medium()
    settings = SolverSettings.quick()
    nodes = settings.quadrature()
    k = np.geomspace(1e-3, 3.0, 40)
    radius = np.array([10.0, 20.0])
    orders = angular_components(nodes.k_per_m, 0.0, medium, scattering_degree=24, output_degree=0)
    weights = spatial_weights(nodes, radius_m=radius, cosine=None, output_degree=0)
    result = PointGreenSolver(medium, settings).solve(
        np.linspace(0.0, 0.3, 7), [[10.0, 0, 0], [20.0, 0, 0]], direction=None)
    drawn = [
        green_figures.free_moments(free_moments_and_ratios(k, 0.09 + 0j, 16), k),
        green_figures.angular_orders(angular_components(k[[10, 30]], 0.0, medium,
                                                        scattering_degree=8, output_degree=30),
                                     k[[10, 30]], scattering_degree=8),
        green_figures.k_quadrature(nodes),
        green_figures.k_integrand(weights, orders.multiple, nodes.k_per_m, radius_m=radius),
        green_figures.first_order_rate(medium, 20.0),
        green_figures.spectrum(result),
        green_figures.time_response(result.readout(np.arange(0.0, 400.0, 5.0), 2.0),
                                    result.radii_m),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)


def test_every_readout_figure_draws_and_the_pulse_is_exact():
    omega = np.linspace(0.0, 1.2, 65)
    drawn = [
        readout_figures.resolution_weights(omega),
        readout_figures.known_pulse(np.linspace(0.0, 1.2, 321), np.arange(-20.0, 80.0, 2.0)),
        readout_figures.grid_period(omega, np.linspace(0.0, 1.2, 321),
                                    np.arange(-60.0, 745.0, 5.0)),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
    # the exact bins of the figures add up to 1 and match a direct quadrature
    from scipy.integrate import quad
    from scipy.stats import norm
    tau, sigma, t = 10.0, 2.0, 7.0
    direct = quad(lambda s: np.exp(-s / tau) / tau * norm.cdf((t - s) / sigma), 0, np.inf)[0]
    np.testing.assert_allclose(readout_figures.pulse_cumulative(np.array([t]), tau, sigma),
                               direct, rtol=1e-10)


def test_media_comparison_draws_two_media():
    from dataclasses import replace
    edges_ns = np.arange(0.0, 400.0, 5.0)
    profiles = {}
    for name, medium in (("g = 0.9", synthetic_medium()),
                         ("g = 0.5", replace(synthetic_medium(), g=0.5))):
        result = PointGreenSolver(medium, SolverSettings.quick()).solve(
            np.linspace(0.0, 0.3, 7), [[10.0, 0, 0], [20.0, 0, 0]], direction=None)
        profiles[name] = result.readout(edges_ns, 2.0)
    figure = green_figures.media_comparison(profiles, result.radii_m)
    assert len(figure.axes[0].lines) == 4
