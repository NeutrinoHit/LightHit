import warnings

import numpy as np
import pytest
from scipy.special import ndtr
from lighthit import readout
from lighthit.readout import READOUT_WINDOW_NS, inverse_bins, readout_bins, window_edges_ns


def test_frequency_inversion_gaussian_delta():
    omega=np.linspace(0,5,2001); t0=12.;sigma=2.
    edges=np.arange(-4,30,1.)
    spectrum=np.exp(1j*omega*t0)[:,None]
    actual=inverse_bins(omega, spectrum, edges, sigma_ns=sigma)[0]
    expected=ndtr((edges[1:]-t0)/sigma)-ndtr((edges[:-1]-t0)/sigma)
    np.testing.assert_allclose(actual,expected,atol=5e-14)


@pytest.mark.parametrize("omega,edges,sigma", [([0],[0,1],0),([.1,.2],[0,1],0),([0,.1],[1,0],0),([0,.1],[0,1],-1)])
def test_invalid_readout(omega,edges,sigma):
    with pytest.raises(ValueError):inverse_bins(omega, np.ones((len(omega), 1)), edges, sigma_ns=sigma)


def _exponential_pulse(tau_ns, omega, edges):
    """Spectrum and exact bins of exp(-t/tau)/tau, t>0 (unit charge)."""
    spectrum = (1 / (1 - 1j * np.asarray(omega) * tau_ns))[:, None]
    cumulative = np.where(edges > 0, 1 - np.exp(-np.clip(edges, 0, None) / tau_ns), 0.)
    return spectrum, np.diff(cumulative)


def test_table_grid_repeats_the_waveform_inside_a_long_window():
    # 65 table frequencies up to 1.2 rad/ns repeat every 2 pi / 0.01875 = 335 ns;
    # the 805 ns window of the route configuration then holds the pulse ~2.4 times.
    omega, edges = np.linspace(0., 1.2, 65), np.arange(-60., 745., 5.)
    spectrum, _ = _exponential_pulse(40., omega, edges)
    with pytest.warns(RuntimeWarning, match="period of the frequency grid"):
        aliased = readout_bins(omega, spectrum, edges)[0]
    assert aliased.sum() > 2.


def test_readout_grid_removes_the_copies_and_keeps_the_charge():
    # The spline of the table-grid samples resolves a pulse much shorter than
    # the 335 ns table period (here 20 ns); longer tails are attenuated.
    omega, edges = np.linspace(0., 1.2, 65), np.arange(-60., 745., 5.)
    readout = np.linspace(0., 1.2, 321)
    spectrum, exact = _exponential_pulse(20., omega, edges)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        bins = readout_bins(omega, spectrum, edges, readout_omega_per_ns=readout)[0]
    assert bins.sum() == pytest.approx(1., abs=1e-2)
    direct = inverse_bins(readout, _exponential_pulse(20., readout, edges)[0], edges)[0]
    assert np.abs(bins - direct).sum() < 1e-2
    assert np.abs(bins - exact).sum() < .05


def test_kernel_transport_reads_out_on_the_readout_grid(tmp_path):
    import lighthit as lh
    from dataclasses import replace
    from lighthit.receiver_vertex import ReceiverVertexConfig
    medium = lh.SpectralMedium([400., 500.], [.04, .05], [.1, .12], [1.34, 1.36],
                               [1.37, 1.39], g=.9, provenance="test spectrum")
    detector = lh.DetectorArray(
        [[10., 0., 0.], [0., 20., 0.]], [[-1., 0., 0.], [0., -1., 0.]],
        .05, lambda x: np.clip((1 + np.asarray(x)) / 2, 0, 1),
        lambda wavelength: np.ones_like(np.asarray(wavelength, float)) * .2,
        receiver_surface=lh.SphereSurface(.216))
    omega, readout = np.linspace(0., .4, 33), np.linspace(0., .4, 161)
    edges = np.arange(-10., 1501., 10.)        # three periods of the table grid
    config = lh.KernelConfig(
        omega_per_ns=omega, relative_time_edges_ns=edges, wavelength_nodes=2,
        scattering_degree=4, source_degree=4, azimuthal_degree=2, cell_m=1.,
        k_max_per_m=2., k_panel_per_m=.2, k_order=4, radial_range_m=(2., 60.),
        radial_nodes=8, angular_backend="numpy", threshold_pe=0, cache_directory=tmp_path,
        receiver_vertex=ReceiverVertexConfig(angular_pairs=8, radial_nodes=32,
                                             return_angle_nodes=8, return_path_nodes=16))
    source = lh.IsotropicFlash.monochromatic([0, 0, 0], 1e5, 450.)
    with pytest.warns(RuntimeWarning, match="period of the frequency grid"):
        aliased = lh.TransportKernel(medium, detector, config).transport(source)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        response = lh.TransportKernel(
            medium, detector, replace(config, readout_omega_per_ns=readout)).transport(source)
    relative = (response.spectrum_pe
                * np.exp(-1j * omega[:, None] * response.time_origin_ns[None, :])[:, :, None])
    for order in (1, 2):
        np.testing.assert_allclose(
            response.components_pe[:, :, order],
            readout_bins(omega, relative[:, :, order], edges, readout_omega_per_ns=readout), rtol=1e-12, atol=1e-15)
        ratio = (aliased.components_pe[:, :, order].sum(1)
                 / response.components_pe[:, :, order].sum(1))
        assert np.all(ratio > 2.5)


def test_smeared_exponential_pulse_against_its_exact_bins():
    """exp(-t/tau)/tau convolved with N(0, sigma): the exponentially modified Gaussian,
    F(t) = Phi(t/sigma) - exp(-t/tau + sigma^2/(2 tau^2)) Phi(t/sigma - sigma/tau)."""
    tau, sigma = 10.0, 2.0
    omega = np.linspace(0.0, 5.0, 4001)
    edges = np.arange(-10.0, 80.0, 2.5)
    spectrum = (1 / (1 - 1j * omega * tau))[:, None]
    cumulative = (ndtr(edges / sigma)
                  - np.exp(-edges / tau + sigma**2 / (2 * tau**2)) * ndtr(edges / sigma - sigma / tau))
    bins = inverse_bins(omega, spectrum, edges, sigma_ns=sigma)[0]
    np.testing.assert_allclose(bins, np.diff(cumulative), atol=2e-7)


def test_frequency_weights_are_the_trapezoid_rule():
    from lighthit.readout import frequency_weights
    omega = np.array([0.0, 0.1, 0.25, 0.7])
    w = frequency_weights(omega)
    np.testing.assert_allclose(w.sum(), 0.7, rtol=1e-15)
    np.testing.assert_allclose(w @ omega**1, 0.7**2 / 2, rtol=1e-15)   # exact for lines


def test_ballistic_bins_are_half_open_and_smear_to_the_normal_distribution():
    from lighthit.readout import ballistic_bins
    edges = np.array([0.0, 1.0, 2.0, 3.0])
    np.testing.assert_array_equal(ballistic_bins(edges, front_ns=2.0, light=5.0), [0, 0, 5])
    np.testing.assert_array_equal(ballistic_bins(edges, front_ns=3.0, light=5.0), [0, 0, 0])
    smeared = ballistic_bins(edges, front_ns=1.5, light=2.0, sigma_ns=0.5)
    np.testing.assert_allclose(smeared, 2.0 * np.diff(ndtr((edges - 1.5) / 0.5)), rtol=1e-15)


def test_order_zero_bins_keep_the_old_product_of_photons():
    """Order 0 of an isotropic flash is (N e^{-mu_t r})/(4 pi r r), as before.

    With N = 12345 and r = 10 m, N (e/d) and (N e)/d differ in the last bit; the
    readout must give the bins of the old form bit for bit.
    """
    from lighthit import PointGreenSolver, SolverSettings, synthetic_medium
    from lighthit.readout import ballistic_bins
    medium = synthetic_medium()
    photons, radius_m = 12345.0, 10.0
    attenuation = np.exp(-medium.extinction_per_m * radius_m)
    square = 4 * np.pi * radius_m * radius_m
    assert (photons * attenuation) / square != photons * (attenuation / square)
    result = PointGreenSolver(medium, SolverSettings.quick()).solve(
        np.linspace(0.0, 0.3, 7), [radius_m, 0, 0], direction=None, photons=photons)
    edges_ns = np.arange(0.0, 200.0, 5.0)
    profile = result.readout(edges_ns, 2.0)
    expected = ballistic_bins(edges_ns, front_ns=result.front_time_ns[0],
                              light=(photons * attenuation) / square, sigma_ns=2.0)
    assert np.array_equal(profile.components[0, :, 0], expected)


def test_table_frequencies_are_readout_nodes_dense_at_small_frequency():
    grid = readout.table_frequencies()
    assert len(grid) == 65 and grid[0] == 0. and grid[-1] == readout.OMEGA_MAX_PER_NS
    assert np.isin(grid, readout.READOUT_PER_NS).all()
    steps = np.rint(np.diff(grid) / readout.READOUT_PER_NS[1]).astype(int)
    assert steps.min() == 1 and steps.max() == 10 and np.all(np.diff(steps) >= -1)


@pytest.mark.parametrize("delay_ns,moved_by_the_grid,moved_by_equal_steps", [
    (100., .003, .4), (160., .02, .7), (200., .05, .6)])
def test_late_light_stays_in_its_bins(delay_ns, moved_by_the_grid, moved_by_equal_steps):
    """A smooth pulse t exp(-t/20 ns) delayed by delay_ns: share of its light in wrong bins, both grids."""
    edges = np.arange(-60., 741., 5.)
    omega = readout.READOUT_PER_NS
    pulse = lambda w: (np.exp(1j * w * delay_ns) / (1. - 20j * w) ** 2)[:, None]
    full = readout.readout_bins(omega, pulse(omega), edges)
    moved = [np.abs(readout.readout_bins(grid, pulse(grid), edges, readout_omega_per_ns=omega) - full).sum() / 2.
             for grid in (readout.table_frequencies(), readout.UNIFORM_FREQUENCIES_PER_NS)]
    assert moved[0] < moved_by_the_grid and moved[1] > moved_by_equal_steps


@pytest.mark.parametrize("bin_ns", [0.1, 0.3, 1.0, 1.1, 2.0, 2.5, 3.0, 5.0, 7.0, 40.0, 800.0])
def test_the_bins_are_equal_and_cover_the_window_once(bin_ns):
    """No bin is lost or added by rounding, whether the width divides the window or not."""
    from lighthit.direct_ring import uniform_bins
    start_ns, end_ns = READOUT_WINDOW_NS
    edges_ns = window_edges_ns(bin_ns)
    assert edges_ns[0] == start_ns and edges_ns[-2] < end_ns - 1e-6 and edges_ns[-1] > end_ns - 1e-6
    np.testing.assert_allclose(np.diff(edges_ns), bin_ns, rtol=1e-9)
    assert len(edges_ns) == 2 or uniform_bins(edges_ns)


def test_the_default_bins_are_those_of_before():
    from lighthit import KernelConfig
    np.testing.assert_array_equal(KernelConfig().relative_time_edges_ns, np.arange(-60.0, 745.0, 5.0))


@pytest.mark.parametrize("bin_ns", [0.0, -5.0, np.nan, np.inf, 801.0])
def test_a_wrong_width_of_a_bin_is_named(bin_ns):
    with pytest.raises(ValueError, match="bin_ns is the width of a time bin"):
        window_edges_ns(bin_ns)
