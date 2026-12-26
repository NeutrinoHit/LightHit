"""Direct-ring order 0 (lighthit.direct_ring and its Numba kernel)."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")
from lighthit.direct_ring import RingConfig, direct_ring, ring_tables  # noqa: E402


def medium():
    return lh.SpectralMedium([350., 450., 610.], [0.06, 0.03, 0.09], [0.03, 0.02, 0.01],
                             [1.352, 1.341, 1.333], [1.40, 1.37, 1.35], g=0.9)


def kernel_with(positions, orientations, identifiers=None):
    detector = lh.DetectorArray(
        positions, orientations, 0.15, lambda c: 0.3 + 0.7 * np.clip((np.asarray(c) + 1) / 2, 0, 1),
        lambda w: 0.2 + 0.1 * np.sin(np.asarray(w, float) / 40.),
        receiver_surface=lh.SphereSurface(0.216), identifiers=identifiers or {})
    return lh.TransportKernel(medium(), detector, lh.KernelConfig(
        omega_per_ns=np.array([0.]), acceptance_degree=6, threshold_pe=0.,
        relative_time_edges_ns=np.arange(-20., 300., 5.)))


def step(position, direction, beta=1.0, length=1e-3, photons=1e4):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return lh.SpectralLightElements(
        np.asarray(position, float)[None] - 0.5 * length * d[None], d[None], np.array([length]),
        np.array([photons]), np.array([-photons / beta ** 2]), np.array([beta]), np.zeros(1),
        np.array([length / (beta * 0.299792458)]), np.zeros(1, int), np.zeros(1, int),
        cone_model="spectral")


def test_string_search_equals_testing_every_om():
    rng = np.random.default_rng(4)
    strings = rng.uniform(-60, 60, size=(6, 2))
    positions = np.array([[x + rng.normal(0, 0.5), y + rng.normal(0, 0.5), z]
                          for x, y in strings for z in np.arange(-100., 101., 15.)])
    ids = {"string_id": np.repeat(np.arange(len(strings)), len(positions) // len(strings))}
    with_strings = kernel_with(positions, np.tile([0., 0., -1.], (len(positions), 1)), ids)
    every_om = kernel_with(positions, np.tile([0., 0., -1.], (len(positions), 1)))
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([3., -2., 5.], [0.3, 0.2, 0.93], 0.),
                                         charged_track_length_m=20., elements=60, seed=2)
    source = replace(shower.elements, cone_model="spectral")
    edges = with_strings.config.relative_time_edges_ns
    origins = np.zeros(len(positions))
    a = direct_ring(with_strings, source, origins, edges, config=RingConfig(pair_tolerance_pe=0.0))
    b = direct_ring(every_om, source, origins, edges, config=RingConfig(pair_tolerance_pe=0.0))
    assert ring_tables(every_om, RingConfig()).string_count.max() == 1
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert a[0].sum() > 0


def test_string_search_returns_each_candidate_once():
    from lighthit._ring_strings_numba import STRING_HEIGHT_CAPACITY, candidate_oms

    # A horizontal cone band crosses this string both above and below the emitter.
    kernel = kernel_with([[10., 0., 0.5]], [[0., 0., -1.]])
    tables = ring_tables(kernel, RingConfig())
    candidates = np.full(2, -1, dtype=np.int64)  # Room for both writes from one OM.
    found = candidate_oms(point_m=np.zeros(3), direction=np.array([1., 0., 0.]),
                          theta_min=0.05, theta_max=0.1, radius_m=tables.radius_m, tables=tables,
                          candidates=candidates, heights=np.empty(STRING_HEIGHT_CAPACITY), r_cut_m=np.inf)
    np.testing.assert_array_equal(candidates[:found], [0])


def test_bins_hold_the_charge_and_chunks_do_not_change_it():
    kernel = kernel_with([[0., 0., 0.], [5., 0., 0.]], [[0., 0., -1.], [0., 0., -1.]])
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([0., 0., -30.], [0., 0.1, 1.], 0.),
                                         charged_track_length_m=10., elements=40, seed=5)
    source = replace(shower.elements, cone_model="spectral")
    edges = np.arange(-1000., 1000., 5.)
    q1, b1, _ = direct_ring(kernel, source, np.zeros(2), edges, config=RingConfig(chunks=1))
    q7, b7, _ = direct_ring(kernel, source, np.zeros(2), edges, config=RingConfig(chunks=7))
    np.testing.assert_allclose(b1.sum(axis=1), q1, rtol=1e-12)
    np.testing.assert_allclose(q7, q1, rtol=1e-12)


def test_the_ring_refuses_point_oms_and_uneven_bins():
    from lighthit.direct_ring import require_ring
    kernel = kernel_with([[0., 0., 0.]], [[0., 0., -1.]])
    require_ring(kernel)
    point = lh.TransportKernel(kernel.medium, replace(kernel.detector, receiver_surface=None),
                               kernel.config)
    with pytest.raises(ValueError, match="sphere of one radius"):
        require_ring(point)
    uneven = lh.TransportKernel(kernel.medium, kernel.detector, replace(
        kernel.config, relative_time_edges_ns=np.array([0., 1., 3.])))
    with pytest.raises(ValueError, match="non-uniform time bins"):
        require_ring(uneven)


def test_the_wavelength_grid_ends_once():
    """(602.44 - 350.94) nm is 1006.0000000000002 steps of 0.25 nm: the end of the range was a node twice."""
    from lighthit.direct_ring import example_kernel, example_step, ring_wavelengths
    kernel = example_kernel([[6.65, 0., 7.47]])
    kernel = lh.TransportKernel(kernel.medium, kernel.detector,
                                replace(kernel.config, wavelength_range_nm=(350.94, 602.44)))
    wavelength_nm = ring_wavelengths(kernel, 0.25)
    assert len(wavelength_nm) == 1007 and wavelength_nm[-1] == 602.44
    np.testing.assert_allclose(np.diff(wavelength_nm), 0.25)
    light = direct_ring(kernel, example_step(), np.zeros(1), kernel.config.relative_time_edges_ns)
    assert light.charge_pe[0] > 0


def test_sampled_peak_of_the_spread_cone_is_within_the_margin():
    """The peak of the cone's direction density, sampled at PEAK_SAMPLES_SIGMA about the cone
    and multiplied by spread_peak_margin, bounds the density everywhere. Measured for kappa
    0.5-1e5 and cone angles 0.05-1.4 rad: the samples lie at most 2.19 % below the peak."""
    from lighthit import vmf
    from lighthit._spread_cone_numba import PEAK_SAMPLES_SIGMA, spread_cone_density
    margin = RingConfig().spread_peak_margin
    shortfall = 0.0
    for kappa in np.geomspace(0.5, 1e5, 12):
        sigma = np.sqrt(vmf.moments(kappa)[1])
        for theta in np.linspace(0.05, 1.4, 8):
            sampled = max(spread_cone_density(kappa, min(max(theta + f * sigma, 0.0), np.pi), theta)
                          for f in PEAK_SAMPLES_SIGMA)
            alpha = np.linspace(max(theta - 6 * sigma, 0.0), min(theta + 6 * sigma, np.pi), 2001)
            peak = max(spread_cone_density(kappa, a, theta) for a in alpha)
            assert peak <= margin * sampled
            shortfall = max(shortfall, 1.0 - sampled / peak)
    assert 0.021 < shortfall < 0.022


# ---------------------------------------------------------------------------
# The formulas of the kernel against plain numpy (rule 10) and their limits
# ---------------------------------------------------------------------------

from lighthit import _ring_light_numba as light_numba  # noqa: E402
from lighthit import _ring_strings_numba as strings_numba  # noqa: E402
from lighthit import _spread_cone_numba as cone_numba  # noqa: E402
from lighthit.direct_ring import (CapBand, band_table, entry_factor, ring_spectrum,  # noqa: E402
                                  step_spread_angles)


def linear_medium(absorption=0.002, scattering=0.001):
    """Water with n linear in wavelength and a constant attenuation (closed forms)."""
    return lh.SpectralMedium([350., 450., 610.], [absorption] * 3, [scattering] * 3,
                             [1.352, 1.352 - 0.019 * 100 / 260, 1.333], [1.38, 1.37, 1.36], g=0.9)


def ring_kernel(positions, orientations, medium_=None, efficiency=None, edges=np.arange(-20., 300., 5.)):
    detector = lh.DetectorArray(
        np.asarray(positions, float), np.asarray(orientations, float), 0.15,
        lambda c: 0.3 + 0.7 * np.clip((np.asarray(c) + 1) / 2, 0, 1),
        efficiency or (lambda w: 0.2 + 0.1 * np.sin(np.asarray(w, float) / 40.)),
        receiver_surface=lh.SphereSurface(0.216))
    return lh.TransportKernel(medium_ or medium(), detector, lh.KernelConfig(
        omega_per_ns=np.array([0.]), acceptance_degree=6, threshold_pe=0., relative_time_edges_ns=edges))


def om_on_cone(distance_m, alpha_rad, direction=(0., 0., 1.)):
    """An OM at ``distance_m`` from the origin, at ``alpha_rad`` from ``direction`` (here +z)."""
    return [[distance_m * np.sin(alpha_rad), 0.0, distance_m * np.cos(alpha_rad)]]


def grid_of(tables):
    return tables.lambda0_nm + tables.step_nm * np.arange(len(tables.n_phase))


def numpy_pair(tables, point, direction, j):
    """Step 3 in numpy: r, alpha, rho and the prefactor P."""
    to_centre = tables.position_m[j] - point
    r = np.linalg.norm(to_centre)
    alpha = np.arccos(np.clip(to_centre @ direction / r, -1, 1))
    rho = np.arcsin(tables.radius_m / r)
    omega = 2 * np.pi * (1 - np.sqrt(1 - (tables.radius_m / r) ** 2))
    cosine = -(tables.orientation[j] @ to_centre) / r
    acceptance = np.interp(cosine, np.linspace(-1, 1, len(tables.acceptance)), tables.acceptance)
    prefactor = tables.area_m2[j] * acceptance / (np.pi * tables.radius_m ** 2) * omega / (np.pi ** 2 * rho ** 2)
    return r, alpha, rho, prefactor


def numpy_light_per_nm(tables, lam, w0, w2, r):
    """S eps g exp(-mu r) on the kernel's wavelength grid, in numpy."""
    grid = grid_of(tables)
    n = np.interp(lam, grid, tables.n_phase)
    return (w0 + w2 / n ** 2) / lam ** 2 * np.interp(lam, grid, tables.efficiency_g) * np.exp(
        -np.interp(lam, grid, tables.mu_per_m) * r), n


def numpy_sharp_charge(tables, point, direction, beta, w0, j):
    """Step 5 in numpy: the chord integral with scipy's adaptive quadrature."""
    from scipy.integrate import quad
    r, alpha, rho, prefactor = numpy_pair(tables, point, direction, j)

    def integrand(lam):
        light, n = numpy_light_per_nm(tables, lam, w0, -w0 / beta ** 2, r)
        theta = np.arccos(min(1 / (beta * n), 1.0))
        chord2 = rho ** 2 - (theta - alpha) ** 2
        return light * np.sqrt(chord2) / np.sin(theta) if chord2 > 0 else 0.0

    grid = grid_of(tables)
    value, _ = quad(integrand, grid[0], grid[-1], points=list(grid[1:-1:4]), limit=2000,
                    epsabs=0, epsrel=1e-11)
    return prefactor * value


def one_step(point, direction, beta=1.0, length=1e-3, photons=1e4, kappa=None, start_ns=0.0):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return lh.SpectralLightElements(
        np.asarray(point, float)[None] - 0.5 * length * d[None], d[None], np.array([length]),
        np.array([photons]), np.array([-photons / beta ** 2]), np.array([beta]), np.array([start_ns]),
        np.array([start_ns + length / (beta * 0.299792458)]), np.zeros(1, int), np.zeros(1, int),
        cone_model="spectral", direction_kappa=None if kappa is None else np.array([float(kappa)]))


def test_wavelength_of_phase_index_inverts_the_table():
    n = np.array([1.36, 1.35, 1.345, 1.34, 1.33])
    for value in (1.37, 1.36, 1.3475, 1.341, 1.33, 1.2):
        expected = np.interp(value, n[::-1], (400.0 + 5.0 * np.arange(5))[::-1])
        assert light_numba.wavelength_of_phase_index(n_table=n, lambda0_nm=400.0, step_nm=5.0,
                                                      n=value) == pytest.approx(expected, abs=1e-12)


def test_bessel_i0_scaled():
    from scipy.special import i0e
    for low, high, rtol in ((0.0, 15.0, 1.4e-15), (15.0, 100.0, 4.1e-11), (100.0, 1e7, 1e-15)):
        z = np.linspace(low, high, 3001)
        ours = np.array([cone_numba.bessel_i0_scaled(x) for x in z])
        np.testing.assert_allclose(ours, i0e(z), rtol=rtol, atol=0)


def test_spread_cone_density_against_numpy():
    """p(alpha): the mean of the vMF density of the axis over the azimuth of the cone;
    unit integral over the sphere; a Gaussian of variance 1/kappa across the cone."""
    phi = (np.arange(4000) + 0.5) * 2 * np.pi / 4000
    for kappa, theta in ((0.5, 0.3), (20.0, 0.72), (3e3, 1.2)):
        for alpha in (0.0, 0.5 * theta, theta, theta + 2 / np.sqrt(kappa), 2.5):
            cos_du = np.cos(alpha) * np.cos(theta) + np.sin(alpha) * np.sin(theta) * np.cos(phi)
            reference = np.mean(kappa / (2 * np.pi * (1 - np.exp(-2 * kappa))) * np.exp(kappa * (cos_du - 1)))
            assert cone_numba.spread_cone_density(kappa, alpha, theta) == pytest.approx(reference, rel=1e-10)
        alpha = np.linspace(0, np.pi, 400001)
        density = np.array([cone_numba.spread_cone_density(kappa, a, theta) for a in alpha])
        assert np.trapezoid(2 * np.pi * np.sin(alpha) * density, alpha) == pytest.approx(1.0, rel=1e-6)
    kappa, theta = 1e6, 0.7
    gaussian = np.sqrt(kappa / (2 * np.pi)) / (2 * np.pi * np.sin(theta))
    assert cone_numba.spread_cone_density(kappa, theta, theta) == pytest.approx(gaussian, rel=1e-5)


def test_spread_cone_cap_mean_against_a_dense_cap():
    x, w = np.polynomial.legendre.leggauss(6)
    for kappa, alpha, theta, rho in ((50.0, 0.7, 0.72, 0.01), (2e3, 0.74, 0.72, 0.02)):
        a = rho * np.sqrt((np.arange(400) + 0.5) / 400)
        phi = (np.arange(400) + 0.5) * 2 * np.pi / 400
        cos_psi = (np.cos(alpha) * np.cos(a)[:, None]
                   + np.sin(alpha) * np.sin(a)[:, None] * np.cos(phi)[None, :])
        psi = np.arccos(np.clip(cos_psi, -1, 1))
        dense = np.mean([[cone_numba.spread_cone_density(kappa, v, theta) for v in row] for row in psi])
        mean = cone_numba.spread_cone_cap_mean(kappa=kappa, alpha=alpha, theta=theta, rho=rho,
                                                 cap_nodes=x, cap_weights=w)
        assert mean == pytest.approx(dense, rel=2e-5)


def test_smeared_chord_against_the_integral():
    """c(x, y) = int sqrt(1 - t^2) N(t - x; y) dt from the table, against the integral;
    the sharp chord below the first row; every row integrates to pi/2."""
    band = CapBand()
    table = band_table(band)
    t = np.linspace(-1, 1, 400001)
    for y in (0.012, 0.05, 0.3, 1.0, 3.5):
        for x in (0.0, 0.3, 0.9, 1.0, 1.2, 2.0):
            exact = np.trapezoid(np.sqrt(1 - t * t) * np.exp(-0.5 * ((t - x) / y) ** 2)
                                 / (y * np.sqrt(2 * np.pi)), t)
            value = cone_numba.smeared_chord(table=table.values, y0=table.y0, log_step=table.log_step,
                                               x_over_sigmas=band.x_over_sigmas, x=x, y=y)
            assert value == pytest.approx(exact, abs=1e-4)
    assert cone_numba.smeared_chord(table=table.values, y0=table.y0, log_step=table.log_step,
                                      x_over_sigmas=band.x_over_sigmas, x=0.6, y=0.001) == pytest.approx(0.8)
    for i, row in enumerate(table.values):
        y = table.y0 * np.exp(i * table.log_step)
        x = np.linspace(0, 1 + band.x_over_sigmas * y, band.cols)
        assert 2 * np.trapezoid(row, x) == pytest.approx(np.pi / 2, rel=1e-9)


def test_entry_factor():
    """g(x) = mean of exp(mu s), s with density 2 s / R^2 on [0, R]; g -> 1 + 2x/3."""
    s = (np.arange(200000) + 0.5) / 200000
    for x in (0.01, 0.3, 2.0):
        assert entry_factor(np.array(x)) == pytest.approx(np.mean(2 * s * np.exp(x * s)) * 1.0, rel=1e-8)
    x = 1e-3
    assert (entry_factor(np.array(x)) - 1) / (2 * x / 3) == pytest.approx(1.0, abs=1e-3)


def test_bins_split_by_the_entry_depth():
    """add_to_bins against sampling the entry depth s (density 2s/R^2)."""
    radius, speed, width = 0.216, 0.22, 1.0
    clock = light_numba.Clock(origin_ns=np.zeros(1), first_edge_ns=-2.0, bin_width_ns=width, bins=8)
    s = radius * np.sqrt((np.arange(100000) + 0.5) / 100000)
    for r in (1.05, 1.2, 1.5):
        bins = np.zeros((1, 8))
        light_numba.add_to_bins(bins, 0, light=1.0, t_emit_ns=0.0, r_m=r, group_speed=speed, radius_m=radius,
                                 clock=clock)
        arrival = r / speed - s / speed
        reference = np.histogram(arrival, bins=-2.0 + width * np.arange(9))[0] / len(s)
        np.testing.assert_allclose(bins[0], reference, atol=1e-4)


def test_sharp_ring_against_numpy():
    """One short step and OMs across its cone band at 2-60 m: the kernel against the
    chord integral of the docstring done by scipy, and the bins hold the charge. The ring
    is taken at every distance; the rays near an OM are in ``tests/test_near_ring.py``."""
    alphas = np.radians([41.0, 41.5, 41.9, 42.3, 42.6])
    positions = np.concatenate([om_on_cone(r, a) for r in (2.0, 10.0, 60.0) for a in alphas])
    kernel = ring_kernel(positions, np.tile([0., 0., -1.], (len(positions), 1)))
    edges = np.arange(-20., 400., 2.)
    step = one_step([0., 0., 0.], [0., 0., 1.])
    charge, bins, _ = direct_ring(kernel, step, np.zeros(len(positions)), edges,
                                  config=RingConfig(pair_tolerance_pe=0.0, near_radii=0.0))
    tables = ring_tables(kernel, RingConfig())
    reference = np.array([numpy_sharp_charge(tables, np.zeros(3), np.array([0., 0., 1.]), 1.0, 1e4, j)
                          for j in range(len(positions))])
    assert np.count_nonzero(reference) >= 12
    np.testing.assert_allclose(charge, reference, rtol=1e-3, atol=1e-6 * reference.max())
    np.testing.assert_allclose(bins.sum(axis=1), charge, rtol=1e-12)


def test_far_step_is_the_central_ray():
    """Far from the OM (rho -> 0) the ring is the central-ray formula
    Q = S(l*) / (2 pi |d cos(theta)/d l|) A a eps g exp(-mu r) / r^2 with theta(l*) = alpha."""
    medium_ = linear_medium()
    alpha = np.radians(41.8)
    distance = 400.0
    kernel = ring_kernel(om_on_cone(distance, alpha), [[0., 0., -1.]], medium_=medium_,
                         efficiency=lambda w: 0.25 + 0 * np.asarray(w, float), edges=np.arange(0., 3000., 5.))
    beta, photons = 1.0, 1e6
    charge = direct_ring(kernel, one_step([0., 0., 0.], [0., 0., 1.], beta=beta, photons=photons),
                         np.zeros(1), kernel.config.relative_time_edges_ns, config=RingConfig())[0]
    tables = ring_tables(kernel, RingConfig())
    # closed form: n linear in lambda, cos(theta) = 1/(beta n)
    n_star = 1 / (beta * np.cos(alpha))
    lam = np.array([350., 610.])
    slope = (1.333 - 1.352) / (610. - 350.)
    lam_star = 350. + (n_star - 1.352) / slope
    d_cos_d_lam = abs(slope) / (beta * n_star ** 2)
    light = photons * (1 - 1 / (beta * n_star) ** 2) / lam_star ** 2
    mu, radius = 0.003, tables.radius_m
    cosine = -(tables.orientation[0] @ tables.position_m[0]) / distance
    acceptance = np.interp(cosine, np.linspace(-1, 1, len(tables.acceptance)), tables.acceptance)
    closed = (light / (2 * np.pi * d_cos_d_lam) * tables.area_m2[0] * acceptance * 0.25
              * entry_factor(np.array(mu * radius)) * np.exp(-mu * distance) / distance ** 2)
    assert lam[0] < lam_star < lam[1]
    assert charge[0] == pytest.approx(closed, rel=1e-3)


def test_large_kappa_is_the_sharp_ring():
    """kappa -> inf: the narrow-spread ring (chord table) equals the sharp ring."""
    alphas = np.radians([41.2, 41.8, 42.4])
    positions = np.concatenate([om_on_cone(r, a) for r in (5.0, 40.0) for a in alphas])
    kernel = ring_kernel(positions, np.tile([0., 0., -1.], (len(positions), 1)))
    edges = kernel.config.relative_time_edges_ns
    config = RingConfig(pair_tolerance_pe=0.0)
    sharp = direct_ring(kernel, one_step([0., 0., 0.], [0., 0., 1.]), np.zeros(len(positions)), edges,
                        config=config)
    spread = direct_ring(kernel, one_step([0., 0., 0.], [0., 0., 1.], kappa=1e14), np.zeros(len(positions)),
                         edges, config=config)
    assert step_spread_angles(one_step([0., 0., 0.], [0., 0., 1.], kappa=1e14)).sigma_rad[0] < 1e-6
    np.testing.assert_allclose(spread.charge_pe, sharp.charge_pe, rtol=1e-6)
    np.testing.assert_allclose(spread.bins_pe, sharp.bins_pe, rtol=1e-6, atol=1e-6 * sharp.charge_pe.max())


def test_spread_ring_against_numpy():
    """A spread step: the kernel against the cap mean of the exact density p(alpha),
    integrated over 1000 wavelengths and 32 x 64 points of the cap in numpy.

    Measured on the OMs above 1e-3 of the brightest:

    * narrow spread (kappa 1e5, chord table) on the cone at beta = 1: 7.0e-4;
    * wide spreads (cap mean in sub-bands) at beta = 1: 2.9e-3 (kappa 400), 4.0e-3 (40);
    * wide spreads at beta = 0.745, where beta n_min <= 1 and only part of the spectrum
      radiates (the slow-step branch, wavelength by wavelength): 1.8e-3 (kappa 400),
      5.7e-3 (40).

    A narrow spread near the threshold is left to test_large_kappa_is_the_sharp_ring:
    32 x 64 points do not resolve its band."""
    from scipy.special import i0e
    u = (np.arange(32) + 0.5) / 32
    phi = (np.arange(64) + 0.5) * 2 * np.pi / 64
    cases = ((1e5, 1.0, (38.0, 41.8, 45.0), 2e-3), (400.0, 1.0, (38.0, 41.8, 45.0), 1e-2),
             (40.0, 1.0, (38.0, 41.8, 45.0), 1e-2), (400.0, 0.745, (2.0, 5.0, 9.0), 1e-2),
             (40.0, 0.745, (2.0, 5.0, 9.0), 1e-2))
    for kappa, beta, alphas_deg, rtol in cases:
        positions = np.concatenate([om_on_cone(r, np.radians(a)) for r in (8.0, 30.0) for a in alphas_deg])
        kernel = ring_kernel(positions, np.tile([0., 0., -1.], (len(positions), 1)))
        tables = ring_tables(kernel, RingConfig())
        grid = grid_of(tables)
        fine = np.linspace(grid[0], grid[-1], 1001)
        lam = 0.5 * (fine[1:] + fine[:-1])
        step = one_step([0., 0., 0.], [0., 0., 1.], beta=beta, kappa=kappa)
        charge = direct_ring(kernel, step, np.zeros(len(positions)), kernel.config.relative_time_edges_ns,
                             config=RingConfig(pair_tolerance_pe=0.0)).charge_pe
        reference = np.zeros(len(positions))
        for j in range(len(positions)):
            r, alpha, rho, prefactor = numpy_pair(tables, np.zeros(3), np.array([0., 0., 1.]), j)
            light, n = numpy_light_per_nm(tables, lam, 1e4, -1e4 / beta ** 2, r)
            theta = np.arccos(np.minimum(1 / (beta * n), 1))
            a = rho * np.sqrt(u)
            cos_psi = (np.cos(alpha) * np.cos(a)[:, None]
                       + np.sin(alpha) * np.sin(a)[:, None] * np.cos(phi)[None, :])
            psi = np.arccos(np.clip(cos_psi, -1, 1))[..., None]
            density = (kappa / (2 * np.pi * -np.expm1(-2 * kappa)) * np.exp(-kappa * (1 - np.cos(psi - theta)))
                       * i0e(kappa * np.sin(psi) * np.sin(theta)))
            cap_mean = density.mean(axis=(0, 1))
            reference[j] = prefactor * np.pi ** 2 * rho ** 2 * np.sum(
                np.where(beta * n > 1, light * cap_mean, 0.0) * np.diff(fine))
        bright = reference > 1e-3 * reference.max()
        assert bright.sum() >= 2
        np.testing.assert_allclose(charge[bright], reference[bright], rtol=rtol)


def test_cutting_a_step_into_pieces_keeps_the_charge():
    """A step of 7 cm cut into pieces of 1.75 cm (4 pieces), the same step split at 3 cm
    into 2 x 1.5 cm and 2 x 2 cm, and the step in pieces of 1 mm give the same charge:
    a piece is a point emitter (step 1). Measured against the 1 mm pieces: at most 2.4e-4
    (4 pieces) and 1.8e-4 (split), at OMs 1-20 m away; tolerance 5e-4."""
    positions = np.concatenate([om_on_cone(r, np.radians(a)) for r in (1.0, 3.0, 20.0) for a in (41.5, 42.0)])
    kernel = ring_kernel(positions, np.tile([0., 0., -1.], (len(positions), 1)))
    whole = one_step([0., 0., 0.035], [0., 0., 1.], length=0.07, photons=7e4)
    config = RingConfig(pair_tolerance_pe=0.0)
    edges = kernel.config.relative_time_edges_ns
    origins = np.zeros(len(positions))
    a = direct_ring(kernel, whole, origins, edges, config=config)
    b = direct_ring(kernel, split_of(whole, 0.03), origins, edges, config=config)
    fine = direct_ring(kernel, whole, origins, edges, config=replace(config, piece_m=1e-3))
    assert a.charge_pe.min() > 0
    np.testing.assert_allclose(b.charge_pe, fine.charge_pe, rtol=5e-4)
    np.testing.assert_allclose(a.charge_pe, fine.charge_pe, rtol=5e-4)
    np.testing.assert_allclose(b.bins_pe.sum(axis=1), b.charge_pe, rtol=1e-12)


def split_of(step, at_m):
    """A single step cut at ``at_m`` from its start into two steps; light and time in
    proportion to the length."""
    length = step.length_m[0]
    fraction = at_m / length
    cut_ns = step.start_ns[0] + fraction * (step.end_ns[0] - step.start_ns[0])
    starts = np.stack([step.start_m[0], step.start_m[0] + at_m * step.direction[0]])
    share = np.array([fraction, 1.0 - fraction])
    return lh.SpectralLightElements(
        starts, np.repeat(step.direction, 2, axis=0), np.array([at_m, length - at_m]), share * step.coefficient0[0],
        share * step.coefficient2[0], np.repeat(step.beta, 2), np.array([step.start_ns[0], cut_ns]),
        np.array([cut_ns, step.end_ns[0]]), np.zeros(2, int), np.zeros(2, int), cone_model="spectral")


def test_a_step_below_the_threshold_gives_no_light():
    """beta n_max <= 1: no Cherenkov light, no pair evaluated."""
    kernel = ring_kernel(om_on_cone(3.0, np.radians(5.0)), [[0., 0., -1.]])
    beta = 0.99 / 1.352
    light = direct_ring(kernel, one_step([0., 0., 0.], [0., 0., 1.], beta=beta), np.zeros(1),
                        kernel.config.relative_time_edges_ns, config=RingConfig(pair_tolerance_pe=0.0))
    assert light.charge_pe[0] == 0.0 and light.metadata["pairs"] == 0
    spread = direct_ring(kernel, one_step([0., 0., 0.], [0., 0., 1.], beta=beta, kappa=40.0), np.zeros(1),
                         kernel.config.relative_time_edges_ns, config=RingConfig(pair_tolerance_pe=0.0))
    assert spread.charge_pe[0] == 0.0 and spread.metadata["pairs"] == 0


def test_a_point_inside_a_sphere_gives_that_om_no_light():
    """An emission point inside an OM sphere (r <= 1.0001 R) gives no direct light to
    that OM; the other OM still sees the step."""
    positions = [[0.0, 0.0, 0.1], om_on_cone(5.0, np.radians(41.8))[0]]
    kernel = ring_kernel(positions, np.tile([0., 0., -1.], (2, 1)))
    for kappa in (None, 400.0):
        light = direct_ring(kernel, one_step([0., 0., 0.], [0., 0., 1.], kappa=kappa), np.zeros(2),
                            kernel.config.relative_time_edges_ns, config=RingConfig(pair_tolerance_pe=0.0))
        assert light.charge_pe[0] == 0.0 and light.charge_pe[1] > 0.0


def test_the_bound_of_a_pair_is_above_its_charge():
    """Step 8: the bound of a pair is at least its charge, at every angle across the band and
    at 2-60 m: sharp, narrow spread (per wavelength, kappa 1e5) and wide spread (sub-bands,
    kappa 400)."""
    from lighthit._direct_ring_numba import Pair, Piece, Sums, sharp_pair
    from lighthit.direct_ring import ring_numerics
    alphas = np.radians(np.linspace(40.5, 43.0, 11))
    positions = np.concatenate([om_on_cone(r, a) for r in (2.0, 10.0, 60.0) for a in alphas])
    kernel = ring_kernel(positions, np.tile([0., 0., -1.], (len(positions), 1)))
    tables = ring_tables(kernel, RingConfig())
    clock = light_numba.Clock(origin_ns=np.zeros(len(positions)), first_edge_ns=-20.0, bin_width_ns=5.0, bins=64)
    exact = ring_numerics(RingConfig(pair_tolerance_pe=0.0))
    skip_all = ring_numerics(RingConfig(pair_tolerance_pe=1e30))
    theta_min = np.arccos(1.0 / tables.n_phase_min)
    theta_max = np.arccos(1.0 / tables.n_phase_max)
    theta_mid = 0.5 * (theta_min + theta_max)
    checked = 0
    for kappa, ratio in ((0.0, None), (1e5, None), (400.0, None)):
        sigma = float(step_spread_angles(one_step([0, 0, 0], [0, 0, 1], kappa=kappa or None)).sigma_rad[0])
        peak = (cone_numba.spread_peak_density(kappa=kappa, sigma=sigma, theta_mid=theta_mid, peak_margin=1.2)
                if kappa else 0.0)
        low = max(theta_min - 5.0 * sigma, 0.0) if kappa else theta_min
        piece = Piece(beta=1.0, theta_min=low, sigma_rad=sigma, kappa=kappa, peak_density=peak, w0=1e4, w2=-1e4,
                      t_emit_ns=0.0)
        for j in range(len(positions)):
            r, alpha, rho, prefactor = numpy_pair(tables, np.zeros(3), np.array([0., 0., 1.]), j)
            if ratio is not None and abs(alpha - ratio) > rho:
                continue
            pair = Pair(om=j, r_m=r, alpha_rad=alpha, rho_rad=rho, prefactor=prefactor)
            sums = [Sums(charge=np.zeros(len(positions)), bins=np.zeros((len(positions), 64)),
                         skipped=np.zeros(len(positions))) for _ in range(2)]
            for numerics, total in zip((exact, skip_all), sums):
                if kappa:
                    cone_numba.spread_pair(pair=pair, piece=piece, tables=tables, clock=clock, numerics=numerics,
                                           breaks=np.empty(len(tables.knots_nm) + 6), sums=total)
                else:
                    sharp_pair(pair=pair, piece=piece, tables=tables, clock=clock, numerics=numerics, sums=total)
            charge, bound = sums[0].charge[j], sums[1].skipped[j]
            if charge > 0:
                checked += 1
                assert bound >= charge, (kappa, j, bound / charge)
    assert checked >= 40


def test_sub_band_bound_takes_the_band_edge_nearest_to_the_cap():
    """The wide-spread bound covers a band whose light sits in the sub-band at its edge.

    An OM just outside a band 0.70-0.77 rad: the angle to the middle cone (0.735 rad)
    gave a bound 10.5 times below this charge; the nearest edge (0.77 rad) bounds it.
    """
    from lighthit._ring_light_numba import Pair, Piece
    kappa, rho, alpha, theta_low, theta_high, light_all = 1e4, 0.02, 0.80, 0.70, 0.77, 3.0
    nodes, weights = np.polynomial.legendre.leggauss(8)
    pair = Pair(om=0, r_m=10.0, alpha_rad=alpha, rho_rad=rho, prefactor=1.0)
    piece = Piece(beta=1.0, theta_min=theta_low, sigma_rad=0.01, kappa=kappa,
                  peak_density=cone_numba.vmf_normalisation(kappa), w0=2.0, w2=-2.0, t_emit_ns=0.0)
    p_edge = cone_numba.spread_cone_cap_mean(kappa=kappa, alpha=alpha, theta=theta_high, rho=rho, cap_nodes=nodes,
                                             cap_weights=weights)
    charge = np.pi ** 2 * rho ** 2 * p_edge * piece.w0 * light_all
    bound = cone_numba.sub_band_pair_bound(pair=pair, piece=piece, light_all=light_all, theta_low=theta_low,
                                           theta_high=theta_high)
    assert bound >= charge


def test_sub_band_bound_covers_a_positive_w2():
    """A light coefficient w2 > 0 adds w2 L2 <= w2 L0 (L2 has 1/n^2 <= 1 inside), and the bound covers it."""
    from lighthit._ring_light_numba import Pair, Piece
    pair = Pair(om=0, r_m=10.0, alpha_rad=0.7, rho_rad=0.02, prefactor=1.0)
    piece = Piece(beta=1.0, theta_min=0.7, sigma_rad=0.05, kappa=400.0, peak_density=0.5, w0=2.0, w2=1.0,
                  t_emit_ns=0.0)
    light0, light2 = 3.0, 3.0 / 1.33 ** 2
    charge = np.pi ** 2 * 0.02 ** 2 * piece.peak_density * (piece.w0 * light0 + piece.w2 * light2)
    bound = cone_numba.sub_band_pair_bound(pair=pair, piece=piece, light_all=light0, theta_low=0.68,
                                           theta_high=0.72)
    assert bound >= charge


def test_reach_of_a_spread_step():
    """The reach is where the bound of a pair, scale times cap_light(r), falls to the
    tolerance: above it at one table step less, at or below it at the reach."""
    kernel = ring_kernel(om_on_cone(10.0, 0.7), [[0., 0., -1.]])
    tables = ring_tables(kernel, RingConfig())
    light, dr, radius = tables.sub_band_light0, tables.sub_band_dr_m, tables.radius_m
    for scale, tolerance in ((1e-2, 1e-9), (1e2, 1e-9), (1e-6, 1e-9)):
        reach = cone_numba.reach_of_spread_step(scale=scale, radius_m=radius, sub_light=light, dr_m=dr,
                                                pair_tolerance_pe=tolerance)
        bound = lambda r: scale * cone_numba.cap_light(r_m=r, radius_m=radius, sub_light=light, dr_m=dr)
        if reach > radius:
            assert bound(reach) <= tolerance < bound(reach - dr)
        else:
            assert bound(radius) <= tolerance


def test_the_reach_cuts_the_string_search():
    """candidate_oms with r_cut_m keeps every OM of the uncut search within r_cut_m of the
    point, and no OM outside the box the cut makes: r_cut_m plus STRING_MARGIN_M in height,
    r_cut_m plus twice the offset of the string across."""
    rng = np.random.default_rng(3)
    strings = rng.uniform(-40, 40, size=(5, 2))
    heights = np.arange(-60., 61., 5.)
    positions = np.array([[x + rng.normal(0, 0.3), y + rng.normal(0, 0.3), z] for x, y in strings for z in heights])
    ids = {"string_id": np.repeat(np.arange(len(strings)), len(heights))}
    kernel = kernel_with(positions, np.tile([0., 0., -1.], (len(positions), 1)), ids)
    tables = ring_tables(kernel, RingConfig())
    point, direction = np.array([1.0, -2.0, 3.0]), np.array([0.3, 0.2, 0.93]) / np.linalg.norm([0.3, 0.2, 0.93])
    theta_min, theta_max = 0.2, 1.2
    found = {}
    for r_cut in (np.inf, 25.0, 8.0):
        candidates = np.zeros(len(positions), np.int64)
        count = strings_numba.candidate_oms(point_m=point, direction=direction, theta_min=theta_min,
                                            theta_max=theta_max, radius_m=tables.radius_m, tables=tables,
                                            candidates=candidates, heights=np.empty(6), r_cut_m=r_cut)
        found[r_cut] = set(candidates[:count].tolist())
    distance = np.linalg.norm(positions - point, axis=1)
    across = np.linalg.norm(positions[:, :2] - point[:2], axis=1)
    height = np.abs(positions[:, 2] - point[2])
    offset = tables.string_offset_m.max()
    for r_cut in (25.0, 8.0):
        assert {j for j in found[np.inf] if distance[j] <= r_cut} <= found[r_cut]
        assert all(height[j] <= r_cut + strings_numba.STRING_MARGIN_M and across[j] <= r_cut + 2 * offset
                   for j in found[r_cut])
        assert len(found[r_cut]) < len(found[np.inf])


def test_sub_band_tables_against_a_dense_sum():
    """L_0k(r), L_2k(r) of step 7 against a trapezoid over 0.005 nm of the same tables; the
    last row of L_0 is the sum over the bands; n_k and the group speed are light-weighted
    means inside each band. Measured: at most 3.3e-7; tolerance 1e-6."""
    from lighthit.direct_ring import medium_on_grid, sub_band_tables
    kernel = ring_kernel(om_on_cone(10.0, 0.7), [[0., 0., -1.]])
    config = RingConfig(spread_subbands=4, spread_dr_m=10.0, spread_r_max_m=100.0)
    grid = medium_on_grid(kernel, config, radius_m=0.216)
    bands = sub_band_tables(grid, config)
    edges = np.linspace(grid.wavelength_nm[0], grid.wavelength_nm[-1], 5)
    r = 10.0 * np.arange(11)
    for k in range(4):
        lam = np.linspace(edges[k], edges[k + 1], int((edges[k + 1] - edges[k]) / 0.005) + 1)
        n = np.interp(lam, grid.wavelength_nm, grid.n)
        n_group = np.interp(lam, grid.wavelength_nm, grid.n_group)
        base = np.interp(lam, grid.wavelength_nm, grid.efficiency_g) / lam ** 2
        mu = np.interp(lam, grid.wavelength_nm, grid.mu_per_m)
        light0 = np.trapezoid(base * np.exp(-mu * r[:, None]), lam, axis=1)
        light2 = np.trapezoid(base / n ** 2 * np.exp(-mu * r[:, None]), lam, axis=1)
        np.testing.assert_allclose(bands.light0[k], light0, rtol=1e-6)
        np.testing.assert_allclose(bands.light2[k], light2, rtol=1e-6)
        assert bands.n[k] == pytest.approx(np.trapezoid(base * n, lam) / np.trapezoid(base, lam), rel=1e-8)
        assert bands.group_speed[k] == pytest.approx(
            0.299792458 * np.trapezoid(base, lam) / np.trapezoid(base * n_group, lam), rel=1e-8)
    np.testing.assert_allclose(bands.light0[-1], bands.light0[:-1].sum(axis=0), rtol=1e-14)


def test_acceptance_table_is_the_acceptance():
    """The acceptance table (step 3) on c in [-1, 1] against the acceptance of the OMs:
    0.3 + 0.7 (1 + c)/2 is linear in c, so the degree-6 Legendre series of the kernel holds
    it exactly. Measured: 4.7e-13; tolerance 1e-10."""
    from lighthit.direct_ring import acceptance_table
    kernel = ring_kernel(om_on_cone(10.0, 0.7), [[0., 0., -1.]])
    table = acceptance_table(kernel, 201)
    cosine = np.linspace(-1.0, 1.0, 201)
    np.testing.assert_allclose(table, 0.3 + 0.35 * (1 + cosine), atol=1e-10)
    assert light_numba.acceptance_at(table, 0.25) == pytest.approx(0.3 + 0.35 * 1.25, abs=1e-10)


def test_bins_narrower_than_the_entry_time_are_refused():
    """Step 6 moves the light that enters early to the bin before: a bin must be at least
    R n_g,max / c wide, 0.216 m x 1.40 / c = 1.0087 ns here."""
    from lighthit.direct_ring import entry_time_ns, require_ring
    kernel = ring_kernel(om_on_cone(10.0, 0.7), [[0., 0., -1.]], edges=np.arange(0., 50., 0.5))
    assert entry_time_ns(kernel, 0.216) == pytest.approx(0.216 * 1.40 / 0.299792458, rel=1e-12)
    with pytest.raises(ValueError, match="time bins of 0.5 ns, below the 1.0087 ns"):
        require_ring(kernel)
    with pytest.raises(ValueError, match="below the 1.0087 ns"):
        direct_ring(kernel, one_step([0., 0., 0.], [0., 0., 1.]), np.zeros(1), np.arange(0., 50., 0.5))
    wide = ring_kernel(om_on_cone(10.0, 0.7), [[0., 0., -1.]], edges=np.arange(0., 50., 1.01))
    require_ring(wide)


def test_ring_spectrum_integrates_to_the_charge():
    positions = om_on_cone(10.0, np.radians(41.8))
    kernel = ring_kernel(positions, [[0., 0., -1.]])
    tables = ring_tables(kernel, RingConfig())
    spectrum = ring_spectrum(tables, point_m=np.zeros(3), direction=np.array([0., 0., 1.]), beta=1.0,
                             om_index=0, light_coefficient=1e4, wavelengths=4001)
    charge = direct_ring(kernel, one_step([0., 0., 0.], [0., 0., 1.]), np.zeros(1),
                         kernel.config.relative_time_edges_ns, config=RingConfig(pair_tolerance_pe=0.0))
    assert np.trapezoid(spectrum.charge_per_nm, spectrum.wavelength_nm) == pytest.approx(charge.charge_pe[0],
                                                                                         rel=1e-3)


def test_strings_of_different_clusters_are_never_merged():
    """One vertical line per (cluster, string), whatever numbers and names the detector uses."""
    from types import SimpleNamespace
    from lighthit.direct_ring import string_lines
    positions = np.array([[0., 0., 0.], [0., 0., 15.], [60., 0., 0.]])
    for identifiers in (dict(cluster_id=[1, 1, 2], string_id=[100001, 100001, 1]),
                        dict(cluster=[1, 1, 2], string=[3, 3, 3]),
                        dict(cluster_id=["north", "north", "south"], string_id=[1, 1, 1])):
        lines = string_lines(SimpleNamespace(identifiers=identifiers), positions)
        assert lines.count.tolist() == [2, 1]
