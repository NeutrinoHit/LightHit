"""Direct-ring order 0 (lighthit.direct_ring) and emission cells (lighthit.emission_cells)."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")
from lighthit.direct_ring import RingConfig, direct_ring, ring_tables  # noqa: E402
from lighthit.emission_cells import EmissionCells, merge  # noqa: E402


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
    assert ring_tables(every_om, RingConfig()).s_count.max() == 1
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert a[0].sum() > 0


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


def test_cells_keep_the_spectrum_and_mean_direction():
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([0., 0., 0.], [0.3, 0.2, 0.93], 0.),
                                         charged_track_length_m=200., elements=4000, seed=7)
    e = shower.elements
    merged, info = merge(e, EmissionCells(min_fraction=1e-3))
    assert info["cells"] < len(e) and sum(info["per_level"]) == info["cells"]
    np.testing.assert_allclose(merged.coefficient0.sum(), e.coefficient0.sum(), rtol=1e-12)
    np.testing.assert_allclose(merged.coefficient2.sum(), e.coefficient2.sum(), rtol=1e-12)
    mean = lambda x: np.sum(x.coefficient0[:, None] * x.direction, axis=0) / x.coefficient0.sum()
    np.testing.assert_allclose(mean(merged), mean(e), atol=1e-3)


def test_cells_are_the_default():
    from lighthit.shower import ShowerConfig
    assert ShowerConfig().cells == EmissionCells()
    assert ShowerConfig(cells=None).cells is None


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


def test_cells_carry_the_spread_inside_the_steps():
    """One step whose chord is shorter than its path: the stencil of its cell holds the
    von Mises-Fisher moments of the spread (mean r' d, transverse second moment r'/kappa)."""
    from lighthit.emission_cells import cell_sums, merge_sums
    from lighthit.g4_source import STEP_SPREAD
    from lighthit.vmf import moments
    d = np.array([[0.3, -0.2, 0.93]]) / np.linalg.norm([0.3, -0.2, 0.93])
    ratio = np.array([0.97])
    step = lh.SpectralLightElements(np.zeros((1, 3)), d, np.array([0.01]), np.array([1.0]),
                                    np.array([-1.0]), np.array([1.0]), np.zeros(1),
                                    np.array([0.0334]), np.zeros(1, np.int64), np.zeros(1, np.int64),
                                    1.35, None, "spectral", STEP_SPREAD.kappa(ratio))
    b = moments(STEP_SPREAD.kappa(ratio))[1][0]
    for merged, _ in (merge(step, EmissionCells(min_fraction=1e-9)),
                      merge_sums(cell_sums(step), EmissionCells(min_fraction=1e-9))):
        assert len(merged) == 4
        assert merged.coefficient0.sum() == pytest.approx(1.0, rel=1e-14)
        mean = (merged.coefficient0[:, None] * merged.direction).sum(0)
        np.testing.assert_allclose(mean / np.linalg.norm(mean), d[0], atol=1e-12)
        e1 = np.cross(d[0], [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
        second = (merged.coefficient0 * (merged.direction @ e1) ** 2).sum()
        # the stencil directions are normalised: their transverse moment is 2b/(1 + 2b) per axis
        assert second == pytest.approx(b / (1 + 2 * b), rel=1e-7)
    # a sharp step stays one element
    straight = replace(step, direction_kappa=None)
    assert len(merge(straight, EmissionCells(min_fraction=1e-9))[0]) == 1


def test_sampled_peak_of_the_spread_cone_is_within_the_margin():
    """The peak of the cone's direction density, sampled at PEAK_SAMPLES_SIGMA about the cone
    and multiplied by spread_peak_margin, bounds the density everywhere."""
    from lighthit import vmf
    from lighthit._direct_ring_numba import PEAK_SAMPLES_SIGMA, spread_cone_density
    margin = RingConfig().spread_peak_margin
    for kappa in np.geomspace(0.5, 1e5, 12):
        sigma = np.sqrt(vmf.moments(kappa)[1])
        for theta in np.linspace(0.05, 1.4, 8):
            sampled = max(spread_cone_density(kappa, min(max(theta + f * sigma, 0.0), np.pi), theta)
                          for f in PEAK_SAMPLES_SIGMA)
            alpha = np.linspace(max(theta - 6 * sigma, 0.0), min(theta + 6 * sigma, np.pi), 2001)
            peak = max(spread_cone_density(kappa, a, theta) for a in alpha)
            assert peak <= margin * sampled


# ---------------------------------------------------------------------------
# The formulas of the kernel against plain numpy (rule 10) and their limits
# ---------------------------------------------------------------------------

from lighthit import _direct_ring_numba as kernel_numba  # noqa: E402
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
    return tables.lam0 + tables.dlam * np.arange(len(tables.n))


def numpy_pair(tables, point, direction, j):
    """Step 3 in numpy: r, alpha, rho and the prefactor P."""
    to_centre = tables.pos[j] - point
    r = np.linalg.norm(to_centre)
    alpha = np.arccos(np.clip(to_centre @ direction / r, -1, 1))
    rho = np.arcsin(tables.R / r)
    omega = 2 * np.pi * (1 - np.sqrt(1 - (tables.R / r) ** 2))
    cosine = -(tables.ori[j] @ to_centre) / r
    acceptance = np.interp(cosine, np.linspace(-1, 1, len(tables.acc)), tables.acc)
    prefactor = tables.area[j] * acceptance / (np.pi * tables.R ** 2) * omega / (np.pi ** 2 * rho ** 2)
    return r, alpha, rho, prefactor


def numpy_light_per_nm(tables, lam, w0, w2, r):
    """S eps g exp(-mu r) on the kernel's wavelength grid, in numpy."""
    grid = grid_of(tables)
    n = np.interp(lam, grid, tables.n)
    return (w0 + w2 / n ** 2) / lam ** 2 * np.interp(lam, grid, tables.eg) * np.exp(
        -np.interp(lam, grid, tables.mu) * r), n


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
        assert kernel_numba.wavelength_of_phase_index(n_table=n, lambda0_nm=400.0, step_nm=5.0,
                                                      n=value) == pytest.approx(expected, abs=1e-12)


def test_bessel_i0_scaled():
    from scipy.special import i0e
    for low, high, rtol in ((0.0, 15.0, 1.4e-15), (15.0, 100.0, 4.1e-11), (100.0, 1e7, 1e-15)):
        z = np.linspace(low, high, 3001)
        ours = np.array([kernel_numba.bessel_i0_scaled(x) for x in z])
        np.testing.assert_allclose(ours, i0e(z), rtol=rtol, atol=0)


def test_spread_cone_density_against_numpy():
    """p(alpha): the mean of the vMF density of the axis over the azimuth of the cone;
    unit integral over the sphere; a Gaussian of variance 1/kappa across the cone."""
    phi = (np.arange(4000) + 0.5) * 2 * np.pi / 4000
    for kappa, theta in ((0.5, 0.3), (20.0, 0.72), (3e3, 1.2)):
        for alpha in (0.0, 0.5 * theta, theta, theta + 2 / np.sqrt(kappa), 2.5):
            cos_du = np.cos(alpha) * np.cos(theta) + np.sin(alpha) * np.sin(theta) * np.cos(phi)
            reference = np.mean(kappa / (2 * np.pi * (1 - np.exp(-2 * kappa))) * np.exp(kappa * (cos_du - 1)))
            assert kernel_numba.spread_cone_density(kappa, alpha, theta) == pytest.approx(reference, rel=1e-10)
        alpha = np.linspace(0, np.pi, 400001)
        density = np.array([kernel_numba.spread_cone_density(kappa, a, theta) for a in alpha])
        assert np.trapezoid(2 * np.pi * np.sin(alpha) * density, alpha) == pytest.approx(1.0, rel=1e-6)
    kappa, theta = 1e6, 0.7
    gaussian = np.sqrt(kappa / (2 * np.pi)) / (2 * np.pi * np.sin(theta))
    assert kernel_numba.spread_cone_density(kappa, theta, theta) == pytest.approx(gaussian, rel=1e-5)


def test_spread_cone_cap_mean_against_a_dense_cap():
    x, w = np.polynomial.legendre.leggauss(6)
    for kappa, alpha, theta, rho in ((50.0, 0.7, 0.72, 0.01), (2e3, 0.74, 0.72, 0.02)):
        a = rho * np.sqrt((np.arange(400) + 0.5) / 400)
        phi = (np.arange(400) + 0.5) * 2 * np.pi / 400
        cos_psi = (np.cos(alpha) * np.cos(a)[:, None]
                   + np.sin(alpha) * np.sin(a)[:, None] * np.cos(phi)[None, :])
        psi = np.arccos(np.clip(cos_psi, -1, 1))
        dense = np.mean([[kernel_numba.spread_cone_density(kappa, v, theta) for v in row] for row in psi])
        mean = kernel_numba.spread_cone_cap_mean(kappa=kappa, alpha=alpha, theta=theta, rho=rho,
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
            value = kernel_numba.smeared_chord(table=table.values, y0=table.y0, log_step=table.log_step,
                                               x_over_sigmas=band.x_over_sigmas, x=x, y=y)
            assert value == pytest.approx(exact, abs=1e-4)
    assert kernel_numba.smeared_chord(table=table.values, y0=table.y0, log_step=table.log_step,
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
    clock = kernel_numba.Clock(origin_ns=np.zeros(1), first_edge_ns=-2.0, bin_width_ns=width, bins=8)
    s = radius * np.sqrt((np.arange(100000) + 0.5) / 100000)
    for r in (1.05, 1.2, 1.5):
        bins = np.zeros((1, 8))
        kernel_numba.add_to_bins(bins, 0, light=1.0, t_emit_ns=0.0, r_m=r, group_speed=speed, radius_m=radius,
                                 clock=clock)
        arrival = r / speed - s / speed
        reference = np.histogram(arrival, bins=-2.0 + width * np.arange(9))[0] / len(s)
        np.testing.assert_allclose(bins[0], reference, atol=1e-4)


def test_sharp_ring_against_numpy():
    """One short step and OMs across its cone band at 2-60 m: the kernel against the
    chord integral of the docstring done by scipy, and the bins hold the charge."""
    alphas = np.radians([41.0, 41.5, 41.9, 42.3, 42.6])
    positions = np.concatenate([om_on_cone(r, a) for r in (2.0, 10.0, 60.0) for a in alphas])
    kernel = ring_kernel(positions, np.tile([0., 0., -1.], (len(positions), 1)))
    edges = np.arange(-20., 400., 1.)
    step = one_step([0., 0., 0.], [0., 0., 1.])
    charge, bins, _ = direct_ring(kernel, step, np.zeros(len(positions)), edges,
                                  config=RingConfig(pair_tolerance_pe=0.0))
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
    mu, radius = 0.003, tables.R
    acceptance = np.interp(-(tables.ori[0] @ tables.pos[0]) / distance, np.linspace(-1, 1, len(tables.acc)),
                           tables.acc)
    closed = (light / (2 * np.pi * d_cos_d_lam) * tables.area[0] * acceptance * 0.25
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

    Narrow spread (kappa 1e5, chord table) on the cone at beta = 1: measured 7e-4.
    Wide spreads (kappa 400 and 40, cap mean in sub-bands) at beta = 1 and near the
    threshold (beta = 0.751): measured at most 6e-3 on the OMs above 1e-3 of the
    brightest. A narrow spread near the threshold is left to
    test_large_kappa_is_the_sharp_ring: 32 x 64 points do not resolve its band."""
    from scipy.special import i0e
    u = (np.arange(32) + 0.5) / 32
    phi = (np.arange(64) + 0.5) * 2 * np.pi / 64
    cases = ((1e5, 1.0, (38.0, 41.8, 45.0), 2e-3), (400.0, 1.0, (38.0, 41.8, 45.0), 1e-2),
             (40.0, 1.0, (38.0, 41.8, 45.0), 1e-2), (400.0, 0.751, (2.0, 5.0, 9.0), 1e-2),
             (40.0, 0.751, (2.0, 5.0, 9.0), 1e-2))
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


def test_split_step_keeps_the_charge():
    """A step and its two halves give the same charge and bins."""
    positions = np.concatenate([om_on_cone(r, np.radians(a)) for r in (3.0, 20.0) for a in (41.5, 42.0)])
    kernel = ring_kernel(positions, np.tile([0., 0., -1.], (len(positions), 1)))
    whole = one_step([0., 0., 0.04], [0., 0., 1.], length=0.08, photons=8e4)
    halves = halves_of(whole)
    config = RingConfig(pair_tolerance_pe=0.0)
    edges = kernel.config.relative_time_edges_ns
    a = direct_ring(kernel, whole, np.zeros(len(positions)), edges, config=config)
    b = direct_ring(kernel, halves, np.zeros(len(positions)), edges, config=config)
    assert a.charge_pe.min() > 0
    np.testing.assert_allclose(b.charge_pe, a.charge_pe, rtol=1e-10)
    np.testing.assert_allclose(b.bins_pe, a.bins_pe, rtol=1e-10, atol=1e-12 * a.charge_pe.max())


def halves_of(step):
    """The two halves of a single step, each with half its light and time."""
    half = 0.5 * step.length_m[0]
    middle_ns = 0.5 * (step.start_ns[0] + step.end_ns[0])
    starts = np.stack([step.start_m[0], step.start_m[0] + half * step.direction[0]])
    return lh.SpectralLightElements(
        starts, np.repeat(step.direction, 2, axis=0), np.full(2, half), np.repeat(0.5 * step.coefficient0, 2),
        np.repeat(0.5 * step.coefficient2, 2), np.repeat(step.beta, 2),
        np.array([step.start_ns[0], middle_ns]), np.array([middle_ns, step.end_ns[0]]),
        np.zeros(2, int), np.zeros(2, int), cone_model="spectral")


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
