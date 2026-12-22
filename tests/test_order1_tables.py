"""Analytic checks of the order-1 tables of the glass: nodes, interpolation, time grid, band fold, geometry rows."""
import numpy as np
import pytest
from scipy.integrate import quad

from lighthit._receiver_first_lookup import path_width
from lighthit._receiver_geometry_fold import exponential_moments, fold_coefficients
from lighthit._receiver_geometry_lookup import unit_path_width
from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_first import first_entry_profile
from lighthit.receiver_first_adaptive import time_grid_error
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.receiver_first_fold import fold_first_entry
from lighthit.phase_functions import hg_phase_extremes
from lighthit.receiver_first_rows import (TimeMap, atlas_row, miss_path_extent, optical_tables,
                                          profile_at_times, row_direction, spectral_scale, time_map, time_primitive,
                                          window_average)
from lighthit.receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
from lighthit.receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig, geometry_path_width

WATER = synthetic_medium()
SURFACE = SphereSurface(0.216)
TABLES = dict(mut=np.array([WATER.extinction_per_m]), mus=np.array([WATER.scattering_per_m]),
              speed=np.array([WATER.speed_m_per_ns]), s0w=np.ones(1), s2w=np.zeros(1))


@pytest.fixture(scope="module")
def small_atlas():
    return FirstEntryAtlas.build(radii_m=np.array([2.0, 2.5]), surface=SURFACE, g=WATER.g, tables=TABLES,
                                 config=FirstEntryAtlasConfig(hit_nodes=5, miss_nodes=9, time_nodes=33,
                                                              path_nodes=32))


@pytest.mark.parametrize("branch", ["hit", "miss"])
def test_the_atlas_reads_its_rows_at_the_nodes(small_atlas, branch):
    # at a radial and angular row the interpolation weights are 0 and 1:
    # the lookup is the direct row, times the scale of its radius
    count = small_atlas.config.hit_nodes if branch == "hit" else small_atlas.config.miss_nodes
    R = small_atlas.radius_m
    u_grid = np.linspace(0.0, small_atlas.metadata["time_u_max"], small_atlas.config.time_nodes)
    for r in small_atlas.radii_m:
        for x in np.linspace(0.0, 1.0, count)[1:-1]:
            direction = row_direction(r=r, R=R, branch=branch, x=x)
            row = atlas_row(SURFACE, r=r, branch=branch, x=x, g=WATER.g, tables=small_atlas.tables,
                            config=small_atlas.config, u_grid=u_grid)
            scale = spectral_scale(r, R, small_atlas.tables)
            pencil = small_atlas.moments(r, direction.theta)
            np.testing.assert_allclose(pencil.charge, row.charge * scale[:, None], rtol=1e-9, atol=1e-30)


def test_interpolation_between_the_rows_is_within_the_stated_error():
    # FirstEntryAtlasConfig (scripts/order1_tables.py, section 2): the
    # defaults at radii e^0.05 apart read a pencil between the rows within
    # 1.8e-3 (hit), 1.6e-2 in the first miss cell next to the edge and
    # 2.2e-3 in the other miss cells
    radii = 3.0 * np.exp(np.array([0.0, 0.05]))
    atlas = FirstEntryAtlas.build(radii_m=radii, surface=SURFACE, g=WATER.g, tables=TABLES)
    R = atlas.radius_m
    r = float(np.sqrt(radii[0] * radii[1]))
    for branch, x, bound in [("hit", 0.5 / 32, 2e-3), ("miss", 0.5 / 96, 2e-2), ("miss", 38.5 / 96, 3e-3)]:
        theta = row_direction(r=r, R=R, branch=branch, x=x).theta
        extent = (np.nextafter(np.sqrt((r - R) * (r + R)), np.inf) if branch == "hit"
                  else miss_path_extent(r=r, R=R, g=WATER.g, tables=TABLES, relative=1e-8))
        profile = first_entry_profile(SURFACE, distance_m=r, direction_cosine=np.cos(theta), g=WATER.g,
                                      max_path_m=extent, path_nodes=256)
        reference = fold_first_entry(profile, extinction_per_m=TABLES["mut"], scattering_per_m=TABLES["mus"],
                                     speed_m_per_ns=TABLES["speed"], spectral_weights=[[1.0, 0.0]])
        charge = atlas.moments(r, theta).charge[0, 0]
        assert abs(charge / reference.charge[0, 0] - 1) < bound


def test_the_coarse_time_error_converges_as_a_quarter_panel_times_the_curvature():
    # e = sum |d(F - F_coarse)| -> H/4 int |F''| du for a smooth profile;
    # F = 1 - exp(-u) on [0, 4]: int |F''| = 1 - exp(-4)
    u = np.linspace(0.0, 4.0, 1025)
    profile = (1 - np.exp(-u))[None, None, :, None, None] * np.ones((1, 1, 1, 2, 10))
    expected = 1 - np.exp(-4.0)
    previous = None
    for stride in (8, 16, 32):
        panel = stride * (u[1] - u[0])
        error = time_grid_error(profile, stride)[0, 0, 0, 0]
        assert error / (panel / 4) == pytest.approx(expected, rel=2 * panel)
        if previous is not None:
            assert error / previous == pytest.approx(2.0, rel=0.05)
        previous = error


def test_exponential_moments_are_the_integrals():
    for z in (0.0, 1e-3, 0.5, 0.999, 1.0, 7.0):
        expected = [quad(lambda x, n=n: x ** n * np.exp(-z * x), 0.0, 1.0, epsabs=0.0, epsrel=1e-13)[0]
                    for n in range(4)]
        np.testing.assert_allclose(exponential_moments(z), expected, rtol=1e-13)


def test_the_fold_of_a_flat_density_is_the_exponential_integral():
    # D = S on [1, 4]: q = mu_s (exp(-mu) - exp(-4 mu)) / mu
    coeff = np.zeros((4, 1, 1))
    coeff[2, 0, 0] = 1.0
    mu = 0.3
    folded = fold_coefficients(path=np.array([1.0, 4.0]), coeff=coeff, extinction_per_m=mu, scattering_per_m=0.02,
                               speed_m_per_ns=0.25, edges=np.array([8.0]), clock_width=0.0)
    assert folded.charge[0] == pytest.approx(0.02 * (np.exp(-mu) - np.exp(-4 * mu)) / mu, rel=1e-14)
    assert folded.cdf[0, 0] == pytest.approx(0.02 * (np.exp(-mu) - np.exp(-2 * mu)) / mu, rel=1e-14)


@pytest.fixture(scope="module")
def geometry():
    return ReceiverGeometry.build(radii_unit=np.array([10.0, 12.0]), g=WATER.g, max_excess_unit=200.0,
                                  config=ReceiverGeometryConfig(hit_nodes=5, miss_nodes=9, path_grid_nodes=33,
                                                                path_nodes=32))


def test_band_fold_of_a_flat_spectrum_is_one_band_and_the_attenuated_integral(geometry):
    # two equal bands fold alike; each is int exp(-mu (S - S_f)) dD of the
    # geometry row, linear between its nodes
    R = 0.216
    bands = dict(mut=np.array([0.1, 0.1]), mus=np.array([0.02, 0.02]), speed=np.array([0.22, 0.22]),
                 s0w=np.array([0.5, 0.5]), s2w=np.zeros(2))
    folded = SpectralFirstEntry.build(geometry=geometry, radius_m=R, tables=bands,
                                      config=SpectralFirstEntryConfig(time_nodes=33))
    np.testing.assert_array_equal(folded.hit_charge[0], folded.hit_charge[1])
    from lighthit._receiver_band_first import node_paths
    r = geometry.radii_unit[0] * R
    paths = node_paths(r=r, R=R, hit=False, j=4, count=9, g=geometry.g, maximum=geometry.path_u_max, nodes=33,
                       excess=geometry.max_excess_unit)
    rows = geometry.miss_cdf[0, 4, :, 0]
    integral = 0.0
    for k in range(1, len(paths)):
        if paths[k] == paths[k - 1]:
            # nodes clipped to the end of the profile: a step of D
            integral += np.exp(-0.1 * (paths[k] - (r - R))) * (rows[k] - rows[k - 1])
            continue
        density = (rows[k] - rows[k - 1]) / (paths[k] - paths[k - 1])
        integral += quad(lambda s: np.exp(-0.1 * (s - (r - R))) * density, paths[k - 1], paths[k],
                         epsabs=0.0, epsrel=1e-13)[0]
    assert folded.miss_charge[0, 0, 4, 0] == pytest.approx(integral, rel=1e-12)


def test_the_geometry_reads_its_stored_row_at_a_node(geometry):
    # at a radial and angular row the profile is the stored row over rho R,
    # on the stored path nodes in metres
    R = 0.216
    i, j = 1, 4
    rho = geometry.radii_unit[i]
    theta = row_direction(r=rho, R=1.0, branch="miss", x=j / 8).theta
    profile = geometry.profile(rho * R, theta, SphereSurface(R))
    width = 1 + 0.5 * rho * abs(np.sin(theta)) * (1 - WATER.g) / (1 + WATER.g) + 0.25 * rho * (1 - np.cos(theta))
    paths = rho - 1 + width * np.sinh(np.linspace(0.0, geometry.path_u_max, 33))
    inside = paths < rho + geometry.max_excess_unit
    np.testing.assert_allclose(profile.path_m[:-1], paths[inside] * R, rtol=1e-14)
    np.testing.assert_allclose(profile.cumulative_m_inv[:-1], geometry.miss_cdf[i, j][inside] / rho / R, rtol=1e-12)
    np.testing.assert_allclose(profile.cumulative_m_inv[-1], geometry.miss_total[i, j] / rho / R, rtol=1e-12)


def test_the_time_maps_are_their_compiled_formulas():
    # time_map is path_width over the speed; geometry_path_width is
    # unit_path_width; numpy and math may differ in the last bit of sin, cos
    rng = np.random.default_rng(5)
    for r, theta, g in zip(rng.uniform(0.3, 60.0, 50), rng.uniform(0.0, np.pi, 50), rng.uniform(-0.95, 0.95, 50)):
        axis = time_map(r=r, R=0.216, theta=theta, g=g, speed_max=0.22)
        assert axis.front == (r - 0.216) / 0.22
        assert axis.width * 0.22 == pytest.approx(path_width(r, theta, 0.216, g), rel=1e-15)
        assert geometry_path_width(r, theta, g) == pytest.approx(unit_path_width(r, theta, g), rel=1e-15)


def test_the_time_primitive_of_a_linear_profile_is_exact():
    # F = a + b u: I = a sinh u + b (u sinh u - cosh u + 1)
    u = np.linspace(0.0, 3.0, 17)
    a, b = 0.3, 0.7
    cdf = (a + b * u)[None, None, :, None, None] * np.ones((1, 1, 1, 2, 10))
    expected = a * np.sinh(u) + b * (u * np.sinh(u) - np.cosh(u) + 1)
    np.testing.assert_allclose(time_primitive(cdf, u_max=3.0)[0, 0, :, 0, 0], expected, rtol=1e-13, atol=1e-15)


def test_the_window_average_tends_to_the_profile():
    # (P(t + D/2) - P(t - D/2))/D -> F(t) as D -> 0, with an error of order D
    u_max = 3.0
    row = np.cumsum(np.random.default_rng(2).uniform(0.1, 1.0, 9))[:, None, None] * np.ones((9, 2, 10))
    prefix = time_primitive(row[None, None], u_max=u_max)[0, 0]
    axis = TimeMap(front=10.0, width=2.0)
    times = 10.0 + 2.0 * np.sinh(np.array([0.3, 1.1, 2.9, 3.5]))
    profile = profile_at_times(row=row, times=times, time_axis=axis, u_max=u_max)
    previous = None
    for window in (1e-2, 1e-3, 1e-4):
        average = window_average(row=row, prefix=prefix, times=times, window_ns=window, time_axis=axis, u_max=u_max)
        error = np.max(np.abs(average - profile))
        assert error < window
        if previous is not None:
            assert error < previous / 5
        previous = error


def test_the_light_beyond_the_miss_extent_is_below_its_bound():
    # miss_path_extent: U e^(-mu S_max) <= eps L, and L is below the charge;
    # the folded charge beyond S_max is then below eps of the charge
    tables = optical_tables(TABLES)
    r, R, relative = 3.0, SURFACE.radius_m, 1e-3
    extent = miss_path_extent(r=r, R=R, g=WATER.g, tables=tables, relative=relative)
    phase = hg_phase_extremes(WATER.g)
    upper = WATER.scattering_per_m * 2 * np.pi * phase.maximum / R
    lower = (WATER.scattering_per_m * np.exp(-WATER.extinction_per_m * (2 * r - R)) * phase.minimum
             * (r - R) / (4.5 * r * r))
    assert upper * np.exp(-WATER.extinction_per_m * extent) <= relative * lower * (1 + 1e-12)
    theta = row_direction(r=r, R=R, branch="miss", x=0.5).theta
    charges = []
    for length in (extent, 3 * extent):
        profile = first_entry_profile(SURFACE, distance_m=r, direction_cosine=np.cos(theta), g=WATER.g,
                                      max_path_m=length, path_nodes=256)
        charges.append(fold_first_entry(profile, extinction_per_m=TABLES["mut"], scattering_per_m=TABLES["mus"],
                                        speed_m_per_ns=TABLES["speed"], spectral_weights=[[1.0, 0.0]]).charge[0, 0])
    assert lower <= charges[1]
    assert charges[1] - charges[0] <= relative * charges[1]


def test_the_unattenuated_geometry_bounds_every_band(geometry):
    # a band row is the geometry row with each step times exp(-mu (S - S_f))
    # in [0, 1]: its variation and its charge never exceed the geometry's
    bands = dict(mut=np.array([0.02, 0.1, 0.4]), mus=np.array([0.02, 0.03, 0.05]),
                 speed=np.array([0.22, 0.22, 0.21]), s0w=np.ones(3), s2w=np.zeros(3))
    folded = SpectralFirstEntry.build(geometry=geometry, radius_m=0.216, tables=bands,
                                      config=SpectralFirstEntryConfig(time_nodes=33))
    for branch in ("hit", "miss"):
        rows = getattr(geometry, branch + "_cdf")
        variation = np.sum(np.abs(np.diff(rows, axis=2)), axis=2)
        band_variation = np.sum(np.abs(np.diff(getattr(folded, branch + "_cdf"), axis=3)), axis=3)
        charge = getattr(folded, branch + "_charge")
        for i, original in enumerate(folded.geometry_indices):
            assert np.all(band_variation[:, i] <= variation[original] * (1 + 1e-12) + 1e-300)
            assert np.all(np.abs(charge[:, i]) <= variation[original] * (1 + 1e-12) + 1e-300)
