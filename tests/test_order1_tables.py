"""Analytic checks of the order-1 tables of the glass: nodes, interpolation, time grid, band fold, geometry rows."""
import numpy as np
import pytest
from scipy.integrate import quad

from lighthit._receiver_geometry_fold import exponential_moments, fold_coefficients
from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_first import first_entry_profile
from lighthit.receiver_first_adaptive import time_grid_error
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.receiver_first_fold import fold_first_entry
from lighthit.receiver_first_rows import atlas_row, miss_path_extent, row_direction, spectral_scale
from lighthit.receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
from lighthit.receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig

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
    # FirstEntryAtlasConfig: the defaults at radii e^0.05 apart read a pencil
    # between the rows within 1.8e-3 (hit) and 1.6e-2 (miss) of its charge
    radii = 3.0 * np.exp(np.array([0.0, 0.05]))
    atlas = FirstEntryAtlas.build(radii_m=radii, surface=SURFACE, g=WATER.g, tables=TABLES)
    R = atlas.radius_m
    r = float(np.sqrt(radii[0] * radii[1]))
    for branch, x, bound in [("hit", 0.5 / 32, 2e-3), ("miss", 4.5 / 96, 2e-2)]:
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
    folded = fold_coefficients(path=np.array([1.0, 4.0]), coeff=coeff, mu=mu, scatter=0.02, speed=0.25,
                               edges=np.array([8.0]), clock_width=0.0)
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
