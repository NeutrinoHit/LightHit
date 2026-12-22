"""Order 1 on the glass sphere with other phase functions than HG, against integrals over the scattering point."""
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.interpolate import PchipInterpolator

pytest.importorskip("numba")

from lighthit.phase_functions import FournierForand, HenyeyGreenstein, Mixture, Rayleigh  # noqa: E402
from lighthit.receiver import SphereSurface  # noqa: E402
from lighthit.receiver_first import MOMENT_POWERS, first_entry_profile  # noqa: E402
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig  # noqa: E402
from lighthit.receiver_first_fold import fold_first_entry  # noqa: E402
from lighthit.receiver_first_rows import miss_path_extent, optical_tables, tail_phase_bound  # noqa: E402
from lighthit.receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig  # noqa: E402

PETZOLD = FournierForand(particle_index=1.10, size_slope=3.5835)
SEA = Mixture([Rayleigh(), PETZOLD], shares=[0.1, 0.9])
HIDDEN_HG = Mixture([HenyeyGreenstein(0.9)], shares=[1.0])
MU_PER_RADIUS = 0.12
DISTANCE = 6.0


def folded(profile, mu=MU_PER_RADIUS):
    """The ten moments of a profile, attenuated along the path."""
    path = profile.path_m
    curve = PchipInterpolator(path, profile.cumulative_m_inv, axis=0).derivative()
    x, w = np.polynomial.legendre.leggauss(8)
    half = np.diff(path) / 2
    nodes = (path[1:] + path[:-1])[:, None] / 2 + half[:, None] * x
    weight = half[:, None] * w * np.exp(-mu * nodes)
    return np.sum(weight[:, :, None] * curve(nodes), axis=(0, 1))


def unit_profile(theta, **phase):
    return first_entry_profile(SphereSurface(1.0), distance_m=DISTANCE, direction_cosine=np.cos(theta),
                               max_path_m=DISTANCE + 200, **phase)


def passing_pencil_moments(theta, phase, order=48):
    """A pencil that misses: the integral over the scattering point and the visible cap of the sphere."""
    r, mu = DISTANCE, MU_PER_RADIUS
    rho, z = r * np.sin(theta), r * np.cos(theta)
    x, w = np.polynomial.legendre.leggauss(order)
    q, qw = (x + 1) / 2, w / 2
    phi, pw = np.pi * (x + 1), np.pi * w

    def integrand(ell):
        axial = z - ell
        distance = np.hypot(rho, axial)
        root = np.sqrt(distance ** 2 - 1 + q * q)
        c = root / distance
        s = np.sqrt(np.maximum(0.0, 1 - c * c))
        dx = c[:, None] * rho / distance - s[:, None] * axial / distance * np.cos(phi)
        dz = c[:, None] * axial / distance + s[:, None] * rho / distance * np.cos(phi)
        entry = (distance ** 2 - 1) / (root + q)
        weight = (np.exp(-mu * (ell + entry)) * qw * q / (distance * root))[:, None] * pw * phase(dz) / np.pi
        return np.array([np.sum(weight * dx ** i * dz ** j) for i, j in MOMENT_POWERS])

    return quad_vec(integrand, 0.0, np.inf, epsabs=1e-10, epsrel=2e-8)[0]


def head_on_moments(phase):
    """A pencil to the centre of the sphere: the integral over the scattering point and the scattering angle."""
    r, mu = DISTANCE, MU_PER_RADIUS
    x, w = np.polynomial.legendre.leggauss(16)
    # panels uniform in ln(chi), below them the forward core of the function
    panels = np.concatenate(([0.0], np.geomspace(1e-6, 1.0, 40)))
    half = np.diff(panels)[:, None] / 2
    fraction = (panels[:-1, None] + half * (1 + x)).ravel()
    fraction_weight = (half * w).ravel()

    def integrand(ell):
        distance = r - ell
        edge = np.arcsin(1 / distance)
        # chi = edge (1 - (1 - f)^2) smooths the square root at the edge
        chi = edge * (1 - (1 - fraction) ** 2)
        weight = edge * 2 * (1 - fraction) * fraction_weight
        entry = distance * np.cos(chi) - np.sqrt(np.maximum(0.0, 1 - (distance * np.sin(chi)) ** 2))
        light = weight * np.sin(chi) * phase.density(chi) * np.exp(-mu * (ell + entry)) / np.pi
        mean_power = {0: 2 * np.pi, 1: 0.0, 2: np.pi, 3: 0.0}
        return np.array([mean_power[i] * np.sum(light * np.sin(chi) ** i * np.cos(chi) ** j)
                         for i, j in MOMENT_POWERS])

    return quad_vec(integrand, 0.0, r - 1, epsabs=1e-11, epsrel=1e-8)[0]


@pytest.mark.parametrize("theta", [0.0, 0.7, 2.8])
def test_hg_through_the_table_agrees_with_the_closed_azimuth_integrals(theta):
    direct = folded(unit_profile(theta, g=0.9))
    tabulated = folded(unit_profile(theta, phase_function=HIDDEN_HG))
    np.testing.assert_allclose(tabulated, direct, rtol=0, atol=2e-6 * direct[0])


@pytest.mark.parametrize("phase", [PETZOLD, SEA, Rayleigh()], ids=["petzold", "sea", "rayleigh"])
@pytest.mark.parametrize("theta", [0.25, 0.7, 2.8])
def test_a_passing_pencil_matches_the_integral_over_the_cap(theta, phase):
    actual = folded(unit_profile(theta, phase_function=phase))
    expected = passing_pencil_moments(theta, phase)
    np.testing.assert_allclose(actual, expected, rtol=2e-5, atol=1e-5 * expected[0])


@pytest.mark.parametrize("phase", [PETZOLD, HenyeyGreenstein(0.9)], ids=["petzold", "hg"])
def test_a_head_on_pencil_matches_the_integral_over_the_angle(phase):
    actual = folded(unit_profile(0.0, phase_function=phase))
    expected = head_on_moments(phase)
    np.testing.assert_allclose(actual, expected, rtol=5e-5, atol=2e-5 * expected[0])


def test_the_tail_of_a_missing_pencil_stays_within_its_bound():
    """The light on long paths is below its bound, and the forward peak does not lengthen the tables."""
    tables = optical_tables(dict(mut=[0.045], mus=[0.022], speed=[0.219], s0w=[1.0], s2w=[0.0]))
    r, R = 5.0, 0.216
    options = dict(tables=tables, relative=1e-6)
    extent = miss_path_extent(r, R, phase_function=PETZOLD, **options)
    # no longer than for HG 0.9, though p(0) is 10^4 times larger
    assert 2 * (r + R) <= extent <= miss_path_extent(r, R, 0.9, **options)
    long = first_entry_profile(SphereSurface(R), distance_m=r, direction_cosine=np.cos(1.0), max_path_m=60.0,
                               phase_function=PETZOLD)
    weight = np.exp(-0.045 * (long.path_m[1:] + long.path_m[:-1]) / 2) * np.diff(long.cumulative_m_inv[:, 0])
    beyond = long.path_m[:-1] >= 2 * (r + R)
    bound = 2 * np.pi * tail_phase_bound(PETZOLD, 2.0) / R * np.exp(-0.045 * 2 * (r + R))
    assert 0 < weight[beyond].sum() < bound


def test_the_folded_atlas_reads_like_a_direct_profile_and_keeps_its_function(tmp_path):
    tables = optical_tables(dict(mut=[0.05, 0.07], mus=[0.022, 0.03], speed=[0.219, 0.217], s0w=[1.0, 0.5],
                                 s2w=[0.2, 0.1]))
    config = FirstEntryAtlasConfig(hit_nodes=5, miss_nodes=17, time_nodes=65, path_nodes=64)
    surface = SphereSurface(0.216)
    atlas = FirstEntryAtlas.build(radii_m=np.array([4.0, 4.4]), surface=surface, phase_function=SEA, tables=tables,
                                  config=config)
    # at the node x = 1 of the miss rows (a pencil straight away) the atlas is the folded profile itself
    profile = first_entry_profile(surface, distance_m=4.0, direction_cosine=-1.0, max_path_m=1000.0,
                                  phase_function=SEA, path_nodes=64)
    direct = fold_first_entry(profile, extinction_per_m=tables["mut"], scattering_per_m=tables["mus"],
                              speed_m_per_ns=tables["speed"],
                              spectral_weights=np.stack((tables["s0w"], tables["s2w"]), axis=-1))
    np.testing.assert_allclose(atlas.moments(4.0, np.pi).charge, direct.charge, rtol=1e-4,
                               atol=1e-9 * direct.charge[0, 0])
    # the function is written with the tables and checked
    atlas.save(tmp_path)
    loaded = FirstEntryAtlas.load(tmp_path)
    assert loaded.phase_function == SEA and loaded.g == SEA.mean_cosine
    loaded.validate(tables=tables, surface=surface, phase_function=SEA)
    with pytest.raises(ValueError, match="phase function"):
        loaded.validate(tables=tables, surface=surface, g=SEA.mean_cosine)


def test_a_geometry_in_parallel_blocks_keeps_the_function(tmp_path):
    config = ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8)
    options = dict(radii_unit=np.array([10.0, 12.0]), max_excess_unit=50.0, config=config)
    direct = ReceiverGeometry.build(**options, phase_function=PETZOLD)
    joined = ReceiverGeometry.build_parallel(**options, phase_function=PETZOLD, output=tmp_path, jobs=1)
    np.testing.assert_array_equal(joined.miss_cdf, direct.miss_cdf)
    assert joined.phase_function == PETZOLD
    with pytest.raises(ValueError, match="inputs changed"):
        ReceiverGeometry.build_parallel(**options, phase_function=SEA, output=tmp_path, jobs=1, overwrite=True)
