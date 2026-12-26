"""The exact directional-OM kernel: algebra, cache, apply and references."""
from dataclasses import replace
import json

import numpy as np
import pytest
from scipy.special import eval_legendre

import lighthit as lh
from lighthit.ballistic import acceptance_from_coefficients, ballistic_directional
from lighthit.cache import CacheGrid, acceptance_coefficients
from lighthit.directional import (CouplingTable, DirectionalCache,
                                  acceptance_bandwidth, directional_response, flight_phase,
                                  fold_azimuthal_blocks, reference_amplitude, table_key, table_method)
from lighthit.receiver_vertex import ReceiverVertexConfig
from lighthit.rotation import clebsch_gordan
from lighthit.green import SolverSettings
from lighthit.medium import Medium
from lighthit.experimental import directional_reference as ref
from lighthit.axial_source import (AxialSource, AxisFrame,
                                                channel_index)
from lighthit.axial_source import real_spherical_harmonics

DEGREE = 6
ACCEPTANCE_DEGREE = 3
ALPHA = np.array([4 * np.pi, 1.3, -0.5, 0.2])


def medium():
    return Medium(0.02, 0.05, 0.9, 1.35, 450.0, "test medium")


def settings():
    return SolverSettings(DEGREE, DEGREE, 2.0, 0.1, 6, True)


@pytest.fixture(scope="module")
def grid():
    return CacheGrid(np.geomspace(4.0, 40.0, 12), np.array([0.0, 0.07]))


@pytest.fixture(scope="module")
def cache(grid):
    return DirectionalCache.build(medium(), settings(), grid, ACCEPTANCE_DEGREE,
                                  radial_phase="flight")


@pytest.fixture(scope="module")
def isotropic_cache(grid):
    return DirectionalCache.build(medium(), settings(), grid, 0,
                                  radial_phase="flight")


def axis_frame(axis, centre=(0.0, 0.0, 0.0)):
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(axis @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    first = np.cross(helper, axis)
    first /= np.linalg.norm(first)
    return AxisFrame(np.asarray(centre, float), axis, first, np.cross(axis, first))


def cone_source(frame, omega, cells=1, seed=0, azimuthal_degree=DEGREE):
    """A compiled source whose channels are those of Cherenkov cone elements."""
    rng = np.random.default_rng(seed)
    angular_channels = channel_index(DEGREE, azimuthal_degree)
    kept, channel_degree = angular_channels.flat_index, angular_channels.degree
    table = np.zeros((cells, len(kept), len(omega)), complex)
    directions = rng.normal(size=(cells, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    local = frame.rotate(directions)
    harmonics = real_spherical_harmonics(DEGREE, local, azimuthal_degree)
    cosines = rng.uniform(0.5, 0.9, cells)
    weights = rng.uniform(0.5, 2.0, cells)
    for cell in range(cells):
        legendre = eval_legendre(channel_degree, cosines[cell])
        for w in range(len(omega)):
            table[cell, :, w] = (weights[cell] * legendre * harmonics[cell]
                                 * np.exp(1j * omega[w] * 0.3 * cell))
    z = rng.normal(size=cells) * 0.4
    transverse = rng.normal(size=(cells, 2)) * 0.2
    return AxialSource(frame, z, transverse, table, kept, channel_degree,
                       DEGREE, azimuthal_degree, 0.0, {})


def lab_moments(source, cell=0, frequency=0):
    """The source channels of one cell, rotated back into the lab frame."""
    frame = source.frame
    rotation = np.stack((frame.first, frame.second, frame.axis), axis=1)
    flat = np.zeros((DEGREE + 1) ** 2)
    values = source.channels[cell, :, frequency].real
    for index, position in enumerate(source.kept):
        flat[position] = values[index]
    # rebuild the distribution on a quadrature grid and reproject in the lab
    nodes, weights = ref.spherical_quadrature(2 * DEGREE + 2)
    local = nodes @ rotation                      # lab -> frame components
    frame_harmonics = real_spherical_harmonics(DEGREE, local)
    field = frame_harmonics @ flat
    lab_harmonics = real_spherical_harmonics(DEGREE, nodes)
    return lab_harmonics.T @ (weights * field)


# ---------------------------------------------------------------- algebra

def test_coupling_table_obeys_the_parity_rule():
    table = CouplingTable.build(8, 3)
    assert np.all((table.triple_l + table.triple_lambda + table.triple_J) % 2 == 0)
    assert np.all(table.triple_J >= np.abs(table.triple_l - table.triple_lambda))
    assert np.all(table.triple_J <= table.triple_l + table.triple_lambda)
    assert table.pairs == 10                       # (lambda, |mu|), lambda <= 3
    # the stored count is the ten-per-degree of the design note, not sixteen
    assert table.triples == sum(min(lam, l) + 1 if l >= lam else
                                (min(lam, l) + 1)
                                for lam in range(4) for l in range(9))


def test_parity_rule_is_a_property_of_the_coefficients_not_a_filter():
    """A triple of odd parity really does have vanishing coupling."""
    for lam, l, J in ((1, 1, 1), (2, 3, 2), (3, 2, 2)):
        assert (l + lam + J) % 2 == 1
        folded = sum((-1.0) ** nu * clebsch_gordan(lam, nu, l, -nu, J, 0)
                     for nu in range(-min(lam, l), min(lam, l) + 1))
        assert abs(folded) < 1e-14


# ------------------------------------------------------------------ cache

def test_directional_cache_contains_the_isotropic_one_unchanged(cache,
                                                                isotropic_cache):
    """No new cost is paid by the degrees the old kernel already had."""
    got = cache.coefficients[:, :, :, 0, :]
    want = isotropic_cache.coefficients[:, :, :, 0, :]
    assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-13


def test_cache_round_trip(tmp_path, cache):
    path = tmp_path / "directional.npz"
    cache.save(path)
    loaded = DirectionalCache.load(path)
    np.testing.assert_array_equal(loaded.coefficients, cache.coefficients)
    assert loaded.acceptance_degree == cache.acceptance_degree
    assert loaded.metadata()["detector_angular_model"] == "exact_m_blocks"


def test_cache_refuses_out_of_range_radii(cache):
    with pytest.raises(ValueError, match="outside the cached range"):
        cache.coefficients_at(np.array([1.0]))


# ------------------------------------------------------------------ apply

def test_production_matches_the_khat_quadrature_reference(cache):
    omega = cache.grid.omega_per_ns
    frame = axis_frame([0.0, 0.0, 1.0])
    source = cone_source(frame, omega, cells=1, seed=7)
    moments = lab_moments(source)
    direction = np.array([0.4, -0.3, 0.866])
    displacement = direction / np.linalg.norm(direction) * cache.grid.radii_m[5]
    look = np.array([0.2, 0.9, -0.39])
    look /= np.linalg.norm(look)
    got = directional_response(cache, source, displacement[None, :] + source.points_m()[0],
                               look[None, :], ALPHA, source_omega_per_ns=omega)
    for index, frequency in enumerate(omega):
        want = ref.khat_quadrature_response(
            medium(), settings(), frequency, moments, displacement, look, ALPHA,
            acceptance_degree=ACCEPTANCE_DEGREE, polar_order=30)
        assert (np.max(np.abs(got[index, 0] - want)) / np.max(np.abs(want))) < 1e-11


def test_dense_reference_rejects_acceptance_outside_its_basis():
    radial_rule = SolverSettings(scattering_degree=0, k_max_per_m=0.5,
                                 k_panel_per_m=0.5, k_order=2)
    with pytest.raises(ValueError, match="acceptance"):
        ref.dense_angular_reference(
            medium=medium(), settings=radial_rule, omega_per_ns=0.,
            source_moments=[1.], displacement_m=[0., 0., 1.],
            look_direction=[0., 0., 1.], alpha=[1., 0.5],
            acceptance_degree=1, polar_order=2, quadrature_order=2)


def test_khat_reference_agrees_with_a_dense_lab_frame_solve():
    """Neither route below knows that the problem separates in m."""
    strong = Medium(0.30, 0.06, 0.9, 1.35, 450.0, "strongly attenuating")
    degree = 10
    small = SolverSettings(4, degree, 0.4, 0.05, 6, True)
    rng = np.random.default_rng(17)
    moments = np.zeros((degree + 1) ** 2)
    moments[:25] = rng.normal(size=25) * 0.4
    moments[0] = 1.0
    displacement = np.array([1.7, -0.9, 2.2])
    look = rng.normal(size=3)
    look /= np.linalg.norm(look)
    for omega in (0.0, 0.08):
        blocks = ref.khat_quadrature_response(
            strong, small, omega, moments, displacement, look, ALPHA,
            acceptance_degree=3, polar_order=24)
        dense = ref.dense_angular_reference(
            strong, small, omega, moments, displacement, look, ALPHA,
            acceptance_degree=3, polar_order=24, quadrature_order=32)
        assert np.max(np.abs(blocks - dense)) / np.max(np.abs(dense)) < 1e-8


@pytest.mark.parametrize("acceptance_degree", [1, 3])
def test_dense_basis_reaches_the_scattering_degree(acceptance_degree):
    """A source of degree 1 scattered with L = 4: the dense basis reaches L, so the
    module of degree 3 fits in it and all scattered degrees are kept (in the basis
    of degree 1 the orders were 4 % and 20 % off); padded to degree 10 it agrees
    with the blocks, which carry the free streaming above L exactly."""
    strong = Medium(0.30, 0.06, 0.9, 1.35, 450.0, "strongly attenuating")
    small = SolverSettings(4, 10, 0.4, 0.05, 6, True)
    moments = np.array([1.0, 0.3, -0.2, 0.5])
    displacement = np.array([1.7, -0.9, 2.2])
    look = np.array([0.2, 0.9, -0.39])
    look /= np.linalg.norm(look)
    blocks = ref.khat_quadrature_response(
        strong, small, 0.0, moments, displacement, look, ALPHA[:acceptance_degree + 1],
        acceptance_degree=acceptance_degree, polar_order=24)
    dense = ref.dense_angular_reference(
        strong, small, 0.0, moments, displacement, look, ALPHA[:acceptance_degree + 1],
        acceptance_degree=acceptance_degree, polar_order=24, quadrature_order=32)
    assert np.max(np.abs(blocks - dense)) / np.max(np.abs(dense)) < 3e-4
    padded = np.zeros(11 ** 2)
    padded[:len(moments)] = moments
    dense = ref.dense_angular_reference(
        strong, small, 0.0, padded, displacement, look, ALPHA[:acceptance_degree + 1],
        acceptance_degree=acceptance_degree, polar_order=24, quadrature_order=32)
    assert np.max(np.abs(blocks - dense)) / np.max(np.abs(dense)) < 1e-8


def test_coincident_axes_match_the_axisymmetric_formula(cache):
    """Source axis, module axis and displacement on one line."""
    omega = cache.grid.omega_per_ns
    axis = np.array([0.0, 0.0, 1.0])
    frame = axis_frame(axis)
    angular_channels = channel_index(DEGREE, DEGREE)
    kept, channel_degree = angular_channels.flat_index, angular_channels.degree
    values = np.zeros(len(kept))
    m0 = np.array([1.0, 0.7, 0.45, 0.2, 0.08, 0.03, 0.01])
    for index, (flat, l) in enumerate(zip(kept, channel_degree)):
        if flat == l * l + l:
            values[index] = m0[l]
    table = np.repeat(values[None, :, None], len(omega), axis=2).astype(complex)
    source = AxialSource(frame, np.zeros(1), np.zeros((1, 2)), table, kept,
                         channel_degree, DEGREE, DEGREE, 0.0, {})
    radius = cache.grid.radii_m[4]
    got = directional_response(cache, source, (radius * axis)[None, :],
                               axis[None, :], ALPHA, source_omega_per_ns=omega)
    for index, frequency in enumerate(omega):
        want = ref.axisymmetric_reference(medium(), settings(), frequency, m0,
                                          radius, ALPHA,
                                          acceptance_degree=ACCEPTANCE_DEGREE)
        assert np.max(np.abs(got[index, 0] - want)) / np.max(np.abs(want)) < 1e-9


def test_joint_rotation_of_source_detector_and_geometry_preserves_the_answer(cache):
    omega = cache.grid.omega_per_ns
    frame = axis_frame([0.2, 0.5, 0.84])
    source = cone_source(frame, omega, cells=2, seed=13)
    receivers = np.array([[7.0, -3.0, 11.0], [-4.0, 8.0, 6.0]])
    looks = np.array([[0.0, 0.0, 1.0], [0.6, -0.8, 0.0]])
    base = directional_response(cache, source, receivers, looks, ALPHA,
                                source_omega_per_ns=omega)
    angle = 0.7
    axis = np.array([1.0, 2.0, -0.5])
    axis /= np.linalg.norm(axis)
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
    rotation = (np.eye(3) + np.sin(angle) * cross
                + (1 - np.cos(angle)) * cross @ cross)
    turned_frame = AxisFrame(rotation @ frame.centre_m, rotation @ frame.axis,
                             rotation @ frame.first, rotation @ frame.second)
    turned = replace(source, frame=turned_frame)
    moved = directional_response(cache, turned, receivers @ rotation.T,
                                 looks @ rotation.T, ALPHA,
                                 source_omega_per_ns=omega)
    assert np.max(np.abs(moved - base)) / np.max(np.abs(base)) < 1e-11


def test_turning_the_module_alone_changes_the_answer_as_the_quadrature_says(cache):
    omega = cache.grid.omega_per_ns
    frame = axis_frame([0.0, 0.0, 1.0])
    source = cone_source(frame, omega, cells=1, seed=21)
    moments = lab_moments(source)
    displacement = np.array([3.0, 4.0, 10.0])
    displacement = displacement / np.linalg.norm(displacement) * cache.grid.radii_m[6]
    position = displacement[None, :] + source.points_m()[0]
    answers = []
    for look in (np.array([0.0, 0.0, 1.0]), np.array([0.0, 0.0, -1.0]),
                 np.array([1.0, 0.0, 0.0])):
        got = directional_response(cache, source, position, look[None, :], ALPHA,
                                   source_omega_per_ns=omega)
        want = ref.khat_quadrature_response(
            medium(), settings(), omega[0], moments, displacement, look, ALPHA,
            acceptance_degree=ACCEPTANCE_DEGREE, polar_order=30)
        assert np.max(np.abs(got[0, 0] - want)) / np.max(np.abs(want)) < 1e-11
        answers.append(got[0, 0, 1])
    assert abs(answers[0] - answers[1]) > 1e-3 * abs(answers[0])
    assert abs(answers[0] - answers[2]) > 1e-3 * abs(answers[0])


# ------------------------------------------------------------- acceptance

def test_acceptance_bandwidth_finds_a_cubic_and_flags_a_clipped_one():
    coefficients = np.array([0.6, 0.4, 0.2, 0.1])

    def cubic(x):
        x = np.asarray(x, float)
        return sum(coefficients[n] * x ** n for n in range(4))

    degree, alpha, residual = acceptance_bandwidth(cubic)
    assert degree == 3 and residual < 1e-11
    assert np.all(np.abs(alpha[4:]) < 1e-11 * np.max(np.abs(alpha)))

    def clipped(x):
        return np.maximum(cubic(x) - 0.7, 0.0)

    # A response clipped inside [-1, 1] is not band-limited: the coefficients
    # never fall below the tolerance, so the measured bandwidth runs into the
    # probe range instead of settling at three.
    degree, alpha, _ = acceptance_bandwidth(clipped, max_degree=40)
    assert degree == 40
    assert np.abs(alpha[10]) > 1e-6 * np.max(np.abs(alpha))


def test_acceptance_rebuild_matches_the_callable_for_a_band_limited_response():
    def cubic(x):
        x = np.asarray(x, float)
        return 0.6 + 0.4 * x + 0.2 * x ** 2 + 0.1 * x ** 3

    alpha = acceptance_coefficients(cubic, 3)
    probe = np.linspace(-1, 1, 41)
    np.testing.assert_allclose(acceptance_from_coefficients(alpha, probe),
                               cubic(probe), rtol=0, atol=1e-12)


# -------------------------------------------------------------- ballistic

def test_ballistic_uses_the_exact_arrival_direction_of_each_element():
    track = lh.CherenkovTrack([0, 0, 0], [0, 0, 1], 3.0, beta=0.999)
    elements = track.to_elements(step_m=0.25).field(0)
    cone = elements.cone_cosine
    receivers = np.array([[1.0, 0.0, 2.0], [2.0, 1.0, 4.0]])
    looks = np.array([[0.3, -0.4, 0.866], [0.0, 1.0, 0.0]])
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    charge, _ = ballistic_directional(elements, receivers, looks, medium(),
                                      cone, ALPHA)
    # brute force, one element at a time, with the root written out here
    expected = np.zeros(len(receivers))
    for index, receiver in enumerate(receivers):
        for element in range(len(cone)):
            offset = receiver - elements.start_m[element]
            unit = elements.direction[element]
            along = offset @ unit
            impact = np.sqrt(max(offset @ offset - along ** 2, 1e-300))
            sine = np.sqrt(1 - cone[element] ** 2)
            root = along - impact * cone[element] / sine
            if not 0.0 <= root < elements.length_m[element]:
                continue
            distance = impact / sine
            arrival = (offset - root * unit) / distance
            weight = (elements.photons[element] / elements.length_m[element]
                      * np.exp(-medium().extinction_per_m * distance)
                      / (2 * np.pi * impact * sine))
            expected[index] += weight * float(acceptance_from_coefficients(
                ALPHA, np.array([arrival @ looks[index]]))[0])
    np.testing.assert_allclose(charge, expected, rtol=1e-12, atol=0)


def test_constant_acceptance_ballistic_is_the_old_kernel_times_the_constant():
    track = lh.CherenkovTrack([0, 0, 0], [0, 0, 1], 3.0, beta=0.999)
    elements = track.to_elements(step_m=0.25).field(0)
    receivers = np.array([[1.0, 0.0, 2.0], [0.5, -0.5, 1.5]])
    looks = np.array([[0.3, -0.4, 0.866], [0.0, 1.0, 0.0]])
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    constant = 0.37
    scaled, _ = ballistic_directional(elements, receivers, looks, medium(),
                                      elements.cone_cosine,
                                      np.array([4 * np.pi * constant]))
    plain, _ = ballistic_directional(elements, receivers, looks, medium(),
                                     elements.cone_cosine, np.array([4 * np.pi]))
    np.testing.assert_allclose(scaled, constant * plain, rtol=1e-14, atol=0)


def test_ballistic_bins_keep_out_of_window_light_out_of_the_edges():
    track = lh.CherenkovTrack([0, 0, 0], [0, 0, 1], 3.0, beta=0.999)
    elements = track.to_elements(step_m=0.25).field(0)
    receivers = np.array([[1.0, 0.0, 2.0]])
    looks = np.array([[0.0, 0.0, 1.0]])
    edges = np.array([-100.0, 100.0])
    charge, bins = ballistic_directional(elements, receivers, looks, medium(),
                                         elements.cone_cosine, ALPHA,
                                         time_origin_ns=np.zeros(1),
                                         relative_edges_ns=edges)
    assert bins.shape == (1, 1)
    assert bins[0, 0] == pytest.approx(charge[0], rel=1e-12)
    narrow = np.array([-100.0, -99.0])
    _, empty = ballistic_directional(elements, receivers, looks, medium(),
                                     elements.cone_cosine, ALPHA,
                                     time_origin_ns=np.zeros(1),
                                     relative_edges_ns=narrow)
    assert empty.sum() == 0.0


# --------------------------------------------------------------- transport

def spectral_medium():
    return lh.SpectralMedium([400., 500.], [.04, .05], [.02, .018],
                             [1.34, 1.36], [1.37, 1.39], g=.9,
                             provenance="test spectrum")


def detector(acceptance):
    return lh.DetectorArray(
        [[10., 0., 0.], [0., 14., 0.]], [[-1., 0., 0.], [0., -1., 0.]], .05,
        acceptance, lambda w: np.ones_like(np.asarray(w, float)) * .2,
        identifiers={"om": [1, 2]}, receiver_surface=lh.SphereSurface(.2))


def small_config(tmp_path, **kwargs):
    base = dict(omega_per_ns=np.array([0., 0.05]),
                relative_time_edges_ns=np.arange(-10., 111., 20.),
                wavelength_nodes=2, scattering_degree=4, source_degree=4,
                azimuthal_degree=2, cell_m=1., k_max_per_m=2.,
                k_panel_per_m=.2, k_order=4, radial_range_m=(2., 60.),
                radial_nodes=8, angular_backend="numpy", threshold_pe=0.,
                cache_directory=tmp_path)
    base.update(kwargs)
    return lh.KernelConfig(**base)


def test_a_clipped_module_response_is_refused_rather_than_truncated(tmp_path):
    def clipped(x):
        x = np.asarray(x, float)
        return np.maximum(0.2 + 0.9 * x, 0.0)

    kernel = lh.TransportKernel(spectral_medium(), detector(clipped),
                                small_config(tmp_path))
    with pytest.raises(ValueError, match="not band-limited"):
        kernel.acceptance()
    allowed = lh.TransportKernel(spectral_medium(), detector(clipped),
                                 small_config(tmp_path, acceptance_degree=3))
    measured = allowed.acceptance()
    assert measured["degree"] == 3
    assert measured["residual_above_degree"] > 1e-4


def directional_kernel(tmp_path, **kwargs):
    return lh.TransportKernel(
        spectral_medium(),
        detector(lambda x: np.clip((1 + np.asarray(x)) / 2, 0, 1)),
        small_config(tmp_path, **kwargs))


def test_build_makes_the_directional_tables(tmp_path):
    """One first-entry directional table per wavelength node, and its >=2 pack."""
    kernel = directional_kernel(tmp_path)
    kernel.build()
    assert len(kernel.ge2_kernel_store()) == 1
    assert len(list(tmp_path.glob("directional-*.npz"))) == 2
    assert sorted(p.name for p in tmp_path.glob("*.npz")) == sorted(
        p.name for p in tmp_path.glob("directional-*.npz"))


def test_building_for_a_monochromatic_flash_builds_its_one_line(tmp_path):
    """The quadrature is not what a monochromatic source will ask for."""
    kernel = directional_kernel(tmp_path)
    laser = lh.IsotropicFlash.monochromatic([0, 0, 0], 1e5, 450.)
    assert kernel.source_wavelengths(laser) == pytest.approx([450.])
    kernel.build(source=laser)
    built = sorted(path.name for path in tmp_path.glob("*.npz"))
    assert len(built) == 1
    kernel.transport(laser)
    # the transport must find the table already there, not build a third one
    assert sorted(path.name for path in tmp_path.glob("*.npz")) == built
    assert len(kernel.directional_caches) == 1

    # an explicit wavelength list still wins over what the source implies
    explicit = directional_kernel(tmp_path)
    explicit.build([420.0, 470.0], source=laser)
    assert len(explicit.directional_caches) == 2


def test_clebsch_gordan_survives_a_large_source_degree():
    """The naive product of six factorials overflows a double near j ~ 60."""
    value = clebsch_gordan(3, 1, 64, -1, 67, 0)
    assert np.isfinite(value) and abs(value) <= 1.0
    table = CouplingTable.build(64, 3)
    assert table.triples == 640 and table.pairs == 10
    assert np.isfinite(table.nu_weight).all()
    assert np.isfinite(table.pair_weight).all()
    # orthogonality of one coupled row, as an independent check at large j
    total = sum(clebsch_gordan(3, mu, 64, -mu, 67, 0) ** 2
                for mu in range(-3, 4))
    assert total == pytest.approx(1.0, rel=1e-12)


# ------------------------------------------- the table, analytic checks

def test_fold_doubles_the_blocks_above_zero():
    table = CouplingTable.build(2, 1)
    rows_first = {(0, 0): np.ones((1, 3)), (0, 1): np.ones((1, 3)), (1, 1): np.ones((1, 3))}
    g = fold_azimuthal_blocks((rows_first, rows_first), table, 1)
    for t, (lam, l, J) in enumerate(zip(table.triple_lambda, table.triple_l, table.triple_J)):
        expected = sum((1 if nu == 0 else 2) * (-1.0) ** nu * clebsch_gordan(lam, nu, l, -nu, J, 0)
                       for nu in range(min(lam, l) + 1))
        assert g[0, t, 0] == pytest.approx(expected, abs=1e-15)


def analytic_cache(radii, profile, *, radial_phase="flight"):
    """A table whose detrended value is profile(ln r), the same in every channel."""
    test_medium = medium()
    omega = np.array([0.0, 0.07])
    grid = CacheGrid(radii, omega)
    table = CouplingTable.build(1, 1)
    value = (profile(np.log(radii))[None, :]
             * reference_amplitude(radii, test_medium.absorption_per_m)[None, :])
    if radial_phase == "flight":
        value = value * flight_phase(omega, radii, test_medium.speed_m_per_ns)
    coefficients = np.broadcast_to(value[:, :, None, None, None],
                                   (2, len(radii), 2, table.pairs, 2)).copy()
    cache = DirectionalCache(grid=grid, medium=test_medium, settings=settings(), table=table,
                             coefficients=coefficients, radial_phase=radial_phase)
    return cache, test_medium, omega


def exact_value(radii, profile, test_medium, omega):
    return (profile(np.log(radii))[None, :]
            * reference_amplitude(radii, test_medium.absorption_per_m)[None, :]
            * flight_phase(omega, radii, test_medium.speed_m_per_ns))


def test_interpolation_reproduces_a_cubic_in_log_r():
    """A not-a-knot cubic spline is exact for a cubic."""
    def cubic(x):
        return 1.0 - 0.4 * x + 0.3 * x ** 2 - 0.05 * x ** 3

    radii = np.geomspace(3.0, 300.0, 9)
    cache, test_medium, omega = analytic_cache(radii, cubic)
    probe = np.geomspace(3.1, 290.0, 37)
    got = cache.coefficients_at(probe)[:, :, 1, 2, 1]
    want = exact_value(probe, cubic, test_medium, omega)
    assert np.max(np.abs(got - want) / np.abs(want)) < 1e-12


def test_interpolation_error_falls_as_the_fourth_power_of_the_step():
    """Halving the step in ln r divides the largest error by 2^4 = 16."""
    def smooth(x):
        return np.exp(np.sin(1.3 * x))

    probe = np.geomspace(3.0, 300.0, 2001)
    errors = []
    for n_radii in (21, 41, 81):
        cache, test_medium, omega = analytic_cache(np.geomspace(3.0, 300.0, n_radii), smooth)
        got = cache.coefficients_at(probe)[:, :, 0, 0, 0]
        want = exact_value(probe, smooth, test_medium, omega)
        errors.append(np.max(np.abs(got - want) / np.abs(want)))
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all((ratios > 12) & (ratios < 20)), ratios


def test_the_table_at_its_radii_is_the_green_function():
    """At L_A = 0 the table is the fluence of lighthit.green, order >= 2.

    R = sum_l alpha_0 Y_00 t_(l00)(r) Y_l0(s0) = sum_l sqrt(2l + 1) P_l(c) t_(l00)(r)
    for a directed photon s0 with c = r-hat . s0 (module docstring of directional).
    """
    tiny = lh.synthetic_medium()
    small = SolverSettings(scattering_degree=8, spatial_degree=12, k_max_per_m=2.0,
                           k_panel_per_m=0.1, k_order=6)
    omega = np.array([0.0, 0.1])
    radii = np.geomspace(4.0, 20.0, 5)
    cache = DirectionalCache.build(tiny, small, CacheGrid(radii, omega), acceptance_degree=0)
    cosine = 0.3
    direction = np.array([np.sqrt(1 - cosine ** 2), 0.0, cosine])
    displacements = radii[:, None] * np.array([0.0, 0.0, 1.0])
    green = lh.PointGreenSolver(tiny, small).solve(omega, displacements, direction=direction)
    ell = np.arange(small.spatial_degree + 1)
    weights = np.sqrt(2 * ell + 1) * eval_legendre(ell, cosine)
    table = np.einsum("wrl,l->wr", cache.coefficients[:, :, :, 0, 1], weights)
    np.testing.assert_allclose(table, green.components[:, :, 2], rtol=1e-11, atol=0)
    # an isotropic flash is the l = 0 channel alone
    flash = lh.PointGreenSolver(tiny, small).solve(omega, displacements, direction=None)
    np.testing.assert_allclose(cache.coefficients[:, :, 0, 0, 1], flash.components[:, :, 2],
                               rtol=1e-11, atol=0)


def test_an_om_looking_along_the_outgoing_light_counts_more(cache):
    """Scattered light of a flash travels mostly away from it; A(x) = (1 + x)/2."""
    omega = cache.grid.omega_per_ns
    frame = axis_frame([0.0, 0.0, 1.0])
    angular_channels = channel_index(DEGREE, DEGREE)
    kept, channel_degree = angular_channels.flat_index, angular_channels.degree
    table = np.zeros((1, len(kept), len(omega)), complex)
    table[0, 0, :] = 1 / np.sqrt(4 * np.pi)
    flash = AxialSource(frame=frame, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
                        channels=table, kept=kept, channel_degree=channel_degree, degree=DEGREE,
                        azimuthal_degree=DEGREE, reference_ns=0.0, summary={})
    alpha = acceptance_coefficients(lambda x: (1 + np.asarray(x)) / 2, ACCEPTANCE_DEGREE)
    position = np.array([[0.0, 0.0, 10.0]])
    outward = directional_response(cache, flash, receivers_m=position,
                                   look_directions=[[0.0, 0.0, 1.0]], alpha=alpha,
                                   source_omega_per_ns=omega)
    inward = directional_response(cache, flash, receivers_m=position,
                                  look_directions=[[0.0, 0.0, -1.0]], alpha=alpha,
                                  source_omega_per_ns=omega)
    assert outward[0, 0, 1].real > 1.5 * inward[0, 0, 1].real > 0


KEY_INPUTS = dict(band=dict(wavelength_nm=450.0, absorption_per_m=0.07, scattering_per_m=0.022,
                            g=0.9, group_index=1.36),
                  settings=SolverSettings(), omega_per_ns=np.array([0.0, 0.1]),
                  radial_range_m=(3.0, 300.0), radial_nodes=220, radial_phase="flight",
                  acceptance_degree=3,
                  receiver_contract=dict(radius_m=0.2165, numerics=dict(angular_pairs=48)))


@pytest.mark.parametrize("name,value", [
    ("band", dict(KEY_INPUTS["band"], absorption_per_m=0.071)),
    ("band", dict(KEY_INPUTS["band"], scattering_per_m=0.023)),
    ("band", dict(KEY_INPUTS["band"], g=0.91)),
    ("band", dict(KEY_INPUTS["band"], group_index=1.37)),
    ("band", dict(KEY_INPUTS["band"], wavelength_nm=451.0)),
    ("settings", SolverSettings(scattering_degree=95)),
    ("settings", SolverSettings(spatial_degree=161)),
    ("settings", SolverSettings(k_max_per_m=6.5)),
    ("settings", SolverSettings(k_panel_per_m=0.05)),
    ("settings", SolverSettings(k_order=9)),
    ("settings", SolverSettings(taper=False)),
    ("omega_per_ns", np.array([0.0, 0.11])),
    ("radial_range_m", (3.0, 301.0)),
    ("radial_nodes", 221),
    ("radial_phase", "none"),
    ("acceptance_degree", 2),
    ("receiver_contract", dict(radius_m=0.22, numerics=dict(angular_pairs=48))),
    ("receiver_contract", dict(radius_m=0.2165, numerics=dict(angular_pairs=64))),
])
def test_the_table_key_changes_with_every_input_of_the_numbers(name, value):
    assert table_key(**dict(KEY_INPUTS, **{name: value})) != table_key(**KEY_INPUTS)


def test_the_table_key_ignores_labels_backend_and_om_positions(tmp_path):
    """The kernel's key: same physics under another label, backend, OMs or efficiency."""
    base = directional_kernel(tmp_path)
    wave = float(base.wavelength.wavelength_nm[0])
    key = base.directional_cache_key(wave)
    assert key == "163edf117e12b048e2aa"
    # tables built with the exterior solve are still found under their names
    solved = replace(base.config, receiver_vertex=ReceiverVertexConfig(later_return=True))
    assert (lh.TransportKernel(base.medium, base.detector, solved).directional_cache_key(wave)
            == "21020163218af0995884")
    relabelled = replace(spectral_medium(), provenance="another label")
    other_detector = lh.DetectorArray(
        [[30., 0., 5.]], [[0., 0., -1.]], .07,
        lambda x: np.clip((1 + np.asarray(x)) / 2, 0, 1),
        lambda w: np.ones_like(np.asarray(w, float)) * .3,
        identifiers={"om": [7]}, receiver_surface=lh.SphereSurface(.2))
    for kernel in (lh.TransportKernel(relabelled, base.detector, base.config),
                   lh.TransportKernel(spectral_medium(), other_detector, base.config),
                   directional_kernel(tmp_path, angular_backend="numba")):
        assert kernel.directional_cache_key(wave) == key


def test_the_numbers_of_the_method(cache, tmp_path):
    """Numbers of the current method: when they move, KERNEL_KIND takes a new name.

    A stored table of the earlier method would otherwise be read as if it were
    of this one. For the table with the glass boundary the name is
    FIRST_ENTRY_SOLVER. The numbers were computed on 2026-12-26.
    """
    advice = "the numbers of the tables moved: give the method a new name (KERNEL_KIND or FIRST_ENTRY_SOLVER)"
    got = [cache.coefficients[0, 2, 0, 0, 0], cache.coefficients[1, 7, 3, 4, 1], cache.coefficients[1, 11, 6, 2, 0]]
    want = [4.7555582941484357e-04, -2.0751749712029892e-05 + 5.270232774604528e-06j,
            -8.71282959909446e-07 - 3.183370484386092e-07j]
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=0, err_msg=advice)
    kernel = directional_kernel(tmp_path)
    glass = kernel.directional_cache_for(float(kernel.wavelength.wavelength_nm[0]), allow_build=True)
    got = [glass.coefficients[0, 0, 0, 0, 0], glass.coefficients[0, 0, 0, 0, 1], glass.coefficients[1, 1, 1, 1, 1]]
    want = [1.01965641933249e-03, 8.720148413581542e-05, 4.2066234789212635e-05 + 2.3362321047226013e-05j]
    np.testing.assert_allclose(got, want, rtol=1e-9, atol=0, err_msg=advice)


def test_a_table_of_another_method_is_not_read(tmp_path):
    """Neither the search by contents nor the file under the right name accepts it."""
    kernel = directional_kernel(tmp_path)
    wave = float(kernel.wavelength.wavelength_nm[0])
    kernel.directional_cache_for(wave, allow_build=True)
    path = kernel.stored_table("directional", wave)
    with np.load(path) as data:
        content = dict(data)
    metadata = json.loads(str(content["metadata"]))
    assert table_method(metadata) == lh.directional.KERNEL_KIND

    # a file under another name: found by its contents, also without the name of the method
    renamed = tmp_path / "directional-other.npz"
    del metadata["kernel"]
    path.unlink()
    np.savez_compressed(renamed, **dict(content, metadata=json.dumps(metadata)))
    assert directional_kernel(tmp_path).stored_table("directional", wave) == renamed

    # the same file of another method
    np.savez_compressed(renamed, **dict(content, metadata=json.dumps(dict(metadata, kernel="another"))))
    assert directional_kernel(tmp_path).stored_table("directional", wave) is None
    renamed.rename(path)
    with pytest.raises(ValueError, match="solved by the method 'another'.*build the table again"):
        directional_kernel(tmp_path).directional_cache_for(wave, allow_build=False)


def test_a_broken_table_is_named(tmp_path):
    """Half a file: left out of the search with a warning, an error under the name the kernel asks for."""
    kernel = directional_kernel(tmp_path)
    wave = float(kernel.wavelength.wavelength_nm[0])
    kernel.directional_cache_for(wave, allow_build=True)
    path = kernel.stored_table("directional", wave)
    whole = path.read_bytes()
    path.write_bytes(whole[:len(whole) // 2])
    with pytest.raises(OSError, match=f"{path.name} cannot be read.*build it again"):
        directional_kernel(tmp_path).directional_cache_for(wave, allow_build=False)
    path.rename(tmp_path / "directional-broken.npz")
    with pytest.warns(UserWarning, match="directional-broken.npz cannot be read and is left out"):
        with pytest.raises(FileNotFoundError, match="is missing"):
            directional_kernel(tmp_path).directional_cache_for(wave, allow_build=False)


def small_settings():
    return SolverSettings(scattering_degree=4, spatial_degree=3, k_max_per_m=1.0,
                          k_panel_per_m=0.25, k_order=4)


def test_a_medium_without_scattering_gives_a_zero_table():
    """Limit mu_s -> 0: both scattered orders vanish and steps 2 to 5 are skipped."""
    clear = Medium(0.02, 0.0, 0.9, 1.35, 450.0, "clear")
    cache = DirectionalCache.build(clear, small_settings(),
                                   CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0, 0.2]),
                                   acceptance_degree=1)
    assert not cache.coefficients.any()
    assert cache.timings_s["bessel_block_bytes"] == 0


def test_bessel_blocks_on_disk_give_the_table_of_blocks_in_memory(tmp_path):
    """The block size fixes only where the weights live; the table is the same to rounding."""
    grid = CacheGrid.geometric(2.0, 20.0, n_radii=5, omega_per_ns=[0.0])
    whole = DirectionalCache.build(medium(), small_settings(), grid, acceptance_degree=1)
    split = DirectionalCache.build(medium(), small_settings(), grid, acceptance_degree=1,
                                   radius_chunk=2, scratch_dir=tmp_path)
    assert whole.timings_s["temporary_disk_bytes"] == 0
    assert split.timings_s["temporary_disk_bytes"] > 0
    # BLAS may sum a block of another size in another order: 1.6e-17 of the largest coefficient on x86-64
    np.testing.assert_allclose(split.coefficients, whole.coefficients, rtol=0,
                               atol=1e-15 * np.abs(whole.coefficients).max())


def test_the_build_report_names_the_steps_and_the_sizes():
    grid = CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0])
    report = DirectionalCache.build(medium(), small_settings(), grid, 1).timings_s
    for step in ("spatial_weights", "angular_solve", "contraction"):
        assert 0.0 <= report[step] <= report["total"]
    assert report["radii"] == 4 and report["frequencies"] == 1
    assert report["output_bytes"] == 1 * 4 * 4 * 3 * 2 * 16


def test_om_pair_weights_put_both_signs_of_mu_in_their_columns():
    """t_(l lam |mu|) is shared by +mu and -mu; Y_(lam mu) is column lam^2 + lam + mu."""
    table = CouplingTable.build(source_degree=1, acceptance_degree=1)
    coefficients = np.arange(1 * 2 * 2 * table.pairs * 2, dtype=complex).reshape(
        1, 2, 2, table.pairs, 2) + 1.0
    harmonics = np.arange(2 * 4, dtype=float).reshape(2, 4) + 1.0
    alpha_pair = np.array([2.0, 3.0, 3.0])
    weight = lh.directional.om_pair_weights(coefficients, harmonics, alpha_pair, table=table)
    assert weight.shape == (1, 2, 2, 3, 2)
    # pair 2 is (lam, mu) = (1, 1): columns mu = +1 (index 2) and -1 (index 0)
    assert np.allclose(weight[:, :, :, 2], 3.0 * harmonics[:, 3][None, :, None, None]
                       * coefficients[:, :, :, 2])
    assert np.allclose(weight[:, :, :, 0], 3.0 * harmonics[:, 1][None, :, None, None]
                       * coefficients[:, :, :, 2])
    # pair 1 is (1, 0): column mu = 0 (index 1)
    assert np.allclose(weight[:, :, :, 1], 3.0 * harmonics[:, 2][None, :, None, None]
                       * coefficients[:, :, :, 1]
                       + 2.0 * harmonics[:, 0][None, :, None, None] * coefficients[:, :, :, 0])


def test_response_inputs_are_checked_with_clear_messages():
    from types import SimpleNamespace
    grid = CacheGrid.geometric(2.0, 20.0, n_radii=4, omega_per_ns=[0.0])
    cache = DirectionalCache.build(medium(), small_settings(), grid, 0)
    source = SimpleNamespace(degree=3, channels=np.zeros((1, 1, 1)))
    good = dict(receivers_m=[[5.0, 0.0, 0.0]], look_directions=[[0.0, 0.0, 1.0]], alpha=[1.0],
                source_omega_per_ns=[0.0], frequency_indices=None, cell_chunk=4)
    inputs = lh.directional.check_response_inputs(cache, source, **good)
    assert inputs.frequency_indices.tolist() == [0]
    for change, message in (
            (dict(look_directions=[[0.0, 0.0, 2.0]]), "unit vectors"),
            (dict(receivers_m=[[1.0, 2.0]]), "receivers"),
            (dict(cell_chunk=0), "cell_chunk"),
            (dict(alpha=[]), "alpha"),
            (dict(source_omega_per_ns=[0.5]), "frequency grids")):
        with pytest.raises(ValueError, match=message):
            lh.directional.check_response_inputs(cache, source, **{**good, **change})


# ------------------------------------------------- reference quadratures

def test_spherical_rule_integrates_monomials_and_unpacks():
    rule = ref.spherical_quadrature(polar_order=4)
    nodes, solid_angles = rule
    assert nodes is rule.directions and solid_angles is rule.solid_angle_sr
    assert np.isclose(solid_angles.sum(), 4 * np.pi)
    assert np.allclose(np.linalg.norm(nodes, axis=1), 1.0)
    # integral of z^2 is 4 pi / 3 and of x^2 y^2 is 4 pi / 15
    assert np.isclose(solid_angles @ nodes[:, 2] ** 2, 4 * np.pi / 3)
    assert np.isclose(solid_angles @ (nodes[:, 0] * nodes[:, 1]) ** 2, 4 * np.pi / 15)
    assert np.isclose(solid_angles @ nodes[:, 0], 0.0, atol=1e-14)


def test_spherical_rule_rejects_empty_rules():
    with pytest.raises(ValueError, match="polar_order"):
        ref.spherical_quadrature(polar_order=0)
    with pytest.raises(ValueError, match="azimuth_count"):
        ref.spherical_quadrature(polar_order=2, azimuth_count=0)


def test_direction_operator_is_the_recurrence_of_the_harmonics():
    """<Y_lm| z |Y_l'm> = a with a_{l+1,m} = sqrt(((l+1)^2 - m^2) / (4 (l+1)^2 - 1))."""
    operator = ref._direction_operator(degree=3, quadrature_order=8)
    assert np.allclose(operator, operator.transpose(0, 2, 1))
    for l in range(3):
        for m in range(-l, l + 1):
            want = np.sqrt(((l + 1) ** 2 - m * m) / (4 * (l + 1) ** 2 - 1))
            assert np.isclose(operator[2, l * l + l + m, (l + 1) ** 2 + (l + 1) + m], want)


def test_direction_operator_refuses_a_degree_its_rule_cannot_integrate():
    with pytest.raises(ValueError, match="quadrature_order"):
        ref._direction_operator(degree=4, quadrature_order=4)
    ref._direction_operator(degree=3, quadrature_order=4)


def test_isotropic_source_on_the_axis_is_the_same_in_the_line_and_general_routes():
    scattering = Medium(0.1, 0.5, 0.0, 1.0, 450.0, "isotropic")
    radial_rule = SolverSettings(scattering_degree=0, k_max_per_m=0.5,
                                 k_panel_per_m=0.5, k_order=2)
    on_axis = ref.axisymmetric_reference(
        medium=scattering, settings=radial_rule, omega_per_ns=0.,
        moments_m0=[1.], radius_m=1., alpha=[1.], polar_order=8)
    general = ref.khat_quadrature_response(
        medium=scattering, settings=radial_rule, omega_per_ns=0.,
        source_moments=[1.], displacement_m=[0., 0., 1.],
        look_direction=[0., 0., 1.], alpha=[1.], polar_order=8)
    assert np.allclose(on_axis, general, rtol=1e-10, atol=0)
