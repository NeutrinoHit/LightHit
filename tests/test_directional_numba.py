"""The fused directional kernels against their numpy twins.

Every routine in ``lighthit._directional_numba`` and the directional part of
``lighthit.ballistic_fast`` has a numpy twin that the rest of the
suite already checks against references. What is left to check is that the
fused version computes the same numbers, and that is what this module does.
It is skipped where numba is absent.
"""
import numpy as np
import pytest
from dataclasses import replace
from scipy.special import eval_legendre

pytest.importorskip("numba")

from lighthit.ballistic import ballistic_directional                # noqa: E402
from lighthit.cache import CacheGrid                                # noqa: E402
from lighthit.directional import DirectionalCache, directional_response  # noqa: E402
from lighthit.green import SolverSettings                           # noqa: E402
from lighthit.medium import Medium                                  # noqa: E402
from lighthit._directional_numba import PreparedDirectionalKernel   # noqa: E402
from lighthit.ballistic_fast import (                  # noqa: E402
    ballistic_directional_fast, vectorised_ballistic_fast)
from lighthit.axial_source import (AxialSource, AxisFrame,  # noqa: E402
                                                channel_index)
from lighthit.axial_source import real_spherical_harmonics  # noqa: E402
import lighthit as lh                                               # noqa: E402

DEGREE = 6
ALPHA = np.array([4 * np.pi, 1.3, -0.5, 0.2])


def medium():
    return Medium(0.02, 0.05, 0.9, 1.35, 450.0, "test medium")


def settings():
    return SolverSettings(6, DEGREE, 1.5, 0.1, 6, True)


def build_source(omega, seed=23, cells=3, azimuthal_degree=2):
    rng = np.random.default_rng(seed)
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    helper = np.array([0.0, 0.0, 1.0])
    if abs(float(axis @ helper)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    first = np.cross(helper, axis)
    first /= np.linalg.norm(first)
    frame = AxisFrame(np.array([1.0, -2.0, 0.5]), axis, first,
                      np.cross(axis, first))
    angular_channels = channel_index(DEGREE, azimuthal_degree)
    kept, channel_degree = angular_channels.flat_index, angular_channels.degree
    table = (rng.normal(size=(cells, len(kept), len(omega)))
             + 1j * rng.normal(size=(cells, len(kept), len(omega))))
    return AxialSource(frame, rng.normal(size=cells) * 0.3,
                       rng.normal(size=(cells, 2)) * 0.2, table, kept,
                       channel_degree, DEGREE, azimuthal_degree, 3.5, {})


@pytest.mark.parametrize("radial_phase", ["none", "flight"])
@pytest.mark.parametrize("azimuthal_degree", [0, 2])
def test_fused_apply_matches_the_numpy_definition(radial_phase, azimuthal_degree):
    omega = np.array([0.0, 0.07])
    grid = CacheGrid(np.geomspace(4.0, 30.0, 14), omega)
    cache = DirectionalCache.build(medium(), settings(), grid, 3,
                                   radial_phase=radial_phase)
    source = build_source(omega, azimuthal_degree=azimuthal_degree)
    rng = np.random.default_rng(5)
    centre = source.points_m().mean(axis=0)
    receivers = centre[None, :] + np.array([[9.0, 4.0, -7.0], [-6.0, 11.0, 3.0]])
    looks = rng.normal(size=(2, 3))
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    want = directional_response(cache, source, receivers, looks, ALPHA,
                                source_omega_per_ns=omega)
    prepared = PreparedDirectionalKernel.from_cache(cache)
    for block in (1, 2, 4):
        got = prepared.apply(source, receivers, looks, ALPHA,
                             source_omega_per_ns=omega, receiver_block=block)
        assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-12
        ge2 = prepared.apply(source, receivers, looks, ALPHA,
                             source_omega_per_ns=omega, receiver_block=block,
                             ge2_only=True)
        assert np.count_nonzero(ge2[:, :, 0]) == 0
        np.testing.assert_allclose(ge2[:, :, 1], got[:, :, 1], rtol=1e-12,
                                   atol=1e-14)


def test_fused_apply_on_a_frequency_subset():
    omega = np.array([0.0, 0.05, 0.11])
    grid = CacheGrid(np.geomspace(4.0, 30.0, 12), omega)
    cache = DirectionalCache.build(medium(), settings(), grid, 2,
                                   radial_phase="flight")
    source = build_source(omega[:1], seed=9)
    centre = source.points_m().mean(axis=0)
    receivers = centre[None, :] + np.array([[8.0, 3.0, -5.0]])
    looks = np.array([[0.0, 0.0, 1.0]])
    alpha = ALPHA[:3]
    want = directional_response(cache, source, receivers, looks, alpha,
                                source_omega_per_ns=omega[:1],
                                frequency_indices=np.array([0]))
    prepared = PreparedDirectionalKernel.from_cache(cache,
                                                    frequency_indices=[0])
    got = prepared.apply(source, receivers, looks, alpha,
                         source_omega_per_ns=omega[:1])
    assert np.max(np.abs(got - want)) / np.max(np.abs(want)) < 1e-12


@pytest.mark.parametrize("azimuthal_degree", [0, 2])
def test_two_source_fields_share_one_directional_apply(azimuthal_degree):
    omega = np.array([0.0, 0.07])
    grid = CacheGrid(np.geomspace(4.0, 30.0, 14), omega)
    cache = DirectionalCache.build(medium(), settings(), grid, 3,
                                   radial_phase="flight")
    first = build_source(omega, azimuthal_degree=azimuthal_degree)
    second = replace(first, channels=np.ascontiguousarray(
        first.channels * np.linspace(.8, 1.2, len(first.z_m))[:, None, None]))
    centre = first.points_m().mean(axis=0)
    receivers = centre[None, :] + np.array([[9., 4., -7.], [-6., 11., 3.]])
    looks = np.array([[0., 0., 1.], [0., 1., 0.]])
    prepared = PreparedDirectionalKernel.from_cache(cache)
    expected = (.7 * prepared.apply(first, receivers, looks, ALPHA,
                                    source_omega_per_ns=omega)
                - .2 * prepared.apply(second, receivers, looks, ALPHA,
                                      source_omega_per_ns=omega))
    actual = prepared.apply(first, receivers, looks, ALPHA,
                            source_omega_per_ns=omega, second_source=second,
                            first_scale=.7, second_scale=.2)
    np.testing.assert_allclose(actual, expected, rtol=2e-12, atol=1e-14)
    ge2 = prepared.apply(first, receivers, looks, ALPHA,
                         source_omega_per_ns=omega, second_source=second,
                         first_scale=.7, second_scale=.2, ge2_only=True)
    assert np.count_nonzero(ge2[:, :, 0]) == 0
    np.testing.assert_allclose(ge2[:, :, 1], actual[:, :, 1],
                               rtol=2e-12, atol=1e-14)


def test_fused_ballistic_matches_the_numpy_twin():
    track = lh.CherenkovTrack([0, 0, 0], [0, 0, 1], 3.0, beta=0.999)
    elements = track.to_elements(step_m=0.25).field(0)
    cone = elements.cone_cosine
    receivers = np.array([[1.0, 0.0, 2.0], [2.0, 1.0, 4.0], [-3.0, 1.0, 5.0]])
    rng = np.random.default_rng(31)
    looks = rng.normal(size=(3, 3))
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    edges = np.arange(-10.0, 90.0, 5.0)
    origins = np.zeros(3)
    slow = ballistic_directional(elements, receivers, looks, medium(), cone,
                                 ALPHA, time_origin_ns=origins,
                                 relative_edges_ns=edges)
    fast = ballistic_directional_fast(elements, receivers, looks, medium(),
                                      cone, ALPHA, time_origin_ns=origins,
                                      relative_edges_ns=edges)
    assert np.max(np.abs(slow[0] - fast[0])) / np.max(np.abs(fast[0])) < 1e-13
    assert np.max(np.abs(slow[1] - fast[1])) / np.max(np.abs(fast[1])) < 1e-13


def test_fused_ballistic_reduces_to_the_existing_kernel_for_a_constant_response():
    track = lh.CherenkovTrack([0, 0, 0], [0, 0, 1], 3.0, beta=0.999)
    elements = track.to_elements(step_m=0.25).field(0)
    receivers = np.array([[1.0, 0.0, 2.0], [0.5, -0.5, 1.5]])
    looks = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]])
    plain = vectorised_ballistic_fast(elements, receivers, medium(),
                                      elements.cone_cosine)
    constant = 0.37
    scaled, _ = ballistic_directional_fast(elements, receivers, looks, medium(),
                                           elements.cone_cosine,
                                           np.array([4 * np.pi * constant]))
    np.testing.assert_allclose(scaled, constant * plain, rtol=1e-13, atol=0)


def test_fused_apply_accepts_one_contiguous_cell_window_per_receiver():
    omega = np.array([0.0, 0.07])
    grid = CacheGrid(np.geomspace(4.0, 30.0, 14), omega)
    cache = DirectionalCache.build(medium(), settings(), grid, 3,
                                   radial_phase="flight")
    source = build_source(omega, seed=41, cells=5, azimuthal_degree=0)
    centre = source.points_m().mean(axis=0)
    receivers = centre[None, :] + np.array([[8.0, 3.0, -5.0]])
    looks = np.array([[0.0, 0.0, 1.0]])
    begin = np.array([1], dtype=np.int64)
    end = np.array([4], dtype=np.int64)

    prepared = PreparedDirectionalKernel.from_cache(cache)
    got = prepared.apply(source, receivers, looks, ALPHA,
                         source_omega_per_ns=omega,
                         cell_begin=begin, cell_end=end)

    trimmed = AxialSource(
        source.frame, source.z_m[1:4], source.transverse_m[1:4],
        source.channels[1:4], source.kept, source.channel_degree,
        source.degree, source.azimuthal_degree, source.reference_ns, {})
    want = directional_response(cache, trimmed, receivers, looks, ALPHA,
                                source_omega_per_ns=omega)
    np.testing.assert_allclose(got, want, rtol=1e-12, atol=1e-14)


# ------------------------------------------------- the helpers and their twins

from lighthit._directional_numba import (  # noqa: E402
    axis_in_pair_frame, pair_geometry, real_harmonics_full_into, real_rotation_rows_into,
    wigner_d_into, wigner_start_norms)
from lighthit.rotation import (  # noqa: E402
    components_in_frame, pair_frame, rotation_rows_explicit, wigner_small_d)


@pytest.mark.parametrize("cosine", [-1.0, -0.4, 0.0, 0.73, 1.0])
def test_wigner_table_and_rotation_rows_match_the_numpy_twins(cosine):
    degree, max_out, max_in, phi = 12, 3, 4, 0.7
    norms = wigner_start_norms(max(max_out, max_in))
    wigner = np.empty((degree + 1, 2 * max_out + 1, max_in + 1))
    wigner_d_into(degree, max_out, max_in, cosine, norms, max(max_out, max_in), wigner)
    twin = wigner_small_d(degree, max_out=max_out, max_in=max_in, cos_theta=[cosine])[0]
    np.testing.assert_allclose(wigner, twin[:, :, max_in:], rtol=0, atol=1e-14)
    explicit = rotation_rows_explicit(degree, max_out=max_out, max_in=max_in,
                                      cos_theta=[cosine], phi=[phi])[0]
    erow = np.empty((2 * max_out + 1, 2 * max_in + 1))
    n = np.arange(max_in + 1)
    for ell in range(degree + 1):
        real_rotation_rows_into(erow, wigner, ell, max_out, max_in, np.cos(n * phi),
                                np.sin(n * phi))
        np.testing.assert_allclose(erow, explicit[ell], rtol=0, atol=1e-14)


def test_harmonics_and_frames_match_the_numpy_twins():
    rng = np.random.default_rng(2)
    vectors = rng.normal(size=(6, 3))
    vectors[0] = [0.0, 0.0, 2.0]                          # on the polar axis
    looks = rng.normal(size=(6, 3))
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    degree = 5
    frame = pair_frame(vectors)
    in_frame = components_in_frame(looks, frame.cos_theta, frame.phi)
    out = np.empty((degree + 1) ** 2)
    for i, (vector, look) in enumerate(zip(vectors, looks)):
        radius, cosine, sine, cp, sp = pair_geometry(*vector)
        assert radius == pytest.approx(frame.radius_m[i], rel=1e-15)
        assert cosine == pytest.approx(frame.cos_theta[i], abs=1e-15)
        np.testing.assert_allclose(axis_in_pair_frame(*look, cosine, sine, cp, sp),
                                   in_frame[i], rtol=0, atol=1e-15)
        real_harmonics_full_into(*vector, degree, out)
        np.testing.assert_allclose(out, real_spherical_harmonics(degree, vector[None, :])[0],
                                   rtol=0, atol=1e-13)


# ------------------------------------------- the named steps and their limits

from lighthit._directional_numba import (  # noqa: E402
    N_ORDERS, ORDER_1, ORDER_GE2, cell_windows, packed_degree_starts, radial_interval,
    radial_table_value, scale_and_phase_into, source_channel, with_time_origin)
from lighthit.directional import reference_amplitude  # noqa: E402


def test_scale_of_the_kernel_is_the_reference_amplitude_divided_out_of_the_table():
    """s(r) multiplied back in the kernel is the s(r) that from_cache divided out."""
    radii = np.geomspace(2.0, 40.0, 9)
    absorption = 0.047
    for flight in (False, True):
        for radius, want in zip(radii, reference_amplitude(radii, absorption)):
            out = np.empty(1, complex)
            scale_and_phase_into(out, radius, absorption, 0.2, np.array([0.0]), flight)
            assert out[0] == pytest.approx(want, rel=1e-15)


@pytest.mark.parametrize("cosine", [-0.9, 0.0, 0.3, 1.0])
def test_wigner_d_with_zero_indices_is_the_legendre_polynomial(cosine):
    """d^l_00(theta) = P_l(cos theta), the case l = 0 -> 1 divides by l and is special-cased."""
    degree = 9
    out = np.empty((degree + 1, 1, 1))
    wigner_d_into(degree, 0, 0, cosine, wigner_start_norms(0), 0, out)
    np.testing.assert_allclose(out[:, 0, 0], eval_legendre(np.arange(degree + 1), cosine),
                               rtol=0, atol=1e-14)


def test_wigner_d_start_value_with_the_swap_and_the_reflection():
    """d^1_(m nu) at theta = pi/2 by hand: d^1_10 = -1/sqrt2, d^1_01 = +1/sqrt2, d^1_(1,-1) = 1/2.

    (m, nu) = (0, 1) needs the swap of the indices; (1, -1) is the start with nu = -j.
    """
    out = np.empty((2, 3, 2))
    wigner_d_into(1, 1, 1, 0.0, wigner_start_norms(1), 1, out)
    table = lambda m, nu: out[1, nu + 1, m]  # noqa: E731
    assert table(1, 0) == pytest.approx(-(0.5 ** 0.5), abs=1e-15)
    assert table(0, 1) == pytest.approx(0.5 ** 0.5, abs=1e-15)
    assert table(1, -1) == pytest.approx(0.5, abs=1e-15)
    assert table(1, 1) == pytest.approx(0.5, abs=1e-15)


def test_radial_table_value_is_the_cubic_with_the_highest_power_first():
    rng = np.random.default_rng(1)
    coefficients = rng.normal(size=(2, 3, 4, 4, 2, 3)) + 1j * rng.normal(size=(2, 3, 4, 4, 2, 3))
    tau = 0.37
    for order in (ORDER_1, ORDER_GE2):
        got = radial_table_value(coefficients, 1, 2, 3, order, 2, tau)
        want = np.polyval(coefficients[1, 2, 3, :, order, 2], tau)
        assert got == pytest.approx(want, rel=1e-14)


def test_radial_interval_takes_the_first_and_the_last_interval_outside_the_grid():
    log_r = np.log(np.array([1.0, 2.0, 4.0]))
    below = radial_interval(log_r, 0.5)
    above = radial_interval(log_r, 8.0)
    assert below.interval == 0 and below.offset == pytest.approx(-np.log(2.0))
    assert above.interval == 1 and above.offset == pytest.approx(np.log(4.0))


def test_source_channel_combines_two_fields_and_skips_the_second_without_a_weight():
    one = np.full((2, 3, 2), 3.0 + 1.0j)
    two = np.full((2, 3, 2), np.nan + 0.0j)                    # must not be read
    assert source_channel(one, two, 2.0, 0.0, 1, 2, 1) == 6.0 + 2.0j
    two[:] = 1.0 - 1.0j
    assert source_channel(one, two, 2.0, 0.5, 1, 2, 1) == 5.5 + 2.5j


@pytest.mark.parametrize("azimuthal_degree", [0, 1, 3, 6])
def test_packed_degree_starts_equal_the_layout_of_the_channel_index(azimuthal_degree):
    degree = 6
    starts = packed_degree_starts(degree, azimuthal_degree)
    layout = channel_index(degree, azimuthal_degree)
    assert starts[-1] == len(layout.flat_index)
    for ell in range(degree + 1):
        assert starts[ell] == np.flatnonzero(layout.degree == ell)[0]


def test_pair_geometry_on_the_polar_axis_and_for_a_zero_vector():
    on_axis = pair_geometry(0.0, 0.0, -2.0)
    assert tuple(on_axis) == (2.0, -1.0, 0.0, 1.0, 0.0)
    with pytest.raises(ZeroDivisionError):                 # r = 0 has no direction
        pair_geometry(0.0, 0.0, 0.0)
    tilted = pair_geometry(1e-9, 0.0, 3.0)
    assert -1.0 <= tilted.cos_theta <= 1.0 and tilted.cos_phi == 1.0


def test_order_indices_name_the_last_axis():
    assert (ORDER_1, ORDER_GE2, N_ORDERS) == (0, 1, 2)


def test_cell_windows_refuse_half_a_window_and_a_window_outside_the_cells():
    with pytest.raises(ValueError, match="together"):
        cell_windows([0], None, n_receivers=1, n_cells=3)
    with pytest.raises(ValueError, match="one pair per receiver"):
        cell_windows([0, 0], [1, 1], n_receivers=1, n_cells=3)
    with pytest.raises(ValueError, match="0 <= begin <= end <= 3"):
        cell_windows([0], [4], n_receivers=1, n_cells=3)
    with pytest.raises(ValueError, match="0 <= begin <= end <= 3"):
        cell_windows([2], [1], n_receivers=1, n_cells=3)


def test_with_time_origin_puts_frequency_first_and_applies_the_carrier():
    result = np.arange(2 * 3 * 2, dtype=complex).reshape(2, 3, 2)
    omega = np.array([0.0, 0.5, 1.0])
    got = with_time_origin(result, omega, 2.0)
    assert got.shape == (3, 2, 2)
    np.testing.assert_allclose(got[1], result[:, 1] * np.exp(1j * 0.5 * 2.0), rtol=1e-15)


def test_arguments_that_do_not_fit_the_kernel_are_refused_with_the_offending_values():
    omega = np.array([0.0, 0.07])
    cache = DirectionalCache.build(medium(), settings(), CacheGrid(np.geomspace(4.0, 30.0, 8), omega),
                                   1)
    prepared = PreparedDirectionalKernel.from_cache(cache)
    source = build_source(omega)
    receivers = source.points_m().mean(axis=0)[None, :] + np.array([[9.0, 4.0, -7.0]])
    looks = np.array([[0.0, 0.0, 1.0]])
    with pytest.raises(ValueError, match="frequency grids differ"):
        prepared.apply(source, receivers, looks, ALPHA, source_omega_per_ns=[0.0, 0.08])
    with pytest.raises(ValueError, match="receiver_block must be a positive integer, got 0"):
        prepared.apply(source, receivers, looks, ALPHA, source_omega_per_ns=omega, receiver_block=0)
    with pytest.raises(ValueError, match="unit vectors"):
        prepared.apply(source, receivers, 2 * looks, ALPHA, source_omega_per_ns=omega)
    with pytest.raises(ValueError, match="alpha must cover the acceptance degree 1"):
        prepared.apply(source, receivers, looks, ALPHA[:1], source_omega_per_ns=omega)
    with pytest.raises(ValueError, match="require a second source"):
        prepared.apply(source, receivers, looks, ALPHA, source_omega_per_ns=omega, second_scale=0.5)
    far = receivers + 1e4
    with pytest.raises(ValueError, match="outside the table 4-30 m"):
        prepared.apply(source, far, looks, ALPHA, source_omega_per_ns=omega)
    with pytest.raises(ValueError, match="radial_phase must be"):
        PreparedDirectionalKernel.from_cache(replace(cache, radial_phase="other"))
