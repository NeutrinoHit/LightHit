"""The response of the axial-slice basis is the directional kernel of its points."""
import numpy as np
import pytest

pytest.importorskip("numba")

from lighthit.axial_slices import compile_axial_slices  # noqa: E402
from lighthit.axial_source import AxialSource, AxisFrame, cone_harmonics  # noqa: E402
from lighthit.basis_response import (  # noqa: E402
    PairGeometry, ScreenBounds, WINDOW_SLACK_M, band_scale_into, contract_degree_into,
    earliest_element_arrival, kernel_bundle, pair_setup_into, radial_window, response_per_band,
    response_two_fields, rotate_channels_into, two_field_screen_bounds, weight_fields_into)
from lighthit.cache import CacheGrid  # noqa: E402
from lighthit.directional import DirectionalCache, directional_response  # noqa: E402
from lighthit.g4_source import LightElements, SourceContract  # noqa: E402
from lighthit.green import SolverSettings  # noqa: E402
from lighthit.medium import Medium  # noqa: E402
from lighthit._directional_numba import PreparedDirectionalKernel, wigner_start_norms  # noqa: E402

DEGREE = 6
OMEGA = np.array([0.0, 0.07, 0.4])
ALPHA = np.array([4 * np.pi, 1.3, -0.5, 0.2])
FRAME = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
                  first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))


@pytest.fixture(scope="module")
def cache():
    medium = Medium(0.02, 0.05, 0.9, 1.35, 450.0, "test medium")
    settings = SolverSettings(6, DEGREE, 1.5, 0.1, 6, True)
    return DirectionalCache.build(medium, settings, CacheGrid(np.geomspace(4.0, 30.0, 14), OMEGA),
                                  3, radial_phase="flight")


def receivers():
    rng = np.random.default_rng(5)
    positions = np.array([[9.0, 4.0, -7.0], [-6.0, 11.0, 3.0], [3.0, -8.0, 12.0]])
    looks = rng.normal(size=(3, 3))
    return positions, looks / np.linalg.norm(looks, axis=1)[:, None]


def test_a_point_on_the_axis_gives_the_directional_kernel_itself(cache):
    # one short chord centred on slice 2 (z = 0) and on tick 1 (t = 0.02 ns)
    direction = np.array([[0.3, -0.2, 0.9]])
    direction /= np.linalg.norm(direction)
    element = LightElements(-0.005 * direction, direction, np.array([0.01]), np.array([3.0]),
                            np.array([0.74]), np.array([0.0]), np.array([0.04]),
                            np.array([0]), np.array([0]), SourceContract(), {})
    compiled = compile_axial_slices(element, DEGREE, OMEGA, azimuthal_degree=2, frame=FRAME,
                                    element_order=1, stencil_threshold_m=0.03)
    # the cubic weights of the slices -1, 0, 1, 2 about slice 2 are 0, 1, 0, 0
    lit = np.flatnonzero(np.any(compiled.channels != 0, axis=(1, 2)))
    assert len(lit) == 1
    np.testing.assert_allclose(compiled.points_m()[lit], np.zeros((1, 3)), atol=1e-17)

    # the same light as an AxialSource by the definition of its channels
    channels = 3.0 * cone_harmonics(DEGREE, local_directions=FRAME.rotate(direction),
                                    cone_cosine=np.array([0.74]), azimuthal_degree=2)
    channels = channels[:, :, None] * np.exp(1j * OMEGA * 0.02)[None, None, :]
    point = AxialSource(frame=FRAME, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
                        channels=channels, kept=compiled.kept,
                        channel_degree=compiled.channel_degree, degree=DEGREE,
                        azimuthal_degree=2, reference_ns=0.0, summary={})
    np.testing.assert_allclose(compiled.channels[lit], point.channels, rtol=1e-13, atol=1e-15)

    positions, looks = receivers()
    want = directional_response(cache, point, positions, looks, ALPHA,
                                source_omega_per_ns=OMEGA)[:, :, 1]
    bundle = kernel_bundle([PreparedDirectionalKernel.from_cache(cache)])
    got = response_two_fields(bundle, compiled, compiled, receivers_m=positions,
                              look_directions=looks, alpha=ALPHA, first_scale=np.ones(1),
                              second_scale=np.zeros(1), out_scale=np.ones((1, 3)))
    np.testing.assert_allclose(got, want, rtol=1e-11, atol=1e-12 * np.abs(want).max())
    per_band = response_per_band(bundle, [compiled], receivers_m=positions,
                                 look_directions=looks, alpha=ALPHA, out_scale=np.ones((1, 3)),
                                 channel_dtype=np.complex128)
    np.testing.assert_allclose(per_band, want, rtol=1e-11, atol=1e-12 * np.abs(want).max())


# ---------------------------------------------------------------------------
# The steps of the sum, each against its formula
# ---------------------------------------------------------------------------

def test_the_rotation_is_the_sum_over_m_of_the_rows_times_the_channels():
    # S'_(l nu) = sum_m E_(nu m) S_(l m) for |nu| <= min(l, L_A), |m| <= min(l, M)
    rng = np.random.default_rng(2)
    max_m, acceptance_degree, ell, frequencies = 3, 2, 2, 4
    rows = rng.normal(size=(2 * acceptance_degree + 1, 2 * max_m + 1))
    channels = rng.normal(size=(20, frequencies)) + 1j * rng.normal(size=(20, frequencies))
    top_m, top_nu, centre = min(ell, max_m), min(ell, acceptance_degree), 9
    rotated = np.full((2 * acceptance_degree + 1, frequencies), 7.0 + 0j)
    rotate_channels_into(rotated=rotated, rotation_rows=rows, channels_of_point=channels,
                         centre=centre, top_m=top_m, top_nu=top_nu, max_m=max_m,
                         acceptance_degree=acceptance_degree)
    want = np.zeros_like(rotated)
    for nu in range(-top_nu, top_nu + 1):
        for m in range(-top_m, top_m + 1):
            want[nu + acceptance_degree] += rows[nu + acceptance_degree, m + max_m] * channels[centre + m]
    np.testing.assert_allclose(rotated, want, rtol=1e-14, atol=1e-14)


def test_the_rotation_leaves_zero_rows_outside_the_degree():
    rows = np.ones((5, 3))
    rotated = np.full((5, 1), 7.0 + 0j)
    rotate_channels_into(rotated=rotated, rotation_rows=rows, channels_of_point=np.ones((3, 1), complex),
                         centre=1, top_m=0, top_nu=0, max_m=1, acceptance_degree=2)
    assert rotated[:, 0].tolist() == [0, 0, 1, 0, 0]


def test_the_contraction_is_the_sum_over_nu_of_the_rotated_channels_times_the_kernel():
    rng = np.random.default_rng(3)
    rotated = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    kernel = rng.normal(size=(5, 3)) + 1j * rng.normal(size=(5, 3))
    start = rng.normal(size=3) + 0j
    response = start.copy()
    contract_degree_into(response_of_band=response, rotated=rotated, channel_sum=kernel,
                         top_nu=1, acceptance_degree=2)
    np.testing.assert_allclose(response, start + np.sum(rotated[1:4] * kernel[1:4], axis=0), rtol=1e-14)


def test_the_two_fields_are_weighted_by_sigma_and_the_second_is_optional():
    first = np.array([[2.0 + 1j]])
    second = np.array([[0.5 - 1j]])
    weighted = np.empty((1, 1), complex)
    weight_fields_into(weighted=weighted, first_rotated=first, second_rotated=second,
                       first_weight=3.0, second_weight=4.0, has_second_field=True, top_nu=0,
                       acceptance_degree=0)
    assert weighted[0, 0] == 3.0 * first[0, 0] - 4.0 * second[0, 0]
    weight_fields_into(weighted=weighted, first_rotated=first, second_rotated=second,
                       first_weight=3.0, second_weight=4.0, has_second_field=False, top_nu=0,
                       acceptance_degree=0)
    assert weighted[0, 0] == 3.0 * first[0, 0]


@pytest.mark.parametrize("absorption_per_m", [0.0, 0.05])
def test_scale_and_phase_are_o_exp_minus_mu_r_over_4_pi_r_squared_times_the_flight_phase(absorption_per_m):
    omega = np.array([0.0, 0.3])
    radius, speed, out_scale = 3.0, 0.22, 1.7
    got = np.empty(2, complex)
    band_scale_into(scale_phase=got, out_scale=out_scale, radius_m=radius,
                    absorption_per_m=absorption_per_m, speed_m_per_ns=speed, omega_per_ns=omega,
                    flight_phase_removed=True)
    scale = out_scale * np.exp(-absorption_per_m * radius) / (4 * np.pi * radius ** 2)
    np.testing.assert_allclose(got, scale * np.exp(1j * omega * radius / speed), rtol=1e-14)
    band_scale_into(scale_phase=got, out_scale=out_scale, radius_m=radius,
                    absorption_per_m=absorption_per_m, speed_m_per_ns=speed, omega_per_ns=omega,
                    flight_phase_removed=False)
    np.testing.assert_allclose(got, scale, rtol=1e-14)


def pair_setup(receiver_z_m, radial_window_m=(1.0, 4.0)):
    """One point at the origin, one OM on the axis, a table from 1 m to 4 m, no screen."""
    return pair_setup_into(
        point=0, receiver=0, points=np.zeros((1, 3)), receivers=np.array([[0.0, 0.0, receiver_z_m]]),
        om_axes=np.array([[0.0, 0.0, 1.0]]), degree=0, max_m=0, acceptance_degree=0,
        log_r=np.log([1.0, 4.0]), radial_low_m=radial_window_m[0], radial_high_m=radial_window_m[1],
        amplitude=np.zeros((1, 0)), envelope=np.zeros((1, 0)), absorption_per_m=np.zeros(1),
        speed_m_per_ns=np.ones(1), out_scale=np.ones((1, 1)), tolerance_per_point=0.0,
        omega_per_ns=np.zeros(1), flight_phase_removed=False, start_norm=wigner_start_norms(0),
        jmax=0, active_bands=np.empty(1, np.bool_), cosines=np.empty(1), sines=np.empty(1),
        axis_harmonics=np.empty(1), wigner=np.empty((1, 1, 1)), scale_phase=np.empty((1, 1), complex),
        response=np.empty((1, 1), complex))


def test_a_pair_inside_the_window_is_computed_and_one_outside_is_skipped():
    inside = pair_setup(2.0)
    assert inside.computed and inside.interval == 0
    np.testing.assert_allclose(inside.tau, np.log(2.0), rtol=1e-14)
    assert not pair_setup(5.0).computed
    assert not pair_setup(0.5).computed


def test_the_window_is_the_table_range_without_a_request_and_the_request_inside_it():
    geometry = PairGeometry(points_m=np.zeros((1, 3)), receivers_m=np.array([[0.0, 0.0, 5.0]]),
                            om_axes=np.array([[0.0, 0.0, 1.0]]))
    log_r = np.log([2.0, 10.0])
    window = radial_window(log_r, geometry, None)
    np.testing.assert_allclose([window.low_m, window.high_m], [2.0, 10.0], rtol=1e-14)
    assert radial_window(log_r, geometry, (3.0, 8.0)).high_m == 8.0
    # the limits of the table written out are accepted up to the round-off of exp(ln r)
    assert radial_window(log_r, geometry, (2.0 - 0.5 * WINDOW_SLACK_M, 10.0)).low_m < 2.0


def test_a_pair_or_a_window_outside_the_table_is_refused_with_the_range():
    far = PairGeometry(points_m=np.zeros((1, 3)), receivers_m=np.array([[0.0, 0.0, 50.0]]),
                       om_axes=np.array([[0.0, 0.0, 1.0]]))
    log_r = np.log([2.0, 10.0])
    with pytest.raises(ValueError, match=r"outside the table range \[2, 10\] m"):
        radial_window(log_r, far, None)
    with pytest.raises(ValueError, match=r"radial window .* inside the table range"):
        radial_window(log_r, far, (1.0, 8.0))
    with pytest.raises(ValueError, match="radial window"):
        radial_window(log_r, far, (5.0, 4.0))


def test_the_screen_is_off_at_zero_tolerance():
    bounds = two_field_screen_bounds(None, None, None, None, None, np.ones(2), np.zeros(2),
                                     absolute_tolerance_pe=0.0)
    assert isinstance(bounds, ScreenBounds)
    assert bounds.amplitude.shape == (2, 0) and bounds.envelope.shape == (2, 0)
    assert bounds.tolerance_per_point_pe == 0.0


def test_the_readout_origin_is_start_plus_slowness_times_the_distance_to_the_chord():
    # a chord of 2 m along z from the origin, starting at 5 ns; n_g / c = 2 ns/m
    common = dict(starts=np.zeros((1, 3)), directions=np.array([[0.0, 0.0, 1.0]]),
                  lengths=np.array([2.0]), start_ns=np.array([5.0]), group_index=2.0 * 0.299792458)
    beside = earliest_element_arrival(receivers=np.array([[3.0, 0.0, 1.0]]), **common)
    beyond = earliest_element_arrival(receivers=np.array([[0.0, 0.0, 5.0]]), **common)
    behind = earliest_element_arrival(receivers=np.array([[0.0, 4.0, -3.0]]), **common)
    np.testing.assert_allclose(beside, [5.0 + 2.0 * 3.0], rtol=1e-12)
    np.testing.assert_allclose(beyond, [5.0 + 2.0 * 3.0], rtol=1e-12)  # nearest point: the end, z = 2
    np.testing.assert_allclose(behind, [5.0 + 2.0 * 5.0], rtol=1e-12)  # nearest point: the start


def test_the_readout_origin_bounds_every_wavelength_only_with_the_smallest_group_index():
    # light of the fastest wavelength (n_g = 1.34) reaches an OM 3 m from the chord at 5 + 1.34 * 3 / c
    common = dict(receivers=np.array([[3.0, 0.0, 1.0]]), starts=np.zeros((1, 3)),
                  directions=np.array([[0.0, 0.0, 1.0]]), lengths=np.array([2.0]),
                  start_ns=np.array([5.0]))
    group_index = np.array([1.34, 1.38])
    fastest_ns = 5.0 + group_index.min() * 3.0 / 0.299792458
    assert earliest_element_arrival(group_index=group_index.min(), **common)[0] <= fastest_ns
    assert earliest_element_arrival(group_index=group_index.max(), **common)[0] > fastest_ns
