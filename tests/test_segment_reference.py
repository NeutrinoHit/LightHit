"""The coordinate reference must agree with routes that share nothing with it."""
import numpy as np
import pytest
from scipy.special import roots_legendre

from lighthit import Medium
from lighthit.single import single_spectrum
from lighthit.experimental.segment_reference import (SegmentGeometry,
                                                     ballistic_by_ray_counting,
                                                     directed_first_order,
                                                     phase_function,
                                                     segment_ballistic_field,
                                                     segment_first_order,
                                                     segment_first_order_mc)

MEDIUM = Medium(0.04, 0.05, 0.7, 1.35)
SEGMENT = SegmentGeometry((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 8.0, 0.99, 1.34, 1.0)
LIT = np.array([10.0, 0.0, 14.0])
UNLIT = np.array([12.0, 0.0, -6.0])


def test_both_kernels_are_normalised():
    x, w = roots_legendre(400)
    for kind, degree in (("hg", None), ("truncated", 24)):
        value = phase_function(x, MEDIUM, kind=kind, degree=degree)
        assert 2 * np.pi * (w * value).sum() == pytest.approx(1.0, rel=1e-12)


def test_truncated_kernel_converges_to_the_full_one():
    x = np.linspace(-1, 1, 51)
    full = phase_function(x, MEDIUM, kind="hg")
    errors = [np.max(np.abs(phase_function(x, MEDIUM, kind="truncated", degree=d) - full))
              for d in (8, 32, 128)]
    assert errors[0] > errors[1] > errors[2]


@pytest.mark.parametrize("omega", [0.0, 0.05, 0.2])
def test_directed_first_order_matches_the_repository_quadrature(omega):
    """One route integrates along the ray, the other over arrival ellipsoids."""
    radius, cosine = 12.0, 0.3
    detector = np.array([0.0, 0.0, radius])
    direction = np.array([np.sqrt(1 - cosine ** 2), 0.0, cosine])
    mine = directed_first_order([omega], np.zeros(3), direction, detector,
                                MEDIUM, kind="hg")[0]
    theirs = single_spectrum(np.array([omega]), radius, cosine, MEDIUM)[0][0]
    assert mine == pytest.approx(theirs, rel=1e-10)


@pytest.mark.parametrize("distance_m", [
    9.0,
    0.0,
])
def test_receiver_on_the_emission_ray_is_refused(distance_m):
    with pytest.raises(ValueError, match="emission ray"):
        directed_first_order(omega=[0.0], sources_m=np.zeros(3),
                             directions=np.array([0.0, 0.0, 1.0]),
                             detector_m=np.array([0.0, 0.0, distance_m]), medium=MEDIUM)


def test_closed_cone_has_no_ballistic_light():
    segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
                              length_m=2., beta=0.5, phase_index=2., photons_per_m=1.)
    with np.errstate(divide="raise", invalid="raise"):
        field = segment_ballistic_field(points_m=[[1., 0., 1.]], segment=segment, medium=MEDIUM)
    np.testing.assert_array_equal(field.fluence_per_m2, [0.])


@pytest.mark.parametrize("product_rule", [False, True])
def test_closed_cone_has_no_once_scattered_light(product_rule):
    segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
                              length_m=2., beta=0.5, phase_index=2., photons_per_m=1.)
    with np.errstate(divide="raise", invalid="raise"):
        spectrum = segment_first_order([0.0, 0.3], segment, [1., 0., 1.], MEDIUM, kind="hg",
                                       product_rule=product_rule, longitudinal_order=8, azimuth_order=8,
                                       radial_order=8, polar_order=8)
        root, _ = segment.ballistic_root([1., 0., 1.])
    np.testing.assert_array_equal(spectrum, [0j, 0j])
    assert not 0 <= root < segment.length_m


def test_product_rule_converges_far_from_a_ballistic_root():
    """With the peak far outside the segment the tensor rule is already exact."""
    coarse = segment_first_order([0.0], SEGMENT, UNLIT, MEDIUM, kind="hg",
                                 product_rule=True, longitudinal_order=12,
                                 azimuth_order=24)[0]
    fine = segment_first_order([0.0], SEGMENT, UNLIT, MEDIUM, kind="hg",
                               product_rule=True, longitudinal_order=24,
                               azimuth_order=48)[0]
    assert fine.real == pytest.approx(coarse.real, rel=1e-10)


def test_polar_and_product_rules_agree_where_both_converge():
    """Two discretisations of the same integral, sharing only the integrand."""
    polar = segment_first_order([0.0], SEGMENT, UNLIT, MEDIUM, kind="hg",
                                radial_order=20, polar_order=20, epsrel=1e-9)[0]
    product = segment_first_order([0.0], SEGMENT, UNLIT, MEDIUM, kind="hg",
                                  product_rule=True, longitudinal_order=24,
                                  azimuth_order=48)[0]
    assert polar.real == pytest.approx(product.real, rel=1e-5)


def test_polar_rule_handles_a_root_just_past_the_segment_end():
    """A cone that almost reaches the receiver is the slow case for a tensor rule."""
    short = SegmentGeometry((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 2.0, 0.99, 1.34, 1.0)
    coarse = segment_first_order([0.0], short, LIT, MEDIUM, kind="hg",
                                 radial_order=16, polar_order=16, epsrel=1e-8)[0]
    fine = segment_first_order([0.0], short, LIT, MEDIUM, kind="hg",
                               radial_order=24, polar_order=24, epsrel=1e-8)[0]
    assert fine.real == pytest.approx(coarse.real, rel=1e-4)


def test_lit_geometry_polar_rule_converges():
    coarse = segment_first_order([0.0], SEGMENT, LIT, MEDIUM, kind="hg",
                                 radial_order=12, polar_order=12, epsrel=1e-8)[0]
    fine = segment_first_order([0.0], SEGMENT, LIT, MEDIUM, kind="hg",
                               radial_order=20, polar_order=20, epsrel=1e-8)[0]
    assert fine.real == pytest.approx(coarse.real, rel=2e-4)


def test_emission_side_and_arrival_side_agree():
    """Two parametrisations with no common variable, to sampling accuracy."""
    quadrature = segment_first_order([0.0], SEGMENT, UNLIT, MEDIUM, kind="hg",
                                     product_rule=True, longitudinal_order=16,
                                     azimuth_order=32)[0]
    sampled, error = segment_first_order_mc([0.0], SEGMENT, UNLIT, MEDIUM,
                                            kind="hg", samples=200_000,
                                            batches=8, seed=3)
    assert sampled[0].real == pytest.approx(quadrature.real, rel=0.05)
    assert error[0].real > 0


def test_ray_counting_supports_the_analytic_jacobian():
    analytic = segment_ballistic_field(LIT[None, :], SEGMENT, MEDIUM)[0][0]
    counted, error, edge = ballistic_by_ray_counting(
        SEGMENT, LIT, MEDIUM, acceptance_radius_m=0.05, samples=200_000, seed=5)
    assert edge == 0.0
    assert abs(counted - analytic) < 4 * error


def test_segment_geometry_finds_the_ballistic_root():
    geometry = SegmentGeometry.of(SEGMENT)
    root, azimuth = geometry.ballistic_root(LIT)
    assert 0.0 < root < geometry.length_m
    ray = geometry.cone_directions([azimuth])[0]
    point = np.asarray(geometry.start_m, float) + root * np.asarray(geometry.direction)
    towards = LIT - point
    assert np.dot(towards / np.linalg.norm(towards), ray) == pytest.approx(1.0, abs=1e-12)
    assert geometry.ballistic_root(UNLIT)[0] < 0.0


def test_physical_segment_end_is_not_a_sampling_edge():
    """A cone ray from just after the segment start reaches the sphere; the start
    is the end of the emission, not a rim of the sampling window."""
    geometry = SegmentGeometry.of(SEGMENT)
    sine = np.sqrt(1 - geometry.cone_cosine ** 2)
    impact = 10.0
    detector = np.array([impact, 0.0, 0.02 + impact * geometry.cone_cosine / sine])
    assert geometry.ballistic_root(detector)[0] == pytest.approx(0.02)
    counted = ballistic_by_ray_counting(SEGMENT, detector, MEDIUM, acceptance_radius_m=0.05,
                                        samples=20_000, seed=5)
    assert counted.fluence_per_m2 > 0
    assert counted.edge_fraction == 0.0


def test_sin_theta_c_is_zero_for_a_closed_cone_and_exact_for_an_open_one():
    closed = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
                             length_m=2., beta=0.5, phase_index=2., photons_per_m=1.)
    opened = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
                             length_m=2., beta=1., phase_index=2., photons_per_m=1.)
    assert closed.sin_theta_c == 0.0
    assert opened.sin_theta_c == pytest.approx(np.sqrt(3) / 2, rel=1e-15)


def test_henyey_greenstein_needs_no_special_case_at_zero_anisotropy():
    isotropic = Medium(absorption_per_m=1., scattering_per_m=1., g=0., group_index=1.)
    x = np.linspace(-1, 1, 5)
    np.testing.assert_allclose(phase_function(x, isotropic), 1 / (4 * np.pi), rtol=1e-15)


def test_ballistic_field_matches_the_hand_value_with_flight_survival():
    segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
                              length_m=2., beta=1., phase_index=2., photons_per_m=1.)
    medium = Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)
    field = segment_ballistic_field(points_m=[[0., np.sqrt(3) / 2, 1.5]], segment=segment,
                                    medium=medium)
    assert field.fluence_per_m2[0] == pytest.approx(np.exp(-1) / (1.5 * np.pi), rel=1e-12)


def test_particle_speed_is_beta_times_the_vacuum_light_speed():
    """The particle speed is not the group speed of light in the water."""
    from lighthit.constants import C_VACUUM_M_PER_NS
    assert SEGMENT.particle_speed_m_per_ns == pytest.approx(0.99 * C_VACUUM_M_PER_NS, rel=1e-15)
    assert SEGMENT.particle_speed_m_per_ns != MEDIUM.speed_m_per_ns


@pytest.mark.xfail(strict=True, reason="ballistic_by_ray_counting does not treat the closed "
                   "cone (beta * phase_index <= 1): it counts non-unit 'rays' and returns a "
                   "positive fluence where the unscattered fluence is zero")
def test_ray_counting_of_a_closed_cone_is_zero():
    segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
                              length_m=2., beta=0.4, phase_index=1., photons_per_m=1.)
    counted = ballistic_by_ray_counting(segment=segment, detector_m=[0., 0., 1.],
                                        medium=MEDIUM, samples=2000)
    assert counted.fluence_per_m2 == 0.0
