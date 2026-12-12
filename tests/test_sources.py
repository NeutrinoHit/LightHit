"""Analytic and limiting cases of lighthit.sources."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lighthit.constants import C_VACUUM_M_PER_NS, FINE_STRUCTURE
from lighthit.sources import (CherenkovTrack, SourcePose, SpectralLightElements, SyntheticShower,
                              light_axis)


def straight_track(length_m=3.0, beta=0.9):
    return CherenkovTrack.centered([1.0, -2.0, 3.0], [0.3, 0.2, 0.93], length_m, beta=beta)


def test_the_spectrum_of_a_track_is_frank_tamm():
    """dN/dlambda = 2 pi alpha L (1 - 1/(beta n)^2) / lambda^2, zero at the threshold."""
    beta, length_m = 0.9, 3.0
    elements = straight_track(length_m, beta).to_elements()
    wavelength_nm = np.array([350.0, 450.0, 600.0])
    n = np.array([1.36, 1.345, 1.33])
    closed = (2 * np.pi * FINE_STRUCTURE * 1e9 * length_m * (1 - 1 / (beta * n) ** 2)
              / wavelength_nm ** 2)
    got = elements.photon_density_per_nm(wavelength_nm, n).sum(axis=0)
    np.testing.assert_allclose(got, closed, rtol=1e-13)
    at_threshold = elements.photon_density_per_nm([400.0], [1 / beta]).sum()
    assert abs(at_threshold) < 1e-9 * closed[0]


def test_track_light_does_not_depend_on_the_element_length():
    track = straight_track()
    light = [track.to_elements(step_m=step).coefficient0.sum() for step in (0.05, 0.5, 5.0)]
    np.testing.assert_allclose(light, light[0], rtol=1e-14)
    elements = track.to_elements(step_m=0.5)
    # the times follow the particle: t = t0 + l / (beta c)
    np.testing.assert_allclose(elements.end_ns[-1], track.length_m / (track.beta * C_VACUUM_M_PER_NS),
                               rtol=1e-14)


def test_the_two_fields_give_the_light():
    elements = straight_track().to_elements()
    n = 1.34
    field0, field2 = elements.field(0, phase_index=n), elements.field(2, phase_index=n)
    np.testing.assert_allclose(field0.photons - field2.photons / n ** 2,
                               elements.coefficient0 + elements.coefficient2 / n ** 2, rtol=1e-15)
    np.testing.assert_allclose(field0.cone_cosine, 1 / (elements.beta * n), rtol=1e-15)


def test_earliest_arrival_is_the_minimum_over_the_track():
    track = straight_track(length_m=20.0, beta=0.99)
    group_index = 1.38
    receivers = np.array([[1.0, 8.0, 3.0], [15.0, -2.0, 30.0], [-5.0, -9.0, -10.0]])
    along = np.linspace(0.0, track.length_m, 200001)
    emission = track.start_m + along[:, None] * track.direction
    for receiver, earliest in zip(receivers, track.earliest_arrival_ns(receivers, group_index)):
        arrival = (track.time_ns + along / (track.beta * C_VACUUM_M_PER_NS)
                   + np.linalg.norm(receiver - emission, axis=1) * group_index / C_VACUUM_M_PER_NS)
        assert earliest == pytest.approx(arrival.min(), rel=1e-9)
        assert earliest <= arrival.min() + 1e-12


def test_slow_light_leaves_the_start_of_the_track():
    """beta n_g <= 1: the arrival time grows along the track."""
    track = straight_track(length_m=5.0, beta=0.7)
    receiver = track.start_m + 5.0 * np.array([0.0, 0.0, 1.0])
    earliest = track.earliest_arrival_ns([receiver], 1.38)[0]
    assert earliest == pytest.approx(5.0 * 1.38 / C_VACUUM_M_PER_NS, rel=1e-14)


def test_the_axis_of_a_line_is_the_line():
    track = straight_track()
    axis = light_axis(track.to_elements(step_m=0.1))
    np.testing.assert_allclose(axis.direction, track.direction, atol=1e-12)
    np.testing.assert_allclose(axis.centre_m, track.start_m + 0.5 * track.length_m * track.direction,
                               atol=1e-12)


def test_the_axis_of_one_point_is_the_mean_direction():
    """All midpoints at one point: the covariance is zero and the axis is the mean direction."""
    direction = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0]])
    elements = SpectralLightElements(
        start_m=-0.05 * direction, direction=direction, length_m=np.full(2, 0.1),
        coefficient0=np.array([3.0, 1.0]), coefficient2=np.array([-3.0, -1.0]),
        beta=np.ones(2), start_ns=np.zeros(2), end_ns=np.ones(2),
        row_index=np.arange(2), uid=np.zeros(2, np.int64))
    expected = np.array([0.0, 0.25, 0.75]) / np.linalg.norm([0.0, 0.25, 0.75])
    np.testing.assert_allclose(light_axis(elements).direction, expected, atol=1e-12)


def test_placing_a_shower_moves_its_axis_and_keeps_its_light():
    shower = SyntheticShower.gaussian(SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]), seed=4)
    pose = SourcePose([10.0, -3.0, 7.0], [-0.6, 0.0, -0.8], time_ns=12.0)
    placed = shower.placed(pose)
    np.testing.assert_allclose(placed.centroid_m, pose.position_m, atol=1e-10)
    np.testing.assert_allclose(placed.principal_axis, pose.direction, atol=1e-10)
    assert placed.elements.start_ns.min() == pytest.approx(12.0, abs=1e-12)
    np.testing.assert_array_equal(placed.elements.coefficient0, shower.elements.coefficient0)
    # an opposite direction is the half turn
    flipped = shower.placed(SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, -1.0]))
    np.testing.assert_allclose(flipped.principal_axis, [0.0, 0.0, -1.0], atol=1e-10)


def test_a_rigid_motion_keeps_lengths_and_extent():
    elements = SyntheticShower.gaussian(SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])).elements
    rotation = Rotation.from_rotvec([0.2, 0.5, -0.3]).as_matrix()
    moved = elements.moved(rotation=rotation, translation=[4.0, -2.0, 7.0], delay_ns=11.0)
    assert moved.extent_m == pytest.approx(elements.extent_m, rel=1e-12)
    np.testing.assert_allclose(moved.start_ns, elements.start_ns + 11.0)
    with pytest.raises(ValueError):
        elements.moved(rotation=np.diag([1.0, 1.0, -1.0]))


def test_the_synthetic_shower_has_its_track_length():
    shower = SyntheticShower.gaussian(SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                                      charged_track_length_m=42.0, beta=1.0)
    assert shower.elements.coefficient0.sum() == pytest.approx(
        2 * np.pi * FINE_STRUCTURE * 1e9 * 42.0, rel=1e-14)
    np.testing.assert_allclose(shower.elements.coefficient2, -shower.elements.coefficient0)


def test_joined_keeps_the_spread_and_subset_keeps_the_rows():
    track = straight_track().to_elements(step_m=1.0)
    spread = SpectralLightElements(**{**track.__dict__, "direction_kappa": np.full(len(track), 50.0)})
    joined = SpectralLightElements.joined(track, spread)
    assert np.isinf(joined.direction_kappa[:len(track)]).all()
    np.testing.assert_array_equal(joined.direction_kappa[len(track):], 50.0)
    kept = joined.subset(np.arange(len(joined)) % 2 == 0)
    assert len(kept) == (len(joined) + 1) // 2
