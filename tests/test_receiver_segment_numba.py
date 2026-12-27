"""Helpers of the order 1 segment kernels: frame, panels, azimuth rule, storage bound and their limits."""
import math

import numpy as np
import pytest

from lighthit import _receiver_segment_numba as kernels
from lighthit._receiver_segment_numba import (
    AzimuthRule, FrontClock, Segment, SegmentQuadrature, add_glass_edge_cuts, axis_frame, azimuth_nodes, azimuth_rule,
    cone_root, cut_panels, graded_edges, node_capacity, normal_towards, segment_panel_edges, segment_pencils,
)

COS_C = 1 / 1.35
SIN_C = math.sqrt(1 - COS_C ** 2)
V_NODES, V_WEIGHTS = np.polynomial.legendre.leggauss(6)
A_NODES, A_WEIGHTS = np.polynomial.legendre.leggauss(4)


QUADRATURE = SegmentQuadrature(front_width=2.5, grade_ratio=0.3, grade_min=1e-4, max_relative=0.5, phi_panel=1.0,
                               phi_uniform=16, max_breaks=20000, ax=A_NODES, aw=A_WEIGHTS, gx=V_NODES, gw=V_WEIGHTS)


def om_at(*, across, along):
    """The frame of an axis along z with the OM ``across`` and ``along`` it, m."""
    return axis_frame(np.array([across, 0.0, along]), np.array([0.0, 0.0, 1.0]))


def pencils_of(receiver, start, axis, length=2.0, cone=COS_C, max_breaks=20000, compute_bins=True):
    segment = Segment(start=start, axis=axis, length=length, density=1.3, cone=cone, t0=0.4, dtda=3.4)
    return segment_pencils(receiver=receiver, origin=0.1, R=0.216, speed=0.22, segment=segment,
                           quadrature=QUADRATURE._replace(max_breaks=max_breaks), compute_bins=compute_bins)


@pytest.mark.parametrize('b, z_r', [(1.0, 1.0), (0.3, -2.0), (4.0, 5.0)])
def test_cone_root_is_where_the_cone_passes_through_the_om(b, z_r):
    root = cone_root(b, z_r, COS_C, SIN_C)
    # from the point a = root the OM direction makes the angle theta_c with the axis: tan gamma = b/(z_r - a)
    assert math.atan2(b, z_r - root) == pytest.approx(math.acos(COS_C), rel=1e-12)


def test_axis_frame_is_orthonormal_and_points_to_the_om():
    axis = np.array([0.3, -0.4, math.sqrt(1 - 0.25)])
    displacement = np.array([1.0, 2.0, 3.0])
    frame = axis_frame(displacement, axis)
    assert frame.along == pytest.approx(displacement @ axis, rel=1e-14)
    assert frame.across == pytest.approx(np.linalg.norm(displacement - frame.along * axis), rel=1e-14)
    np.testing.assert_allclose(displacement, frame.along * axis + frame.across * frame.e1, atol=1e-14)
    np.testing.assert_allclose([frame.e1 @ frame.e1, frame.e2 @ frame.e2, frame.e1 @ frame.e2,
                                frame.e1 @ axis, frame.e2 @ axis], [1, 1, 0, 0, 0], atol=1e-14)
    np.testing.assert_allclose(np.cross(axis, frame.e1), frame.e2, atol=1e-14)


@pytest.mark.parametrize('axis', [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.999, 0.0, math.sqrt(1 - 0.999 ** 2)]])
def test_axis_frame_of_an_om_on_the_axis_takes_any_normal(axis):
    # for an axis near x, a x (1, 0, 0) is short and the normal is taken from (0, 1, 0) instead
    axis = np.array(axis)
    frame = axis_frame(5.0 * axis, axis)
    assert frame.across == pytest.approx(0.0, abs=1e-14)
    assert frame.e1 @ frame.e1 == pytest.approx(1.0, abs=1e-14)
    assert frame.e1 @ axis == pytest.approx(0.0, abs=1e-14)


def test_glass_edge_cuts_are_clipped_to_the_segment():
    edges = np.array([0.0, 2.0])
    np.testing.assert_array_equal(add_glass_edge_cuts(edges, 1.0, 2.0, 0.25, 0.5), [0.0, 0.5, 1.5, 2.0])
    # a cone root far outside: both ends clip to the same end of the segment and merge with it
    np.testing.assert_array_equal(add_glass_edge_cuts(edges, 9.0, 2.0, 0.25, 0.5), [0.0, 2.0])
    np.testing.assert_array_equal(add_glass_edge_cuts(edges, -9.0, 2.0, 0.25, 0.5), [0.0, 2.0])


def test_graded_edges_shrink_towards_the_centre_and_stay_inside():
    edges = graded_edges(8.0, 4.0, 1.0, 0.2, 0.5, 64)
    assert edges[0] == 0.0 and edges[-1] == 8.0 and np.all(np.diff(edges) > 0)
    steps = 4.0 - edges[(edges < 4.0) & (edges > 0.0)]
    np.testing.assert_allclose(sorted(steps), [0.25, 0.5, 1.0])


def test_graded_edges_respect_the_storage():
    assert len(graded_edges(8.0, 4.0, 1.0, 1e-9, 0.5, 12)) <= 11


def test_cut_panels_bound_the_front_time_and_the_distance():
    edges = np.array([0.0, 1.0, 3.0])
    cut = cut_panels(edges, om_at(across=1.0, along=1.0), FrontClock(3.4, 1 / 0.21, 1 / 0.22),
                     QUADRATURE._replace(front_width=0.5, max_relative=0.2, max_breaks=512))
    assert cut[0] == 0.0 and cut[-1] == 3.0 and np.all(np.diff(cut) > 0)
    assert set(edges) <= set(cut)
    middle = (cut[1:] + cut[:-1]) / 2
    distance = np.hypot(1.0, 1.0 - middle)
    assert np.all(np.diff(cut) <= 0.2 * distance + 1e-12)
    # the front time dt/da - cos(gamma)/v changes by at most the width on a panel
    slope = np.maximum(abs(3.4 - (1 - middle) / distance / 0.21), abs(3.4 - (1 - middle) / distance / 0.22))
    assert np.all(np.diff(cut) * slope <= 0.5 * 1.3)


def test_cut_panels_keep_the_last_edge_when_the_storage_is_short():
    cut = cut_panels(np.array([0.0, 10.0]), om_at(across=0.1, along=5.0), FrontClock(0.0, 0.0, 0.0),
                     QUADRATURE._replace(front_width=1.0, max_relative=0.001, max_breaks=8))
    assert len(cut) == 8 and cut[-1] == 10.0


def test_panel_edges_of_an_om_on_the_axis_use_the_cutting_alone():
    segment = Segment(start=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]), length=2.0, density=1.0, cone=COS_C,
                      t0=0.0, dtda=0.0)
    edges = segment_panel_edges(om_at(across=0.0, along=5.0), segment, FrontClock(0.0, 0.0, 0.0),
                                QUADRATURE._replace(front_width=1.0, grade_ratio=0.5, grade_min=0.01,
                                                    max_relative=0.5, max_breaks=256))
    assert edges[0] == 0.0 and edges[-1] == 2.0
    # with delta = L the grading puts one edge, the centre, at the end nearer to the OM
    assert np.all(np.diff(edges) <= 0.5 * np.hypot(0.0, 5.0 - edges[1:]) + 1e-12)


def test_azimuth_rule_is_uniform_on_the_axis_and_far_from_the_cone():
    on_axis = azimuth_rule(0.0, COS_C, SIN_C, 0.05, kernels.FAR_FROM_CONE)
    assert on_axis.uniform and on_axis.sigma == 1.0
    np.testing.assert_array_equal(on_axis.intervals, [-math.pi, math.pi])
    far = azimuth_rule(2.0, COS_C, SIN_C, 0.01, kernels.FAR_FROM_CONE)
    assert far.uniform
    # the same angle, but a glass so wide that the cone crosses its edge: graded, with the crossing as an edge
    wide = azimuth_rule(2.0, COS_C, SIN_C, 1.3, kernels.FAR_FROM_CONE)
    assert not wide.uniform and len(wide.intervals) == 5


def test_azimuth_rule_crossing_is_on_the_edge_of_the_glass():
    gamma, alpha = 0.8, 0.2
    rule = azimuth_rule(gamma, COS_C, SIN_C, alpha, kernels.FAR_FROM_CONE)
    phi_cross = rule.sigma * math.sinh(rule.intervals[3])
    # the direction on the cone at the azimuth phi_cross makes the angle alpha with the direction to the OM
    cos_theta = math.cos(gamma) * COS_C + math.sin(gamma) * SIN_C * math.cos(phi_cross)
    assert cos_theta == pytest.approx(math.cos(alpha), rel=1e-12)
    assert rule.intervals[0] == -rule.intervals[-1]
    assert rule.sigma * math.sinh(rule.intervals[-1]) == pytest.approx(math.pi, rel=1e-12)


@pytest.mark.parametrize('gamma, alpha', [(math.acos(COS_C), 0.05), (1.0, 0.3), (2.0, 1.0), (0.2, 0.02)])
def test_azimuth_nodes_weights_add_up_to_one_and_integrate_cosines(gamma, alpha):
    rule = azimuth_rule(gamma, COS_C, SIN_C, alpha, kernels.FAR_FROM_CONE)
    nodes = azimuth_nodes(rule, V_NODES, V_WEIGHTS, 1.0, 16)
    assert nodes.weight.sum() == pytest.approx(1.0, abs=1e-9)
    assert np.all(abs(nodes.phi) < math.pi)
    # the mean of cos(phi)^2 over the circle is 1/2
    assert (nodes.weight * np.cos(nodes.phi) ** 2).sum() == pytest.approx(0.5, abs=1e-4)


def test_azimuth_nodes_of_the_uniform_rule_are_midpoints():
    nodes = azimuth_nodes(AzimuthRule(True, 1.0, np.array([-math.pi, math.pi])), V_NODES, V_WEIGHTS, 1.0, 8)
    np.testing.assert_allclose(nodes.phi, -math.pi + (np.arange(8) + 0.5) * math.pi / 4, atol=1e-14)
    np.testing.assert_array_equal(nodes.weight, 1 / 8)


def test_node_capacity_bounds_the_azimuth_nodes_of_every_point():
    r_max, radius = 6.0, 0.216
    per_point = node_capacity(2, 1, len(V_NODES), r_max, radius, 1.0, 16)
    for r in np.linspace(radius * 1.01, r_max, 25):
        for gamma in np.linspace(0.0, math.pi, 41):
            rule = azimuth_rule(gamma, COS_C, SIN_C, math.asin(radius / r), kernels.FAR_FROM_CONE)
            assert len(azimuth_nodes(rule, V_NODES, V_WEIGHTS, 1.0, 16).phi) <= per_point


def test_normal_towards_is_orthonormal_and_rebuilds_the_ray():
    direction = np.array([0.0, 0.6, 0.8])
    ray = np.array([0.8, 0.0, 0.6])
    normal = normal_towards(ray, direction)
    assert normal.x_hat @ direction == pytest.approx(0.0, abs=1e-15)
    assert np.linalg.norm(normal.x_hat) == pytest.approx(1.0, abs=1e-15)
    np.testing.assert_allclose(normal.cos_theta * direction + normal.sin_theta * normal.x_hat, ray, atol=1e-15)


@pytest.mark.parametrize('direction', [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.6, 0.0, 0.8], [0.0, 1.0, 0.0]])
def test_normal_towards_an_om_along_the_pencil_takes_a_normal_to_the_pencil(direction):
    direction = np.array(direction)
    normal = normal_towards(direction.copy(), direction)
    assert normal.sin_theta == 0.0 and normal.cos_theta == 1.0
    assert normal.x_hat @ direction == pytest.approx(0.0, abs=1e-15)
    assert np.linalg.norm(normal.x_hat) == pytest.approx(1.0, abs=1e-15)


@pytest.mark.parametrize('receiver, start, axis', [
    ([6.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]),      # on the axis, axis along x
    ([0.0, 0.0, 6.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),      # on the axis, axis along z
    ([0.5, 0.0, 1.0], [0.0, 0.0, -4.0], [0.0, 0.0, 1.0]),     # cone root before the segment
    ([3.0, 0.0, -5.0], [0.0, 0.0, -4.0], [0.0, 0.0, 1.0]),    # OM behind the segment
])
def test_segment_weights_add_up_to_the_photons_of_the_segment(receiver, start, axis):
    for compute_bins in (True, False):
        pencils = pencils_of(np.array(receiver), np.array(start), np.array(axis), length=2.0,
                             compute_bins=compute_bins)
        assert pencils.weights.sum() == pytest.approx(1.3 * 2.0, rel=1e-7)
        assert (pencils.clocks == 0).all() == (not compute_bins)


def test_segment_stays_inside_the_storage_estimate_for_glass_grazing():
    # the cone edge touches the glass: the case that sets the largest number of azimuth nodes
    for z in np.linspace(-3.0, 3.0, 13):
        pencils = pencils_of(np.array([0.3, 0.0, z]), np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0]))
        assert len(pencils.radii) > 0


def test_segment_rejects_what_it_cannot_integrate():
    start, axis = np.array([0.0, 0.0, -1.0]), np.array([0.0, 0.0, 1.0])
    with pytest.raises(ValueError, match='above Cherenkov threshold'):
        pencils_of(np.array([1.0, 0.0, 0.0]), start, axis, cone=1.0)
    with pytest.raises(ValueError, match='inside glass'):
        pencils_of(np.array([0.0, 0.1, 0.0]), np.array([0.0, 0.0, -0.05]), axis, length=0.1)
    with pytest.raises(ValueError, match='max_a_breaks'):
        pencils_of(np.array([1.0, 0.0, 0.0]), start, axis, max_breaks=3)
