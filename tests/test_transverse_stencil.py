"""The five-point stencil keeps the five moments of the light of a slice, and only those."""
import numpy as np
import pytest

from lighthit.axial_source import AxisFrame
from lighthit.transverse_stencil import (ARMS, StencilLayout, TransverseMoments,
                                         axis_stencil_layout, five_point_values, stencil_points,
                                         translate_moments, transverse_moment_factors)

FRAME = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
                  first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))


def cloud(seed: int, count: int = 400):
    """Random points of a slice with complex weights (channels times frequencies)."""
    rng = np.random.default_rng(seed)
    x, y = rng.normal(0.02, 0.07, count), rng.normal(-0.01, 0.05, count)
    weights = rng.normal(size=(count, 3, 2)) + 1j * rng.normal(size=(count, 3, 2))
    return x, y, weights


def moments_of(x, y, weights) -> TransverseMoments:
    return TransverseMoments(m0=np.einsum("p,pcw->cw", np.ones_like(x), weights),
                             mx=np.einsum("p,pcw->cw", x, weights),
                             my=np.einsum("p,pcw->cw", y, weights),
                             mxx=np.einsum("p,pcw->cw", x * x, weights),
                             myy=np.einsum("p,pcw->cw", y * y, weights))


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("stencil_m", [0.05, 0.2])
def test_the_five_points_have_the_five_moments_of_a_random_cloud(seed, stencil_m):
    x, y, weights = cloud(seed)
    moments = moments_of(x, y, weights)
    values = five_point_values(moments, stencil_m)
    points = np.array([(0.0, 0.0)] + [(stencil_m * a, stencil_m * b) for a, b in ARMS])
    stencil = moments_of(points[:, 0], points[:, 1], np.stack(values))
    for name in ("m0", "mx", "my", "mxx", "myy"):
        scale = np.abs(getattr(moments, name)).max()
        np.testing.assert_allclose(getattr(stencil, name), getattr(moments, name),
                                   rtol=0, atol=1e-13 * scale)


def test_the_mixed_and_third_moments_are_not_kept():
    x, y, weights = cloud(4)
    stencil_m = 0.2
    values = np.stack(five_point_values(moments_of(x, y, weights), stencil_m))
    points = np.array([(0.0, 0.0)] + [(stencil_m * a, stencil_m * b) for a, b in ARMS])
    # the five points have no mixed moment, and sum(a x^3) = s^2 M_x
    assert np.all(np.einsum("p,pcw->cw", points[:, 0] * points[:, 1], values) == 0)
    np.testing.assert_allclose(np.einsum("p,pcw->cw", points[:, 0] ** 3, values),
                               stencil_m ** 2 * np.einsum("p,pcw->cw", x, weights), rtol=1e-12)
    assert not np.allclose(np.einsum("p,pcw->cw", x * y, weights), 0)


def test_moments_about_the_centroid_are_those_of_the_shifted_cloud():
    x, y, weights = cloud(5)
    centre = np.array([0.04, -0.03])
    moved = translate_moments(moments_of(x, y, weights), centre)
    direct = moments_of(x - centre[0], y - centre[1], weights)
    for name in ("m0", "mx", "my", "mxx", "myy"):
        np.testing.assert_allclose(getattr(moved, name), getattr(direct, name), rtol=1e-12,
                                   atol=1e-14)


def test_the_moment_factors_are_the_transverse_monomials():
    offsets = np.array([[0.1, -0.2, 3.0], [0.0, 0.5, -1.0]])
    factors = transverse_moment_factors(offsets, FRAME, 5)
    np.testing.assert_allclose(factors, [[1, 0.1, -0.2, 0.01, 0.04], [1, 0.0, 0.5, 0.0, 0.25]],
                               rtol=1e-15)
    np.testing.assert_array_equal(transverse_moment_factors(offsets, FRAME, 1), np.ones((2, 1)))


def test_a_slice_is_wide_when_its_rms_radius_exceeds_the_threshold():
    # two slices with the light at 0.02 m and 0.05 m from the axis
    light = np.zeros((2, 5))
    light[:, 0] = 1.0
    light[:, 3] = [0.02 ** 2, 0.05 ** 2]
    layout = axis_stencil_layout(light, threshold_m=0.03, fields=1)
    assert layout.wide.tolist() == [False, True]
    assert layout.wide_index.tolist() == [-1, 0]


def test_points_are_centres_then_arms_in_the_order_of_the_wide_slices():
    layout = StencilLayout(wide=np.array([True, False, True]), centroid_m=np.zeros((3, 2)),
                           needed=np.ones((3, 5), bool), wide_index=np.array([0, -1, 1]))
    points = stencil_points(np.array([0.0, 1.0, 2.0]), layout, stencil_m=0.2,
                            stencil_center="axis", transverse="stencil")
    assert points.z_m.tolist() == [0.0, 1.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0, 0.0, 2.0]
    assert layout.point_ids(2) == [2, 4, 6, 8, 10]
    np.testing.assert_array_equal(points.transverse_m[layout.point_ids(2)],
                                  [[0, 0], [0.2, 0], [-0.2, 0], [0, 0.2], [0, -0.2]])
