"""Analytic checks of :class:`lighthit.model.DetectorArray`."""
import numpy as np
import pytest

from lighthit.model import DetectorArray
from lighthit.receiver import SphereSurface


def _oms():
    # three OMs on the z axis; OM 0 looks down, OM 1 up, OM 2 along x
    return DetectorArray(
        positions_m=[[0., 0., 0.], [0., 0., 10.], [0., 0., 20.]],
        orientations=[[0., 0., -1.], [0., 0., 3.], [2., 0., 0.]],
        effective_area_m2=[0.1, 0.2, 0.3],
        angular_acceptance=lambda c: 0.5 * (1.0 + c),
        spectral_efficiency=lambda w: (w - 300.0) / 100.0,
        identifiers={"cluster": np.array([7, 7, 8])},
        receiver_surface=SphereSurface(radius_m=[0.21, 0.22, 0.23]))


def test_head_on_cosine_is_the_cosine_between_orientation_and_source_direction():
    oms = _oms()
    # source below all OMs: OM 0 looks at it (+1), OM 1 away (-1), OM 2 sideways (0)
    np.testing.assert_allclose(oms.head_on_cosine([0., 0., -5.]), [1.0, -1.0, 0.0], atol=1e-15)
    # source at (d, 0, 20): OM 2 looks at it; OM 0 sees it at cos = -20 / sqrt(d^2 + 400)
    d = 15.0
    expected = [-20.0 / np.hypot(d, 20.0), 10.0 / np.hypot(d, 10.0), 1.0]
    np.testing.assert_allclose(oms.head_on_cosine([d, 0., 20.]), expected, rtol=1e-15)


def test_angular_weight_is_the_acceptance_at_the_head_on_cosine():
    # a(c) = (1 + c) / 2 at c = 1, -1, 0
    np.testing.assert_allclose(_oms().angular_weight([0., 0., -5.]), [1.0, 0.0, 0.5], atol=1e-15)


def test_spectral_weight_is_the_efficiency_and_refuses_negative_values():
    oms = _oms()
    np.testing.assert_array_equal(oms.spectral_weight([350., 400., 500.]), [0.5, 1.0, 2.0])
    with pytest.raises(ValueError):
        oms.spectral_weight([250.])


def test_subset_keeps_the_selected_oms_and_their_attributes():
    oms = _oms()
    part = oms.subset([2, 0])
    assert len(part) == 2
    np.testing.assert_array_equal(part.positions_m, [[0., 0., 20.], [0., 0., 0.]])
    np.testing.assert_array_equal(part.orientations, [[1., 0., 0.], [0., 0., -1.]])
    np.testing.assert_array_equal(part.effective_area_m2, [0.3, 0.1])
    np.testing.assert_array_equal(part.identifiers["cluster"], [8, 7])
    np.testing.assert_array_equal(part.receiver_surface.radii(2), [0.23, 0.21])
    # the response functions are shared
    assert part.angular_acceptance is oms.angular_acceptance
    np.testing.assert_allclose(part.head_on_cosine([0., 0., -5.]), [0.0, 1.0], atol=1e-15)
