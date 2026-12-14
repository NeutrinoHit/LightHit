"""The hybrid route of spectral cones (lighthit.spectral_hybrid): the pieces around its two passes."""
import numpy as np
import pytest

from lighthit.spectral_hybrid import (ORDER_GE2, SELECTION_SLACK_M, PieceKey, PointSetKey, Stopwatch,
                                      emitting_elements, full_point_selection, pair_screen_bin_bound,
                                      pair_tolerance_pe, run_is_closed, threshold_is_ambiguous)
from lighthit.sources import CherenkovTrack


def test_the_tolerance_of_all_applications_adds_up_to_the_tolerance_of_the_spectrum():
    pieces, bands, epsilon = 3, 5, 0.03
    assert pair_tolerance_pe(tolerance_pe=epsilon, pieces=pieces, bands=bands) * pieces * bands == pytest.approx(epsilon)


def test_the_pair_screen_bound_is_linear_in_the_tolerance_and_zero_without_it():
    omega = np.linspace(0., 1.2, 9)
    edges = np.array([0., 5., 10., 20.])
    one = pair_screen_bin_bound(omega, omega, relative_time_edges_ns=edges, tolerance_pe=1e-3)
    assert one.shape == (3,)
    np.testing.assert_allclose(pair_screen_bin_bound(omega, omega, relative_time_edges_ns=edges, tolerance_pe=3e-3),
                               3 * one, rtol=1e-12)
    np.testing.assert_array_equal(
        pair_screen_bin_bound(omega, omega, relative_time_edges_ns=edges, tolerance_pe=0.), 0.)


def test_the_pair_screen_bound_with_a_denser_readout_still_bounds_every_bin():
    omega = np.linspace(0., 1.2, 5)
    dense = np.linspace(0., 1.2, 17)
    edges = np.array([0., 10., 20.])
    bound = pair_screen_bin_bound(omega, dense, relative_time_edges_ns=edges, tolerance_pe=1e-3)
    assert bound.shape == (2,) and np.all(bound > 0)


def test_the_selection_keeps_a_point_exactly_on_the_edge_of_the_window():
    receivers = np.array([[0., 0., 0.]])
    points = {PieceKey(0, "track"): np.array([[30., 0., 0.], [30. + 1e-3, 0., 0.]])}
    selected = full_point_selection(points, receivers, 30.)[PointSetKey("track", 2)]
    assert selected.tolist() == [True, False]
    assert SELECTION_SLACK_M < 1e-3


def test_bands_of_a_piece_with_the_same_points_share_the_union_of_their_masks():
    receivers = np.array([[0., 0., 0.]])
    points = {PieceKey(0, "track"): np.array([[1., 0., 0.], [50., 0., 0.]]),
              PieceKey(1, "track"): np.array([[1., 0., 0.], [50., 0., 0.]])}
    assert list(full_point_selection(points, receivers, 10.)) == [PointSetKey("track", 2)]


def test_no_active_om_selects_no_point():
    points = {PieceKey(0, "track"): np.array([[1., 0., 0.]])}
    selected = full_point_selection(points, np.empty((0, 3)), 10.)[PointSetKey("track", 1)]
    assert not selected.any()


def test_a_run_of_fused_bands_is_closed_by_its_length_a_gap_or_a_different_point_count():
    from types import SimpleNamespace
    run = [SimpleNamespace(band=2, source=SimpleNamespace(z_m=np.zeros(7)))]
    assert not run_is_closed(run, band=3, n_points=7, max_bands=2)
    assert run_is_closed(run, band=3, n_points=7, max_bands=1)
    assert run_is_closed(run, band=4, n_points=7, max_bands=2)
    assert run_is_closed(run, band=3, n_points=6, max_bands=2)


def test_the_threshold_is_ambiguous_only_within_the_tolerance():
    charge = np.zeros((2, 3))
    charge[0, ORDER_GE2] = 0.3
    charge[1, ORDER_GE2] = 0.45
    assert threshold_is_ambiguous(charge, threshold_pe=0.5, tolerance_pe=0.06)
    assert not threshold_is_ambiguous(charge, threshold_pe=0.5, tolerance_pe=0.04)
    assert not threshold_is_ambiguous(charge, threshold_pe=0.45, tolerance_pe=0.0)


def test_the_cherenkov_threshold_cuts_the_slow_elements():
    track = CherenkovTrack([0., 0., 0.], [0., 0., 1.], 2., beta=1.0).to_elements(step_m=0.5)
    assert emitting_elements(track, 1.35) is track
    slow = CherenkovTrack([0., 0., 0.], [0., 0., 1.], 2., beta=1. / 1.35 - 1e-3).to_elements(step_m=0.5)
    with pytest.raises(ValueError, match="below Cherenkov threshold"):
        emitting_elements(slow, 1.35)


def test_the_stopwatch_adds_up_its_blocks():
    clock = Stopwatch()
    with clock:
        pass
    first = clock.seconds
    with clock:
        pass
    assert 0. <= first <= clock.seconds
