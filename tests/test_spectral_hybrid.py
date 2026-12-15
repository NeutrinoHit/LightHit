"""The hybrid route of spectral cones (lighthit.spectral_hybrid): the pieces around its two passes."""
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from lighthit.axial_source import AxisFrame
from lighthit.ge2_kernel_store import example_ge2_kernel
from lighthit.hybrid_orders import source_pieces
from lighthit.shower_basis import ShowerBasis
from lighthit.spectral_bands import BandApplication, FusionCounts
from lighthit.spectral_hybrid import (FUSED_BANDS, FUSED_BANDS_AXIAL, N_ORDERS, ORDER_0, ORDER_1,
                                      ORDER_GE2, SELECTION_SLACK_M, PieceKey, PointSetKey, Stopwatch,
                                      charge_by_order, check_points_match, emitting_elements,
                                      full_point_selection, fused_band_limit, pair_screen_bin_bound,
                                      pair_tolerance_pe, point_photons, readout_bins, run_is_closed,
                                      spectrum_with_charge, threshold_is_ambiguous,
                                      zero_frequency_pass)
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


def test_the_spectrum_with_charge_is_a_copy_whose_zero_frequency_row_is_the_charge():
    spectrum = np.ones((3, 2), complex)
    charge = np.array([[0., 0., 0.5], [0., 0., 0.25]])
    with_charge = spectrum_with_charge(spectrum, charge)
    np.testing.assert_array_equal(with_charge[0].real, [0.5, 0.25])
    np.testing.assert_array_equal(with_charge[1:], spectrum[1:])
    np.testing.assert_array_equal(spectrum, 1.)


def test_the_photons_of_a_point_come_from_its_strongest_channel():
    channels = np.zeros((2, 3, 1), complex)
    channels[0, 1, 0] = -3j
    channels[1, 0, 0] = 1.
    photons = point_photons(SimpleNamespace(channels=channels), weight_nm=2.)
    np.testing.assert_allclose(photons, np.sqrt(4 * np.pi) * np.array([6., 2.]), rtol=1e-14)


def test_the_charge_of_the_zero_frequency_pass_scales_with_the_area_of_the_om():
    kernel = example_ge2_kernel()
    oms = kernel.detector
    bundle = kernel.ge2_kernel_store().bundle(kernel, [0, 1, 2])
    steps = replace(CherenkovTrack([0., 0., 0.], [0., 0., 1.], 2.).to_elements(step_m=0.5),
                    cone_model="spectral")
    basis = ShowerBasis(radial_high_m=20.)
    pieces = source_pieces(steps, basis, azimuthal_degree=0)
    frames = [AxisFrame.of(piece.elements.field(0, phase_index=1.35)) for piece in pieces]
    setup = BandApplication(
        bundle=bundle, zero_bundle=bundle, omega_per_ns=kernel.config.omega_per_ns,
        receivers_m=oms.positions_m, look_directions=-oms.orientations,
        alpha=kernel.acceptance()["alpha"], area_m2=np.full(1, 0.15),
        weight_nm=kernel.wavelength.weight_nm, efficiency=np.full(2, 0.25),
        radial_window_m=(2., 20.), tolerance_pe=0., pieces=len(pieces))

    def charge(area_m2):
        zero = zero_frequency_pass(
            kernel, pieces, frames=frames, references=[None], basis=basis,
            setup=replace(setup, area_m2=np.full(1, area_m2)), counts=FusionCounts(),
            representation="basis", near_points="raise")
        return zero.charge_pe[0]

    assert charge(0.30) == pytest.approx(2. * charge(0.15), rel=1e-12)


def test_the_charge_by_order_puts_the_prompt_orders_before_the_basis_order():
    charge = charge_by_order(np.array([0.5, 0.25]), np.array([[0.1, 0.2], [0.3, 0.4]]))
    assert charge.shape == (2, N_ORDERS)
    np.testing.assert_array_equal(charge[:, ORDER_0], [0.1, 0.3])
    np.testing.assert_array_equal(charge[:, ORDER_1], [0.2, 0.4])
    np.testing.assert_array_equal(charge[:, ORDER_GE2], [0.5, 0.25])


def test_an_axial_piece_fuses_more_bands_than_a_piece_with_azimuthal_harmonics():
    axial = SimpleNamespace(azimuthal_degree=0)
    harmonic = SimpleNamespace(azimuthal_degree=2)
    assert fused_band_limit(axial) == FUSED_BANDS_AXIAL
    assert fused_band_limit(harmonic) == FUSED_BANDS


def test_points_that_differ_from_the_charge_pass_are_refused():
    zero_points = np.array([[0., 0., 0.], [1., 0., 0.], [2., 0., 0.]])
    selected = np.array([True, False, True])
    same = SimpleNamespace(points_m=lambda: zero_points[selected])
    check_points_match(same, zero_points=zero_points, selected_points=selected)
    shifted = SimpleNamespace(points_m=lambda: zero_points[selected] + 1e-9)
    with pytest.raises(ValueError, match="differ between zero and full"):
        check_points_match(shifted, zero_points=zero_points, selected_points=selected)


def test_the_readout_bound_is_the_pair_screen_bound_and_zero_without_a_tolerance():
    omega = np.linspace(0., 1.2, 9)
    edges = np.array([0., 10., 20.])
    prompt = SimpleNamespace(computed=np.ones(1, bool), bins_orders_pe=np.zeros((1, 2, 2)))
    origins = SimpleNamespace(time_origin_ns=np.zeros(1))
    common = dict(prompt=prompt, spectrum_pe=np.zeros((9, 1), complex), charge=np.zeros((1, 3)),
                  active=np.zeros(1, bool), omega_per_ns=omega, output_omega_per_ns=omega,
                  origins=origins, relative_time_edges_ns=edges)
    screened = readout_bins(**common, tolerance_pe=1e-3)
    np.testing.assert_array_equal(
        screened.bin_error_bound_pe,
        pair_screen_bin_bound(omega, omega, relative_time_edges_ns=edges, tolerance_pe=1e-3))
    assert screened.components_pe.shape == (1, 2, N_ORDERS)
    np.testing.assert_array_equal(readout_bins(**common, tolerance_pe=0.).bin_error_bound_pe, 0.)
