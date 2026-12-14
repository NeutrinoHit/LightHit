"""Order 1 of straight pieces: the prompt driver and the polyline of the primary."""
import numpy as np
import pytest

import lighthit as lh
from lighthit.muon.muon_integral import order1_integrals
from lighthit.muon.primary_polyline import fit_primary_polyline


def primary():
    return lh.CherenkovTrack([0., 0., -20.], [0., 0., 1.], 40.,
                             cone_model="spectral").to_elements(step_m=.1)


def test_order1_of_a_straight_piece_equals_transport_prompt():
    """``order1_integrals`` is step 5 of ``transport_prompt`` for a spectral cone (segment algorithm)."""
    pytest.importorskip("numba")
    from lighthit.examples.glass_tables import example_glass_kernel
    kernel = example_glass_kernel([[3., 0., 0.], [5., 4., 2.], [0., 9., -6.]])
    piece = lh.CherenkovTrack([0., 0., -10.], [0., 0., 1.], 20., cone_model="spectral").to_elements(step_m=20.)
    origins = np.array([0., 5., 10.])
    config = lh.PromptConfig(element_method="segment", screen=False)
    direct = order1_integrals(kernel, piece, time_origin_ns=origins, config=config)
    from lighthit.prompt import transport_prompt
    prompt = transport_prompt(kernel, piece, config, compute_bins_for_all=True, time_origin_ns=origins)
    assert np.all(prompt.computed)
    np.testing.assert_allclose(direct.charge_pe, prompt.charge_orders_pe[:, 1], rtol=1e-12)
    np.testing.assert_allclose(direct.bins_pe, prompt.bins_orders_pe[:, :, 1], rtol=1e-12, atol=1e-15)


def test_polyline_order1_converges_to_the_steps(tmp_path):
    """The pieces of a straight track give the order 1 of its 400 steps."""
    pytest.importorskip("numba")
    medium = lh.SpectralMedium([350., 610.], [.08, .05], [.03, .02],
                               [1.35, 1.335], [1.40, 1.35], g=.9)
    from lighthit.examples.glass_tables import build_first_entry_tables
    det = lh.DetectorArray([[5., 0., 0.], [20., 5., 0.], [0., 0., 30.]],
                           [[0., 0., 1.]]*3, .05,
                           lambda x: np.ones_like(x), lambda w: .25*np.ones_like(w),
                           receiver_surface=lh.SphereSurface(.216))
    config = lh.KernelConfig(wavelength_nodes=2, threshold_pe=0.,
                             relative_time_edges_ns=np.arange(-20., 300., 5.),
                             cache_directory=tmp_path, first_entry_tables=tmp_path / "glass")
    kernel = lh.TransportKernel(medium, det, config)
    build_first_entry_tables(kernel, tmp_path / "glass", np.geomspace(3., 100., 24))
    source = primary()
    origins = lh.CherenkovTrack([0., 0., -20.], [0., 0., 1.], 40.).earliest_arrival_ns(det.positions_m, 1.35)
    reference = order1_integrals(kernel, source, time_origin_ns=origins)
    fit = fit_primary_polyline(source)
    assert len(fit.elements) == 1
    fitted = order1_integrals(kernel, fit.elements, time_origin_ns=origins)
    np.testing.assert_allclose(fitted.charge_pe, reference.charge_pe, rtol=1e-3)
    assert np.max(np.abs(fitted.bins_pe - reference.bins_pe).sum(1) / np.abs(reference.bins_pe).sum(1)) < .005
    assert np.all(fitted.charge_pe > 0)


def test_polyline_allows_roundoff_at_contiguous_step_joins():
    source = primary().subset(np.arange(len(primary())) < 2)
    starts, t0, t1 = source.start_m.copy(), source.start_ns.copy(), source.end_ns.copy()
    starts[1, 2] = np.nextafter(starts[1, 2], np.inf)
    t0[1] = np.nextafter(t0[1], np.inf)
    t1[1] = np.nextafter(t1[1], np.inf)
    from dataclasses import replace
    fit = fit_primary_polyline(replace(source, start_m=starts, start_ns=t0, end_ns=t1))
    assert len(fit.elements) == 1


def test_polyline_checks_every_internal_endpoint_not_only_midpoints():
    angle = 4e-4
    direction = np.column_stack((np.array([1., -1., -1., 1.]) * np.sin(angle),
                                 np.zeros(4), np.full(4, np.cos(angle))))
    length = np.full(4, .25)
    ends = np.cumsum(length[:, None] * direction, axis=0)
    starts = np.vstack((np.zeros((1, 3)), ends[:-1]))
    times = np.arange(5) * .25 / .299792458
    source = lh.SpectralLightElements(
        starts, direction, length, length, -length, np.ones(4),
        times[:-1], times[1:], np.arange(4), np.zeros(4, int), cone_model="spectral")
    tolerance = 7.5e-5
    from lighthit.muon.primary_polyline import PrimaryPolylineConfig
    fit = fit_primary_polyline(source, config=PrimaryPolylineConfig(max_length_m=1., position_tolerance_m=tolerance))
    largest = 0.
    for piece, (lo, hi) in enumerate(fit.ranges):
        delta = np.vstack((starts[lo:hi], ends[lo:hi])) - fit.elements.start_m[piece]
        axis = fit.elements.direction[piece]
        coordinate = np.clip(delta @ axis, 0., fit.elements.length_m[piece])
        largest = max(largest, np.linalg.norm(delta - coordinate[:, None] * axis, axis=1).max())
    assert largest <= tolerance
    assert fit.largest("position_m") == pytest.approx(largest, abs=1e-14)


def test_closed_cone_at_every_node_gives_exactly_zero_order1():
    pytest.importorskip("numba")
    from lighthit.examples.glass_tables import example_glass_kernel
    kernel = example_glass_kernel([[3., 0., 0.]])
    slow = lh.CherenkovTrack([0., 0., -10.], [0., 0., 1.], 20., beta=.5,
                             cone_model="spectral").to_elements(step_m=20.)
    result = order1_integrals(kernel, slow, time_origin_ns=np.zeros(1))
    np.testing.assert_array_equal(result.charge_pe, 0.)
    np.testing.assert_array_equal(result.bins_pe, 0.)
    assert result.metadata["wavelengths"] == []


def test_inputs_are_checked_with_the_received_values():
    pytest.importorskip("numba")
    from lighthit.examples.glass_tables import example_glass_kernel
    kernel = example_glass_kernel([[3., 0., 0.]])
    piece = lh.CherenkovTrack([0., 0., -10.], [0., 0., 1.], 20., cone_model="spectral").to_elements(step_m=20.)
    with pytest.raises(ValueError, match="got 'auto'"):
        order1_integrals(kernel, piece, time_origin_ns=np.zeros(1),
                         config=lh.PromptConfig(element_method="auto"))
    with pytest.raises(ValueError, match="one finite time origin"):
        order1_integrals(kernel, piece, time_origin_ns=np.zeros(2))


def test_open_cone_helpers_follow_the_threshold_beta_n():
    from lighthit.muon.muon_integral import elements_with_open_cone, node_is_dark
    piece = lh.CherenkovTrack([0., 0., 0.], [0., 0., 1.], 1., cone_model="spectral").to_elements(step_m=.5)
    assert elements_with_open_cone(piece, 1.34).cone_model == "frozen"
    assert elements_with_open_cone(piece, 1.34).reference_phase_index == 1.34
    assert elements_with_open_cone(piece, .99) is None
    assert node_is_dark(dict(mus=np.array([0.]), s0w=np.ones(1), s2w=np.ones(1)), 0)
