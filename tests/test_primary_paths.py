"""Which table or integral answers for each interval of the muon at each OM."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("numba")
import lighthit as lh  # noqa: E402
from lighthit.muon import primary_paths as paths  # noqa: E402
from lighthit.muon.track_pieces import PieceFrame, TrackPieces, piece_frame  # noqa: E402

LIGHT_SPEED = .299792458


def straight_muon(pieces=4, length_m=40., beta=1.):
    """A muon up the z axis in equal pieces, with a clock of 1/c and 1e6 photons nm per piece."""
    edge = np.linspace(0., length_m, pieces + 1)
    light = np.full(pieces, 1e6)
    return lh.SpectralLightElements(
        start_m=edge[:-1, None] * [0., 0., 1.], direction=np.tile([0., 0., 1.], (pieces, 1)), length_m=np.diff(edge),
        coefficient0=light, coefficient2=-light / beta**2, beta=np.full(pieces, beta), start_ns=edge[:-1] / LIGHT_SPEED,
        end_ns=edge[1:] / LIGHT_SPEED, row_index=np.arange(pieces), uid=np.zeros(pieces, int), cone_model="spectral")


def test_the_cut_of_order1_covers_every_piece_once():
    """The intervals inside the table and outside it add up to the pieces, at any position of the OM."""
    muon = straight_muon()
    track = TrackPieces.of(muon, np.array([1.35]))
    store = SimpleNamespace(radii_m=np.array([1., 50.]), x_edges=np.array([-1.5, 1.5]))
    for position_m in ([8., 0., 17.], [0.5, 0., 3.], [30., 5., -100.]):
        frame = piece_frame(muon, np.array(position_m))
        cut = paths.order1_cut(track, frame, store)
        length_m = np.zeros(len(muon))
        for part in (cut.inside, cut.outside):
            assert np.all(part.high_m > part.low_m)
            np.add.at(length_m, part.index, part.high_m - part.low_m)
        np.testing.assert_allclose(length_m, muon.length_m, rtol=1e-13)
        assert np.all(np.abs(np.concatenate([cut.inside.low_m, cut.inside.high_m]))
                      <= 1.5 * frame.rho_m.max() * (1 + 1e-14))


def test_a_piece_with_another_cone_leaves_the_order1_table_whole():
    slow = straight_muon(pieces=1, beta=.9)
    store = SimpleNamespace(radii_m=np.array([1., 50.]), x_edges=np.array([-8., 8.]))
    cut = paths.order1_cut(TrackPieces.of(slow, np.array([1.35])), piece_frame(slow, np.array([8., 0., 17.])), store)
    assert len(cut.inside) == 0
    assert (cut.outside.low_m.tolist(), cut.outside.high_m.tolist()) == ([0.], [40.])


def test_the_shell_is_the_part_of_the_track_between_the_two_radii():
    """An OM at 3 m from a long track: the shell of 5 to 13 m is 4 <= |u| <= sqrt(160) m."""
    long = PieceFrame(z_m=np.array([100.]), radial_m=np.array([[3., 0., 0.]]), rho_m=np.array([3.]))
    shell = paths.radial_shell(long, np.array([200.]), (5., 13.), om=0)
    np.testing.assert_allclose(shell.intervals.low_m, [-np.sqrt(160.), 4.])
    np.testing.assert_allclose(shell.intervals.high_m, [-4., np.sqrt(160.)])
    assert shell.inside_inner_radius
    # The same line, but the piece ends 50 m before the OM: it never enters the inner ball.
    before = PieceFrame(z_m=np.array([60.]), radial_m=np.array([[3., 0., 0.]]), rho_m=np.array([3.]))
    assert not paths.radial_shell(before, np.array([10.]), (5., 13.), om=0).inside_inner_radius


def test_the_shifted_clock_agrees_at_the_midpoint_and_differs_by_the_residual_at_the_ends():
    rows = paths.TimedIntervals(
        om=np.zeros(1, int), index=np.zeros(1, int), rho_m=np.ones(1), normal=np.array([[0., 0., 1.]]),
        low_m=np.array([-2.]), high_m=np.array([6.]), z_m=np.array([9.]), density=np.ones(1), beta=np.array([.99]),
        clock_ns_per_m=np.array([3.4]), closest_ns=np.array([20.]))
    reference = 1 / LIGHT_SPEED
    u = np.array([-2., 2., 6.])
    difference = (rows.closest_ns - rows.clock_ns_per_m * u) - (rows.shifted_closest_ns(reference) - reference * u)
    np.testing.assert_allclose(difference, rows.residual_ns(reference) * [1., 0., -1.], atol=1e-13)
    along = rows.along_piece()
    assert (along.low_m.tolist(), along.high_m.tolist()) == ([3.], [11.])


def test_joined_rows_keep_the_order_and_the_kind_of_the_blocks():
    muon = straight_muon(pieces=2)
    one = paths.ChargeIntervals(om=np.array([1]), index=np.array([0]), rho_m=np.ones(1), normal=np.zeros((1, 3)),
                                low_m=np.zeros(1), high_m=np.ones(1), z_m=np.ones(1), density=np.ones(1),
                                beta=muon.beta[:1])
    other = paths.ChargeIntervals(**{**vars(one), "om": np.array([0])})
    both = paths.joined([one, other])
    assert type(both) is paths.ChargeIntervals and both.om.tolist() == [1, 0] and len(both) == 2


def test_omitted_prefix_bounds_the_measured_tail():
    """Compare a nonempty, proper omitted prefix with the explicit positive spectral integral."""
    from lighthit.muon.first_charge_only import first_scattering_charge_only
    from lighthit.examples.glass_tables import example_glass_kernel
    from lighthit.muon.optics_contract import primary_spectral_quadrature

    kernel = example_glass_kernel(np.array([[12., 0., 0.]]))
    kernel.wavelength = primary_spectral_quadrature(kernel.medium, kernel.detector, efficiency_knots_nm=[])
    source = lh.CherenkovTrack([0., 0., -15.], [0., 0., 1.], 30., cone_model="spectral").to_elements(step_m=5.)
    bounds = paths.combined_first_scattering_segment_bounds(
        kernel, source, kernel.detector.positions_m[0],
        effective_area_m2=kernel.detector.effective_area_m2[0]).bounds_pe
    budget = np.sort(bounds)[:2].sum()
    omit = paths.omitted_prefix(bounds, budget)
    assert omit.sum() == 2
    measured = first_scattering_charge_only(kernel, source.subset(omit)).charge_pe[0]
    assert 0 < measured <= bounds[omit].sum() <= budget


def test_omitted_tail_keeps_the_intervals_outside_the_budget():
    bounds=np.array([.4,.1,.3])
    assert paths.omitted_prefix(bounds,.05).tolist()==[False,False,False]
    assert paths.omitted_prefix(bounds,1.).tolist()==[True,True,True]


def test_axial_piece_raises_inside_the_outer_radius_not_only_the_inner_ball():
    """rho = 0 with u in [2, 12]: outside r_min = 1, inside r_max = 20, so the shell refuses it."""
    frame=PieceFrame(z_m=np.array([12.]),radial_m=np.zeros((1,3)),rho_m=np.array([0.]))
    with pytest.raises(paths.MuonTrackRefused,match='centre of OM 0'):
        paths.radial_shell(frame,np.array([10.]),(1.,20.),om=0)


def test_axial_piece_beyond_the_outer_radius_is_left_out_without_error():
    frame=PieceFrame(z_m=np.array([40.]),radial_m=np.zeros((1,3)),rho_m=np.array([0.]))
    assert len(paths.radial_shell(frame,np.array([10.]),(1.,20.),om=0).intervals)==0
