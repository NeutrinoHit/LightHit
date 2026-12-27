"""Pieces of the muon, their cuts and their geometry at one OM."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon.first_time_beta import PHYSICAL_RTOL  # noqa: E402
from lighthit.muon.track_pieces import (PieceIntervals, TrackPieces, of_one_particle, om_normals,  # noqa: E402
                                        ordered_intervals, piece_frame, split_source)


def test_physical_tolerance_after_two_splits():
    """A common fraction changes the ratio of the coefficients by roundoff only."""
    from lighthit.direct_ring import example_step
    piece = example_step(beta=.995, length_m=1.)
    for divisor in (3, 7):
        piece = split_source(piece, PieceIntervals.from_columns(([0], [0.], [piece.length_m[0] / divisor])))
    assert of_one_particle(piece).all()
    assert not of_one_particle(replace(piece, coefficient2=piece.coefficient2 * (1 + 2 * PHYSICAL_RTOL))).any()


def test_closest_approach_and_axial_frame_of_a_piece():
    from lighthit.muon.primary_polyline import example_track
    frame=piece_frame(example_track(),np.array([3.,4.,1.]))
    np.testing.assert_allclose(frame.rho_m,5.)
    one=piece_frame(split_source(example_track(),PieceIntervals.from_columns(([0],[0.],[1.]))),
                              np.array([0.,0.,.5]))
    assert one.rho_m.tolist()==[0.]


def test_piece_intervals_from_columns_and_empty_rows():
    empty=PieceIntervals.from_columns(([],[],[]))
    assert len(empty)==0 and empty.low_m.dtype==float
    columns=PieceIntervals.from_columns((np.array([2,0]),np.array([0.,1.]),np.array([1.,2.])))
    assert columns.index.tolist()==[2,0] and len(columns)==2


def test_a_cut_keeps_the_light_the_clock_and_the_ends_of_a_piece():
    from lighthit.muon.primary_polyline import example_track
    track = example_track()
    cuts = PieceIntervals.from_columns(([1, 1, 1], [0., .2, .7], [.2, .7, 1.]))
    parts = split_source(track, cuts)
    assert parts.coefficient0.sum() == pytest.approx(track.coefficient0[1], rel=1e-14)
    np.testing.assert_allclose((parts.end_ns - parts.start_ns) / parts.length_m,
                               (track.end_ns[1] - track.start_ns[1]) / track.length_m[1], rtol=1e-12)
    np.testing.assert_allclose(parts.start_m[1:], parts.start_m[:-1] + parts.length_m[:-1, None] * parts.direction[:-1],
                               atol=1e-14)
    from_rows = split_source(track, [(1, 0., .2), (1, .2, .7), (1, .7, 1.)])
    assert all(np.array_equal(getattr(from_rows, name), getattr(parts, name))
               for name in ("start_m", "length_m", "coefficient0", "coefficient2", "start_ns", "end_ns"))


def test_normals_in_the_frame_of_a_piece_keep_length_and_axial_part():
    from lighthit.muon.primary_polyline import example_track
    track, normal = example_track(), np.array([.6, 0., .8])
    frame = piece_frame(track, np.array([3., 4., 1.]))
    local = om_normals(frame, track.direction, normal)
    np.testing.assert_allclose(np.linalg.norm(local, axis=1), 1., rtol=1e-14)
    np.testing.assert_allclose(local[:, 2], track.direction @ normal, rtol=1e-14)
    np.testing.assert_allclose(local[:, 0], normal @ [.6, .8, 0.], rtol=1e-14)


def test_ordered_intervals_sort_by_piece_and_keep_the_sides_of_a_cut():
    first = PieceIntervals.from_columns(([2, 0], [0., 0.], [1., 1.]))
    second = PieceIntervals.from_columns(([0], [3.], [4.]))
    merged = ordered_intervals(first, second)
    assert (merged.index.tolist(), merged.low_m.tolist()) == ([0, 0, 2], [0., 3., 0.])


def test_a_relativistic_track_has_no_cone_error_and_a_piece_below_threshold_an_infinite_one():
    from lighthit.muon.primary_polyline import example_track
    track = example_track()
    assert TrackPieces.of(track, np.array([1.33, 1.35])).relativistic.all()
    slow = TrackPieces.of(replace(track, beta=np.full(len(track), .7)), np.array([1.33, 1.35]))
    assert not slow.relativistic.any() and not slow.one_particle.any()
    assert not np.any(slow.cone_rad <= 1e-3)
