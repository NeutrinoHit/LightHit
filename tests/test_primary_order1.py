"""Order 1 of the primary: charge first, time profiles after, and the clock of the table rows."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon import primary_order1 as order1  # noqa: E402
from lighthit.muon.direct_order1 import Order1Profile  # noqa: E402
from lighthit.muon.first_time_beta import RESIDUAL_CLOCK_NS, TimePart  # noqa: E402
from lighthit.muon.primary_paths import OrderOneTail, TimedIntervals  # noqa: E402
from lighthit.muon.track_pieces import TrackPieces  # noqa: E402
from test_primary_paths import LIGHT_SPEED, straight_muon  # noqa: E402

EDGES_NS = np.array([0., 10., 20.])
PER_METRE = 1e-6
"""Charge of the stand-in table and integral per photon nm, pe."""


class Direct:
    """Stand-in integral: PER_METRE pe per photon nm, all of it in the first bin."""
    reduced_profiles = False

    def __init__(self, oms=2):
        self.full = SimpleNamespace(
            config=SimpleNamespace(relative_time_edges_ns=EDGES_NS),
            detector=SimpleNamespace(positions_m=np.zeros((oms, 3)), orientations=np.tile([0., 0., 1.], (oms, 1))))
        self.charges = self.profiles = 0

    def charge_pe(self, om, chords):
        self.charges += 1
        return PER_METRE * chords.coefficient0.sum()

    def profile(self, om, chords, origin_ns):
        self.profiles += 1
        charge_pe = PER_METRE * chords.coefficient0.sum()
        return Order1Profile(charge_pe, np.array([charge_pe, 0.]))


class Table:
    """The same charge as the integral, in the second bin."""
    metadata = dict(speed_m_per_ns=LIGHT_SPEED)

    def query_charge_many(self, rho_m, orientation, u_low_m, u_high_m, coefficient0_per_m):
        return PER_METRE * coefficient0_per_m * (u_high_m - u_low_m)

    def query_many(self, rho_m, orientation, u_low_m, u_high_m, edges_ns, shift_ns, coefficient0_per_m):
        charge_pe = self.query_charge_many(rho_m, orientation, u_low_m, u_high_m, coefficient0_per_m)
        return charge_pe, np.column_stack((np.zeros(len(rho_m)), charge_pe)), np.ones(len(rho_m), bool)


def table_rows(track, clock_ns_per_m):
    """Every piece at OM 1, whole, 5 m from the line."""
    n = len(track)
    return TimedIntervals(
        om=np.ones(n, int), index=np.arange(n), rho_m=np.full(n, 5.), normal=np.tile([0., 0., 1.], (n, 1)),
        low_m=-track.elements.length_m, high_m=np.zeros(n), z_m=np.zeros(n), density=track.density,
        beta=track.elements.beta, clock_ns_per_m=np.full(n, clock_ns_per_m), closest_ns=np.zeros(n))


def test_a_clock_within_the_residual_reads_the_table_and_a_larger_one_is_integrated():
    track = TrackPieces.of(straight_muon(pieces=2), np.array([1.35]))
    half_m = track.elements.length_m[0] / 2
    for residual_ns, first_bin, integrals in ((.9 * RESIDUAL_CLOCK_NS, 0., 0), (1.1 * RESIDUAL_CLOCK_NS, 2., 1)):
        direct = Direct()
        tables = order1.Order1Tables(Table(), slow=None, anchors=None, direct=direct)
        rows = table_rows(track, 1 / LIGHT_SPEED + residual_ns / half_m)
        answer = order1.table_profiles(rows, tables, track=track, origins_ns=np.zeros(2))
        assert direct.profiles == integrals and answer.direct_rows == 2 * integrals
        np.testing.assert_allclose(answer.bins_pe.sum(0), [first_bin, 2. - first_bin], rtol=1e-12)
        np.testing.assert_allclose(answer.charge_change_pe, 0., atol=1e-14)


def test_deferred_charge_of_a_tail_comes_from_its_time_profile():
    """The charge without the integral plus the change by the profile equals the charge with it."""
    muon = straight_muon(pieces=3)
    track = TrackPieces.of(muon, np.array([1.35]))
    empty = table_rows(track, 1 / LIGHT_SPEED).take(np.zeros(3, bool))
    paths = SimpleNamespace(order1=empty, tails=[OrderOneTail(0, muon)], omitted_pe=np.zeros(2))
    options = dict(track=track, origins_ns=np.zeros(2), compute=np.ones(2, bool), cone_line=False)
    answers = []
    for deferred in (True, False):
        direct = Direct()
        tables = order1.Order1Tables(Table(), slow=None, anchors=None, direct=direct)
        charge = order1.order1_charge(paths, tables, deferred=deferred)
        assert direct.charges == (not deferred)
        assert charge.charge_pe[0] == pytest.approx(0. if deferred else 3.)
        answers.append(order1.order1_profiles(paths, tables, charge, **options))
    for answer in answers:
        np.testing.assert_allclose(answer.charge_pe, [3., 0.], rtol=1e-14)
        np.testing.assert_allclose(answer.bins_pe, [[3., 0.], [0., 0.]], rtol=1e-14)
        assert "q1_time_seconds" in answer.metadata
    np.testing.assert_allclose(answers[0].refinement_pe, [3., 0.])


def test_only_what_the_stored_profiles_leave_is_integrated(monkeypatch):
    """The stored profiles answer the first two of three pieces."""
    muon = straight_muon(pieces=3)
    left = (np.array([2]), np.array([0.]), muon.length_m[2:])
    monkeypatch.setattr(order1.first_time_beta, "supported_time_part",
                        lambda kernel, chords, **options: TimePart(2., np.array([0., 2.]), left, 2))
    direct = Direct()
    tables = order1.Order1Tables(Table(), slow=None, anchors=object(), direct=direct)
    answer = order1.tail_profiles([OrderOneTail(1, muon)], tables, origins_ns=np.zeros(2), cone_line=False)
    np.testing.assert_allclose(answer.charge_pe, [0., 3.], rtol=1e-14)
    np.testing.assert_allclose(answer.bins_pe[1], [1., 2.], rtol=1e-14)
    assert (answer.anchored, answer.ray_oms, answer.line_oms, direct.profiles) == ([2], 1, 0, 1)
