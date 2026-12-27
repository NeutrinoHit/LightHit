"""Orders >=2 of the primary: charge, spectra that replace it, and time bins."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon import primary_ge2 as ge2  # noqa: E402
from lighthit.muon.first_time_beta import RESIDUAL_CLOCK_NS  # noqa: E402
from lighthit.muon.primary_paths import PrimaryPaths  # noqa: E402
from lighthit.muon.track_pieces import TrackPieces  # noqa: E402
from test_primary_order1 import table_rows  # noqa: E402
from test_primary_paths import LIGHT_SPEED, straight_muon  # noqa: E402

OMEGA = np.linspace(0., 1.2, 65)


class Table:
    """1 pe per interval at every frequency."""
    omega_per_ns = OMEGA
    metadata = dict(clock_ns_per_m=1 / LIGHT_SPEED)

    def query_supported_many(self, rho, high, low, charge_only):
        return np.ones(len(rho), bool)

    def segment_charge_many(self, impact_m, **options):
        return np.ones(len(impact_m))

    def segment_many(self, impact_m, **options):
        return np.ones((len(impact_m), len(OMEGA)), complex)


class Direct:
    """3 pe per interval at every frequency."""
    quadrature = "fixed12"

    def __init__(self):
        self.calls = []

    def __call__(self, full, **interval):
        self.calls.append(full)
        return np.full(len(OMEGA) if full else 1, 3. + 0j)


def paths_of(ge2_rows, rest):
    return PrimaryPaths(order1=None, tails=[], ge2=ge2_rows, ge2_rest=rest, omitted_pe=np.zeros(2), near_oms=(),
                        inner_radius_m=3.)


def answer(rows, rest, track, *, slow=None):
    direct = Direct()
    tables = ge2.Ge2Tables(Table(), slow=slow, direct=direct)
    paths = paths_of(rows, rest)
    charge = ge2.ge2_charge(paths, tables, track, origins_ns=np.zeros(2), compile_slow=False, cell_m=1.)
    return charge, ge2.ge2_spectra(paths, tables, charge, compute=np.ones(2, bool)), direct


@pytest.mark.parametrize("residual, charge_pe, refused", [(.9, 2., 0), (1.1, 6., 2)])
def test_a_spectrum_with_another_clock_is_integrated_and_replaces_the_charge(residual, charge_pe, refused):
    """Two rows of the table: 1 pe each from the table, 3 pe each from the integral with the exact clock."""
    track = TrackPieces.of(straight_muon(pieces=2), np.array([1.35]))
    clock = 1 / LIGHT_SPEED + residual * RESIDUAL_CLOCK_NS / (track.elements.length_m[0] / 2)
    rows = table_rows(track, clock)
    charge, spectra, _ = answer(rows, rows.take(np.zeros(2, bool)), track)
    assert charge.charge_pe.tolist() == [0., 2.]
    assert spectra.charge_pe.tolist() == [0., charge_pe] and spectra.refused_rows == refused
    np.testing.assert_allclose(spectra.spectra_pe[1], charge_pe, rtol=1e-14)


def test_intervals_outside_the_table_are_integrated_for_charge_and_spectrum():
    track = TrackPieces.of(straight_muon(pieces=2), np.array([1.35]))
    rows = table_rows(track, 1 / LIGHT_SPEED)
    charge, spectra, direct = answer(rows.take(np.zeros(2, bool)), rows, track)
    assert charge.direct_rows == 2 and direct.calls == [False, False, True, True]
    assert charge.charge_pe.tolist() == spectra.charge_pe.tolist() == [0., 6.]


def test_the_modes_for_slow_pieces_replace_the_direct_charge_only_where_finite():
    muon = straight_muon(pieces=2, beta=.995)
    track = TrackPieces.of(muon, np.array([1.35]))
    slow = SimpleNamespace(metadata=dict(beta_min=.99), supports_many=lambda rho, **options: np.ones(len(rho), bool),
                           segment_charge_many=lambda rho, **options: np.array([.5, np.nan]))
    assert ge2.slow_modes(track, slow) is slow
    rows = table_rows(track, 1 / (.995 * LIGHT_SPEED))
    charge, _, direct = answer(rows.take(np.zeros(2, bool)), rows, track, slow=slow)
    assert charge.charge_pe.tolist() == [0., 3.5] and charge.direct_rows == 1
    fast = TrackPieces.of(straight_muon(pieces=2), np.array([1.35]))
    assert ge2.slow_modes(fast, slow) is None


def test_a_part_that_the_modes_fail_is_integrated_beside_an_answered_part_of_the_same_piece():
    """The inner ball cuts one piece in two; the modes answer 0.5 pe for one part and fail for the other."""
    track = TrackPieces.of(straight_muon(pieces=1, beta=.995), np.array([1.35]))
    slow = SimpleNamespace(metadata=dict(beta_min=.99), supports_many=lambda rho, **options: np.ones(len(rho), bool),
                           segment_charge_many=lambda rho, **options: np.array([.5, np.nan]))
    parts = table_rows(track, 1 / (.995 * LIGHT_SPEED)).take(np.zeros(2, int))
    assert parts.om.tolist() == [1, 1] and parts.index.tolist() == [0, 0]
    charge, _, _ = answer(parts.take(np.zeros(2, bool)), parts, track, slow=slow)
    assert charge.charge_pe.tolist() == [0., 3.5] and charge.direct_rows == 1


def test_the_bins_of_a_spectrum_hold_its_charge_at_the_selected_oms():
    """A smooth pulse of 2 pe at 30 ns."""
    config = SimpleNamespace(relative_time_edges_ns=np.array([-60., 0., 60.]), readout_omega_per_ns=None)
    pulse = 2. * np.exp(1j * OMEGA * 30. - (OMEGA * 5.)**2 / 2)
    bins_pe = ge2.ge2_bins(SimpleNamespace(config=config), np.array([pulse, pulse]), omega_per_ns=OMEGA,
                           compute=np.array([True, False]))
    np.testing.assert_allclose(bins_pe, [[0., 2.], [0., 0.]], atol=1e-3)
