r"""Order 1 of the primary muon at the optical modules (OMs): charge, then time profiles.

Why
---
The charge of order 1 selects the OMs that need time profiles, and it is
cheaper than a profile. So the charge is computed first at every OM and the
time profile only where it is needed. Both come from differences of tabulated
primitives inside the tables, from a correction for slower pieces, and from
direct integrals of the rest.

Notation
--------
==============================  =======================  ===============================================
symbol                          name in the code         meaning, unit
==============================  =======================  ===============================================
:math:`q_1`                     ``charge_pe``            all-time charge of order 1 per OM, pe
:math:`q_1^{\rm tail}`          ``tails_pe``             its part from chords outside the table, pe
:math:`h_1`                     ``bins_pe``              order 1 per OM and time bin, pe
:math:`u_l,\ u_h`               ``low_m``, ``high_m``    ends of an interval before the closest
                                                         point, m
:math:`\alpha,\ \alpha_{ref}`  ``clock_ns_per_m``       clocks of the piece and of the table row,
                                                         ns/m
:math:`t_c`                     ``closest_ns``           time of the closest approach, ns
==============================  =======================  ===============================================

Method
------
**Charge** (:func:`order1_charge`):

1. An interval inside the table gives :math:`c_0'\,[P(u_h) - P(u_l)]`, the
   difference of the stored primitive at its ends.
2. A chord outside it (a tail) of a slower muon takes the table corrected for
   its yield and cone (:mod:`lighthit.muon.first_charge_beta_atlas`), where the
   correction applies. A negative or non-finite answer goes to step 3.
3. The rest is integrated directly
   (:meth:`lighthit.muon.direct_order1.DirectOrder1.charge_pe`), unless the
   time profiles give the same charge later.

**Time profiles** (:func:`order1_profiles`) at the selected OMs:

4. Tails read the profiles stored at a few speeds
   (:mod:`lighthit.muon.first_time_beta`), interpolated in
   :math:`1/\beta^2 - 1`. What is left goes to the luminous line of a straight
   track (:mod:`lighthit.muon.cone_line`) or to direct integrals. The charge of
   the profile replaces that of steps 2 and 3.
5. Intervals inside the table read its profile with the clock matched at the
   midpoint,

   .. math::
       t_c' = t_c + (\alpha_{ref} - \alpha)\,\frac{u_l + u_h}{2}, \qquad
       |\alpha - \alpha_{ref}|\,\frac{u_h - u_l}{2} \le \text{RESIDUAL\_CLOCK\_NS} .

   An interval with a larger residual is integrated directly.

See docs/muon-primary-transport.md and docs/muon-route.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import repeat
from typing import TYPE_CHECKING

import numpy as np

from ..constants import C_VACUUM_M_PER_NS
from ..prompt import thread_count
from ..prompt_pencils import prompt_pool
from . import first_time_beta
from .cone_line import cone_line_order1, on_line
from .direct_order1 import DirectOrder1
from .first_time_beta import RESIDUAL_CLOCK_NS
from .line_light import LineOptics
from .primary_limits import LIMITS
from .primary_paths import ChargeIntervals, OrderOneTail, PrimaryPaths, TimedIntervals, joined, order1_cut
from .secondary_parts import secondary_receivers
from .step_time import timed
from .track_pieces import PieceIntervals, TrackPieces, of_one_particle, om_normals, piece_frame, split_source

if TYPE_CHECKING:
    from ..sources import SpectralLightElements
    from .first_charge_beta_atlas import FirstChargeBetaAtlas
    from .first_time_beta import FirstTimeBetaAtlas
    from .track_first_atlas import TrackFirstAtlasStore


@dataclass(frozen=True)
class Order1Tables:
    r"""What answers for order 1.

    Attributes
    ----------
    base : TrackFirstAtlasStore
        Charge and time primitives of :math:`\beta = 1`.
    slow : FirstChargeBetaAtlas or None
        Charge correction for :math:`\beta < 1`; None when no piece needs it.
    anchors : FirstTimeBetaAtlas or None
        Time profiles at a few speeds.
    direct : DirectOrder1
        Integrals without a table.
    """
    base: TrackFirstAtlasStore
    slow: FirstChargeBetaAtlas | None
    anchors: FirstTimeBetaAtlas | None
    direct: DirectOrder1


@dataclass(frozen=True)
class SlowTailCharge:
    r"""Charge of the tails from the correction for :math:`\beta < 1` (step 2).

    Attributes
    ----------
    intervals : ChargeIntervals or None
        Rows of the correction, None when there is no row.
    charge_pe : (M,) array
        Its answer, pe.
    valid : (M,) bool array
        Finite and nonnegative answers, the ones that are used.
    rest : list of OrderOneTail
        Chords left for the direct integral.
    """
    intervals: ChargeIntervals | None
    charge_pe: np.ndarray
    valid: np.ndarray
    rest: list[OrderOneTail]


@dataclass(frozen=True)
class Order1Charge:
    r"""Charge of order 1 before the time profiles.

    Attributes
    ----------
    charge_pe, tails_pe : (N,) arrays
        :math:`q_1` and its part from the tails, pe.
    slow : SlowTailCharge
        The answers of the correction for :math:`\beta < 1`.
    deferred : bool
        The direct integrals of step 3 were left to the time profiles.
    metadata : dict
        Seconds of the step.
    """
    charge_pe: np.ndarray
    tails_pe: np.ndarray
    slow: SlowTailCharge
    deferred: bool
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Order1Profiles:
    """Order 1 with its time bins at the selected OMs.

    Attributes
    ----------
    charge_pe : (N,) array
        :math:`q_1` after the time integrals, pe.
    bins_pe : (N, B) array
        :math:`h_1`, pe; zero at the OMs that were not selected.
    refinement_pe : (N,) array
        Change of the charge of the tails by the time integrals, pe.
    ray_oms, line_oms : int
        OMs with direct integrals of tails, and with a luminous line.
    anchored_pieces : int
        Intervals answered by the profiles stored at a few speeds.
    direct_rows : int
        Intervals of the table whose profile was integrated directly.
    metadata : dict
        Seconds of the step.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    refinement_pe: np.ndarray
    ray_oms: int
    line_oms: int
    anchored_pieces: int
    direct_rows: int
    metadata: dict = field(default_factory=dict)


def slow_correction(track: TrackPieces, table: FirstChargeBetaAtlas | None) -> FirstChargeBetaAtlas | None:
    r"""The charge correction for :math:`\beta < 1`, if a piece above its smallest speed needs it."""
    if table is None:
        return None
    needs = ((track.elements.beta >= table.metadata['beta_min']) & np.isfinite(track.cone_rad)
             & (track.cone_rad > LIMITS.cone_rad))
    return table if needs.any() else None


@timed(wall='q1_charge_seconds')
def order1_charge(paths: PrimaryPaths, tables: Order1Tables, *, deferred: bool) -> Order1Charge:
    """All-time order 1 at every OM (steps 1 to 3).

    Parameters
    ----------
    paths : PrimaryPaths
        Intervals inside the table, and the tails.
    tables : Order1Tables
        What answers for them.
    deferred : bool
        Leave the direct integrals to :func:`order1_profiles`, which finds the
        same charge. It holds when every OM gets a profile.

    Returns
    -------
    Order1Charge
    """
    charge_pe, tails_pe = np.zeros(len(paths.omitted_pe)), np.zeros(len(paths.omitted_pe))

    # 1. Differences of the primitives of the table.
    if len(paths.order1):
        np.add.at(charge_pe, paths.order1.om, table_charge(tables.base, paths.order1))

    # 2. Tails of a slower muon from the corrected table.
    slow = SlowTailCharge(None, np.zeros(0), np.zeros(0, bool), rest=paths.tails)
    if tables.slow is not None:
        slow = slow_tail_charge(paths.tails, tables)
        if slow.valid.any():
            om, answer_pe = slow.intervals.om[slow.valid], slow.charge_pe[slow.valid]
            np.add.at(charge_pe, om, answer_pe)
            np.add.at(tails_pe, om, answer_pe)

    # 3. Direct integrals of the rest.
    if not deferred:
        for tail in slow.rest:
            direct_pe = tables.direct.charge_pe(tail.om, tail.chords)
            charge_pe[tail.om] += direct_pe
            tails_pe[tail.om] += direct_pe
    return Order1Charge(charge_pe=charge_pe, tails_pe=tails_pe, slow=slow, deferred=deferred)


def table_charge(store: TrackFirstAtlasStore, rows: ChargeIntervals) -> np.ndarray:
    """Difference of the stored primitives at the ends of every interval times its light per metre, pe."""
    return store.query_charge_many(rho_m=rows.rho_m, orientation=rows.normal, u_low_m=rows.low_m,
                                   u_high_m=rows.high_m, coefficient0_per_m=rows.density)


def slow_tail_charge(tails: list[OrderOneTail], tables: Order1Tables) -> SlowTailCharge:
    r"""Charge of the tails from the table corrected for :math:`\beta < 1`, and the chords it refuses (step 2)."""
    kernel = tables.direct.full
    detector = kernel.detector
    rest, blocks = [], []
    for tail in tails:
        chords = TrackPieces.of(tail.chords, kernel.medium.phase_index)
        frame = piece_frame(tail.chords, detector.positions_m[tail.om])
        cut = order1_cut(chords, frame, tables.base, mode=tables.slow)
        i = cut.inside.index
        blocks.append(ChargeIntervals(
            om=np.full(len(i), tail.om), index=i, rho_m=frame.rho_m[i],
            normal=om_normals(frame, tail.chords.direction, detector.orientations[tail.om], rows=i),
            low_m=cut.inside.low_m, high_m=cut.inside.high_m, z_m=frame.z_m[i], density=chords.density[i],
            beta=tail.chords.beta[i]))
        if len(cut.outside):
            rest.append(OrderOneTail(tail.om, split_source(tail.chords, cut.outside)))
    if not any(map(len, blocks)):
        return SlowTailCharge(None, np.zeros(0), np.zeros(0, bool), rest=rest)

    rows = joined(blocks)
    answer_pe = tables.slow.query_charge_many(rho=rows.rho_m, look=rows.normal, lo=rows.low_m, hi=rows.high_m,
                                              beta=rows.beta, coefficient0_per_m=rows.density)
    valid = np.isfinite(answer_pe) & (answer_pe >= 0)
    # The refused intervals follow the chords outside the domain of the correction.
    ends = np.cumsum([len(block) for block in blocks])
    for tail, block, end in zip(tails, blocks, ends):
        refused = ~valid[end - len(block):end]
        if refused.any():
            rest.append(OrderOneTail(tail.om, split_source(tail.chords, block.along_piece(refused))))
    return SlowTailCharge(rows, answer_pe, valid, rest=rest)


@timed(wall='q1_time_seconds')
def order1_profiles(paths: PrimaryPaths, tables: Order1Tables, charge: Order1Charge, *, track: TrackPieces,
                    origins_ns: np.ndarray, compute: np.ndarray, cone_line: bool) -> Order1Profiles:
    """Time bins of order 1 at the selected OMs, and the charge that follows from them (steps 4 and 5).

    Parameters
    ----------
    paths : PrimaryPaths
        Intervals inside the table, and the tails.
    tables : Order1Tables
        What answers for them.
    charge : Order1Charge
        Steps 1 to 3.
    track : TrackPieces
        The pieces of ``paths``.
    origins_ns : (N,) array
        Time zero of every OM, ns.
    compute : (N,) bool array
        The selected OMs.
    cone_line : bool
        Straight tails may shine as one line where the reduced wavelength nodes
        hold for profiles and step 3 was deferred.

    Returns
    -------
    Order1Profiles
    """
    # 4. The tails: stored profiles, the luminous line, direct integrals.
    selected = [tail for tail in paths.tails if compute[tail.om]]
    line = cone_line and charge.deferred and tables.direct.reduced_profiles
    tails = tail_profiles(selected, tables, origins_ns=origins_ns, cone_line=line)
    charge_pe, refinement_pe = charge.charge_pe.copy(), np.zeros(len(compute))
    for tail, anchored in zip(selected, tails.anchored):
        # Without stored profiles, step 3 has integrated the same chords and its charge stays.
        if tables.slow is not None or anchored or charge.deferred:
            refinement_pe[tail.om] = tails.charge_pe[tail.om] - charge.tails_pe[tail.om]
            charge_pe[tail.om] += refinement_pe[tail.om]
    refinement_pe += tails.line_pe
    charge_pe += tails.line_pe

    # 5. The intervals of the table with the clock matched at their midpoints.
    rows = table_profiles(paths.order1.take(compute[paths.order1.om]), tables, track=track, origins_ns=origins_ns)
    np.add.at(charge_pe, rows.om, rows.charge_change_pe)
    bins_pe = tails.bins_pe
    np.add.at(bins_pe, rows.om, rows.bins_pe)
    return Order1Profiles(
        charge_pe=charge_pe, bins_pe=bins_pe, refinement_pe=refinement_pe, ray_oms=tails.ray_oms,
        line_oms=tails.line_oms, anchored_pieces=int(sum(tails.anchored)) + rows.anchored_pieces,
        direct_rows=rows.direct_rows)


@dataclass(frozen=True)
class TailProfiles:
    """Order 1 of the tails at the selected OMs (step 4).

    Attributes
    ----------
    charge_pe : (N,) array
        Charge from the stored profiles and the direct integrals, pe.
    line_pe : (N,) array
        Charge of the luminous lines, pe.
    bins_pe : (N, B) array
        Time bins of all of them, pe.
    anchored : list of int
        Intervals answered by the stored profiles, per tail.
    ray_oms, line_oms : int
        OMs with direct integrals, and with a line.
    """
    charge_pe: np.ndarray
    line_pe: np.ndarray
    bins_pe: np.ndarray
    anchored: list[int]
    ray_oms: int
    line_oms: int


def tail_profiles(tails: list[OrderOneTail], tables: Order1Tables, *, origins_ns: np.ndarray,
                  cone_line: bool) -> TailProfiles:
    """Stored profiles of the tails, then the luminous line and the direct integrals of what is left (step 4)."""
    kernel = tables.direct.full
    detector, edges_ns = kernel.detector, np.asarray(kernel.config.relative_time_edges_ns)
    charge_pe, line_pe = np.zeros(len(origins_ns)), np.zeros(len(origins_ns))
    bins_pe = np.zeros((len(origins_ns), len(edges_ns) - 1))
    optics = LineOptics.of(tables.direct.reduced) if cone_line else None
    straight: dict[int, SpectralLightElements] = {}
    anchored, ray_oms = [], 0

    def stored(tail: OrderOneTail) -> first_time_beta.TimePart:
        """What the profiles stored at a few speeds answer of one tail."""
        return first_time_beta.supported_time_part(
            kernel, tail.chords, position=detector.positions_m[tail.om], normal=detector.orientations[tail.om],
            origin=float(origins_ns[tail.om]), edges=edges_ns, atlas=tables.anchors)

    # Every tail reads the stored profiles alone, in a compiled loop that releases the interpreter.
    answers = repeat(None)
    if tables.anchors is not None:
        answers = prompt_pool(thread_count()).map(stored, tails)
    for tail, answer in zip(tails, answers):
        om, left = tail.om, tail.chords
        pieces_answered = 0
        if answer is not None:
            charge_pe[om], bins_pe[om] = answer.charge_pe, answer.bins_pe
            pieces_answered = answer.cached
            left = None
            if len(answer.leftovers[0]):
                left = split_source(tail.chords, PieceIntervals.from_columns(answer.leftovers))
        anchored.append(pieces_answered)
        if left is not None and cone_line:
            on_track = of_one_particle(left) & on_line(left, detector.positions_m[om], optics.tables['phase_index'])
            if on_track.any():
                straight[om] = left.subset(on_track)
                left = None if on_track.all() else left.subset(~on_track)
        if left is not None:
            profile = tables.direct.profile(om, left, origins_ns[om])
            charge_pe[om] += profile.charge_pe
            bins_pe[om] += profile.bins_pe
            ray_oms += 1

    if straight:
        oms = np.array(list(straight))
        receivers = secondary_receivers(tables.direct.reduced, oms, origins_ns[oms])
        light = cone_line_order1(list(straight.values()), receivers, optics)
        line_pe[oms] = light.charge_pe
        bins_pe[oms] += light.bins_pe
    return TailProfiles(charge_pe=charge_pe, line_pe=line_pe, bins_pe=bins_pe, anchored=anchored, ray_oms=ray_oms,
                        line_oms=len(straight))


@dataclass(frozen=True)
class TableProfiles:
    """Order 1 of the intervals inside the table with its time bins, M rows (step 5).

    Attributes
    ----------
    om : (M,) int array
        OM of the row.
    charge_change_pe : (M,) array
        Charge of the profile minus that of step 1, pe.
    bins_pe : (M, B) array
        Time bins, pe.
    anchored_pieces, direct_rows : int
        Intervals answered by the profiles stored at a few speeds, and
        intervals integrated directly.
    """
    om: np.ndarray
    charge_change_pe: np.ndarray
    bins_pe: np.ndarray
    anchored_pieces: int
    direct_rows: int


def table_profiles(rows: TimedIntervals, tables: Order1Tables, *, track: TrackPieces,
                   origins_ns: np.ndarray) -> TableProfiles:
    r"""Time bins of the intervals inside the table, with clocks aligned at their midpoints (step 5).

    The row of the table has the clock :math:`\alpha_{ref} = 1/v` of its
    metadata. The profiles stored at a few speeds have
    :math:`\alpha_{ref} = 1/(\beta c)`, the clock of the muon itself. An
    interval with too large a residual, or one that the table refuses, is
    integrated directly, all intervals of an OM in one call.
    """
    edges_ns = np.asarray(tables.direct.full.config.relative_time_edges_ns)
    table_clock = 1 / tables.base.metadata['speed_m_per_ns']
    muon_clock = 1 / (rows.beta * C_VACUUM_M_PER_NS)
    reference = table_clock if tables.anchors is None else muon_clock
    matched = np.flatnonzero(rows.residual_ns(reference) <= RESIDUAL_CLOCK_NS)
    accepted = np.zeros(len(rows), bool)
    charge_change_pe = np.zeros(len(rows))
    bins_pe = np.zeros((len(rows), len(edges_ns) - 1))
    if len(matched):
        selected = rows.take(matched)
        closest_ns = selected.shifted_closest_ns(table_clock)
        interval = dict(rho_m=selected.rho_m, orientation=selected.normal, u_low_m=selected.low_m,
                        u_high_m=selected.high_m, coefficient0_per_m=selected.density)
        if tables.anchors is None:
            _, bins_pe[matched], accepted[matched] = tables.base.query_many(edges_ns=edges_ns, shift_ns=closest_ns,
                                                                            **interval)
        else:
            # From the clock of the table to that of the muon at the same midpoint.
            closest_ns += (muon_clock[matched] - table_clock) * (selected.low_m + selected.high_m) / 2
            charge_pe, bins_pe[matched], accepted[matched] = tables.anchors.query_many(
                tau_edges_ns=edges_ns, shift_ns=closest_ns, beta=selected.beta, **interval)
            done = accepted[matched]
            charge_change_pe[matched[done]] = charge_pe[done] - table_charge(tables.base, selected.take(done))

    refused = rows.take(~accepted)
    refused_oms = np.unique(refused.om)
    direct_change_pe, direct_bins_pe = np.zeros(len(refused_oms)), np.zeros((len(refused_oms), len(edges_ns) - 1))
    for k, om in enumerate(refused_oms):
        block = refused.take(refused.om == om)
        profile = tables.direct.profile(om, split_source(track.elements, block.along_piece()), origins_ns[om])
        direct_change_pe[k] = profile.charge_pe - table_charge(tables.base, block).sum()
        direct_bins_pe[k] = profile.bins_pe
    return TableProfiles(
        om=np.concatenate([rows.om[accepted], refused_oms]),
        charge_change_pe=np.concatenate([charge_change_pe[accepted], direct_change_pe]),
        bins_pe=np.concatenate([bins_pe[accepted], direct_bins_pe]),
        anchored_pieces=0 if tables.anchors is None else int(accepted.sum()), direct_rows=len(refused))
