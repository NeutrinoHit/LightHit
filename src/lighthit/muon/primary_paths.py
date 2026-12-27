r"""Which table or direct integral answers for each piece of the muon at each optical module (OM).

Why
---
The finite-track tables cover a range of impacts and axial distances around the
OM and one speed. A piece of the track is therefore cut at every OM into
intervals that a table holds and intervals that need a direct integral. Direct
order-1 integrals of chords that give almost nothing are left out under a bound.

Notation
--------
===========================  =====================  =================================================
symbol                       name in the code       meaning, unit
===========================  =====================  =================================================
:math:`z,\ \rho`             ``z_m``, ``rho_m``     axial projection and impact of the OM, m
:math:`u = z - s`            ``low_m``, ``high_m``  distance before the closest point (:math:`u > 0`
                                                    before it); ends :math:`u_l \le u_h`, m
:math:`\alpha`               ``clock_ns_per_m``     clock of the piece, ns/m
:math:`t_c`                  ``closest_ns``         time of the closest approach, from the time zero
                                                    :math:`t_{OM}` of the OM, ns
:math:`r_{min},\ r_{max}`    ``window_m``           radii of the tables of orders :math:`\ge 2`, m
:math:`q_i,\ B_i`            ``bounds_pe``          order-1 charge and its bound for chord :math:`i`,
                                                    pe
:math:`Q_{\rm budget}`       ``budget_pe``          bound of the order-1 charge left out per OM, pe
===========================  =====================  =================================================

Method
------
1. **Frame** of every piece at the OM (:func:`lighthit.muon.track_pieces.piece_frame`),
   with the closest time :math:`t_c = t_{start} + \alpha z - t_{OM}`.
2. **Order 1** (:func:`order1_cut`): :math:`[z - L, z]` is clipped to the
   tabulated :math:`u/\rho` and radii. The cone must be open, and closer than
   ``LIMITS.cone_rad`` to that of :math:`\beta = 1`. The chords outside go to
   :func:`kept_chords`.
3. **Orders** :math:`\ge 2` (:func:`radial_shell`): the finite radial shell
   :math:`r_{min}^2 \le \rho^2 + u^2 \le r_{max}^2`, that is

   .. math::
       u \in [-\sqrt{r_{max}^2 - \rho^2},\ -\sqrt{r_{min}^2 - \rho^2}]
       \cup [\sqrt{r_{min}^2 - \rho^2},\ \sqrt{r_{max}^2 - \rho^2}] .

   The points inside :math:`r_{min}` belong to :mod:`lighthit.near_field`.
4. **Table rows of orders** :math:`\ge 2`: :math:`|1 - \beta| \le`
   ``LIMITS.beta_gap`` and a published bracket of the impact
   (:func:`published_rows`).

Omitted order 1
---------------
At node :math:`b` the finite-ray and infinite-line bounds of
:mod:`lighthit.muon.track_first_bounds` majorise the same nonnegative
segment response. Multiplication by positive spectral weights and summation
preserve either inequality. Their smaller total is still an upper bound
:math:`B_i`. Sorting by :math:`B_i` and dropping the longest prefix
:math:`D` within the budget therefore gives

.. math::
    0\le\sum_{i\in D}q_i\le\sum_{i\in D}B_i\le Q_{\rm budget}.

The same inequality bounds any time window of that positive response. It is
rigorous for the positive spectral quadrature under the glass acceptance
assumption of ``track_first_bounds``, in exact arithmetic. It does not
certify continuous wavelength integration, roundoff, atlas interpolation,
the finite RTE kernel or light beyond the outer radius.
See docs/muon-primary-transport.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..sources import SpectralLightElements
from .primary_limits import LIMITS
from .step_time import timed
from .track_first_bounds import combined_first_scattering_segment_bounds
from .track_pieces import (PieceFrame, PieceIntervals, TrackPieces, om_normals, ordered_intervals, piece_frame,
                           split_source)

if TYPE_CHECKING:
    from ..transport import TransportKernel
    from .first_charge_beta_atlas import FirstChargeBetaAtlas
    from .track_first_atlas import TrackFirstAtlasStore
    from .track_ge2_atlas import DiskTrackGe2Atlas


@dataclass(frozen=True)
class ChargeIntervals:
    r"""Rows (OM, piece, interval) with their geometry and light, arrays of length M.

    Attributes
    ----------
    om, index : (M,) int arrays
        OM and piece of the row.
    rho_m, z_m : (M,) arrays
        Impact and axial projection of the OM, m.
    normal : (M, 3) array
        Normal of the OM in the frame of the piece (:func:`lighthit.muon.track_pieces.om_normals`).
        The tables of orders >=2 take the look, which points opposite.
    low_m, high_m : (M,) arrays
        Ends :math:`u_l \le u_h` of the interval, m.
    density : (M,) array
        :math:`c_0'`, photons nm/m.
    beta : (M,) array
        Speed, v/c.
    """
    om: np.ndarray
    index: np.ndarray
    rho_m: np.ndarray
    normal: np.ndarray
    low_m: np.ndarray
    high_m: np.ndarray
    z_m: np.ndarray
    density: np.ndarray
    beta: np.ndarray

    def __len__(self) -> int:
        """Number of rows."""
        return len(self.om)

    def along_piece(self, rows: np.ndarray | slice = slice(None)) -> PieceIntervals:
        """The intervals as distances from the start of the piece, :math:`s = z - u`."""
        return PieceIntervals(self.index[rows], self.z_m[rows] - self.high_m[rows],
                              self.z_m[rows] - self.low_m[rows])


@dataclass(frozen=True)
class TimedIntervals(ChargeIntervals):
    r"""Rows with the clock of the piece and the time of its closest approach.

    Attributes
    ----------
    clock_ns_per_m : (M,) array
        :math:`\alpha`, ns/m.
    closest_ns : (M,) array
        :math:`t_c` from the time zero of the OM, ns.
    """
    clock_ns_per_m: np.ndarray
    closest_ns: np.ndarray

    def take(self, rows: np.ndarray) -> TimedIntervals:
        """The rows of a mask or of indices."""
        return TimedIntervals(**{name: value[rows] for name, value in vars(self).items()})

    def residual_ns(self, reference_ns_per_m: float | np.ndarray) -> np.ndarray:
        r"""Largest difference of the clocks at the ends, :math:`|\alpha - \alpha_{ref}|(u_h - u_l)/2`, ns."""
        return abs(self.clock_ns_per_m - reference_ns_per_m) * (self.high_m - self.low_m) / 2

    def shifted_closest_ns(self, reference_ns_per_m: float) -> np.ndarray:
        r"""Closest time :math:`t_c' = t_c + (\alpha_{ref} - \alpha)(u_l + u_h)/2`, ns.

        Matches the clock :math:`t_c - \alpha u` of the interval to that of a
        table row, :math:`\alpha_{ref}`, at the midpoint of the interval.
        """
        return self.closest_ns + (reference_ns_per_m - self.clock_ns_per_m) * (self.low_m + self.high_m) / 2


def joined(blocks: list[ChargeIntervals]) -> ChargeIntervals:
    """The rows of all blocks, in the order of the blocks."""
    columns = {name: np.concatenate([getattr(block, name) for block in blocks]) for name in vars(blocks[0])}
    return type(blocks[0])(**columns)


@dataclass(frozen=True)
class OrderOneTail:
    r"""Chords at one OM whose order 1 the table of :math:`\beta = 1` does not hold."""
    om: int
    chords: SpectralLightElements


@dataclass(frozen=True)
class PrimaryPaths:
    """What answers for every piece at every OM (step 2 of the primary).

    Attributes
    ----------
    order1 : TimedIntervals
        Rows of the order-1 table.
    tails : list of OrderOneTail
        Chords outside it, at most one entry per OM.
    ge2, ge2_rest : TimedIntervals
        Rows of the table of orders >=2, and the other rows of its radial shell.
    omitted_pe : (N,) array
        Bound of the order-1 charge left out per OM, pe.
    near_oms : tuple of int
        OMs with a piece inside the inner radius.
    inner_radius_m : float
        :math:`r_{min}`, m.
    metadata : dict
        Seconds of the step.
    """
    order1: TimedIntervals
    tails: list[OrderOneTail]
    ge2: TimedIntervals
    ge2_rest: TimedIntervals
    omitted_pe: np.ndarray
    near_oms: tuple[int, ...]
    inner_radius_m: float
    metadata: dict = field(default_factory=dict)


@timed(wall='geometry_bounds_seconds')
def primary_paths(track: TrackPieces, kernel: TransportKernel, *, first_store: TrackFirstAtlasStore,
                  ge2_store: DiskTrackGe2Atlas, origins_ns: np.ndarray, budget_pe: float) -> PrimaryPaths:
    r"""Intervals of every piece at every OM that a table covers, and those left to direct integrals.

    Parameters
    ----------
    track : TrackPieces
        The pieces.
    kernel : TransportKernel
        OMs, and the wavelength nodes of the bounds.
    first_store, ge2_store : TrackFirstAtlasStore, DiskTrackGe2Atlas
        Tables of order 1 and of orders >=2.
    origins_ns : (N,) array
        Time zero of every OM, ns.
    budget_pe : float
        :math:`Q_{\rm budget}`, pe.

    Returns
    -------
    PrimaryPaths
    """
    detector, pieces = kernel.detector, track.elements
    window_m = ge2_store.metadata.get('radius_window_m', kernel.config.radial_range_m)
    order1, shells, tails, near_oms = [], [], [], []
    omitted_pe = np.zeros(len(origins_ns))
    for om, position_m in enumerate(detector.positions_m):
        # 1. The OM in the frame of every piece; t_c = t_start + alpha z - t_OM.
        frame = piece_frame(pieces, position_m)
        normal = om_normals(frame, pieces.direction, detector.orientations[om])
        closest_ns = pieces.start_ns + frame.z_m * track.clock_ns_per_m - origins_ns[om]

        def rows(intervals: PieceIntervals) -> TimedIntervals:
            """The intervals of this OM with the light and the clock of their pieces."""
            i = intervals.index
            return TimedIntervals(
                om=np.full(len(i), om), index=i, rho_m=frame.rho_m[i], normal=normal[i], low_m=intervals.low_m,
                high_m=intervals.high_m, z_m=frame.z_m[i], density=track.density[i], beta=pieces.beta[i],
                clock_ns_per_m=track.clock_ns_per_m[i], closest_ns=closest_ns[i])

        # 2. Order 1 inside its table. Weak chords outside it are left out under a bound.
        cut = order1_cut(track, frame, first_store)
        order1.append(rows(cut.inside))
        if len(cut.outside):
            chords = split_source(pieces, cut.outside)
            tail = kept_chords(chords, position_m, float(detector.effective_area_m2[om]), kernel=kernel,
                               budget_pe=budget_pe)
            omitted_pe[om] = tail.omitted_pe
            if tail.chords is not None:
                tails.append(OrderOneTail(om, tail.chords))

        # 3. Orders >=2 between the inner and the outer radius.
        shell = radial_shell(frame, pieces.length_m, window_m, om=om)
        shells.append(rows(shell.intervals))
        if shell.inside_inner_radius:
            near_oms.append(om)

    # 4. The rows whose impact and speed the table of orders >=2 holds.
    ge2 = joined(shells)
    radii_m = ge2_store.impact_nodes_m
    covered = (radii_m[0] <= ge2.rho_m) & (ge2.rho_m <= radii_m[-1]) & track.relativistic[ge2.index]
    covered = published_rows(ge2_store, ge2, covered, charge_only=True)
    return PrimaryPaths(order1=joined(order1), tails=tails, ge2=ge2.take(covered), ge2_rest=ge2.take(~covered),
                        omitted_pe=omitted_pe, near_oms=tuple(near_oms), inner_radius_m=float(window_m[0]))


@dataclass(frozen=True)
class Order1Cut:
    """Intervals inside the order-1 table, as distances ``u``, and outside it, as distances ``s`` from the start."""
    inside: PieceIntervals
    outside: PieceIntervals


def order1_cut(track: TrackPieces, frame: PieceFrame, store: TrackFirstAtlasStore,
               mode: FirstChargeBetaAtlas | None = None) -> Order1Cut:
    r"""Clip the pieces to the order-1 table: :math:`[z - L, z]` and :math:`\rho` times its :math:`x` grid.

    An interval is inside when :math:`\rho > 0` is among the radii of the
    table, the overlap is not empty and :math:`\Delta\theta \le`
    ``LIMITS.cone_rad``. With ``mode`` the correction for :math:`\beta < 1`
    answers instead, for pieces of one particle in its own domain. Outside are
    the ends that the table does not reach, and the whole of the other pieces.

    Parameters
    ----------
    track : TrackPieces
        N pieces.
    frame : PieceFrame
        One OM in their frames.
    store : TrackFirstAtlasStore
        Radii ``radii_m`` and the grid ``x_edges`` of :math:`u/\rho`.
    mode : FirstChargeBetaAtlas, optional
        The correction for :math:`\beta < 1`.

    Returns
    -------
    Order1Cut

    Example
    -------
    The table reaches :math:`|u| \le 2\rho`; the piece of 10 m passes the OM
    at 1 m, 5 m from its start:

    >>> from types import SimpleNamespace
    >>> track = SimpleNamespace(elements=SimpleNamespace(length_m=np.array([10.])), cone_rad=np.zeros(1))
    >>> frame = PieceFrame(z_m=np.array([5.]), radial_m=np.array([[1., 0., 0.]]), rho_m=np.array([1.]))
    >>> cut = order1_cut(track, frame, SimpleNamespace(radii_m=np.array([.5, 9.]), x_edges=np.array([-2., 2.])))
    >>> cut.inside.low_m.tolist(), cut.inside.high_m.tolist()
    ([-2.0], [2.0])
    >>> cut.outside.low_m.tolist(), cut.outside.high_m.tolist()
    ([0.0, 7.0], [3.0, 10.0])
    """
    z_m, rho_m, length_m = frame.z_m, frame.rho_m, track.elements.length_m
    low_m = np.maximum(z_m - length_m, store.x_edges[0] * rho_m)
    high_m = np.minimum(z_m, store.x_edges[-1] * rho_m)
    if mode is None:
        usable = ((rho_m > 0) & (store.radii_m[0] <= rho_m) & (rho_m <= store.radii_m[-1])
                  & (low_m < high_m) & (track.cone_rad <= LIMITS.cone_rad))
    else:
        usable = (rho_m > 0) & track.one_particle
        usable[usable] = mode.supports_many(rho=rho_m[usable], beta=track.elements.beta[usable],
                                            lo=low_m[usable], hi=high_m[usable])
    inside = np.flatnonzero(usable)
    whole = np.flatnonzero(~usable)
    before = np.flatnonzero(usable & (z_m - high_m > 0))
    after = np.flatnonzero(usable & (z_m - low_m < length_m))
    outside = ordered_intervals(PieceIntervals(whole, np.zeros(len(whole)), length_m[whole]),
                                PieceIntervals(before, np.zeros(len(before)), (z_m - high_m)[before]),
                                PieceIntervals(after, (z_m - low_m)[after], length_m[after]))
    return Order1Cut(PieceIntervals(inside, low_m[inside], high_m[inside]), outside)


@dataclass(frozen=True)
class FirstCoverage:
    """Lengths in m of each piece eligible for the base row, beta mode or direct integral."""
    atlas_m: np.ndarray
    mode_m: np.ndarray
    direct_m: np.ndarray


def first_coverage(pieces: SpectralLightElements, frame: PieceFrame, phases: np.ndarray,
                   *, mode: FirstChargeBetaAtlas) -> FirstCoverage:
    """Lengths of the order-1 intervals by geometric and cone support.

    Parameters
    ----------
    pieces, frame : SpectralLightElements, PieceFrame
        N chords and one OM in their frames.
    phases : array
        Phase indices at the spectral nodes.
    mode : FirstChargeBetaAtlas
        The charge mode and its base grid.

    Returns
    -------
    FirstCoverage
        Three (N,) arrays in m. The direct length is the remainder
        L minus both accepted lengths, before budget pruning, numerical
        failures and time refinement. See docs/muon-primary-transport.md.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> from lighthit.muon.first_charge_beta_atlas import example_first_beta_atlas
    >>> from lighthit.muon.primary_polyline import example_track
    >>> pieces = example_track()
    >>> frame = piece_frame(pieces, np.array([5., 0., 2.]))
    >>> with TemporaryDirectory() as folder:
    ...     lengths = first_coverage(pieces, frame, np.array([1.5]), mode=example_first_beta_atlas(folder))
    >>> lengths.atlas_m.tolist()
    [1.0, 1.0, 1.0, 1.0]
    """
    track = TrackPieces.of(pieces, phases)
    base = order1_cut(track, frame, mode.base).inside
    beta = order1_cut(track, frame, mode.base, mode=mode).inside
    atlas_m = np.zeros(len(pieces))
    mode_m = np.zeros(len(pieces))
    atlas_m[base.index] = base.high_m - base.low_m
    mode_m[beta.index] = beta.high_m - beta.low_m
    mode_m[base.index] = 0.
    return FirstCoverage(atlas_m, mode_m, np.maximum(0., pieces.length_m - atlas_m - mode_m))


def omitted_prefix(bounds: np.ndarray, budget_pe: float) -> np.ndarray:
    r"""Mask of the longest increasing-bound prefix whose cumulative upper bound fits the budget.

    Sorting the bounds :math:`B_i` ascending, the pieces :math:`i \in D` with
    :math:`\sum_{i \in D} B_i \le Q_{budget}` (the prefix sums stay below
    the budget).

    Example
    -------
    Bounds 0.4, 0.1, 0.3 and budget 0.5: ascending 0.1, 0.3 (sum 0.4), then
    0.4 would give 0.8,

    >>> omitted_prefix(np.array([0.4, 0.1, 0.3]), 0.5).tolist()
    [False, True, True]
    """
    ranked = np.argsort(bounds)
    omit = np.zeros(len(bounds), bool)
    omit[ranked[np.cumsum(bounds[ranked]) <= budget_pe]] = True
    return omit


@dataclass(frozen=True)
class KeptChords:
    """Bound of the order-1 charge left out at one OM, pe, and the chords still to integrate, None if none is left."""
    omitted_pe: float
    chords: SpectralLightElements | None


def kept_chords(chords: SpectralLightElements, position_m: np.ndarray, area_m2: float, *, kernel: TransportKernel,
                budget_pe: float) -> KeptChords:
    """Bound the order 1 of the chords outside the table and leave out the longest prefix in the budget."""
    bounds_pe, _ = combined_first_scattering_segment_bounds(kernel, chords, position_m, effective_area_m2=area_m2)
    omit = omitted_prefix(bounds_pe, budget_pe)
    return KeptChords(float(bounds_pe[omit].sum()), None if omit.all() else chords.subset(~omit))


def published_rows(store: DiskTrackGe2Atlas, rows: TimedIntervals, mask: np.ndarray, *,
                   charge_only: bool) -> np.ndarray:
    """``mask`` restricted to the rows whose impact and ends the table of orders >=2 holds."""
    mask = mask.copy()
    if mask.any():
        mask[mask] = store.query_supported_many(rows.rho_m[mask], rows.high_m[mask], rows.low_m[mask],
                                                charge_only=charge_only)
    return mask


class MuonTrackRefused(ValueError):
    """A track the muon route cannot transport: its line runs through the centre of an OM.

    :class:`lighthit.EventTransport` takes such a muon through the shower route.
    """


@dataclass(frozen=True)
class RadialShell:
    """Intervals ``u`` between the two radii at one OM, and whether a piece enters the inner ball."""
    intervals: PieceIntervals
    inside_inner_radius: bool


def radial_shell(frame: PieceFrame, length_m: np.ndarray, window_m: tuple[float, float], *, om: int) -> RadialShell:
    r"""Intersect :math:`[z - L, z]` with :math:`r_{min}^2 \le \rho^2 + u^2 \le r_{max}^2`.

    The shell is :math:`u \in [-\sqrt{r_{max}^2 - \rho^2}, -\sqrt{r_{min}^2 -
    \rho^2}] \cup [\sqrt{r_{min}^2 - \rho^2}, \sqrt{r_{max}^2 - \rho^2}]`
    (one interval where :math:`\rho \ge r_{min}`). Only an overlap of the
    finite piece with the open inner ball counts as near. A line passing near the OM far beyond the
    piece is harmless.

    A piece on the axis of the OM (:math:`\rho = 0`) cannot be tabulated at
    any :math:`u`. It raises :class:`MuonTrackRefused` when its interval :math:`[z - L, z]`
    meets :math:`[-r_{max}, r_{max}]`, that is when it comes within the outer
    radius of the OM, not only the inner ball; the near-field solver is
    separate (``docs/computation.md``, "Muon rules near an OM").

    Example
    -------
    One piece of length 10 m along the line of sight, :math:`z = 12` m, with
    the window :math:`r_{min} = 1`, :math:`r_{max} = 20` m. The axial piece
    :math:`u \in [2, 12]` is outside the inner ball but inside the outer one,
    and raises:

    >>> frame = PieceFrame(z_m=np.array([12.]), radial_m=np.zeros((1, 3)), rho_m=np.array([0.]))
    >>> try:
    ...     radial_shell(frame, np.array([10.]), (1., 20.), om=0)
    ... except MuonTrackRefused as refusal:
    ...     print(str(refusal)[:45])
    the muon track runs through the centre of OM

    An axial piece ending beyond the outer radius, :math:`u \in [30, 40]`
    (z = 40), is not tabulated and does not raise:

    >>> frame = PieceFrame(z_m=np.array([40.]), radial_m=np.zeros((1, 3)), rho_m=np.array([0.]))
    >>> len(radial_shell(frame, np.array([10.]), (1., 20.), om=0).intervals)
    0
    """
    low, high = window_m
    z, rho = frame.z_m, frame.rho_m
    axial = rho == 0
    if np.any(axial & (z >= -high) & (z - length_m <= high)):
        raise MuonTrackRefused(f"the muon track runs through the centre of OM {om}, where the order >=2 tables "
                               "of a track do not reach; use the shower route")
    reach = np.sqrt(np.maximum(high * high - rho * rho, 0.))
    top, bottom = np.minimum(z, reach), np.maximum(z - length_m, -reach)
    candidate = (~axial) & (rho < high) & (top > bottom)
    inner = np.sqrt(np.maximum(low * low - rho * rho, 0.))
    split = candidate & (rho < low)
    enters_ball = bool(np.any(split & ~((top <= -inner) | (bottom >= inner))))
    plain = np.flatnonzero(candidate & ~split)
    back = np.flatnonzero(split & (np.minimum(top, -inner) > bottom))
    ahead = np.flatnonzero(split & (top > np.maximum(bottom, inner)))
    intervals = ordered_intervals(PieceIntervals(plain, bottom[plain], top[plain]),
                                  PieceIntervals(back, bottom[back], np.minimum(top, -inner)[back]),
                                  PieceIntervals(ahead, np.maximum(bottom, inner)[ahead], top[ahead]))
    return RadialShell(intervals, inside_inner_radius=enters_ball)
