r"""Streamed sources: order 0 and emission cells filled step by step.

Why
---
A step generator (lighthit-g4) can pass every charged step once through a
*light sink* instead of storing it. The sink keeps per source component and
per OM

* the direct light (order 0) of :mod:`lighthit.direct_ring`, charge and bins,
  on a provisional clock ``P`` with ``margin`` extra bins before the window;
* the earliest-arrival bound ``E`` of :func:`lighthit.event.common_time_origins`;
* the sums of the finest-level emission cells (:class:`lighthit.emission_cells.CellSums`)
  in a frame fixed before the event (vertex, direction, time of the primaries);

and nothing per step. :class:`StreamPlan` holds everything the sink needs
(the ring tables of the kernel, the frame, the clock); :func:`stream_elements`
is the same sink on stored steps (the reference of lighthit-g4's C++ sink).
:func:`streamed_showers` turns a sink result into one :class:`StreamedShower`
per component, which :class:`lighthit.shower.ShowerTransport` and
:class:`lighthit.event.EventTransport` take in place of steps.

Notation
--------
================  =======================  ====
symbol            code                     unit
================  =======================  ====
:math:`P_j`       origins                  ns
:math:`E_j`       earliest_ns              ns
:math:`O_j`       time_origin_ns           ns
:math:`w`         bin_width_ns             ns
:math:`k_j`       shift_bins               bins
================  =======================  ====

Method
------
1. Fix the provisional clock and the cell frame from the primary vertices.
2. Track the earliest arrival and retain the steps of each primary muon.
3. Accumulate order 0 and the finest-level emission-cell sums by component
   and family.
4. Read all components on one event clock, moving by whole bins.
5. Merge the cell sums into shower elements or muon family elements.
   Hand those elements, their common clock and their direct bins to the
   shower or muon route, respectively.

Clock. ``P_j = min_v (t_v + |y_j - x_v| n_g/c)`` over the primary vertices
``(x_v, t_v)``, ``n_g`` the smallest group index of the kernel's wavelength
nodes. Light moves no faster than ``c``, so ``P_j - E_j <= |y_j - x| (n_g - 1)/c``
and ``margin`` covers it. The origin of a streamed event is
``O_j = P_j - k_j w`` with ``k_j = ceil((P_j - E_j)/w)`` (``w`` the bin width,
``k_j >= 0``): a lower bound of the earliest arrival within one bin of ``E_j``,
on which the order-0 bins are exact (shifts by whole bins). The steps' own
route on the clock ``O`` gives the same order 0.

Steps and light. As :meth:`lighthit.sources.G4Shower.from_hdf5`: a step joins
two consecutive vertices of one particle and its light is the Frank-Tamm
integral along it (:func:`lighthit.g4_source.step_light`: ``c0 = 2 pi alpha 1e9 *
radiating path``, ``c2 = -c0 <1/beta^2>``, ``beta = <1/beta^2>^(-1/2)``); steps with
zero chord or true path, or whose start is below the threshold, are dropped. ``E`` uses
these steps; order 0 and the cells use those with ``beta * n_max > 1`` (``n_max``
the largest phase index of the kernel's wavelength nodes), as the shower route.

Muons (:class:`StreamedMuon`, :func:`streamed_sources`). Every step carries a
family: 0 for showers; for a muon (lighthit-g4 ``families``) -1 for the
muon's own steps, which the sink keeps as they are (``kept_steps``, the
primary of the muon route), and for every other step the uid of the daughter
of the muon it descends from, or :data:`SOFT_FAMILY` when that daughter is an
electron, positron or gamma (not from a nuclear process or a decay) of total energy below
``StreamPlan.of(soft_family_GeV=0.1)``: the soft halo, which the muon route
groups along the muon in any case (its ``shower_energy_GeV``), shares one
family and so its cells merge. The family is the last column of the cell key,
so the cells of a muon never mix families, and the muon route partitions them
with its family table (:func:`particle_ancestry`, roots from the particle
table) as it partitions steps.

The accuracy and cost as a function of the soft-family energy cut remain
unmeasured. See docs/streamed-showers.md for the sink layout and clock.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from .constants import C_VACUUM_M_PER_NS, FINE_STRUCTURE
from .direct_ring import (Clock, RingConfig, Steps, Tables, order0, ring_numerics, ring_tables, ring_unavailable,
                          step_spread_angles)
from .emission_cells import CellFrame, CellSums, EmissionCells, SUM_COLUMNS, cell_sums, merge_sums
from .g4_source import REFERENCE_PHASE_INDEX, STEP_SPREAD
from .sources import SpectralLightElements

if TYPE_CHECKING:
    from .transport import TransportKernel

__all__ = ["StreamPlan", "StreamedShower", "StreamedMuon", "stream_elements", "streamed_showers",
           "streamed_sources", "streamed_clock", "particle_ancestry", "family_roots", "stream_families",
           "KEPT_COLUMNS", "SOFT_FAMILY", "muon_cells"]

#: Family of the soft electromagnetic daughters of a muon (lighthit-g4 ``SOFT_FAMILY``).
SOFT_FAMILY = 1 << 62

#: Total energy cut in GeV for the soft electromagnetic halo. Its dependence
#: on the required accuracy and the resulting cell count remains open.
DEFAULT_SOFT_FAMILY_GEV = 0.1

#: Keys of the ring tables in :attr:`StreamPlan.arrays`, the names the C++ sink
#: of lighthit-g4 reads: field of :class:`lighthit.direct_ring.Tables` to key.
PLAN_KEYS = dict(
    position_m="pos", orientation="ori", area_m2="area", radius_m="R", n_phase="n", n_group="ng",
    mu_per_m="mu", efficiency_g="eg", lambda0_nm="lam0", step_nm="dlam", knots_nm="knots",
    acceptance="acc", n_phase_max="n_max", n_phase_min="n_min", efficiency_over_lambda2_max="spec_max",
    mu_min_per_m="mu_min", chord="band", chord_y0="band_y0", chord_log_step="band_dly",
    chord_x_over_sigmas="band_xo", chord_y_max="band_y1", sub_band_n_phase="sub_n",
    sub_band_group_speed="sub_vg", sub_band_light0="sub_ln0", sub_band_light2="sub_ln2",
    sub_band_dr_m="sub_dr", string_x_m="s_cx", string_y_m="s_cy", string_offset_m="s_dev",
    string_start="s_start", string_count="s_count", om_order="om_order", om_z_m="om_z")

#: Columns of a sink's ``kept_steps`` (the steps of family -1).
KEPT_COLUMNS = ("x", "y", "z", "dx", "dy", "dz", "length", "c0", "c2", "beta", "t0", "t1")


@dataclass(frozen=True)
class StreamPlan:
    """The settings and tables a light sink needs for one kernel and one event geometry.

    ``arrays`` is the flat dictionary handed to the sink (numpy arrays and
    numbers, documented in :meth:`of`).
    """
    arrays: dict
    frame: CellFrame
    cells: EmissionCells
    ring: RingConfig
    components: int
    reference_phase_index: float
    relative_edges_ns: np.ndarray
    margin_bins: int
    signature: tuple = field(repr=False, default=())

    @classmethod
    def of(cls, kernel: TransportKernel, vertices_m: ArrayLike, *, times_ns: ArrayLike = 0.0,
           axis: ArrayLike | None = None, components: int = 1, ring: RingConfig | None = None,
           cells: EmissionCells | None = None, reference_phase_index: float = REFERENCE_PHASE_INDEX,
           early_margin_ns: float = 0.0, soft_family_GeV: float = DEFAULT_SOFT_FAMILY_GEV) -> StreamPlan:
        """Plan for ``kernel`` and primaries starting at ``vertices_m`` (one or more points).

        ``axis`` (default +z) and the first vertex give the cell frame, the
        earliest vertex time its delay origin. ``early_margin_ns`` adds bins
        before the window, room for an earlier common clock of other sources.
        ``soft_family_GeV``: muon daughters (e+-, gamma) below it share
        :data:`SOFT_FAMILY` (0: every daughter its own family).

        Parameters
        ----------
        kernel : TransportKernel
            Medium, OM geometry and uniform readout bins.
        vertices_m : (3,) or (V, 3) array
            Primary vertices in m.
        times_ns : float or (V,) array
            Primary times in ns, a scalar shared across vertices if given.
        axis : (3,) array, optional
            Axial direction of the cell frame.
        components : int
            Number of independent light components in the event.
        ring, cells : RingConfig and EmissionCells, optional
            Direct-ring integration and cell lattice settings.
        reference_phase_index : float
            Phase index at which the generator integrates the radiating path.
            Defaults to the phase index used by `G4Shower.from_rows`.
        early_margin_ns : float
            Additional room before the provisional readout window in ns.
        soft_family_GeV : float
            Total-energy cut in GeV for sharing a soft family.

        Returns
        -------
        StreamPlan
            Per-OM ring tables, clocks and a common emission cell frame.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
        >>> plan.components, plan.arrays["origins"].shape
        (1, (1,))
        """
        ring = ring or RingConfig()
        cells = cells or EmissionCells()
        _validate_plan(kernel, components=components, early_margin_ns=early_margin_ns,
                       soft_family_GeV=soft_family_GeV)

        # 1. Primary vertices, emission frame and provisional OM clock.
        primaries = _primary_vertices(vertices_m, times_ns)
        axis = np.array([0.0, 0.0, 1.0]) if axis is None else np.asarray(axis, float)
        frame = CellFrame(tuple(primaries.positions_m[0]), tuple(axis), float(primaries.times_ns.min()))
        tables = ring_tables(kernel, ring)
        clock = _provisional_clock(kernel, tables, primaries, early_margin_ns=early_margin_ns)

        # The Python and C++ sinks read the same flat plan.
        arrays = _sink_arrays(
            tables, clock, frame, ring=ring, cells=cells, components=components,
            reference_phase_index=reference_phase_index, soft_family_GeV=soft_family_GeV)
        signature = (len(tables.position_m), tuple(np.round(clock.edges_ns, 9)),
                     id(kernel.detector), id(kernel.medium))
        return cls(arrays=arrays, frame=frame, cells=cells, ring=ring, components=int(components),
                   reference_phase_index=float(reference_phase_index), relative_edges_ns=clock.edges_ns.copy(),
                   margin_bins=clock.margin_bins, signature=signature)

    def empty_result(self) -> dict:
        """A sink result with nothing in it (the shapes of :func:`stream_elements`).

        Returns
        -------
        dict
            Zero charges, bins and moments. The arrival bounds start at infinity.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
        >>> plan.empty_result()["earliest_ns"].tolist()
        [[inf]]
        """
        components = self.components
        shape = (components, len(self.arrays["pos"]))
        bins = self.arrays["n_bins"]
        return dict(charge=np.zeros(shape), bins=np.zeros((*shape, bins)), skipped=np.zeros(shape),
                    earliest_ns=np.full(shape, np.inf), pairs=np.zeros(components, np.int64),
                    tested=np.zeros(components, np.int64), steps=np.zeros(components, np.int64),
                    ring_steps=np.zeros(components, np.int64), light=np.zeros(components),
                    ring_light=np.zeros(components), cell_key=[np.zeros((0, 8), np.int64)] * components,
                    cell_sums=[np.zeros((0, len(SUM_COLUMNS)))] * components,
                    kept_steps=[np.zeros((0, len(KEPT_COLUMNS)))] * components)


@dataclass(frozen=True)
class _Primaries:
    positions_m: np.ndarray
    times_ns: np.ndarray


@dataclass(frozen=True)
class _ProvisionalClock:
    provisional_ns: np.ndarray
    edges_ns: np.ndarray
    width_ns: float
    margin_bins: int
    group_index: float
    max_phase: float


def _validate_plan(kernel, *, components, early_margin_ns, soft_family_GeV):
    """Check the ring geometry and settings shared by the two sinks."""
    reason = ring_unavailable(kernel)
    if reason is not None:
        raise ValueError(f"streamed showers need the direct ring: {reason}")
    if not np.isfinite(soft_family_GeV) or soft_family_GeV < 0:
        raise ValueError("soft_family_GeV must be finite and nonnegative")
    if int(components) < 1 or not np.isfinite(early_margin_ns) or early_margin_ns < 0:
        raise ValueError("at least one component and a nonnegative early margin required")


def _primary_vertices(vertices_m, times_ns):
    """Broadcast the primary emission times over the vertices."""
    vertices = np.atleast_2d(np.asarray(vertices_m, float))
    times = np.broadcast_to(np.asarray(times_ns, float), (len(vertices),)).copy()
    if vertices.shape[1] != 3 or not np.isfinite(vertices).all() or not np.isfinite(times).all():
        raise ValueError("vertices_m must be finite points and times_ns finite")
    return _Primaries(vertices, times)


def _provisional_clock(kernel, tables, primaries, *, early_margin_ns):
    r"""Compute $P_j$ and the margin from the fastest group flight."""
    vertices, times = primaries.positions_m, primaries.times_ns
    sample = kernel.medium.sample(np.asarray(kernel.wavelength.wavelength_nm, float))
    group_index = float(np.min(sample["group_index"]))
    max_phase = float(np.max(sample["phase_index"]))
    positions = np.ascontiguousarray(tables.position_m)
    distance = np.linalg.norm(positions[:, None, :] - vertices[None, :, :], axis=2)
    provisional = np.min(times[None, :] + distance * group_index / C_VACUUM_M_PER_NS, axis=1)
    edges = np.asarray(kernel.config.relative_time_edges_ns, float)
    width = float(edges[1] - edges[0])
    reach = float(np.max(np.min(distance, axis=1))) * max(group_index - 1.0, 0.0) / C_VACUUM_M_PER_NS
    margin = int(np.ceil((reach + float(early_margin_ns)) / width)) + 1
    return _ProvisionalClock(
        provisional_ns=provisional, edges_ns=edges, width_ns=width, margin_bins=margin,
        group_index=group_index, max_phase=max_phase)


def _sink_arrays(tables, clock, frame, *, ring, cells, components, reference_phase_index, soft_family_GeV):
    """Pack the shared ring tables, clock and cell lattice for the sink ABI."""
    num = ring_numerics(ring)
    vectors = frame.vectors()
    level = cells.levels[0]
    c = np.ascontiguousarray
    arrays = dict(
        components=int(components), reference_phase_index=float(reference_phase_index),
        soft_family_GeV=float(soft_family_GeV),
        max_phase=clock.max_phase, light_per_m=float(2 * np.pi * FINE_STRUCTURE * 1e9),
        flight_ns_per_m=clock.group_index / C_VACUUM_M_PER_NS,
        origins=c(clock.provisional_ns), edge0=float(clock.edges_ns[0]) - clock.margin_bins * clock.width_ns,
        bin_w=clock.width_ns, n_bins=int(len(clock.edges_ns) - 1 + clock.margin_bins),
        end_x=c(num.end_nodes), end_w=c(num.end_weights),
        inner_x=c(num.inner_nodes), inner_w=c(num.inner_weights), piece_m=num.piece_m,
        pair_tol=num.pair_tolerance_pe, chunks=num.chunks,
        band_cols=int(tables.chord.shape[1]),
        spread_switch=num.spread_switch, spread_sigmas=num.spread_sigmas,
        spread_peak_margin=num.spread_peak_margin, spread_shared_ratio=num.spread_shared_ratio,
        cap_mid_y=num.cap_mid_y,
        spread_base=float(STEP_SPREAD.base), spread_slope=float(STEP_SPREAD.slope),
        spread_onset=float(STEP_SPREAD.onset), spread_decades=float(STEP_SPREAD.decades),
        band_sigma=num.band_sigma_rad, spread_x=c(num.spread_nodes), spread_w=c(num.spread_weights),
        cap0_x=c(num.wide_cap_nodes), cap0_w=c(num.wide_cap_weights), cap2_x=c(num.mid_cap_nodes),
        cap2_w=c(num.mid_cap_weights),
        cap6_x=c(num.narrow_cap_nodes), cap6_w=c(num.narrow_cap_weights),
        sub_cols=int(tables.sub_band_light0.shape[1]),
        frame_centre=c(vectors.centre_m), frame_axis=c(vectors.axis), frame_u=c(vectors.u), frame_v=c(vectors.v),
        delay_origin=float(frame.delay_origin_ns),
        cell_size=c([level.axial_m, level.transverse_m, np.radians(level.angle_deg),
                     level.inverse_beta, level.delay_ns]))
    for name, key in PLAN_KEYS.items():
        value = getattr(tables, name)
        arrays[key] = c(value) if isinstance(value, np.ndarray) else float(value)
    return arrays


def stream_elements(plan: StreamPlan, elements: SpectralLightElements,
                    component: ArrayLike | None = None, family: ArrayLike | None = None) -> dict:
    """The light sink on stored steps: the result dictionary of lighthit-g4's sink.

    ``elements`` are steps as :meth:`lighthit.sources.G4Shower.from_hdf5` gives
    them (its threshold already applied); ``component`` the component of every
    step (default 0); ``family`` its family (default 0; -1: kept as a step).

    Parameters
    ----------
    plan : StreamPlan
        Receiver tables, provisional time bins and cell lattice.
    elements : SpectralLightElements
        ``N`` steps with their geometry in m and emission times in ns.
    component, family : (N,) array, optional
        Component and family labels, respectively.

    Returns
    -------
    dict
        Earliest arrival in ns, direct charge and bins in pe, finest cell
        sums and retained primary steps, indexed first by component.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
    >>> stream_elements(plan, example_step())["steps"].tolist()
    [1]
    """
    arrays = plan.arrays
    tables = Tables(**{name: arrays[key] for name, key in PLAN_KEYS.items()})
    clock = Clock(origin_ns=arrays["origins"], first_edge_ns=arrays["edge0"],
                  bin_width_ns=arrays["bin_w"], bins=arrays["n_bins"])
    numerics = ring_numerics(plan.ring)
    out = plan.empty_result()
    tags = _step_tags(len(elements.length_m), plan.components, component=component, family=family)
    for k in range(plan.components):
        mask = tags.component == k
        if not np.any(mask):
            continue
        part = elements if np.all(mask) else elements.subset(mask)
        families = tags.family[mask]

        # 2. Keep primary muon steps and record the earliest arrival of all steps.
        _record_steps(out, k, part, families=families, arrays=arrays)
        valid = part.beta * arrays["max_phase"] > 1
        if not np.any(valid):
            continue
        part = part if np.all(valid) else part.subset(valid)

        # 3. Accumulate the direct ring and the sums of each emission cell.
        _record_ring(out, k, part, tables=tables, clock=clock, numerics=numerics)
        _record_cells(out, k, part, families=families[valid], plan=plan)
    return out


@dataclass(frozen=True)
class _StepTags:
    component: np.ndarray
    family: np.ndarray


def _step_tags(count, components, *, component, family):
    """One component and family label for each step."""
    component = np.zeros(count, np.int64) if component is None else np.asarray(component, np.int64)
    if component.shape != (count,) or np.any(component < 0) or np.any(component >= components):
        raise ValueError("one component in [0, components) per step required")
    family = np.zeros(count, np.int64) if family is None else np.asarray(family, np.int64)
    if family.shape != component.shape:
        raise ValueError("one family per step required")
    return _StepTags(component, family)


def _record_steps(out, k, part, *, families, arrays):
    """Store primary steps, total light coefficient and the arrival bound."""
    from .basis_response import earliest_element_arrival

    kept = families < 0
    if np.any(kept):
        primary = part.subset(kept)
        out["kept_steps"][k] = np.column_stack((
            primary.start_m, primary.direction, primary.length_m,
            primary.coefficient0, primary.coefficient2, primary.beta, primary.start_ns, primary.end_ns))
    out["steps"][k] = len(part.length_m)
    out["light"][k] = float(part.coefficient0.sum())
    out["earliest_ns"][k] = earliest_element_arrival(
        receivers=arrays["pos"], starts=np.ascontiguousarray(part.start_m),
        directions=np.ascontiguousarray(part.direction), lengths=np.ascontiguousarray(part.length_m),
        start_ns=np.ascontiguousarray(part.start_ns),
        group_index=arrays["flight_ns_per_m"] * C_VACUUM_M_PER_NS)


def _record_ring(out, k, part, *, tables, clock, numerics):
    """Add first-entry direct light to the component's provisional bins."""
    out["ring_steps"][k] = len(part.length_m)
    out["ring_light"][k] = float(part.coefficient0.sum())
    spread = step_spread_angles(part)
    contiguous = np.ascontiguousarray
    steps = Steps(
        start_m=contiguous(part.start_m), direction=contiguous(part.direction), length_m=contiguous(part.length_m),
        c0=contiguous(part.coefficient0), c2=contiguous(part.coefficient2), beta=contiguous(part.beta),
        start_ns=contiguous(part.start_ns), end_ns=contiguous(part.end_ns),
        sigma_rad=spread.sigma_rad, kappa=spread.kappa)
    ring = order0(steps=steps, tables=tables, clock=clock, numerics=numerics)
    out["charge"][k] = ring.charge_pe
    out["bins"][k] = ring.bins_pe
    out["skipped"][k] = ring.skipped_bound_pe
    out["pairs"][k] = ring.pairs
    out["tested"][k] = ring.om_tests


def _record_cells(out, k, part, *, families, plan):
    """Keep sums at the finest level, with one key per cell and family."""
    celled = families >= 0
    if np.any(celled):
        sums = cell_sums(
            elements=part if np.all(celled) else part.subset(celled), frame=plan.frame,
            level=plan.cells.levels[0], family=families[celled])
        out["cell_key"][k], out["cell_sums"][k] = sums.key, sums.sums


def streamed_clock(plan: StreamPlan, earliest_ns: ArrayLike) -> StreamClock:
    r"""Set the OM clocks by rounding the earliest arrivals down to a bin edge.

    :math:`O_j=P_j-k_jw` with
    :math:`k_j=\max(0,\lceil(P_j-E_j)/w\rceil)`.

    Parameters
    ----------
    plan : StreamPlan
        Provisional origins and uniform bin width.
    earliest_ns : (M,) array
        Earliest arrival for each of the `M` OMs, in ns.

    Returns
    -------
    StreamClock
        Event origins in ns and each OM's shift in bins.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
    >>> clock = streamed_clock(plan, plan.arrays["origins"] - plan.arrays["bin_w"])
    >>> clock.shift_bins.tolist()
    [1]
    """
    a = plan.arrays
    provisional, width = np.asarray(a["origins"]), float(a["bin_w"])
    earliest = np.asarray(earliest_ns, float)
    gap = np.where(np.isfinite(earliest), provisional - earliest, 0.0)
    shift = np.maximum(0, np.ceil(gap / width - 1e-12)).astype(np.int64)
    if np.any(shift > plan.margin_bins):
        raise ValueError("a step arrived earlier than the plan's margin allows")
    return StreamClock(provisional - shift * width, shift)


@dataclass(frozen=True)
class StreamedShower:
    """One shower component of a streamed event: cells, direct light and its clock.

    ``elements`` are the emission cells (spectral cones) for orders 1 and
    >=2; the direct light is kept on the provisional clock and read on any
    origin ``P - k w`` (:meth:`direct`).
    """
    elements: SpectralLightElements
    direct_charge: np.ndarray
    direct_bins_provisional: np.ndarray
    provisional_origin_ns: np.ndarray
    bin_width_ns: float
    margin_bins: int
    n_bins: int
    time_origin_ns: np.ndarray
    original_coefficient: float
    info: dict
    receivers: np.ndarray | None = None
    cone_model: str = "spectral"

    def __len__(self) -> int:
        return len(self.elements.length_m)

    def shifts(self, origins: ArrayLike) -> np.ndarray:
        """Whole-bin shifts ``k`` of ``origins = P - k w`` (checked).

        Parameters
        ----------
        origins : array_like
            One event-clock origin per OM, in ns.

        Returns
        -------
        ndarray
            The integer shifts in bins from the provisional clock.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel, example_step
        >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
        >>> shower, = streamed_showers(plan, stream_elements(plan, example_step()))
        >>> shower.shifts(shower.provisional_origin_ns).tolist()
        [0]
        """
        provisional = np.asarray(self.provisional_origin_ns)
        origins = np.asarray(origins, float)
        if origins.shape != provisional.shape:
            raise ValueError("one origin per OM of the streamed shower required")
        steps = (provisional - origins) / self.bin_width_ns
        shift = np.rint(steps).astype(np.int64)
        if np.any(np.abs(steps - shift) > 1e-6) or np.any(shift < 0) \
                or np.any(shift > self.margin_bins):
            raise ValueError("a streamed shower is read only on origins P - k w within its margin")
        return shift

    def direct(self, origins: ArrayLike, edges_ns: ArrayLike | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Order-0 charge and bins on ``origins``; ``edges_ns``, the relative
        time edges of the kernel that reads them, must be those of the plan.

        Parameters
        ----------
        origins : array_like
            One event-clock origin per OM, in ns.
        edges_ns : array_like, optional
            Relative time edges to validate against the plan.

        Returns
        -------
        charge, bins : ndarray
            Total charge by OM and charge by OM and relative time bin, in pe.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel, example_step
        >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
        >>> shower, = streamed_showers(plan, stream_elements(plan, example_step()))
        >>> charge, bins = shower.direct(shower.time_origin_ns)
        >>> charge.size == bins.shape[0] == 1
        True
        """
        if edges_ns is not None:
            edges = np.asarray(edges_ns, float)
            first = self.info.get("first_edge_ns")
            if (len(edges) - 1 != self.n_bins
                    or not np.allclose(np.diff(edges), self.bin_width_ns, rtol=0, atol=1e-9)
                    or (first is not None and abs(float(edges[0]) - first) > 1e-9)):
                raise ValueError("the streamed direct light was filled on other time bins "
                                 "than those of this kernel")
        shift = self.shifts(origins)
        start = self.margin_bins - shift
        index = start[:, None] + np.arange(self.n_bins)[None, :]
        bins = np.take_along_axis(self.direct_bins_provisional, index, axis=1)
        return self.direct_charge.copy(), bins

    def restricted(self, receivers: ArrayLike) -> StreamedShower:
        """The same shower on the OMs ``receivers`` only.

        Parameters
        ----------
        receivers : array_like
            Integer OM rows in the original order-0 arrays.

        Returns
        -------
        StreamedShower
            The selected direct response and clocks and the common emission cells.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel, example_step
        >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.], [4., 0., 0.]]), [0., 0., 0.])
        >>> shower, = streamed_showers(plan, stream_elements(plan, example_step()))
        >>> shower.restricted([1]).direct_charge.size
        1
        """
        receivers = np.asarray(receivers, np.int64)
        return replace(self, direct_charge=self.direct_charge[receivers],
                       direct_bins_provisional=self.direct_bins_provisional[receivers],
                       provisional_origin_ns=self.provisional_origin_ns[receivers],
                       time_origin_ns=self.time_origin_ns[receivers], receivers=receivers)


@dataclass(frozen=True)
class StreamedMuon(StreamedShower):
    """A muon of a streamed event: its own steps, the cells of its families, the direct light.

    ``elements`` are the muon's steps (``uid = primary_uid``) followed by the
    emission cells of its descendants (``uid`` the family root);
    ``ancestry`` is the family table of the muon route (``element_family``
    aligned with ``elements``).
    """
    ancestry: dict = field(default_factory=dict)
    primary_uid: int = 0


def streamed_showers(plan: StreamPlan, result: dict, *, labels: list[str] | None = None) -> list[StreamedShower | None]:
    """One :class:`StreamedShower` per component of a sink result (one event clock).

    Parameters
    ----------
    plan : StreamPlan
        Event clock, cell lattice and component count.
    result : dict
        The direct light, earliest arrivals and cell sums from the sink.
    labels : list of str, optional
        One label per component.

    Returns
    -------
    list of StreamedShower or None
        Shower sources, with None for components without light.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
    >>> streamed_showers(plan, plan.empty_result())
    [None]
    """
    return streamed_sources(plan, result, labels=labels)


# Warm assembly of the 1 TeV muon source: 0.2203 s wall time.
# NUMBA_NUM_THREADS=4 python scripts/route_speed/muon_stream.py mu1 OUTDIR 4
def streamed_sources(plan: StreamPlan, result: dict, *, labels: list[str] | None = None,
                     muons: dict[int, tuple[np.ndarray, int]] | None = None) -> list[StreamedShower | None]:
    """One source per component of a sink result, all on one event clock.

    ``muons`` maps a component to ``(particles, primary_uid)``: the particle
    table of the event (lighthit-g4, at least the primary and its daughters)
    and the uid of the muon whose families the sink kept; that component
    becomes a :class:`StreamedMuon`, every other a :class:`StreamedShower`
    (None for a component without light).

    Parameters
    ----------
    plan : StreamPlan
        Component count, cell lattice and provisional clock of the sink.
    result : dict
        Light and moment sums returned by the sink.
    labels : list of str, optional
        One label per component.
    muons : dict, optional
        Full or primary-and-daughter particle table and primary uid per muon component.

    Returns
    -------
    list of StreamedShower, StreamedMuon or None
        Sources ready for the two transport routes, on the same OM clock.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
    >>> source, = streamed_sources(plan, stream_elements(plan, example_step()))
    >>> type(source).__name__, len(source)
    ('StreamedShower', 1)
    """
    # 4. One event clock, rounded to whole provisional bins.
    earliest = np.min(np.asarray(result["earliest_ns"], float), axis=0)
    clock = streamed_clock(plan, earliest)

    # 5. Merge each component's cells and attach any primary muon steps.
    muons = dict(muons or {})
    return [_streamed_component(
        plan, result, k, clock=clock, labels=labels, muon=muons.get(k),
        is_muon=k in muons) for k in range(plan.components)]


class StreamClock(NamedTuple):
    """Whole-bin event origins and the shift from the provisional clock."""

    origins_ns: np.ndarray
    shift_bins: np.ndarray


def _streamed_component(plan, result, k, *, clock, labels, muon, is_muon):
    """Reconstitute one emitting component from the sink's sufficient statistics."""
    sums = CellSums(key=result["cell_key"][k], sums=result["cell_sums"][k],
                    frame=plan.frame, level=plan.cells.levels[0])
    if "kept_steps" in result:
        kept = np.asarray(result["kept_steps"][k], float)
    else:
        kept = np.zeros((0, len(KEPT_COLUMNS)))
    if is_muon and not len(kept):
        raise ValueError(f"component {k}: the sink kept no muon steps (run with families)")
    if not len(sums) and not len(kept):
        return None
    if len(sums):
        elements, cell_info = merge_sums(sums, plan.cells, reference_phase_index=plan.reference_phase_index,
                                         provenance={"streamed": True, "component": k})
    else:
        elements, cell_info = None, dict(finest_cells=0, cells=0, elements=0)
    if is_muon:
        particles, primary_uid = muon
        muon_light = _streamed_muon_light(plan, kept, elements, particles=particles,
                                         primary_uid=primary_uid, component=k)
        elements = muon_light.elements
        cell_info = dict(cell_info, kept_steps=len(kept))
    elif len(kept):
        raise ValueError(f"component {k} kept steps but is not a muon of ``muons``")

    fields = _streamed_fields(plan, result, k, clock=clock, cell_info=cell_info, labels=labels)
    if is_muon:
        return StreamedMuon(elements=elements, ancestry=muon_light.ancestry,
                            primary_uid=int(primary_uid), **fields)
    return StreamedShower(elements=elements, **fields)


def _streamed_fields(plan, result, k, *, clock, cell_info, labels):
    """Direct light and metadata common to the streamed shower and muon."""
    info = dict(
        cell_info, steps=int(result["steps"][k]), ring_steps=int(result["ring_steps"][k]),
        pairs=int(result["pairs"][k]), om_tests=int(result["tested"][k]),
        skipped_bound_max_pe=float(np.max(result["skipped"][k], initial=0.0)),
        skipped_bound_sum_pe=float(np.sum(result["skipped"][k])),
        clock_shift_bins_max=int(clock.shift_bins.max(initial=0)),
        first_edge_ns=float(plan.relative_edges_ns[0]), label=None if labels is None else labels[k])
    return dict(
        direct_charge=np.asarray(result["charge"][k], float).copy(),
        direct_bins_provisional=np.asarray(result["bins"][k], float),
        provisional_origin_ns=np.asarray(plan.arrays["origins"], float).copy(),
        bin_width_ns=float(plan.arrays["bin_w"]), margin_bins=int(plan.margin_bins),
        n_bins=int(len(plan.relative_edges_ns) - 1), time_origin_ns=clock.origins_ns.copy(),
        original_coefficient=float(result["light"][k]), info=info)


@dataclass(frozen=True)
class _MuonLight:
    elements: SpectralLightElements
    ancestry: dict


def _streamed_muon_light(plan, kept, cells, *, particles, primary_uid, component):
    """Join the primary steps and the secondary cells, and attach their ancestry."""
    count = len(kept)
    primary = SpectralLightElements(
        start_m=kept[:, 0:3], direction=kept[:, 3:6], length_m=kept[:, 6],
        coefficient0=kept[:, 7], coefficient2=kept[:, 8], beta=kept[:, 9],
        start_ns=kept[:, 10], end_ns=kept[:, 11], row_index=np.arange(count, dtype=np.int64),
        uid=np.full(count, int(primary_uid), np.int64), reference_phase_index=plan.reference_phase_index,
        provenance={"streamed": True, "component": component, "kept_steps": count}, cone_model="spectral")
    elements = primary if cells is None else SpectralLightElements.joined(primary, cells)
    try:
        ancestry = _cell_ancestry(family_roots(particles, primary_uid), elements, count,
                                  start_m=kept[0, 0:3], start_ns=kept[0, 10])
    except ValueError as error:
        raise ValueError(f"component {component}: {error} of uid {primary_uid} "
                         "in the particle table") from None
    return _MuonLight(elements, ancestry)


def _cell_ancestry(roots, elements, kept, *, start_m, start_ns):
    """Family table of the muon route for a muon's steps (the first ``kept``
    elements) followed by the cells of its families (``uid`` the family)."""
    if np.any(elements.uid == SOFT_FAMILY):
        # one root for the soft halo: the start of the muon, so that the
        # muon route measures its delays from the muon's light front
        roots = dict(uid=np.r_[roots["uid"], SOFT_FAMILY],
                     family_uid=np.r_[roots["family_uid"], SOFT_FAMILY],
                     pdgid=np.r_[roots["pdgid"], 11],
                     energy_GeV=np.r_[roots["energy_GeV"], 0.0],
                     start_m=np.vstack((roots["start_m"], np.reshape(start_m, (1, 3)))),
                     start_ns=np.r_[roots["start_ns"], float(start_ns)],
                     creator=np.append(roots["creator"], "soft halo"))
    family = np.asarray(elements.uid, np.int64)
    missing = np.setdiff1d(np.unique(family[kept:]), roots["uid"])
    if len(missing):
        raise ValueError(f"families {missing[:5].tolist()} are not daughters")
    return dict(roots, element_family=family)


def muon_cells(steps: SpectralLightElements, ancestry: dict, primary_uid: int, *, max_phase: float,
               cells: EmissionCells | None = None, soft_family_GeV: float = DEFAULT_SOFT_FAMILY_GEV,
               reference_phase_index: float | None = None) -> MuonCells | None:
    """Stored steps of a muon as a streamed muon has them: its own steps and the cells of its families.

    ``ancestry`` is the muon route's family table of ``steps`` (``element_family``
    per step: ``primary_uid`` for the muon's own steps, otherwise the daughter of
    the muon the step descends from). Families as :func:`stream_families`: the
    soft e+-/gamma daughters below ``soft_family_GeV`` (not nuclear, not decay)
    share :data:`SOFT_FAMILY`. The cell frame is that of the sink: the start,
    direction and time of the muon's first step. Steps with
    ``beta * max_phase <= 1`` give no cells (as the sink). Order 0 is not
    computed from the result: it belongs on the original steps.

    Returns ``(elements, ancestry, info)``, or None when a step does not descend
    from the muon (``element_family < 0``) or the muon has no steps.

    Parameters
    ----------
    steps : SpectralLightElements
        All stored steps of the muon component.
    ancestry : dict
        The family table from :func:`particle_ancestry`.
    primary_uid : int
        Particle identifier of the primary muon.
    max_phase : float
        Largest phase index across wavelength nodes.
    cells : EmissionCells, optional
        Lattice levels and merging settings.
    soft_family_GeV : float
        Total energy cut for sharing one family.
    reference_phase_index : float, optional
        Phase index for comparing cell coefficients, taken from the steps by default.

    Returns
    -------
    MuonCells or None
        Primary steps and family cells, their ancestry, and cell counts. A
        component without radiating secondary steps also returns None.

    Example
    -------
    >>> from lighthit.direct_ring import example_step
    >>> muon_cells(example_step(), {"element_family": [-1]}, 1, max_phase=1.5) is None
    True
    """
    cells = cells or EmissionCells()
    family = np.asarray(ancestry["element_family"], np.int64)
    if family.shape != (len(steps),):
        raise ValueError("one family per step required")
    own = family == int(primary_uid)
    if not np.any(own) or np.any(family < 0):
        return None
    family = np.where(np.isin(family, _soft_roots(ancestry, soft_family_GeV)), SOFT_FAMILY, family)
    first = int(np.flatnonzero(own)[0])
    celled = ~own & (steps.beta * float(max_phase) > 1)
    if not np.any(celled):
        return None

    # Retain each primary step and represent the secondary light by family cells.
    frame = CellFrame(tuple(steps.start_m[first]), tuple(steps.direction[first]),
                      float(steps.start_ns[first]))
    phase = float(steps.reference_phase_index if reference_phase_index is None else reference_phase_index)
    merged, info = _secondary_cells(steps, celled, family, frame=frame, cells=cells, phase_index=phase)
    kept = steps.subset(own)
    kept = replace(kept, uid=np.full(len(kept), int(primary_uid), np.int64))
    elements = SpectralLightElements.joined(kept, merged)

    roots = {name: np.asarray(value) for name, value in ancestry.items() if name != "element_family"}
    table = _cell_ancestry(roots, elements, len(kept),
                           start_m=steps.start_m[first], start_ns=steps.start_ns[first])
    info = dict(info, kept_steps=int(len(kept)), steps=int(len(steps)), celled_steps=int(celled.sum()))
    return MuonCells(elements, table, info)


class MuonCells(NamedTuple):
    """Primary steps and family cells, their ancestry, and cell counts."""

    elements: SpectralLightElements
    ancestry: dict
    info: dict


def _secondary_cells(steps, celled, family, *, frame, cells, phase_index):
    """Sum the secondary light on the finest lattice and merge supported cells."""
    sums = cell_sums(elements=steps.subset(celled), frame=frame, level=cells.levels[0], family=family[celled])
    return merge_sums(sums, cells, reference_phase_index=phase_index,
                      provenance={"cells_of_stored_steps": True})


def _soft_roots(ancestry, soft_family_GeV):
    """Electromagnetic roots below the total-energy cut, outside decays and nuclear processes."""
    pdg = np.abs(np.asarray(ancestry["pdgid"], np.int64))
    allowed = np.array(["nucl" not in str(creator).lower() and str(creator) != "Decay"
                        for creator in ancestry["creator"]], bool)
    below = np.asarray(ancestry["energy_GeV"], float) < soft_family_GeV
    return np.asarray(ancestry["uid"], np.int64)[((pdg == 11) | (pdg == 22)) & allowed & below]


def family_roots(particles: np.ndarray, primary_uid: int) -> dict:
    """The family roots of the muon route: the daughters of ``primary_uid``.

    ``particles`` is a particle table of lighthit-g4 (``uid``, ``parent_uid``,
    ``pdgid``, ``mass_GeV``, ``creator``, ``x_m``, ``y_m``, ``z_m``, ``t_ns``,
    ``e_kin_GeV``). Columns of the muon route's ancestry: ``uid``,
    ``family_uid`` (the same), ``pdgid``, ``energy_GeV`` (total energy),
    ``start_m``, ``start_ns``, ``creator``.

    Returns
    -------
    dict
        One value per daughter in each column, with starting points of shape
        ``(N, 3)`` in metres and starting times in ns.

    Example
    -------
    >>> floats = ["mass_GeV", "e_kin_GeV", "x_m", "y_m", "z_m", "t_ns"]
    >>> dtype = [(name, float) for name in floats]
    >>> dtype += [("uid", int), ("parent_uid", int), ("pdgid", int), ("creator", "U8")]
    >>> particles = np.zeros(1, dtype=dtype)
    >>> particles["uid"], particles["parent_uid"] = 2, 1
    >>> family_roots(particles, 1)["family_uid"].tolist()
    [2]
    """
    p = np.asarray(particles)
    rows = p[np.asarray(p["parent_uid"], np.int64) == int(primary_uid)]
    creator = np.array([c.decode() if isinstance(c, bytes) else str(c) for c in rows["creator"]])
    return dict(uid=np.asarray(rows["uid"], np.int64).copy(),
                family_uid=np.asarray(rows["uid"], np.int64).copy(),
                pdgid=np.asarray(rows["pdgid"], np.int64).copy(),
                energy_GeV=np.asarray(rows["e_kin_GeV"], float) + np.asarray(rows["mass_GeV"], float),
                start_m=np.column_stack((rows["x_m"], rows["y_m"], rows["z_m"])).astype(float),
                start_ns=np.asarray(rows["t_ns"], float).copy(), creator=creator)


def stream_families(particles: np.ndarray, element_uid: ArrayLike, primary_uid: int,
                    soft_family_GeV: float = DEFAULT_SOFT_FAMILY_GEV) -> np.ndarray:
    """The family of every stored step as the sink of lighthit-g4 gives it:
    -1 for the muon ``primary_uid``, :data:`SOFT_FAMILY` below a soft root,
    the root's uid below the others, 0 for particles not from the muon
    (the reference of the sink on stored steps). One family primary, run
    without ``decay_components`` (the sink gives moved decay products 0).

    Returns
    -------
    ndarray
        One integer family tag per step in ``element_uid``.

    Example
    -------
    >>> fields = ["uid", "parent_uid", "pdgid", "mass_GeV", "e_kin_GeV", "x_m", "y_m", "z_m", "t_ns"]
    >>> particles = np.zeros(1, dtype=[(name, int) for name in fields] + [("creator", "U8")])
    >>> particles["uid"] = 1
    >>> stream_families(particles, [1], 1).tolist()
    [-1]
    """
    ancestry = particle_ancestry(particles, element_uid, primary_uid)
    family = np.where(ancestry["element_family"] < 0, 0, ancestry["element_family"]).astype(np.int64)
    family[np.isin(family, _soft_roots(ancestry, soft_family_GeV))] = SOFT_FAMILY
    family[np.asarray(element_uid, np.int64) == int(primary_uid)] = -1
    return family


def particle_ancestry(particles: np.ndarray, element_uid: ArrayLike, primary_uid: int) -> dict:
    """The muon route's ancestry of stored steps from a full particle table.

    Every step's family is the daughter of ``primary_uid`` its particle
    descends from (``primary_uid`` for the muon's own steps, -1 for a particle
    that does not descend from it). ``particles`` must list every particle
    (lighthit-g4 ``particles="all"``).

    Returns
    -------
    dict
        The columns of :func:`family_roots` and one ``element_family`` entry
        for every element of ``element_uid``.

    Example
    -------
    >>> fields = ["uid", "parent_uid", "pdgid", "mass_GeV", "e_kin_GeV", "x_m", "y_m", "z_m", "t_ns"]
    >>> particles = np.zeros(2, dtype=[(name, int) for name in fields] + [("creator", "U8")])
    >>> particles["uid"], particles["parent_uid"] = [1, 2], [0, 1]
    >>> particle_ancestry(particles, [2, 1], 1)["element_family"].tolist()
    [2, 1]
    """
    p = np.asarray(particles)
    uid = np.asarray(p["uid"], np.int64)
    parent = np.asarray(p["parent_uid"], np.int64)
    order = np.argsort(uid)
    uid, parent = uid[order], parent[order]
    primary = int(primary_uid)
    root = uid.copy()
    family = np.where(uid == primary, primary, -1)
    open_ = (uid != primary) & (parent != 0)
    while np.any(open_):
        up = parent[np.searchsorted(uid, root[open_])]
        at = np.flatnonzero(open_)
        done = up == primary
        family[at[done]] = root[at[done]]
        position = np.searchsorted(uid, up)
        known = (position < len(uid)) & (uid[np.minimum(position, len(uid) - 1)] == up) & (up != 0)
        root[at] = np.where(done | ~known, root[at], up)
        open_[at[done | ~known]] = False
    element_uid = np.asarray(element_uid, np.int64)
    where = np.searchsorted(uid, element_uid)
    if np.any(where >= len(uid)) or np.any(uid[np.minimum(where, len(uid) - 1)] != element_uid):
        raise ValueError("a step's particle is missing from the particle table")
    return dict(family_roots(particles, primary_uid), element_family=family[where])
