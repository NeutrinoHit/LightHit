"""Showers whose steps are not kept: order 0 and the emission cells filled step by step.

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

Clock. ``P_j = min_v (t_v + |y_j - x_v| n_g/c)`` over the primary vertices
``(x_v, t_v)``, ``n_g`` the smallest group index of the kernel's wavelength
nodes. Light moves no faster than ``c``, so ``P_j - E_j <= |y_j - x| (n_g - 1)/c``
and ``margin`` covers it. The origin of a streamed event is
``O_j = P_j - k_j w`` with ``k_j = ceil((P_j - E_j)/w)`` (``w`` the bin width,
``k_j >= 0``): a lower bound of the earliest arrival within one bin of ``E_j``,
on which the order-0 bins are exact (shifts by whole bins). The steps' own
route on the clock ``O`` gives the same order 0.

Steps and light. As :meth:`lighthit.sources.G4Shower.from_hdf5`: a step joins
two consecutive vertices of one particle, ``beta`` is the mean of their betas,
``c0 = 2 pi alpha 1e9 * true path``, ``c2 = -c0/beta^2``; steps with zero chord or
true path, or ``beta * reference_phase_index <= 1``, are dropped. ``E`` uses
these steps; order 0 and the cells use those with ``beta * n_max > 1`` (``n_max``
the largest phase index of the kernel's wavelength nodes), as the shower route.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .direct_ring import RingConfig, ring_tables, ring_unavailable
from .emission_cells import CellFrame, CellSums, EmissionCells, SUM_COLUMNS, merge_sums
from .g4_source import FINE_STRUCTURE

C_M_PER_NS = 0.299792458
__all__ = ["StreamPlan", "StreamedShower", "stream_elements", "streamed_showers", "streamed_clock"]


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
    def of(cls, kernel, vertices_m, *, times_ns=0.0, axis=None, components=1, ring=None, cells=None,
           reference_phase_index=1.35, early_margin_ns=0.0):
        """Plan for ``kernel`` and primaries starting at ``vertices_m`` (one or more points).

        ``axis`` (default +z) and the first vertex give the cell frame, the
        earliest vertex time its delay origin. ``early_margin_ns`` adds bins
        before the window, room for an earlier common clock of other sources.
        """
        ring = ring or RingConfig()
        cells = cells or EmissionCells()
        reason = ring_unavailable(kernel)
        if reason is not None:
            raise ValueError(f"streamed showers need the direct ring: {reason}")
        if int(components) < 1 or not np.isfinite(early_margin_ns) or early_margin_ns < 0:
            raise ValueError("at least one component and a nonnegative early margin required")
        vertices = np.atleast_2d(np.asarray(vertices_m, float))
        times = np.broadcast_to(np.asarray(times_ns, float), (len(vertices),)).copy()
        if vertices.shape[1] != 3 or not np.isfinite(vertices).all() or not np.isfinite(times).all():
            raise ValueError("vertices_m must be finite points and times_ns finite")
        axis = np.array([0.0, 0.0, 1.0]) if axis is None else np.asarray(axis, float)
        frame = CellFrame(tuple(vertices[0]), tuple(axis), float(times.min()))
        t = ring_tables(kernel, ring)
        sample = kernel.medium.sample(np.asarray(kernel.wavelength.wavelength_nm, float))
        group = float(np.min(sample["group_index"]))
        max_phase = float(np.max(sample["phase_index"]))
        positions = np.ascontiguousarray(t.pos)
        distance = np.linalg.norm(positions[:, None, :] - vertices[None, :, :], axis=2)
        provisional = np.min(times[None, :] + distance * group / C_M_PER_NS, axis=1)
        edges = np.asarray(kernel.config.relative_time_edges_ns, float)
        width = float(edges[1] - edges[0])
        reach = float(np.max(np.min(distance, axis=1))) * max(group - 1.0, 0.0) / C_M_PER_NS
        margin = int(np.ceil((reach + float(early_margin_ns)) / width)) + 1
        end_x, end_w = np.polynomial.legendre.leggauss(int(ring.end_nodes))
        inner_x, inner_w = np.polynomial.legendre.leggauss(int(ring.inner_nodes))
        centre, ax, u, v = frame.vectors()
        level = cells.levels[0]
        c = np.ascontiguousarray
        arrays = dict(
            components=int(components), reference_phase_index=float(reference_phase_index),
            max_phase=max_phase, light_per_m=float(2 * np.pi * FINE_STRUCTURE * 1e9),
            flight_ns_per_m=group / C_M_PER_NS,
            pos=c(t.pos), ori=c(t.ori), area=c(t.area), R=float(t.R), n=c(t.n), ng=c(t.ng),
            mu=c(t.mu), eg=c(t.eg), lam0=float(t.lam0), dlam=float(t.dlam), knots=c(t.knots),
            acc=c(t.acc), n_max=float(t.n_max), n_min=float(t.n_min), spec_max=float(t.spec_max),
            mu_min=float(t.mu_min), origins=c(provisional), edge0=float(edges[0]) - margin * width,
            bin_w=width, n_bins=int(len(edges) - 1 + margin), end_x=c(end_x), end_w=c(end_w),
            inner_x=c(inner_x), inner_w=c(inner_w), piece_m=float(ring.piece_m),
            pair_tol=float(ring.pair_tolerance_pe), chunks=int(ring.chunks),
            s_cx=c(t.s_cx), s_cy=c(t.s_cy), s_dev=c(t.s_dev), s_start=c(t.s_start),
            s_count=c(t.s_count), om_order=c(t.om_order), om_z=c(t.om_z),
            frame_centre=c(centre), frame_axis=c(ax), frame_u=c(u), frame_v=c(v),
            delay_origin=float(frame.delay_origin_ns),
            cell_size=c([level.axial_m, level.transverse_m, np.radians(level.angle_deg),
                         level.inverse_beta, level.delay_ns]))
        signature = (len(positions), tuple(np.round(edges, 9)), id(kernel.detector), id(kernel.medium))
        return cls(arrays, frame, cells, ring, int(components), float(reference_phase_index),
                   edges.copy(), margin, signature)

    def empty_result(self):
        """A sink result with nothing in it (the shapes of :func:`stream_elements`)."""
        a, k = self.arrays, self.components
        n, bins = len(a["pos"]), a["n_bins"]
        return dict(charge=np.zeros((k, n)), bins=np.zeros((k, n, bins)), skipped=np.zeros((k, n)),
                    earliest_ns=np.full((k, n), np.inf), pairs=np.zeros(k, np.int64),
                    tested=np.zeros(k, np.int64), steps=np.zeros(k, np.int64),
                    ring_steps=np.zeros(k, np.int64), light=np.zeros(k), ring_light=np.zeros(k),
                    cell_key=[np.zeros((0, 7), np.int64)] * k,
                    cell_sums=[np.zeros((0, len(SUM_COLUMNS)))] * k)


def stream_elements(plan: StreamPlan, elements, component=None):
    """The light sink on stored steps: the result dictionary of lighthit-g4's sink.

    ``elements`` are steps as :meth:`lighthit.sources.G4Shower.from_hdf5` gives
    them (its threshold already applied); ``component`` the component of every
    step (default 0).
    """
    from ._direct_ring_numba import order0
    from ._shower_basis import earliest_element_arrival
    from .emission_cells import cell_sums

    a = plan.arrays
    out = plan.empty_result()
    component = (np.zeros(len(elements.length_m), np.int64) if component is None
                 else np.asarray(component, np.int64))
    if component.shape != (len(elements.length_m),) or np.any(component < 0) \
            or np.any(component >= plan.components):
        raise ValueError("one component in [0, components) per step required")
    for k in range(plan.components):
        mask = component == k
        if not np.any(mask):
            continue
        part = elements if np.all(mask) else elements.subset(mask)
        out["steps"][k] = len(part.length_m)
        out["light"][k] = float(part.coefficient0.sum())
        out["earliest_ns"][k] = earliest_element_arrival(
            a["pos"], np.ascontiguousarray(part.start_m), np.ascontiguousarray(part.direction),
            np.ascontiguousarray(part.length_m), np.ascontiguousarray(part.start_ns),
            a["flight_ns_per_m"] * C_M_PER_NS)
        valid = part.beta * a["max_phase"] > 1
        if not np.any(valid):
            continue
        part = part if np.all(valid) else part.subset(valid)
        out["ring_steps"][k] = len(part.length_m)
        out["ring_light"][k] = float(part.coefficient0.sum())
        q, b, s, pairs, tested = order0(
            np.ascontiguousarray(part.start_m), np.ascontiguousarray(part.direction),
            np.ascontiguousarray(part.length_m), np.ascontiguousarray(part.coefficient0),
            np.ascontiguousarray(part.coefficient2), np.ascontiguousarray(part.beta),
            np.ascontiguousarray(part.start_ns), np.ascontiguousarray(part.end_ns),
            a["pos"], a["ori"], a["area"], a["R"], a["n"], a["ng"], a["mu"], a["eg"], a["lam0"],
            a["dlam"], a["knots"], a["acc"], a["n_max"], a["n_min"], a["spec_max"], a["mu_min"],
            a["origins"], a["edge0"], a["bin_w"], a["n_bins"], a["end_x"], a["end_w"],
            a["inner_x"], a["inner_w"], a["piece_m"], a["pair_tol"], a["s_cx"], a["s_cy"],
            a["s_dev"], a["s_start"], a["s_count"], a["om_order"], a["om_z"], a["chunks"])
        out["charge"][k], out["bins"][k], out["skipped"][k] = q, b, s
        out["pairs"][k], out["tested"][k] = pairs, tested
        sums = cell_sums(part, plan.frame, plan.cells.levels[0])
        out["cell_key"][k], out["cell_sums"][k] = sums.key, sums.sums
    return out


def streamed_clock(plan: StreamPlan, earliest_ns):
    """Origin ``O = P - k w`` (module docstring) and the shift ``k`` of every OM."""
    a = plan.arrays
    provisional, width = np.asarray(a["origins"]), float(a["bin_w"])
    earliest = np.asarray(earliest_ns, float)
    gap = np.where(np.isfinite(earliest), provisional - earliest, 0.0)
    shift = np.maximum(0, np.ceil(gap / width - 1e-12)).astype(np.int64)
    if np.any(shift > plan.margin_bins):
        raise ValueError("a step arrived earlier than the plan's margin allows")
    return provisional - shift * width, shift


@dataclass(frozen=True)
class StreamedShower:
    """One shower component of a streamed event: cells, direct light and its clock.

    ``elements`` are the emission cells (spectral cones) for orders 1 and
    >=2; the direct light is kept on the provisional clock and read on any
    origin ``P - k w`` (:meth:`direct`).
    """
    elements: object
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

    def __len__(self):
        return len(self.elements.length_m)

    def shifts(self, origins):
        """Whole-bin shifts ``k`` of ``origins = P - k w`` (checked)."""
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

    def direct(self, origins):
        """Order-0 charge and bins on ``origins``."""
        shift = self.shifts(origins)
        start = self.margin_bins - shift
        index = start[:, None] + np.arange(self.n_bins)[None, :]
        bins = np.take_along_axis(self.direct_bins_provisional, index, axis=1)
        return self.direct_charge.copy(), bins

    def restricted(self, receivers):
        """The same shower on the OMs ``receivers`` only."""
        receivers = np.asarray(receivers, np.int64)
        return replace(self, direct_charge=self.direct_charge[receivers],
                       direct_bins_provisional=self.direct_bins_provisional[receivers],
                       provisional_origin_ns=self.provisional_origin_ns[receivers],
                       time_origin_ns=self.time_origin_ns[receivers], receivers=receivers)


def streamed_showers(plan: StreamPlan, result, *, labels=None):
    """One :class:`StreamedShower` per component of a sink result (one event clock)."""
    a = plan.arrays
    earliest = np.min(np.asarray(result["earliest_ns"], float), axis=0)
    origins, shift = streamed_clock(plan, earliest)
    showers = []
    for k in range(plan.components):
        sums = CellSums(result["cell_key"][k], result["cell_sums"][k], plan.frame, plan.cells.levels[0])
        if not len(sums):
            showers.append(None)
            continue
        elements, cell_info = merge_sums(sums, plan.cells, reference_phase_index=plan.reference_phase_index,
                                         provenance={"streamed": True, "component": k})
        info = dict(cell_info, steps=int(result["steps"][k]), ring_steps=int(result["ring_steps"][k]),
                    pairs=int(result["pairs"][k]), om_tests=int(result["tested"][k]),
                    skipped_bound_max_pe=float(np.max(result["skipped"][k], initial=0.0)),
                    skipped_bound_sum_pe=float(np.sum(result["skipped"][k])),
                    clock_shift_bins_max=int(shift.max(initial=0)),
                    label=None if labels is None else labels[k])
        showers.append(StreamedShower(
            elements, np.asarray(result["charge"][k], float).copy(),
            np.asarray(result["bins"][k], float), np.asarray(a["origins"], float).copy(),
            float(a["bin_w"]), int(plan.margin_bins), int(len(plan.relative_edges_ns) - 1),
            origins.copy(), float(result["light"][k]), info))
    return showers
