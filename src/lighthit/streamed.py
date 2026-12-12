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
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .constants import C_VACUUM_M_PER_NS, FINE_STRUCTURE
from .direct_ring import (Clock, RingConfig, Steps, Tables, order0, ring_numerics, ring_tables, ring_unavailable,
                          step_spread_angles)
from .emission_cells import CellFrame, CellSums, EmissionCells, SUM_COLUMNS, cell_sums, merge_sums
from .g4_source import STEP_SPREAD
from .sources import SpectralLightElements

__all__ = ["StreamPlan", "StreamedShower", "StreamedMuon", "stream_elements", "streamed_showers",
           "streamed_sources", "streamed_clock", "particle_ancestry", "family_roots", "stream_families",
           "KEPT_COLUMNS", "SOFT_FAMILY", "muon_cells"]

#: Family of the soft electromagnetic daughters of a muon (lighthit-g4 ``SOFT_FAMILY``).
SOFT_FAMILY = 1 << 62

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
    def of(cls, kernel, vertices_m, *, times_ns=0.0, axis=None, components=1, ring=None, cells=None,
           reference_phase_index=1.35, early_margin_ns=0.0, soft_family_GeV=0.1):
        """Plan for ``kernel`` and primaries starting at ``vertices_m`` (one or more points).

        ``axis`` (default +z) and the first vertex give the cell frame, the
        earliest vertex time its delay origin. ``early_margin_ns`` adds bins
        before the window, room for an earlier common clock of other sources.
        ``soft_family_GeV``: muon daughters (e+-, gamma) below it share
        :data:`SOFT_FAMILY` (0: every daughter its own family).
        """
        ring = ring or RingConfig()
        cells = cells or EmissionCells()
        reason = ring_unavailable(kernel)
        if reason is not None:
            raise ValueError(f"streamed showers need the direct ring: {reason}")
        if not np.isfinite(soft_family_GeV) or soft_family_GeV < 0:
            raise ValueError("soft_family_GeV must be finite and nonnegative")
        if int(components) < 1 or not np.isfinite(early_margin_ns) or early_margin_ns < 0:
            raise ValueError("at least one component and a nonnegative early margin required")
        vertices = np.atleast_2d(np.asarray(vertices_m, float))
        times = np.broadcast_to(np.asarray(times_ns, float), (len(vertices),)).copy()
        if vertices.shape[1] != 3 or not np.isfinite(vertices).all() or not np.isfinite(times).all():
            raise ValueError("vertices_m must be finite points and times_ns finite")
        axis = np.array([0.0, 0.0, 1.0]) if axis is None else np.asarray(axis, float)
        frame = CellFrame(tuple(vertices[0]), tuple(axis), float(times.min()))
        tables = ring_tables(kernel, ring)
        sample = kernel.medium.sample(np.asarray(kernel.wavelength.wavelength_nm, float))
        group = float(np.min(sample["group_index"]))
        max_phase = float(np.max(sample["phase_index"]))
        positions = np.ascontiguousarray(tables.position_m)
        distance = np.linalg.norm(positions[:, None, :] - vertices[None, :, :], axis=2)
        provisional = np.min(times[None, :] + distance * group / C_VACUUM_M_PER_NS, axis=1)
        edges = np.asarray(kernel.config.relative_time_edges_ns, float)
        width = float(edges[1] - edges[0])
        reach = float(np.max(np.min(distance, axis=1))) * max(group - 1.0, 0.0) / C_VACUUM_M_PER_NS
        margin = int(np.ceil((reach + float(early_margin_ns)) / width)) + 1
        num = ring_numerics(ring)
        vectors = frame.vectors()
        centre, ax, u, v = vectors.centre_m, vectors.axis, vectors.u, vectors.v
        level = cells.levels[0]
        c = np.ascontiguousarray
        arrays = dict(
            components=int(components), reference_phase_index=float(reference_phase_index),
            soft_family_GeV=float(soft_family_GeV),
            max_phase=max_phase, light_per_m=float(2 * np.pi * FINE_STRUCTURE * 1e9),
            flight_ns_per_m=group / C_VACUUM_M_PER_NS,
            origins=c(provisional), edge0=float(edges[0]) - margin * width,
            bin_w=width, n_bins=int(len(edges) - 1 + margin),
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
            frame_centre=c(centre), frame_axis=c(ax), frame_u=c(u), frame_v=c(v),
            delay_origin=float(frame.delay_origin_ns),
            cell_size=c([level.axial_m, level.transverse_m, np.radians(level.angle_deg),
                         level.inverse_beta, level.delay_ns]))
        for name, key in PLAN_KEYS.items():
            value = getattr(tables, name)
            arrays[key] = c(value) if isinstance(value, np.ndarray) else float(value)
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
                    cell_key=[np.zeros((0, 8), np.int64)] * k,
                    cell_sums=[np.zeros((0, len(SUM_COLUMNS)))] * k,
                    kept_steps=[np.zeros((0, len(KEPT_COLUMNS)))] * k)


def stream_elements(plan: StreamPlan, elements, component=None, family=None):
    """The light sink on stored steps: the result dictionary of lighthit-g4's sink.

    ``elements`` are steps as :meth:`lighthit.sources.G4Shower.from_hdf5` gives
    them (its threshold already applied); ``component`` the component of every
    step (default 0); ``family`` its family (default 0; -1: kept as a step).
    """
    from .basis_response import earliest_element_arrival
    from .emission_cells import cell_sums

    a = plan.arrays
    tables = Tables(**{name: a[key] for name, key in PLAN_KEYS.items()})
    clock = Clock(origin_ns=a["origins"], first_edge_ns=a["edge0"], bin_width_ns=a["bin_w"], bins=a["n_bins"])
    numerics = ring_numerics(plan.ring)
    out = plan.empty_result()
    component = (np.zeros(len(elements.length_m), np.int64) if component is None
                 else np.asarray(component, np.int64))
    if component.shape != (len(elements.length_m),) or np.any(component < 0) \
            or np.any(component >= plan.components):
        raise ValueError("one component in [0, components) per step required")
    family = (np.zeros(len(elements.length_m), np.int64) if family is None
              else np.asarray(family, np.int64))
    if family.shape != component.shape:
        raise ValueError("one family per step required")
    out["cell_key"], out["cell_sums"], out["kept_steps"] = (list(out["cell_key"]),
                                                            list(out["cell_sums"]),
                                                            list(out["kept_steps"]))
    for k in range(plan.components):
        mask = component == k
        if not np.any(mask):
            continue
        part = elements if np.all(mask) else elements.subset(mask)
        part_family = family[mask]
        kept = part_family < 0
        if np.any(kept):
            e = part.subset(kept)
            out["kept_steps"][k] = np.column_stack((e.start_m, e.direction, e.length_m,
                                                    e.coefficient0, e.coefficient2, e.beta,
                                                    e.start_ns, e.end_ns))
        out["steps"][k] = len(part.length_m)
        out["light"][k] = float(part.coefficient0.sum())
        out["earliest_ns"][k] = earliest_element_arrival(
            a["pos"], np.ascontiguousarray(part.start_m), np.ascontiguousarray(part.direction),
            np.ascontiguousarray(part.length_m), np.ascontiguousarray(part.start_ns),
            a["flight_ns_per_m"] * C_VACUUM_M_PER_NS)
        valid = part.beta * a["max_phase"] > 1
        if not np.any(valid):
            continue
        part_family = part_family[valid]
        part = part if np.all(valid) else part.subset(valid)
        out["ring_steps"][k] = len(part.length_m)
        out["ring_light"][k] = float(part.coefficient0.sum())
        spread = step_spread_angles(part)
        c = np.ascontiguousarray
        steps = Steps(start_m=c(part.start_m), direction=c(part.direction), length_m=c(part.length_m),
                      c0=c(part.coefficient0), c2=c(part.coefficient2), beta=c(part.beta),
                      start_ns=c(part.start_ns), end_ns=c(part.end_ns), sigma_rad=spread.sigma_rad,
                      kappa=spread.kappa)
        ring = order0(steps=steps, tables=tables, clock=clock, numerics=numerics)
        out["charge"][k], out["bins"][k], out["skipped"][k] = ring.charge_pe, ring.bins_pe, ring.skipped_bound_pe
        out["pairs"][k], out["tested"][k] = ring.pairs, ring.om_tests
        celled = part_family >= 0
        if np.any(celled):
            sums = cell_sums(part if np.all(celled) else part.subset(celled), plan.frame,
                             plan.cells.levels[0], part_family[celled])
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

    def direct(self, origins, edges_ns=None):
        """Order-0 charge and bins on ``origins``; ``edges_ns``, the relative
        time edges of the kernel that reads them, must be those of the plan."""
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

    def restricted(self, receivers):
        """The same shower on the OMs ``receivers`` only."""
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


def streamed_showers(plan: StreamPlan, result, *, labels=None):
    """One :class:`StreamedShower` per component of a sink result (one event clock)."""
    return streamed_sources(plan, result, labels=labels)


def streamed_sources(plan: StreamPlan, result, *, labels=None, muons=None):
    """One source per component of a sink result, all on one event clock.

    ``muons`` maps a component to ``(particles, primary_uid)``: the particle
    table of the event (lighthit-g4, at least the primary and its daughters)
    and the uid of the muon whose families the sink kept; that component
    becomes a :class:`StreamedMuon`, every other a :class:`StreamedShower`
    (None for a component without light).
    """
    a = plan.arrays
    muons = dict(muons or {})
    earliest = np.min(np.asarray(result["earliest_ns"], float), axis=0)
    origins, shift = streamed_clock(plan, earliest)
    showers = []
    for k in range(plan.components):
        sums = CellSums(result["cell_key"][k], result["cell_sums"][k], plan.frame, plan.cells.levels[0])
        kept = np.asarray(result.get("kept_steps", [np.zeros((0, 12))] * plan.components)[k], float)
        if k in muons and not len(kept):
            raise ValueError(f"component {k}: the sink kept no muon steps (run with families)")
        if not len(sums) and not len(kept):
            showers.append(None)
            continue
        if len(sums):
            elements, cell_info = merge_sums(sums, plan.cells,
                                             reference_phase_index=plan.reference_phase_index,
                                             provenance={"streamed": True, "component": k})
        else:
            elements, cell_info = None, dict(finest_cells=0, cells=0, elements=0)
        muon = None
        if k in muons:
            particles, primary_uid = muons[k]
            m = len(kept)
            own = SpectralLightElements(
                kept[:, 0:3], kept[:, 3:6], kept[:, 6], kept[:, 7], kept[:, 8], kept[:, 9],
                kept[:, 10], kept[:, 11], np.arange(m, dtype=np.int64),
                np.full(m, int(primary_uid), np.int64), plan.reference_phase_index,
                {"streamed": True, "component": k, "kept_steps": m}, "spectral")
            elements = own if elements is None else SpectralLightElements.joined(own, elements)
            try:
                ancestry = _cell_ancestry(family_roots(particles, primary_uid), elements, m,
                                          kept[0, 0:3], kept[0, 10], primary_uid)
            except ValueError as error:
                raise ValueError(f"component {k}: {error} of uid {primary_uid} "
                                 f"in the particle table") from None
            muon = ancestry, int(primary_uid)
            cell_info = dict(cell_info, kept_steps=m)
        elif len(kept):
            raise ValueError(f"component {k} kept steps but is not a muon of ``muons``")
        info = dict(cell_info, steps=int(result["steps"][k]), ring_steps=int(result["ring_steps"][k]),
                    pairs=int(result["pairs"][k]), om_tests=int(result["tested"][k]),
                    skipped_bound_max_pe=float(np.max(result["skipped"][k], initial=0.0)),
                    skipped_bound_sum_pe=float(np.sum(result["skipped"][k])),
                    clock_shift_bins_max=int(shift.max(initial=0)),
                    first_edge_ns=float(plan.relative_edges_ns[0]),
                    label=None if labels is None else labels[k])
        fields = (elements, np.asarray(result["charge"][k], float).copy(),
                  np.asarray(result["bins"][k], float), np.asarray(a["origins"], float).copy(),
                  float(a["bin_w"]), int(plan.margin_bins), int(len(plan.relative_edges_ns) - 1),
                  origins.copy(), float(result["light"][k]), info)
        showers.append(StreamedShower(*fields) if muon is None
                       else StreamedMuon(*fields, ancestry=muon[0], primary_uid=muon[1]))
    return showers


def _cell_ancestry(roots, elements, kept, start_m, start_ns, primary_uid):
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


def muon_cells(steps, ancestry, primary_uid, *, max_phase, cells=None, soft_family_GeV=0.1,
               reference_phase_index=None):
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
    """
    cells = cells or EmissionCells()
    family = np.asarray(ancestry["element_family"], np.int64)
    if family.shape != (len(steps),):
        raise ValueError("one family per step required")
    own = family == int(primary_uid)
    if not np.any(own) or np.any(family < 0):
        return None
    pdg = np.abs(np.asarray(ancestry["pdgid"], np.int64))
    excluded = np.array(["nucl" in str(c).lower() or str(c) == "Decay" for c in ancestry["creator"]], bool)
    soft_roots = np.asarray(ancestry["uid"], np.int64)[((pdg == 11) | (pdg == 22)) & ~excluded
                                                       & (np.asarray(ancestry["energy_GeV"], float)
                                                          < soft_family_GeV)]
    family = np.where(np.isin(family, soft_roots), SOFT_FAMILY, family)
    first = int(np.flatnonzero(own)[0])
    frame = CellFrame(tuple(steps.start_m[first]), tuple(steps.direction[first]),
                      float(steps.start_ns[first]))
    phase = float(steps.reference_phase_index if reference_phase_index is None else reference_phase_index)
    kept = steps.subset(own)
    celled = ~own & (steps.beta * float(max_phase) > 1)
    if not np.any(celled):
        return None
    sums = cell_sums(steps.subset(celled), frame, cells.levels[0], family[celled])
    merged, info = merge_sums(sums, cells, reference_phase_index=phase,
                              provenance={"cells_of_stored_steps": True})
    kept = replace(kept, uid=np.full(len(kept), int(primary_uid), np.int64))
    elements = SpectralLightElements.joined(kept, merged)
    roots = {k: np.asarray(v) for k, v in ancestry.items() if k != "element_family"}
    table = _cell_ancestry(roots, elements, len(kept), steps.start_m[first], steps.start_ns[first],
                           primary_uid)
    info = dict(info, kept_steps=int(len(kept)), steps=int(len(steps)), celled_steps=int(celled.sum()))
    return elements, table, info


def family_roots(particles, primary_uid):
    """The family roots of the muon route: the daughters of ``primary_uid``.

    ``particles`` is a particle table of lighthit-g4 (``uid``, ``parent_uid``,
    ``pdgid``, ``mass_GeV``, ``creator``, ``x_m``, ``y_m``, ``z_m``, ``t_ns``,
    ``e_kin_GeV``). Columns of the muon route's ancestry: ``uid``,
    ``family_uid`` (the same), ``pdgid``, ``energy_GeV`` (total energy),
    ``start_m``, ``start_ns``, ``creator``.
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


def stream_families(particles, element_uid, primary_uid, soft_family_GeV=0.1):
    """The family of every stored step as the sink of lighthit-g4 gives it:
    -1 for the muon ``primary_uid``, :data:`SOFT_FAMILY` below a soft root,
    the root's uid below the others, 0 for particles not from the muon
    (the reference of the sink on stored steps). One family primary, run
    without ``decay_components`` (the sink gives moved decay products 0)."""
    a = particle_ancestry(particles, element_uid, primary_uid)
    family = np.where(a["element_family"] < 0, 0, a["element_family"]).astype(np.int64)
    pdg = np.abs(a["pdgid"])
    excluded = np.array(["nucl" in c.lower() or c == "Decay" for c in a["creator"]], bool)
    soft = a["uid"][((pdg == 11) | (pdg == 22)) & ~excluded & (a["energy_GeV"] < soft_family_GeV)]
    family[np.isin(family, soft)] = SOFT_FAMILY
    family[np.asarray(element_uid, np.int64) == int(primary_uid)] = -1
    return family


def particle_ancestry(particles, element_uid, primary_uid):
    """The muon route's ancestry of stored steps from a full particle table.

    Every step's family is the daughter of ``primary_uid`` its particle
    descends from (``primary_uid`` for the muon's own steps, -1 for a particle
    that does not descend from it). ``particles`` must list every particle
    (lighthit-g4 ``particles="all"``).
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
