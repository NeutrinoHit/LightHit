r"""Streamed sources: order 0 and emission cells filled step by step.

Why
---
A step generator (lighthit-g4) can pass every charged step once through a
*light sink* instead of storing it. The sink keeps per source component and
per OM

* the direct light (order 0) of :mod:`lighthit.direct_ring`, charge and bins,
  on a provisional clock ``P`` with ``margin`` extra bins before the window;
* the earliest-arrival bound ``E`` of :func:`lighthit.basis_response.earliest_element_arrival`
  (the bound of :func:`lighthit.event.common_time_origins`);
* the sums of the finest-level emission cells (:class:`lighthit.emission_cells.CellSums`)
  in a frame fixed before the event (vertex, direction, time of the primaries);

and nothing per step. :class:`StreamPlan` holds everything the sink needs
(the ring tables of the kernel, the frame, the clock); :func:`stream_elements`
is the same sink on stored steps (the reference of lighthit-g4's C++ sink).
:func:`streamed_sources` turns a sink result into one :class:`StreamedShower`
(or :class:`StreamedMuon`) per component, which
:class:`lighthit.shower.ShowerTransport` and
:class:`lighthit.event.EventTransport` take in place of steps;
:func:`streamed_showers` is the same call for events without muons.

Notation
--------
================  =======================  ====  =====================================
symbol            code                     unit  meaning
================  =======================  ====  =====================================
:math:`y_j`       position_m               m     centre of OM ``j``
:math:`x_v`       vertices_m               m     primary vertex ``v``
:math:`t_v`       times_ns                 ns    emission time of primary ``v``
:math:`n_g`       min_group_index          1     smallest group index of the kernel's
                                                 wavelength nodes
:math:`n_{max}`   max_phase_index          1     largest phase index of those nodes
:math:`c`         C_VACUUM_M_PER_NS        m/ns  speed of light in vacuum
:math:`P_j`       provisional_origin_ns    ns    provisional clock of OM ``j``
:math:`E_j`       earliest_ns              ns    earliest arrival at OM ``j``
:math:`O_j`       time_origin_ns           ns    event clock of OM ``j``
:math:`w`         bin_width_ns             ns    width of one time bin
:math:`k_j`       shift_bins               bins  shift of ``O_j`` from ``P_j``
:math:`m`         margin_bins              bins  extra bins before the window
================  =======================  ====  =====================================

Method
------
1. Fix the provisional clock and the cell frame from the primary vertices:

   .. math:: P_j = \min_v \left(t_v + |y_j - x_v|\, n_g / c\right).

2. Track the earliest arrival :math:`E_j` and retain the steps of each
   primary muon.
3. Accumulate order 0 and the finest-level emission-cell sums by component
   and family.
4. Read all components on one event clock, moving by whole bins:

   .. math:: O_j = P_j - k_j w, \qquad k_j = \max\left(0, \lceil (P_j - E_j)/w \rceil\right).

5. Merge the cell sums into shower elements or muon family elements.
   Hand those elements, their common clock and their direct bins to the
   shower or muon route, respectively.

Clock. Light moves no faster than ``c``, so for the vertex ``v*`` that
minimises :math:`t_v + |y_j - x_v|/c`

.. math::

    E_j \ge t_{v^*} + |y_j - x_{v^*}|/c, \qquad
    P_j \le t_{v^*} + |y_j - x_{v^*}|\, n_g/c
    \;\Rightarrow\;
    P_j - E_j \le |y_j - x_{v^*}|\,(n_g - 1)/c .

The code takes the distance of ``v*`` itself; for one vertex time, or
equal vertex times, ``v*`` is the nearest vertex, and for different times
a later vertex can be nearer than ``v*`` (``_provisional_clock``). The
margin is

.. math:: m = \left\lceil \frac{\max_j |y_j - x_{v^*}|\,(n_g - 1)/c + \text{early margin}}{w} \right\rceil + 1,

the last bin absorbing the rounding tolerance of ``ceil`` in
:func:`streamed_clock`. The origin of a streamed event is
:math:`O_j = P_j - k_j w`: a lower bound of the earliest arrival within one
bin of :math:`E_j`, on which the order-0 bins are exact (shifts by whole
bins). The steps' own route on the clock :math:`O` gives the same order 0.

Steps and light. As :meth:`lighthit.sources.G4Shower.from_hdf5`: a step joins
two consecutive vertices of one particle and its light is the Frank-Tamm
integral along it (:func:`lighthit.g4_source.step_light`: ``c0 = 2 pi alpha 1e9 *
radiating path``, ``c2 = -c0 <1/beta^2>``, ``beta = <1/beta^2>^(-1/2)``); steps with
zero chord or true path, or whose start is below the threshold, are dropped. ``E`` uses
these steps; order 0 and the cells use those with ``beta * n_max > 1`` (``n_max``
the largest phase index of the kernel's wavelength nodes), as the shower route.

Muons (:class:`StreamedMuon`, :func:`streamed_sources`). Every step carries a
family (lighthit-g4 ``families``):

* 0: a step of a shower;
* -1: a step of the muon itself; the sink keeps it as it is (``kept_steps``,
  the primary of the muon route);
* the uid of the daughter of the muon the step descends from;
* :data:`SOFT_FAMILY`: the same, when that daughter is an electron, positron
  or gamma, not from a nuclear process or a decay, with total energy below
  ``StreamPlan.of(soft_family_GeV=0.1)``.

The soft halo is grouped along the muon by the muon route in any case (its
``shower_energy_GeV``), so it shares one family and its cells merge. The
family is the last column of the cell key, so the cells of a muon never mix
families, and the muon route partitions them with its family table
(:func:`particle_ancestry`, roots from the particle table) as it partitions
steps.

The soft-family cut ``soft_family_GeV = 0.1`` is measured on
the cells of muons of 300 GeV and 1 TeV: 0.03 and 0.3 GeV change a charge by at most
1.6e-4 and a time bin by 8.1e-4 of the Poisson error.
See docs/streamed-showers.md for the sink layout and clock.

Muon cells outside the sink. :func:`muon_cells` builds the same elements from
stored steps; its frame equals the frame of the sink only when
:meth:`StreamPlan.of` was called with ``vertices_m`` the start of the muon,
``axis`` its direction and ``times_ns`` its start time.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from .basis_response import earliest_element_arrival
from .constants import C_VACUUM_M_PER_NS, FRANK_TAMM_PREFACTOR_NM_PER_M
from .direct_ring import (Clock, RingConfig, Steps, Tables, order0, ring_numerics, ring_tables, ring_unavailable,
                          step_spread_angles)
from .emission_cells import CellFrame, CellSums, EmissionCells, SUM_COLUMNS, cell_sums, merge_sums
from .g4_source import REFERENCE_PHASE_INDEX, STEP_SPREAD
from .sources import SpectralLightElements

if TYPE_CHECKING:
    from .transport import TransportKernel

__all__ = ["StreamPlan", "StreamedShower", "StreamedMuon", "stream_elements", "streamed_showers",
           "streamed_sources", "streamed_clock", "particle_ancestry", "family_roots", "element_particles",
           "stream_families", "KEPT_COLUMNS", "SOFT_FAMILY", "muon_cells"]

#: Family of the soft electromagnetic daughters of a muon (lighthit-g4 ``SOFT_FAMILY``).
SOFT_FAMILY = 1 << 62

#: Total energy cut in GeV for the soft electromagnetic halo. 0.03 and 0.3
#: move the bins of muons of 300 GeV and 1 TeV by at most 8.1e-4 of their
#: Poisson error (``docs/streamed-showers.md``).
DEFAULT_SOFT_FAMILY_GEV = 0.1

#: PDG Monte Carlo numbers of the electron (positron: minus) and the photon;
#: the soft halo of a muon consists of these.
PDG_ELECTRON = 11
PDG_PHOTON = 22

#: Geant4 process names that exclude a muon daughter from the soft halo: a
#: daughter of a decay, and of any nuclear process (the name contains "nucl").
CREATOR_DECAY = "Decay"
CREATOR_NUCLEAR = "nucl"

#: Creator label of the common root of the soft halo in the family table.
CREATOR_SOFT_HALO = "soft halo"

#: Rounding guard of :func:`streamed_clock`, in bins: ``(P - E)/w`` within this
#: of an integer ``k`` (``E`` on a bin edge) is not rounded up to ``k + 1``.
SHIFT_ROUNDING_BINS = 1e-12

#: A shift read by :meth:`StreamedShower.shifts` is whole when ``(P - O)/w`` is
#: within this of an integer, in bins; ``O`` is given by the caller in ns, so
#: this is looser than :data:`SHIFT_ROUNDING_BINS`. Derivation: a clock of up
#: to 1e5 ns in double precision (relative 2.2e-16) carries an absolute error
#: of about 2e-11 ns per operation, below 1e-9 ns after a few operations
#: (:data:`EDGE_TOLERANCE_NS`); divided by a bin width ``w >= 1e-3 ns`` this
#: is below 1e-6 bins.
WHOLE_SHIFT_TOLERANCE_BINS = 1e-6

#: Two time edges are the same when they differ by less than this, in ns (the
#: absolute rounding error of a clock of up to 1e5 ns, see above).
EDGE_TOLERANCE_NS = 1e-9

#: Columns of a cell key: the seven integer coordinates of
#: :func:`lighthit.emission_cells.cell_keys` and the family.
CELL_KEY_COLUMNS = 8

#: Decimals of the edges (ns) kept in :attr:`StreamPlan.signature`.
SIGNATURE_DECIMALS = 9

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

#: Tables that the sink reads band by band along the distance, and the kernel the other way round.
SINK_TRANSPOSED = ("sub_band_light0", "sub_band_light2")

#: Columns of a sink's ``kept_steps`` (the steps of family -1).
KEPT_COLUMNS = ("x", "y", "z", "dx", "dy", "dz", "length", "c0", "c2", "beta", "t0", "t1")

#: Column groups of ``kept_steps`` that are read as one block: start (m) and direction.
KEPT_GROUPS = dict(start=("x", "y", "z"), direction=("dx", "dy", "dz"))


def _kept_column(kept: np.ndarray, name: str) -> np.ndarray:
    """The column ``name`` of :data:`KEPT_COLUMNS`, or the block of a :data:`KEPT_GROUPS` name.

    Example
    -------
    >>> kept = np.arange(12.0).reshape(1, 12)
    >>> _kept_column(kept, "c0").tolist(), _kept_column(kept, "start").tolist()
    ([7.0], [[0.0, 1.0, 2.0]])
    """
    if name in KEPT_GROUPS:
        return kept[:, [KEPT_COLUMNS.index(column) for column in KEPT_GROUPS[name]]]
    return kept[:, KEPT_COLUMNS.index(name)]


@dataclass(frozen=True)
class StreamPlan:
    """The settings and tables a light sink needs for one kernel and one event geometry.

    ``arrays`` is the flat dictionary handed to the sink (numpy arrays and
    numbers, keys tabulated in :func:`_sink_arrays`); its keys are the names
    of the C++ sink of lighthit-g4. Python code reads it through the named
    properties.

    Attributes
    ----------
    arrays : dict
        Ring tables of the kernel (:data:`PLAN_KEYS`), quadrature nodes, the
        provisional clock ``origins`` (``P_j``, ns, shape ``(M,)``) and the
        cell lattice of the sink.
    frame : CellFrame
        Cell frame fixed by the first primary vertex, ``axis`` and the
        earliest primary time.
    cells : EmissionCells
        Lattice levels; the sink fills the finest.
    ring : RingConfig
        Direct-ring integration settings.
    components : int
        Number of independent light components of the event.
    reference_phase_index : float
        Phase index at which the generator integrates the radiating path.
    relative_edges_ns : (B + 1,) array
        Time edges of the kernel relative to the OM clock, ns.
    margin_bins : int
        Extra bins before the window, ``m`` of the Clock paragraph.
    signature : tuple
        Number of OMs, the rounded edges, ``id(kernel.detector)`` and
        ``id(kernel.medium)``. A caller that reuses a plan compares it to the
        signature of its kernel: the plan is valid for the same detector and
        medium objects and the same time bins.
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

    @property
    def provisional_origin_ns(self) -> np.ndarray:
        """The provisional clock ``P_j`` of every OM, in ns, shape ``(M,)``."""
        return self.arrays["origins"]

    @property
    def bin_width_ns(self) -> float:
        """The width ``w`` of one time bin, in ns."""
        return float(self.arrays["bin_w"])

    @property
    def om_position_m(self) -> np.ndarray:
        """The OM centres ``y_j`` in m, shape ``(M, 3)``."""
        return self.arrays["pos"]

    @property
    def n_bins(self) -> int:
        """Bins of the provisional readout: the kernel's bins plus ``margin_bins``."""
        return int(self.arrays["n_bins"])

    @property
    def max_phase_index(self) -> float:
        """The largest phase index ``n_max`` of the kernel's wavelength nodes."""
        return float(self.arrays["max_phase"])

    @property
    def min_group_index(self) -> float:
        """The smallest group index ``n_g`` of the kernel's wavelength nodes.

        The sink stores the flight time per metre ``n_g / c``; this multiplies
        it back by ``c`` (as the sink's earliest-arrival bound does).
        """
        return self.arrays["flight_ns_per_m"] * C_VACUUM_M_PER_NS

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
        One OM 3 m from a vertex at ``t = 0``: ``P = 3 n_g / c``. The kernel
        of the example has ``n_g = 1.3601``, so ``P = 3 * 1.3601 / 0.29979 = 13.61 ns``.

        >>> from lighthit.direct_ring import example_kernel
        >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
        >>> plan.components, plan.provisional_origin_ns.shape
        (1, (1,))
        >>> bool(np.isclose(plan.provisional_origin_ns[0],
        ...                 3 * plan.min_group_index / C_VACUUM_M_PER_NS))
        True
        >>> round(float(plan.provisional_origin_ns[0]), 3)
        13.61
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
        signature = (len(tables.position_m), tuple(np.round(clock.edges_ns, SIGNATURE_DECIMALS)),
                     id(kernel.detector), id(kernel.medium))
        return cls(arrays=arrays, frame=frame, cells=cells, ring=ring, components=int(components),
                   reference_phase_index=float(reference_phase_index), relative_edges_ns=clock.edges_ns.copy(),
                   margin_bins=clock.margin_bins, signature=signature)

    def empty_result(self) -> dict:
        """A sink result with nothing in it (the shapes of :func:`stream_elements`).

        Returns
        -------
        dict
            The sink result, ``C`` components, ``M`` OMs, ``B`` provisional
            bins (``plan.n_bins``). Per component and OM: ``charge`` (pe),
            ``bins`` (pe, ``B``), ``skipped`` (pe, the bound of the light
            skipped by the ring), ``earliest_ns`` (ns). Per component:
            ``steps``, ``ring_steps``, ``pairs``, ``tested`` (counts),
            ``light`` and ``ring_light`` (sum of ``c0`` of the steps and of
            the ring steps), ``cell_key`` (``(K, CELL_KEY_COLUMNS)``, int), ``cell_sums``
            (``(K, len(SUM_COLUMNS))``) and ``kept_steps`` (``(S,
            len(KEPT_COLUMNS))``). Zero charges, bins and moments; the
            arrival bounds start at infinity.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
        >>> plan.empty_result()["earliest_ns"].tolist()
        [[inf]]
        """
        components = self.components
        shape = (components, len(self.om_position_m))
        bins = self.n_bins
        return dict(charge=np.zeros(shape), bins=np.zeros((*shape, bins)), skipped=np.zeros(shape),
                    earliest_ns=np.full(shape, np.inf), pairs=np.zeros(components, np.int64),
                    tested=np.zeros(components, np.int64), steps=np.zeros(components, np.int64),
                    ring_steps=np.zeros(components, np.int64), light=np.zeros(components),
                    ring_light=np.zeros(components), cell_key=[np.zeros((0, CELL_KEY_COLUMNS), np.int64)] * components,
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
    r"""The provisional clock :math:`P_j` and its margin in bins.

    .. math::

        P_j = \min_v\left(t_v + |y_j - x_v|\, n_g/c\right), \qquad
        m = \left\lceil \frac{\max_j |y_j - x_{v^*}|\,(n_g - 1)/c
            + \text{early margin}}{w} \right\rceil + 1,

    with :math:`v^*` the vertex that minimises :math:`t_v + |y_j - x_v|/c`.
    No light reaches :math:`y_j` before :math:`E_j \ge t_{v^*} + |y_j -
    x_{v^*}|/c`, and :math:`P_j \le t_{v^*} + |y_j - x_{v^*}|\,n_g/c`, so
    :math:`P_j - E_j \le |y_j - x_{v^*}|(n_g - 1)/c` (module docstring,
    Clock). :math:`v^*` is the nearest vertex only when the vertex times are
    equal. With different vertex times a later vertex can be nearer to
    :math:`y_j` than :math:`v^*`; using its distance would underestimate
    :math:`P_j - E_j`, and :func:`streamed_clock` would raise.
    """
    vertices, times = primaries.positions_m, primaries.times_ns
    # n_g and n_max of the kernel's wavelength nodes
    sample = kernel.medium.sample(np.asarray(kernel.wavelength.wavelength_nm, float))
    group_index = float(np.min(sample["group_index"]))
    max_phase = float(np.max(sample["phase_index"]))
    # P_j = min_v (t_v + |y_j - x_v| n_g / c)
    positions = np.ascontiguousarray(tables.position_m)
    distance = np.linalg.norm(positions[:, None, :] - vertices[None, :, :], axis=2)
    provisional = np.min(times[None, :] + distance * group_index / C_VACUUM_M_PER_NS, axis=1)
    # v* = argmin_v (t_v + |y_j - x_v| / c)
    first_light = np.argmin(times[None, :] + distance / C_VACUUM_M_PER_NS, axis=1)
    first_distance = distance[np.arange(len(positions)), first_light]
    # m = ceil((max_j |y_j - x_v*| (n_g - 1)/c + early margin) / w) + 1
    edges = np.asarray(kernel.config.relative_time_edges_ns, float)
    width = float(edges[1] - edges[0])
    reach = float(np.max(first_distance)) * max(group_index - 1.0, 0.0) / C_VACUUM_M_PER_NS
    margin = int(np.ceil((reach + float(early_margin_ns)) / width)) + 1
    return _ProvisionalClock(
        provisional_ns=provisional, edges_ns=edges, width_ns=width, margin_bins=margin,
        group_index=group_index, max_phase=max_phase)


def _sink_arrays(tables, clock, frame, *, ring, cells, components, reference_phase_index, soft_family_GeV):
    r"""Pack the shared ring tables, clock and cell lattice for the sink ABI.

    The keys are those the C++ sink of lighthit-g4 reads; the plain names are
    in :class:`StreamPlan` properties. The ring-table keys are tabulated in
    :data:`PLAN_KEYS` (field of :class:`lighthit.direct_ring.Tables` to key).
    The other keys (shape; unit):

    ========================  ==========================================================
    key                       meaning
    ========================  ==========================================================
    components                number of light components of the event
    reference_phase_index     phase index of the generator's radiating path
    soft_family_GeV           energy cut of the soft family (GeV)
    max_phase                 ``n_max``, largest phase index of the wavelength nodes
    light_per_m               Frank-Tamm prefactor (nm/m), below
    flight_ns_per_m           ``n_g / c`` (ns/m)
    origins                   ``P_j``, provisional clock, ``(M,)`` ns
    edge0, bin_w              first edge (ns) and width (ns) of the provisional bins
    n_bins                    kernel bins plus ``margin_bins``
    end_x, end_w              nodes and weights of the end-point quadrature
                              (``RingNumerics.end_nodes``, ``end_weights``)
    inner_x, inner_w          nodes and weights of the inner quadrature
    piece_m                   length of one step piece (m)
    pair_tol                  pair tolerance (pe)
    chunks                    number of fixed chunks of the steps
    band_cols, sub_cols       columns of the chord table and of the sub-band tables
    spread_*                  direction-spread settings of ``RingNumerics`` and the
                              generator's ``STEP_SPREAD`` (base, slope, onset, decades)
    spread_x, spread_w        nodes and weights of the spread average
    cap_mid_y                 ``y = sigma/rho`` below which the mid cap rule is used
    cap0_*, cap2_*, cap6_*    nodes and weights of the wide, mid and narrow cap
                              rules (``RingNumerics.wide_cap_*``, ``mid_cap_*``,
                              ``narrow_cap_*``; the digits 0, 2, 6 only label the
                              three rules in the C++ sink)
    band_sigma                angular width of the chord band (rad)
    near_radii                distance in sphere radii below which a pair is taken ray by ray
    near_x, near_w            nodes and weights over the arc of a cone (near pairs)
    near_polar_*              nodes and weights over the polar angle (near pairs)
    frame_*                   the cell frame: centre (m), axis, u, v (orthonormal)
    delay_origin              delay origin of the cell frame (ns)
    cell_size                 axial (m), transverse (m), angle (rad), inverse beta
                              and delay (ns) of the finest cell
    ========================  ==========================================================

    ``light_per_m`` is the Frank-Tamm
    prefactor :math:`2\pi\alpha \cdot 10^9` in nm/m (``dN/dx = 2 pi alpha
    \int d\lambda/\lambda^2 (1 - 1/(\beta n)^2)`` with ``lambda`` in nm).
    ``flight_ns_per_m`` is :math:`n_g/c`, ``edge0`` the first edge of the
    provisional readout, ``margin`` bins before the kernel's first edge.
    """
    numerics = ring_numerics(ring)
    vectors = frame.vectors()
    level = cells.levels[0]
    contiguous = np.ascontiguousarray
    arrays = dict(
        components=int(components), reference_phase_index=float(reference_phase_index),
        soft_family_GeV=float(soft_family_GeV),
        max_phase=clock.max_phase, light_per_m=float(FRANK_TAMM_PREFACTOR_NM_PER_M),
        flight_ns_per_m=clock.group_index / C_VACUUM_M_PER_NS,
        origins=contiguous(clock.provisional_ns),
        edge0=float(clock.edges_ns[0]) - clock.margin_bins * clock.width_ns,
        bin_w=clock.width_ns, n_bins=int(len(clock.edges_ns) - 1 + clock.margin_bins),
        end_x=contiguous(numerics.end_nodes), end_w=contiguous(numerics.end_weights),
        inner_x=contiguous(numerics.inner_nodes), inner_w=contiguous(numerics.inner_weights),
        piece_m=numerics.piece_m,
        pair_tol=numerics.pair_tolerance_pe, chunks=numerics.chunks,
        band_cols=int(tables.chord.shape[1]),
        spread_switch=numerics.spread_switch, spread_sigmas=numerics.spread_sigmas,
        spread_peak_margin=numerics.spread_peak_margin, spread_shared_ratio=numerics.spread_shared_ratio,
        cap_mid_y=numerics.cap_mid_y,
        spread_base=float(STEP_SPREAD.base), spread_slope=float(STEP_SPREAD.slope),
        spread_onset=float(STEP_SPREAD.onset), spread_decades=float(STEP_SPREAD.decades),
        band_sigma=numerics.band_sigma_rad,
        near_radii=numerics.near_radii,
        near_x=contiguous(numerics.near_nodes), near_w=contiguous(numerics.near_weights),
        near_polar_x=contiguous(numerics.near_polar_nodes), near_polar_w=contiguous(numerics.near_polar_weights),
        spread_x=contiguous(numerics.spread_nodes), spread_w=contiguous(numerics.spread_weights),
        cap0_x=contiguous(numerics.wide_cap_nodes), cap0_w=contiguous(numerics.wide_cap_weights),
        cap2_x=contiguous(numerics.mid_cap_nodes), cap2_w=contiguous(numerics.mid_cap_weights),
        cap6_x=contiguous(numerics.narrow_cap_nodes), cap6_w=contiguous(numerics.narrow_cap_weights),
        sub_cols=int(tables.sub_band_light0.shape[0]),
        frame_centre=contiguous(vectors.centre_m), frame_axis=contiguous(vectors.axis),
        frame_u=contiguous(vectors.u), frame_v=contiguous(vectors.v),
        delay_origin=float(frame.delay_origin_ns),
        cell_size=contiguous([level.axial_m, level.transverse_m, np.radians(level.angle_deg),
                              level.inverse_beta, level.delay_ns]))
    for name, key in PLAN_KEYS.items():
        value = getattr(tables, name)
        if name in SINK_TRANSPOSED:
            value = value.T
        arrays[key] = contiguous(value) if isinstance(value, np.ndarray) else float(value)
    return arrays


def stream_elements(plan: StreamPlan, elements: SpectralLightElements,
                    component: ArrayLike | None = None, family: ArrayLike | None = None) -> dict:
    """The light sink on stored steps: the result dictionary of lighthit-g4's sink.

    ``elements`` are steps as :meth:`lighthit.sources.G4Shower.from_hdf5` gives
    them (its threshold already applied); ``component`` the component of every
    step (default 0); ``family`` its family (default 0; -1: kept as a step).
    Per component, the steps are processed as

    2. the earliest arrival of all steps and the steps of family -1;
    3. order 0 and the finest-level cell sums of the steps with
       ``beta * n_max > 1``.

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
        The sink result (keys in :meth:`StreamPlan.empty_result`): earliest
        arrival in ns, direct charge and bins in pe, finest cell sums and
        retained primary steps, indexed first by component.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
    >>> result = stream_elements(plan, example_step())
    >>> result["steps"].tolist(), result["earliest_ns"].shape
    ([1], (1, 1))

    The step is a point at the origin and the OM is 3 m away, so the earliest
    arrival is ``3 n_g / c``, the provisional clock:

    >>> bool(np.isclose(result["earliest_ns"][0, 0], plan.provisional_origin_ns[0]))
    True
    """
    arrays = plan.arrays
    tables = Tables(**{name: np.ascontiguousarray(arrays[key].T) if name in SINK_TRANSPOSED else arrays[key]
                       for name, key in PLAN_KEYS.items()})
    clock = Clock(origin_ns=plan.provisional_origin_ns, first_edge_ns=arrays["edge0"],
                  bin_width_ns=plan.bin_width_ns, bins=plan.n_bins)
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
        _record_steps(out, k, part, families=families, plan=plan)
        valid = part.beta * plan.max_phase_index > 1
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


def _record_steps(out, k, part, *, families, plan):
    r"""Step 2 for component ``k``: keep the muon's steps, sum ``c0``, bound ``E_j``.

    Writes ``kept_steps`` (the steps of family -1, columns
    :data:`KEPT_COLUMNS`), ``steps`` and ``light`` (:math:`\sum c_0`) and
    ``earliest_ns``, the earliest arrival :math:`E_j` of the steps at each OM
    (:func:`lighthit.basis_response.earliest_element_arrival`).
    """
    kept = families < 0
    if np.any(kept):
        primary = part.subset(kept)
        out["kept_steps"][k] = np.column_stack((
            primary.start_m, primary.direction, primary.length_m,
            primary.coefficient0, primary.coefficient2, primary.beta, primary.start_ns, primary.end_ns))
    out["steps"][k] = len(part.length_m)
    out["light"][k] = float(part.coefficient0.sum())
    out["earliest_ns"][k] = earliest_element_arrival(
        receivers=plan.om_position_m, starts=np.ascontiguousarray(part.start_m),
        directions=np.ascontiguousarray(part.direction), lengths=np.ascontiguousarray(part.length_m),
        start_ns=np.ascontiguousarray(part.start_ns),
        group_index=plan.min_group_index)


def _record_ring(out, k, part, *, tables, clock, numerics):
    """Step 3 for component ``k``: the direct light (order 0) on the provisional clock.

    Writes ``charge`` and ``bins`` (pe), the ``skipped`` bound (pe) and the
    counts of the ring (:func:`lighthit.direct_ring.order0`).
    """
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
    """Step 3 for component ``k``: the sums of the finest emission cells.

    One key per cell and family; the steps of family -1 give no cells.
    """
    celled = families >= 0
    if np.any(celled):
        sums = cell_sums(
            elements=part if np.all(celled) else part.subset(celled), frame=plan.frame,
            level=plan.cells.levels[0], family=families[celled])
        out["cell_key"][k], out["cell_sums"][k] = sums.key, sums.sums


def streamed_clock(plan: StreamPlan, earliest_ns: ArrayLike) -> StreamClock:
    r"""Set the OM clocks by rounding the earliest arrivals down to a bin edge.

    :math:`O_j=P_j-k_jw` with
    :math:`k_j=\max(0,\lceil(P_j-E_j)/w\rceil)`; the rounding guard
    :data:`SHIFT_ROUNDING_BINS` keeps an ``E`` on a bin edge from adding a
    bin. An OM without arrival (:math:`E_j=\infty`) has :math:`k_j=0`.
    Raises ``ValueError`` when some :math:`k_j` exceeds ``plan.margin_bins``.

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

    An arrival one bin before ``P`` moves the origin by one bin; an OM no
    step reaches (``E = inf``) keeps ``P``.

    >>> clock = streamed_clock(plan, plan.provisional_origin_ns - plan.bin_width_ns)
    >>> clock.shift_bins.tolist(), float(plan.provisional_origin_ns[0] - clock.origins_ns[0])
    ([1], 1.0)
    >>> streamed_clock(plan, [np.inf]).shift_bins.tolist()
    [0]
    """
    provisional, width = np.asarray(plan.provisional_origin_ns), plan.bin_width_ns
    earliest = np.asarray(earliest_ns, float)
    gap = np.where(np.isfinite(earliest), provisional - earliest, 0.0)
    shift = np.maximum(0, np.ceil(gap / width - SHIFT_ROUNDING_BINS)).astype(np.int64)
    if np.any(shift > plan.margin_bins):
        raise ValueError("a step arrived earlier than the plan's margin allows")
    return StreamClock(provisional - shift * width, shift)


@dataclass(frozen=True)
class StreamedShower:
    """One shower component of a streamed event: cells, direct light and its clock.

    ``elements`` are the emission cells (spectral cones) for orders 1 and
    >=2; the direct light is kept on the provisional clock and read on any
    origin ``P - k w`` (:meth:`direct`).

    Attributes
    ----------
    elements : SpectralLightElements
        Emission cells (shower) or the muon's steps and cells (muon).
    direct_charge : (M,) array
        Order-0 charge of every OM, pe. It does not depend on the clock.
    direct_bins_provisional : (M, margin_bins + n_bins) array
        Order-0 charge by OM and time bin on the provisional clock, pe;
        ``margin_bins`` bins come before the first edge of the kernel.
    provisional_origin_ns : (M,) array
        The provisional clock ``P_j``, ns.
    bin_width_ns : float
        Width ``w`` of a time bin, ns.
    margin_bins : int
        Extra bins before the window, ``m``.
    n_bins : int
        Bins of the kernel's readout window.
    time_origin_ns : (M,) array
        The event clock ``O_j = P_j - k_j w``, ns.
    original_coefficient : float
        Sum of ``c0`` over all steps of the component, before the cells
        merge them (the light the route reports as dropped, as a fraction).
    info : dict
        Counts of the sink (``steps``, ``ring_steps``, ``pairs``, ``om_tests``,
        cell counts), the skipped-light bounds in pe, ``clock_shift_bins_max``,
        ``first_edge_ns`` (the first edge of the kernel's window) and ``label``.
    receivers : (R,) array, optional
        OM rows kept by :meth:`restricted`; None for all OMs.
    cone_model : str
        Cone model of the elements.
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
        >>> shower.shifts(shower.provisional_origin_ns - 2 * shower.bin_width_ns).tolist()
        [2]
        """
        provisional = np.asarray(self.provisional_origin_ns)
        origins = np.asarray(origins, float)
        if origins.shape != provisional.shape:
            raise ValueError("one origin per OM of the streamed shower required")
        steps = (provisional - origins) / self.bin_width_ns
        shift = np.rint(steps).astype(np.int64)
        if np.any(np.abs(steps - shift) > WHOLE_SHIFT_TOLERANCE_BINS) or np.any(shift < 0) \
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
        The charge is the sum of the bins on a window that holds all of it,
        and the clock only moves the bins:

        >>> from lighthit.direct_ring import example_kernel, example_step
        >>> plan = StreamPlan.of(example_kernel([[3., 0., 0.]]), [0., 0., 0.])
        >>> shower, = streamed_showers(plan, stream_elements(plan, example_step()))
        >>> charge, bins = shower.direct(shower.time_origin_ns)
        >>> charge.size == bins.shape[0] == 1
        True
        >>> bool(np.isclose(charge[0], bins.sum(), rtol=1e-6))
        True
        """
        if edges_ns is not None:
            edges = np.asarray(edges_ns, float)
            first = self.info.get("first_edge_ns")
            if (len(edges) - 1 != self.n_bins
                    or not np.allclose(np.diff(edges), self.bin_width_ns, rtol=0, atol=EDGE_TOLERANCE_NS)
                    or (first is not None and abs(float(edges[0]) - first) > EDGE_TOLERANCE_NS)):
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

    Attributes
    ----------
    ancestry : dict
        The columns of :func:`family_roots` and ``element_family`` (one
        entry per element).
    primary_uid : int
        ``uid`` of the muon.
    """
    ancestry: dict = field(default_factory=dict)
    primary_uid: int = 0


def streamed_showers(plan: StreamPlan, result: dict, *, labels: list[str] | None = None,
                     release_cells: bool = False) -> list[StreamedShower | None]:
    """One :class:`StreamedShower` per component of a sink result (one event clock).

    The same as :func:`streamed_sources` for an event without muons.

    Parameters
    ----------
    plan : StreamPlan
        Event clock, cell lattice and component count.
    result : dict
        The direct light, earliest arrivals and cell sums from the sink.
    labels : list of str, optional
        One label per component.
    release_cells : bool
        Take the cells out of ``result`` as they are merged (:func:`streamed_sources`).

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
    return streamed_sources(plan, result, labels=labels, release_cells=release_cells)


# Warm assembly of the 1 TeV muon source: 0.2203 s wall time.
# NUMBA_NUM_THREADS=4 python scripts/route_speed/muon_stream.py mu1 OUTDIR 4
def streamed_sources(plan: StreamPlan, result: dict, *, labels: list[str] | None = None,
                     muons: dict[int, MuonComponent] | None = None,
                     release_cells: bool = False) -> list[StreamedShower | None]:
    """One source per component of a sink result, all on one event clock.

    ``muons`` maps a component to a :class:`MuonComponent` (or the tuple
    ``(particles, primary_uid)``): the particle table of the event
    (lighthit-g4, at least the primary and its daughters) and the uid of the
    muon whose families the sink kept; that component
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
    muons : dict of int to MuonComponent, optional
        Full or primary-and-daughter particle table and primary uid per muon component.
    release_cells : bool
        Take the finest cells out of ``result`` as they are used, so that
        their memory is free for the next component and the transport: 200
        bytes per cell, 12 GB for the 60 million cells of a tau neutrino of
        200 TeV. The keys of all components go first, but for the family;
        the sums of a component go once it is merged. ``result`` then holds
        None in their place and cannot be read again.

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

    The event clock is the provisional one moved by whole bins; here the
    step arrives after ``P``, so no shift is needed:

    >>> source.time_origin_ns.tolist() == plan.provisional_origin_ns.tolist()
    True
    """
    # 4. One event clock, rounded to whole provisional bins.
    earliest = np.min(np.asarray(result["earliest_ns"], float), axis=0)
    clock = streamed_clock(plan, earliest)

    # 5. Merge each component's cells and attach any primary muon steps.
    muons = dict(muons or {})
    if release_cells:
        for k in range(plan.components):
            result["cell_key"][k] = result["cell_key"][k][:, 7:8].copy()  # the family, all that the merge reads
    sources = []
    for k in range(plan.components):
        sources.append(_streamed_component(plan, result, k, clock=clock, labels=labels, muon=muons.get(k)))
        if release_cells:
            result["cell_key"][k] = result["cell_sums"][k] = None
    return sources


class MuonComponent(NamedTuple):
    """The particle table and the uid of the muon of one streamed component.

    A plain tuple ``(particles, primary_uid)`` is accepted in its place.
    """

    particles: np.ndarray
    primary_uid: int


class StreamClock(NamedTuple):
    """Whole-bin event origins and the shift from the provisional clock."""

    origins_ns: np.ndarray
    shift_bins: np.ndarray


def _streamed_component(plan, result, k, *, clock, labels, muon):
    """Component ``k`` from the sink's sufficient statistics (step 5).

    None without cells and kept steps; a :class:`StreamedMuon` if ``muon`` is
    given, otherwise a :class:`StreamedShower`.
    """
    kept = _kept_steps(result, k)
    _check_kept_steps(kept, muon, k)
    cells = _merged_cells(plan, result, k)
    if cells.elements is None and not len(kept):
        return None
    if muon is None:
        return _streamed_shower(plan, result, k, clock=clock, labels=labels, cells=cells)
    return _streamed_muon(plan, result, k, clock=clock, labels=labels, cells=cells, kept=kept, muon=muon)


def _check_kept_steps(kept, muon, k):
    """A muon component needs kept steps, any other component must have none."""
    if muon is not None and not len(kept):
        raise ValueError(f"component {k}: the sink kept no muon steps (run with families)")
    if muon is None and len(kept):
        raise ValueError(f"component {k} kept steps but is not a muon of ``muons``")


def _streamed_shower(plan, result, k, *, clock, labels, cells):
    """A shower component: the merged cells and the common fields."""
    fields = _streamed_fields(plan, result, k, clock=clock, cell_info=cells.info, labels=labels)
    return StreamedShower(elements=cells.elements, **fields)


def _streamed_muon(plan, result, k, *, clock, labels, cells, kept, muon):
    """A muon component: its kept steps and merged cells, with the family table."""
    particles, primary_uid = muon
    muon_light = _streamed_muon_light(plan, kept, cells.elements, particles=particles,
                                      primary_uid=primary_uid, component=k)
    cell_info = dict(cells.info, kept_steps=len(kept))
    fields = _streamed_fields(plan, result, k, clock=clock, cell_info=cell_info, labels=labels)
    return StreamedMuon(elements=muon_light.elements, ancestry=muon_light.ancestry,
                        primary_uid=int(primary_uid), **fields)


def _kept_steps(result, k):
    """The steps of family -1 of component ``k``, shape ``(S, len(KEPT_COLUMNS))``.

    A sink result that was filled without families has no ``kept_steps``;
    such a component keeps no steps.
    """
    if "kept_steps" not in result:
        return np.zeros((0, len(KEPT_COLUMNS)))
    return np.asarray(result["kept_steps"][k], float)


@dataclass(frozen=True)
class _MergedCells:
    elements: SpectralLightElements | None
    info: dict


def _merged_cells(plan, result, k):
    """Merge the finest-cell sums of component ``k`` into cell elements (None without cells)."""
    sums = CellSums(key=result["cell_key"][k], sums=result["cell_sums"][k],
                    frame=plan.frame, level=plan.cells.levels[0])
    if not len(sums):
        return _MergedCells(None, dict(finest_cells=0, cells=0, elements=0))
    elements, info = merge_sums(sums, plan.cells, reference_phase_index=plan.reference_phase_index,
                                provenance={"streamed": True, "component": k})
    return _MergedCells(elements, info)


def _streamed_fields(plan, result, k, *, clock, cell_info, labels):
    """The fields of :class:`StreamedShower` common to shower and muon: direct light, clock, info."""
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
        provisional_origin_ns=np.asarray(plan.provisional_origin_ns, float).copy(),
        bin_width_ns=plan.bin_width_ns, margin_bins=int(plan.margin_bins),
        n_bins=int(len(plan.relative_edges_ns) - 1), time_origin_ns=clock.origins_ns.copy(),
        original_coefficient=float(result["light"][k]), info=info)


@dataclass(frozen=True)
class _MuonLight:
    elements: SpectralLightElements
    ancestry: dict


def _streamed_muon_light(plan, kept, cells, *, particles, primary_uid, component):
    """Join the muon's own steps (columns :data:`KEPT_COLUMNS`) to the cells of its
    families, and attach their family table (:func:`_cell_ancestry`)."""
    count = len(kept)
    primary = SpectralLightElements(
        start_m=_kept_column(kept, "start"), direction=_kept_column(kept, "direction"),
        length_m=_kept_column(kept, "length"), coefficient0=_kept_column(kept, "c0"),
        coefficient2=_kept_column(kept, "c2"), beta=_kept_column(kept, "beta"),
        start_ns=_kept_column(kept, "t0"), end_ns=_kept_column(kept, "t1"), row_index=np.arange(count, dtype=np.int64),
        uid=np.full(count, int(primary_uid), np.int64), reference_phase_index=plan.reference_phase_index,
        provenance={"streamed": True, "component": component, "kept_steps": count}, cone_model="spectral")
    elements = primary if cells is None else SpectralLightElements.joined(primary, cells)
    try:
        ancestry = _cell_ancestry(family_roots(particles, primary_uid), elements, count,
                                  start_m=_kept_column(kept, "start")[0], start_ns=_kept_column(kept, "t0")[0])
    except ValueError as error:
        raise ValueError(f"component {component}: {error} of uid {primary_uid} "
                         "in the particle table") from None
    return _MuonLight(elements, ancestry)


def _cell_ancestry(roots, elements, kept, *, start_m, start_ns):
    """Family table of the muon route for a muon's steps (the first ``kept``
    elements) followed by the cells of its families (``uid`` the family).

    Raises ``ValueError`` when a cell's family is not a root.
    """
    if np.any(elements.uid == SOFT_FAMILY):
        # One root for the soft halo, an electron at the start of the muon,
        # so that the muon route measures its delays from the muon's light
        # front.
        roots = dict(uid=np.r_[roots["uid"], SOFT_FAMILY],
                     family_uid=np.r_[roots["family_uid"], SOFT_FAMILY],
                     pdgid=np.r_[roots["pdgid"], PDG_ELECTRON],
                     energy_GeV=np.r_[roots["energy_GeV"], 0.0],
                     start_m=np.vstack((roots["start_m"], np.reshape(start_m, (1, 3)))),
                     start_ns=np.r_[roots["start_ns"], float(start_ns)],
                     creator=np.append(roots["creator"], CREATOR_SOFT_HALO))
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
    share :data:`SOFT_FAMILY`. The cell frame is built from the start,
    direction and time of the muon's first step; it equals the frame of the
    sink when :meth:`StreamPlan.of` got ``vertices_m`` = that start, ``axis`` =
    that direction and ``times_ns`` = that time. Steps with
    ``beta * max_phase <= 1`` give no cells (as the sink). Order 0 is not
    computed from the result: it belongs on the original steps.

    Returns a :class:`MuonCells` ``(elements, ancestry, info)``, or None in
    three cases: the muon has no steps of its own, a step does not descend
    from the muon (``element_family < 0``), or no secondary step is above the
    Cherenkov threshold.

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
        Primary steps and family cells, their ancestry, and cell counts.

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
    electromagnetic = (pdg == PDG_ELECTRON) | (pdg == PDG_PHOTON)
    allowed = np.array([CREATOR_NUCLEAR not in str(creator).lower() and str(creator) != CREATOR_DECAY
                        for creator in ancestry["creator"]], bool)
    below = np.asarray(ancestry["energy_GeV"], float) < soft_family_GeV
    return np.asarray(ancestry["uid"], np.int64)[electromagnetic & allowed & below]


def family_roots(particles: np.ndarray, primary_uid: int) -> dict:
    """The family roots of the muon route: the daughters of ``primary_uid``.

    ``particles`` is a particle table of lighthit-g4 (``uid``, ``parent_uid``,
    ``pdgid``, ``mass_GeV``, ``creator``, ``x_m``, ``y_m``, ``z_m``, ``t_ns``,
    ``e_kin_GeV``). Columns of the muon route's ancestry: ``uid``,
    ``family_uid`` (the same), ``pdgid``, ``energy_GeV`` (total energy),
    ``start_m``, ``start_ns``, ``creator``.

    Parameters
    ----------
    particles : structured array
        The particle table above.
    primary_uid : int
        ``uid`` of the muon whose daughters are the roots.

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
    (the reference of the sink on stored steps).

    Valid for an event with one muon primary. Decay products that the
    generator moves to separate components get family 0 in the sink, so
    compare only with runs without ``decay_components``.

    Parameters
    ----------
    particles : structured array
        Particle table with ``uid``, ``parent_uid``, ``pdgid``, ``mass_GeV``,
        ``e_kin_GeV``, ``x_m``, ``y_m``, ``z_m``, ``t_ns`` and ``creator``.
    element_uid : (N,) int array
        ``uid`` of the particle of each stored step.
    primary_uid : int
        ``uid`` of the muon.
    soft_family_GeV : float
        Total-energy cut in GeV below which e+-/gamma daughters share
        :data:`SOFT_FAMILY`.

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


def element_particles(particles: np.ndarray, element_uid: ArrayLike) -> np.ndarray:
    """Row of the particle table of every stored step.

    Parameters
    ----------
    particles : structured array
        Particle table with ``uid``, one row per particle.
    element_uid : (N,) int array
        ``uid`` of the particle of each stored step.

    Returns
    -------
    (N,) int64 array

    Raises
    ------
    ValueError
        If a particle is missing from the table.

    Example
    -------
    >>> particles = np.array([(7,), (3,)], dtype=[("uid", int)])
    >>> element_particles(particles, [3, 3, 7]).tolist()
    [1, 1, 0]
    """
    uid = np.asarray(particles["uid"], np.int64)
    element_uid = np.asarray(element_uid, np.int64)
    order = np.argsort(uid)
    # the steps of one particle follow each other: one search per run of equal uid
    first = np.flatnonzero(np.r_[True, element_uid[1:] != element_uid[:-1]])
    place = np.searchsorted(uid, element_uid[first], sorter=order)
    row = order[np.minimum(place, len(uid) - 1)]
    if np.any(uid[row] != element_uid[first]):
        raise ValueError("a step's particle is missing from the particle table")
    return np.repeat(row, np.diff(np.r_[first, len(element_uid)]))


def particle_ancestry(particles: np.ndarray, element_uid: ArrayLike, primary_uid: int) -> dict:
    """The muon route's ancestry of stored steps from a full particle table.

    Every step's family is the daughter of ``primary_uid`` its particle
    descends from (``primary_uid`` for the muon's own steps, -1 for a particle
    that does not descend from it). ``particles`` must list every particle
    (lighthit-g4 ``particles="all"``).

    Parameters
    ----------
    particles : structured array
        Particle table as in :func:`family_roots`, one row per particle.
    element_uid : (N,) int array
        ``uid`` of the particle of each stored step.
    primary_uid : int
        ``uid`` of the muon.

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
    # (a) the table sorted by uid, for lookup with searchsorted
    uid = np.asarray(p["uid"], np.int64)
    parent = np.asarray(p["parent_uid"], np.int64)
    order = np.argsort(uid)
    uid, parent = uid[order], parent[order]
    primary = int(primary_uid)
    # ``root`` is the ancestor each particle has climbed to; ``family`` is
    # primary for the muon itself and -1 until a daughter of the muon is found.
    root = uid.copy()
    family = np.where(uid == primary, primary, -1)
    climbing = (uid != primary) & (parent != 0)
    while np.any(climbing):
        # (b) each climbing particle steps from its ancestor ``root`` to the parent of that ancestor
        ancestor = parent[np.searchsorted(uid, root[climbing])]
        rows = np.flatnonzero(climbing)
        # (c) the ancestor's parent is the muon: ``root`` is the daughter, the family
        from_muon = ancestor == primary
        family[rows[from_muon]] = root[rows[from_muon]]
        # (d) the ancestor is 0 (a primary) or missing from the table: not from the muon, stop
        position = np.searchsorted(uid, ancestor)
        listed = ((position < len(uid)) & (uid[np.minimum(position, len(uid) - 1)] == ancestor)
                  & (ancestor != 0))
        root[rows] = np.where(from_muon | ~listed, root[rows], ancestor)
        climbing[rows[from_muon | ~listed]] = False
    # the family of each requested step is that of its particle
    family_of_row = np.empty_like(family)
    family_of_row[order] = family
    return dict(family_roots(particles, primary_uid), element_family=family_of_row[element_particles(p, element_uid)])
