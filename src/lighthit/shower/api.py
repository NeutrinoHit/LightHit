r"""Shower events to expected photoelectrons, all scattering orders.

Why
---
Electromagnetic and hadronic showers without a dominant muon are compact
sources with many Geant4 steps. The shower route carries their light to each
optical module (OM) with a different calculation for each scattering order.

Notation
--------
=========================  =====================  ==============
symbol                     code                   unit
=========================  =====================  ==============
\(\beta_i\)                steps.beta             fraction of c
\(c_{0i},c_{2i}\)          coefficient0/2         photons nm
\(Q_{js}\)                charge_pe              pe
\(O_j\)                   origins_ns             ns
\(\omega\)                omega                  rad/ns
=========================  =====================  ==============

Method
------
1. Keep the steps that radiate in the wavelength quadrature. Their
   Frank–Tamm light coefficients give
   :math:`(c_{0i}+c_{2i}/n_{\rm phase}^2)/\lambda^2` on an open cone.
   For orders 1 and >=2, merge the steps into emission cells when
   :math:`N_{\rm cell}\,r_{\rm min}\le N_{\rm step}` (the default
   reduction halves their number). A streamed source brings its own cells.
2. Order 0 uses the central ray times the solid angle of the OM sphere
   on the original steps (:mod:`lighthit.direct_ring`, docs/direct-ring.md).
   With GO1 (``ShowerConfig.nodes``), use the axial nodes and the steps they
   do not represent. The OM clock is still set by the steps.
3. Order 1 uses the grouped physical-time solver with the spectral bands
   fused into one pencil set (``PromptConfig.fuse_bands``). A collapsed
   order >=2 source predicts the zero-frequency charge for selecting OMs.
4. Order >=2 uses an axial shower basis compiled in the node bands and
   integrated with band-folded RTE kernels (:mod:`lighthit.band_fold`).
   Refine the zero-frequency charge where the threshold decision depends
   on it, then compute the full spectra on the active OMs.
5. Integrate each order over the bins on the OM clock :math:`O_j` and add
   their charges, :math:`Q_j = Q_{j0}+Q_{j1}+Q_{j,\ge 2}`. Demodulate the
   multiple-scattering spectrum by :math:`e^{-i\omega O_j}` before readout.

The route holds the prepared tables and, on repeat calls, the compiled axial
sources for prompt and delayed multiple scattering from the same source
object. Their cache key includes the source-side settings and the window end
used to classify delayed light. These arrays describe emission independently
of OM positions and their clocks, so they can be reused for another subset of
OMs. The source and its arrays must be treated as immutable while cached.
The ring, pencils, receiver screening and folded sums are evaluated for each
call.

See docs/shower-route.md for the algorithm and docs/accuracy.md for accuracy
and speed against original-step and finer-basis controls.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from ..axial_source import AxisFrame
from ..band_fold import BandFold, fold_bundle, zero_frequency
from ..direct_ring import RingConfig, direct_ring, require_ring
from ..emission_cells import EmissionCells, merge
from ..ge2_kernel_store import frequency_indices
from ..hybrid_orders import readout_origins
from ..prompt import PromptConfig
from ..radial_tail import (
    detected_spectrum, radial_window_counts, screen_radial_tail, spectral_attenuation,
)
from ..readout import inverse_bins
from ..shower_basis import ShowerBasis
from ..shower_nodes import NodeConfig, shower_nodes
from ..sources import SpectralLightElements
from .data import ShowerData
from .ge2 import DelayGroups, apply_folded, delay_groups, node_sources

if TYPE_CHECKING:
    from ..axial_source import AxialSource
    from ..ge2_kernel_store import Ge2KernelStore
    from ..muon.data import MuonData
    from ..transport import HybridTransportResponse, TransportKernel

#: RTE frequency grid of the prepared tables and the readout grid.
FREQUENCIES_PER_NS = np.linspace(0., 1.2, 65)
READOUT_PER_NS = np.linspace(0., 1.2, 321)


def _default_prompt() -> PromptConfig:
    """Order 1 only (order 0 is the direct ring); fused bands at 96 pixels per face.

    96/192 was more accurate than the muon route's 64/192 against original
    steps on all three controls (worst bin L1 3.3/2.2/3.1% and bias <= 0.6%)
    at about 1.4 times its order-1 cost.

    For first-entry order 1, the width cubature of a pencil
    group is used from 1e-3 of ``theta^2 + (R/r)^2`` (the former 1/36 left
    order 1 0.31-0.40% low); pencils are also summed into parent pixels of
    face 12, used for an OM beyond 25 times their angular spread from its
    cone when their children's emission times spread by at most 1 ns
    (docs/shower-route.md, Order 1 on the glass route).
    """
    return PromptConfig(ballistic_method="external", fuse_bands=True,
                        fused_pixel_face=96, fused_ring_nodes=192,
                        fine_covariance_tolerance=1e-3, fine_parent_pixel_face=12,
                        fine_parent_smoothing=25.0, fine_parent_time_spread_ns=1.0)


@dataclass(frozen=True)
class ShowerConfig:
    """Numerical choices of the shower route.

    ``basis``: the order >=2 axial basis (slices, stencil, time lattice).
    ``prompt``: the solver for orders 0 and 1 (continuous-spectrum direct
    light, fused bands). Here it uses fused bands for order 1 and takes
    order 0 from the direct ring.
    ``band_rank`` node bands carry the order >=2 source (see
    :class:`lighthit.band_fold.BandFold`); ``fold_subdivide`` splits each
    radial interval of the folded kernel. The basis points collapsed to one per
    ``predictor_cell_m`` cube predict the zero-frequency >=2 charge of every OM; an OM gets the exact
    basis charge when ``q0 + q1 + predictor_safety * |prediction|`` reaches the
    threshold. If any exact charge exceeds ``predictor_safety`` times its
    prediction the exact charge is computed for every OM instead.

    Steps emitting more than ``prompt_delay_ns`` behind the light front
    (hadronic showers: neutron captures and decays, up to milliseconds) are
    not put on the prompt clock: the 65 RTE frequencies resolve only a few
    hundred ns, so such light would alias into the readout window. They are
    grouped in ``delayed_cell_ns`` cells, each demodulated by its own delay and
    read out on correspondingly shifted bin edges (an identity), and steps
    whose light cannot reach the window at all add only to the charge (see
    :func:`lighthit.shower.ge2.delay_groups`).

    Order 0 is :mod:`lighthit.direct_ring` with ``ring`` on the original
    steps; the prompt computes order 1 only. The ring needs OMs that are
    spheres of one radius and uniform time bins; other kernels are refused.
    ``cells``: with an :class:`lighthit.emission_cells.EmissionCells`
    (default), orders 1 and >=2 use the merged cells when they reduce the
    elements at least ``cells.min_reduction`` times; order 0 and the time
    origins stay on the original steps. ``cells=None`` keeps the steps.
    ``nodes``: with a :class:`lighthit.shower_nodes.NodeConfig`, order 0 runs
    the direct ring on axial nodes of an electromagnetic shower plus the steps
    they do not represent (docs/shower-nodes.md); orders 1 and >=2 and the
    time origins stay on the steps or cells.

    By default the fold uses the full prepared frequency grid and keeps its
    radial intervals intact. The three-band fold follows the spectral-rank
    study in docs/shower-route.md. The predictor uses 2 m cells and a factor-two
    fallback margin (docs/shower-route.md, order >=2 settings). The prompt
    delay and delayed cell width are both 20 ns. The choice of these two
    defaults has yet to be measured.
    """
    basis: ShowerBasis = field(default_factory=ShowerBasis)
    prompt: PromptConfig = field(default_factory=_default_prompt)
    frequency_nodes: int = 65
    band_rank: int = 3
    fold_subdivide: int = 1
    predictor_cell_m: float = 2.0
    predictor_safety: float = 2.0
    prompt_delay_ns: float = 20.0
    delayed_cell_ns: float = 20.0
    ring: RingConfig = field(default_factory=RingConfig)
    cells: EmissionCells | None = field(default_factory=EmissionCells)
    nodes: NodeConfig | None = None

    def __post_init__(self) -> None:
        """Check the route-specific settings."""
        if self.basis.track_uid is not None or self.basis.apply_tolerance_pe:
            raise ValueError("the shower route uses neither a track UID nor pair tolerance")
        if not 1 <= int(self.band_rank) <= 9 or int(self.fold_subdivide) < 1:
            raise ValueError("band_rank must lie in 1..9 and fold_subdivide be positive")
        if (not self.predictor_safety >= 1 or not self.predictor_cell_m > 0
                or not self.prompt_delay_ns >= 0 or not self.delayed_cell_ns > 0):
            raise ValueError("predictor_safety >= 1 and positive predictor/delay cells required")


def prepared_route_kernel(
    kernel: TransportKernel, data: ShowerData | MuonData, *, cache_directory: str | Path,
    omega_per_ns: np.ndarray = FREQUENCIES_PER_NS,
    readout_omega_per_ns: np.ndarray = READOUT_PER_NS,
) -> TransportKernel:
    """Bind the manifest settings and the frequency grids of a prepared route.

    Parameters
    ----------
    kernel : TransportKernel
        Kernel supplying the medium, detector, time bins and thresholds.
    data : ShowerData or MuonData
        Manifest of prepared tables and solver settings.
    cache_directory : str or Path
        Cache path in the representation used by the calling route.
    omega_per_ns, readout_omega_per_ns : arrays
        The table and readout frequencies in rad/ns; by default the shower grids.

    Returns
    -------
    TransportKernel
        A kernel attached to the prepared cache, with the original reused
        when its settings already match.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> data = ShowerData(Path("rte"), Path("ge2"))
    >>> kernel = example_kernel([[3., 0., 0.]])
    >>> prepared_route_kernel(kernel, data, cache_directory=data.rte_cache).config.cache_policy
    'require'
    """
    from ..transport import kernel_on_prepared_cache

    return kernel_on_prepared_cache(
        kernel, data.kernel_settings, cache_directory=cache_directory,
        omega_per_ns=omega_per_ns, readout_omega_per_ns=readout_omega_per_ns)


def shower_kernel(kernel: TransportKernel, data: ShowerData) -> TransportKernel:
    """Kernel on the prepared cache with the shower route's frequency grids.

    The given kernel is reused when it already matches; otherwise a sibling
    keeps its medium, detector, bins and threshold (cache policy 'require').

    Parameters
    ----------
    kernel : TransportKernel
        Kernel supplying the medium, detector and clock.
    data : ShowerData
        Prepared shower tables and solver settings.

    Returns
    -------
    TransportKernel
        The kernel bound to the shower data.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> data = ShowerData(Path("rte"), Path("ge2"))
    >>> kernel = shower_kernel(example_kernel([[3., 0., 0.]]), data)
    >>> shower_kernel(kernel, data) is kernel
    True
    """
    return prepared_route_kernel(kernel, data, cache_directory=str(data.rte_cache))


class ShowerTransport:
    """Transport for shower events on one detector.

    ``data`` is a :class:`ShowerData`, a manifest path, or None to search
    next to the kernel's cache. The >=2 pack is memory-mapped and folded onto
    the node bands once (or a prepared fold is loaded); numba compiles its
    kernels once per installation. ``threads`` limits numba threads per event.
    """

    def __init__(self, kernel: TransportKernel, data: ShowerData | str | Path | None = None, *,
                 config: ShowerConfig | None = None, threads: int | None = None) -> None:
        """Find the tables and build the route kernel; tables open on first use."""
        if data is None:
            data = ShowerData.find(kernel.config.cache_directory)
        elif not isinstance(data, ShowerData):
            data = ShowerData.load(data)
        self.data = data
        self.kernel = shower_kernel(kernel, data)
        self.config = config or ShowerConfig()
        self.threads = threads
        self._tables = None
        self._compiled = {}

    def tables(self) -> dict:
        """Open the >=2 pack and the band fold once.

        Returns
        -------
        dict
            The store, its wavelength fold, the folded pack and preparation time.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory)
        ...     route = ShowerTransport(example_kernel([[3., 0., 0.]]),
        ...                             ShowerData(path / "rte", path / "ge2"))
        ...     route.tables()  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        FileNotFoundError: ...
        """

        if self._tables is None:
            from ..band_fold import load_folded
            store = self.kernel.ge2_kernel_store(str(self.data.ge2_pack))
            rank, subdivide = int(self.config.band_rank), int(self.config.fold_subdivide)
            indices = frequency_indices(self.kernel.config.omega_per_ns, self.config.frequency_nodes)
            folded = None
            path = self.data.ge2_band_fold
            if path is not None and Path(path).exists():
                # A prepared fold of another rank, subdivision or frequency set
                # is not this route's; it is then folded in memory.
                prepared = load_folded(path)
                omega = self.kernel.config.omega_per_ns[indices]
                if (prepared["band_fold"]["rank"] == rank
                        and self.kernel.bundle_matches(prepared)
                        and int(prepared.get("subdivide", 1)) == subdivide
                        and prepared["omega"].shape == omega.shape
                        and np.allclose(prepared["omega"], omega, rtol=0, atol=1e-12)):
                    folded = prepared
            if folded is None:
                fold = BandFold.of(self.kernel, rank=rank)
            else:
                bands = folded["band_fold"]["bands"]
                if max(bands) >= len(self.kernel.wavelength.wavelength_nm):
                    raise ValueError(f"{path} was folded for other wavelength nodes")
                fold = BandFold.of(self.kernel, rank=rank, bands=bands)
                stored = folded["band_fold"]["worst_residual_design"]
                if not np.isclose(fold.metadata()["worst_residual_design"], stored,
                                  rtol=1e-9, atol=0):
                    raise ValueError(f"{path} was folded for another medium or detector")
            began = perf_counter()
            if folded is None:
                folded = fold_bundle(store.bundle(self.kernel, indices), fold, subdivide=subdivide)
            self._tables = dict(store=store, fold=fold, folded=folded,
                                fold_seconds=perf_counter() - began)
        return self._tables

    def __call__(self, source: object, *, progress: object = None, time_origin_ns: ArrayLike | None = None,
                 selection_extra_charge: ArrayLike | None = None,
                 receivers: ArrayLike | None = None) -> HybridTransportResponse:
        """Response for one event (``HybridTransportResponse``).

        For events with several sources (:mod:`lighthit.event`):
        ``time_origin_ns`` is a common per-OM clock, ``selection_extra_charge``
        the light of the other sources added to every threshold decision, and
        ``receivers`` restricts the calculation to those OMs (all computed in
        full, threshold zero); the response then covers only ``receivers``.

        Returns
        -------
        HybridTransportResponse
            Charges and relative time bins by OM and scattering order.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel, example_step
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory)
        ...     route = ShowerTransport(example_kernel([[3., 0., 0.]]),
        ...                             ShowerData(path / "rte", path / "ge2"))
        ...     route(example_step())  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        FileNotFoundError: ...
        """

        from ..transport import detail_threshold
        options = dict(time_origin_ns=time_origin_ns,
                       selection_extra_charge=selection_extra_charge, receivers=receivers)
        with detail_threshold(self.kernel) as detail:
            return detail.report(self._threaded(source, options), selection_extra_charge)

    def _threaded(self, source, options):
        """``_event`` with this route's thread setting."""
        if self.threads is not None:
            import numba
            previous = numba.get_num_threads()
            numba.set_num_threads(max(1, min(int(self.threads), numba.config.NUMBA_NUM_THREADS)))
            try:
                return self._event(source, **options)
            finally:
                numba.set_num_threads(previous)
        return self._event(source, **options)

    def _event(self, source, *, time_origin_ns=None, selection_extra_charge=None, receivers=None):
        """One event with the current thread setting."""
        tables = self.tables()
        kernel = self.kernel
        if receivers is not None:
            from ..muon.universal_primary import subset_kernel
            kernel = subset_kernel(kernel, receivers)
            kernel.config = replace(kernel.config, threshold_pe=0.)
            from ..streamed import StreamedShower
            if isinstance(source, StreamedShower):
                source = source.restricted(receivers)
        response = transport_shower(kernel, source, config=self.config,
                                    store=tables["store"], fold=tables["fold"],
                                    folded=tables["folded"], time_origin_ns=time_origin_ns,
                                    selection_extra_charge=selection_extra_charge,
                                    compiled=self._compiled)
        response.metadata["shower_data"] = str(self.data.manifest)
        response.metadata["route"] = "lighthit.shower"
        response.metadata["fold_prepare_seconds"] = tables["fold_seconds"]
        return response


class Order0Nodes(NamedTuple):
    """Elements of the direct ring and the node-fit metadata."""

    elements: SpectralLightElements
    metadata: dict


def order0_nodes(kernel: TransportKernel, steps: SpectralLightElements, config: NodeConfig) -> Order0Nodes:
    r"""Node elements of the direct ring, with times moved along the cone.

    The time shift in :func:`lighthit.shower_nodes.shower_nodes` uses the mean
    group index :math:`\sum_b w_b n_{g,b}/\sum_b w_b` of the detected spectrum.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector and wavelength quadrature.
    steps : SpectralLightElements
        Original shower steps.
    config : NodeConfig
        Axial node basis and criteria for keeping the original steps.

    Returns
    -------
    Order0Nodes
        Node elements plus the retained steps, and the fit metadata.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel, example_step
    >>> result = order0_nodes(example_kernel([[30., 0., 0.]]), example_step(), NodeConfig())
    >>> result.metadata["steps"]
    1
    """
    spectrum = detected_spectrum(kernel)
    group = np.asarray(kernel.medium.sample(spectrum.wavelength_nm)["group_index"], float)
    nodes, info = shower_nodes(
        steps, group_index=float(spectrum.weight @ group / spectrum.weight.sum()), config=config,
        receivers_m=kernel.detector.positions_m)
    return Order0Nodes(nodes, dict(info, config={name: value for name, value in asdict(config).items()
                                                if name != "basis"}, basis=config.basis.name))


@dataclass(frozen=True)
class _ShowerLight:
    """Radiating steps, scattering elements and the source seen by the pencils."""

    steps: SpectralLightElements
    elements: SpectralLightElements
    prompt_source: object
    cell_info: dict | None
    original_coefficient: float
    sample: dict
    wavelengths_nm: np.ndarray
    max_phase: float
    streamed: bool


@dataclass(frozen=True)
class _ShowerTables:
    """Folded kernels at the transport frequencies and at zero frequency."""

    store: Ge2KernelStore
    indices: np.ndarray
    omega: np.ndarray
    output_omega: np.ndarray
    fold: BandFold
    folded: dict
    zero: dict


@dataclass(frozen=True)
class _Receivers:
    """OM geometry and the radial interval supported by the folded sums."""

    positions_m: np.ndarray
    look_directions: np.ndarray
    area_m2: np.ndarray
    alpha: np.ndarray
    radial_window_m: tuple[float, float]
    threshold_pe: float
    extra_charge_pe: np.ndarray

    def apply(self, folded, sources, rows):
        """Sum one folded source on the selected OMs."""
        return apply_folded(
            folded, sources, receivers_m=self.positions_m[rows],
            look_directions=self.look_directions[rows], alpha=self.alpha,
            area_m2=self.area_m2[rows], radial_window_m=self.radial_window_m)


@dataclass(frozen=True)
class _Clock:
    """Per-OM origins and common relative bin edges."""

    origins_ns: np.ndarray
    edges_ns: np.ndarray
    local: bool
    supplied: bool
    pass_to_prompt: bool

    @property
    def prompt_origins_ns(self):
        """Explicit origins when source geometry cannot supply the clock."""
        return self.origins_ns if self.pass_to_prompt else None


@dataclass(frozen=True)
class _ShowerSetup:
    """The radiating source and the receivers' tables and clocks."""

    light: _ShowerLight
    receivers: _Receivers
    tables: _ShowerTables
    clock: _Clock
    began: float
    cpu_began: float


@dataclass(frozen=True)
class _DirectLight:
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class _ShiftedSource:
    shift_ns: float
    points: list[AxialSource]


@dataclass(frozen=True)
class _FoldedSource:
    prompt: list[AxialSource]
    delayed_zero: list[AxialSource] | None
    delayed: list[_ShiftedSource]


@dataclass(frozen=True)
class _RadialScreen:
    used: np.ndarray
    far: np.ndarray
    near: np.ndarray
    tail_pe: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class _ChargePrediction:
    prompt_pe: np.ndarray
    delayed_pe: np.ndarray
    point_count: int
    reachable: np.ndarray


@dataclass(frozen=True)
class _ScatteringSource:
    """Axial sources and their per-OM reach and predicted charge."""

    node_light: _DelayedLight
    radial: _RadialScreen
    prediction: _ChargePrediction


@dataclass(frozen=True)
class _Scattering:
    """All-order charges and the multiple-scattering spectrum of selected OMs."""

    charge_pe: np.ndarray
    active: np.ndarray
    spectrum: np.ndarray
    delayed: list[_ShiftedSpectrum]
    fallback: bool
    level: np.ndarray
    predictor_metadata: dict


@dataclass(frozen=True)
class _ShiftedSpectrum:
    shift_ns: float
    values: np.ndarray


# Warm CPU for a 10 GeV electron: 3.7 s on steps, 3.5 s with order-0 nodes.
# NUMBA_NUM_THREADS=4 python scripts/shower_nodes/compare_route.py 10 1
def transport_shower(
    kernel: TransportKernel, source: object, *, config: ShowerConfig | None = None,
    store: Ge2KernelStore | None = None, fold: BandFold | None = None,
    folded: dict | None = None, time_origin_ns: ArrayLike | None = None,
    selection_extra_charge: ArrayLike | None = None, compiled: dict | None = None,
) -> HybridTransportResponse:
    """Calculate the order-resolved response of one shower.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, optical modules and relative time bins.
    source : object
        Shower accepted by the kernel, or a streamed shower with its direct light.
    config : ShowerConfig, optional
        Source compression and transport settings. Defaults to ``ShowerConfig()``.
    store : Ge2KernelStore, optional
        Defaults to ``kernel.ge2_kernel_store()``.
    fold, folded : BandFold and dict, optional
        Wavelength projection and folded kernels, built from the kernel and
        the store when omitted.
    time_origin_ns, selection_extra_charge : (M,) array, optional
        Common event clock in ns, replacing this source's per-OM origin, and
        light of other sources in pe, added to every threshold decision.
        Active OMs then refer to the event sum and all have this source's bins.
    compiled : dict, optional
        Cache of the last source's compiled node-band spectrum, independent
        of the OM subset. Reuse it with the same source and compilation
        settings.

    Returns
    -------
    HybridTransportResponse
        Charge in pe and binned charge by OM and scattering order, on the OM
        clocks. The stored spectrum contains prompt order >=2 only.

    Example
    -------
    A kernel with an order >=2 pack can be passed directly, as in
    ``notebooks/shower_route.ipynb``. The route also validates its input
    before folding the pack:

    >>> from lighthit.direct_ring import example_kernel
    >>> from dataclasses import replace
    >>> from lighthit.direct_ring import example_step
    >>> kernel = example_kernel([[3., 0., 0.]])
    >>> transport_shower(kernel=kernel, source=replace(example_step(), cone_model="frozen"), store=object())
    Traceback (most recent call last):
        ...
    ValueError: the shower route requires spectral cones (cone_model='spectral')
    """
    config = config or ShowerConfig()
    timings = {}

    # 1. Geant4 steps and their light, including the optional scattering cells.
    setup = _shower_setup(
        kernel, source, config, store=store, fold=fold, folded=folded,
        origins_ns=time_origin_ns, extra_charge=selection_extra_charge, timings=timings)

    # 2. Direct photons on the OM clock.
    direct = _direct_light(kernel, source, setup.light, clock=setup.clock, config=config, timings=timings)

    # 3. Once-scattered pencils, screened with a zero-frequency order >=2 estimate.
    axial = _scattering_source(kernel, source, setup, config=config, compiled=compiled, timings=timings)
    prompt = _first_scattering(
        kernel, setup.light, direct, prediction=axial.prediction, clock=setup.clock, receivers=setup.receivers,
        config=config, timings=timings)

    # 4. Multiple scattering on the folded bands.
    scattering = _multiple_scattering(
        direct, prompt, axial.node_light, tables=setup.tables, receivers=setup.receivers, radial=axial.radial,
        prediction=axial.prediction, config=config, timings=timings)

    # 5. Integrate all orders in the same OM bins and form the response.
    bins = _shower_bins(
        kernel, setup.light, direct, prompt=prompt, scattering=scattering, tables=setup.tables,
        clock=setup.clock, config=config, timings=timings)
    return _shower_response(
        kernel, setup, bins, direct=direct, prompt=prompt, scattering=scattering,
        axial=axial, config=config, timings=timings)


def _shower_setup(kernel, source, config, *, store, fold, folded, origins_ns, extra_charge, timings):
    """Prepare the source, folded kernels and the readout clock."""
    began, cpu_began = perf_counter(), process_time()
    light = _shower_light(kernel, source, config, timings=timings)
    receivers = _receivers(kernel, config.basis, extra_charge=extra_charge)
    tables = _shower_tables(kernel, config, store=store, fold=fold, folded=folded)
    clock = _om_clock(kernel, source, light, receivers=receivers, origins_ns=origins_ns)
    timings["setup_seconds"] = perf_counter() - began
    return _ShowerSetup(light=light, receivers=receivers, tables=tables, clock=clock,
                        began=began, cpu_began=cpu_began)


def _shower_light(kernel, source, config, *, timings):
    """Keep steps with an open cone and prepare the light seen by both scattered orders."""
    from ..streamed import StreamedShower

    streamed = isinstance(source, StreamedShower)
    steps = source.elements if streamed else kernel.source_elements(source)
    if steps.cone_model != "spectral":
        raise ValueError("the shower route requires spectral cones (cone_model='spectral')")
    wavelengths_nm = np.asarray(kernel.wavelength.wavelength_nm, float)
    sample = kernel.medium.sample(wavelengths_nm)
    max_phase = float(np.max(sample["phase_index"]))
    valid = steps.beta * max_phase > 1
    if not np.any(valid):
        raise ValueError("source is below Cherenkov threshold over the wavelength range")
    original_coefficient = (source.original_coefficient if streamed
                            else float(steps.coefficient0.sum()))
    if not np.all(valid):
        steps = steps.subset(valid)
    require_ring(kernel)
    elements, prompt_source, cell_info = steps, source, None
    if streamed:
        prompt_source = steps
        cell_info = dict(source.info, used=True)
    elif config.cells is not None:
        stage = perf_counter()
        merged, cell_info = merge(steps, config.cells)
        cell_info["used"] = bool(len(merged) * float(config.cells.min_reduction) <= len(steps))
        if cell_info["used"]:
            elements = prompt_source = merged
        timings["cells_seconds"] = perf_counter() - stage
    return _ShowerLight(
        steps=steps, elements=elements, prompt_source=prompt_source, cell_info=cell_info,
        original_coefficient=original_coefficient, sample=sample, wavelengths_nm=wavelengths_nm,
        max_phase=max_phase, streamed=streamed)


def _receivers(kernel, basis, *, extra_charge):
    """OM geometry and nonnegative charge of the other sources in the event."""
    positions = np.asarray(kernel.detector.positions_m, float)
    extra = (np.zeros(len(positions)) if extra_charge is None
             else np.maximum(np.asarray(extra_charge, float), 0.0))
    if extra.shape != (len(positions),) or not np.isfinite(extra).all():
        raise ValueError("selection_extra_charge must hold one finite value per OM")
    low, cache_high = kernel.config.radial_range_m
    high = cache_high if basis.radial_high_m is None else basis.radial_high_m
    return _Receivers(
        positions_m=positions, look_directions=np.ascontiguousarray(-kernel.detector.orientations, float),
        area_m2=np.asarray(kernel.detector.effective_area_m2, float),
        alpha=np.ascontiguousarray(kernel.acceptance()["alpha"], float), radial_window_m=(low, high),
        threshold_pe=float(kernel.config.threshold_pe), extra_charge_pe=extra)


def _shower_tables(kernel, config, *, store, fold, folded):
    """Select the route frequencies and the matching folded kernels."""
    store = kernel.ge2_kernel_store() if store is None else store
    indices = frequency_indices(kernel.config.omega_per_ns, config.frequency_nodes)
    omega = kernel.config.omega_per_ns[indices]
    if omega[0] != 0.0:
        raise ValueError("the shower route needs omega = 0 in its frequency set")
    output_omega = (kernel.config.readout_omega_per_ns
                    if kernel.config.readout_omega_per_ns is not None else omega)
    if fold is None:
        fold = BandFold.of(kernel, rank=int(config.band_rank))
    if folded is None:
        folded = fold_bundle(store.bundle(kernel, indices), fold, subdivide=int(config.fold_subdivide))
    if not np.allclose(folded["omega"], omega, rtol=0, atol=1e-12):
        raise ValueError("folded >=2 kernels and route frequencies differ")
    return _ShowerTables(store=store, indices=indices, omega=omega, output_omega=output_omega,
                         fold=fold, folded=folded, zero=zero_frequency(folded))


def _om_clock(kernel, source, light, *, receivers, origins_ns):
    """Take the earliest arrival of the steps, or use the common event clock."""
    edges = np.asarray(kernel.config.relative_time_edges_ns, float)
    fastest = float(np.min(light.sample["group_index"]))
    if light.streamed:
        origins = np.asarray(source.time_origin_ns if origins_ns is None else origins_ns, float)
        local = True
    elif origins_ns is not None:
        origins = np.asarray(origins_ns, float)
        if origins.shape != (len(receivers.positions_m),) or not np.isfinite(origins).all():
            raise ValueError("time_origin_ns must hold one finite origin per OM")
        local = True
    else:
        readout = readout_origins(
            light.steps, receivers.positions_m, group_index=fastest,
            radial_high_m=receivers.radial_window_m[1], relative_time_edges_ns=kernel.config.relative_time_edges_ns)
        origins, local = readout.time_origin_ns, readout.local
    return _Clock(origins_ns=origins, edges_ns=edges, local=local, supplied=origins_ns is not None,
                  pass_to_prompt=local or light.prompt_source is not source)


def _direct_light(kernel, source, light, *, clock, config, timings):
    """Direct ring on the steps or GO1 nodes, or the stored ring of a streamed shower."""
    if light.streamed:
        charge, bins = source.direct(clock.origins_ns, kernel.config.relative_time_edges_ns)
        info = dict(method="direct ring: central ray times the cap of the OM sphere "
                           "(filled while the steps were made)",
                    elements=source.info["ring_steps"], pairs=source.info["pairs"],
                    om_tests=source.info["om_tests"],
                    pair_tolerance_pe=float(config.ring.pair_tolerance_pe),
                    skipped_bound_max_pe=source.info["skipped_bound_max_pe"],
                    skipped_bound_sum_pe=source.info["skipped_bound_sum_pe"])
        return _DirectLight(charge, bins, info)

    elements, node_info = light.steps, None
    if config.nodes is not None:
        stage = perf_counter()
        elements, node_info = order0_nodes(kernel, light.steps, config.nodes)
        timings["nodes_seconds"] = perf_counter() - stage
    stage = perf_counter()
    charge, bins, info = direct_ring(
        kernel=kernel, source=elements, time_origin_ns=clock.origins_ns,
        relative_edges_ns=clock.edges_ns, config=config.ring)
    if node_info is not None:
        info = dict(info, nodes=node_info)
    timings["direct_ring_seconds"] = perf_counter() - stage
    return _DirectLight(charge, bins, info)


def _compile_part(kernel, elements, mask, *, phase_index, frequencies, basis, fold):
    """Project the selected elements onto the axial basis in the node bands."""
    part = elements if np.all(mask) else elements.subset(mask)
    reference = part.field(0, phase_index=phase_index)
    return node_sources(kernel, part, basis=basis, fold=fold, omega_per_ns=frequencies,
                        frame=AxisFrame.of(reference))


def _node_band_light(kernel, source, light, *, config, tables, clock, compiled, timings):
    """Compile or reuse separate prompt and delayed spectra on the folded bands."""
    stage = perf_counter()
    group_index_max = float(np.max(light.sample["group_index"]))
    delays = delay_groups(
        light.elements, prompt_delay_ns=float(config.prompt_delay_ns), cell_ns=float(config.delayed_cell_ns),
        window_end_ns=float(clock.edges_ns[-1]), group_index_max=group_index_max)
    omega = tables.omega
    fold = tables.fold
    # The axial fields depend on the source, its cell merge and the chosen bands.
    bands = list(fold.bands)
    wavelength_nm = np.asarray(kernel.wavelength.wavelength_nm)
    key = (fold.bands, tuple(wavelength_nm[bands]), tuple(fold.phase_index[bands]), tuple(fold.scale[bands]),
           config.basis, config.cells, tuple(omega), kernel.config.source_degree,
           kernel.config.azimuthal_degree, light.max_phase, group_index_max,
           config.prompt_delay_ns, config.delayed_cell_ns, float(clock.edges_ns[-1]))
    if compiled is not None and compiled.get("source") is source and compiled.get("key") == key:
        node_light = compiled["sources"]
    else:
        options = dict(phase_index=light.max_phase, basis=config.basis, fold=fold)
        prompt = _compile_part(kernel, light.elements, delays.prompt, frequencies=omega, **options)
        late = ~delays.prompt
        delayed_zero = (_compile_part(kernel, light.elements, late, frequencies=omega[:1], **options)
                        if np.any(late) else None)
        delayed = [_ShiftedSource(group.shift_ns, _compile_part(
            kernel, light.elements, group.mask, frequencies=omega, **options)) for group in delays.delayed]
        node_light = _FoldedSource(prompt, delayed_zero, delayed)
        if compiled is not None:
            compiled.clear()
            compiled.update(source=source, key=key, sources=node_light)
    timings["compile_seconds"] = perf_counter() - stage
    return _DelayedLight(node_light, delays)


@dataclass(frozen=True)
class _DelayedLight:
    source: _FoldedSource
    groups: DelayGroups


def _radial_screen(kernel, light, node_light, *, tables, receivers, basis):
    """Count supported pairs and bound the charge beyond the radial window."""
    size = len(receivers.positions_m)
    used = np.zeros(size, np.int64)
    far = np.zeros(size, np.int64)
    tail = np.zeros(size)
    near = np.zeros(size, bool)
    attenuation = spectral_attenuation(kernel)
    efficiency = np.asarray(kernel.detector.spectral_weight(light.wavelengths_nm), float)
    fold = tables.fold
    weight_ratio = float(np.sum(fold.scale) / np.sum(fold.scale[list(fold.bands)]))
    source = node_light.source
    groups = [source.prompt] + ([source.delayed_zero] if source.delayed_zero is not None else [])
    for group in groups:
        for band, item in zip(fold.bands, group):
            photons = np.sqrt(4 * np.pi) * np.abs(item.channels[:, 0, 0]) / efficiency[band]
            window = radial_window_counts(
                kernel, points_m=item.points_m(), photons=photons, receivers_m=receivers.positions_m,
                radial_window_m=receivers.radial_window_m, attenuation=attenuation,
                efficiency=float(efficiency[band]))
            # Pairs below the lower radius are added by the near-field integral.
            near |= np.asarray(window.near) > 0
            used = np.maximum(used, window.used)
            far = np.maximum(far, window.far)
            tail += weight_ratio * window.tail_pe
    metadata = screen_radial_tail(tail, basis, receivers.radial_window_m[1])
    return _RadialScreen(used=used, far=far, near=near, tail_pe=tail, metadata=metadata)


def _zero_charge(receivers, folded, sources, *, rows):
    """Real zero-frequency charge in pe at the given receiver rows."""
    charge = np.zeros(len(receivers.positions_m))
    if len(rows):
        charge[rows] = receivers.apply(folded, sources, rows)[0].real
    return charge


def _predict_charge(node_light, radial, tables, *, receivers, config):
    """Predict prompt charge from collapsed points and sum the delayed charge exactly."""
    from .ge2 import collapse

    reach = np.flatnonzero(radial.used > 0)
    source = node_light.source
    collapsed = collapse(source.prompt, float(config.predictor_cell_m))
    predicted = _zero_charge(receivers, tables.zero, collapsed, rows=reach)
    late_charge = np.zeros(len(receivers.positions_m))
    if source.delayed_zero is not None and len(reach):
        late_charge = _zero_charge(receivers, tables.zero, source.delayed_zero, rows=reach)
    return _ChargePrediction(prompt_pe=predicted, delayed_pe=late_charge,
                             point_count=len(collapsed[0].z_m), reachable=reach)


def _scattering_source(kernel, source, setup, *, config, compiled, timings):
    """Compile the axial sources and predict their zero-frequency OM charge."""
    node_light = _node_band_light(
        kernel, source, setup.light, config=config, tables=setup.tables, clock=setup.clock,
        compiled=compiled, timings=timings)
    stage = perf_counter()
    radial = _radial_screen(
        kernel, setup.light, node_light, tables=setup.tables, receivers=setup.receivers, basis=config.basis)
    prediction = _predict_charge(
        node_light, radial, setup.tables, receivers=setup.receivers, config=config)
    timings["predict_seconds"] = perf_counter() - stage
    return _ScatteringSource(node_light, radial, prediction)


def _prompt_config(config):
    """The pencil solver handles the once-scattered light."""
    return replace(config.prompt, ballistic_method="external")


def _first_scattering(kernel, light, direct, *, prediction, clock, receivers, config, timings):
    """Transport the pencils using an upper estimate of the other orders for selection."""
    stage = perf_counter()
    prompt = kernel.transport_prompt(
        light.prompt_source, _prompt_config(config),
        selection_extra_charge=(float(config.predictor_safety) * np.abs(prediction.prompt_pe)
                                + np.abs(prediction.delayed_pe) + receivers.extra_charge_pe
                                + direct.charge_pe),
        time_origin_ns=clock.prompt_origins_ns)
    timings["prompt_seconds"] = perf_counter() - stage
    if not np.array_equal(prompt.relative_time_edges_ns, kernel.config.relative_time_edges_ns):
        raise ValueError("prompt and RTE time-bin edges differ")
    if not np.allclose(prompt.time_origin_ns, clock.origins_ns, rtol=0, atol=1e-10):
        raise ValueError("prompt and RTE time origins differ")
    return prompt


@dataclass(frozen=True)
class _ChargeSelection:
    charge_pe: np.ndarray
    active: np.ndarray
    fallback: bool
    level: np.ndarray
    metadata: dict


def _charge_selection(direct, prompt, sources, *, radial, receivers, prediction, tables, config):
    """Refine the zero-frequency charge where the activity decision needs it."""
    used = radial.used > 0
    threshold = receivers.threshold_pe
    extra = receivers.extra_charge_pe
    safety = float(config.predictor_safety)
    predicted = prediction.prompt_pe
    late_charge = prediction.delayed_pe

    charge = np.zeros((len(receivers.positions_m), 3))
    charge[:, :2] = prompt.charge_orders_pe
    charge[:, 0] = direct.charge_pe
    prompt_charge = charge[:, :2].sum(axis=1)
    computable = used | (prompt.charge_pe > 0) | (charge[:, 0] > 0)
    candidate = used & (prompt_charge + safety * np.abs(predicted) + late_charge + extra >= threshold)
    if threshold == 0:
        candidate = used
    zero_sources = [replace(item, channels=np.ascontiguousarray(item.channels[:, :, :1]))
                    for item in sources]
    level = np.where(used, 1, 0).astype(np.int8)
    exact_charge = _zero_charge(receivers, tables.zero, zero_sources, rows=np.flatnonzero(candidate))
    ratio = np.abs(exact_charge[candidate]) / np.maximum(np.abs(predicted[candidate]), 1e-300)
    fallback = bool(np.any(np.abs(exact_charge[candidate]) > safety * np.abs(predicted[candidate])))
    if fallback:
        # The prediction failed its own margin: recompute every reachable charge.
        candidate = used
        exact_charge = _zero_charge(receivers, tables.zero, zero_sources, rows=np.flatnonzero(candidate))
    charge[:, 2] = predicted + late_charge
    charge[candidate, 2] = exact_charge[candidate] + late_charge[candidate]
    level[candidate] = 2
    active = computable & (charge.sum(axis=1) + extra >= threshold)
    if threshold == 0:
        active = computable
    if np.any(active & (level == 1)):
        raise RuntimeError("an OM was activated by a predicted >=2 charge")
    if not np.all(prompt.active[active]) and not fallback:
        raise RuntimeError("prompt bins are missing for an active OM")
    metadata = dict(
        points=int(prediction.point_count), cell_m=float(config.predictor_cell_m),
        safety=safety, candidates=int(candidate.sum()), reachable=int(len(prediction.reachable)),
        fallback_to_exact=fallback, exact_over_prediction_max=float(ratio.max(initial=0.0)),
        exact_over_prediction_min=float(ratio.min(initial=np.inf)) if len(ratio) else None)
    return _ChargeSelection(charge_pe=charge, active=active, fallback=fallback, level=level,
                            metadata=metadata)


def _folded_spectrum(receivers, tables, points, *, rows):
    """Absolute-clock spectrum of one source group on the active OMs."""
    spectrum = np.zeros((len(tables.omega), len(receivers.positions_m)), complex)
    if len(rows):
        spectrum[:, rows] = receivers.apply(tables.folded, points, rows)
    return spectrum


def _multiple_scattering(direct, prompt, node_light, *, tables, receivers, radial, prediction, config, timings):
    """Integrate the folded bands at all frequencies wherever bins are needed."""
    stage = perf_counter()
    source = node_light.source
    selected = _charge_selection(direct, prompt, source.prompt, radial=radial, receivers=receivers,
                                 prediction=prediction, tables=tables, config=config)
    timings["zero_exact_seconds"] = perf_counter() - stage

    stage = perf_counter()
    rows = np.flatnonzero(selected.active & (radial.used > 0))
    spectrum = _folded_spectrum(receivers, tables, source.prompt, rows=rows)
    timings["prompt_full_apply_seconds"] = perf_counter() - stage
    delayed = [_ShiftedSpectrum(group.shift_ns, _folded_spectrum(
        receivers, tables, group.points, rows=rows)) for group in source.delayed]
    timings["full_apply_seconds"] = perf_counter() - stage
    # Delayed light enters the charge and bins. The stored spectrum holds prompt light.
    spectrum[0] = selected.charge_pe[:, 2] - prediction.delayed_pe
    return _Scattering(
        charge_pe=selected.charge_pe, active=selected.active, spectrum=spectrum, delayed=delayed,
        fallback=selected.fallback, level=selected.level, predictor_metadata=selected.metadata)


def _relative_spectrum(spectrum, origins_ns, tables):
    r"""Demodulate by `\exp(-i\omega O)` before interpolating onto the readout grid."""
    omega, output_omega = tables.omega, tables.output_omega
    relative = spectrum * np.exp(-1j * omega[:, None] * origins_ns[None, :])
    if len(omega) != len(output_omega):
        from scipy.interpolate import CubicSpline

        relative = (CubicSpline(omega, relative.real, axis=0)(output_omega)
                    + 1j * CubicSpline(omega, relative.imag, axis=0)(output_omega))
    return relative


def _shower_bins(kernel, light, direct, *, prompt, scattering, tables, clock, config, timings):
    """Read the direct, first and multiple-scattering light on common relative edges."""
    stage = perf_counter()
    active = scattering.active
    if scattering.fallback and not np.all(prompt.computed[active]):
        raise ValueError("prompt did not compute every active OM")
    edges = kernel.config.relative_time_edges_ns
    components = np.zeros((len(active), len(edges) - 1, 3))
    if np.any(active):
        if not np.all(prompt.active[active]):
            # The fallback can activate an OM whose pencil bins were screened out.
            prompt = kernel.transport_prompt(
                light.prompt_source, replace(_prompt_config(config), screen=False),
                compute_bins_for_all=True, time_origin_ns=clock.prompt_origins_ns)
        components[active, :, :2] = prompt.bins_orders_pe[active]
        components[active, :, 0] = direct.bins_pe[active]
        origins_ns = clock.origins_ns[active]
        relative = _relative_spectrum(scattering.spectrum[:, active], origins_ns, tables)
        components[active, :, 2] = inverse_bins(tables.output_omega, relative, edges)
        for group in scattering.delayed:
            # Shift the origin and the edges together, an exact change of clock.
            relative = _relative_spectrum(group.values[:, active], origins_ns + group.shift_ns, tables)
            components[active, :, 2] += inverse_bins(tables.output_omega, relative, clock.edges_ns - group.shift_ns)
    timings["readout_seconds"] = perf_counter() - stage
    return components


def _shower_response(kernel, setup, bins, *, direct, prompt, scattering, axial, config, timings):
    """Build the response and add the contribution inside the table's lower radius."""
    from ..transport import HybridTransportResponse

    light, tables, clock = setup.light, setup.tables, setup.clock
    timings.update(elapsed_seconds=perf_counter() - setup.began, cpu_seconds=process_time() - setup.cpu_began)
    metadata = _response_metadata(
        light, direct, prompt, scattering=scattering, tables=tables, clock=clock, config=config,
        receivers=setup.receivers, radial=axial.radial, node_light=axial.node_light,
        prediction=axial.prediction, timings=timings)
    response = HybridTransportResponse(
        detector=kernel.detector, omega_per_ns=tables.omega.copy(),
        relative_time_edges_ns=kernel.config.relative_time_edges_ns.copy(),
        spectrum_ge2_pe=scattering.spectrum, components_pe=bins, charge_components_pe=scattering.charge_pe,
        time_origin_ns=clock.origins_ns, active=scattering.active, method="shower", metadata=metadata)
    if np.any(axial.radial.near):
        from ..near_field import add_near_field

        add_near_field(response=response, kernel=kernel, source=light.elements,
                       bundle=tables.store.bundle(kernel, tables.indices), label="shower")
    return response


def _response_metadata(light, direct, prompt, *, scattering, tables, clock, config, receivers,
                       radial, node_light, prediction, timings):
    """Record the approximations, OM selection and numerical work of the response."""
    elapsed = timings["elapsed_seconds"]
    return {
        "route": "lighthit.shower", "timings": timings,
        "direct": dict(direct.metadata, ring=asdict(config.ring)),
        "emission_cells": light.cell_info,
        "prompt_timings": prompt.metadata.get("timings"),
        "elapsed_seconds": elapsed, "prompt_elapsed_seconds": timings["prompt_seconds"],
        "rte_elapsed_seconds": elapsed - timings["prompt_seconds"],
        "ge2_source": "axial-slice shower basis compiled in the band-fold node bands (axis stencils)",
        "ge2_basis": asdict(config.basis), "band_fold": tables.fold.metadata(), "radial_tail": radial.metadata,
        "band_fold_subdivide": int(tables.folded.get("subdivide", 1)),
        "band_fold_source_residual": tables.fold.source_residual(
            light.elements.beta, light.elements.coefficient0
            * np.clip(1 - 1 / (light.elements.beta * light.max_phase) ** 2, 0, None)),
        "ge2_points": [len(item.z_m) for item in node_light.source.prompt],
        "delayed_light": {"prompt_delay_ns": float(config.prompt_delay_ns),
                          "groups_in_window": len(node_light.source.delayed),
                          "steps_in_window_groups": int(sum(int(group.mask.sum())
                                                            for group in node_light.groups.delayed)),
                          "steps_beyond_window": int(node_light.groups.beyond.sum()),
                          "delayed_charge_pe": float(prediction.delayed_pe.sum()),
                          "stored_spectrum": "prompt steps only (delayed light in charge and bins)"},
        "ge2_charge_level": scattering.level.tolist(),
        "ge2_charge_level_legend": {"0": "outside the cache window", "1": "predicted (inactive)",
                                    "2": "exact basis charge"},
        "ge2_predictor": scattering.predictor_metadata,
        "radial_window_m": [float(radius) for radius in receivers.radial_window_m],
        "radial_windowed_modules": int(np.count_nonzero(radial.far)),
        "radial_tail_estimate_max_pe": float(radial.tail_pe.max(initial=0.0)),
        "time_origin": ("supplied event clock" if clock.supplied else
                        "streamed event clock (earliest arrival on the provisional bin grid)"
                        if light.streamed else
                        "earliest local segment and fastest group flight"
                        if clock.local else "earliest element start and fastest group flight"),
        "selection_extra_charge_pe": float(receivers.extra_charge_pe.sum()),
        "source_elements": len(light.elements),
        "source_coefficient_fraction_dropped": 1 - float(light.elements.coefficient0.sum()) / light.original_coefficient,
        "active_modules": int(scattering.active.sum()), "threshold_pe": receivers.threshold_pe,
        "cone_model": "spectral", "spectrum_computed_orders": [2],
        "frequency_nodes_computed": len(tables.omega), "frequency_nodes_readout": len(tables.output_omega),
        "frequency_interpolation": "cubic after OM time-origin demodulation",
        "prompt_bins": "orders 0 and 1 integrated in physical time",
        "prompt_config": asdict(config.prompt),
        "prompt_algorithm": prompt.metadata.get("prompt_algorithm"),
        "prompt_order1_level": prompt.metadata.get("order1_level"),
        "prompt_ballistic": prompt.metadata.get("ballistic"),
        "receiver_reference_by_order": {
            "0": "first-entry",
            "1": "first-entry", ">=2": "first-entry"},
        "inactive_order1_charge_may_be_coarse": bool(np.any(
            np.asarray(prompt.metadata.get("order1_level", [])) == 1)),
    }
