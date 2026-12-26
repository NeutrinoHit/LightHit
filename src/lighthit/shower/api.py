r"""Shower events to expected photoelectrons, all scattering orders.

Why
---
Electromagnetic and hadronic showers without a dominant muon are compact
sources with many Geant4 steps. The shower route carries their light to each
optical module (OM) with a different calculation for each scattering order.
Warm CPU cost of a 10 GeV electron: 3.7 s on the original steps, 3.5 s with
order-0 nodes (``NUMBA_NUM_THREADS=4 python scripts/shower_nodes/compare_route.py 10 1``).

Notation
--------
=================================  =====================  =====================================
symbol                             code                   unit
=================================  =====================  =====================================
:math:`\beta_i`                    steps.beta             fraction of c
:math:`c_{0i}, c_{2i}`             coefficient0/2         photons nm; the light of step
                                                          :math:`i` at wavelength
                                                          :math:`\lambda` is
                                                          :math:`(c_{0i}+c_{2i}/n^2)/\lambda^2`
                                                          photons per nm of wavelength
:math:`\lambda`                    wavelength_nm          nm
:math:`n_{\rm phase}`              phase_index            1; ``max_phase`` is its maximum
                                                          over the wavelength quadrature
:math:`N_{\rm step}`               len(steps)             1
:math:`N_{\rm cell}`               len(merged)            1; emission cells of the merge
:math:`r_{\rm min}`                cells.min_reduction    1; least reduction to use cells
:math:`n_g`                        group_index            1
:math:`w_b`                        fold.scale             quadrature weight of band :math:`b`
:math:`\eta_b`                     efficiency             detected fraction of band
                                                          :math:`b`
:math:`s`                          predictor_safety       1; margin of the predictor (a
                                                          different quantity from the weight
                                                          :math:`w_b`)
:math:`Q_{jk}`                     charge_pe              pe; expected charge on OM
                                                          :math:`j` of scattering order
                                                          :math:`k`; :math:`Q_{j,\ge 2}` is
                                                          the sum of orders 2 and up
:math:`O_j`                        origins_ns             ns; clock origin of OM :math:`j`
:math:`\omega`                     omega                  rad/ns
:math:`r_{\rm low}, r_{\rm high}`  radial_window_m        m; lowest and highest source-OM
                                                          distance of the order >=2 tables
:math:`Q_{\rm thr}`                threshold_pe           pe
=================================  =====================  =====================================

Method
------
1. Keep the steps that radiate in the wavelength quadrature. Their
   Frank–Tamm light coefficients give
   :math:`(c_{0i}+c_{2i}/n_{\rm phase}^2)/\lambda^2` on an open cone,
   :math:`\beta_i n_{\rm phase} > 1`. With :math:`c_{2i} = -c_{0i}/\beta_i^2`
   this is :math:`c_{0i}\sin^2\theta_c/\lambda^2` for
   :math:`\sin^2\theta_c = 1 - 1/(\beta_i n)^2`.
   For orders 1 and >=2, merge the steps into emission cells when
   :math:`N_{\rm cell}\,r_{\rm min}\le N_{\rm step}` (the default
   reduction halves their number). A streamed source brings its own cells.
2. Order 0 uses the central ray times the solid angle of the OM sphere
   on the original steps (:mod:`lighthit.direct_ring`, docs/direct-ring.md).
   With axial nodes for order 0 (``ShowerConfig.nodes``, docs/shower-nodes.md),
   use the axial nodes and the steps they do not represent. The OM clock
   :math:`O_j` is still set by the steps.
3. Compile the order >=2 axial shower basis in the node bands, screen its
   radial reach on each OM and predict its zero-frequency charge from
   collapsed source points.
4. Order 1 uses the grouped physical-time solver with the spectral bands
   fused into one pencil set (``PromptConfig.fuse_bands``). The predicted
   order >=2 charge selects the OMs.
5. Order >=2 integrates the axial basis with band-folded RTE kernels
   (:mod:`lighthit.band_fold`). Refine the zero-frequency charge where the
   threshold decision depends on it, then compute the full spectra on the
   active OMs.
6. Integrate each order over the bins on the OM clock :math:`O_j` and add
   their charges, :math:`Q_j = Q_{j0}+Q_{j1}+Q_{j,\ge 2}`. Demodulate the
   multiple-scattering spectrum by :math:`e^{-i\omega O_j}` before readout.
7. Source points inside the lower table radius :math:`r_{\rm low}` of the
   cache add their order >=2 light to the built response by
   :func:`lighthit.near_field.add_near_field`.

The route holds the prepared tables and, on repeat calls, the compiled axial
sources for prompt and delayed multiple scattering from the same source
object. Their cache key includes the source-side settings and the window end
used to classify delayed light. These arrays describe emission independently
of OM positions and their clocks, so they can be reused for another subset of
OMs. The source and its arrays must be treated as immutable while cached.
The ring, pencils, receiver screening and folded sums are evaluated for each
call.

See docs/shower-route.md for the algorithm.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, replace
from enum import IntEnum
from functools import partial
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Callable, Iterator, NamedTuple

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
from ..readout import READOUT_PER_NS, UNIFORM_FREQUENCIES_PER_NS, inverse_bins
from ..shower_basis import ShowerBasis
from ..shower_nodes import NodeConfig, shower_nodes
from ..sources import SpectralLightElements
from .data import ShowerData
from .ge2 import DelayGroups, apply_folded, delay_groups, delayed_spectra, node_sources

if TYPE_CHECKING:
    from ..axial_source import AxialSource
    from ..ge2_kernel_store import Ge2KernelStore
    from ..muon.data import MuonData
    from ..transport import HybridTransportResponse, TransportKernel

#: Tolerances of the consistency checks. float64 rounding of times of order
#: 1e4 ns is below 1e-11 ns, of the linspace frequency nodes below 1e-15
#: rad/ns; the limits are set three to four orders above that.
ORIGIN_MATCH_NS = 1e-10
FREQUENCY_MATCH_PER_NS = 1e-12
#: Relative agreement of the stored and the recomputed fold residual.
FOLD_RESIDUAL_RTOL = 1e-9

#: Largest ``ShowerConfig.band_rank`` accepted (the number of node bands that
#: carry the order >=2 source, see :class:`lighthit.band_fold.BandFold`).
#: 9 is the largest rank of the spectral-rank study
#: (2, 4, 9 and 3 bands, ``experiments/ideas/shower-band-fold-rank.toml``); a
#: rank above the number of wavelength nodes is refused by ``BandFold.of``.
MAX_BAND_RANK = 9


def _default_prompt() -> PromptConfig:
    """Order 1 only (order 0 is the direct ring); fused bands at 96 pixels per face.

    96/192 (pixels per face / ring nodes) was more accurate than the muon
    route's 64/192 against original steps on all three controls (worst bin
    L1 3.3/2.2/3.1% and bias <= 0.6%) at about 1.4 times its order-1 cost.

    For first-entry order 1, the angular width of a pencil group is integrated
    by a cubature once its variance exceeds ``fine_covariance_tolerance = 1e-3``
    times :math:`\\theta^2 + (R/r)^2`, with :math:`\\theta` the angle of the
    group to the OM, :math:`R` the OM radius and :math:`r` its distance. A
    looser tolerance of 1/36 leaves the order 1 of every shower checked
    0.31-0.40% below the converged value (``scripts/route_speed/order1_settings.py``),
    which is why 1e-3 is used. Pencils are also summed into
    parent pixels of face 12, used for an OM beyond 25 times their angular
    spread from its cone when their children's emission times spread by at
    most 1 ns (docs/shower-route.md, Order 1 on the glass route).
    """
    return PromptConfig(ballistic_method="external", fuse_bands=True,
                        fused_pixel_face=96, fused_ring_nodes=192,
                        fine_covariance_tolerance=1e-3, fine_parent_pixel_face=12,
                        fine_parent_smoothing=25.0, fine_parent_time_spread_ns=1.0)


@dataclass(frozen=True)
class ShowerConfig:
    r"""Numerical choices of the shower route.

    The route reads each OM with the charge of order 0 and 1 and the
    zero-frequency charge of order >=2. An OM gets the exact order >=2 basis
    charge (a *candidate*) when

    .. math::
        Q_{0} + Q_{1} + s\,|\hat Q_{\ge 2}^{\rm prompt}|
        + Q_{\ge 2}^{\rm delayed} + Q_{\rm other} \ge Q_{\rm thr},

    with :math:`\hat Q` the prediction from the collapsed points,
    :math:`Q_{\rm other}` the ``selection_extra_charge`` of the other sources
    and :math:`s` = ``predictor_safety``. Threshold 0 selects every reachable
    OM. If any exact charge exceeds :math:`s` times its prediction, the exact
    charge is computed for every reachable OM instead.

    Steps emitting more than ``prompt_delay_ns`` behind the light front
    (hadronic showers: neutron captures and decays, up to milliseconds) are
    not put on the prompt clock: the RTE frequencies resolve only a few
    hundred ns behind the time origin (:func:`lighthit.readout.table_frequencies`),
    so such light would spill over the readout window. They are grouped in
    ``delayed_cell_ns`` cells, each demodulated by its own delay and read out
    on correspondingly shifted bin edges (an identity), and steps whose light
    cannot reach the window at all add only to the charge (see
    :func:`lighthit.shower.ge2.delay_groups`).

    Order 0 is :mod:`lighthit.direct_ring` with ``ring`` on the original
    steps; the prompt computes order 1 only. The ring needs OMs that are
    spheres of one radius and uniform time bins; other kernels are refused.

    By default the fold uses the full prepared frequency grid and keeps its
    radial intervals intact. The three-band fold follows the spectral-rank
    study in docs/shower-route.md. The predictor uses 2 m cells and a
    factor-two fallback margin (docs/shower-route.md, order >=2 settings). The
    prompt delay and delayed cell width are both 20 ns; these two defaults
    are chosen by hand and have not been measured against a finer split. Both
    must stay well below :math:`\pi/\Delta\omega` = 84 ns of the largest step
    of ``FREQUENCIES_PER_NS``.

    Example
    -------
    >>> ShowerConfig().band_rank
    3
    >>> ShowerConfig(band_rank=0)
    Traceback (most recent call last):
        ...
    ValueError: band_rank must lie in 1..9 and fold_subdivide be positive
    """

    basis: ShowerBasis = field(default_factory=ShowerBasis)
    """Order >=2 axial basis: slices, stencil and time lattice."""
    prompt: PromptConfig = field(default_factory=_default_prompt)
    """Solver for orders 0 and 1; here fused bands for order 1 (order 0 comes
    from the direct ring)."""
    frequency_nodes: int = 65
    """Number of RTE frequencies used from the prepared grid; 65 is all of
    ``FREQUENCIES_PER_NS``."""
    band_rank: int = 3
    """Number of node bands that carry the order >=2 source
    (:class:`lighthit.band_fold.BandFold`); 3 follows the spectral-rank study in
    docs/shower-route.md."""
    fold_subdivide: int = 1
    """Number of parts into which each radial interval of the folded kernel is
    split; 1 keeps the prepared intervals intact."""
    predictor_cell_m: float = 2.0
    """Edge in m of the cubes into which the basis points collapse to predict
    the zero-frequency charge (docs/shower-route.md, order >=2 settings)."""
    predictor_safety: float = 2.0
    """Factor :math:`s \\ge 1`: margin of the predictor, also the factor above
    which the prediction counts as failed."""
    prompt_delay_ns: float = 20.0
    """Delay in ns behind the light front above which a step leaves the prompt
    clock. Not measured."""
    delayed_cell_ns: float = 20.0
    """Width in ns of the delay cells of the delayed steps. Not measured."""
    delayed_exact_pe: float = 0.01
    """Charge in pe of a delay cell at an OM from which its pulse shape is computed
    by itself; dimmer cells keep their charge and take the common shape of the delayed
    light (:func:`lighthit.shower.ge2.delayed_spectra`). With 0.01 the bins of pi+ 1 and
    10 TeV move by at most 1.3e-3 pe, 3e-3 of the Poisson error of the bin; zero computes
    every cell."""
    ring: RingConfig = field(default_factory=RingConfig)
    """Settings of the direct ring (order 0)."""
    cells: EmissionCells | None = field(default_factory=EmissionCells)
    """Merge of the steps into emission cells for orders 1 and >=2; used when it
    reduces the elements at least ``cells.min_reduction`` times. Order 0 and the
    time origins stay on the original steps. ``None`` keeps the steps."""
    nodes: NodeConfig | None = None
    """With a :class:`lighthit.shower_nodes.NodeConfig`, order 0 runs the direct
    ring on axial nodes of an electromagnetic shower plus the steps they do not
    represent (docs/shower-nodes.md); orders 1 and >=2 and the time origins stay
    on the steps or cells."""

    def __post_init__(self) -> None:
        """Check the route-specific settings."""
        if self.basis.track_uid is not None or self.basis.apply_tolerance_pe:
            raise ValueError("the shower route uses neither a track UID nor pair tolerance")
        if not 1 <= int(self.band_rank) <= MAX_BAND_RANK or int(self.fold_subdivide) < 1:
            raise ValueError(
                f"band_rank must lie in 1..{MAX_BAND_RANK} and fold_subdivide be positive")
        if (not self.predictor_safety >= 1 or not self.predictor_cell_m > 0
                or not self.prompt_delay_ns >= 0 or not self.delayed_cell_ns > 0
                or not self.delayed_exact_pe >= 0):
            raise ValueError("predictor_safety >= 1 and positive predictor/delay cells required")


def prepared_route_kernel(
    kernel: TransportKernel, data: ShowerData | MuonData, *, cache_directory: str | Path,
) -> TransportKernel:
    """Bind the manifest settings and the frequency grids of a prepared route.

    The table frequencies are ``omega_per_ns`` of the manifest settings, and
    ``UNIFORM_FREQUENCIES_PER_NS`` for a manifest without them; the readout grid
    is ``READOUT_PER_NS``.

    Parameters
    ----------
    kernel : TransportKernel
        Kernel supplying the medium, detector, time bins and thresholds.
    data : ShowerData or MuonData
        Manifest of prepared tables and solver settings.
    cache_directory : str or Path
        Cache path in the representation used by the calling route.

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

    omega_per_ns = data.kernel_settings.get("omega_per_ns", UNIFORM_FREQUENCIES_PER_NS)
    return kernel_on_prepared_cache(
        kernel, data.kernel_settings, cache_directory=cache_directory,
        omega_per_ns=omega_per_ns, readout_omega_per_ns=READOUT_PER_NS)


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


@dataclass(frozen=True)
class RouteTables:
    """The prepared order >=2 tables of one route.

    ``store`` is the memory-mapped >=2 pack, ``fold`` its wavelength fold onto
    the node bands, ``folded`` the folded kernels and ``fold_seconds`` the time
    in s spent folding in memory (0 when a prepared fold was loaded). Fields are
    also readable by name, ``tables["fold"]``, as the experiment harness and
    ``tests/test_event.py`` do.
    """

    store: Ge2KernelStore
    fold: BandFold
    folded: dict
    fold_seconds: float

    def __getitem__(self, name: str):
        """Read a field by name: ``tables["store"]`` is ``tables.store``."""
        return getattr(self, name)


class ShowerTransport:
    """Transport for shower events on one detector.

    ``data`` is a :class:`ShowerData`, a manifest path, or None to search
    next to the kernel's cache. The >=2 pack is memory-mapped and folded onto
    the node bands once (or a prepared fold is loaded); numba compiles its
    kernels once per installation.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector, time bins and thresholds; rebound to the shower
        frequency grids by :func:`shower_kernel`.
    data : ShowerData, str, Path or None
        Prepared tables, or the path of their manifest.
    config : ShowerConfig, optional
        Route settings. Defaults to ``ShowerConfig()``.
    threads : int, optional
        Limit of numba threads per event; ``None`` keeps the numba setting.

    Example
    -------
    The tables are opened on the first call, so a missing pack is reported
    there (see :meth:`tables`).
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

    def tables(self) -> RouteTables:
        """Open the >=2 pack and the band fold once.

        Returns
        -------
        RouteTables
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
            self._tables = self._open_tables()
        return self._tables

    def _open_tables(self) -> RouteTables:
        """Open the pack, take the band fold and fold the kernels in memory if needed."""
        store = self.kernel.ge2_kernel_store(str(self.data.ge2_pack))
        rank, subdivide = int(self.config.band_rank), int(self.config.fold_subdivide)
        indices = frequency_indices(self.kernel.config.omega_per_ns, self.config.frequency_nodes)
        omega = self.kernel.config.omega_per_ns[indices]
        prepared = self._matching_prepared_fold(rank=rank, subdivide=subdivide, omega=omega)
        if prepared is None:
            fold = BandFold.of(self.kernel, rank=rank)
        else:
            fold = self._fold_of_prepared(prepared, rank=rank)
        began = perf_counter()
        folded = prepared
        if folded is None:
            folded = fold_bundle(store.bundle(self.kernel, indices), fold, subdivide=subdivide)
        return RouteTables(store=store, fold=fold, folded=folded,
                           fold_seconds=perf_counter() - began)

    def _matching_prepared_fold(self, *, rank: int, subdivide: int, omega: np.ndarray) -> dict | None:
        """The prepared fold of the manifest, if it is this route's; otherwise None.

        A prepared fold of another rank, subdivision, wavelength bundle or
        frequency set is not this route's; it is then folded in memory.
        """
        path = self.data.ge2_band_fold
        if path is None or not Path(path).exists():
            return None
        from ..band_fold import load_folded

        prepared = load_folded(path)
        if (prepared["band_fold"]["rank"] == rank
                and self.kernel.bundle_matches(prepared)
                and int(prepared.get("subdivide", 1)) == subdivide
                and prepared["omega"].shape == omega.shape
                and np.allclose(prepared["omega"], omega, rtol=0, atol=FREQUENCY_MATCH_PER_NS)):
            return prepared
        return None

    def _fold_of_prepared(self, prepared: dict, *, rank: int) -> BandFold:
        """The band fold of a prepared bundle, checked against this kernel's medium and detector."""
        path = self.data.ge2_band_fold
        bands = prepared["band_fold"]["bands"]
        if max(bands) >= len(self.kernel.wavelength.wavelength_nm):
            raise ValueError(f"{path} was folded for other wavelength nodes")
        fold = BandFold.of(self.kernel, rank=rank, bands=bands)
        stored = prepared["band_fold"]["worst_residual_design"]
        if not np.isclose(fold.metadata()["worst_residual_design"], stored, rtol=FOLD_RESIDUAL_RTOL, atol=0):
            raise ValueError(f"{path} was folded for another medium or detector")
        return fold

    def __call__(self, source: object, *, time_origin_ns: ArrayLike | None = None,
                 selection_extra_charge: ArrayLike | None = None,
                 receivers: ArrayLike | None = None) -> HybridTransportResponse:
        """Response for one event (``HybridTransportResponse``).

        For events with several sources (:mod:`lighthit.event`) the last three
        arguments make this source one part of the event.

        Parameters
        ----------
        source : shower or StreamedShower
            The shower steps accepted by the kernel, or a streamed shower.
        time_origin_ns : (M,) array, optional
            Common per-OM clock in ns, replacing this source's own origin.
        selection_extra_charge : (M,) array, optional
            Charge in pe of the other sources, added to every threshold
            decision of this source.
        receivers : array of int, optional
            Indices of the OMs to compute (all in full, threshold zero); the
            response then covers only these OMs.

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
        if self.threads is None:
            return self._event(source, **options)
        import numba

        previous = numba.get_num_threads()
        numba.set_num_threads(max(1, min(int(self.threads), numba.config.NUMBA_NUM_THREADS)))
        try:
            return self._event(source, **options)
        finally:
            numba.set_num_threads(previous)

    def _event(self, source, *, time_origin_ns=None, selection_extra_charge=None, receivers=None):
        """One event with the current thread setting."""
        tables = self.tables()
        kernel = self.kernel
        if receivers is not None:
            from ..muon.universal_primary import subset_kernel
            from ..streamed import StreamedShower

            kernel = subset_kernel(kernel, receivers)
            kernel.config = replace(kernel.config, threshold_pe=0.)
            if isinstance(source, StreamedShower):
                source = source.restricted(receivers)
        response = transport_shower(
            kernel, source, config=self.config, store=tables.store, fold=tables.fold,
            folded=tables.folded, time_origin_ns=time_origin_ns,
            selection_extra_charge=selection_extra_charge, compiled=self._compiled)
        response.metadata["shower_data"] = str(self.data.manifest)
        response.metadata["route"] = "lighthit.shower"
        response.metadata["fold_prepare_seconds"] = tables.fold_seconds
        return response


class Order0Nodes(NamedTuple):
    """Elements of the direct ring and the node-fit metadata (unpacks as a pair)."""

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
    n_group_mean = _mean_group_index(kernel)
    nodes, info = shower_nodes(
        steps, group_index=n_group_mean, config=config, receivers_m=kernel.detector.positions_m)
    return Order0Nodes(elements=nodes, metadata=_node_metadata(info, config))


def _mean_group_index(kernel: TransportKernel) -> float:
    r"""Mean group index :math:`\sum_b w_b n_{g,b}/\sum_b w_b` of the detected spectrum."""
    spectrum = detected_spectrum(kernel)
    n_group = np.asarray(kernel.medium.sample(spectrum.wavelength_nm)["group_index"], float)
    return float(spectrum.weight @ n_group / spectrum.weight.sum())


def _node_metadata(info: dict, config: NodeConfig) -> dict:
    """Node-fit record with the settings of ``config`` (the basis by its name)."""
    settings = {name: value for name, value in asdict(config).items() if name != "basis"}
    return dict(info, config=settings, basis=config.basis.name)


class _ChargeLevel(IntEnum):
    """How well the order >=2 charge of an OM is known."""

    OUTSIDE_WINDOW = 0
    PREDICTED = 1
    EXACT = 2


#: Meaning of each :class:`_ChargeLevel` in the response metadata.
_CHARGE_LEVEL_LEGEND = {
    _ChargeLevel.OUTSIDE_WINDOW: "outside the cache window",
    _ChargeLevel.PREDICTED: "predicted (inactive)",
    _ChargeLevel.EXACT: "exact basis charge",
}


class _Timings:
    """Wall-clock seconds of the named stages of one event, kept apart from the physics."""

    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self._began = perf_counter()
        self._cpu_began = process_time()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Record the wall time of the block under ``name``."""
        began = perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = perf_counter() - began

    def finish(self) -> dict[str, float]:
        """Add the total wall and CPU time of the event and return all stages."""
        self.seconds.update(elapsed_seconds=perf_counter() - self._began,
                            cpu_seconds=process_time() - self._cpu_began)
        return dict(self.seconds)


@dataclass(frozen=True)
class _ShowerLight:
    """Radiating steps, scattering elements and the source seen by the pencils.

    ``steps`` are the original steps with an open cone, ``elements`` the steps
    or their merged emission cells (orders 1 and >=2), ``prompt_source`` the
    object handed to the pencil solver, ``cell_info`` the record of the merge,
    ``original_coefficient`` the sum of :math:`c_0` before dropping steps
    below threshold, ``sample`` the medium at the wavelength quadrature
    ``wavelengths_nm``, ``max_phase`` the largest phase index in it and
    ``streamed`` whether the source is a streamed shower.
    """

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
    """Folded kernels at the transport frequencies and at zero frequency.

    ``store`` is the >=2 pack, ``indices`` the table frequencies used,
    ``omega`` those frequencies in rad/ns (``omega[0] = 0``), ``output_omega``
    the readout frequencies in rad/ns, ``fold`` the band fold, ``folded`` the
    folded kernels at ``omega`` and ``zero`` the same kernels at
    :math:`\\omega = 0`.
    """

    store: Ge2KernelStore
    indices: np.ndarray
    omega: np.ndarray
    output_omega: np.ndarray
    fold: BandFold
    folded: dict
    zero: dict


@dataclass(frozen=True)
class _Receivers:
    """OM geometry and the radial interval supported by the folded sums.

    ``positions_m`` (M, 3) in m, ``look_directions`` (M, 3) unit vectors,
    minus the OM orientations, ``area_m2`` (M,) effective areas, ``alpha`` the
    angular acceptance coefficients of the OM, ``radial_window_m`` the lowest
    and highest source-OM distance of the cache, ``threshold_pe`` the charge
    threshold and ``extra_charge_pe`` (M,) the charge of other sources.
    """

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
    """Per-OM origins and common relative bin edges.

    ``origins_ns`` (M,) are the clock origins :math:`O_j` in ns and
    ``edges_ns`` the relative bin edges in ns. ``local`` says that the origins
    are per-OM local arrivals, ``supplied`` that the event clock was given by
    the caller, ``streamed`` that the source is a streamed shower, and
    ``pass_to_prompt`` that the origins must be handed to the pencil solver
    because its source (cells, or a local clock) cannot reproduce the clock of
    the steps.
    """

    origins_ns: np.ndarray
    edges_ns: np.ndarray
    local: bool
    supplied: bool
    streamed: bool
    pass_to_prompt: bool

    @property
    def prompt_origins_ns(self):
        """Explicit origins when source geometry cannot supply the clock."""
        return self.origins_ns if self.pass_to_prompt else None

    @property
    def description(self) -> str:
        """Where the origins come from, in words."""
        if self.supplied:
            return "supplied event clock"
        if self.streamed:
            return "streamed event clock (earliest arrival on the provisional bin grid)"
        if self.local:
            return "earliest local segment and fastest group flight"
        return "earliest element start and fastest group flight"


@dataclass(frozen=True)
class _ShowerSetup:
    """The radiating source and the receivers' tables and clocks."""

    light: _ShowerLight
    receivers: _Receivers
    tables: _ShowerTables
    clock: _Clock


@dataclass(frozen=True)
class _DirectLight:
    """Order 0: ``charge_pe`` (M,) in pe, ``bins_pe`` (M, bins) in pe, and its record."""

    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class _ShiftedSource:
    """Axial sources of one delay cell, read out ``shift_ns`` later than the prompt clock.

    ``zero`` is its zero-frequency source; ``compile_points`` compiles the source
    at all frequencies, needed only where the cell is bright."""

    shift_ns: float
    zero: list[AxialSource]
    compile_points: Callable[[], list[AxialSource]]


@dataclass(frozen=True)
class _FoldedSource:
    """Axial sources by time class: ``on_time`` (on the prompt clock), the zero-frequency
    source of all delayed steps (``delayed_zero``, None without any), the ``delayed`` cells and
    ``delayed_together``: the steps of all cells, each on the clock of its cell (None without cells)."""

    on_time: list[AxialSource]
    delayed_zero: list[AxialSource] | None
    delayed: list[_ShiftedSource]
    delayed_together: list[AxialSource] | None


@dataclass(frozen=True)
class _DelayedLight:
    """Compiled axial sources and the delay grouping of the steps they come from."""

    source: _FoldedSource
    groups: DelayGroups


@dataclass(frozen=True)
class _RadialScreen:
    """Radial reach of the folded sums, per OM (M,).

    ``used`` and ``far`` count the source points inside and beyond the radial
    window, ``near`` marks OMs with points below its lower radius (added by the
    near-field integral), ``tail_pe`` bounds the charge left out beyond the
    window in pe, and ``metadata`` records the tail bound.
    """

    used: np.ndarray
    far: np.ndarray
    near: np.ndarray
    tail_pe: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class _ChargePrediction:
    """Zero-frequency order >=2 charge per OM (M,), in pe.

    ``on_time_pe`` is predicted from the collapsed on-time points, ``delayed_pe``
    is the exact charge of the delayed steps, ``point_count`` the number of
    collapsed points and ``reachable`` the indices of OMs with source points in
    the radial window.
    """

    on_time_pe: np.ndarray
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
class _ShiftedSpectrum:
    """Spectrum (frequencies, M) of one delay cell, read out ``shift_ns`` later."""

    shift_ns: float
    values: np.ndarray


@dataclass(frozen=True)
class _ExactCharge:
    """Exact zero-frequency charge on the candidate OMs, and how it compares with the prediction.

    ``candidate`` (M,) bool marks the OMs whose exact charge is computed,
    ``ratio`` is :math:`|Q^{\\rm exact}|/|\\hat Q|` on the first candidates, and
    ``fallback`` says that some ratio exceeded the safety factor, so that every
    reachable OM was made a candidate.
    """

    candidate: np.ndarray
    exact_charge_pe: np.ndarray
    ratio: np.ndarray
    fallback: bool


@dataclass(frozen=True)
class _ChargeSelection:
    """Order charges (M, 3) in pe, active OMs, charge level and record."""

    charge_pe: np.ndarray
    active: np.ndarray
    level: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class _Scattering:
    """All-order charges and the multiple-scattering spectrum of selected OMs."""

    charge_pe: np.ndarray
    active: np.ndarray
    spectrum: np.ndarray
    delayed: list[_ShiftedSpectrum]
    delayed_exact_pairs: int
    level: np.ndarray
    predictor_metadata: dict


def transport_shower(
    kernel: TransportKernel, source: object, *, config: ShowerConfig | None = None,
    store: Ge2KernelStore | None = None, fold: BandFold | None = None,
    folded: dict | None = None, time_origin_ns: ArrayLike | None = None,
    selection_extra_charge: ArrayLike | None = None, compiled: dict | None = None,
) -> HybridTransportResponse:
    """Calculate the order-resolved response of one shower.

    The steps follow the Method of the module docstring: 1 the radiating
    steps, 2 order 0, 3 the order >=2 axial source with its zero-frequency
    prediction, 4 order 1, 5 order >=2 on the folded bands, 6 the bins of all
    orders, 7 the near-field light of source points inside the lower table
    radius.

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
    timings = _Timings()

    # 1. Geant4 steps and their light, including the optional scattering cells.
    with timings.stage("setup_seconds"):
        setup = _shower_setup(
            kernel, source, config, store=store, fold=fold, folded=folded,
            origins_ns=time_origin_ns, extra_charge=selection_extra_charge, timings=timings)

    # 2. Direct photons on the OM clock.
    direct = _direct_light(kernel, source, setup.light, clock=setup.clock, config=config, timings=timings)

    # 3. Order >=2 axial source: compile, screen its radial reach, predict its zero-frequency charge.
    axial = _scattering_source(kernel, source, setup, config=config, compiled=compiled, timings=timings)

    # 4. Once-scattered pencils, screened with the zero-frequency order >=2 estimate.
    with timings.stage("prompt_seconds"):
        prompt = _first_scattering(
            kernel, setup.light, direct, prediction=axial.prediction, clock=setup.clock,
            receivers=setup.receivers, config=config)

    # 5. Multiple scattering on the folded bands.
    scattering = _multiple_scattering(
        direct, prompt, axial.node_light, tables=setup.tables, receivers=setup.receivers, radial=axial.radial,
        prediction=axial.prediction, config=config, timings=timings)

    # 6. Integrate all orders in the same OM bins and form the response.
    with timings.stage("readout_seconds"):
        prompt = _prompt_of_active_oms(kernel, setup.light, prompt, scattering=scattering, clock=setup.clock,
                                       config=config)
        bins = _shower_bins(kernel.config.relative_time_edges_ns, direct, prompt=prompt, scattering=scattering,
                            tables=setup.tables, clock=setup.clock)
    response = _shower_response(
        kernel, setup, bins, direct=direct, prompt=prompt, scattering=scattering,
        axial=axial, config=config, timings=timings.finish())

    # 7. Source points inside the lower table radius add their order >=2 light.
    return _add_near_field_light(response, kernel, setup, radial=axial.radial)


def _shower_setup(kernel, source, config, *, store, fold, folded, origins_ns, extra_charge, timings):
    """Prepare the source, folded kernels and the readout clock."""
    light = _shower_light(kernel, source, config, timings=timings)
    receivers = _receivers(kernel, config.basis, extra_charge=extra_charge)
    tables = _shower_tables(kernel, config, store=store, fold=fold, folded=folded)
    clock = _om_clock(kernel, source, light, receivers=receivers, origins_ns=origins_ns)
    return _ShowerSetup(light=light, receivers=receivers, tables=tables, clock=clock)


@dataclass(frozen=True)
class _RadiatingSteps:
    """Steps with an open cone and the medium at the wavelength quadrature."""

    steps: SpectralLightElements
    original_coefficient: float
    sample: dict
    wavelengths_nm: np.ndarray
    max_phase: float


@dataclass(frozen=True)
class _CellMerge:
    """Elements for orders 1 and >=2 and the record of the merge into cells."""

    elements: SpectralLightElements
    record: dict


def _radiating_steps(kernel, source, *, streamed) -> _RadiatingSteps:
    """Steps with an open cone, :math:`\\beta n_{\\rm phase,max} > 1`, and the sum of their :math:`c_0`.

    Returns the kept steps, the sum of :math:`c_0` before dropping, the medium
    at the wavelength quadrature and the largest phase index in it
    (:class:`_RadiatingSteps`).
    """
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
    return _RadiatingSteps(
        steps=steps, original_coefficient=original_coefficient, sample=sample,
        wavelengths_nm=wavelengths_nm, max_phase=max_phase)


def _merge_into_cells(steps, cells) -> _CellMerge:
    """Merge the steps into emission cells; the cells are used when they reduce the steps enough.

    Returns the elements for orders 1 and >=2 and the record of the merge. The
    cells are used when :math:`N_{\\rm cell}\\, r_{\\rm min} \\le N_{\\rm step}`.
    """
    merged, cell_info = merge(steps, cells)
    cell_info["used"] = bool(len(merged) * float(cells.min_reduction) <= len(steps))
    return _CellMerge(elements=merged if cell_info["used"] else steps, record=cell_info)


def _shower_light(kernel, source, config, *, timings):
    """Keep steps with an open cone and prepare the light seen by both scattered orders."""
    from ..streamed import StreamedShower

    streamed = isinstance(source, StreamedShower)
    radiating = _radiating_steps(kernel, source, streamed=streamed)
    steps = radiating.steps
    require_ring(kernel)
    elements, prompt_source, cell_info = steps, source, None
    if streamed:
        prompt_source = steps
        cell_info = dict(source.info, used=True)
    elif config.cells is not None:
        with timings.stage("cells_seconds"):
            merge_result = _merge_into_cells(steps, config.cells)
            elements, cell_info = merge_result.elements, merge_result.record
        if cell_info["used"]:
            prompt_source = elements
    return _ShowerLight(
        steps=steps, elements=elements, prompt_source=prompt_source, cell_info=cell_info,
        original_coefficient=radiating.original_coefficient, sample=radiating.sample,
        wavelengths_nm=radiating.wavelengths_nm, max_phase=radiating.max_phase, streamed=streamed)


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
    if not np.allclose(folded["omega"], omega, rtol=0, atol=FREQUENCY_MATCH_PER_NS):
        raise ValueError("folded >=2 kernels and route frequencies differ")
    return _ShowerTables(store=store, indices=indices, omega=omega, output_omega=output_omega,
                         fold=fold, folded=folded, zero=zero_frequency(folded))


def _om_clock(kernel, source, light, *, receivers, origins_ns):
    """Take the earliest arrival of the steps, or use the common event clock."""
    edges = np.asarray(kernel.config.relative_time_edges_ns, float)
    n_group_min = float(np.min(light.sample["group_index"]))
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
            light.steps, receivers.positions_m, group_index=n_group_min,
            radial_high_m=receivers.radial_window_m[1], relative_time_edges_ns=kernel.config.relative_time_edges_ns)
        origins, local = readout.time_origin_ns, readout.local
    return _Clock(origins_ns=origins, edges_ns=edges, local=local, supplied=origins_ns is not None,
                  streamed=light.streamed, pass_to_prompt=local or light.prompt_source is not source)


def _streamed_direct_light(kernel, source, *, clock, config):
    """Order 0 of a streamed shower: its stored ring, read on this clock."""
    charge, bins = source.direct(clock.origins_ns, kernel.config.relative_time_edges_ns)
    info = dict(method="direct ring: central ray times the cap of the OM sphere "
                       "(filled while the steps were made)",
                elements=source.info["ring_steps"], pairs=source.info["pairs"],
                om_tests=source.info["om_tests"],
                pair_tolerance_pe=float(config.ring.pair_tolerance_pe),
                skipped_bound_max_pe=source.info["skipped_bound_max_pe"],
                skipped_bound_sum_pe=source.info["skipped_bound_sum_pe"])
    return _DirectLight(charge, bins, info)


def _direct_light(kernel, source, light, *, clock, config, timings):
    """Direct ring on the steps or on axial nodes, or the stored ring of a streamed shower."""
    if light.streamed:
        return _streamed_direct_light(kernel, source, clock=clock, config=config)

    elements, node_info = light.steps, None
    if config.nodes is not None:
        with timings.stage("nodes_seconds"):
            nodes = order0_nodes(kernel, light.steps, config.nodes)
        elements, node_info = nodes.elements, nodes.metadata
    with timings.stage("direct_ring_seconds"):
        charge, bins, info = direct_ring(
            kernel=kernel, source=elements, time_origin_ns=clock.origins_ns,
            relative_edges_ns=clock.edges_ns, config=config.ring)
    if node_info is not None:
        info = dict(info, nodes=node_info)
    return _DirectLight(charge, bins, info)


def _compile_part(kernel, elements, mask, *, phase_index, frequencies, basis, fold):
    """Project the selected elements onto the axial basis in the node bands."""
    part = elements if np.all(mask) else elements.subset(mask)
    reference = part.field(0, phase_index=phase_index)  # field 0: the c_0 photons, whose cone fixes the axis frame
    return node_sources(kernel, part, basis=basis, fold=fold, omega_per_ns=frequencies,
                        frame=AxisFrame.of(reference))


def _compilation_key(kernel, light, config, *, tables, clock, n_group_max):
    """What the compiled axial sources depend on: the source's cells, bands and basis settings.

    The axial fields depend on the source, its cell merge, the chosen bands
    and the settings that classify delayed light. They do not depend on the OMs.
    """
    fold = tables.fold
    bands = list(fold.bands)
    wavelength_nm = np.asarray(kernel.wavelength.wavelength_nm)
    return (fold.bands, tuple(wavelength_nm[bands]), tuple(fold.phase_index[bands]), tuple(fold.scale[bands]),
            config.basis, config.cells, tuple(tables.omega), kernel.config.source_degree,
            kernel.config.azimuthal_degree, light.max_phase, n_group_max,
            config.prompt_delay_ns, config.delayed_cell_ns, float(clock.edges_ns[-1]))


def _emits_in_node_band(elements, fold) -> np.ndarray:
    r"""Steps above the Cherenkov threshold :math:`\beta n_b > 1` in at least one node band :math:`b`.

    The phase index grows towards short waves, so a slow step may shine there
    and in no node band: the fold gives it no light of the orders >= 2.
    """
    return elements.beta * max(fold.phase_index[band] for band in fold.bands) > 1


def _compile_folded_source(kernel, light, delays, *, tables, config):
    """Compile the on-time steps, the zero-frequency delayed steps and each delay cell.

    Delayed steps that emit in no node band (:func:`_emits_in_node_band`) carry
    no folded light: a cell made of such steps alone is left out.
    """
    omega = tables.omega
    emits = _emits_in_node_band(light.elements, tables.fold)
    options = dict(phase_index=light.max_phase, basis=config.basis, fold=tables.fold)
    on_time = _compile_part(kernel, light.elements, delays.prompt, frequencies=omega, **options)
    late = ~delays.prompt
    # omega[0] = 0 (checked in _shower_tables): the delayed steps enter only
    # their time-integrated charge here; their bins come from the delay cells below.
    delayed_zero = (_compile_part(kernel, light.elements, late, frequencies=omega[:1], **options)
                    if np.any(late & emits) else None)
    shining = [group for group in delays.delayed if np.any(group.mask & emits)]
    delayed = [_ShiftedSource(
        group.shift_ns,
        zero=_compile_part(kernel, light.elements, group.mask, frequencies=omega[:1], **options),
        compile_points=partial(_compile_part, kernel, light.elements, group.mask, frequencies=omega, **options))
        for group in shining]
    if not delayed:
        return _FoldedSource(on_time, delayed_zero, delayed, None)
    # the steps of all cells, each on the clock of its cell
    shift_ns, in_cell = np.zeros(len(light.elements)), np.zeros(len(light.elements), bool)
    for group in shining:
        shift_ns[group.mask] = group.shift_ns
        in_cell |= group.mask
    together = replace(light.elements, start_ns=light.elements.start_ns - shift_ns,
                       end_ns=light.elements.end_ns - shift_ns)
    return _FoldedSource(on_time, delayed_zero, delayed,
                         _compile_part(kernel, together, in_cell, frequencies=omega, **options))


def _node_band_light(kernel, source, light, *, config, tables, clock, compiled):
    """Compile or reuse separate on-time and delayed spectra on the folded bands."""
    n_group_max = float(np.max(light.sample["group_index"]))
    delays = delay_groups(
        light.elements, prompt_delay_ns=float(config.prompt_delay_ns), cell_ns=float(config.delayed_cell_ns),
        window_end_ns=float(clock.edges_ns[-1]), group_index_max=n_group_max)
    key = _compilation_key(kernel, light, config, tables=tables, clock=clock,
                           n_group_max=n_group_max)
    if compiled is not None and compiled.get("source") is source and compiled.get("key") == key:
        node_light = compiled["sources"]
    else:
        node_light = _compile_folded_source(kernel, light, delays, tables=tables, config=config)
        if compiled is not None:
            compiled.clear()
            compiled.update(source=source, key=key, sources=node_light)
    return _DelayedLight(node_light, delays)


def _radial_screen(kernel, light, node_light, *, tables, receivers, basis):
    r"""Count supported pairs and bound the charge beyond the radial window.

    The sources are known in the node bands :math:`b \in J` only. The photons
    of a source point in band :math:`b` follow from its monopole channel
    :math:`a_{00}`, since :math:`Y_{00} = 1/\sqrt{4\pi}` and the channels carry
    the light detected in the band, weighted by the efficiency
    :math:`\eta_b`:

    .. math::
        N_b = \sqrt{4\pi}\,|a_{00}|/\eta_b .

    The tail bound of the node bands is scaled to the whole spectrum by the
    quadrature weights :math:`w_b` of the fold (``fold.scale``), a different
    quantity from the predictor margin :math:`s`:

    .. math::
        {\rm tail} = \frac{\sum_b w_b}{\sum_{b\in J} w_b}\sum_{b\in J} {\rm tail}_b ,

    which assumes that the bands outside :math:`J` leave out no more light per
    unit weight than the node bands.
    """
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
    groups = [source.on_time] + ([source.delayed_zero] if source.delayed_zero is not None else [])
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
        # Row 0 is omega = 0, where S(0) is the time-integrated charge.
        charge[rows] = receivers.apply(folded, sources, rows)[0].real
    return charge


def _predict_charge(node_light, radial, tables, *, receivers, config):
    """Predict on-time charge from collapsed points and sum the delayed charge exactly."""
    from .ge2 import collapse

    reach = np.flatnonzero(radial.used > 0)
    source = node_light.source
    collapsed = collapse(source.on_time, float(config.predictor_cell_m))
    predicted = _zero_charge(receivers, tables.zero, collapsed, rows=reach)
    late_charge = np.zeros(len(receivers.positions_m))
    if source.delayed_zero is not None and len(reach):
        late_charge = _zero_charge(receivers, tables.zero, source.delayed_zero, rows=reach)
    return _ChargePrediction(on_time_pe=predicted, delayed_pe=late_charge,
                             point_count=len(collapsed[0].z_m), reachable=reach)


def _scattering_source(kernel, source, setup, *, config, compiled, timings):
    """Compile the axial sources and predict their zero-frequency OM charge."""
    with timings.stage("compile_seconds"):
        node_light = _node_band_light(
            kernel, source, setup.light, config=config, tables=setup.tables, clock=setup.clock,
            compiled=compiled)
    with timings.stage("predict_seconds"):
        radial = _radial_screen(
            kernel, setup.light, node_light, tables=setup.tables, receivers=setup.receivers,
            basis=config.basis)
        prediction = _predict_charge(
            node_light, radial, setup.tables, receivers=setup.receivers, config=config)
    return _ScatteringSource(node_light, radial, prediction)


def _prompt_config(config):
    """Pencil-solver settings with order 0 left to the direct ring.

    ``ballistic_method="external"`` makes the solver compute order 1 only.
    """
    return replace(config.prompt, ballistic_method="external")


def _first_scattering(kernel, light, direct, *, prediction, clock, receivers, config):
    r"""Transport the pencils (order 1), selecting OMs with an upper estimate of the other orders.

    The pencil solver keeps an OM when its order-1 charge plus the selection
    charge reaches the threshold, with the selection charge

    .. math::
        Q_{\rm sel} = s\,|\hat Q_{\ge 2}^{\rm on\text{-}time}|
        + |Q_{\ge 2}^{\rm delayed}| + Q_{\rm other} + Q_0 .

    Raises
    ------
    ValueError
        If the pencil response uses other time edges or origins than the route.
    """
    prompt = kernel.transport_prompt(
        light.prompt_source, _prompt_config(config),
        selection_extra_charge=(float(config.predictor_safety) * np.abs(prediction.on_time_pe)
                                + np.abs(prediction.delayed_pe) + receivers.extra_charge_pe
                                + direct.charge_pe),
        time_origin_ns=clock.prompt_origins_ns)
    if not np.array_equal(prompt.relative_time_edges_ns, kernel.config.relative_time_edges_ns):
        raise ValueError("prompt and RTE time-bin edges differ")
    if not np.allclose(prompt.time_origin_ns, clock.origins_ns, rtol=0, atol=ORIGIN_MATCH_NS):
        raise ValueError("prompt and RTE time origins differ")
    return prompt


def _order_charges(direct, prompt):
    """Charges (M, 3) in pe: order 0 from the direct ring, order 1 from the pencils, order >=2 zero.

    The pencil solver is run with ``ballistic_method="external"``: it computes
    order 1 only and its order-0 column is replaced by the direct ring.
    """
    charge = np.zeros((len(direct.charge_pe), 3))
    charge[:, :2] = prompt.charge_orders_pe
    charge[:, 0] = direct.charge_pe
    return charge


def _candidates(used, *, prompt_charge, predicted, late_charge, extra, threshold, safety):
    r"""OMs that need the exact order >=2 charge.

    .. math::
        Q_0 + Q_1 + s\,|\hat Q_{\ge 2}| + Q_{\ge 2}^{\rm delayed} + Q_{\rm other}
        \ge Q_{\rm thr}

    for a reachable OM; with :math:`Q_{\rm thr} = 0` every reachable OM.

    Example
    -------
    One OM misses the threshold even with the margin, one reaches it:

    >>> used = np.array([True, True])
    >>> _candidates(used, prompt_charge=np.array([0.5, 0.5]), predicted=np.array([0.1, 0.3]),
    ...             late_charge=np.zeros(2), extra=np.zeros(2), threshold=1.0, safety=2.0)
    array([False,  True])
    """
    if threshold == 0:
        return used
    return used & (prompt_charge + safety * np.abs(predicted) + late_charge + extra >= threshold)


def _exact_or_fallback(receivers, tables, *, zero_sources, candidate, used, predicted, safety):
    r"""Exact zero-frequency charge on the candidates; on every reachable OM if the prediction fails.

    The prediction fails when some exact charge exceeds :math:`s` times its
    prediction, :math:`|Q^{\rm exact}| > s\,|\hat Q|`.
    """
    exact_charge = _zero_charge(receivers, tables.zero, zero_sources, rows=np.flatnonzero(candidate))
    ratio = np.abs(exact_charge[candidate]) / np.maximum(np.abs(predicted[candidate]), 1e-300)
    fallback = bool(np.any(np.abs(exact_charge[candidate]) > safety * np.abs(predicted[candidate])))
    if fallback:
        # The prediction failed its own margin: recompute every reachable charge.
        candidate = used
        exact_charge = _zero_charge(receivers, tables.zero, zero_sources, rows=np.flatnonzero(candidate))
    return _ExactCharge(candidate=candidate, exact_charge_pe=exact_charge, ratio=ratio, fallback=fallback)


def _active_modules(charge, *, computable, extra, threshold):
    r"""OMs read out: computable and :math:`\sum_k Q_k + Q_{\rm other} \ge Q_{\rm thr}`.

    With :math:`Q_{\rm thr} = 0` every computable OM is active.

    Example
    -------
    >>> charge = np.array([[0.4, 0.4, 0.0], [0.1, 0.0, 0.0], [2.0, 0.0, 0.0]])
    >>> _active_modules(charge, computable=np.array([True, True, False]),
    ...                 extra=np.array([0.0, 0.0, 0.0]), threshold=0.5)
    array([ True, False, False])
    """
    if threshold == 0:
        return computable
    return computable & (charge.sum(axis=1) + extra >= threshold)


def _predictor_metadata(exact, *, prediction, config):
    """Record of the predictor: its cell, margin, and how the exact charge compared."""
    ratio = exact.ratio
    return dict(
        points=int(prediction.point_count), cell_m=float(config.predictor_cell_m),
        safety=float(config.predictor_safety), candidates=int(exact.candidate.sum()),
        reachable=int(len(prediction.reachable)), fallback_to_exact=exact.fallback,
        exact_over_prediction_max=float(ratio.max(initial=0.0)),
        exact_over_prediction_min=float(ratio.min(initial=np.inf)) if len(ratio) else None)


def _charge_selection(direct, prompt, sources, *, radial, receivers, prediction, tables, config):
    r"""Refine the zero-frequency charge where the activity decision needs it.

    1. Order charges :math:`Q_0, Q_1` and the predicted :math:`\hat Q_{\ge 2}`.
    2. Candidates for the exact charge (:func:`_candidates`).
    3. Exact zero-frequency charge, or the fallback to all reachable OMs.
    4. Active OMs (:func:`_active_modules`) and consistency checks.
    """
    used = radial.used > 0
    threshold = receivers.threshold_pe
    extra = receivers.extra_charge_pe
    safety = float(config.predictor_safety)
    predicted = prediction.on_time_pe
    late_charge = prediction.delayed_pe

    # 1. Order charges.
    charge = _order_charges(direct, prompt)
    prompt_charge = charge[:, :2].sum(axis=1)
    # Computable: order >=2 source points in the radial window, or nonzero order 1 or 0 charge.
    computable = used | (prompt.charge_pe > 0) | (charge[:, 0] > 0)
    # 2. Candidates.
    candidate = _candidates(used, prompt_charge=prompt_charge, predicted=predicted,
                            late_charge=late_charge, extra=extra, threshold=threshold, safety=safety)
    zero_sources = _zero_frequency_sources(sources)
    level = np.where(used, _ChargeLevel.PREDICTED, _ChargeLevel.OUTSIDE_WINDOW).astype(np.int8)
    # 3. Exact zero-frequency charge or fallback.
    exact = _exact_or_fallback(receivers, tables, zero_sources=zero_sources, candidate=candidate,
                               used=used, predicted=predicted, safety=safety)
    # 4. Active OMs and consistency checks.
    candidate = exact.candidate
    charge[:, 2] = predicted + late_charge
    charge[candidate, 2] = exact.exact_charge_pe[candidate] + late_charge[candidate]
    level[candidate] = _ChargeLevel.EXACT
    active = _active_modules(charge, computable=computable, extra=extra, threshold=threshold)
    if np.any(active & (level == _ChargeLevel.PREDICTED)):
        raise RuntimeError("an OM was activated by a predicted >=2 charge")
    if not np.all(prompt.active[active]) and not exact.fallback:
        raise RuntimeError("prompt bins are missing for an active OM")
    return _ChargeSelection(
        charge_pe=charge, active=active, level=level,
        metadata=_predictor_metadata(exact, prediction=prediction, config=config))


def _zero_frequency_sources(sources):
    """The axial sources cut to their first frequency, omega = 0 (time-integrated light).

    Example
    -------
    >>> from dataclasses import dataclass
    >>> @dataclass
    ... class Item:
    ...     channels: np.ndarray
    >>> _zero_frequency_sources([Item(np.ones((4, 1, 65)))])[0].channels.shape
    (4, 1, 1)
    """
    return [replace(item, channels=np.ascontiguousarray(item.channels[:, :, :1]))
            for item in sources]


def _folded_spectrum(receivers, tables, points, *, rows):
    """Absolute-clock spectrum of one source group on the active OMs."""
    spectrum = np.zeros((len(tables.omega), len(receivers.positions_m)), complex)
    if len(rows):
        spectrum[:, rows] = receivers.apply(tables.folded, points, rows)
    return spectrum


def _delayed_cells(receivers, tables, source, *, rows, exact_pe):
    """Spectra of the delay cells on the active OMs, and how many (cell, OM) pairs were computed by themselves."""
    if not source.delayed:
        return [], 0
    size = len(receivers.positions_m)
    charge = np.array([_zero_charge(receivers, tables.zero, cell.zero, rows=rows) for cell in source.delayed])
    cells = delayed_spectra(
        charge[:, rows], together=_folded_spectrum(receivers, tables, source.delayed_together, rows=rows)[:, rows],
        shift_ns=np.array([cell.shift_ns for cell in source.delayed]), omega_per_ns=tables.omega,
        exact_pe=exact_pe, exact=lambda cell, oms: _folded_spectrum(
            receivers, tables, source.delayed[cell].compile_points(), rows=rows[oms])[:, rows[oms]])
    spectra = []
    for cell, values in zip(source.delayed, cells.spectra):
        spectrum = np.zeros((len(tables.omega), size), complex)
        spectrum[:, rows] = values
        spectra.append(_ShiftedSpectrum(cell.shift_ns, spectrum))
    return spectra, int(cells.exact.sum())


def _multiple_scattering(direct, prompt, node_light, *, tables, receivers, radial, prediction, config, timings):
    """Integrate the folded bands at all frequencies wherever bins are needed."""
    source = node_light.source
    with timings.stage("zero_exact_seconds"):
        selected = _charge_selection(direct, prompt, source.on_time, radial=radial, receivers=receivers,
                                     prediction=prediction, tables=tables, config=config)

    rows = np.flatnonzero(selected.active & (radial.used > 0))
    with timings.stage("full_apply_seconds"):
        with timings.stage("on_time_full_apply_seconds"):
            spectrum = _folded_spectrum(receivers, tables, source.on_time, rows=rows)
        with timings.stage("delayed_full_apply_seconds"):
            delayed, exact_pairs = _delayed_cells(receivers, tables, source, rows=rows,
                                                  exact_pe=float(config.delayed_exact_pe))
    # Delayed light enters the charge and bins. The stored spectrum holds on-time light.
    # Row 0 is omega = 0 (checked in _shower_tables), where S(0) is the time-integrated
    # charge: set it to the on-time order >=2 charge Q_{>=2} - Q_{>=2}^{delayed}, exact on
    # candidates and predicted elsewhere, so the stored spectrum carries every OM's charge.
    spectrum[0] = selected.charge_pe[:, 2] - prediction.delayed_pe
    return _Scattering(
        charge_pe=selected.charge_pe, active=selected.active, spectrum=spectrum, delayed=delayed,
        delayed_exact_pairs=exact_pairs,
        level=selected.level, predictor_metadata=selected.metadata)


def _relative_spectrum(spectrum, origins_ns, tables):
    r"""Spectrum on the OM clock, on the readout frequencies.

    Demodulate :math:`S_j(\omega)\,e^{-i\omega O_j}`, then interpolate the
    real and imaginary parts in :math:`\omega` by a cubic spline onto the
    readout grid when it differs from the table grid. The grids are compared
    value by value: two grids of one length can still hold other
    frequencies, and reading one as the other moves the light in time.

    Parameters
    ----------
    spectrum : (n_omega, M) complex array
        Spectrum on the absolute clock at the table frequencies.
    origins_ns : (M,) array
        OM clock origins :math:`O_j` in ns.
    tables : _ShowerTables
        Supplies ``omega`` and ``output_omega`` in rad/ns.

    Returns
    -------
    (n_readout, M) complex array

    Example
    -------
    A spectrum :math:`e^{i\omega O}` demodulated with the origin :math:`O = 5`
    ns is the constant 1:

    >>> omega = np.array([0.0, 0.5, 1.0])
    >>> tables = _ShowerTables(store=None, indices=None, omega=omega, output_omega=omega,
    ...                        fold=None, folded=None, zero=None)
    >>> spectrum = np.exp(1j * omega * 5.0)[:, None]
    >>> np.allclose(_relative_spectrum(spectrum, np.array([5.0]), tables), 1.0)
    True
    """
    omega, output_omega = tables.omega, tables.output_omega
    relative = spectrum * np.exp(-1j * omega[:, None] * origins_ns[None, :])
    if not np.array_equal(omega, output_omega):
        from scipy.interpolate import CubicSpline

        relative = (CubicSpline(omega, relative.real, axis=0)(output_omega)
                    + 1j * CubicSpline(omega, relative.imag, axis=0)(output_omega))
    return relative


def _prompt_of_active_oms(kernel, light, prompt, *, scattering, clock, config):
    """The pencil response with the charge and the bins of every active OM.

    The fallback of the order >=2 charge can activate an OM that the screen
    of order 1 left with an estimate and without bins. The pencils are then
    transported again without the screen, and the exact order-1 charge
    replaces the estimate in ``scattering.charge_pe``.
    """
    active = scattering.active
    if np.all(prompt.active[active]):
        return prompt
    if not np.all(prompt.computed[active]):
        raise ValueError("prompt did not compute every active OM")
    prompt = kernel.transport_prompt(
        light.prompt_source, replace(_prompt_config(config), screen=False),
        compute_bins_for_all=True, time_origin_ns=clock.prompt_origins_ns)
    scattering.charge_pe[active, 1] = prompt.charge_orders_pe[active, 1]
    return prompt


def _shower_bins(edges, direct, *, prompt, scattering, tables, clock):
    """Read the direct, first and multiple-scattering light on common relative edges."""
    active = scattering.active
    components = np.zeros((len(active), len(edges) - 1, 3))
    if np.any(active):
        components[active, :, :2] = prompt.bins_orders_pe[active]
        components[active, :, 0] = direct.bins_pe[active]
        origins_ns = clock.origins_ns[active]
        relative = _relative_spectrum(scattering.spectrum[:, active], origins_ns, tables)
        components[active, :, 2] = inverse_bins(tables.output_omega, relative, edges)
        for group in scattering.delayed:
            # Shift the origin and the edges together, an exact change of clock.
            relative = _relative_spectrum(group.values[:, active], origins_ns + group.shift_ns, tables)
            components[active, :, 2] += inverse_bins(tables.output_omega, relative, clock.edges_ns - group.shift_ns)
    return components


def _shower_response(kernel, setup, bins, *, direct, prompt, scattering, axial, config, timings):
    """Build the response from the bins and the record of the route."""
    from ..transport import HybridTransportResponse

    light, tables, clock = setup.light, setup.tables, setup.clock
    metadata = _response_metadata(
        light, direct, prompt, scattering=scattering, tables=tables, clock=clock, config=config,
        receivers=setup.receivers, radial=axial.radial, node_light=axial.node_light,
        prediction=axial.prediction, timings=timings)
    response = HybridTransportResponse(
        detector=kernel.detector, omega_per_ns=tables.omega.copy(),
        relative_time_edges_ns=kernel.config.relative_time_edges_ns.copy(),
        spectrum_ge2_pe=scattering.spectrum, components_pe=bins, charge_components_pe=scattering.charge_pe,
        time_origin_ns=clock.origins_ns, active=scattering.active, method="shower", metadata=metadata)
    return response


def _add_near_field_light(response, kernel, setup, *, radial):
    """Add the order >=2 light of source points below the lower table radius, in place."""
    if np.any(radial.near):
        from ..near_field import add_near_field

        add_near_field(response=response, kernel=kernel, source=setup.light.elements,
                       bundle=setup.tables.store.bundle(kernel, setup.tables.indices), label="shower")
    return response


def _cherenkov_weight(elements, max_phase):
    r"""Light per step, :math:`c_0 \sin^2\theta_c`, in photons nm.

    With :math:`c_2 = -c_0/\beta^2` the light
    :math:`c_0 + c_2/n^2` at the index :math:`n` is
    :math:`c_0 (1 - 1/(\beta n)^2) = c_0 \sin^2\theta_c`, and it is zero
    below the threshold :math:`\beta n \le 1`.

    Example
    -------
    With :math:`\beta n = 2` the weight is :math:`c_0 (1 - 1/4)`:

    >>> from types import SimpleNamespace
    >>> steps = SimpleNamespace(beta=np.array([1.0, 0.5]), coefficient0=np.array([4.0, 4.0]))
    >>> _cherenkov_weight(steps, 2.0)
    array([3., 0.])
    """
    return elements.coefficient0 * np.clip(1 - 1 / (elements.beta * max_phase) ** 2, 0, None)


def _delayed_light_metadata(node_light, prediction, config, *, exact_pairs):
    """Record of the delayed steps: how many are read, how many cannot reach the window."""
    return {"prompt_delay_ns": float(config.prompt_delay_ns),
            "groups_in_window": len(node_light.source.delayed),
            "steps_in_window_groups": int(sum(int(group.mask.sum())
                                              for group in node_light.groups.delayed)),
            "steps_beyond_window": int(node_light.groups.beyond.sum()),
            "delayed_charge_pe": float(prediction.delayed_pe.sum()),
            "exact_cell_om_pairs": exact_pairs,
            "stored_spectrum": "prompt steps only (delayed light in charge and bins)"}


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
            light.elements.beta, _cherenkov_weight(light.elements, light.max_phase)),
        "ge2_points": [len(item.z_m) for item in node_light.source.on_time],
        "delayed_light": _delayed_light_metadata(node_light, prediction, config,
                                                 exact_pairs=scattering.delayed_exact_pairs),
        "ge2_charge_level": scattering.level.tolist(),
        "ge2_charge_level_legend": {str(int(level)): text for level, text in _CHARGE_LEVEL_LEGEND.items()},
        "ge2_predictor": scattering.predictor_metadata,
        "radial_window_m": [float(radius) for radius in receivers.radial_window_m],
        "radial_windowed_modules": int(np.count_nonzero(radial.far)),
        "radial_tail_estimate_max_pe": float(radial.tail_pe.max(initial=0.0)),
        "time_origin": clock.description,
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
