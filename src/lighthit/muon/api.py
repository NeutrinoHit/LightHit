r"""Muon events to expected photoelectrons at each optical module (OM).

Why
---
A muon leaves a long track and produces secondary families at many points.
The primary can reuse finite-track responses, while the secondary families
need short sources with their own emission times and directions. Direct light
uses the continuous-spectrum cones of the original steps for both sources.

Notation
--------
==================================================  =====================  ===================================
symbol                                              name in the code       meaning
==================================================  =====================  ===================================
:math:`d`                                           OM index               optical module
:math:`t_d`                                         ``time_origin_ns``     local time zero of OM :math:`d`, ns
:math:`j=0,1,\ge 2`                                 charge columns         number of scattering collisions
                                                                           (Q1 is :math:`j = 1`)
:math:`H_{j,d}`                                     ``bins_pe``            photoelectrons per time bin for
                                                                           order :math:`j`
:math:`T`                                           ``threshold_pe``       activity threshold, pe
:math:`m`                                           ``scatter_margin``     factor on the preview scattered
                                                                           charge in the selection
                                                                           (``PREVIEW_SCATTER_MARGIN``)
:math:`Q^{\rm extra}_d` ``selection_extra_charge``                         light of other sources of the
                                                                           event at OM :math:`d`, pe
:math:`Q^{\rm prev}_{\ge1,d}`                       ``preview``            preview of the scattered charge
                                                                           (orders :math:`\ge 1`), pe
==================================================  =====================  ===================================

Method
------
1. **Source and clock.** Read a Geant4 event (stored steps or the output of a
   light sink), separate the primary and descendants, and keep the direct
   ring on the original steps. Stored secondary steps can be represented as
   emission cells for scattering.
2. **Preview and OM selection.** Use an independent preview of scattered
   charge with the exact direct charge in the threshold decision. An OM
   :math:`d` is solved in full when

   .. math::
       Q^{(0)}_d + Q^{\rm extra}_d + m\,Q^{\rm prev}_{\ge1,d} \ge T,

   where :math:`Q^{(0)}_d` is the exact direct charge (the sum of
   :math:`H_{0,d}`), or when the preview forces the OM or it is the sentinel
   of its string (:func:`lighthit.muon.adaptive_screen.adaptive_screen`).
3. **Scattered light.** The primary uses finite-track tables with direct
   fallbacks (:mod:`lighthit.muon.universal_primary`). Secondary ancestry
   packets contribute joint order 1 and orders :math:`\ge 2`
   (:mod:`lighthit.muon.joint_muon`).
4. **OM response.** The sum :math:`H_{j,d}=H_{j,d}^{\mu}+H_{j,d}^{\rm sec}` at
   the same time zero :math:`t_d` for each order is formed inside
   :func:`lighthit.muon.joint_muon.transport_joint_muon` (step 3); this module
   then adds the near-field response where the multiple-scattering tables
   start beyond the source distance (``_near_field_event``).

The detector model provider builds the prepared RTE cache, track and beta
atlases, and preview using the receiver-bundle builders in ``tools/tables``.
The runtime reads these optical inputs through ``muon-data.json``
(:mod:`lighthit.muon.data`). See docs/muon-route.md (orders, table details, event flow),
docs/muon-preview.md (selection).
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ..emission_cells import EmissionCells
from .adaptive_screen import AdaptiveScreenConfig
from .data import MuonData
from .joint_muon import JointMuonConfig, transport_joint_muon
from .preview import check_atlas_optics, independent_preview

if TYPE_CHECKING:
    from ..ge2_kernel_store import Ge2KernelStore
    from ..sources import SpectralLightElements
    from ..streamed import StreamedMuon
    from .first_charge_beta_atlas import FirstChargeBetaAtlas
    from .first_time_beta import FirstTimeBetaAtlas
    from .ge2_charge_beta_atlas import Ge2ChargeBetaAtlas
    from .positive_fluence import PositiveFluenceAtlas
    from .response_cubature import ResponseCubature
    from .track_first_atlas import TrackFirstAtlasStore
    from .track_ge2_atlas import DiskTrackGe2Atlas
    from ..transport import HybridTransportResponse, TransportKernel

#: Upper end of the grid of the angular frequency :math:`\omega`, rad/ns, of
#: the RTE tables and of the readout. Doubling the cutoff from 0.6 to 1.2
#: changed the RTE bins of the synthetic medium by 4.2 %.
#: The shower route uses the same grids.
OMEGA_MAX_PER_NS = 1.2
#: Nodes of the grid of the prepared RTE tables, :math:`\omega_k = 1.2\,k/64`,
#: spacing :math:`\Delta\omega = 1.2/64 = 0.01875` rad/ns, which resolves time
#: windows up to :math:`2\pi/\Delta\omega \approx 335` ns. The count is fixed by
#: the prepared tables (``rte_cache`` of ``muon-data.json``,
#: ``docs/muon-route.md``); no convergence measurement of the count exists.
N_OMEGA_NODES = 65
#: Nodes of the readout grid, :math:`\omega_k = 1.2\,k/320`, five times
#: finer in spacing than the tables; the bins are inverted from it
#: (``docs/muon-route.md``, step 6).
N_READOUT_NODES = 321
#: RTE frequency grid :math:`\omega` of the prepared muon tables, rad/ns
#: (the kernel option ``omega_per_ns``).
FREQUENCIES_PER_NS = np.linspace(0., OMEGA_MAX_PER_NS, N_OMEGA_NODES)
#: Readout grid :math:`\omega`, rad/ns (the kernel option ``readout_omega_per_ns``).
READOUT_PER_NS = np.linspace(0., OMEGA_MAX_PER_NS, N_READOUT_NODES)

#: Factor :math:`m`, dimensionless, on the preview scattered charge in the
#: selection of the OMs for the full solve
#: (``AdaptiveScreenConfig.scatter_margin``). Set by hand, not derived: on the
#: golden muons no OM above the threshold was missed and the margin did not
#: grow (``docs/muon-preview.md``, Selection; ``scripts/muon_preview/selection.py``).
PREVIEW_SCATTER_MARGIN = 2.

# Settings of the first-entry order 1 of the secondaries
# (:class:`lighthit.prompt.PromptConfig`), used by ``route_config``.

#: Charge tolerance of the order-1 batch screen, pe
#: (``docs/muon-secondaries.md``, table of numbers, with its command).
FIRST_BATCH_CHARGE_TOLERANCE_PE = 1e-6
#: Tolerance of the width cubature of the detailed pass, dimensionless
#: (``PromptConfig.fine_covariance_tolerance``; 1e-3 agrees with 1e-4 within
#: 0.003 %, ``scripts/route_speed/order1_settings.py``).
FIRST_COVARIANCE_TOLERANCE = 1e-3
#: Face of the parent pixels, in pixels per cube edge
#: (``scripts/route_speed/order1_settings.py``).
FIRST_PARENT_PIXEL_FACE = 16
#: Parent pixels are used for an OM farther than this many angular spreads of
#: the pencil, dimensionless.
FIRST_PARENT_SMOOTHING = 25.0
#: Parent pixels are used when their children spread in emission time by at
#: most this, ns; the time condition lowers the 100 GeV pi+ order-1 error from
#: 0.32 % to 0.005 % (``scripts/route_speed/order1_settings.py``).
FIRST_PARENT_TIME_SPREAD_NS = 1.0


def muon_kernel(kernel: TransportKernel, data: MuonData) -> TransportKernel:
    """Kernel on the prepared muon cache with the same medium and detector.

    The given kernel is reused when it already has the muon frequency grids
    and cache; otherwise a sibling kernel keeps its bins, threshold and other
    settings. The cache policy is 'require'.

    Parameters
    ----------
    kernel : TransportKernel
        Kernel supplying the medium, detector and readout.
    data : MuonData
        Prepared cache and kernel settings.

    Returns
    -------
    TransportKernel
        Kernel bound to the muon tables.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> cache = Path("tables")
    >>> data = MuonData(rte_cache=cache, ge2_pack=cache, primary_first_atlas=cache,
    ...                 primary_ge2_atlas=cache, primary_first_beta=cache,
    ...                 primary_ge2_beta=cache, preview_atlas=cache)
    >>> muon_kernel(example_kernel([[3., 0., 0.]]), data).config.cache_policy
    'require'
    """
    from ..shower.api import prepared_route_kernel

    return prepared_route_kernel(kernel, data, cache_directory=data.rte_cache,
                                 omega_per_ns=FREQUENCIES_PER_NS, readout_omega_per_ns=READOUT_PER_NS)


def route_config() -> JointMuonConfig:
    """Default physics settings of :class:`MuonTransport`.

    ``JointMuonConfig`` with order 0 from the direct ring, the secondary >=2
    of foldable elements in the prepared band fold and the first-entry Q1
    settings ``FIRST_*`` above (``fine_covariance_tolerance`` 1e-3, parent
    pixels of face 16). With ``first_source='axial'`` it computes secondary Q1
    per shower or general packet from the family energy
    ``JointMuonConfig.first_axial_family_GeV`` (1 GeV) and groups all other
    secondary steps into pieces of ``JointMuonConfig.first_axial_m`` (100 m)
    along the muon (``docs/muon-secondaries.md``). The electromagnetic families
    below 1 GeV, the halo of delta electrons, shine as one line
    (``first_halo_GeV``, :mod:`lighthit.muon.halo_line`);
    ``dataclasses.replace(route_config(), first_halo_GeV=0.)`` computes order 1
    of every step. The muon's own order 1 outside its atlas is a line as well
    (``primary_cone_line``, :mod:`lighthit.muon.cone_line`).

    Returns
    -------
    JointMuonConfig
        First-entry prompt and folded multiple-scattering settings.

    Example
    -------
    >>> settings = route_config()
    >>> settings.first_source, settings.first_halo_GeV, settings.ge2_fold
    ('axial', 1.0, True)
    """
    from ..prompt import PromptConfig
    return JointMuonConfig(
        ge2_fold=True, first_source='axial', first_halo_GeV=1., primary_cone_line=True,
        first_prompt=PromptConfig(
            screen=False, batch_charge_tolerance_pe=FIRST_BATCH_CHARGE_TOLERANCE_PE,
            fine_covariance_tolerance=FIRST_COVARIANCE_TOLERANCE,
            fine_parent_pixel_face=FIRST_PARENT_PIXEL_FACE,
            fine_parent_smoothing=FIRST_PARENT_SMOOTHING,
            fine_parent_time_spread_ns=FIRST_PARENT_TIME_SPREAD_NS))


@dataclass(frozen=True)
class MuonTables:
    """The opened prepared stores of a muon route, checked against its kernel.

    Attributes
    ----------
    first : TrackFirstAtlasStore
        Finite-track order-1 atlas of the primary (beta = 1).
    ge2 : DiskTrackGe2Atlas
        Finite-track order >= 2 atlas of the primary (beta = 1).
    preview : PositiveFluenceAtlas
        Positive fluence atlas of the preview (:mod:`lighthit.muon.preview`).
    preview_proposal : PositiveFluenceAtlas or None
        Second atlas used only for the OM selection, if the manifest names one.
    first_time_beta : FirstTimeBetaAtlas or None
        Beta < 1 correction of the order-1 arrival time, if present.
    first_cubature : ResponseCubature or None
        Response cubature of the order-1 atlas, if present.
    first_beta : FirstChargeBetaAtlas
        Beta < 1 correction of the order-1 atlas.
    ge2_beta : Ge2ChargeBetaAtlas
        Beta < 1 polynomial modes of the order >= 2 charge.
    ge2_store : Ge2KernelStore
        Point RTE store of the secondaries (order >= 2).
    """
    first: TrackFirstAtlasStore
    ge2: DiskTrackGe2Atlas
    preview: PositiveFluenceAtlas
    preview_proposal: PositiveFluenceAtlas | None
    first_time_beta: FirstTimeBetaAtlas | None
    first_cubature: ResponseCubature | None
    first_beta: FirstChargeBetaAtlas
    ge2_beta: Ge2ChargeBetaAtlas
    ge2_store: Ge2KernelStore


class MuonTransport:
    """Transport for muon events on one detector.

    ``data`` is a :class:`MuonData`, a manifest path, or None to search with
    :meth:`MuonData.find` next to the kernel's cache. Tables are opened on the
    first event; numba compiles its kernels once per installation (on disk).

    ``threads`` limits the numba threads used by one event (default: all,
    or ``NUMBA_NUM_THREADS``). The direct light, the Q1 grouping, the omission
    bounds and the >=2 angular weights run in parallel; the result does not
    depend on the thread count beyond round-off in Q1. For many events,
    several processes (one event each) scale better than threads.
    """

    def __init__(self, kernel: TransportKernel, data: MuonData | str | Path | None = None, *,
                 config: JointMuonConfig | None = None, screen: AdaptiveScreenConfig | None = None,
                 threads: int | None = None, cells: EmissionCells | None = EmissionCells()) -> None:
        """Find the tables, build the muon kernel; tables are opened on first use.

        ``cells``: with an :class:`lighthit.emission_cells.EmissionCells`
        (default) the steps of the muon's families go into emission cells as a
        streamed muon's do (:func:`lighthit.streamed.muon_cells`); the muon's
        own steps, order 0 and the clock stay on the original steps.
        ``cells=None`` keeps every step.

        Parameters
        ----------
        kernel : TransportKernel
            Medium, detector and readout settings.
        data : MuonData, str, Path or None, optional
            Prepared tables, a manifest path, or discovery near the kernel cache.
        config : JointMuonConfig, optional
            Transport settings. Defaults to :func:`route_config`.
        screen : AdaptiveScreenConfig, optional
            OM selection settings. The default multiplies the scattered-charge
            preview by :data:`PREVIEW_SCATTER_MARGIN` = 2 in the selection
            decision.
        threads : int, optional
            Thread limit for one event. By default use the active limit.
        cells : EmissionCells or None, optional
            Secondary cell settings, or None to keep the original steps.
        """
        if data is None:
            data = MuonData.find(kernel.config.cache_directory)
        elif not isinstance(data, MuonData):
            data = MuonData.load(data)
        self.data = data
        self.kernel = muon_kernel(kernel, data)
        self.config = config or route_config()
        self.screen = screen or AdaptiveScreenConfig(scatter_margin=PREVIEW_SCATTER_MARGIN)
        self.threads = threads
        self.cells = cells
        self._tables = None

    def tables(self) -> MuonTables:
        """Open the prepared tables once and check them against the kernel.

        Returns
        -------
        MuonTables
            Primary atlas and correction stores, independent preview atlases,
            and the point RTE store.

        Example
        -------
        Subsequent calls reuse the open stores.

        >>> from types import SimpleNamespace
        >>> opened = object()
        >>> MuonTransport.tables(SimpleNamespace(_tables=opened)) is opened
        True

        The first call opens the stores (``_open_tables``), the next ones
        return the same object:

        >>> calls = []
        >>> stub = SimpleNamespace(_tables=None, _open_tables=lambda: calls.append(1) or opened)
        >>> MuonTransport.tables(stub) is MuonTransport.tables(stub) is opened, len(calls)
        (True, 1)
        """
        if self._tables is None:
            self._tables = self._open_tables()
        return self._tables

    def _open_tables(self) -> MuonTables:
        """Open every store named in the manifest and check its optics against the kernel."""
        from .first_charge_beta_atlas import FirstChargeBetaAtlas
        from .first_time_beta import FirstTimeBetaAtlas
        from .ge2_charge_beta_atlas import Ge2ChargeBetaAtlas
        from .positive_fluence import PositiveFluenceAtlas
        from .response_cubature import ResponseCubature
        from .track_first_atlas import TrackFirstAtlasStore
        from .track_ge2_atlas import DiskTrackGe2Atlas

        data = self.data
        first = TrackFirstAtlasStore(data.primary_first_atlas)
        ge2 = DiskTrackGe2Atlas(data.primary_ge2_atlas)

        preview = PositiveFluenceAtlas.load(data.preview_atlas)
        check_atlas_optics(preview, self.kernel)
        proposal = None
        if data.preview_proposal_atlas is not None:
            proposal = PositiveFluenceAtlas.load(data.preview_proposal_atlas, include_angular=False)
            check_atlas_optics(proposal, self.kernel, selection_only=True)

        time_beta = (None if data.primary_first_time_beta is None
                     else FirstTimeBetaAtlas(data.primary_first_time_beta))
        cubature = None
        if data.primary_first_cubature is not None:
            cubature = ResponseCubature.load(data.primary_first_cubature)
            cubature.validate_optics(self.kernel, recorded_contract=first.metadata)

        return MuonTables(
            first=first, ge2=ge2, preview=preview, preview_proposal=proposal,
            first_time_beta=time_beta, first_cubature=cubature,
            first_beta=FirstChargeBetaAtlas(data.primary_first_beta, first),
            ge2_beta=Ge2ChargeBetaAtlas(data.primary_ge2_beta, ge2),
            ge2_store=self.kernel.ge2_kernel_store(data.ge2_pack))

    def __call__(self, source: SpectralLightElements | StreamedMuon, ancestry: dict | None, *, primary_uid: int = 0,
                 progress: Callable | None = None, time_origin_ns: ArrayLike | None = None,
                 selection_extra_charge: ArrayLike | None = None,
                 receivers: ArrayLike | None = None) -> HybridTransportResponse:
        """Response for one event (``HybridTransportResponse``).

        ``source`` holds all charged G4 steps with spectral cones; ``ancestry``
        maps every step to its family (``element_family``) and describes the
        family roots (uid, pdgid, energy_GeV, start_m, start_ns, creator).
        ``primary_uid`` is the source UID of the muon itself.

        A :class:`lighthit.streamed.StreamedMuon` (steps not kept) brings its
        elements, ancestry, primary uid, event clock and direct light;
        ``ancestry`` and ``primary_uid`` are then taken from it (pass None).

        For events with several sources (:mod:`lighthit.event`):
        ``time_origin_ns`` is a common per-OM clock, ``selection_extra_charge``
        the light of the other sources added to every threshold decision, and
        ``receivers`` restricts the calculation to those OMs (all of them
        computed in detail, threshold zero); the response then covers only
        ``receivers`` and ``time_origin_ns``/``selection_extra_charge`` refer
        to them. All three default to the single-source behaviour.

        Parameters
        ----------
        source : SpectralLightElements or StreamedMuon
            Charged steps or the light sink's representation.
        ancestry : dict or None
            Family table of stored steps. Streamed muons carry their own table.
        primary_uid : int
            Particle UID of a stored primary.
        progress : callable, optional
            Receives stage names and work counts.
        time_origin_ns, selection_extra_charge, receivers : (D,) arrays, optional
            Time zero in ns, additional selection charge in pe and detector
            indices of the OMs to evaluate.

        Returns
        -------
        HybridTransportResponse
            All three orders on the event clock for each OM.

        Example
        -------
        A streamed event supplies its own family table. The route rejects a
        second table before opening the optical data.

        >>> from lighthit.direct_ring import example_kernel, example_step
        >>> from lighthit.streamed import StreamedMuon
        >>> cache = Path('tables')
        >>> data = MuonData(rte_cache=cache, ge2_pack=cache, primary_first_atlas=cache,
        ...                 primary_ge2_atlas=cache, primary_first_beta=cache,
        ...                 primary_ge2_beta=cache, preview_atlas=cache)
        >>> route = MuonTransport(example_kernel([[3., 0., 0.]]), data)
        >>> source = StreamedMuon(elements=example_step(), direct_charge=np.zeros(1),
        ...                       direct_bins_provisional=np.zeros((1, 1)),
        ...                       provisional_origin_ns=np.zeros(1), bin_width_ns=1.,
        ...                       margin_bins=0, n_bins=1, time_origin_ns=np.zeros(1),
        ...                       original_coefficient=0., info={})
        >>> route(source, {})
        Traceback (most recent call last):
        ...
        ValueError: a streamed muon brings its own ancestry

        See notebooks/muon_route.ipynb for the complete event calculation.
        """
        from ..transport import detail_threshold
        from ..streamed import StreamedMuon
        if isinstance(source, StreamedMuon):
            if ancestry is not None and ancestry is not source.ancestry:
                raise ValueError("a streamed muon brings its own ancestry")
            ancestry, primary_uid = source.ancestry, source.primary_uid
        options = dict(time_origin_ns=time_origin_ns, selection_extra_charge=selection_extra_charge,
                       receivers=receivers)
        with detail_threshold(self.kernel) as detail:
            response = self._threaded(source, ancestry, primary_uid=primary_uid,
                                      progress=progress, options=options)
            return detail.report(response, selection_extra_charge)

    def _threaded(self, source, ancestry, *, primary_uid, progress, options):
        """``_event`` with this route's thread setting."""
        if self.threads is not None:
            import numba
            previous = numba.get_num_threads()
            numba.set_num_threads(max(1, min(int(self.threads), numba.config.NUMBA_NUM_THREADS)))
            try:
                return self._event(source, ancestry, primary_uid=primary_uid, progress=progress, **options)
            finally:
                numba.set_num_threads(previous)
        return self._event(source, ancestry, primary_uid=primary_uid, progress=progress, **options)

    def _event(self, source, ancestry, *, primary_uid, progress, time_origin_ns=None,
               selection_extra_charge=None, receivers=None):
        """Follow the event from the step source to the OM bins."""
        tables = self.tables()

        # 1. Source and clock, with direct light from the original steps.
        selected = _event_receivers(self.kernel, source, receivers)
        kernel = selected.kernel
        event = self._event_source(kernel, source, ancestry, streamed=selected.streamed,
                                   primary_uid=primary_uid, time_origin_ns=time_origin_ns)

        # 2. Independent scattered-charge preview for OM selection.
        preview = independent_preview(kernel, event.elements, tables.preview, primary_uid=primary_uid,
                                      proposal=tables.preview_proposal)

        # 3. Scattered light of the primary and of the secondary packets, H^mu + H^sec.
        response = self._scattered_event(
            kernel, event, tables, preview=preview, primary_uid=primary_uid,
            selection_extra_charge=selection_extra_charge, progress=progress)

        # 4. OM response: the near-field light of the points inside the radial minimum.
        response = self._near_field_event(kernel, event, response, tables)

        self._record_provenance(response, event, streamed=selected.streamed)
        return response

    def _event_source(self, kernel, source, ancestry, *, streamed, primary_uid, time_origin_ns):
        """Keep the direct ring and clock on steps while scattering can use cells."""
        if streamed is not None:
            if time_origin_ns is None:
                time_origin_ns = streamed.time_origin_ns
            charge_pe, bins_pe = streamed.direct(np.asarray(time_origin_ns, float),
                                                 kernel.config.relative_time_edges_ns)
            direct = _DirectLight(charge_pe=charge_pe, bins_pe=bins_pe, metadata=None)
            return _EventSource(streamed.elements, ancestry, time_origin_ns, direct=direct)
        if self.cells is None:
            return _EventSource(source, ancestry, time_origin_ns)
        return self._stored_cells(kernel, source, ancestry, primary_uid=primary_uid,
                                  time_origin_ns=time_origin_ns)

    def _scattered_event(self, kernel, event, tables, *, preview, primary_uid, selection_extra_charge, progress):
        """Orders 1 and >= 2 of the primary (finite-track tables, slow-piece corrections) and of the secondary packets, summed on the event clock (step 3)."""
        config = replace(self.config, primary_uid=int(primary_uid))
        light = event.direct
        direct = None if light is None else (light.charge_pe, light.bins_pe)
        direct_metadata = None if light is None else light.metadata
        return transport_joint_muon(
            kernel, event.elements, event.ancestry, preview=preview, time_origin_ns=event.origins_ns,
            selection_extra_charge=selection_extra_charge, primary_first_store=tables.first,
            primary_ge2_store=tables.ge2, ge2_store=tables.ge2_store, config=config, screen_config=self.screen,
            progress=progress, ge2_fold_directory=self.data.ge2_band_fold, direct=direct,
            direct_metadata=direct_metadata, primary_options=self._primary_options(tables))

    def _primary_options(self, tables):
        """Slow-piece corrections and fallback kernels for the finite-track calculation.

        The direct light of order >= 2 of the primary uses Filon quadrature,
        which integrates the exact flight phase of the muon
        (:mod:`lighthit.muon.filon_ge2`).
        """
        return dict(ge2_beta_atlas=tables.ge2_beta, first_beta_atlas=tables.first_beta,
                    first_time_beta_atlas=tables.first_time_beta,
                    first_cubature=tables.first_cubature, direct_ge2_quadrature='filon',
                    fallback_pack=self.data.ge2_pack, fallback_fold=self.data.ge2_band_fold)

    def _record_provenance(self, response, event, *, streamed):
        """Record in the response metadata where the tables and the source came from."""
        response.metadata['muon_data'] = str(self.data.manifest)
        if streamed is not None:
            response.metadata['streamed'] = dict(streamed.info)
        response.metadata['emission_cells'] = event.cell_info
        response.metadata['route'] = 'lighthit.muon'

    def _near_field_event(self, kernel, event, response, tables):
        """Add the light of the points inside the radial minimum of the order >= 2 tables (step 4)."""
        from ..near_field import add_near_field

        bundle = tables.ge2_store.bundle(kernel, np.arange(len(kernel.config.omega_per_ns)))
        add_near_field(response=response, kernel=kernel, source=event.elements, bundle=bundle, label='muon')
        return response

    def _stored_cells(self, kernel, source, ancestry, *, primary_uid, time_origin_ns):
        """Compile the families into cells, if applicable, and integrate their original direct light."""
        from ..direct_ring import ring_unavailable
        from ..streamed import muon_cells

        unchanged = _EventSource(source, ancestry, time_origin_ns)
        reason = ring_unavailable(kernel)
        if reason is not None:
            return replace(unchanged, cell_info=dict(used=False, reason=reason))
        steps = kernel.source_elements(source)
        if steps.cone_model != 'spectral':
            return replace(unchanged, cell_info=dict(used=False, reason='cells need spectral cones'))
        sample = kernel.medium.sample(np.asarray(kernel.wavelength.wavelength_nm, float))
        # The largest phase index gives the widest Cherenkov cone,
        # cos(theta_c) = 1 / (beta n_phase_max), which bounds the directions
        # merged into one cell.
        n_phase_max = float(np.max(sample['phase_index']))
        families = muon_cells(steps, ancestry, primary_uid, cells=self.cells, max_phase=n_phase_max)
        if families is None:
            return replace(unchanged, cell_info=dict(used=False, reason='no family steps, or steps not from the muon'))
        origins_ns = _event_clock_ns(kernel, steps, sample, time_origin_ns)
        direct = _direct_light(kernel, steps, origins_ns)
        return _EventSource(families.elements, families.ancestry, origins_ns,
                            direct=direct, cell_info=dict(families.info, used=True))


@dataclass(frozen=True)
class _DirectLight:
    """Order-0 light of the original steps.

    Attributes
    ----------
    charge_pe : (D,) array
        Charge at every OM, pe.
    bins_pe : (D, B) array
        Photoelectrons per time bin.
    metadata : dict
        What the ring computed, and that the steps are those before the cells.
    """

    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict


def _event_clock_ns(kernel, steps, sample, time_origin_ns):
    r"""Time zero :math:`t_d` of every OM, ns: the given one, or a lower bound of the arrival of any step.

    .. math::
        t_d = \min_i \Big( t_i + \frac{n_{g,min}}{c}\,
        \min_{0 \le s \le h_i} |\mathbf x_d - \mathbf x_i - s\,\hat u_i| \Big)

    (:func:`lighthit.basis_response.earliest_element_arrival`). The smallest
    group index of the spectrum, ``min(sample['group_index'])``, makes the
    delay the shortest, so that no light of any wavelength arrives before
    :math:`t_d`.
    """
    from ..basis_response import earliest_element_arrival

    if time_origin_ns is None:
        time_origin_ns = earliest_element_arrival(
            receivers=np.ascontiguousarray(kernel.detector.positions_m), starts=steps.start_m,
            directions=steps.direction, lengths=steps.length_m, start_ns=steps.start_ns,
            group_index=float(np.min(sample['group_index'])))
    return np.asarray(time_origin_ns, float)


def _direct_light(kernel, steps, origins_ns) -> _DirectLight:
    """Order 0 of the original steps by the direct ring, on the clock ``origins_ns``."""
    from ..direct_ring import direct_ring

    charge_pe, bins_pe, ring = direct_ring(
        kernel=kernel, source=steps, time_origin_ns=origins_ns,
        relative_edges_ns=kernel.config.relative_time_edges_ns)
    metadata = dict(ring, steps='stored steps, before their families went into emission cells')
    return _DirectLight(charge_pe=charge_pe, bins_pe=bins_pe, metadata=metadata)


@dataclass(frozen=True)
class _EventSource:
    """Scatterers and the original steps' clock and direct response.

    Attributes
    ----------
    elements : SpectralLightElements or StreamedMuon elements
        Scatterers of the families (steps or emission cells).
    ancestry : dict or None
        Family table of ``elements``.
    origins_ns : (D,) array or None
        Time zero :math:`t_d` of every OM, ns; None while the route computes it.
    direct : _DirectLight or None
        Order 0 of the original steps, None when the route computes it.
    cell_info : dict or None
        Whether the families went into emission cells, and why not.
    """

    elements: SpectralLightElements
    ancestry: dict | None
    origins_ns: ArrayLike | None
    direct: _DirectLight | None = None
    cell_info: dict | None = None


@dataclass(frozen=True)
class _EventReceivers:
    """The kernel of the OMs to compute and the streamed muon restricted to them.

    Attributes
    ----------
    kernel : TransportKernel
        The route's kernel, or its subset kernel at threshold zero.
    streamed : StreamedMuon or None
        The streamed source restricted to the same OMs, None for stored steps.
    """

    kernel: TransportKernel
    streamed: StreamedMuon | None


def _event_receivers(kernel, source, receivers) -> _EventReceivers:
    """Apply a supplied OM selection, or use the full detector."""
    from ..streamed import StreamedMuon
    from .universal_primary import subset_kernel

    streamed = source if isinstance(source, StreamedMuon) else None
    if receivers is not None:
        kernel = subset_kernel(kernel, receivers)
        kernel.config = replace(kernel.config, threshold_pe=0.)
        if streamed is not None:
            streamed = streamed.restricted(receivers)
    return _EventReceivers(kernel=kernel, streamed=streamed)


def transport_muon(kernel: TransportKernel, source: SpectralLightElements | StreamedMuon,
                   ancestry: dict | None, *,
                   primary_uid: int = 0, data: MuonData | str | Path | None = None,
                   progress: Callable | None = None) -> HybridTransportResponse:
    """One-call form of :class:`MuonTransport` for a single event.

    Parameters
    ----------
    kernel, source, ancestry : TransportKernel, object, dict or None
        Detector and medium, event source and its secondary family table.
        Streamed events carry their own ancestry.
    primary_uid : int
        Identifier of the primary muon, independent of its position in the table.
    data : MuonData, str, Path or None
        Prepared tables, a manifest path, or automatic manifest discovery.
    progress : callable, optional
        Receives stage names and work counts.

    Returns
    -------
    HybridTransportResponse
        Charge and bins by scattering order.

    Example
    -------
    A prepared detector can call this function with a stored event:

    >>> from unittest.mock import patch
    >>> with patch("lighthit.muon.api.MuonTransport") as route:
    ...     result = transport_muon(None, "steps", {}, primary_uid=1)
    >>> route.return_value.call_args.kwargs["primary_uid"]
    1
    """
    return MuonTransport(kernel, data)(source, ancestry, primary_uid=primary_uid, progress=progress)
