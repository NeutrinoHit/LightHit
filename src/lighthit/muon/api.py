"""Muon events to expected photoelectrons, all scattering orders.

This is the route used by default for G4 muon tracks: continuous-spectrum direct light from
the original steps, finite-track atlases for the primary, grouped physical-time
first scattering of all secondaries with the spectral bands fused, and point
RTE sources for multiple scattering, with weak packet–OM pairs omitted.
Measured accuracy and speed of these choices: docs/accuracy.md.
"""
from dataclasses import replace

import numpy as np

from ..emission_cells import EmissionCells
from .adaptive_screen import AdaptiveScreenConfig
from .data import MuonData
from .joint_muon import JointMuonConfig, transport_joint_muon
from .preview import check_atlas_optics, independent_preview

#: RTE frequency grid of the prepared muon tables and the readout grid.
FREQUENCIES_PER_NS = np.linspace(0., 1.2, 65)
READOUT_PER_NS = np.linspace(0., 1.2, 321)


def muon_kernel(kernel, data):
    """Kernel on the prepared muon cache with the same medium and detector.

    The given kernel is reused when it already has the muon frequency grids
    and cache; otherwise a sibling kernel keeps its bins, threshold and other
    settings. The cache itself is never built here (policy 'require').
    """
    from ..transport import TransportKernel
    from pathlib import Path
    config = kernel.config
    settings=data.kernel_settings
    if settings:config=replace(config,**settings)
    same = (config.cache_directory is not None
            and Path(config.cache_directory).expanduser().resolve() == Path(data.rte_cache).resolve()
            and np.array_equal(np.asarray(config.omega_per_ns), FREQUENCIES_PER_NS)
            and config.readout_omega_per_ns is not None
            and np.array_equal(np.asarray(config.readout_omega_per_ns), READOUT_PER_NS))
    if same and not settings:
        return kernel
    return TransportKernel(kernel.medium, kernel.detector,
                           replace(config, omega_per_ns=FREQUENCIES_PER_NS,
                                   readout_omega_per_ns=READOUT_PER_NS,
                                   cache_directory=data.rte_cache, cache_policy='require'))


def route_config():
    """Settings of :class:`MuonTransport` (since 2026-11-27).

    ``JointMuonConfig`` with order 0 from the direct ring, the secondary >=2
    of foldable elements in the prepared band fold and the shower route's
    first-entry Q1 settings (width cubature tolerance 1e-3, parent pixels of
    face 16); the secondary Q1 of the shower and hadronic families from 1 GeV
    per packet and of all other secondary steps in 100 m pieces along the
    muon (``first_source='axial'``; docs/route-speed.md).
    """
    from ..prompt import PromptConfig
    return JointMuonConfig(
        ge2_fold=True, first_source='axial',
        first_prompt=PromptConfig(screen=False, batch_charge_tolerance_pe=1e-6,
                                  fine_covariance_tolerance=1e-3, fine_parent_pixel_face=16,
                                  fine_parent_smoothing=25.0, fine_parent_time_spread_ns=1.0))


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

    def __init__(self, kernel, data=None, *, config=None, screen=None, threads=None,
                 cells=EmissionCells()):
        """Find the tables, build the muon kernel; tables are opened on first use.

        ``cells``: with an :class:`lighthit.emission_cells.EmissionCells`
        (default) the steps of the muon's families go into emission cells as a
        streamed muon's do (:func:`lighthit.streamed.muon_cells`); the muon's
        own steps, order 0 and the clock stay on the original steps.
        ``cells=None`` keeps every step.
        """
        if data is None:
            data = MuonData.find(kernel.config.cache_directory)
        elif not isinstance(data, MuonData):
            data = MuonData.load(data)
        self.data = data
        self.kernel = muon_kernel(kernel, data)
        self.config = config or route_config()
        self.screen = screen or AdaptiveScreenConfig(scatter_margin=2.)
        self.threads = threads
        self.cells = cells
        self._tables = None

    def tables(self):
        """Open the prepared tables once and check them against the kernel."""
        if self._tables is None:
            from .first_charge_beta_atlas import FirstChargeBetaAtlas
            from .ge2_charge_beta_atlas import Ge2ChargeBetaAtlas
            from .positive_fluence import PositiveFluenceAtlas
            from .track_first_atlas import TrackFirstAtlasStore
            from .track_ge2_atlas import DiskTrackGe2Atlas
            data = self.data
            first = TrackFirstAtlasStore(data.primary_first_atlas)
            ge2 = DiskTrackGe2Atlas(data.primary_ge2_atlas)
            preview = PositiveFluenceAtlas.load(data.preview_atlas)
            check_atlas_optics(preview, self.kernel)
            proposal=None if data.preview_proposal_atlas is None else PositiveFluenceAtlas.load(data.preview_proposal_atlas,include_angular=False)
            if proposal is not None:check_atlas_optics(proposal,self.kernel,selection_only=True)
            from .first_time_beta import FirstTimeBetaAtlas
            time_beta=None if data.primary_first_time_beta is None else FirstTimeBetaAtlas(data.primary_first_time_beta)
            from .response_cubature import ResponseCubature
            cubature=None if data.primary_first_cubature is None else ResponseCubature.load(data.primary_first_cubature)
            if cubature is not None:cubature.validate_optics(self.kernel,recorded_contract=first.metadata)
            self._tables = dict(
                first=first, ge2=ge2, preview=preview,preview_proposal=proposal,first_time_beta=time_beta,first_cubature=cubature,
                first_beta=FirstChargeBetaAtlas(data.primary_first_beta, first),
                ge2_beta=Ge2ChargeBetaAtlas(data.primary_ge2_beta, ge2),
                ge2_store=self.kernel.ge2_kernel_store(data.ge2_pack))
        return self._tables

    def __call__(self, source, ancestry, *, primary_uid=0, progress=None,
                 time_origin_ns=None, selection_extra_charge=None, receivers=None):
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
            return detail.report(self._threaded(source, ancestry, primary_uid, progress, options),
                                 selection_extra_charge)

    def _threaded(self, source, ancestry, primary_uid, progress, options):
        """``_event`` with this route's thread setting."""
        if self.threads is not None:
            import numba
            previous = numba.get_num_threads()
            numba.set_num_threads(max(1, min(int(self.threads), numba.config.NUMBA_NUM_THREADS)))
            try:
                return self._event(source, ancestry, primary_uid, progress, **options)
            finally:
                numba.set_num_threads(previous)
        return self._event(source, ancestry, primary_uid, progress, **options)

    def _event(self, source, ancestry, primary_uid, progress, *, time_origin_ns=None,
               selection_extra_charge=None, receivers=None):
        """One event with the current thread setting."""
        tables = self.tables()
        kernel = self.kernel
        from ..streamed import StreamedMuon
        streamed = source if isinstance(source, StreamedMuon) else None
        if receivers is not None:
            from .universal_primary import subset_kernel
            kernel = subset_kernel(kernel, receivers)
            kernel.config = replace(kernel.config, threshold_pe=0.)
            if streamed is not None:
                streamed = streamed.restricted(receivers)
        direct = direct_metadata = None
        if streamed is not None:
            # order 0 and the clock were filled while the steps were made
            if time_origin_ns is None:
                time_origin_ns = streamed.time_origin_ns
            direct = streamed.direct(np.asarray(time_origin_ns, float),
                                     kernel.config.relative_time_edges_ns)
            source = streamed.elements
        cell_info = None
        if streamed is None and self.cells is not None:
            source, ancestry, time_origin_ns, direct, cell_info = self._stored_cells(
                kernel, source, ancestry, primary_uid, time_origin_ns)
            if direct is not None:
                direct, ring = direct[:2], direct[2]
                direct_metadata = dict(ring, steps='stored steps, before their families went into '
                                                   'emission cells')
        preview = independent_preview(kernel, source, tables['preview'], primary_uid=primary_uid,
            proposal=tables.get('preview_proposal'))
        config = replace(self.config, primary_uid=int(primary_uid))
        response = transport_joint_muon(
            kernel, source, ancestry, preview=preview,
            time_origin_ns=time_origin_ns, selection_extra_charge=selection_extra_charge,
            primary_first_store=tables['first'], primary_ge2_store=tables['ge2'],
            ge2_store=tables['ge2_store'], config=config, screen_config=self.screen,
            progress=progress, ge2_fold_directory=self.data.ge2_band_fold, direct=direct,
            direct_metadata=direct_metadata,
            primary_options=dict(ge2_beta_atlas=tables['ge2_beta'],
                                 first_beta_atlas=tables['first_beta'],
                                 first_time_beta_atlas=tables.get('first_time_beta'),
                                 first_cubature=tables.get('first_cubature'),
                                 direct_ge2_quadrature='filon',
                                 fallback_pack=self.data.ge2_pack,
                                 fallback_fold=self.data.ge2_band_fold))
        response.metadata['muon_data'] = str(self.data.manifest)
        if streamed is not None:
            response.metadata['streamed'] = dict(streamed.info)
        response.metadata['emission_cells'] = cell_info
        response.metadata['route'] = 'lighthit.muon'
        # Source points closer than the radial minimum of the >=2 tables were
        # left out of the route's >=2 sums; add them with the near-field clamp.
        from ..near_field import add_near_field
        bundle = tables['ge2_store'].bundle(kernel, np.arange(len(kernel.config.omega_per_ns)))
        add_near_field(response, kernel, source, bundle, label='muon')
        return response


    def _stored_cells(self, kernel, source, ancestry, primary_uid, time_origin_ns):
        """Stored steps: (source, ancestry, clock, order 0, information) with
        the families in cells, or the steps unchanged when cells do not apply.
        Order 0 is (charge, bins, metadata) of the direct ring on the steps."""
        from ..basis_response import earliest_element_arrival
        from ..direct_ring import direct_ring, ring_unavailable
        from ..streamed import muon_cells
        unchanged = source, ancestry, time_origin_ns, None
        reason = ring_unavailable(kernel)
        if reason is not None:
            return (*unchanged, dict(used=False, reason=reason))
        steps = kernel._source_elements(source)
        if steps.cone_model != 'spectral':
            return (*unchanged, dict(used=False, reason='cells need spectral cones'))
        sample = kernel.medium.sample(np.asarray(kernel.wavelength.wavelength_nm, float))
        made = muon_cells(steps, ancestry, primary_uid, cells=self.cells,
                          max_phase=float(np.max(sample['phase_index'])))
        if made is None:
            return (*unchanged, dict(used=False, reason='no family steps, or steps not from the muon'))
        elements, table, info = made
        if time_origin_ns is None:
            time_origin_ns = earliest_element_arrival(
                np.ascontiguousarray(kernel.detector.positions_m), steps.start_m, steps.direction,
                steps.length_m, steps.start_ns, float(np.min(sample['group_index'])))
        origins = np.asarray(time_origin_ns, float)
        q, bins, ring = direct_ring(kernel, steps, origins, kernel.config.relative_time_edges_ns)
        return elements, table, origins, (q, bins, ring), dict(info, used=True)


def transport_muon(kernel, source, ancestry, *, primary_uid=0, data=None, progress=None):
    """One-call form of :class:`MuonTransport` for a single event."""
    return MuonTransport(kernel, data)(source, ancestry, primary_uid=primary_uid, progress=progress)
