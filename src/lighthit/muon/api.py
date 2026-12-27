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
:math:`Q^{\rm extra}_d`                             ``extra_charge_pe``    ``selection_extra_charge``: light of
                                                                           other sources at OM :math:`d`, pe
:math:`Q^{\rm prev}_{\ge1,d}`                       ``preview``            preview of the scattered charge
                                                                           (orders :math:`\ge 1`), pe
==================================================  =====================  ===================================

Method
------
1. **Source and clock** (:func:`lighthit.muon.event_source.muon_source`). Read a
   Geant4 event (stored steps or the output of a light sink) and keep the
   direct ring on the original steps. The steps of the secondary families go
   into emission cells for scattering.
2. **Preview and OM selection.** Use an independent preview of scattered
   charge with the exact direct charge in the threshold decision. An OM
   :math:`d` is solved in full when

   .. math::
       Q^{(0)}_d + Q^{\rm extra}_d + m\,Q^{\rm prev}_{\ge1,d} \ge T,

   where :math:`Q^{(0)}_d` is the exact direct charge (the sum of
   :math:`H_{0,d}`), or when the preview forces the OM or it is the sentinel
   of its string (:class:`lighthit.muon.adaptive_screen.AdaptiveSelection`).
3. **Scattered light** (:func:`lighthit.muon.joint_muon.transport_joint_muon`).
   The primary uses finite-track tables with direct fallbacks
   (:mod:`lighthit.muon.universal_primary`), the secondary packets their own
   orders 1 and :math:`\ge 2` (:mod:`lighthit.muon.secondary_light`). The sum
   :math:`H_{j,d}=H_{j,d}^{\mu}+H_{j,d}^{\rm sec}` is formed at the same time
   zero :math:`t_d` for each order.
4. **Near field** (:func:`lighthit.near_field.add_near_field`). Orders
   :math:`\ge 2` of the source points nearer to an OM than the inner radius of
   the multiple-scattering tables.

The detector model provider builds the prepared RTE cache, track and beta
atlases, and preview using the receiver-bundle builders in ``tools/tables``.
The runtime reads these optical inputs through ``muon-data.json``
(:mod:`lighthit.muon.data`). See docs/muon-route.md (orders, table details, event flow),
docs/muon-preview.md (selection).
"""
from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from ..emission_cells import EmissionCells
from .adaptive_screen import AdaptiveScreenConfig
from .data import MuonData
from .event_source import muon_source
from .joint_muon import transport_joint_muon
from .preview import check_atlas_optics, independent_preview
from .settings import JointMuonConfig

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

#: Factor :math:`m`, dimensionless, on the preview scattered charge in the
#: selection of the OMs for the full solve
#: (``AdaptiveScreenConfig.scatter_margin``). Margins of 1, 1.5 and 4
#: give the same light of muons of 300 GeV and 1 TeV, and on the
#: golden muons no OM above the threshold was missed and the margin did not
#: grow (``docs/muon-preview.md``, Selection; ``scripts/muon_preview/selection.py``).
PREVIEW_SCATTER_MARGIN = 2.

#: Charge tolerance of the order-1 batch screen, pe
#: (``docs/muon-secondaries.md``, table of numbers, with its command).
FIRST_BATCH_CHARGE_TOLERANCE_PE = 1e-6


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

    return prepared_route_kernel(kernel, data, cache_directory=data.rte_cache)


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
    from ..prompt import ROUTE_PENCILS, PromptConfig
    return JointMuonConfig(
        ge2_fold=True, first_source='axial', first_halo_GeV=1., primary_cone_line=True,
        first_prompt=PromptConfig(
            screen=False, batch_charge_tolerance_pe=FIRST_BATCH_CHARGE_TOLERANCE_PE,
            **ROUTE_PENCILS))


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
        from ..near_field import add_near_field
        from ..transport import DetailThreshold

        detail = DetailThreshold(self.kernel)
        with numba_threads(self.threads):
            # 1. Scattering elements, with the clock and the direct light of the original steps.
            event = muon_source(detail.kernel, source, ancestry, primary_uid=primary_uid, cells=self.cells,
                                receivers=receivers, time_origin_ns=time_origin_ns)
            tables = self.tables()

            # 2. Independent preview of the scattered charge, for the selection of the OMs.
            preview = independent_preview(event.kernel, event.elements, tables.preview,
                                          primary_uid=event.primary_uid, proposal=tables.preview_proposal)

            # 3. Scattered light of the primary and of the secondaries, H^mu + H^sec.
            response = transport_joint_muon(
                event.kernel, event.elements, event.ancestry, preview=preview,
                primary_first_store=tables.first, primary_ge2_store=tables.ge2, ge2_store=tables.ge2_store,
                config=replace(self.config, primary_uid=int(event.primary_uid)), screen_config=self.screen,
                primary_options=self._primary_tables(tables), ge2_fold_directory=self.data.ge2_band_fold,
                time_origin_ns=event.origins_ns, direct=event.direct,
                selection_extra_charge=selection_extra_charge, progress=progress)

            # 4. Orders >=2 of the source points inside the inner radius of the tables.
            every_frequency = np.arange(len(event.kernel.config.omega_per_ns))
            add_near_field(response=response, kernel=event.kernel, source=event.elements,
                           bundle=tables.ge2_store.bundle(event.kernel, every_frequency), label='muon')

        response.metadata.update(event.record, muon_data=str(self.data.manifest), route='lighthit.muon')
        return detail.report(response, selection_extra_charge)

    def _primary_tables(self, tables: MuonTables) -> dict:
        r"""Corrections for :math:`\beta < 1` and direct fallbacks of the primary track.

        Orders :math:`\ge 2` outside the atlas use Filon quadrature, which
        integrates the exact flight phase of the muon
        (:mod:`lighthit.muon.filon_ge2`).
        """
        return dict(ge2_beta_atlas=tables.ge2_beta, first_beta_atlas=tables.first_beta,
                    first_time_beta_atlas=tables.first_time_beta, first_cubature=tables.first_cubature,
                    direct_ge2_quadrature='filon', fallback_pack=self.data.ge2_pack,
                    fallback_fold=self.data.ge2_band_fold)


@contextmanager
def numba_threads(threads: int | None) -> Iterator[None]:
    """Limit the numba threads inside the block; None keeps the active limit.

    Example
    -------
    >>> import numba
    >>> before = numba.get_num_threads()
    >>> with numba_threads(1):
    ...     print(numba.get_num_threads())
    1
    >>> numba.get_num_threads() == before
    True
    """
    import numba

    previous = numba.get_num_threads()
    if threads is not None:
        numba.set_num_threads(max(1, min(int(threads), numba.config.NUMBA_NUM_THREADS)))
    try:
        yield
    finally:
        numba.set_num_threads(previous)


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
