r"""Direct and scattered light of one muon event at every optical module (OM).

Why
---
The charge and the time bins that a muon event leaves on an OM are a sum of
five parts: the direct light of the charged steps (order 0), the light that the
primary track scatters once (order 1) and more than once (orders
:math:`\ge 2`), and the same two orders for the secondary families. The primary
track has finite-track tables. The secondary families have their own axes and
clocks, so each one is solved separately and the results are added on the clock
of each OM. The scattered light is the expensive part: it is computed only for
the OMs that an independent preview puts near the threshold.

Notation
--------
================================  ==========================  ==============================================
symbol                            name in the code            meaning, unit
================================  ==========================  ==============================================
:math:`d`                         OM index                    optical module
:math:`j`                         last axis of the arrays     scattering order: 0, 1, :math:`\ge 2`
:math:`Q_{j,d}`                   ``charge_pe``               all-time charge of order :math:`j`, pe
:math:`H_{j,d}`                   ``bins_pe``                 charge of order :math:`j` per time bin, pe
:math:`\omega`                    ``omega_per_ns``            angular frequency of the tables, rad/ns
:math:`S_d(\omega)`               ``spectrum_pe``             absolute-time spectrum of orders
                                                              :math:`\ge 2`, pe
:math:`t_d`                       ``origins_ns``              time zero of the OM, ns
:math:`Q_{\mathrm{extra},d}`      ``extra_charge_pe``         charge of other event sources, pe
:math:`T`                         ``threshold_pe``            charge that switches an OM on, pe
================================  ==========================  ==============================================

Method
------
1. **Direct light** (:func:`lighthit.muon.event_source.direct_light`): order 0
   of every OM from the original steps, on the event clock. It replaces the
   direct charge of the preview, and the adaptive selection
   (:class:`lighthit.muon.adaptive_screen.AdaptiveSelection`) proposes batches
   of OMs. Steps 2 to 5 run on each batch.
2. **Primary** (:func:`lighthit.muon.universal_primary.transport_universal_primary`):
   orders 1 and :math:`\ge 2` of the muon's own track from the finite-track
   tables and their direct fallbacks.
3. **Secondaries, order 1** and
4. **secondaries, orders >=2**
   (:func:`lighthit.muon.secondary_light.secondary_joint_transport`): every
   family from its own packets, on the same clocks.
5. **Sum** (:meth:`EventLight.add`): charge, bins and spectrum add order by
   order,

   .. math:: Q_{j,d} = Q^{\mu}_{j,d} + Q^{\mathrm{sec}}_{j,d}, \qquad j \ge 1 .

   The selection compares the sum with the preview and decides whether other
   OMs are needed.
6. **Other OMs** (:func:`event_response`): an OM that was not selected keeps
   the scattered charge estimated by the preview from the arrival directions.
   The active mask is

   .. math:: \mathrm{active}_d = \mathrm{evaluated}_d \wedge
             \Bigl(\sum_j Q_{j,d} + Q_{\mathrm{extra},d} \ge T\Bigr) ,

   so an estimate never switches an OM on.

The cells of the sources and the finite tables set the resolution of the
scattered light. See docs/muon-route.md.
"""
from __future__ import annotations

from collections.abc import Callable
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .adaptive_screen import AdaptiveSelection
from .event_source import DirectLight, computed_oms, direct_light, event_clock
from .route_record import event_record
from .secondary_light import SecondaryLight, no_progress, require_zero_frequency, secondary_joint_transport
from .settings import JointMuonConfig
from .step_time import timed
from .universal_primary import transport_universal_primary

if TYPE_CHECKING:
    from ..ge2_kernel_store import Ge2KernelStore
    from ..transport import HybridTransportResponse, TransportKernel
    from .adaptive_screen import AdaptiveScreenConfig, ScreenResult
    from .preview import Preview
    from .track_first_atlas import TrackFirstAtlasStore
    from .track_ge2_atlas import DiskTrackGe2Atlas


@dataclass(frozen=True)
class EventLight:
    r"""The light of the event at every OM of the detector, filled batch by batch.

    Attributes
    ----------
    direct_pe : (N,) array
        :math:`Q_{0,d}`, pe.
    bins_pe : (N, B, 3) array
        :math:`H_{j,d}`, pe: order 0 of every OM, orders 1 and
        :math:`\ge 2` of the evaluated ones.
    spectrum_pe : (F, N) complex array
        :math:`S_d(\omega)`, pe.
    batches : list of dict
        Metadata of every batch.
    """

    direct_pe: np.ndarray
    bins_pe: np.ndarray
    spectrum_pe: np.ndarray
    batches: list[dict] = field(default_factory=list)

    @classmethod
    def of(cls, kernel: TransportKernel, direct: DirectLight) -> EventLight:
        """The event with its direct light and no scattered light yet."""
        oms = len(direct.charge_pe)
        bins_pe = np.zeros((oms, len(kernel.config.relative_time_edges_ns) - 1, 3))
        bins_pe[:, :, 0] = direct.bins_pe
        return cls(direct_pe=direct.charge_pe, bins_pe=bins_pe,
                   spectrum_pe=np.zeros((len(kernel.config.omega_per_ns), oms), complex))

    def add(self, oms: np.ndarray, *, primary: HybridTransportResponse, secondary: SecondaryLight) -> np.ndarray:
        """Add the scattered light of a batch of OMs order by order (step 5).

        Parameters
        ----------
        oms : (S,) int array
            The OMs of the batch.
        primary : HybridTransportResponse
            Orders 1 and >=2 of the muon's own track at those OMs.
        secondary : SecondaryLight
            Orders 1 and >=2 of the secondaries at those OMs.

        Returns
        -------
        (S, 3) array
            Charge of orders 0, 1, >=2 of the batch, pe.

        Example
        -------
        >>> from types import SimpleNamespace
        >>> light = EventLight(direct_pe=np.array([5.]), bins_pe=np.zeros((1, 1, 3)), spectrum_pe=np.zeros((1, 1)))
        >>> primary = SimpleNamespace(charge_orders_pe=np.array([[0., 1., 2.]]), metadata={},
        ...     bins_orders_pe=np.array([[[0., 1., 2.]]]), spectrum_ge2_pe=np.array([[2.]]))
        >>> one = np.ones(1)
        >>> secondary = SecondaryLight(first_charge_pe=one, first_bins_pe=one[:, None], ge2_charge_pe=one,
        ...     ge2_bins_pe=one[:, None], spectrum_ge2_pe=one[:, None], metadata={})
        >>> light.add(np.array([0]), primary=primary, secondary=secondary).tolist()
        [[5.0, 2.0, 3.0]]
        """
        self.bins_pe[oms, :, 1] = primary.bins_orders_pe[:, :, 1] + secondary.first_bins_pe
        self.bins_pe[oms, :, 2] = primary.bins_orders_pe[:, :, 2] + secondary.ge2_bins_pe
        self.spectrum_pe[:, oms] = primary.spectrum_ge2_pe + secondary.spectrum_ge2_pe
        self.batches.append(dict(receivers=len(oms), primary=primary.metadata, secondary=secondary.metadata))
        return np.column_stack((self.direct_pe[oms],
                                primary.charge_orders_pe[:, 1] + secondary.first_charge_pe,
                                primary.charge_orders_pe[:, 2] + secondary.ge2_charge_pe))


@timed(wall='elapsed_seconds', cpu='cpu_seconds')
def transport_joint_muon(
    kernel: TransportKernel, source: object, ancestry: dict, *, preview: Preview,
    primary_first_store: TrackFirstAtlasStore, primary_ge2_store: DiskTrackGe2Atlas,
    ge2_store: Ge2KernelStore, config: JointMuonConfig | None = None, primary_options: dict | None = None,
    screen_config: AdaptiveScreenConfig | None = None, progress: Callable | None = None,
    time_origin_ns: ArrayLike | None = None, selection_extra_charge: ArrayLike | None = None,
    ge2_fold_directory: str | Path | None = None, direct: DirectLight | None = None,
) -> HybridTransportResponse:
    """Sum all orders and source families on independently selected OMs.

    Parameters
    ----------
    kernel, source : TransportKernel, object
        Detector, medium and readout, and the event source accepted by the kernel
        (``kernel.source_elements``).
    ancestry : dict
        Family roots and the family identifier of each element.
    preview : Preview
        Independent scattered-charge estimates of every OM.
    primary_first_store, primary_ge2_store, ge2_store : atlas and pack stores
        Finite-track responses of the primary and the point kernels of the
        secondaries.
    config, primary_options, screen_config : optional
        Settings of the route, keywords of the primary transport, settings of
        the OM selection.
    progress : callable, optional
        Receives stage names and work counts.
    time_origin_ns, selection_extra_charge : (D,) arrays, optional
        Common event clock, ns, in place of the earliest local arrival, and the
        charge of other event sources, pe, in every threshold decision.
    ge2_fold_directory : str or Path, optional
        Prepared band fold of the point kernels.
    direct : DirectLight, optional
        Order 0 on the supplied clock, when it was computed from steps that
        ``source`` no longer holds.

    Returns
    -------
    HybridTransportResponse
        Charges and bins by order on the OM clocks. The active mask refers
        to the event sum, and bins exist for every evaluated OM.

    Example
    -------
    The primary atlas must use the same frequency grid as the point response.

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> from types import SimpleNamespace
    >>> event, ancestry = example_muon_event()
    >>> transport_joint_muon(example_kernel([[3., 0., 0.]]), event, ancestry,
    ...     preview=None, primary_first_store=None, ge2_store=None,
    ...     primary_ge2_store=SimpleNamespace(omega_per_ns=np.array([])))
    Traceback (most recent call last):
    ...
    ValueError: primary atlas and joint RTE frequency grids differ
    """
    config = config or JointMuonConfig()
    progress = progress or no_progress
    check_event_tables(kernel, primary_ge2_store, preview, screen_config=screen_config)
    elements = kernel.source_elements(source)
    extra_charge_pe = other_sources_pe(kernel, selection_extra_charge)

    # 1. Direct light of every OM on the event clock, and the OMs that it and the preview select.
    origins_ns = event_clock(kernel, elements, time_origin_ns)
    if direct is None:
        direct = direct_light(kernel, elements, origins_ns)
    else:
        check_supplied_light(kernel, direct, clock_given=time_origin_ns is not None)
    light = EventLight.of(kernel, direct)
    selection = AdaptiveSelection(with_direct_charge(preview, direct.charge_pe), kernel.detector,
                                  kernel.config.threshold_pe, config=screen_config, extra_charge=extra_charge_pe)

    for oms in selection.batches():
        progress('fine batch started', dict(receivers=len(oms)))

        # 2. Scattered light of the muon's own track.
        primary = transport_universal_primary(
            kernel=computed_oms(kernel, oms), source=elements, first_store=primary_first_store,
            ge2_store=primary_ge2_store, primary_uid=config.primary_uid, time_origin_ns=origins_ns[oms],
            skip_ballistic=True, cone_line=config.primary_cone_line, **(primary_options or {}))
        progress('primary complete', dict(receivers=len(oms), cpu_seconds=primary.metadata['cpu_seconds'],
                                          elapsed_seconds=primary.metadata['elapsed_seconds']))

        # 3-4. Order 1 and orders >=2 of the secondaries.
        secondary = secondary_joint_transport(
            kernel=kernel, source=elements, ancestry=ancestry, receiver_indices=oms, time_origin_ns=origins_ns[oms],
            ge2_store=ge2_store, config=config, progress=progress, ge2_fold_directory=ge2_fold_directory)

        # 5. The sum by order; the selection learns from it.
        selection.accept(light.add(oms, primary=primary, secondary=secondary))

    # 6. Estimates for the other OMs and the active mask.
    return event_response(kernel, light, selection.result(), preview=preview, origins_ns=origins_ns,
                          extra_charge_pe=extra_charge_pe, config=config, direct=direct)


def check_event_tables(kernel: TransportKernel, primary_ge2_store: DiskTrackGe2Atlas, preview: Preview, *,
                       screen_config: AdaptiveScreenConfig | None) -> None:
    """Refuse tables on different frequency grids and a preview without arrival directions."""
    require_zero_frequency(kernel)
    if not np.array_equal(np.asarray(primary_ge2_store.omega_per_ns), kernel.config.omega_per_ns):
        raise ValueError('primary atlas and joint RTE frequency grids differ')
    every_om_is_solved = kernel.config.threshold_pe <= 0 or getattr(screen_config, 'audit_all_rejected', False)
    if not every_om_is_solved and getattr(preview, 'angular_scattered_pe', None) is None:
        raise ValueError('muon preview atlas lacks arrival-direction moments; '
                         'rebuild it with tools/tables/build_positive_fluence.py')


def check_supplied_light(kernel: TransportKernel, direct: DirectLight, *, clock_given: bool) -> None:
    """Refuse a supplied order 0 without its clock, or with other OMs or time bins than those of the kernel."""
    from ..direct_ring import require_ring

    require_ring(kernel)
    if not clock_given:
        raise ValueError('a supplied order 0 needs its clock (time_origin_ns)')
    oms, bins = len(kernel.detector.positions_m), len(kernel.config.relative_time_edges_ns) - 1
    if np.shape(direct.charge_pe) != (oms,) or np.shape(direct.bins_pe) != (oms, bins):
        raise ValueError('the supplied order 0 needs one charge and one bin row per OM')


def other_sources_pe(kernel: TransportKernel, selection_extra_charge: ArrayLike | None) -> np.ndarray:
    r"""Charge :math:`Q_{\mathrm{extra},d}` of the other sources of the event, pe per OM; zero by default."""
    oms = len(kernel.detector.positions_m)
    if selection_extra_charge is None:
        return np.zeros(oms)
    extra_charge_pe = np.asarray(selection_extra_charge, float)
    if extra_charge_pe.shape != (oms,) or not np.isfinite(extra_charge_pe).all():
        raise ValueError('selection_extra_charge must hold one finite value per OM')
    return extra_charge_pe


def with_direct_charge(preview: Preview, direct_pe: np.ndarray) -> Preview:
    """The preview with its direct charge replaced by the exact one (step 1).

    Example
    -------
    >>> from types import SimpleNamespace
    >>> preview = SimpleNamespace(charge_components_pe=np.array([[9., 1., 2.]]), charge_pe=np.array([12.]))
    >>> with_direct_charge(preview, np.array([4.])).charge_pe.tolist(), preview.charge_pe.tolist()
    ([7.0], [12.0])
    """
    exact = copy(preview)
    exact.charge_components_pe = np.asarray(preview.charge_components_pe).copy()
    exact.charge_components_pe[:, 0] = direct_pe
    exact.charge_pe = exact.charge_components_pe.sum(1)
    return exact


def event_response(kernel: TransportKernel, light: EventLight, selected: ScreenResult, *, preview: Preview,
                   origins_ns: np.ndarray, extra_charge_pe: np.ndarray, config: JointMuonConfig,
                   direct: DirectLight) -> HybridTransportResponse:
    r"""Directional estimates for the OMs that were not selected, and the active mask (step 6).

    An unselected OM has the charge of orders 1 and :math:`\ge 2` that the
    preview estimates from the arrival directions, and
    :math:`S_d(0) = Q_{\ge2,d}`. Its spectrum is zero at every other frequency
    and its time bins hold no scattered light: the estimate has no time profile.

    Parameters
    ----------
    kernel : TransportKernel
        Detector, threshold and readout.
    light : EventLight
        Direct light of every OM and scattered light of the selected ones.
    selected : ScreenResult
        Charge by order and the evaluated OMs.
    preview : Preview
        ``angular_scattered_pe`` (N, 2): orders 1 and :math:`\ge 2`, pe.
    origins_ns, extra_charge_pe : (N,) arrays
        :math:`t_d`, ns, and :math:`Q_{\mathrm{extra},d}`, pe.
    config : JointMuonConfig
        Settings, recorded in the metadata.
    direct : DirectLight
        How order 0 was obtained, recorded in the metadata.

    Returns
    -------
    HybridTransportResponse
    """
    from ..transport import HybridTransportResponse

    evaluated = selected.evaluated
    charge_pe = np.asarray(selected.charge_pe, float).copy()
    if not evaluated.all():
        estimate_pe = np.asarray(preview.angular_scattered_pe, float)
        if estimate_pe.shape != (len(charge_pe), 2) or not np.isfinite(estimate_pe).all() or np.any(estimate_pe < 0):
            raise ValueError('invalid angular scattered-charge preview')
        charge_pe[~evaluated, 1:] = estimate_pe[~evaluated]
        light.spectrum_pe[0, ~evaluated] = charge_pe[~evaluated, 2]
    active = evaluated & (charge_pe.sum(1) + extra_charge_pe >= kernel.config.threshold_pe)
    return HybridTransportResponse(
        detector=kernel.detector, omega_per_ns=kernel.config.omega_per_ns,
        relative_time_edges_ns=kernel.config.relative_time_edges_ns, spectrum_ge2_pe=light.spectrum_pe,
        components_pe=light.bins_pe, charge_components_pe=charge_pe, time_origin_ns=origins_ns, active=active,
        method='joint-muon', metadata=event_record(config, direct=direct, batches=light.batches, selected=selected,
                                                   active=active))
