r"""Compose the optical response of an event.

Why
---
One Geant4 event from ``lighthit-g4`` can contain a shower and a muon at
the same vertex, several showers, or a muon bundle. Light is additive.
The arrival bins must share a clock per optical module (OM), and OM
selection for detailed readout depends on the summed light of the event.

Notation
--------
=========================  =========================  ============================
Symbol                     Code                       Unit
=========================  =========================  ============================
:math:`a`                  component index            (one per source)
:math:`d`                  OM index                   (``D`` OMs)
:math:`b`                  time-bin index             (``B`` bins)
:math:`o`                  order column               0, 1, ≥2 (last axis)
:math:`t_{0,d}`            ``time_origin_ns``         ns
:math:`t_i,\ d_i`          ``start_ns``, distance     ns, m
:math:`n_{g,\min}`         ``n_group``                dimensionless
:math:`c`                  ``C_VACUUM_M_PER_NS``      m/ns
:math:`Q_{a,d,o}`          ``charge_pe``              photoelectrons
:math:`Q_0,Q_1,Q_{\ge2}`   ``charge_pe[:, 0]``,       photoelectrons
                           ``[:, 1]``, ``[:, 2]``
:math:`H_{a,d,b,o}`        ``bins_pe``                photoelectrons
:math:`\Delta t`           ``bin_width_ns``           ns
:math:`Q_\mathrm{min}`     ``threshold_pe``           photoelectrons
:math:`Q_\mathrm{detail}`  ``detail_threshold_pe``    photoelectrons
:math:`f`                  ``safety``                 dimensionless
=========================  =========================  ============================

Method
------
1. Establish the OM clock. For each stored component, use the earliest step
   start plus the minimum group delay from that step to the OM,

   .. math::
       t_{0,a,d} = \min_i\Bigl(t_i + \frac{n_{g,\min}\,d_i}{c}\Bigr).

   Taking the minimum over components gives :math:`t_{0,d} = \min_a t_{0,a,d}`.
   Streamed showers share their stored clock, shifted earlier by whole bins
   if necessary so that their direct light remains exact.
2. Transport each :class:`SourceComponent` through :mod:`lighthit.shower` or
   :mod:`lighthit.muon`. A component holds stored charged steps or a streamed
   source. Showers go first: their charges are then known to the muon
   selection. Each route takes the charges of the components already run as
   ``selection_extra_charge``.
3. Complete each candidate OM in every component that has only estimated
   its charge there. A receiver is a candidate when the sum of its screening
   charges reaches :math:`\min(Q_\mathrm{min}, Q_\mathrm{detail})`; the
   detail threshold :math:`Q_\mathrm{detail}` (``detail_threshold_pe``, equal
   to :math:`Q_\mathrm{min}` when not set) lets the routes compute in detail
   OMs below :math:`Q_\mathrm{min}`. For a component with estimated
   charge, use :math:`\max(Q_0,0)+f(|Q_1|+|Q_{\ge2}|)`. Components already
   computed in detail contribute their exact summed charge. Repeat until no
   candidate requires another evaluation.
4. Add :math:`Q_{d,o}=\sum_a Q_{a,d,o}` and, on active OMs,
   :math:`H_{d,b,o}=\sum_a H_{a,d,b,o}`. An OM is active when its summed
   charge :math:`\sum_o Q_{d,o}` reaches :math:`Q_\mathrm{min}` and every
   component has it in detail; for :math:`Q_\mathrm{min}=0` it is active when
   all components have it in detail and its charge is not zero, so that empty
   OMs carry no bins. :meth:`lighthit.transport.DetailThreshold.report` then
   keeps ``active`` at :math:`Q_\mathrm{min}`, however low the detail
   threshold was. Keep direct, single-scattered
   and multiply scattered light in separate order columns. The returned
   spectrum holds the multiply scattered contribution. Every active OM
   carries bins from all components, and inactive charges may be estimates.

A single component keeps its route response and clock, with event metadata
added. A calibration flash (:class:`lighthit.IsotropicFlash`) is
transported alone with its monochromatic kernel; its kernel settings
(:func:`laser_config`) are:

* one radial range from the detector centroid, the same for every flash
  position;
* a k-space panel width :math:`\Delta k\le 2\pi/r_\mathrm{max}`, so that the
  oscillation :math:`\sin(kr)/(kr)` up to :math:`r_\mathrm{max}` is resolved,
  capped at :data:`lighthit.green.K_PANEL_MAX_PER_M`;
* the readout window :data:`LASER_WINDOW_NS` in bins of ``bin_ns``;
* scattered light counted at the first entry into the glass sphere of the OM
  (directional table, source degree 0).

See ``docs/event-and-laser.md`` for the event clock, OM selection and the
flash readout.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
import json
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Literal

import numpy as np
from numpy.typing import ArrayLike

from .constants import C_VACUUM_M_PER_NS
from .readout import READOUT_BIN_NS, READOUT_WINDOW_NS, window_edges_ns
from .transport import HybridTransportResponse

if TYPE_CHECKING:
    from .model import DetectorArray, SpectralMedium
    from .muon import MuonData, MuonTransport
    from .shower import ShowerData, ShowerTransport
    from .sources import DirectedFlash, IsotropicFlash
    from .transport import KernelConfig, TransportKernel, TransportResponse

__all__ = ["SourceComponent", "EventTransport", "common_time_origins", "laser_config", "laser_kernel",
           "laser_settings", "LASER_DATA"]


@dataclass(frozen=True)
class SourceComponent:
    """One light source of an event and the route that transports it.

    ``source`` are its charged steps (``SpectralLightElements`` with spectral
    cones). A muon needs its family table ``ancestry`` (``element_family``
    aligned with ``source``) and the muon's ``primary_uid``; a
    :class:`lighthit.streamed.StreamedMuon` brings both. ``label`` is free
    text recorded in the metadata.

    Attributes
    ----------
    kind : {"shower", "muon"}
        The route: :mod:`lighthit.shower` or :mod:`lighthit.muon`.
    source : SpectralLightElements or StreamedShower or StreamedMuon
        Charged steps (stored) or a streamed source, with spectral cones.
    ancestry : dict, optional
        Family table of a muon; taken from a ``StreamedMuon``.
    primary_uid : int, optional
        Identifier of the muon's primary track; taken from a ``StreamedMuon``.
    label : str
        Free text recorded in the metadata.

    Example
    -------
    >>> SourceComponent("neutron", source=None)
    Traceback (most recent call last):
    ...
    ValueError: component kind must be 'shower' or 'muon'
    """
    kind: Literal["shower", "muon"]
    source: object
    ancestry: dict | None = None
    primary_uid: int | None = None
    label: str = ""

    def __post_init__(self) -> None:
        """Check the kind and the muon inputs."""
        if self.kind not in ("shower", "muon"):
            raise ValueError("component kind must be 'shower' or 'muon'")
        from .streamed import StreamedMuon
        if self.kind == "muon" and isinstance(self.source, StreamedMuon):
            object.__setattr__(self, "ancestry", self.source.ancestry)
            object.__setattr__(self, "primary_uid", self.source.primary_uid)
        if self.kind == "muon" and (self.ancestry is None or self.primary_uid is None):
            raise ValueError("a muon component needs ancestry and primary_uid")
        if getattr(self.source, "cone_model", None) != "spectral":
            raise ValueError("components require spectral cones (cone_model='spectral')")


def common_time_origins(kernel: TransportKernel, sources: Sequence[object]) -> np.ndarray:
    r"""Per-OM lower bound on the earliest arrival from any step of ``sources``.

    The emission time of a step is at least its start time and the path at
    least the distance to the step, travelled at the fastest group speed of the
    kernel's wavelength quadrature (as each route does for one source).

    Streamed showers (:mod:`lighthit.streamed`, steps not kept) bring their
    event clock; all of them must share it. It is moved earlier by whole bins
    where a stored source arrives earlier, so that their direct light stays exact.

    Parameters
    ----------
    kernel : TransportKernel
        Provides OM positions and the sampled group refractive index.
    sources : sequence of sources
        Stored charged steps or streamed sources with spectral cones.

    Returns
    -------
    (D,) array
        Clock origins in ns, one per detector OM. With stored steps, each
        origin is :math:`\min_i(t_i+n_{g,\min}d_i/c)`, where :math:`d_i`
        is the distance from that OM to segment :math:`i`.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[0.0, 0.0, 0.0]])
    >>> common_time_origins(kernel, [])
    array([inf])

    One step starting at the origin at :math:`t=0`, 1 m long along +z, and an
    OM 3 m away from it: :math:`t_0 = n_{g,\min}\cdot3/c`.

    >>> from types import SimpleNamespace
    >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
    >>> step = SimpleNamespace(start_m=[[0.0, 0.0, 0.0]], direction=[[0.0, 0.0, 1.0]],
    ...                        length_m=[1.0], start_ns=[0.0])
    >>> n_group = float(np.min(kernel.medium.sample(kernel.wavelength.wavelength_nm)["group_index"]))
    >>> origin_ns = common_time_origins(kernel, [step])
    >>> round(float(origin_ns[0]), 6), round(n_group * 3.0 / C_VACUUM_M_PER_NS, 6)
    (13.609689, 13.609689)
    """
    from .basis_response import earliest_element_arrival
    from .streamed import StreamedShower
    n_group = float(np.min(kernel.medium.sample(kernel.wavelength.wavelength_nm)["group_index"]))
    positions_m = np.ascontiguousarray(kernel.detector.positions_m, float)
    origins_ns = np.full(len(positions_m), np.inf)
    streamed = [source for source in sources if isinstance(source, StreamedShower)]
    for source in sources:
        if isinstance(source, StreamedShower):
            continue
        arrivals_ns = earliest_element_arrival(
            receivers=positions_m, starts=np.ascontiguousarray(source.start_m),
            directions=np.ascontiguousarray(source.direction),
            lengths=np.ascontiguousarray(source.length_m),
            start_ns=np.ascontiguousarray(source.start_ns), group_index=n_group)
        origins_ns = np.minimum(origins_ns, arrivals_ns)
    return _align_streamed_clocks(origins_ns, streamed) if streamed else origins_ns


def _align_streamed_clocks(origins_ns: np.ndarray, streamed: list) -> np.ndarray:
    """Move the shared streamed clock earlier by the necessary whole bins."""
    clock_ns = np.asarray(streamed[0].time_origin_ns, float)
    width_ns = streamed[0].bin_width_ns
    for other in streamed[1:]:
        if not (np.array_equal(other.time_origin_ns, clock_ns) and other.bin_width_ns == width_ns):
            raise ValueError("streamed showers of one event must share their clock")
    gap_ns = np.where(np.isfinite(origins_ns), clock_ns - origins_ns, 0.0)
    # Allow round-off near an integral shift, as in StreamedShower.shifts.
    clock_ns = clock_ns - np.maximum(0, np.ceil(gap_ns / width_ns - 1e-12)) * width_ns
    for source in streamed:
        source.shifts(clock_ns)  # check that the shift fits every margin
    return clock_ns


@dataclass
class _Part:
    """Accumulated result of one component.

    Attributes
    ----------
    component : SourceComponent
        The source.
    charge_pe : numpy.ndarray
        :math:`Q_{a,d,o}`, pe, shape ``(D, 3)``; the order columns are
        0, 1, ≥2. An estimate where ``detailed`` is False.
    bins_pe : numpy.ndarray
        :math:`H_{a,d,b,o}`, pe, shape ``(D, B, 3)``; zero where not detailed.
    spectrum_pe : numpy.ndarray
        Spectrum of the order ≥2 light, shape ``(F, D)`` for ``F`` frequencies.
    detailed : numpy.ndarray
        ``(D,)`` bool: True where the route computed the OM in detail or the
        component gives exactly zero charge there.
    runs : list of dict
        Record of each route call (receivers, CPU time) for the metadata.
    """
    component: SourceComponent
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    spectrum_pe: np.ndarray
    detailed: np.ndarray
    runs: list = field(default_factory=list)


#: Names of the order columns (last axis of charges and bins): the number of
#: collisions of the light, 0, 1 and two or more.
ORDER_COLUMNS = (0, 1, ">=2")


@dataclass(frozen=True)
class CompletionSettings:
    r"""How the OMs are chosen for detailed evaluation in every source.

    Attributes
    ----------
    safety : float
        :math:`f \ge 1`: factor on :math:`|Q_1|+|Q_{\ge2}|` of a component whose
        scattered charge was only estimated, so that an OM is not dropped
        because its estimate is too low. On a
        :math:`\nu_\mu` event of 1 TeV with a cascade and a muon the factors 1 and 10
        give the same light as 3 (docs/event-and-laser.md).
    max_rounds : int
        Largest number of completion rounds before a ``RuntimeError``; each
        round recomputes the candidates that are not yet in detail and only adds
        OMs. A guard: an event that is not settled after four rounds has an
        estimate that keeps failing.

    Example
    -------
    >>> CompletionSettings().safety
    3.0
    >>> CompletionSettings(safety=0.5)
    Traceback (most recent call last):
    ...
    ValueError: safety must be >= 1 and max_rounds positive
    """
    safety: float = 3.0
    max_rounds: int = 4

    def __post_init__(self) -> None:
        if not np.isfinite(self.safety) or self.safety < 1 or int(self.max_rounds) < 1:
            raise ValueError("safety must be >= 1 and max_rounds positive")
        object.__setattr__(self, "safety", float(self.safety))
        object.__setattr__(self, "max_rounds", int(self.max_rounds))


class EventTransport:
    """All scattering orders for an event given as a list of sources.

    ``kernel`` is the event kernel (spectral cache; its frequency grid is
    ``KernelConfig.omega_per_ns``, 321 frequencies by default). The muon and
    shower routes are created on first use from the
    prepared tables next to its cache (``muon_data``/``shower_data`` override).
    ``laser_kernel`` is the monochromatic kernel for calibration flashes.
    ``safety`` inflates scattered charges that a route only estimated when
    deciding which OMs must be completed in every source
    (:class:`CompletionSettings`).
    """

    def __init__(self, kernel: TransportKernel | None, *,
                 muon_data: MuonData | str | Path | None = None,
                 shower_data: ShowerData | str | Path | None = None,
                 laser_kernel: TransportKernel | None = None,
                 threads: int | None = None, safety: float = CompletionSettings.safety,
                 max_rounds: int = CompletionSettings.max_rounds) -> None:
        """Remember the kernels. The routes open their tables lazily.

        The data paths and thread count default to each route's settings.
        The laser kernel is optional for events without a flash.

        Parameters
        ----------
        kernel : TransportKernel or None
            Event kernel; ``None`` only for a flash or a test.
        muon_data : MuonData, str or Path, optional
            Prepared muon tables; the route's own setting when omitted.
        shower_data : ShowerData, str or Path, optional
            Prepared shower tables; the route's own setting when omitted.
        laser_kernel : TransportKernel, optional
            Monochromatic kernel for :meth:`flash`.
        threads : int, optional
            Threads of the routes.
        safety : float
            :math:`f \\ge 1` of Method step 3 (:class:`CompletionSettings`):
            multiplies :math:`|Q_1|+|Q_{\\ge2}|` of estimated components.
        max_rounds : int
            Number of completion rounds before ``RuntimeError``, positive.

        Returns
        -------
        None
            The event transport retains the supplied configuration.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3., 0., 0.]])
        >>> EventTransport(kernel).kernel is kernel
        True
        """
        settings = CompletionSettings(safety=safety, max_rounds=max_rounds)
        self.kernel = kernel
        self.laser_kernel = laser_kernel
        self.muon_data = muon_data
        self.shower_data = shower_data
        self.threads = threads
        self.safety = settings.safety
        self.max_rounds = settings.max_rounds
        self._muon = None
        self._shower = None
        self.route_fallbacks = {}

    def muon_route(self) -> MuonTransport:
        """The :class:`lighthit.muon.MuonTransport` of this detector.

        Returns
        -------
        MuonTransport
            The shared muon route, constructed on its first use.

        Example
        -------
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:  # doctest: +ELLIPSIS
        ...     EventTransport(None, muon_data=Path(directory) / "missing").muon_route()
        Traceback (most recent call last):
        ...
        FileNotFoundError: ...
        """
        if self._muon is None:
            from .muon import MuonTransport
            self._muon = MuonTransport(self.kernel, self.muon_data, threads=self.threads)
        return self._muon

    def shower_route(self) -> ShowerTransport:
        """The :class:`lighthit.shower.ShowerTransport` of this detector.

        Returns
        -------
        ShowerTransport
            The shared shower route, constructed on its first use.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> from lighthit.shower import ShowerData
        >>> kernel = example_kernel([[3., 0., 0.]])
        >>> data = ShowerData(Path("rte-cache"), Path("ge2-pack"))
        >>> event = EventTransport(kernel, shower_data=data)
        >>> event.shower_route() is event.shower_route()
        True
        """
        if self._shower is None:
            from .shower import ShowerTransport
            self._shower = ShowerTransport(self.kernel, self.shower_data, threads=self.threads)
        return self._shower

    def _run(self, component: SourceComponent, **options):
        """One route call for one component (full detector or ``receivers``).

        A muon whose track the muon route refuses
        (:class:`lighthit.muon.universal_primary.MuonTrackRefused`: its line
        runs through the centre of an OM) is transported by the shower route
        instead; the substitution is recorded in ``route_fallbacks``. Tracks
        passing an OM
        closer than the radial minimum of the RTE cache need no fallback: both
        routes add the near-field clamp (``lighthit.near_field``).
        """
        key = id(component)
        if component.kind == "shower" or key in self.route_fallbacks:
            return self.shower_route()(component.source, **options)
        from .muon.universal_primary import MuonTrackRefused
        try:
            return self.muon_route()(component.source, component.ancestry,
                                     primary_uid=int(component.primary_uid), **options)
        except MuonTrackRefused as error:
            self.route_fallbacks[key] = dict(label=component.label, reason=str(error),
                                             route="lighthit.shower")
            return self.shower_route()(component.source, **options)

    def __call__(self, components: Iterable[SourceComponent] | IsotropicFlash | DirectedFlash, *,
                 progress: Callable[[str, dict], None] | None = None,
                 time_origin_ns: ArrayLike | None = None) -> HybridTransportResponse | TransportResponse:
        """Response (``HybridTransportResponse``) of the event's sources.

        ``components`` is a list of :class:`SourceComponent`, or a single
        :class:`lighthit.IsotropicFlash` or :class:`lighthit.DirectedFlash`
        (transported by ``laser_kernel``).
        ``time_origin_ns`` replaces the event clock (:func:`common_time_origins`)
        by the caller's, one origin per OM.

        Parameters
        ----------
        components : iterable of SourceComponent, IsotropicFlash or DirectedFlash
            The sources of the event, or one calibration flash.
        progress : callable, optional
            ``progress("component", record)`` after each component of the
            first pass; ``record`` is the metadata record of the component.
        time_origin_ns : (D,) array, optional
            Clock origins in ns, one per OM; for an event only.

        Returns
        -------
        HybridTransportResponse or TransportResponse
            Order-resolved source signals on the event or flash clock.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> EventTransport(example_kernel([[3., 0., 0.]]))([])
        Traceback (most recent call last):
        ...
        ValueError: an event needs at least one source component
        """
        from .sources import DirectedFlash, IsotropicFlash
        from .transport import DetailThreshold
        if isinstance(components, (IsotropicFlash, DirectedFlash)):
            if time_origin_ns is not None:
                raise ValueError("time_origin_ns is for events: the clock of every OM of a flash starts when the "
                                 "direct light arrives (time_origin_ns of the response)")
            return self.flash(components)
        # Each source route lowers its own kernel's threshold to the detail
        # threshold; ``report`` sets the event's ``active`` back at ``threshold_pe``.
        return DetailThreshold(self.kernel).report(
            self._components(components, progress, time_origin_ns))

    def _components(self, components, progress, time_origin_ns=None):
        """The event response of a list of source components."""
        from .sources import DirectedFlash, IsotropicFlash
        components = list(components)
        if not components:
            raise ValueError("an event needs at least one source component")
        if any(isinstance(item, (IsotropicFlash, DirectedFlash)) for item in components):
            raise ValueError("a calibration flash is transported alone (different kernel)")
        self.route_fallbacks = {}
        if len(components) == 1:
            response = self._run(components[0], **({} if time_origin_ns is None
                                                    else dict(time_origin_ns=time_origin_ns)))
            response.metadata["event_components"] = [self._describe(components[0])]
            response.metadata["route_fallbacks"] = list(self.route_fallbacks.values())
            return response
        return self._compose(components, progress, time_origin_ns)

    def flash(self, flash: IsotropicFlash | DirectedFlash) -> TransportResponse | HybridTransportResponse:
        """Calibration flash, isotropic or with an angular law, through the laser kernel.

        Returns
        -------
        TransportResponse or HybridTransportResponse
            The response of the laser kernel, with the flash route identified.

        Example
        -------
        >>> from lighthit import IsotropicFlash
        >>> flash = IsotropicFlash.monochromatic([0., 0., 0.], 1., 450.)
        >>> EventTransport(None).flash(flash)
        Traceback (most recent call last):
        ...
        ValueError: a calibration flash needs EventTransport(laser_kernel=...)
        """
        from .sources import IsotropicFlash
        if self.laser_kernel is None:
            raise ValueError("a calibration flash needs EventTransport(laser_kernel=...)")
        response = self.laser_kernel.transport(flash)
        law = "isotropic" if isinstance(flash, IsotropicFlash) else "directed"
        response.metadata["route"] = f"lighthit.transport ({law} flash)"
        return response

    @staticmethod
    def _describe(component):
        """Metadata record of a component."""
        return dict(kind=component.kind, label=component.label, elements=len(component.source),
                    primary_uid=component.primary_uid)

    def _compose(self, components, progress, time_origin_ns=None):
        """Several sources on one clock with one OM selection (module docstring)."""
        wall_start_s, cpu_start_s = perf_counter(), process_time()

        # 1. Establish the OM clock and the detail threshold.
        readout = self._readout(components, time_origin_ns)

        # 2. Transport showers, then muons, on the common clock.
        routed = self._transport_components(components, readout.origins_ns, progress=progress)

        # 3. Complete the response of every source on candidate OMs.
        rounds = self._complete_candidates(routed.parts, readout)

        # 4. Add the responses without mixing scattering orders.
        signal = _sum_responses(routed.parts, readout)
        metadata = self._event_metadata(
            routed.parts, readout, signal=signal, rounds=rounds,
            supplied_clock=time_origin_ns is not None,
            wall_start_s=wall_start_s, cpu_start_s=cpu_start_s)
        return HybridTransportResponse(
            detector=readout.detector, omega_per_ns=routed.omega_per_ns,
            relative_time_edges_ns=readout.edges_ns, spectrum_ge2_pe=signal.spectrum_pe,
            components_pe=signal.bins_pe, charge_components_pe=signal.charge_pe,
            time_origin_ns=readout.origins_ns, active=signal.active, method="event",
            metadata=metadata)

    def _readout(self, components, time_origin_ns):
        """Use the first route's OM geometry, clock and selection threshold.

        The candidate threshold is :math:`\\min(Q_\\mathrm{min}, Q_\\mathrm{detail})`.
        """
        route = self.shower_route() if any(c.kind == "shower" for c in components) else self.muon_route()
        kernel = route.kernel
        edges_ns = np.asarray(kernel.config.relative_time_edges_ns, float)
        threshold_pe = float(kernel.config.threshold_pe)
        if kernel.config.detail_threshold_pe is not None:
            threshold_pe = min(threshold_pe, float(kernel.config.detail_threshold_pe))
        origins_ns = (common_time_origins(kernel, [c.source for c in components])
                      if time_origin_ns is None else np.asarray(time_origin_ns, float).copy())
        if origins_ns.shape != (len(kernel.detector.positions_m),) or not np.isfinite(origins_ns).all():
            raise ValueError("time_origin_ns must hold one finite origin per OM")
        return _EventReadout(detector=kernel.detector, edges_ns=edges_ns,
                             threshold_pe=threshold_pe, origins_ns=origins_ns)

    def _transport_components(self, components, origins_ns, *, progress):
        """Use the charge already computed to guide each component's OM selection."""
        order = sorted(range(len(components)), key=lambda i: components[i].kind != "shower")
        parts = [None] * len(components)
        known_charge_pe = np.zeros(len(origins_ns))
        omega_per_ns = None
        for index in order:
            component = components[index]
            started = process_time()
            response = self._run(
                component, time_origin_ns=origins_ns, selection_extra_charge=known_charge_pe)
            omega_per_ns = _check_readout(response, omega_per_ns, origins_ns, component)
            part = _partial_response(component, response, started=started)
            parts[index] = part
            known_charge_pe += part.charge_pe.sum(axis=1)
            if progress:
                progress("component", self._describe(component))
        return _RoutedComponents(parts, omega_per_ns)

    def _complete_candidates(self, parts, readout):
        """Recompute unfinished candidate OMs until no candidates need detail."""
        rounds = []
        for round_number in range(self.max_rounds):
            screening_pe = _screening_charge(parts, n_modules=len(readout.origins_ns),
                                             safety=self.safety)
            candidate = screening_pe >= readout.threshold_pe
            recomputed = {}
            done = True
            for part in parts:
                has_light = np.abs(part.charge_pe).sum(axis=1) > 0
                receivers_to_complete = np.flatnonzero(candidate & ~part.detailed & has_light)
                if not len(receivers_to_complete):
                    continue
                done = False
                self._complete_part(part, receivers_to_complete, readout.origins_ns)
                recomputed[part.component.label or part.component.kind] = len(receivers_to_complete)
            rounds.append(dict(round=round_number, candidates=int(candidate.sum()),
                               recomputed=recomputed))
            if done:
                return rounds
        raise RuntimeError("source composition did not converge; raise max_rounds")

    def _complete_part(self, part, receivers, origins_ns):
        """Replace estimates with detailed responses for the requested OMs."""
        started = process_time()
        detailed_response = self._run(part.component, time_origin_ns=origins_ns[receivers],
                                      selection_extra_charge=None, receivers=receivers)
        part.charge_pe[receivers] = detailed_response.charge_components_pe
        part.bins_pe[receivers] = detailed_response.components_pe
        part.spectrum_pe[:, receivers] = detailed_response.spectrum_ge2_pe
        part.detailed[receivers] = True
        part.runs.append(dict(receivers=receivers.tolist(), cpu_seconds=process_time() - started))

    def _event_metadata(self, parts, readout, *, signal, rounds, supplied_clock,
                        wall_start_s, cpu_start_s):
        """Record the OM selection, component routes and clock convention."""
        return dict(
            route="lighthit.event", elapsed_seconds=perf_counter() - wall_start_s,
            cpu_seconds=process_time() - cpu_start_s, threshold_pe=readout.threshold_pe,
            time_origin=("supplied event clock" if supplied_clock else
                         "earliest arrival from any step of the event, fastest group speed"),
            selection="summed charge of all sources; OMs completed in every source while "
                      "max(q0, 0) + safety*(|q1| + |q_ge2|) of estimated sources can reach the threshold",
            safety=self.safety, completion_rounds=rounds, active_modules=int(signal.active.sum()),
            event_components=[dict(self._describe(part.component), runs=part.runs,
                                   charge_pe=float(part.charge_pe.sum()),
                                   detailed_modules=int(part.detailed.sum()))
                              for part in parts],
            inactive_charge_may_be_estimated=bool(np.any(~signal.detailed)),
            route_fallbacks=list(self.route_fallbacks.values()),
            computed_orders=list(ORDER_COLUMNS))


@dataclass(frozen=True)
class _EventReadout:
    """Detector, time grid, candidate threshold and clock of an event.

    Attributes
    ----------
    detector : DetectorArray
        The OMs.
    edges_ns : numpy.ndarray
        Bin edges relative to the clock, ns, shape ``(B + 1,)``.
    threshold_pe : float
        :math:`\\min(Q_\\mathrm{min}, Q_\\mathrm{detail})`, pe.
    origins_ns : numpy.ndarray
        :math:`t_{0,d}`, ns, shape ``(D,)``.
    """
    detector: DetectorArray
    edges_ns: np.ndarray
    threshold_pe: float
    origins_ns: np.ndarray


@dataclass(frozen=True)
class _RoutedComponents:
    """The parts of the first pass, in input order, and their common frequency grid.

    Attributes
    ----------
    parts : list of _Part
        One per component.
    omega_per_ns : numpy.ndarray
        Frequencies shared by the routes, rad/ns, shape ``(F,)``.
    """
    parts: list[_Part]
    omega_per_ns: np.ndarray


@dataclass(frozen=True)
class _EventSignal:
    """Sum over the components of an event.

    Attributes
    ----------
    charge_pe : numpy.ndarray
        :math:`Q_{d,o}`, pe, shape ``(D, 3)``.
    bins_pe : numpy.ndarray
        :math:`H_{d,b,o}`, pe, shape ``(D, B, 3)``; zero on inactive OMs.
    spectrum_pe : numpy.ndarray
        Spectrum of the order ≥2 light, shape ``(F, D)``.
    active : numpy.ndarray
        ``(D,)`` bool, the OMs that carry bins.
    detailed : numpy.ndarray
        ``(D,)`` bool, True where every component has the OM in detail.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    spectrum_pe: np.ndarray
    active: np.ndarray
    detailed: np.ndarray


#: Tolerance on the frequency grids of the routes, 1/ns. The grids come from
#: the same configuration, so this only absorbs float64 round-off.
_OMEGA_TOLERANCE_PER_NS = 1e-12

#: Tolerance on the per-OM clocks of a route, ns: round-off of origins up to
#: about 1e3 ns.
_ORIGIN_TOLERANCE_NS = 1e-9


def _check_readout(response, omega_per_ns, origins_ns, component):
    """Check the component's frequency grid and per-OM clock."""
    if omega_per_ns is None:
        omega_per_ns = np.asarray(response.omega_per_ns)
    elif not np.allclose(response.omega_per_ns, omega_per_ns, rtol=0,
                         atol=_OMEGA_TOLERANCE_PER_NS):
        raise ValueError("source routes use different RTE frequency grids")
    if not np.allclose(response.time_origin_ns, origins_ns, rtol=0, atol=_ORIGIN_TOLERANCE_NS):
        raise ValueError(f"{component.kind} route did not use the event clock")
    return omega_per_ns


def _partial_response(component, response, *, started):
    """Save the charge estimates and the bins computed in detail."""
    detailed = np.asarray(response.active, bool).copy()
    mask = response.metadata.get("fine_charge_mask")
    if mask is not None:
        detailed |= np.asarray(mask, bool)
    # Sources outside the radial range contribute exactly zero.
    detailed |= np.all(np.asarray(response.charge_components_pe) == 0.0, axis=1)
    return _Part(
        component=component, charge_pe=np.asarray(response.charge_components_pe, float).copy(),
        bins_pe=np.where(detailed[:, None, None], response.components_pe, 0.0),
        spectrum_pe=np.asarray(response.spectrum_ge2_pe).copy(), detailed=detailed,
        runs=[dict(receivers="all", cpu_seconds=process_time() - started,
                   route_active=int(np.count_nonzero(response.active)),
                   route_metadata_keys=sorted(response.metadata))])


def _screening_charge(parts: list[_Part], n_modules: int, safety: float) -> np.ndarray:
    r"""Upper bound of the summed charge per OM, pe, shape ``(D,)``.

    .. math::
        Q^\mathrm{screen}_d = \sum_a \begin{cases}
            \sum_o Q_{a,d,o} & \text{detailed},\\
            \max(Q_{a,d,0},0) + f\,(|Q_{a,d,1}|+|Q_{a,d,\ge2}|) & \text{estimated.}
        \end{cases}

    Example
    -------
    An exact component with charges (1, 0.5, 0.5) and an estimated one with
    (1, 0.5, 0.5) at :math:`f=3`: :math:`2 + (1 + 3\cdot1) = 6`.

    >>> charge_pe = np.array([[1.0, 0.5, 0.5]])
    >>> detailed = _Part(None, charge_pe, None, None, np.array([True]))
    >>> estimated = _Part(None, charge_pe, None, None, np.array([False]))
    >>> _screening_charge([detailed, estimated], n_modules=1, safety=3.0).tolist()
    [6.0]
    """
    upper_pe = np.zeros(n_modules)
    for part in parts:
        charge_pe = part.charge_pe
        inflated_pe = np.maximum(charge_pe[:, 0], 0.0) + safety * np.abs(charge_pe[:, 1:]).sum(axis=1)
        upper_pe += np.where(part.detailed, charge_pe.sum(axis=1), inflated_pe)
    return upper_pe


def _sum_responses(parts: list[_Part], readout: _EventReadout) -> _EventSignal:
    """Add charges, bins and spectra in input component order.

    An OM is active when it is in detail in every component and its summed
    charge reaches ``threshold_pe``; for a zero threshold, when that charge is
    not zero (empty OMs carry no bins). An OM above the threshold without
    detail in some component is an error.
    """
    charge_pe = sum(part.charge_pe for part in parts)
    detailed = np.logical_and.reduce([part.detailed for part in parts])
    above_threshold = charge_pe.sum(axis=1) >= readout.threshold_pe
    if np.any(above_threshold & ~detailed):
        raise RuntimeError("an OM above threshold lacks the detailed charge of a source")
    if readout.threshold_pe == 0:
        active = detailed & (np.abs(charge_pe).sum(axis=1) > 0)
    else:
        active = above_threshold & detailed
    bins_pe = np.zeros((len(readout.origins_ns), len(readout.edges_ns) - 1, len(ORDER_COLUMNS)))
    bins_pe[active] = sum(part.bins_pe for part in parts)[active]
    spectrum_pe = sum(part.spectrum_pe for part in parts)
    return _EventSignal(charge_pe=charge_pe, bins_pe=bins_pe, spectrum_pe=spectrum_pe,
                        active=active, detailed=detailed)


#: Manifest next to a laser table that declares its kernel settings (receiver).
LASER_DATA = "laser-data.json"
LASER_DATA_SCHEMA = "lighthit/laser-data/1"

#: Readout window of a calibration flash, ns from the arrival of its direct
#: light at the OM (``docs/event-and-laser.md``): that of the events.
LASER_WINDOW_NS = READOUT_WINDOW_NS

#: Harmonics of the emission law kept for a flash with an axis. A Gaussian
#: beam of sigma 15 degrees has converged at 32; 64 with the filter of
#: :func:`lighthit.directed_flash.series_filter` also serves narrower ones
#: (measured in ``docs/directed-flash.md``).
DIRECTED_SOURCE_DEGREE = 64

#: End of the quadrature over the wavenumber for a flash with an axis, 1/m. The
#: harmonic l of the source needs k r > l, and the taper cuts from half of this
#: value on. With the 8 1/m of an isotropic flash an OM at 3 m lost up to 34 % of
#: the orders >= 2 of a 5 degree beam; from 24 to 40 1/m they move by less than 0.1 %.
DIRECTED_K_MAX_PER_M = 24.0


def laser_settings(cache_directory: str | Path | None, *, required: bool = True) -> dict:
    """Kernel settings declared by ``cache_directory/laser-data.json``.

    The manifest marks a laser table referenced to the first entry into the
    glass. A laser table without the manifest is referenced to the OM centre
    and is not read: ``required`` raises; otherwise the result is ``{}``, the
    defaults, for a table still to be built.

    Parameters
    ----------
    cache_directory : str or Path or None
        Directory of the laser table; ``None`` for no table.
    required : bool
        Raise when the manifest is missing.

    Returns
    -------
    dict
        Fields to apply to the laser kernel configuration.

    Example
    -------
    >>> laser_settings(None)
    {}
    """
    if cache_directory is None:
        return {}
    path = Path(cache_directory).expanduser() / LASER_DATA
    if not path.is_file():
        if required:
            raise FileNotFoundError(
                f"{path} is missing: a laser table without it is referenced to the OM centre; "
                "only tables referenced to the first entry into the glass are read. Build the "
                "glass laser table (lighthit-laser-table) or pass cache_policy='build'")
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != LASER_DATA_SCHEMA:
        raise ValueError(f"{path}: unknown laser data schema {data.get('schema')!r}")
    return dict(data.get("kernel_settings") or {})


def flash_receiver_settings(manifest: str | Path, *, source_degree: int = 0) -> dict:
    """Glass settings of a flash taken from a bundle's ``shower-data.json``.

    The flash sees the receiver of the shower and muon routes: the scattering
    degree and the vertex numerics of the manifest. An isotropic flash has
    only :math:`l = 0`, source degree 0; a flash with an axis takes
    :data:`DIRECTED_SOURCE_DEGREE` and its harmonics are resolved up to
    :data:`DIRECTED_K_MAX_PER_M`.

    Parameters
    ----------
    manifest : str or Path
        ``tables/shower-data.json`` of a glass bundle.
    source_degree : int
        Highest harmonic of the emission law.

    Returns
    -------
    dict
        ``scattering_degree``, ``source_degree`` and ``receiver_vertex``, and
        ``k_max_per_m`` if the source has harmonics; to be passed to
        :func:`laser_config` as ``kernel_settings``.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> manifest = dict(kernel_settings=dict(scattering_degree=4,
    ...                                      receiver_vertex=dict(angular_pairs=8)))
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "shower-data.json"
    ...     _ = path.write_text(json.dumps(manifest))
    ...     flash_receiver_settings(path)
    ...     flash_receiver_settings(path, source_degree=64)["k_max_per_m"]
    {'scattering_degree': 4, 'source_degree': 0, 'receiver_vertex': {'angular_pairs': 8}}
    24.0
    """
    settings = json.loads(Path(manifest).read_text(encoding="utf-8")).get("kernel_settings") or {}
    # bundles built before the field was dropped name their receiver; the glass is the only one left
    if settings.get("scattered_receiver", "first-entry") != "first-entry" or "receiver_vertex" not in settings:
        raise ValueError(f"{manifest} declares no first-entry receiver")
    glass = dict(scattering_degree=int(settings["scattering_degree"]), source_degree=source_degree,
                 receiver_vertex=dict(settings["receiver_vertex"]))
    if source_degree > 0:
        glass["k_max_per_m"] = DIRECTED_K_MAX_PER_M
    return glass


def laser_config(detector: DetectorArray, *, cache_directory: str | Path | None,
                 bin_ns: float = READOUT_BIN_NS, cache_policy: str = "require",
                 omega_per_ns: ArrayLike | None = None, max_radius_m: float | None = None,
                 kernel_settings: dict | None = None,
                 radial_range_m: tuple[float, float] | None = None) -> KernelConfig:
    """Kernel settings of a point calibration flash on the whole detector.

    The radial range is the one given here, else the one declared by the
    settings of the table, else the distances from the centroid of the
    detector to its OMs (``point_source_radial_range``); ``max_radius_m``
    replaces the upper end of the last.
    The cache is built once per wavelength (``cache_policy="build"``) and then
    reused with ``"require"``.

    ``kernel_settings`` (by default those declared by ``laser-data.json`` in
    ``cache_directory``) replace configuration fields, as the shower and muon
    manifests do. Scattered light is counted at the first entry into the glass
    sphere (directional table, source degree 0).

    The default bin width of 5 ns and the readout window :data:`LASER_WINDOW_NS`
    follow the flash readout in ``docs/event-and-laser.md``. The kernel's
    frequency grid applies unless ``omega_per_ns`` or the manifest supplies one.
    The k-space panel is ``min(K_PANEL_MAX_PER_M, 2 pi / r_max)``
    (:func:`lighthit.green.panel_width_per_m`), so that
    the oscillation :math:`\\sin(kr)/(kr)` up to the largest radius :math:`r_\\max`
    is resolved.

    Parameters
    ----------
    detector : DetectorArray
        The OMs; the radial range is taken from their centroid.
    cache_directory : str or Path or None
        Directory of the laser table and of ``laser-data.json``.
    bin_ns : float
        Bin width of the readout, ns.
    cache_policy : {"require", "build"}
        ``"build"`` builds the table once per wavelength, ``"require"`` only
        reads it.
    omega_per_ns : array-like, optional
        Frequency grid, rad/ns; the kernel default when omitted.
    max_radius_m : float, optional
        Replaces the upper radius of the range, m; must exceed its lower end.
    kernel_settings : dict, optional
        Replaces fields of the configuration; the manifest's settings when
        omitted.
    radial_range_m : (float, float), optional
        Replaces the range taken from the centroid, m: the distances from one
        flash to the OMs (:meth:`lighthit.Detector.response` without a table).

    Returns
    -------
    KernelConfig
        The readout, radial domain and cache settings for the laser.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> detector = example_kernel([[-5., 0., 0.], [5., 0., 0.]]).detector
    >>> config = laser_config(detector, cache_directory=None, cache_policy="build")
    >>> np.diff(config.relative_time_edges_ns[:2]).tolist()
    [5.0]
    >>> config.relative_time_edges_ns[[0, -1]].tolist()
    [-60.0, 740.0]
    """
    from . import KernelConfig, GeometryRegion, point_source_radial_range
    from .green import panel_width_per_m
    from .receiver_data import decode_settings
    settings = dict(laser_settings(cache_directory, required=cache_policy == "require")
                    if kernel_settings is None else kernel_settings)
    declared_range_m = settings.pop("radial_range_m", None)
    if radial_range_m is not None or max_radius_m is not None:
        # the panel declared with the table belongs to the declared range
        if declared_range_m is not None:
            settings.pop("k_panel_per_m", None)
    else:
        radial_range_m = declared_range_m
    if radial_range_m is not None:
        if max_radius_m is not None:
            raise ValueError("give radial_range_m or max_radius_m, not both")
        radial_range = tuple(map(float, radial_range_m))
    else:
        radial_range = point_source_radial_range(detector, GeometryRegion.from_positions(detector.positions_m).centroid_m)
    if max_radius_m is not None:
        maximum = float(max_radius_m)
        if not np.isfinite(maximum) or maximum <= radial_range[0]:
            raise ValueError("max_radius_m must exceed the radial minimum")
        radial_range = (radial_range[0], maximum)
    config = KernelConfig(
        **({} if omega_per_ns is None else {"omega_per_ns": omega_per_ns}),
        relative_time_edges_ns=window_edges_ns(bin_ns, LASER_WINDOW_NS),
        radial_range_m=radial_range,
        k_panel_per_m=panel_width_per_m(radial_range[1]),
        cache_directory=cache_directory, cache_policy=cache_policy)
    if settings:
        config = replace(config, **decode_settings(settings, cache_directory or "."))
    return config


def laser_kernel(medium: SpectralMedium, detector: DetectorArray, *,
                 cache_directory: str | Path | None, **options: object) -> TransportKernel:
    """``TransportKernel`` for :meth:`EventTransport.flash` (see :func:`laser_config`).

    Returns
    -------
    TransportKernel
        One point-flash kernel on the detector geometry.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> setup = example_kernel([[-5., 0., 0.], [5., 0., 0.]])
    >>> kernel = laser_kernel(setup.medium, setup.detector, cache_directory=None,
    ...                       cache_policy="build")
    >>> kernel.detector is setup.detector
    True
    """
    from .transport import TransportKernel
    return TransportKernel(medium, detector,
                           laser_config(detector, cache_directory=cache_directory, **options))
