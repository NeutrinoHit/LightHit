r"""Compose the optical response of an event.

Why
---
One Geant4 event from ``lighthit-g4`` can contain a shower and a muon at
the same vertex, several showers, or a muon bundle. Light is additive.
The arrival bins must share a clock per optical module (OM), and OM
selection for detailed readout depends on the summed light of the event.

Notation
--------
=========================  =========================  ====================
Symbol                     Code                       Unit
=========================  =========================  ====================
:math:`t_{0,d}`            ``time_origin_ns``         ns
:math:`Q_{a,d,o}`          ``charge``                 photoelectrons
:math:`H_{a,d,b,o}`        ``bins``                   photoelectrons
:math:`Q_\mathrm{min}`     ``threshold_pe``           photoelectrons
:math:`f`                  ``safety``                 dimensionless
=========================  =========================  ====================

Method
------
1. Establish the OM clock. For each stored component, use the earliest step
   start plus the minimum group delay from that step to the OM. Taking the
   minimum over components gives :math:`t_{0,d} = \min_a t_{0,a,d}`.
   Streamed showers share their stored clock, shifted earlier by whole bins
   if necessary so that their direct light remains exact.
2. Transport each :class:`SourceComponent` through :mod:`lighthit.shower` or
   :mod:`lighthit.muon`. A component holds stored charged steps or a streamed
   source. Showers go first: their charges are then known to the muon
   selection. Each route takes the charges of the components already run as
   ``selection_extra_charge``.
3. Complete each candidate OM in every component that has only estimated
   its charge there. A receiver is a candidate when the sum of its screening
   charges reaches :math:`Q_\mathrm{min}`. For a component with estimated
   charge, use :math:`\max(Q_0,0)+f(|Q_1|+|Q_{\ge2}|)`. Components already
   computed in detail contribute their exact summed charge. Repeat until no
   candidate requires another evaluation.
4. Add :math:`Q_{d,o}=\sum_a Q_{a,d,o}` and, on active OMs,
   :math:`H_{d,b,o}=\sum_a H_{a,d,b,o}`. Keep direct, single-scattered
   and multiply scattered light in separate order columns. The returned
   spectrum holds the multiply scattered contribution. Every active OM
   carries bins from all components, and inactive charges may be estimates.

A single component keeps its route response and clock, with event metadata
added. A calibration flash (:class:`lighthit.IsotropicFlash`) is
transported alone with its monochromatic kernel. See
``docs/event-and-laser.md`` for the event clock and OM selection.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .transport import HybridTransportResponse

if TYPE_CHECKING:
    from .model import DetectorArray, SpectralMedium
    from .muon import MuonData, MuonTransport
    from .shower import ShowerData, ShowerTransport
    from .sources import IsotropicFlash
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
    """
    kind: str
    source: object
    ancestry: dict | None = None
    primary_uid: int | None = None
    label: str = ""

    def __post_init__(self):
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


def _align_streamed_clocks(origins_ns, streamed):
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
    """Accumulated result of one component."""
    component: SourceComponent
    charge: np.ndarray
    bins: np.ndarray
    spectrum: np.ndarray
    detailed: np.ndarray
    runs: list = field(default_factory=list)


class EventTransport:
    """All scattering orders for an event given as a list of sources.

    ``kernel`` is the event kernel (spectral cache with the 65/321-frequency
    grids). The muon and shower routes are created on first use from the
    prepared tables next to its cache (``muon_data``/``shower_data`` override).
    ``laser_kernel`` is the monochromatic kernel for calibration flashes.
    ``safety`` inflates scattered charges that a route only estimated when
    deciding which OMs must be completed in every source.
    """

    def __init__(self, kernel: TransportKernel | None, *,
                 muon_data: MuonData | str | Path | None = None,
                 shower_data: ShowerData | str | Path | None = None,
                 laser_kernel: TransportKernel | None = None,
                 threads: int | None = None, safety: float = 3.0, max_rounds: int = 4) -> None:
        """Remember the kernels. The routes open their tables lazily.

        The data paths and thread count default to each route's settings.
        The laser kernel is optional for events without a flash.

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
        if not np.isfinite(safety) or safety < 1 or int(max_rounds) < 1:
            raise ValueError("safety must be >= 1 and max_rounds positive")
        self.kernel = kernel
        self.laser_kernel = laser_kernel
        self.muon_data, self.shower_data = muon_data, shower_data
        self.threads, self.safety, self.max_rounds = threads, float(safety), int(max_rounds)
        self._muon = self._shower = None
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

    def _run(self, component, **options):
        """One route call for one component (full detector or ``receivers``).

        A muon whose track the muon route refuses (a primary-track line through
        the centre of an OM) is transported by the shower route instead; the
        substitution is recorded in ``route_fallbacks``. Tracks passing an OM
        closer than 3 m need no fallback: both routes add the near-field clamp
        (``lighthit.near_field``).
        """
        key = id(component)
        if component.kind == "shower" or key in self.route_fallbacks:
            return self.shower_route()(component.source, **options)
        try:
            return self.muon_route()(component.source, component.ancestry,
                                     primary_uid=int(component.primary_uid), **options)
        except ValueError as error:
            if "unvalidated inner" not in str(error):
                raise
            self.route_fallbacks[key] = dict(label=component.label, reason=str(error),
                                             route="lighthit.shower")
            return self.shower_route()(component.source, **options)

    def __call__(self, components: Iterable[SourceComponent] | IsotropicFlash, *,
                 progress: Callable[[str, dict], None] | None = None,
                 time_origin_ns: ArrayLike | None = None) -> HybridTransportResponse | TransportResponse:
        """Response (``HybridTransportResponse``) of the event's sources.

        ``components`` is a list of :class:`SourceComponent`, or a single
        :class:`lighthit.IsotropicFlash` (transported by ``laser_kernel``).
        ``time_origin_ns`` replaces the event clock (:func:`common_time_origins`)
        by the caller's, one origin per OM.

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
        from .sources import IsotropicFlash
        from .transport import detail_threshold
        if isinstance(components, IsotropicFlash):
            return self.flash(components)
        # each source route lowers its own kernel's threshold to the detail
        # threshold; the event's ``active`` is set at ``threshold_pe`` here
        return detail_threshold(self.kernel).report(
            self._components(components, progress, time_origin_ns))

    def _components(self, components, progress, time_origin_ns=None):
        """The event response of a list of source components."""
        from .sources import IsotropicFlash
        components = list(components)
        if not components:
            raise ValueError("an event needs at least one source component")
        if any(isinstance(item, IsotropicFlash) for item in components):
            raise ValueError("a calibration flash is transported alone (different kernel)")
        self.route_fallbacks = {}
        if len(components) == 1:
            response = self._run(components[0], **({} if time_origin_ns is None
                                                    else dict(time_origin_ns=time_origin_ns)))
            response.metadata["event_components"] = [self._describe(components[0])]
            response.metadata["route_fallbacks"] = list(self.route_fallbacks.values())
            return response
        return self._compose(components, progress, time_origin_ns)

    def flash(self, flash: IsotropicFlash) -> TransportResponse:
        """Isotropic calibration flash through the monochromatic laser kernel.

        Returns
        -------
        TransportResponse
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
        if self.laser_kernel is None:
            raise ValueError("a calibration flash needs EventTransport(laser_kernel=...)")
        response = self.laser_kernel.transport(flash)
        response.metadata["route"] = "lighthit.transport (isotropic flash)"
        return response

    @staticmethod
    def _describe(component):
        """Metadata record of a component."""
        return dict(kind=component.kind, label=component.label, elements=len(component.source),
                    primary_uid=component.primary_uid)

    def _compose(self, components, progress, time_origin_ns=None):
        """Several sources on one clock with one OM selection (module docstring)."""
        began, cpu = perf_counter(), process_time()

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
            supplied_clock=time_origin_ns is not None, began=began, cpu=cpu)
        return HybridTransportResponse(
            detector=readout.detector, omega_per_ns=routed.omega_per_ns,
            relative_time_edges_ns=readout.edges_ns, spectrum_ge2_pe=signal.spectrum,
            components_pe=signal.bins, charge_components_pe=signal.charge,
            time_origin_ns=readout.origins_ns, active=signal.active, method="event",
            metadata=metadata)

    def _readout(self, components, time_origin_ns):
        """Use the first route's OM geometry, clock and selection threshold."""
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
        return _EventReadout(kernel.detector, edges_ns, threshold_pe, origins_ns)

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
            known_charge_pe += part.charge.sum(axis=1)
            if progress:
                progress("component", self._describe(component))
        return _RoutedComponents(parts, omega_per_ns)

    def _complete_candidates(self, parts, readout):
        """Recompute unfinished candidate OMs until no candidates need detail."""
        rounds = []
        for round_number in range(self.max_rounds):
            wanted = _screening_charge(parts, len(readout.origins_ns), self.safety) >= readout.threshold_pe
            recomputed = {}
            done = True
            for part in parts:
                need = np.flatnonzero(wanted & ~part.detailed & (np.abs(part.charge).sum(axis=1) > 0))
                if not len(need):
                    continue
                done = False
                self._complete_part(part, need, readout.origins_ns)
                recomputed[part.component.label or part.component.kind] = len(need)
            rounds.append(dict(round=round_number, candidates=int(wanted.sum()), recomputed=recomputed))
            if done:
                return rounds
        raise RuntimeError("source composition did not converge; raise max_rounds")

    def _complete_part(self, part, receivers, origins_ns):
        """Replace estimates with detailed responses for the requested OMs."""
        started = process_time()
        local = self._run(part.component, time_origin_ns=origins_ns[receivers],
                          selection_extra_charge=None, receivers=receivers)
        part.charge[receivers] = local.charge_components_pe
        part.bins[receivers] = local.components_pe
        part.spectrum[:, receivers] = local.spectrum_ge2_pe
        part.detailed[receivers] = True
        part.runs.append(dict(receivers=receivers.tolist(), cpu_seconds=process_time() - started))

    def _event_metadata(self, parts, readout, *, signal, rounds, supplied_clock, began, cpu):
        """Record the OM selection, component routes and clock convention."""
        return dict(
            route="lighthit.event", elapsed_seconds=perf_counter() - began,
            cpu_seconds=process_time() - cpu, threshold_pe=readout.threshold_pe,
            time_origin=("supplied event clock" if supplied_clock else
                         "earliest arrival from any step of the event, fastest group speed"),
            selection="summed charge of all sources; OMs completed in every source while "
                      "q0 + safety*(|q1|+|q2|) of estimated sources can reach the threshold",
            safety=self.safety, completion_rounds=rounds, active_modules=int(signal.active.sum()),
            event_components=[dict(self._describe(part.component), runs=part.runs,
                                   charge_pe=float(part.charge.sum()),
                                   detailed_modules=int(part.detailed.sum()))
                              for part in parts],
            inactive_charge_may_be_estimated=bool(np.any(~signal.detailed)),
            route_fallbacks=list(self.route_fallbacks.values()),
            computed_orders=[0, 1, ">=2"])


@dataclass(frozen=True)
class _EventReadout:
    detector: DetectorArray
    edges_ns: np.ndarray
    threshold_pe: float
    origins_ns: np.ndarray


@dataclass(frozen=True)
class _RoutedComponents:
    parts: list[_Part]
    omega_per_ns: np.ndarray


@dataclass(frozen=True)
class _EventSignal:
    charge: np.ndarray
    bins: np.ndarray
    spectrum: np.ndarray
    active: np.ndarray
    detailed: np.ndarray


def _check_readout(response, omega_per_ns, origins_ns, component):
    """Check the component's frequency grid and per-OM clock."""
    if omega_per_ns is None:
        omega_per_ns = np.asarray(response.omega_per_ns)
    elif not np.allclose(response.omega_per_ns, omega_per_ns, rtol=0, atol=1e-12):
        raise ValueError("source routes use different RTE frequency grids")
    if not np.allclose(response.time_origin_ns, origins_ns, rtol=0, atol=1e-9):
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
        component=component, charge=np.asarray(response.charge_components_pe, float).copy(),
        bins=np.where(detailed[:, None, None], response.components_pe, 0.0),
        spectrum=np.asarray(response.spectrum_ge2_pe).copy(), detailed=detailed,
        runs=[dict(receivers="all", cpu_seconds=process_time() - started,
                   route_active=int(np.count_nonzero(response.active)),
                   route_metadata_keys=sorted(response.metadata))])


def _screening_charge(parts, count, safety):
    """Sum exact charges and inflated estimates for OM screening."""
    upper_pe = np.zeros(count)
    for part in parts:
        charge_pe = part.charge
        inflated_pe = np.maximum(charge_pe[:, 0], 0.0) + safety * np.abs(charge_pe[:, 1:]).sum(axis=1)
        upper_pe += np.where(part.detailed, charge_pe.sum(axis=1), inflated_pe)
    return upper_pe


def _sum_responses(parts, readout):
    """Add charges, bins and spectra in input component order."""
    charge = sum(part.charge for part in parts)
    detailed = np.logical_and.reduce([part.detailed for part in parts])
    above_threshold = charge.sum(axis=1) >= readout.threshold_pe
    active = above_threshold & detailed
    if readout.threshold_pe == 0:
        active = detailed & (np.abs(charge).sum(axis=1) > 0)
    if np.any(above_threshold & ~detailed):
        raise RuntimeError("an OM above threshold lacks the detailed charge of a source")
    bins = np.zeros((len(readout.origins_ns), len(readout.edges_ns) - 1, 3))
    bins[active] = sum(part.bins for part in parts)[active]
    spectrum = sum(part.spectrum for part in parts)
    return _EventSignal(charge=charge, bins=bins, spectrum=spectrum, active=active,
                        detailed=detailed)


#: Manifest next to a laser table that declares its kernel settings (receiver).
LASER_DATA = "laser-data.json"
LASER_DATA_SCHEMA = "lighthit/laser-data/1"


def laser_settings(cache_directory: str | Path | None, *, required: bool = True) -> dict:
    """Kernel settings declared by ``cache_directory/laser-data.json``.

    The manifest marks a laser table referenced to the first entry into the
    glass. Without it ``required`` raises (a table written before the manifest
    existed is centre-referenced and not supported); otherwise ``{}``, the
    defaults, for a table still to be built.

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
    import json
    path = Path(cache_directory).expanduser() / LASER_DATA
    if not path.is_file():
        if required:
            raise FileNotFoundError(
                f"{path} is missing: laser tables without it are centre-referenced and not "
                "supported; build the glass laser table (tools/tables/build_glass_laser.py) "
                "or pass cache_policy='build'")
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("schema") != LASER_DATA_SCHEMA:
        raise ValueError(f"{path}: unknown laser data schema {data.get('schema')!r}")
    return dict(data.get("kernel_settings") or {})


def laser_config(detector: DetectorArray, *, cache_directory: str | Path | None,
                 bin_ns: float = 5.0, cache_policy: str = "require",
                 omega_per_ns: ArrayLike | None = None, max_radius_m: float | None = None,
                 kernel_settings: dict | None = None) -> KernelConfig:
    """Kernel settings of a point calibration flash on the whole detector.

    One position-independent radial range is derived from the detector
    centroid (``point_source_radial_range``); ``max_radius_m`` extends it.
    The cache is built once per wavelength (``cache_policy="build"``) and then
    reused with ``"require"``.

    ``kernel_settings`` (by default those declared by ``laser-data.json`` in
    ``cache_directory``) replace configuration fields, as the shower and muon
    manifests do. Scattered light is counted at the first entry into the glass
    sphere (directional table, source degree 0).

    The default bin width and readout window follow the flash readout in
    ``docs/event-and-laser.md``. The kernel's frequency grid applies unless
    ``omega_per_ns`` or the manifest supplies one.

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
    """
    from dataclasses import replace
    from . import KernelConfig, describe_geometry, point_source_radial_range
    from .receiver_data import decode_settings
    radial_range = point_source_radial_range(detector, describe_geometry(detector).centroid_m)
    if max_radius_m is not None:
        maximum = float(max_radius_m)
        if not np.isfinite(maximum) or maximum <= radial_range[0]:
            raise ValueError("max_radius_m must exceed the radial minimum")
        radial_range = (radial_range[0], maximum)
    config = KernelConfig(
        **({} if omega_per_ns is None else {"omega_per_ns": omega_per_ns}),
        relative_time_edges_ns=np.arange(-60., 740. + bin_ns, bin_ns),
        radial_range_m=radial_range, k_panel_per_m=min(0.04, 2 * np.pi / radial_range[1]),
        cache_directory=cache_directory, cache_policy=cache_policy)
    settings = (laser_settings(cache_directory, required=cache_policy == "require")
                if kernel_settings is None else dict(kernel_settings))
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
