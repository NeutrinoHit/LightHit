r"""One entry for every calculation: a detector with its tables, and its response.

Why
---
A user has a source of light and a directory of tables and wants the light in
every optical module (OM). Which route transports the source, which tables it
reads and on which clock the bins run is the same choice every time, so it is
made here once.

Notation
--------
====================  ==========================  =====================================
symbol                name in the code            unit and meaning
====================  ==========================  =====================================
:math:`D`             ``n_oms``                   number of OMs
:math:`Q_d`           ``charge_pe``               expected photoelectrons of an OM
:math:`h_{db}`        ``bins_pe``                 the same per time bin
:math:`t_{0,d}`       ``time_origin_ns``          ns, clock origin of an OM
:math:`\Delta t`      ``bin_ns``                  ns, width of a time bin
:math:`E`             ``e_kin_GeV``               GeV, kinetic energy of a muon at birth
====================  ==========================  =====================================

Method
------
1. **Data** (:meth:`Detector.open`). ``LIGHTHIT_DATA`` names the bundle with
   ``model/bgvd-model.npz`` and ``tables/``, ``LIGHTHIT_LASER_DATA`` the laser
   table (``docs/use/10-commands-and-variables.md``). The tables are read at
   the first response that needs them.
2. **Sources** (:meth:`Detector.components`). An event is a list of
   components, each with its route:

   - a muon with its descendants takes the muon route if it is primary or born
     in the decay of a primary tau, and if :math:`E \ge` ``MUON_ROUTE_MIN_GEV``;
   - all other light of a lighthit-g4 event (``Simulation.run(...,
     particles="all")``), and the light elements of a shower
     (:class:`lighthit.SpectralLightElements`), take the shower route.

3. **Response** (:meth:`Detector.response`). A flash goes through the laser
   table, the components of an event through their routes on one clock
   (:class:`lighthit.event.EventTransport`).
4. **Without tables**: the charge of a flash at zero frequency
   (:meth:`Detector.flash_charge`) and the direct light of an event
   (:meth:`Detector.direct`).

The time bins of steps 3 and 4 are :math:`\Delta t` wide and cover
:data:`lighthit.readout.READOUT_WINDOW_NS` (:func:`lighthit.readout.window_edges_ns`).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from numpy.typing import ArrayLike

from .bgvd import BGVDModel, load_model
from .event import (DIRECTED_SOURCE_DEGREE, EventTransport, SourceComponent, common_time_origins,
                    flash_receiver_settings, laser_config, laser_kernel)
from .geometry import MINIMUM_RANGE_M, RANGE_MARGIN
from .readout import READOUT_BIN_NS, window_edges_ns
from .sources import DirectedFlash, G4Shower, IsotropicFlash, SpectralLightElements
from .transport import HybridTransportResponse, KernelConfig, TransportKernel, TransportResponse

#: Files of a data bundle, relative to its directory.
MODEL_FILE = Path("model") / "bgvd-model.npz"
RTE_CACHE = Path("tables") / "rte-cache"
SHOWER_MANIFEST = Path("tables") / "shower-data.json"

#: Particle numbers of the PDG.
MUON_PDG = 13
TAU_PDG = 15

#: Kinetic energy at birth from which a muon goes through the muon route, GeV. A
#: slower muon bends where it stops, and the muon route puts its light on straight
#: lines. Against single steps, muons of 5-45 GeV: the charge of an OM
#: differs by at most 0.017 of its Poisson error in the shower route and by up to
#: 0.055 in the muon route. The shower route is also faster up to 45 GeV and slower
#: from 62 GeV (docs/muon-route.md, "Slow muons").
MUON_ROUTE_MIN_GEV = 50.


def _environment_path(name: str) -> Path | None:
    """The directory named by the environment variable ``name``, if set."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


@dataclass(frozen=True)
class DirectLight:
    """Order 0 of :meth:`Detector.direct`: charge and time bins per OM.

    Attributes
    ----------
    charge_pe : (D,) array
        Photoelectrons of direct light per OM.
    bins_pe : (D, B) array
        The same per time bin.
    time_origin_ns : (D,) array
        Clock origin of each OM, ns.
    relative_time_edges_ns : (B + 1,) array
        Bin edges relative to the origin, ns.
    """

    charge_pe: np.ndarray
    bins_pe: np.ndarray
    time_origin_ns: np.ndarray
    relative_time_edges_ns: np.ndarray


class Detector:
    """The medium, the OMs and the tables of the routes.

    Parameters
    ----------
    model : BGVDModel
        Water, OM response and geometry (:func:`lighthit.load_model`).
    data : Path, optional
        The data bundle: ``tables/rte-cache`` and the prepared shower and muon
        tables next to it. A flash through the laser table and :meth:`direct`
        need no bundle.
    laser : Path, optional
        Directory of the laser table (``lighthit-laser-table``).
    threads : int, optional
        Threads of the shower and muon routes; the route default when omitted.
    bin_ns : float
        Width of a time bin :math:`\\Delta t`, ns. The direct light of an event needs
        :math:`\\Delta t \\ge R\\,n_g/c`, about 1 ns for a sphere of 17 inches;
        narrower bins are refused with the smallest width in the message
        (:func:`lighthit.direct_ring.require_ring`). Bins narrower than 2.6 ns
        show no more of the orders :math:`\\ge 2` than wider ones: their
        spectrum ends at :data:`lighthit.readout.OMEGA_MAX_PER_NS`, and the
        bins next to a sharp front can be slightly negative.

    Example
    -------
    >>> from lighthit.examples.synthetic import baikal_like_model
    >>> detector = Detector(baikal_like_model(strings=2, modules=3), bin_ns=2.5)
    >>> detector.n_oms, len(detector.edges_ns) - 1
    (6, 320)
    """

    def __init__(self, model: BGVDModel, *, data: str | Path | None = None,
                 laser: str | Path | None = None, threads: int | None = None,
                 bin_ns: float = READOUT_BIN_NS) -> None:
        self.model = model
        self.data = None if data is None else Path(data).expanduser()
        self.laser = None if laser is None else Path(laser).expanduser()
        self.threads = threads
        self.bin_ns = bin_ns
        self.edges_ns = window_edges_ns(bin_ns)
        self._transport: EventTransport | None = None

    @classmethod
    def open(cls, data: str | Path | None = None, *, laser: str | Path | None = None,
             threads: int | None = None, bin_ns: float = READOUT_BIN_NS) -> Detector:
        """The detector of a data bundle (step 1).

        Parameters
        ----------
        data : str or Path, optional
            The bundle, ``$LIGHTHIT_DATA`` when omitted.
        laser : str or Path, optional
            The laser table, ``$LIGHTHIT_LASER_DATA`` when omitted.
        threads : int, optional
            Threads of the routes (:class:`Detector`).
        bin_ns : float
            Width of a time bin, ns (:class:`Detector`).

        Returns
        -------
        Detector
            The detector; its tables are opened on the first response.

        Example
        -------
        >>> Detector.open("/no/such/bundle")  # doctest: +ELLIPSIS
        Traceback (most recent call last):
        ...
        FileNotFoundError: ...
        """
        data = Path(data).expanduser() if data is not None else _environment_path("LIGHTHIT_DATA")
        if data is None:
            raise ValueError("no data bundle: pass Detector.open(path) or set LIGHTHIT_DATA")
        model_path = data / MODEL_FILE
        if not model_path.is_file():
            raise FileNotFoundError(f"{model_path} is missing: LIGHTHIT_DATA must hold "
                                    f"{MODEL_FILE} and tables/")
        if laser is None:
            laser = _environment_path("LIGHTHIT_LASER_DATA")
        return cls(load_model(model_path), data=data, laser=laser, threads=threads, bin_ns=bin_ns)

    @property
    def n_oms(self) -> int:
        """Number of OMs."""
        return int(self.model.detector.positions_m.shape[0])

    def subset(self, oms: ArrayLike) -> Detector:
        """The same detector restricted to the OMs ``oms`` (indices or a mask).

        Tables of events are reused as they are. So is a laser table whose
        ``laser-data.json`` declares ``radial_range_m``. A table without that
        entry takes its range from the centroid of the OMs, and a flash on a
        subset then needs a table built for that subset.

        Parameters
        ----------
        oms : array of int or (D,) array of bool
            Numbers of the wanted OMs or a mask over all of them; at least one OM.

        Returns
        -------
        Detector
            A detector with fewer OMs and the same data.

        Example
        -------
        >>> from lighthit.examples.synthetic import baikal_like_model
        >>> Detector(baikal_like_model(strings=2, modules=3)).subset([0, 2]).n_oms
        2
        """
        oms = np.asarray(oms)
        is_mask = oms.dtype == bool and oms.shape == (self.n_oms,)
        is_list = np.issubdtype(oms.dtype, np.integer)
        if not (is_mask and oms.any() or is_list and oms.size):
            raise ValueError(f"a subset needs the numbers of its OMs or a mask over all {self.n_oms} OMs, "
                             "and at least one OM")
        model = replace(self.model, detector=self.model.detector.subset(oms))
        return Detector(model, data=self.data, laser=self.laser, threads=self.threads, bin_ns=self.bin_ns)

    def transport(self) -> EventTransport:
        """The :class:`lighthit.event.EventTransport` behind :meth:`response`."""
        if self._transport is None:
            kernel = None
            if self.data is not None:
                config = KernelConfig(cache_directory=self.data / RTE_CACHE, cache_policy="require",
                                      relative_time_edges_ns=self.edges_ns)
                kernel = TransportKernel(self.model.medium, self.model.detector, config=config)
            self._transport = EventTransport(kernel, threads=self.threads)
        return self._transport

    def response(self, source: object, *, time_origin_ns: ArrayLike | None = None,
                 progress: Callable[[str, dict], None] | None = None
                 ) -> TransportResponse | HybridTransportResponse:
        """Light of ``source`` in every OM per time bin, all scattering orders.

        Parameters
        ----------
        source : IsotropicFlash, DirectedFlash, lighthit-g4 event, SpectralLightElements or list of SourceComponent
            What emits the light (module docstring).
        time_origin_ns : (D,) array, optional
            Clock origins, one per OM; the event clock when omitted. A flash
            has a clock of its own and takes none.
        progress : callable, optional
            ``progress("component", record)`` after each source of an event.

        Returns
        -------
        TransportResponse or HybridTransportResponse
            ``charge_pe`` per OM, ``bins_pe`` per OM and bin, ``active`` OMs,
            ``time_origin_ns`` and the bin edges.

        Example
        -------
        The light of an event needs the tables of a bundle:

        >>> from lighthit.direct_ring import example_step
        >>> from lighthit.examples.synthetic import baikal_like_model
        >>> Detector(baikal_like_model(strings=2, modules=3)).response(example_step())
        Traceback (most recent call last):
        ...
        ValueError: events need the data bundle: Detector.open(path) or LIGHTHIT_DATA
        """
        transport = self.transport()
        if isinstance(source, (IsotropicFlash, DirectedFlash)):
            if transport.laser_kernel is None:
                transport.laser_kernel = self._laser_kernel()
            return transport(source, time_origin_ns=time_origin_ns)
        if transport.kernel is None:
            raise ValueError("events need the data bundle: Detector.open(path) or LIGHTHIT_DATA")
        return transport(self.components(source), progress=progress, time_origin_ns=time_origin_ns)

    def _laser_kernel(self) -> TransportKernel:
        """The kernel on the laser table, read on the first flash."""
        if self.laser is None:
            raise ValueError("the waveform of a flash needs the laser table: "
                             "Detector.open(laser=...) or LIGHTHIT_LASER_DATA; "
                             "Detector.flash_charge gives the charge without it")
        return laser_kernel(self.model.medium, self.model.detector, cache_directory=self.laser, bin_ns=self.bin_ns)

    def flash_charge(self, flash) -> np.ndarray:
        """Charge of a flash in every OM, all orders, without a laser table.

        The charge is the spectrum at zero frequency, so one frequency is
        solved in memory instead of all those of a table. The radial range runs
        from :data:`lighthit.geometry.MINIMUM_RANGE_M` [0] to
        :data:`lighthit.geometry.RANGE_MARGIN` times the distance of the
        farthest OM from the flash; the glass settings are those of the
        bundle (:func:`lighthit.event.flash_receiver_settings`). Meant for a
        few OMs (:meth:`subset`); see the chapter on the laser for measured
        times.

        Parameters
        ----------
        flash : IsotropicFlash or DirectedFlash
            A flash with an axis is solved with the
            :data:`lighthit.event.DIRECTED_SOURCE_DEGREE` harmonics of its law.

        Returns
        -------
        (D,) array
            Photoelectrons per OM, orders 0, 1 and >= 2 summed.
        """
        if self.data is None:
            raise ValueError("the charge of a flash takes the glass settings of the bundle: "
                             "Detector.open(path) or LIGHTHIT_DATA")

        manifest = self.data / SHOWER_MANIFEST
        if not manifest.is_file():
            raise FileNotFoundError(f"{manifest} is missing: the charge of a flash takes the glass settings from it")

        # 1. the distances the table in memory must cover
        distance_m = np.linalg.norm(self.model.detector.positions_m - flash.position_m, axis=1)
        nearest_m = MINIMUM_RANGE_M[0]
        if np.any(distance_m < nearest_m):
            raise ValueError(f"the flash is closer than {nearest_m:g} m to an OM: leave this OM out (Detector.subset)")

        # 2. the kernel at zero frequency, with the glass of the bundle
        source_degree = DIRECTED_SOURCE_DEGREE if isinstance(flash, DirectedFlash) else 0
        glass = flash_receiver_settings(manifest, source_degree=source_degree)
        config = laser_config(self.model.detector, cache_directory=None, cache_policy="build",
                              omega_per_ns=np.zeros(1), kernel_settings=glass,
                              radial_range_m=(nearest_m, RANGE_MARGIN * float(distance_m.max())))
        kernel = TransportKernel(self.model.medium, self.model.detector, config=config)

        # 3. its charge
        return EventTransport(None, laser_kernel=kernel).flash(flash).charge_pe

    def direct(self, source: object) -> DirectLight:
        """Order 0 alone: the light that reaches each OM without scattering.

        Needs no table, so it runs right after installation. ``source`` is a
        lighthit-g4 event, light elements or a list of components
        (:meth:`components`); all of them share one clock per OM
        (:func:`lighthit.event.common_time_origins`).

        Returns
        -------
        DirectLight
            ``charge_pe`` (D,), ``bins_pe`` (D, B), ``time_origin_ns`` (D,)
            and the bin edges relative to the origin, ns.

        Example
        -------
        >>> from lighthit.direct_ring import example_step
        >>> from lighthit.examples.synthetic import baikal_like_model
        >>> light = Detector(baikal_like_model(strings=2, modules=3)).direct(example_step())
        >>> light.charge_pe.shape, light.bins_pe.shape
        ((6,), (6, 160))
        """
        # numba is needed here only
        from .direct_ring import direct_ring

        # 1. the sources and a kernel without tables
        sources = [part.source for part in self.components(source)]
        if not sources:
            raise ValueError("an event needs at least one source component")
        config = KernelConfig(cache_directory=None, cache_policy="require", relative_time_edges_ns=self.edges_ns)
        kernel = TransportKernel(self.model.medium, self.model.detector, config=config)

        # 2. the common clock
        origins_ns = common_time_origins(kernel, sources)

        # 3. the direct light of every source on it
        charge_pe = np.zeros(self.n_oms)
        bins_pe = np.zeros((self.n_oms, len(self.edges_ns) - 1))
        for item in sources:
            light = direct_ring(kernel, item, origins_ns, self.edges_ns)
            charge_pe += light.charge_pe
            bins_pe += light.bins_pe
        return DirectLight(charge_pe=charge_pe, bins_pe=bins_pe, time_origin_ns=origins_ns,
                           relative_time_edges_ns=self.edges_ns)

    @staticmethod
    def components(source: object) -> list[SourceComponent]:
        """The sources of an event with their routes (step 2).

        A lighthit-g4 event (``tracks`` and ``particles``) gives one muon
        component for every fast muon and one shower component with all other
        light, slower muons and the tau itself included. Light elements are a
        shower; a list of components is returned as it is.

        Parameters
        ----------
        source : lighthit-g4 event, SpectralLightElements, SourceComponent or list of SourceComponent

        Returns
        -------
        list of SourceComponent
            The sources of the event.

        Example
        -------
        >>> from lighthit.direct_ring import example_step
        >>> [part.kind for part in Detector.components(example_step())]
        ['shower']
        """
        if isinstance(source, SourceComponent):
            return [source]
        if isinstance(source, SpectralLightElements):
            return [SourceComponent("shower", replace(source, cone_model="spectral"))]
        if hasattr(source, "tracks") and hasattr(source, "particles"):
            return _g4_components(source.tracks, source.particles)
        items = list(source) if isinstance(source, Iterable) else [source]
        if any(isinstance(item, (IsotropicFlash, DirectedFlash)) for item in items):
            raise TypeError("a flash is no part of an event and has no components: "
                            "Detector.response(flash) gives its light by scattering order")
        if not all(isinstance(item, SourceComponent) for item in items):
            raise TypeError("a source is an IsotropicFlash, a DirectedFlash, a lighthit-g4 event, "
                            "SpectralLightElements or a list of SourceComponent")
        return items


def _muon_component_uids(radiating_uid: np.ndarray, particles: np.ndarray) -> list[int]:
    """The muons of one Geant4 event that go through the muon route.

    They are the primary muons and the muons whose parent is a primary tau, from
    ``MUON_ROUTE_MIN_GEV`` on. A muon without light of its own (born outside the
    water) stays with the shower: its descendants have no track to follow.

    Parameters
    ----------
    radiating_uid : (N,) int array
        ``uid`` of the particle of every light element of the event.
    particles : structured array
        All particles of the event (``uid``, ``parent_uid``, ``pdgid``, ``e_kin_GeV``).

    Returns
    -------
    list of int
        ``uid`` of the muons, in the order of the particle table.

    Example
    -------
    A primary tau (1) decays to a muon (2); a pion (3) of the same vertex
    decays to a muon (4), and a primary muon (5) is slow: both stay with the shower:

    >>> particles = np.array([(1, 0, 15, 900.), (2, 1, 13, 400.), (3, 0, 211, 90.), (4, 3, -13, 70.), (5, 0, 13, 20.)],
    ...                      dtype=[("uid", int), ("parent_uid", int), ("pdgid", int), ("e_kin_GeV", float)])
    >>> _muon_component_uids(np.array([1, 2, 3, 4, 5]), particles)
    [2]
    """
    species = np.abs(particles["pdgid"])
    primary = particles["parent_uid"] == 0
    primary_taus = particles["uid"][primary & (species == TAU_PDG)]
    from_tau = np.isin(particles["parent_uid"], primary_taus)
    radiates = np.isin(particles["uid"], radiating_uid)
    fast = particles["e_kin_GeV"] >= MUON_ROUTE_MIN_GEV
    selected = (species == MUON_PDG) & (primary | from_tau) & radiates & fast
    return [int(uid) for uid in particles["uid"][selected]]


def _g4_components(tracks: np.ndarray, particles: np.ndarray) -> list[SourceComponent]:
    """The shower component, if there is one, and the muon components of a Geant4 event (step 2)."""
    from .streamed import element_particles, particle_ancestry
    if "parent_uid" not in particles.dtype.names:
        raise ValueError("the event needs the full particle table: "
                         "Simulation.run(..., particles='all')")
    # 1. the light of every step; multiple scattering turns the particle inside
    # a step, and direction_kappa of from_rows keeps this spread of the cone
    light = G4Shower.from_rows(tracks).elements
    particle = element_particles(particles, light.uid)

    # 2. every fast muon with its family
    muons = []
    in_muon = np.zeros(len(light), dtype=bool)
    for uid in _muon_component_uids(particles["uid"][np.unique(particle)], particles):
        # the family of every particle, then of the particle of every step
        ancestry = particle_ancestry(particles, particles["uid"], uid)
        family = ancestry["element_family"][particle]
        in_family = family >= 0
        in_muon |= in_family
        ancestry["element_family"] = family[in_family]
        muon = replace(light.subset(in_family), cone_model="spectral")
        muons.append(SourceComponent("muon", muon, ancestry=ancestry, primary_uid=uid, label=f"muon {uid}"))

    # 3. the rest is one shower; the particles outside the muons may be too slow to radiate
    if np.all(in_muon):
        return muons
    shower = replace(light.subset(~in_muon), cone_model="spectral")
    return [SourceComponent("shower", shower, label="shower"), *muons]


__all__ = ["Detector", "DirectLight"]
