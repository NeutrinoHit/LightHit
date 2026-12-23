"""One entry for every calculation: a detector with its tables, and its response.

A :class:`Detector` is the model of the medium and the OMs together with the
tables of its routes. :meth:`Detector.response` takes any source LightHit
knows and returns the light in every OM per time bin:

- a calibration flash (:class:`lighthit.IsotropicFlash`), through the laser table;
- a Geant4 event of lighthit-g4 (``Simulation.run(..., particles="all")``):
  a fast muon, primary or of a tau decay, goes through the muon route, all
  other light through the shower route, on one clock;
- the light elements of a shower (:class:`lighthit.SpectralLightElements`);
- a list of :class:`lighthit.event.SourceComponent`.

The data are found through the environment
(``docs/use/10-commands-and-variables.md``): ``LIGHTHIT_DATA`` is the bundle with ``model/bgvd-model.npz``
and ``tables/``; ``LIGHTHIT_LASER_DATA`` is the laser table.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from numpy.typing import ArrayLike

from .bgvd import BGVDModel, load_model
from .event import EventTransport, SourceComponent, laser_kernel
from .transport import HybridTransportResponse, KernelConfig, TransportKernel, TransportResponse

MODEL_FILE = Path("model") / "bgvd-model.npz"
RTE_CACHE = Path("tables") / "rte-cache"
MUON_PDG = 13
TAU_PDG = 15

#: Kinetic energy at birth from which a muon goes through the muon route, GeV. A
#: slower muon bends where it stops, and the muon route puts its light on straight
#: lines. Against single steps, muons of 5-45 GeV: the charge of an optical module
#: (OM) differs by at most 0.017 of its Poisson error in the shower route and by up to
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
        tables next to it. Without it only a flash can be transported.
    laser : Path, optional
        Directory of the laser table (``tools/tables/build_glass_laser.py``).
    threads : int, optional
        Threads of the shower and muon routes; the route default when omitted.

    """

    def __init__(self, model: BGVDModel, *, data: str | Path | None = None,
                 laser: str | Path | None = None, threads: int | None = None) -> None:
        self.model = model
        self.data = None if data is None else Path(data).expanduser()
        self.laser = None if laser is None else Path(laser).expanduser()
        self.threads = threads
        self._transport: EventTransport | None = None

    @classmethod
    def open(cls, data: str | Path | None = None, *, laser: str | Path | None = None,
             threads: int | None = None) -> Detector:
        """The detector of a data bundle.

        ``data`` defaults to ``$LIGHTHIT_DATA`` and ``laser`` to
        ``$LIGHTHIT_LASER_DATA``. The model is ``data/model/bgvd-model.npz``.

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
        return cls(load_model(model_path), data=data, laser=laser, threads=threads)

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

        Returns
        -------
        Detector
            A detector with fewer OMs and the same data.
        """
        model = replace(self.model, detector=self.model.detector.subset(np.asarray(oms)))
        return Detector(model, data=self.data, laser=self.laser, threads=self.threads)

    def transport(self) -> EventTransport:
        """The :class:`lighthit.event.EventTransport` behind :meth:`response`."""
        if self._transport is None:
            kernel = None
            if self.data is not None:
                config = KernelConfig(cache_directory=self.data / RTE_CACHE,
                                      cache_policy="require")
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
            Clock origins, one per OM; the event clock when omitted.
        progress : callable, optional
            ``progress("component", record)`` after each source of an event.

        Returns
        -------
        TransportResponse or HybridTransportResponse
            ``charge_pe`` per OM, ``bins_pe`` per OM and bin, ``active`` OMs,
            ``time_origin_ns`` and the bin edges.
        """
        from .sources import DirectedFlash, IsotropicFlash
        transport = self.transport()
        if isinstance(source, (IsotropicFlash, DirectedFlash)):
            if transport.laser_kernel is None and self.laser is not None:
                # the laser table is read on the first flash only
                transport.laser_kernel = laser_kernel(self.model.medium, self.model.detector,
                                                      cache_directory=self.laser)
            if transport.laser_kernel is None:
                raise ValueError("the waveform of a flash needs the laser table: "
                                 "Detector.open(laser=...) or LIGHTHIT_LASER_DATA; "
                                 "Detector.flash_charge gives the charge without it")
            return transport.flash(source)
        if transport.kernel is None:
            raise ValueError("events need the data bundle: Detector.open(path) or LIGHTHIT_DATA")
        return transport(self.components(source), progress=progress,
                         time_origin_ns=time_origin_ns)

    def flash_charge(self, flash) -> np.ndarray:
        """Charge of a flash in every OM, all orders, without a laser table.

        The charge is the spectrum at zero frequency, so one frequency is
        solved in memory instead of the 321 of a table. The radial range runs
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
        from .event import DIRECTED_SOURCE_DEGREE, EventTransport, flash_receiver_settings, laser_config
        from .geometry import MINIMUM_RANGE_M, RANGE_MARGIN
        from .sources import DirectedFlash
        if self.data is None:
            raise ValueError("the charge of a flash takes the glass settings of the bundle: "
                             "Detector.open(path) or LIGHTHIT_DATA")
        distance_m = np.linalg.norm(self.model.detector.positions_m - flash.position_m, axis=1)
        low_m = MINIMUM_RANGE_M[0]
        if np.any(distance_m < low_m):
            raise ValueError(f"the flash is closer than {low_m:g} m to an OM")
        source_degree = DIRECTED_SOURCE_DEGREE if isinstance(flash, DirectedFlash) else 0
        config = laser_config(self.model.detector, cache_directory=None, cache_policy="build",
                              omega_per_ns=np.zeros(1),
                              radial_range_m=(low_m, RANGE_MARGIN * float(distance_m.max())),
                              kernel_settings=flash_receiver_settings(
                                  self.data / "tables" / "shower-data.json", source_degree=source_degree))
        kernel = TransportKernel(self.model.medium, self.model.detector, config=config)
        return EventTransport(None, laser_kernel=kernel).flash(flash).charge_pe

    def direct(self, source: object) -> DirectLight:
        """Order 0 alone: the light that reaches each OM without scattering.

        Needs no table, so it runs right after installation. ``source`` is a
        lighthit-g4 event, light elements or a list of components
        (:meth:`components`); each source has its own clock
        (:func:`lighthit.event.common_time_origins`).

        Returns
        -------
        DirectLight
            ``charge_pe`` (D,), ``bins_pe`` (D, B), ``time_origin_ns`` (D,)
            and the bin edges relative to the origin, ns.
        """
        from .direct_ring import direct_ring
        from .event import common_time_origins
        config = KernelConfig(cache_directory=None, cache_policy="require")
        kernel = TransportKernel(self.model.medium, self.model.detector, config=config)
        sources = [part.source for part in self.components(source)]
        origins_ns = common_time_origins(kernel, sources)
        edges_ns = kernel.config.relative_time_edges_ns
        charge_pe = np.zeros(self.n_oms)
        bins_pe = np.zeros((self.n_oms, len(edges_ns) - 1))
        for item in sources:
            light = direct_ring(kernel, item, origins_ns, edges_ns)
            charge_pe += light.charge_pe
            bins_pe += light.bins_pe
        return DirectLight(charge_pe=charge_pe, bins_pe=bins_pe, time_origin_ns=origins_ns,
                           relative_time_edges_ns=edges_ns)

    @staticmethod
    def components(source: object) -> list[SourceComponent]:
        """The sources of an event, one per route.

        A lighthit-g4 event (``tracks`` and ``particles``) is split by
        particle: each primary muon, and each muon born in the decay of a
        primary tau, is a muon component with its descendants if its kinetic
        energy is at least ``MUON_ROUTE_MIN_GEV``. The light of all other
        particles, slower muons and the tau itself included, is one shower
        component. Light elements are a shower; a list of components is
        returned as it is.

        Returns
        -------
        list of SourceComponent
            The sources of the event.
        """
        from .sources import G4Shower, SpectralLightElements
        if isinstance(source, SourceComponent):
            return [source]
        if isinstance(source, SpectralLightElements):
            return [SourceComponent("shower", replace(source, cone_model="spectral"))]
        if hasattr(source, "tracks") and hasattr(source, "particles"):
            return _g4_components(source.tracks, source.particles, G4Shower)
        items = list(source)
        if not all(isinstance(item, SourceComponent) for item in items):
            raise TypeError("a source is an IsotropicFlash, a lighthit-g4 event, "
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


def _g4_components(tracks: np.ndarray, particles: np.ndarray, g4_shower) -> list[SourceComponent]:
    """Muon and shower components of the track rows of one Geant4 event."""
    from .streamed import element_particles, particle_ancestry
    if "parent_uid" not in particles.dtype.names:
        raise ValueError("the event needs the full particle table: "
                         "Simulation.run(..., particles='all')")
    # multiple scattering turns the particle inside a step: direction_kappa keeps this spread of the cone
    light = g4_shower.from_rows(tracks).elements
    particle = element_particles(particles, light.uid)
    in_muon = np.zeros(len(light), dtype=bool)
    components = []
    for uid in _muon_component_uids(particles["uid"][np.unique(particle)], particles):
        # the family of every particle, then of the particle of every step
        ancestry = particle_ancestry(particles, particles["uid"], uid)
        family = ancestry["element_family"][particle]
        in_family = family >= 0
        in_muon |= in_family
        muon = replace(light.subset(in_family), cone_model="spectral")
        ancestry["element_family"] = family[in_family]
        components.append(SourceComponent("muon", muon, ancestry=ancestry, primary_uid=uid,
                                          label=f"muon {uid}"))
    # the particles outside the muon components may be too slow to radiate: then no shower
    in_shower = ~in_muon
    if np.any(in_shower):
        shower = replace(light.subset(in_shower), cone_model="spectral")
        components.insert(0, SourceComponent("shower", shower, label="shower"))
    return components


__all__ = ["Detector", "DirectLight"]
