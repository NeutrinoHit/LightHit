"""One entry for every calculation: a detector with its tables, and its response.

A :class:`Detector` is the model of the medium and the OMs together with the
tables of its routes. :meth:`Detector.response` takes any source LightHit
knows and returns the light in every OM per time bin:

- a calibration flash (:class:`lighthit.IsotropicFlash`), through the laser table;
- a Geant4 event of lighthit-g4 (``Simulation.run(..., particles="all")``):
  every primary muon goes through the muon route, all other light through the
  shower route, on one clock;
- the light elements of a shower (:class:`lighthit.SpectralLightElements`);
- a list of :class:`lighthit.event.SourceComponent`.

The data are found through the environment (``docs/book`` chapter
"Environment"): ``LIGHTHIT_DATA`` is the bundle with ``model/bgvd-model.npz``
and ``tables/``; ``LIGHTHIT_LASER_DATA`` is the laser table.
"""

from __future__ import annotations

import os
from dataclasses import replace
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


def _environment_path(name: str) -> Path | None:
    """The directory named by the environment variable ``name``, if set."""
    value = os.environ.get(name)
    return Path(value).expanduser() if value else None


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

        Tables of events are reused as they are. A laser table depends on the
        extent of the detector (its radial range is taken from the centroid of
        the OMs), so a flash on a subset needs a table built for that subset.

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
            flash_kernel = None
            if self.laser is not None:
                flash_kernel = laser_kernel(self.model.medium, self.model.detector,
                                            cache_directory=self.laser)
            self._transport = EventTransport(kernel, laser_kernel=flash_kernel,
                                             threads=self.threads)
        return self._transport

    def response(self, source: object, *, time_origin_ns: ArrayLike | None = None,
                 progress: Callable[[str, dict], None] | None = None
                 ) -> TransportResponse | HybridTransportResponse:
        """Light of ``source`` in every OM per time bin, all scattering orders.

        Parameters
        ----------
        source : IsotropicFlash, lighthit-g4 event, SpectralLightElements or list of SourceComponent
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
        from .sources import IsotropicFlash
        transport = self.transport()
        if isinstance(source, IsotropicFlash):
            if transport.laser_kernel is None:
                raise ValueError("a flash needs the laser table: Detector.open(laser=...) "
                                 "or LIGHTHIT_LASER_DATA")
            return transport.flash(source)
        if transport.kernel is None:
            raise ValueError("events need the data bundle: Detector.open(path) or LIGHTHIT_DATA")
        return transport(self.components(source), progress=progress,
                         time_origin_ns=time_origin_ns)

    @staticmethod
    def components(source: object) -> list[SourceComponent]:
        """The sources of an event, one per route.

        A lighthit-g4 event (``tracks`` and ``particles``) is split by primary:
        each primary muon with its descendants is a muon component, the light
        of all other particles one shower component. Light elements are a
        shower; a list of components is returned as it is.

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


def _g4_components(tracks: np.ndarray, particles: np.ndarray, g4_shower) -> list[SourceComponent]:
    """Muon and shower components of the track rows of one Geant4 event."""
    from .streamed import particle_ancestry
    if "parent_uid" not in particles.dtype.names:
        raise ValueError("the event needs the full particle table: "
                         "Simulation.run(..., particles='all')")
    primaries = particles[particles["parent_uid"] == 0]
    muon_uids = [int(uid) for uid in primaries["uid"][np.abs(primaries["pdgid"]) == MUON_PDG]]
    in_muon = np.zeros(len(tracks), dtype=bool)
    components = []
    for uid in muon_uids:
        rows = particle_ancestry(particles, tracks["uid"], uid)["element_family"] >= 0
        in_muon |= rows
        muon = replace(g4_shower.from_rows(tracks[rows]).elements,
                       cone_model="spectral", direction_kappa=None)
        ancestry = particle_ancestry(particles, muon.uid, uid)
        components.append(SourceComponent("muon", muon, ancestry=ancestry, primary_uid=uid,
                                          label=f"muon {uid}"))
    if np.any(~in_muon):
        shower = replace(g4_shower.from_rows(tracks[~in_muon]).elements, cone_model="spectral")
        components.insert(0, SourceComponent("shower", shower, label="shower"))
    return components


__all__ = ["Detector"]
