"""High-level multi-wavelength transport API."""
from dataclasses import asdict, dataclass, field, replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
import json
import os

import numpy as np

from ._version import VERSION
from .cache import CacheGrid, ResponseCache, acceptance_coefficients
from .directional import DirectionalCache, acceptance_bandwidth
from .green import SolverSettings
from .model import DetectorArray, SpectralMedium, WavelengthQuadrature
from .readout import inverse_bins, readout_bins
from .single import single_bins
from .receiver_vertex import ReceiverVertexConfig
from .receiver import SphereSurface
from .sources import (CherenkovTrack, G4Shower, IsotropicFlash,
                      SpectralLightElements, SyntheticShower)


@dataclass(frozen=True)
class KernelConfig:
    """Numerical and operational settings shared by all source engines."""
    # Keep the established 0.00375 ns^-1 spacing (and therefore its long
    # 2*pi/delta-omega image period), while resolving the physical-time bins
    # with a substantially wider band.  Increasing only omega_max with the old
    # 41 nodes would move periodic Fourier images into the readout window.
    omega_per_ns: np.ndarray = field(default_factory=lambda: np.linspace(0.0, 1.2, 321))
    relative_time_edges_ns: np.ndarray = field(
        default_factory=lambda: np.arange(-60.0, 740.0 + 5.0, 5.0))
    # Scattered light integrates exp(-mu_a(lambda) r) over the detected
    # spectrum. The Baikal absorption has a narrow transparency window
    # (0.042 /m near 496 nm, kinked table) that nine nodes miss: orders 1 and
    # >=2 then lose 6 % at 50 m and 15-30 % beyond 80 m. 32 nodes keep the
    # spectral integral within 1 % to 200 m.
    wavelength_nodes: int = 32
    wavelength_range_nm: tuple[float, float] | None = None
    scattering_degree: int = 96
    source_degree: int = 32
    azimuthal_degree: int = 4
    cell_m: float = 0.12
    k_max_per_m: float = 8.0
    k_panel_per_m: float = 0.04
    k_order: int = 10
    radial_range_m: tuple[float, float] = (3.0, 300.0)
    radial_nodes: int = 220
    angular_backend: str = "auto"
    acceptance_degree: int | None = None
    acceptance_tolerance: float = 1e-10
    receiver_block: int = 8
    threshold_pe: float = 0.01
    # OMs whose estimated charge reaches ``detail_threshold_pe`` are computed in
    # detail by the event routes (ShowerTransport, MuonTransport,
    # EventTransport); ``active`` still means at least ``threshold_pe``. None:
    # the same as ``threshold_pe``. See ``detail_threshold``.
    detail_threshold_pe: float | None = None
    cache_directory: str | Path | None = None
    cache_policy: str = "build"
    readout_omega_per_ns: np.ndarray | None = None
    scattered_receiver: str = 'centre'
    receiver_vertex: ReceiverVertexConfig | None = None
    first_entry_tables: str | Path | None = None

    def __post_init__(self):
        omega = np.asarray(self.omega_per_ns, float)
        edges = np.asarray(self.relative_time_edges_ns, float)
        if (omega.ndim != 1 or not len(omega) or omega[0] != 0
                or not np.isfinite(omega).all() or np.any(np.diff(omega) <= 0)):
            raise ValueError("omega_per_ns must increase from zero")
        readout_omega = (None if self.readout_omega_per_ns is None else
                         np.asarray(self.readout_omega_per_ns, float))
        if readout_omega is not None and (
                readout_omega.ndim != 1 or len(readout_omega) < 2
                or readout_omega[0] != 0
                or not np.isclose(readout_omega[-1], omega[-1], rtol=0, atol=1e-12)
                or not np.isfinite(readout_omega).all()
                or np.any(np.diff(readout_omega) <= 0)):
            raise ValueError("readout_omega_per_ns must increase from zero to the cache cutoff")
        if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
                or np.any(np.diff(edges) <= 0)):
            raise ValueError("relative_time_edges_ns must strictly increase")
        if not 0 <= self.threshold_pe or not np.isfinite(self.threshold_pe):
            raise ValueError("threshold_pe must be finite and nonnegative")
        if self.detail_threshold_pe is not None and not (
                np.isfinite(self.detail_threshold_pe) and 0 <= self.detail_threshold_pe):
            raise ValueError("detail_threshold_pe must be finite and nonnegative")
        if self.angular_backend not in ("auto", "numpy", "numba"):
            raise ValueError("angular_backend must be 'auto', 'numpy' or 'numba'")
        if self.cache_policy not in ("build", "require"):
            raise ValueError("cache_policy must be 'build' or 'require'")
        if self.scattered_receiver not in ('centre','first-entry'):
            raise ValueError("scattered_receiver must be 'centre' or 'first-entry'")
        if self.receiver_vertex is not None and not isinstance(self.receiver_vertex,ReceiverVertexConfig):
            raise ValueError('receiver_vertex must be ReceiverVertexConfig or None')
        object.__setattr__(self, "omega_per_ns", omega)
        object.__setattr__(self, "readout_omega_per_ns", readout_omega)
        object.__setattr__(self, "relative_time_edges_ns", edges)


@dataclass(frozen=True)
class CacheProgress:
    """One cache-preparation event delivered to a progress callback."""
    kind: str
    wavelength_nm: float
    action: str
    completed: int = 0
    total: int = 0
    path: str | None = None
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class CacheBuildEntry:
    kind: str
    wavelength_nm: float
    status: str
    path: str | None
    elapsed_seconds: float

    def as_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class CacheBuildReport:
    """What an explicit :meth:`TransportKernel.build` call actually did."""
    entries: tuple[CacheBuildEntry, ...] = ()

    @property
    def built(self):
        return sum(entry.status == "built" for entry in self.entries)

    @property
    def loaded(self):
        return sum(entry.status in ("loaded", "memory") for entry in self.entries)

    def as_dict(self):
        return {"built": self.built, "loaded": self.loaded,
                "entries": [entry.as_dict() for entry in self.entries]}


class _ConsoleCacheProgress:
    def __init__(self):
        self._last_bucket = {}

    def plan(self, kernel, kinds, wavelengths, force):
        c = kernel.config
        print("Cache plan:")
        print(f"  kinds: {', '.join(kinds)}")
        print(f"  wavelengths: {len(wavelengths)}")
        print(f"  frequencies: {len(c.omega_per_ns)} "
              f"[0, {c.omega_per_ns[-1]:g}] ns^-1")
        print(f"  radii: {c.radial_nodes} "
              f"[{c.radial_range_m[0]:g}, {c.radial_range_m[1]:g}] m")
        directory = (Path(c.cache_directory).expanduser().resolve()
                     if c.cache_directory is not None else "memory only")
        print(f"  directory: {directory}")
        print(f"  force rebuild: {bool(force)}")

    def __call__(self, event):
        label = f"{event.kind} {event.wavelength_nm:g} nm"
        if event.action == "frequency":
            bucket = int(20 * event.completed / max(event.total, 1))
            key = (event.kind, event.wavelength_nm)
            if (event.completed not in (1, event.total)
                    and self._last_bucket.get(key) == bucket):
                return
            self._last_bucket[key] = bucket
            print(f"  {label}: {event.completed}/{event.total} frequencies")
        elif event.action == "loaded":
            print(f"  {label}: ready (loaded)")
        elif event.action == "memory":
            print(f"  {label}: ready (already in memory)")
        elif event.action == "built":
            print(f"  {label}: built in {event.elapsed_seconds:.2f} s")

    def complete(self, report):
        if report.built:
            print(f"Cache ready: built {report.built}, reused {report.loaded} table(s).")
        else:
            print(f"Cache ready: {report.loaded}/{len(report.entries)} compatible "
                  "table(s) found. Nothing to build. Pass force=True to rebuild.")


@dataclass
class TransportComponent:
    """One selected signal with the same OM and time axes as its response."""
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    time_origin_ns: np.ndarray
    relative_time_edges_ns: np.ndarray
    active: np.ndarray

    @property
    def rate_pe_per_ns(self):
        return self.bins_pe / np.diff(self.relative_time_edges_ns)[None, :]


class detail_threshold:
    """Run an event route with ``threshold_pe`` lowered to ``detail_threshold_pe``.

    Inside the ``with`` block the kernel's ``threshold_pe`` is the detail
    threshold, so every selection decision of the route (screens, predictors,
    adaptive candidates) computes in detail each OM whose estimate reaches it.
    ``report(response, extra)`` then sets ``active`` to the OMs whose charge
    (plus ``extra``, the light of other sources) reaches the original
    ``threshold_pe`` and records both thresholds. Each source route
    (ShowerTransport, MuonTransport) enters the block on its own kernel;
    EventTransport only calls ``report`` on the event response and uses the
    detail threshold in its completion rounds. A block entered while the
    kernel is already lowered does nothing.
    """

    def __init__(self, kernel):
        self.kernel = kernel
        self.config = None if kernel is None else kernel.config
        detail = None if kernel is None else kernel.config.detail_threshold_pe
        self.lowered = detail is not None and detail < self.config.threshold_pe

    def __enter__(self):
        if self.lowered:
            self.kernel.config = replace(self.config, threshold_pe=self.config.detail_threshold_pe,
                                         detail_threshold_pe=None)
        return self

    def __exit__(self, *exc):
        if self.lowered:
            self.kernel.config = self.config
        return False

    def report(self, response, extra=None):
        """``active`` at the original threshold; both thresholds in the metadata."""
        if not self.lowered:
            return response
        charge = np.asarray(response.charge_pe, float)
        if extra is not None:
            charge = charge + np.asarray(extra, float)
        response.active = np.asarray(response.active, bool) & (charge >= self.config.threshold_pe)
        response.metadata["threshold_pe"] = float(self.config.threshold_pe)
        response.metadata["detail_threshold_pe"] = float(self.config.detail_threshold_pe)
        response.metadata["active_modules"] = int(np.count_nonzero(response.active))
        return response


@dataclass
class TransportResponse:
    """Detector response already folded over wavelength and OM efficiency."""
    detector: DetectorArray
    omega_per_ns: np.ndarray
    relative_time_edges_ns: np.ndarray
    spectrum_pe: np.ndarray
    components_pe: np.ndarray
    charge_components_pe: np.ndarray
    time_origin_ns: np.ndarray
    active: np.ndarray
    method: str
    metadata: dict

    @property
    def charge_pe(self):
        return self.charge_components_pe.sum(axis=1)

    @property
    def bins_pe(self):
        return self.components_pe.sum(axis=2)

    def select(self, component="all"):
        """Select 0, 1, >=2, 0+1 or all from an already computed response.

        Selection is exact arithmetic on stored components, not a faster
        transport solve. ``0+1`` is the prompt signal often useful to callers.
        """
        choices = {0: (0,), 1: (1,), 2: (2,), "0": (0,), "1": (1,),
                   ">=2": (2,), "0+1": (0, 1), "all": (0, 1, 2)}
        if component not in choices:
            raise ValueError("component must be 0, 1, >=2, 0+1 or all")
        selected = choices[component]
        charge = self.charge_components_pe[:, selected].sum(axis=1)
        bins = self.components_pe[:, :, selected].sum(axis=2)
        return TransportComponent(charge, bins, self.time_origin_ns,
                                  self.relative_time_edges_ns, self.active)

    def components_at_frequency_cutoff(self, omega_max_per_ns):
        """Re-bin Fourier-derived orders using a prefix of the stored spectrum.

        Exact physical-time orders are copied unchanged.  This makes cutoff
        convergence checks cheap: build the widest frequency grid once, then
        compare nested cutoffs without rebuilding any transport cache.
        """
        cutoff = float(omega_max_per_ns)
        if not np.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("omega_max_per_ns must be finite and positive")
        mask = self.omega_per_ns <= cutoff + 1e-12
        if np.count_nonzero(mask) < 2:
            raise ValueError("frequency cutoff must retain at least two nodes")
        omega = self.omega_per_ns[mask]
        phase = np.exp(-1j * omega[:, None] * self.time_origin_ns[None, :])
        relative = self.spectrum_pe[mask] * phase[:, :, None]
        components = self.components_pe.copy()
        orders = self.metadata.get("fourier_inverted_orders", (1, 2))
        for order in orders:
            if order not in (1, 2):
                raise ValueError("fourier_inverted_orders may contain only 1 and 2")
            components[:, :, order] = inverse_bins(
                omega, relative[:, :, order], self.relative_time_edges_ns)
        return components

    def save(self, path):
        path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, omega_per_ns=self.omega_per_ns,
            relative_time_edges_ns=self.relative_time_edges_ns,
            spectrum_pe=self.spectrum_pe, components_pe=self.components_pe,
            charge_components_pe=self.charge_components_pe,
            time_origin_ns=self.time_origin_ns, active=self.active,
            metadata=json.dumps({"method": self.method, **self.metadata}, default=str))
        return path


@dataclass
class HybridTransportResponse:
    """Physical-time orders 0+1 and frequency-domain order >=2.

    Only the >=2 spectrum is available.  Keeping it separate prevents the
    prompt bins from being mistaken for an RTE approximation to order 1.
    """
    detector: DetectorArray
    omega_per_ns: np.ndarray
    relative_time_edges_ns: np.ndarray
    spectrum_ge2_pe: np.ndarray
    components_pe: np.ndarray
    charge_components_pe: np.ndarray
    time_origin_ns: np.ndarray
    active: np.ndarray
    method: str
    metadata: dict
    computed_orders: tuple = (0, 1, 2)

    @property
    def charge_pe(self):
        return self.charge_components_pe.sum(axis=1)

    @property
    def bins_pe(self):
        return self.components_pe.sum(axis=2)

    def select(self, component="all"):
        choices = {0: (0,), 1: (1,), 2: (2,), "0": (0,), "1": (1,),
                   ">=2": (2,), "0+1": (0, 1), "all": (0, 1, 2)}
        if component not in choices:
            raise ValueError("component must be 0, 1, >=2, 0+1 or all")
        selected = choices[component]
        return TransportComponent(
            self.charge_components_pe[:, selected].sum(axis=1),
            self.components_pe[:, :, selected].sum(axis=2),
            self.time_origin_ns, self.relative_time_edges_ns, self.active)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, omega_per_ns=self.omega_per_ns,
            relative_time_edges_ns=self.relative_time_edges_ns,
            spectrum_ge2_pe=self.spectrum_ge2_pe,
            components_pe=self.components_pe,
            charge_components_pe=self.charge_components_pe,
            time_origin_ns=self.time_origin_ns, active=self.active,
            metadata=json.dumps({"schema": "lighthit/hybrid-response/1",
                                 "method": self.method,
                                 "computed_orders": list(self.computed_orders),
                                 **self.metadata}, default=str))
        return path


class TransportKernel:
    """One medium and detector, many sources and selectable engines.

    No global state is used.  Build/load the wavelength-dependent transport
    tables once, then call :meth:`transport` for each event.
    """
    def __init__(self, medium: SpectralMedium, detector: DetectorArray,
                 config: KernelConfig | None = None):
        self.medium = medium
        self.detector = detector
        self.config = config or KernelConfig()
        low, high = (self.config.wavelength_range_nm
                     or self.medium.wavelength_range_nm)
        self.wavelength = WavelengthQuadrature.gauss_legendre(
            low, high, self.config.wavelength_nodes)
        self._caches = {}
        self._acceptance = None
        self._directional_caches = {}
        self._table_files = {}
        self._table_index = {}
        self._ge2_store = None
        self.last_build_report = CacheBuildReport()

    def _solver_settings(self):
        c = self.config
        return SolverSettings(c.scattering_degree, c.source_degree,
                              c.k_max_per_m, c.k_panel_per_m, c.k_order, True)

    def _receiver_contract(self):
        """Physical and numerical boundary shared by directional table keys."""
        if self.config.scattered_receiver=='centre':return {}
        surface=self.detector.receiver_surface
        if not isinstance(surface,SphereSurface):
            raise ValueError('first-entry scattered transport requires spherical glass geometry')
        radii=surface.radii(len(self.detector))
        if not np.allclose(radii,radii[0],rtol=1e-12,atol=0.):
            raise ValueError('one directional receiver bank requires a common glass radius')
        config=self.config.receiver_vertex or ReceiverVertexConfig()
        return dict(schema='lighthit/first-entry-sphere/1',radius_m=float(radii[0]),
            solver='boundary-jump-exact-free-tail',numerics=asdict(config),
            scattering_degree=self.config.scattering_degree)

    def _receiver_matches(self,contract):
        from ._portable import same_values
        expected=self._receiver_contract()
        return (not contract) if not expected else same_values(
            {key:contract.get(key) for key in expected},expected)

    def _bundle_matches(self,bundle):
        if not self._receiver_matches(bundle.get('receiver_contract') or {}):return False
        if self.config.scattered_receiver=='centre':return True
        keys=bundle.get('kernel_keys')
        return (keys is not None and len(keys)==len(self.wavelength.wavelength_nm)
            and all(key in self._directional_cache_aliases(float(wave)) for key,wave in zip(keys,self.wavelength.wavelength_nm)))

    def resolved_angular_backend(self):
        """Concrete angular backend selected by the configuration.

        ``auto`` uses Numba when the optional dependency is installed and the
        NumPy reference implementation otherwise. An explicit ``numba`` choice
        still fails clearly when the dependency is absent.
        """
        if self.config.angular_backend != "auto":
            return self.config.angular_backend
        try:
            available = find_spec("numba") is not None
        except (ImportError, ValueError):
            available = False
        return "numba" if available else "numpy"

    def acceptance(self):
        """Measured Legendre coefficients and bandwidth of the module response.

        Cached on the kernel: the shape is common to every module of a BGVD-like
        array, only the orientation differs, so this is computed once and the
        request rotates nothing but an axis.
        """
        if self._acceptance is None:
            bandwidth, alpha, residual = acceptance_bandwidth(
                self.detector.angular_acceptance,
                max_degree=max(2 * self.config.scattering_degree, 64),
                tolerance=self.config.acceptance_tolerance)
            probe = max(2 * self.config.scattering_degree, 64)
            if bandwidth >= probe and self.config.acceptance_degree is None:
                raise ValueError(
                    "the module acceptance is not band-limited: its Legendre "
                    f"coefficients are still above the tolerance at degree {probe}. "
                    "A response clipped at zero inside [-1, 1] does this. Set "
                    "KernelConfig.acceptance_degree explicitly to accept a "
                    "truncation, and read the reported residual.")
            if self.config.acceptance_degree is not None:
                requested = int(self.config.acceptance_degree)
                if requested < bandwidth:
                    residual = float(np.max(np.abs(alpha[requested + 1:]))
                                     / np.max(np.abs(alpha)))
                bandwidth = requested
            if bandwidth > self.config.scattering_degree:
                raise ValueError(
                    f"module acceptance needs degree {bandwidth}, above "
                    f"scattering_degree={self.config.scattering_degree}")
            self._acceptance = {"degree": int(bandwidth),
                                "alpha": alpha[:bandwidth + 1].copy(),
                                "residual_above_degree": float(residual),
                                "full_alpha": alpha}
        return self._acceptance

    def _band_key(self, wavelength_nm, *, legacy=False):
        """The band coefficients that define a table, without labels.

        ``legacy`` reproduces LightHit <= 0.3.0a1, whose keys also hashed the
        medium's provenance string; tables written then keep those names.
        """
        band = asdict(self.medium.band(wavelength_nm))
        if not legacy:
            band.pop("provenance")
        return band

    def _cache_key(self, wavelength_nm, *, legacy=False):
        payload = {"medium": self._band_key(wavelength_nm, legacy=legacy),
                   "settings": asdict(self._solver_settings()),
                   "omega": self.config.omega_per_ns.tolist(),
                   "range": list(self.config.radial_range_m),
                   "nodes": self.config.radial_nodes, "phase": "flight"}
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]

    _TABLE_PREFIX = {"multipole": "transport", "directional": "directional"}

    def _table_key(self, kind, wavelength_nm, *, legacy=False):
        if kind == "multipole":
            return self._cache_key(wavelength_nm, legacy=legacy)
        return self._directional_cache_key(wavelength_nm, legacy=legacy)

    def _table_path(self, kind, key):
        if self.config.cache_directory is None:
            return None
        directory = Path(self.config.cache_directory).expanduser().resolve()
        return directory / f"{self._TABLE_PREFIX[kind]}-{key}.npz"

    def _stored_tables(self, kind):
        """Grid and metadata of every ``kind`` table in the cache directory."""
        if kind not in self._table_index:
            entries = []
            path = self._table_path(kind, "*")
            for candidate in (sorted(path.parent.glob(path.name)) if path else ()):
                try:
                    with np.load(candidate, allow_pickle=False) as data:
                        entries.append((candidate, json.loads(str(data["metadata"])),
                                        np.asarray(data["radii_m"], float),
                                        np.asarray(data["omega_per_ns"], float)))
                except (OSError, ValueError, KeyError):
                    continue
            self._table_index[kind] = entries
        return self._table_index[kind]

    def _table_matches(self, kind, wavelength_nm, metadata, radii, omega):
        from ._portable import same_values
        # A finite first-entry receiver is a different optical boundary.
        # The centre-reference loader must never adopt it via the directory
        # scan merely because the multipole dimensions and medium match.
        contract=metadata.get('receiver_contract') or {}
        if (kind!='directional' and self.config.scattered_receiver!='centre') or not self._receiver_matches(contract):
            return False
        band = dict(metadata.get("medium") or {})
        band.pop("provenance", None)
        # the band coefficients are interpolated, so another platform
        # reproduces them only to the last bits: compare within a tolerance
        if (not same_values(band, self._band_key(wavelength_nm))
                or metadata.get("settings") != asdict(self._solver_settings())
                or metadata.get("radial_phase") != "flight"):
            return False
        if kind == "directional" and (
                metadata.get("detector_angular_model") != "exact_m_blocks"
                or metadata.get("acceptance_degree") != self.acceptance()["degree"]):
            return False
        low, high = self.config.radial_range_m
        grid = CacheGrid.geometric(low, high, self.config.radial_nodes,
                                   self.config.omega_per_ns)
        return (np.array_equal(omega, grid.omega_per_ns)
                and radii.shape == grid.radii_m.shape
                and np.allclose(radii, grid.radii_m, rtol=1e-12, atol=0))

    def _stored_table(self, kind, wavelength_nm):
        """Existing table file of ``kind`` for this wavelength, or None.

        The physics-only key is tried first, then the legacy key (which also
        hashed the medium's provenance), then any table in the directory whose
        stored band coefficients agree with this kernel's within a relative
        1e-9 and whose solver settings and grid equal this kernel's. The last
        step lets tables prepared with one model object serve another with the
        same water and settings but a different provenance label, and tables
        built on another platform, whose interpolated coefficients (and so
        names) differ in the last bits.
        """
        wavelength_nm = float(wavelength_nm)
        memo = (kind, wavelength_nm)
        if memo in self._table_files and self._table_files[memo].is_file():
            return self._table_files[memo]
        if self.config.cache_directory is None:
            return None
        found = None
        for legacy in (False, True):
            path = self._table_path(kind, self._table_key(kind, wavelength_nm, legacy=legacy))
            if path.is_file():
                found = path
                break
        if found is None:
            found = next((path for path, metadata, radii, omega in self._stored_tables(kind)
                          if self._table_matches(kind, wavelength_nm, metadata, radii, omega)),
                         None)
        if found is not None:
            self._table_files[memo] = found
        return found

    def _directional_cache_aliases(self, wavelength_nm):
        """Every key under which this kernel's directional table may be stored."""
        keys = [self._directional_cache_key(wavelength_nm),
                self._directional_cache_key(wavelength_nm, legacy=True)]
        stored = self._stored_table("directional", wavelength_nm)
        if stored is not None:
            keys.append(stored.stem[len("directional-"):])
        return tuple(dict.fromkeys(keys))

    @staticmethod
    def _notify_cache(progress, event):
        if progress is not None:
            progress(event)

    @staticmethod
    def _atomic_cache_save(cache, path):
        temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
        try:
            cache.save(temporary)
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _json_value(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        raise TypeError(type(value).__name__)

    def _write_cache_manifest(self, *, method, kinds, wavelengths, report):
        if self.config.cache_directory is None:
            return None
        directory = Path(self.config.cache_directory).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "lighthit/cache-manifest/1",
            "package_version": VERSION,
            "method": method,
            "cache_kinds": list(kinds),
            "wavelength_nm": np.asarray(wavelengths, float).tolist(),
            "medium": asdict(self.medium),
            "detector": {"modules": len(self.detector),
                         "provenance": self.detector.provenance},
            "config": asdict(self.config),
            "last_build": report.as_dict(),
            "available_files": sorted(path.name for path in directory.glob("*.npz")),
        }
        path = directory / "cache-manifest.json"
        temporary = directory / f".cache-manifest.{os.getpid()}.tmp.json"
        try:
            temporary.write_text(
                json.dumps(payload, indent=2, default=self._json_value),
                encoding="utf-8")
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return path

    def _cache_for(self, wavelength_nm, *, force=False, progress=None,
                   allow_build=None, entries=None):
        if self.config.scattered_receiver!='centre':
            raise ValueError('first-entry scattered transport requires directional receiver tables')
        wavelength_nm = float(wavelength_nm)
        key = self._cache_key(wavelength_nm)
        began = perf_counter()
        if key in self._caches and not force:
            entry = CacheBuildEntry("multipole", wavelength_nm, "memory", None,
                                    perf_counter() - began)
            if entries is not None:
                entries.append(entry)
            self._notify_cache(progress, CacheProgress(
                "multipole", wavelength_nm, "memory", path=entry.path,
                elapsed_seconds=entry.elapsed_seconds))
            return self._caches[key]
        path = self._table_path("multipole", key)
        stored = None if force else self._stored_table("multipole", wavelength_nm)
        if stored is not None:
            cache = ResponseCache.load(stored)
            entry = CacheBuildEntry("multipole", wavelength_nm, "loaded", str(stored),
                                    perf_counter() - began)
            self._notify_cache(progress, CacheProgress(
                "multipole", wavelength_nm, "loaded", path=str(stored),
                elapsed_seconds=entry.elapsed_seconds))
        else:
            can_build = (self.config.cache_policy == "build"
                         if allow_build is None else bool(allow_build))
            if not can_build:
                expected = str(path) if path is not None else "a configured cache directory"
                raise FileNotFoundError(
                    f"required multipole cache is missing: {expected}; "
                    "run kernel.build(...) before transport or use cache_policy='build'")
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
            low, high = self.config.radial_range_m
            def update(done, total):
                self._notify_cache(progress, CacheProgress(
                    "multipole", wavelength_nm, "frequency", done, total,
                    None if path is None else str(path), perf_counter() - began))
            cache = ResponseCache.build(
                self.medium.band(wavelength_nm), self._solver_settings(),
                CacheGrid.geometric(low, high, self.config.radial_nodes,
                                    self.config.omega_per_ns),
                angular_backend=self.resolved_angular_backend(), progress=update,
                radial_phase="flight")
            if path is not None:
                self._atomic_cache_save(cache, path)
                self._table_files[("multipole", wavelength_nm)] = path
            entry = CacheBuildEntry("multipole", wavelength_nm, "built",
                                    None if path is None else str(path),
                                    perf_counter() - began)
            self._notify_cache(progress, CacheProgress(
                "multipole", wavelength_nm, "built", path=entry.path,
                elapsed_seconds=entry.elapsed_seconds))
        if entries is not None:
            entries.append(entry)
        self._caches[key] = cache
        return cache

    def _directional_cache_key(self, wavelength_nm, *, legacy=False):
        payload = {"medium": self._band_key(wavelength_nm, legacy=legacy),
                   "settings": asdict(self._solver_settings()),
                   "omega": self.config.omega_per_ns.tolist(),
                   "range": list(self.config.radial_range_m),
                   "nodes": self.config.radial_nodes, "phase": "flight",
                   "acceptance_degree": self.acceptance()["degree"],
                   "kernel": "directional_m_blocks"}
        if self.config.scattered_receiver!='centre':
            payload['receiver_contract']=self._receiver_contract()
        return sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()[:20]

    def _directional_cache_for(self, wavelength_nm, *, force=False, progress=None,
                               allow_build=None, entries=None):
        wavelength_nm = float(wavelength_nm)
        key = self._directional_cache_key(wavelength_nm)
        began = perf_counter()
        if key in self._directional_caches and not force:
            entry = CacheBuildEntry("directional", wavelength_nm, "memory", None,
                                    perf_counter() - began)
            if entries is not None:
                entries.append(entry)
            self._notify_cache(progress, CacheProgress(
                "directional", wavelength_nm, "memory",
                elapsed_seconds=entry.elapsed_seconds))
            return self._directional_caches[key]
        path = self._table_path("directional", key)
        stored = None if force else self._stored_table("directional", wavelength_nm)
        if stored is not None:
            cache = DirectionalCache.load(stored)
            if not self._receiver_matches(cache.receiver_contract):
                raise ValueError('directional cache has another receiver boundary')
            entry = CacheBuildEntry("directional", wavelength_nm, "loaded", str(stored),
                                    perf_counter() - began)
            self._notify_cache(progress, CacheProgress(
                "directional", wavelength_nm, "loaded", path=str(stored),
                elapsed_seconds=entry.elapsed_seconds))
        else:
            can_build = (self.config.cache_policy == "build"
                         if allow_build is None else bool(allow_build))
            if not can_build:
                expected = str(path) if path is not None else "a configured cache directory"
                raise FileNotFoundError(
                    f"required directional cache is missing: {expected}; "
                    "run kernel.build(...) before transport or use cache_policy='build'")
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
            low, high = self.config.radial_range_m
            def update(done, total):
                self._notify_cache(progress, CacheProgress(
                    "directional", wavelength_nm, "frequency", done, total,
                    None if path is None else str(path), perf_counter() - began))
            cache = DirectionalCache.build(
                self.medium.band(wavelength_nm), self._solver_settings(),
                CacheGrid.geometric(low, high, self.config.radial_nodes,
                                    self.config.omega_per_ns),
                self.acceptance()["degree"],
                angular_backend=self.resolved_angular_backend(),
                progress=update,
                radial_phase="flight",
                receiver_surface=(None if self.config.scattered_receiver=='centre' else
                    SphereSurface(self._receiver_contract()['radius_m'])),
                receiver_config=self.config.receiver_vertex)
            if path is not None:
                self._atomic_cache_save(cache, path)
                self._table_files[("directional", wavelength_nm)] = path
            entry = CacheBuildEntry("directional", wavelength_nm, "built",
                                    None if path is None else str(path),
                                    perf_counter() - began)
            self._notify_cache(progress, CacheProgress(
                "directional", wavelength_nm, "built", path=entry.path,
                elapsed_seconds=entry.elapsed_seconds))
        if entries is not None:
            entries.append(entry)
        self._directional_caches[key] = cache
        return cache

    def cache_kinds(self, method="auto"):
        """Which radial tables ``method`` will actually ask for.

        ``"multipole"`` is the one-per-degree table of :mod:`lighthit.cache`;
        ``"directional"`` is the ``(l, lambda, |mu|)`` table of
        :mod:`lighthit.directional`. Building the wrong one is not wrong, only
        expensive, which is why :meth:`build` asks this first.
        """
        if method == "all":
            return ("multipole", "directional")
        if method == "isotropic" and self.config.scattered_receiver != "centre":
            # the flash on the glass: the first-entry directional table (l = 0)
            return ("directional",)
        if method == "isotropic":
            return ("multipole",)
        if method in ("auto", "directional"):
            if method == "directional" or self.acceptance()["degree"] >= 1:
                return ("directional",)
            return ("multipole",)
        raise ValueError(f"unknown method {method!r}; available: "
                         "'auto', 'isotropic', 'directional', 'all'")

    def source_wavelengths(self, source):
        """The wavelengths a transport of ``source`` will actually ask for.

        A monochromatic flash asks for its own line and nothing else; every
        other source uses the configured quadrature. Prebuilding the quadrature
        for a monochromatic laser built two tables that were never read and
        then left the real one to be built on the first transport.
        """
        if isinstance(source, IsotropicFlash):
            return np.atleast_1d(np.asarray(self._flash_nodes(source)[0], float))
        return self.wavelength.wavelength_nm

    def build(self, wavelengths_nm=None, *, method="auto", source=None,
              force=False, progress=None, ge2=True):
        """Build the tables ``method`` needs, at the wavelengths it will read.

        ``method="auto"`` builds what an element source would use on this
        detector: the directional table when the module has a measured
        acceptance bandwidth, the multipole table when it does not. Pass
        ``source=`` to resolve both the table and the wavelengths exactly
        instead of guessing, ``method="isotropic"`` before a flash, or
        ``method="all"`` for both tables. An explicit ``wavelengths_nm``
        overrides what ``source`` would have chosen.

        When the directional tables of every kernel wavelength are built, the
        kernel has a ``cache_directory`` and ``ge2`` is true, the order >=2
        kernel pack over all frequencies is prepared too
        (``ge2_kernel_store()``), so that ``ge2_kernel_store().save(path)``
        writes a complete pack. The directional tables then stay on disk and
        leave memory; the pack holds their order >=2 part.

        Building the multipole table and then transporting with the directional
        kernel was doing the expensive half of the work twice; so was building
        the quadrature for a source that only ever asks for one line.
        """
        if source is not None:
            method = "isotropic" if isinstance(source, IsotropicFlash) else "auto"
        if wavelengths_nm is not None:
            wavelengths = np.atleast_1d(np.asarray(wavelengths_nm, float))
        elif source is not None:
            wavelengths = self.source_wavelengths(source)
        else:
            wavelengths = self.wavelength.wavelength_nm
        kinds = self.cache_kinds(method)
        if progress in (True, "console"):
            reporter = _ConsoleCacheProgress()
            reporter.plan(self, kinds, wavelengths, force)
        elif progress is None or progress is False:
            reporter = None
        elif callable(progress):
            reporter = progress
        else:
            raise ValueError("progress must be None, False, True, 'console' or callable")
        entries = []
        for wavelength in wavelengths:
            if "multipole" in kinds:
                self._cache_for(float(wavelength), force=force, progress=reporter,
                                allow_build=True, entries=entries)
            if "directional" in kinds:
                self._directional_cache_for(
                    float(wavelength), force=force, progress=reporter,
                    allow_build=True, entries=entries)
        self.last_build_report = CacheBuildReport(tuple(entries))
        if ge2 and self.config.cache_directory is not None and "directional" in kinds and np.array_equal(
                np.unique(wavelengths), np.unique(self.wavelength.wavelength_nm)):
            # The order >=2 pack over every frequency; routes take their
            # frequency subsets from it, and ge2_kernel_store().save() writes it.
            self.ge2_kernel_store().bundle(
                self, np.arange(len(self.config.omega_per_ns)))
        self._write_cache_manifest(
            method=method, kinds=kinds, wavelengths=wavelengths,
            report=self.last_build_report)
        if isinstance(reporter, _ConsoleCacheProgress):
            reporter.complete(self.last_build_report)
        return self

    def transport(self, source):
        """Expected photoelectrons of an isotropic point flash (the laser route).

        Showers, muons and whole events go through
        :class:`lighthit.shower.ShowerTransport`,
        :class:`lighthit.muon.MuonTransport` and
        :class:`lighthit.event.EventTransport`.
        """
        if not isinstance(source, IsotropicFlash):
            raise TypeError("kernel.transport takes an IsotropicFlash; showers, muons and "
                            "events go through ShowerTransport, MuonTransport and EventTransport")
        return self._transport_isotropic(source, method="isotropic")

    def transport_prompt(self, source, config=None, *, compute_bins_for_all=False,
                         selection_extra_charge=None, time_origin_ns=None):
        """Prompt signal: scattering orders 0 and exactly 1, without any RTE cache.

        Returns a :class:`lighthit.prompt.PromptTransportResponse` whose
        ``computed_orders`` is ``(0, 1)``; order >= 2 is *not computed* and
        cannot be selected from it.  Order 0 uses the same ballistic kernel
        as :meth:`transport`; order 1 is the direct single-scattering
        integral with the full HG phase function and the module acceptance
        at the true arrival direction.  :meth:`transport` is unchanged.
        See :mod:`lighthit.prompt`.
        """
        from .prompt import transport_prompt
        return transport_prompt(self, source, config,
                                compute_bins_for_all=compute_bins_for_all,
                                selection_extra_charge=selection_extra_charge,
                                time_origin_ns=time_origin_ns)

    def ge2_kernel_store(self, path=None):
        """The prepared order >=2 kernels of the shower and muon routes.

        With ``path`` naming a directory written by
        :meth:`lighthit.shower_basis.Ge2KernelStore.save`, the pack is memory
        mapped instead of being rebuilt from the directional caches.  The
        store is kept on the kernel and reused by every later event.
        """
        from .shower_basis import Ge2KernelStore
        if path is not None:
            self._ge2_store = Ge2KernelStore.load(path)
        elif self._ge2_store is None:
            self._ge2_store = Ge2KernelStore()
        return self._ge2_store

    def _response(self, spectrum, components, charge, origins, active, method, metadata):
        return TransportResponse(
            self.detector, self.config.omega_per_ns.copy(),
            self.config.relative_time_edges_ns.copy(), spectrum, components,
            charge, origins, active, method, metadata)

    def _flash_nodes(self, source):
        if source.wavelength_nm is not None:
            return np.array([source.wavelength_nm]), np.array([source.photons])
        nodes, weights = self.wavelength.wavelength_nm, self.wavelength.weight_nm
        shape = np.asarray(source.spectral_shape(nodes), float)
        if shape.shape != nodes.shape or not np.isfinite(shape).all() or np.any(shape < 0):
            raise ValueError("flash spectral_shape must return finite nonnegative values")
        norm = float(weights @ shape)
        if norm <= 0:
            raise ValueError("flash spectral_shape has zero integral")
        return nodes, source.photons * weights * shape / norm

    def _transport_isotropic(self, source, *, method):
        if not isinstance(source, IsotropicFlash):
            raise TypeError("isotropic method requires IsotropicFlash")
        if self.config.scattered_receiver != "centre":
            from ._flash_receiver import transport_flash_first_entry
            return transport_flash_first_entry(self, source, method=method)
        began = perf_counter()
        omega = self.config.omega_per_ns
        positions = self.detector.positions_m
        displacement = positions - source.position_m[None, :]
        radii = np.linalg.norm(displacement, axis=1)
        if np.any(radii == 0):
            raise ValueError("isotropic point source cannot coincide with an OM centre")
        cosines = self.detector.head_on_cosine(source.position_m)
        wavelengths, photon_weight = self._flash_nodes(source)
        spectrum = np.zeros((len(omega), len(positions), 3), complex)
        ballistic_rows = []
        first_order_rows = []
        acceptance_probe = np.asarray(
            self.detector.angular_acceptance(np.linspace(-1.0, 1.0, 65)), float)
        constant_acceptance = (
            float(acceptance_probe[0])
            if np.allclose(acceptance_probe, acceptance_probe[0],
                           rtol=1e-11, atol=1e-14)
            else None)
        low, high = self.config.radial_range_m
        radial_inside = (radii >= low) & (radii <= high)
        upper = np.zeros(len(positions))
        for wavelength, photons in zip(wavelengths, photon_weight, strict=True):
            cache = self._cache_for(float(wavelength))
            alpha = acceptance_coefficients(self.detector.angular_acceptance, cache.degree)
            efficiency = float(self.detector.spectral_weight(float(wavelength)))
            scale = photons * self.detector.effective_area_m2 * efficiency
            if np.any(radial_inside):
                value = cache.acceptance_spectrum(
                    radii[radial_inside], cosines[radial_inside], alpha,
                    exact_first_order=constant_acceptance is not None,
                    acceptance=self.detector.angular_acceptance)
                spectrum[:, radial_inside] += value * scale[radial_inside][None, :, None]
            acceptance = np.asarray(self.detector.angular_acceptance(cosines), float)
            q0 = (scale * acceptance
                  * np.exp(-cache.medium.extinction_per_m * radii)
                  / (4 * np.pi * radii * radii))
            outside = ~radial_inside
            if np.any(outside):
                arrival = source.time_ns + radii[outside] / cache.medium.speed_m_per_ns
                spectrum[:, outside, 0] += (q0[outside][None, :]
                                             * np.exp(1j * omega[:, None] * arrival[None, :]))
            ballistic_rows.append((q0, source.time_ns + radii / cache.medium.speed_m_per_ns))
            if constant_acceptance is not None:
                first_order_rows.append((cache.medium, scale * constant_acceptance))
            upper += (photons * self.detector.effective_area_m2 * efficiency * acceptance
                      * np.exp(-cache.medium.absorption_per_m * radii)
                      / (4 * np.pi * radii * radii))
        unsafe = (~radial_inside) & (10 * upper >= self.config.threshold_pe)
        if np.any(unsafe):
            required_high = float(np.max(radii[unsafe]))
            raise ValueError(
                f"{int(unsafe.sum())} OMs outside radial_range_m have an absorption-only "
                "estimate above threshold; prepare a cache covering the source-to-OM "
                f"distances (up to {required_high:g} m). "
                "point_source_radial_range(detector, source.position_m) gives "
                "the geometric range; validate its numerical resolution separately")
        fastest = min(self.medium.band(float(w)).group_index for w in wavelengths)
        origins = source.time_ns + radii / (0.299792458 / fastest)
        relative = spectrum * np.exp(-1j * omega[:, None] * origins[None, :])[:, :, None]
        edges = self.config.relative_time_edges_ns
        components = np.zeros((len(positions), len(edges) - 1, 3))
        if len(omega) > 1:
            fourier_orders = (2,) if constant_acceptance is not None else (1, 2)
            for order in fourier_orders:
                components[:, :, order] = readout_bins(
                    omega, relative[:, :, order], edges,
                    self.config.readout_omega_per_ns)
        else:
            fourier_orders = ()
        if constant_acceptance is not None:
            absolute_edges = edges[None, :] + origins[:, None] - source.time_ns
            for band, scale in first_order_rows:
                for detector_index in np.flatnonzero(radial_inside):
                    components[detector_index, :, 1] += scale[detector_index] * single_bins(
                        absolute_edges[detector_index], radii[detector_index], None, band,
                        backend=self.resolved_angular_backend())
        for weight, arrival in ballistic_rows:
            index = np.searchsorted(edges, arrival - origins, side="right") - 1
            bin_inside = (index >= 0) & (index < len(edges) - 1)
            np.add.at(components[:, :, 0],
                      (np.flatnonzero(bin_inside), index[bin_inside]), weight[bin_inside])
        charge = spectrum[0].real
        active = radial_inside & (charge.sum(axis=1) >= self.config.threshold_pe)
        if self.config.threshold_pe == 0:
            active = radial_inside
        return self._response(
            spectrum, components, charge, origins, active, method,
            {"elapsed_seconds": perf_counter() - began,
             "wavelength_nm": wavelengths.tolist(),
             "detector_angular_model": "exact multipole contraction",
             "first_order": (
                 "exact full-HG spectrum and physical-time bins"
                 if constant_acceptance is not None else
                 "finite-L directional-acceptance spectrum and Fourier bins"),
             "fourier_inverted_orders": list(fourier_orders),
             "radial_range_m": list(self.config.radial_range_m),
             "omitted_outside_range": int((~radial_inside).sum())})

    def _source_elements(self, source):
        if isinstance(source, (G4Shower, SyntheticShower)):
            return source.elements
        if isinstance(source, SpectralLightElements):
            return source
        if isinstance(source, CherenkovTrack):
            return source.to_elements(step_m=max(self.config.cell_m, 0.25))
        raise TypeError("axial/track methods require G4Shower, SyntheticShower, "
                        "SpectralLightElements or CherenkovTrack")


__all__ = ["KernelConfig", "CacheProgress", "CacheBuildEntry",
           "CacheBuildReport", "TransportComponent", "TransportResponse",
           "TransportKernel"]
