r"""Directional table store and wavelength-folded detector responses.

Why
---
A :class:`TransportKernel` holds one spectral medium, one detector and the
radiative transfer (RTE) tables for their wavelength bands. Several sources
on the same geometry share those tables. For a calibration flash the kernel
computes all three collision orders. Shower and muon routes use the stored
order ≥2 kernels along with their own direct and single-scattering integrals.
See `docs/transport-kernel.md`.

Notation
--------
==========================  ===========================  ==================================
Symbol                      Name                         Meaning and unit
==========================  ===========================  ==================================
:math:`\lambda_i, w_i`      wavelength.wavelength_nm,    band wavelengths (nm) and
                            wavelength.weight_nm         quadrature weights (nm)
:math:`N, f(\lambda)`       source.photons,              emitted photons and the spectral
                            source.spectral_shape        shape of a flash
:math:`N_i`                 FlashBands.photons           photons emitted in band :math:`i`
:math:`r_j, \omega_j`       radii_m, omega_per_ns        interpolation radius (m) and
                                                         frequency (rad/ns)
:math:`L, L_s, L_A`         scattering_degree,           scattering, source and acceptance
                            source_degree,               angular truncations
                            acceptance_degree
:math:`R`                   radius_m                     glass sphere radius, m
:math:`Q_{do}, B_{dbo}`     charge_components_pe,        charge and bin contents per order
                            components_pe                :math:`o` at detector :math:`d`, pe
==========================  ===========================  ==================================

Method
------
1. Resolve the wavelengths. Tracks and showers use Gauss–Legendre nodes
   :math:`\lambda_i` of the configured spectral interval. A laser line uses
   its own wavelength. A broadband flash distributes its photon count
   :math:`N` as :math:`N_i=N w_i f(\lambda_i)/\sum_j w_j f(\lambda_j)`.
2. Identify the directional table by hashing the band (including optical
   coefficients, group index and wavelength), solver settings, frequency
   grid, geometric radius grid, flight-phase convention, acceptance degree
   and first-entry boundary. The solver and boundary determine the
   coefficients, the grids determine where to evaluate them, and the phase
   convention determines how the radial spline is stored. The tables
   preserve acceptance channels through :math:`L_A`, to be contracted
   with the OM acceptance by each route. The sorted payload and SHA-256
   truncation are defined in :func:`lighthit.directional.table_key`.
3. Reuse an open directional table or look for its keyed NPZ file. If the
   filename differs due to roundoff, match its physics and grids from the
   file metadata. Build missing tables if the policy permits it, or when
   explicitly requested by :meth:`TransportKernel.build`.
4. When the tables of the full quadrature are on disk,
   :meth:`TransportKernel.build` contracts them into the order ≥2 pack
   (:class:`lighthit.ge2_kernel_store.Ge2KernelStore`), which the shower
   and muon routes read instead of the directional tables. It then writes
   the cache manifest.
5. Read out the wavelength-folded light. :class:`TransportResponse` stores
   all three flash spectra. :class:`HybridTransportResponse` stores only the
   ≥2 spectrum, with prompt orders in physical time. Both store the charge
   and bins separately for orders 0, 1 and ≥2. :class:`OrderSums` reduces
   that last axis, :math:`Q_d=\sum_o Q_{do}`,
   :math:`B_{db}=\sum_o B_{dbo}`, or selects a subset. The flash readout
   itself is :func:`lighthit._flash_receiver.transport_flash_first_entry`.

Medium provenance, cache paths, progress and detector positions are outside
the hash. Finite multipole truncations and interpolation limit the table's
accuracy (see `docs/directional-tables.md`).
"""
from __future__ import annotations

from collections.abc import Callable, Mapping
from copy import copy
from dataclasses import asdict, dataclass, field, replace
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, NamedTuple
from zipfile import BadZipFile
import json
import logging
import os
import warnings

import numpy as np
from numpy.typing import ArrayLike

from ._flash_receiver import transport_flash_first_entry
from ._portable import same_values
from ._version import VERSION
from .cache import CacheGrid
from .directional import (KERNEL_KIND, DirectionalCache, acceptance_bandwidth, first_entry_contract,
                          table_key, table_method)
from .green import SolverSettings, panel_width_per_m
from .model import DetectorArray, SpectralMedium, WavelengthQuadrature
from .readout import READOUT_PER_NS, window_edges_ns
from .receiver_vertex import ReceiverVertexConfig
from .receiver import SphereSurface
from .sources import (CherenkovTrack, DirectedFlash, G4Shower, IsotropicFlash,
                      SpectralLightElements, SyntheticShower)

if TYPE_CHECKING:
    from .ge2_kernel_store import Ge2KernelStore
    from .prompt import PromptConfig
    from .prompt_response import PromptTransportResponse
    from .receiver_geometry import ReceiverGeometry
    from .receiver_prompt import FirstEntryPrompt

LightSource = CherenkovTrack | G4Shower | IsotropicFlash | SpectralLightElements | SyntheticShower

logger = logging.getLogger(__name__)
# Relative agreement of two radius grids: a few thousand float64 roundings
# (eps = 2.2e-16), enough to absorb the platform difference of
# ``np.geomspace`` and far below any physical difference of two grids.
_GRID_RTOL = 1e-12
# Absolute agreement, rad/ns, of the last frequency of the readout grid with
# the last frequency of the table grid. Both grids end at the same cutoff
# omega_max (1.2 rad/ns by default); 1e-12 rad/ns absorbs the float64 rounding
# of ``np.linspace`` and is far below the spacing of the grid (0.00375 rad/ns).
_FREQUENCY_ATOL_PER_NS = 1e-12
# Relative agreement of the glass radii of the OMs of one detector: equal up
# to float64 rounding of the detector file. The same size as _GRID_RTOL.
_GLASS_RADIUS_RTOL = 1e-12
# Lowest Legendre degree up to which the acceptance is probed for band limit.
# The probe is max(2 L, 64) for the scattering degree L, so that a coarse table
# (small L) is still tested on a range wide enough to expose an acceptance that
# is not band-limited: 64 is twenty times the degree 3 of the acceptances of
# the OMs in use, the probe of :func:`lighthit.directional.acceptance_bandwidth`.
_ACCEPTANCE_PROBE_MIN_DEGREE = 64
# Table kind and file-name prefix of a directional table:
# ``directional-<key>.npz``.
_DIRECTIONAL_KIND = "directional"
_DIRECTIONAL_PREFIX = f"{_DIRECTIONAL_KIND}-"
# Conventions stored in the table metadata and in the table key. The build,
# the key and the match of a stored file must all use the same values.
# "flight": the radial spline of a table interpolates t(r) exp(-i omega r / v) / s(r)
# (the phase of the flight time, v the group velocity, is divided out; see
# DirectionalCache.coefficients_at).
_RADIAL_PHASE = "flight"
# "exact_m_blocks": the detector-side angular model written by
# DirectionalCache.metadata (see docs/directional-tables.md).
_DETECTOR_ANGULAR_MODEL = "exact_m_blocks"
# Two tables closer than this in wavelength are of one wavelength, nm (text of an error only).
SAME_WAVELENGTH_NM = 1e-6
# One progress message per this many percentage points of the frequencies.
_PROGRESS_STEP_PERCENT = 5


@dataclass(frozen=True)
class KernelConfig:
    r"""Settings of a :class:`TransportKernel`: grids, truncations, thresholds and places of the tables.

    An existing directional table is found by its settings, so a kernel that
    reads prepared tables must repeat the settings they were built with
    (Method, step 2). ``docs/directional-tables.md`` describes the settings of
    the solve and what a finer value of each changes
    (``python scripts/directional_convergence.py``): the tables are converged to
    2e-4 from 10 m on; at 3-7 m a source sharper than about 15 degrees needs
    ``k_max_per_m`` = 24.

    Attributes
    ----------
    omega_per_ns : (F,) array
        Frequencies of the tables, rad/ns, from zero. The default spacing
        :math:`\Delta\omega` = 0.00375 rad/ns gives the time response the period
        :math:`2\pi/\Delta\omega` = 1676 ns, longer than the 800 ns window of the bins;
        its end 1.2 rad/ns is 1.9 times :math:`\pi/\Delta t` of bins of 5 ns.
    relative_time_edges_ns : (B + 1,) array
        Edges of the time bins, ns from the clock origin of an OM.
    wavelength_nodes : int
        Gauss-Legendre nodes over the wavelength. A narrow transparency window
        of the water can fall between the nodes of a coarse rule, and the
        scattered light far from the source then comes out too low; 32 nodes
        resolve it.
    wavelength_range_nm : (low, high), optional
        Interval of these nodes, nm; the range of the medium when omitted.
    scattering_degree : int
        :math:`L`, Legendre degree of the phase function and of the radiance.
    source_degree : int
        :math:`L_s`, Legendre degree of the source direction.
    azimuthal_degree : int
        Highest azimuthal order around a source direction.
    cell_m : float
        Axial cell, m, of the lattice that takes the steps whose directions the
        axial basis does not hold (:func:`lighthit.hybrid_basis.compile_hybrid_basis`).
    track_step_m : float
        Longest element of a track, m (:meth:`TransportKernel.source_elements`).
        Against 0.0625 m, for a track of 20 m passing a string of the Baikal
        array at 2, 10 and 30 m, 0.25 m changes the charge of an OM by at most
        1.8e-3 of its Poisson error (order 1 by 0.7 %, orders >= 2 by 2.6 % on
        the OMs with a thousandth of the largest charge); 0.5 m by 5.2e-3, 1 m
        by 6.6e-3 (``python scripts/track_step.py``).
    k_max_per_m : float
        End of the quadrature over the spatial wavenumber, 1/m.
    k_panel_per_m : float, optional
        Width of a panel of this quadrature, 1/m; when omitted,
        :func:`lighthit.green.panel_width_per_m` of the largest radius.
    k_order : int
        Gauss-Legendre nodes per panel.
    radial_range_m : (low, high)
        First and last radius of the tables, m.
    radial_nodes : int
        Number of radii, in geometric progression.
    angular_backend : {"auto", "numpy", "numba"}
        See :attr:`TransportKernel.resolved_angular_backend`.
    acceptance_degree : int, optional
        :math:`L_A`; the band limit of the acceptance when omitted
        (:func:`lighthit.directional.acceptance_bandwidth`).
    acceptance_tolerance : float
        Legendre coefficients of the acceptance below this part of the largest
        one count as zero.
    receiver_block : int
        OMs handled together by the receiver routines.
    threshold_pe : float
        An OM is active when its expected charge reaches this value, pe.
    detail_threshold_pe : float, optional
        The event routes compute an OM in detail from this estimated charge
        on, pe; ``threshold_pe`` when omitted. ``active`` does not depend on it
        (:class:`DetailThreshold`).
    cache_directory : str or Path, optional
        Directory of the directional tables (``directional-<key>.npz``) and of
        their manifest; when omitted the tables stay in memory.
    cache_policy : {"build", "require"}
        Solve a missing table, or raise ``FileNotFoundError``.
    readout_omega_per_ns : (G,) array, optional
        Frequencies at which the response is transformed to time, rad/ns, from
        zero to the end of ``omega_per_ns``; ``omega_per_ns`` when omitted.
    receiver_vertex : lighthit.receiver_vertex.ReceiverVertexConfig, optional
        Settings of the entry into the glass; the defaults of that class when omitted.
    first_entry_tables : str or Path, optional
        Directory of the prepared tables of order 1 (:meth:`TransportKernel.transport_prompt`).

    Example
    -------
    >>> config = KernelConfig(threshold_pe=0.25)
    >>> len(config.omega_per_ns), len(config.relative_time_edges_ns) - 1
    (321, 160)
    >>> KernelConfig(cache_policy="read")
    Traceback (most recent call last):
    ...
    ValueError: cache_policy must be 'build' or 'require', got 'read'
    """
    omega_per_ns: np.ndarray = field(default_factory=READOUT_PER_NS.copy)
    relative_time_edges_ns: np.ndarray = field(default_factory=window_edges_ns)
    wavelength_nodes: int = 32
    wavelength_range_nm: tuple[float, float] | None = None
    scattering_degree: int = 96
    source_degree: int = 32
    azimuthal_degree: int = 4
    cell_m: float = 0.12
    track_step_m: float = 0.25
    k_max_per_m: float = 8.0
    k_panel_per_m: float | None = None
    k_order: int = 10
    radial_range_m: tuple[float, float] = (3.0, 300.0)
    radial_nodes: int = 220
    angular_backend: str = "auto"
    acceptance_degree: int | None = None
    acceptance_tolerance: float = 1e-10
    receiver_block: int = 8
    threshold_pe: float = 0.01
    detail_threshold_pe: float | None = None
    cache_directory: str | Path | None = None
    cache_policy: str = "build"
    readout_omega_per_ns: np.ndarray | None = None
    receiver_vertex: ReceiverVertexConfig | None = None
    first_entry_tables: str | Path | None = None

    def __post_init__(self) -> None:
        self._check_frequencies()
        edges_ns = np.asarray(self.relative_time_edges_ns, float)
        if not _increases(edges_ns) or len(edges_ns) < 2:
            raise ValueError("relative_time_edges_ns must strictly increase: at least two finite edges, ns")
        object.__setattr__(self, "relative_time_edges_ns", edges_ns)
        for name in ("threshold_pe", "detail_threshold_pe"):
            value = getattr(self, name)
            if value is not None and not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be finite and nonnegative, got {value}")
        for name, known in (("angular_backend", ("auto", "numpy", "numba")), ("cache_policy", ("build", "require"))):
            value = getattr(self, name)
            if value not in known:
                options = " or ".join([", ".join(map(repr, known[:-1])), repr(known[-1])])
                raise ValueError(f"{name} must be {options}, got {value!r}")
        if not (np.isfinite(self.track_step_m) and self.track_step_m > 0):
            raise ValueError(f"track_step_m must be finite and positive, got {self.track_step_m}")
        if self.receiver_vertex is not None and not isinstance(self.receiver_vertex, ReceiverVertexConfig):
            raise ValueError("receiver_vertex must be ReceiverVertexConfig or None")

    def _check_frequencies(self) -> None:
        """Both frequency grids as arrays that increase from zero to one end."""
        omega = np.asarray(self.omega_per_ns, float)
        if not _increases(omega) or omega[0] != 0:
            raise ValueError("omega_per_ns must increase from zero")
        object.__setattr__(self, "omega_per_ns", omega)
        if self.readout_omega_per_ns is None:
            return
        readout = np.asarray(self.readout_omega_per_ns, float)
        if (not _increases(readout) or len(readout) < 2 or readout[0] != 0
                or abs(readout[-1] - omega[-1]) > _FREQUENCY_ATOL_PER_NS):
            raise ValueError(f"readout_omega_per_ns must increase from zero to the end of omega_per_ns, "
                             f"{omega[-1]:g} rad/ns")
        object.__setattr__(self, "readout_omega_per_ns", readout)


def _increases(values: np.ndarray) -> bool:
    """Whether ``values`` is a nonempty vector of finite, strictly increasing numbers.

    Example
    -------
    >>> _increases(np.array([0.0, 1.0])), _increases(np.array([0.0, 0.0])), _increases(np.array([]))
    (True, False, False)
    """
    return bool(values.ndim == 1 and len(values) and np.isfinite(values).all() and np.all(np.diff(values) > 0))


@dataclass(frozen=True)
class CacheProgress:
    """One cache-preparation event delivered to a progress callback.

    Attributes
    ----------
    kind : str
        Table kind, ``"directional"``.
    wavelength_nm : float
        Band wavelength, nm.
    action : str
        ``"frequency"`` (one more frequency solved), or the final status of
        the band: ``"memory"``, ``"loaded"`` or ``"built"``.
    completed, total : int
        Frequencies solved and to be solved (``"frequency"`` events).
    path : str or None
        Table file; None for an in-memory table.
    elapsed_seconds : float
        Time since the band was requested, s.
    """
    kind: str
    wavelength_nm: float
    action: str
    completed: int = 0
    total: int = 0
    path: str | None = None
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class CacheBuildEntry:
    """Final disposition of one wavelength in an explicit table build.

    Attributes
    ----------
    kind : str
        Table kind, ``"directional"``.
    wavelength_nm : float
        Band wavelength, nm.
    status : str
        ``"memory"`` (open table reused), ``"loaded"`` (file read) or
        ``"built"`` (RTE solved).
    path : str or None
        Table file; None for an in-memory table.
    elapsed_seconds : float
        Time spent on the band, s.
    """
    kind: str
    wavelength_nm: float
    status: str
    path: str | None
    elapsed_seconds: float


@dataclass(frozen=True)
class CacheBuildReport:
    """What an explicit :meth:`TransportKernel.build` call actually did."""
    entries: tuple[CacheBuildEntry, ...] = ()

    @property
    def built(self) -> int:
        """Count the tables solved during this build.

        Returns
        -------
        int
            Number of entries with status ``"built"``.

        Example
        -------
        >>> CacheBuildReport().built
        0
        """
        return sum(entry.status == "built" for entry in self.entries)

    @property
    def loaded(self) -> int:
        """Count the tables reused from memory or disk.

        Returns
        -------
        int
            Number of entries with status ``"memory"`` or ``"loaded"``.

        Example
        -------
        >>> CacheBuildReport().loaded
        0
        """
        return sum(entry.status in ("loaded", "memory") for entry in self.entries)

    def as_dict(self) -> dict:
        """Serialize the report for the cache manifest.

        Returns
        -------
        dict
            Build and reuse counts, followed by the individual entries.

        Example
        -------
        >>> CacheBuildReport().as_dict()
        {'built': 0, 'loaded': 0, 'entries': []}
        """
        return {"built": self.built, "loaded": self.loaded,
                "entries": [asdict(entry) for entry in self.entries]}


class _ConsoleCacheProgress:
    """Report cache progress for the demo CLI and the console build option."""

    def __init__(self) -> None:
        self._last_bucket = {}

    def plan(self, kernel: TransportKernel, wavelengths: np.ndarray, force: bool) -> None:
        config = kernel.config
        directory = (Path(config.cache_directory).expanduser().resolve()
                     if config.cache_directory is not None else "memory only")
        logger.info("First-entry cache plan: %d wavelengths, %d frequencies [0, %g] rad/ns, "
                    "%d radii [%g, %g] m, directory %s, force rebuild %s",
                    len(wavelengths), len(config.omega_per_ns), config.omega_per_ns[-1],
                    config.radial_nodes, *config.radial_range_m, directory, bool(force))

    def __call__(self, event: CacheProgress) -> None:
        label = f"{event.kind} {event.wavelength_nm:g} nm"
        if event.action == "frequency":
            # One message for every _PROGRESS_STEP_PERCENT percentage points,
            # plus both ends.
            percent = 100 * event.completed / max(event.total, 1)
            bucket = int(percent / _PROGRESS_STEP_PERCENT)
            key = (event.kind, event.wavelength_nm)
            if (event.completed not in (1, event.total)
                    and self._last_bucket.get(key) == bucket):
                return
            self._last_bucket[key] = bucket
            logger.info("%s: %d/%d frequencies", label, event.completed, event.total)
        elif event.action == "built":
            logger.info("%s: built in %.2f s", label, event.elapsed_seconds)
        else:
            logger.info("%s: ready (%s)", label, event.action)

    def complete(self, report: CacheBuildReport) -> None:
        if report.built:
            logger.info("Cache ready: built %d, reused %d table(s).", report.built, report.loaded)
        else:
            logger.info("Cache ready: %d/%d compatible table(s) found. "
                        "Nothing to build. Pass force=True to rebuild.",
                        report.loaded, len(report.entries))


@dataclass(frozen=True)
class FlashBands:
    """Wavelengths (nm) and emitted photons of the bands of an isotropic flash.

    Attributes
    ----------
    wavelength_nm : (W,) array
        Band wavelengths :math:`\\lambda_i`, nm.
    photons : (W,) array
        Photons :math:`N_i` emitted in each band; they add up to the photon
        count :math:`N` of the flash.
    """
    wavelength_nm: np.ndarray
    photons: np.ndarray


@dataclass(frozen=True)
class _StoredTable:
    path: Path
    metadata: dict
    radii_m: np.ndarray
    omega_per_ns: np.ndarray


@dataclass(frozen=True)
class AcceptanceExpansion:
    r"""Legendre expansion of the OM acceptance :math:`A(\mu)`.

    :math:`A(\mu)=\sum_\ell \alpha_\ell\,\frac{2\ell+1}{4\pi}P_\ell(\mu)`
    with :math:`\alpha_\ell=2\pi\int_{-1}^{1}A(\mu)P_\ell(\mu)\,d\mu`,
    so that :math:`\alpha_0` is :math:`4\pi` times the mean of :math:`A`
    over the sphere (a unit acceptance gives :math:`\alpha_0=4\pi`).

    Attributes
    ----------
    degree : int
        Retained degree :math:`L_A`.
    alpha : (L_A + 1,) array
        Retained coefficients :math:`\alpha_0\ldots\alpha_{L_A}`.
    residual_above_degree : float
        :math:`\max_{\ell>L_A}|\alpha_\ell| / \max_\ell|\alpha_\ell|`.
    full_alpha : array
        All coefficients computed on the probe.

    The fields can also be read as ``expansion["alpha"]``; the routes, scripts
    and notebooks use this dict-style access, so it is kept next to the
    attribute access ``expansion.alpha``.

    Example
    -------
    >>> expansion = AcceptanceExpansion(degree=0, alpha=np.array([4 * np.pi]),
    ...                                 residual_above_degree=0.0, full_alpha=np.array([4 * np.pi]))
    >>> expansion.degree, bool(np.isclose(expansion.alpha[0], 4 * np.pi))
    (0, True)
    >>> expansion["degree"]
    0
    """
    degree: int
    alpha: np.ndarray
    residual_above_degree: float
    full_alpha: np.ndarray

    def __getitem__(self, name: str):
        if name not in ("degree", "alpha", "residual_above_degree", "full_alpha"):
            raise KeyError(name)
        return getattr(self, name)


@dataclass(frozen=True)
class RetainedDegree:
    r"""Legendre degree :math:`L_A` kept for the acceptance, with its residual.

    Example
    -------
    >>> RetainedDegree(degree=3, residual_above_degree=0.0).degree
    3
    """
    degree: int
    residual_above_degree: float


@dataclass
class TransportComponent:
    """One selected signal with the same OM and time axes as its response.

    Attributes
    ----------
    charge_pe : (D,) array
        All-time charge of the selected orders at each of D OMs, pe.
    bins_pe : (D, B) array
        Charge of the selected orders in each of B time bins, pe.
    time_origin_ns : (D,) array
        Time origin of each OM, ns; the bin edges are relative to it.
    relative_time_edges_ns : (B + 1,) array
        Bin edges relative to the time origin, ns.
    active : (D,) bool array
        OMs whose charge reaches the activity threshold.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    time_origin_ns: np.ndarray
    relative_time_edges_ns: np.ndarray
    active: np.ndarray


class _DetailCopy(NamedTuple):
    """A kernel at the detail threshold and what it was made from."""
    config: KernelConfig
    detector: DetectorArray
    kernel: TransportKernel


class DetailThreshold:
    """The kernel of a route call with ``threshold_pe`` lowered to ``detail_threshold_pe``.

    A route runs on :attr:`kernel`, whose ``threshold_pe`` is the detail
    threshold, so every selection decision of the route (screens, predictors,
    adaptive candidates) computes in detail each OM whose estimate reaches it.
    ``report(response, extra)`` then sets ``active`` to the OMs whose charge
    (plus ``extra``, the light of other sources) reaches the original
    ``threshold_pe`` and records both thresholds. Each source route
    (ShowerTransport, MuonTransport) lowers its own kernel; EventTransport
    only calls ``report`` on the event response and uses the detail threshold
    in its completion rounds.

    The given kernel keeps its settings: :attr:`kernel` is a shallow copy that
    shares the open tables. The copy is kept for the next call with the same
    settings and OMs, with the evaluators the first call attached to it.

    Attributes
    ----------
    config : KernelConfig or None
        Settings of the given kernel.
    lowered : bool
        Whether the detail threshold lies below ``threshold_pe``.
    kernel : TransportKernel or None
        The kernel of the route: the lowered copy, or the given one.
    """

    def __init__(self, kernel: TransportKernel | None) -> None:
        self.config = None if kernel is None else kernel.config
        detail = None if kernel is None else kernel.config.detail_threshold_pe
        self.lowered = detail is not None and detail < self.config.threshold_pe
        self.kernel = self._lowered_copy(kernel) if self.lowered else kernel

    @staticmethod
    def _lowered_copy(kernel: TransportKernel) -> TransportKernel:
        """The copy of ``kernel`` at the detail threshold, one per settings and OMs."""
        kept = getattr(kernel, "_detail_copy", None)
        if kept is not None and kept.config is kernel.config and kept.detector is kernel.detector:
            return kept.kernel
        lowered = copy(kernel)
        lowered.config = replace(kernel.config, threshold_pe=kernel.config.detail_threshold_pe,
                                 detail_threshold_pe=None)
        kernel._detail_copy = _DetailCopy(kernel.config, kernel.detector, lowered)
        return lowered

    def report(self, response: TransportResponse | HybridTransportResponse,
               extra: ArrayLike | None = None) -> TransportResponse | HybridTransportResponse:
        """Set ``active`` at the original threshold and record both thresholds.

        Parameters
        ----------
        response : TransportResponse or HybridTransportResponse
            Response computed at the detail threshold.
        extra : (D,) array, optional
            Additional charge per OM from other sources, pe.

        Returns
        -------
        TransportResponse or HybridTransportResponse
            The input response, with the final mask and threshold metadata.

        Example
        -------
        >>> from types import SimpleNamespace
        >>> kernel = SimpleNamespace(config=KernelConfig(threshold_pe=1, detail_threshold_pe=0), detector=None)
        >>> response = SimpleNamespace(active=[True, True], charge_pe=[0.5, 1.5], metadata={})
        >>> DetailThreshold(kernel).report(response).active
        array([False,  True])
        """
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


class OrderSums:
    """Charge and bins of a response summed over its orders 0, 1 and >=2.

    Shared by :class:`TransportResponse` and :class:`HybridTransportResponse`:
    both store ``charge_components_pe`` (OMs, 3) and ``components_pe``
    (OMs, bins, 3) with the orders on the last axis.

    This is a mixin: it has no constructor, and its subclasses supply the
    annotated fields below (see :class:`TransportResponse` for their shapes).
    """
    charge_components_pe: np.ndarray
    components_pe: np.ndarray
    omega_per_ns: np.ndarray
    time_origin_ns: np.ndarray
    relative_time_edges_ns: np.ndarray
    active: np.ndarray

    @property
    def charge_pe(self) -> np.ndarray:
        """Sum all-time charge over the collision orders.

        Returns
        -------
        (D,) array
            Charge of every OM, pe.

        Example
        -------
        >>> response = OrderSums()
        >>> response.charge_components_pe = np.array([[1., 2., 4.]])
        >>> response.charge_pe
        array([7.])
        """
        return self.charge_components_pe.sum(axis=1)

    @property
    def bins_pe(self) -> np.ndarray:
        """Sum the charge of each time bin over the collision orders.

        Returns
        -------
        (D, B) array
            Charge of each OM and time bin, pe.

        Example
        -------
        >>> response = OrderSums()
        >>> response.components_pe = np.array([[[1., 2., 4.]]])
        >>> response.bins_pe
        array([[7.]])
        """
        return self.components_pe.sum(axis=2)

    def select(self, component: int | str = "all") -> TransportComponent:
        """Select 0, 1, >=2, 0+1 or all from an already computed response.

        Selection is exact arithmetic on stored components, not a faster
        transport solve. ``0+1`` is the prompt light: unscattered plus
        scattered once. It arrives first and carries the direction of the
        source.

        Parameters
        ----------
        component : int or str
            Which collision orders to sum. Integer 2 selects all orders ≥2.

        Returns
        -------
        TransportComponent
            Selected charge and bins, with the same OM and time axes.

        Example
        -------
        >>> response = OrderSums()
        >>> response.charge_components_pe = np.array([[1., 2., 4.]])
        >>> response.components_pe = response.charge_components_pe[:, None, :]
        >>> response.time_origin_ns = np.array([0.])
        >>> response.relative_time_edges_ns = np.array([0., 1.])
        >>> response.active = np.array([True])
        >>> response.select("0+1").charge_pe
        array([3.])
        """
        choices = {0: (0,), 1: (1,), 2: (2,), "0": (0,), "1": (1,),
                   ">=2": (2,), "0+1": (0, 1), "all": (0, 1, 2)}
        if component not in choices:
            raise ValueError("component must be 0, 1, >=2, 0+1 or all")
        selected = choices[component]
        charge = self.charge_components_pe[:, selected].sum(axis=1)
        bins = self.components_pe[:, :, selected].sum(axis=2)
        return TransportComponent(
            charge_pe=charge, bins_pe=bins, time_origin_ns=self.time_origin_ns,
            relative_time_edges_ns=self.relative_time_edges_ns, active=self.active)

    def _save(self, path: str | Path, *, metadata: dict, **spectra: np.ndarray) -> Path:
        """Write the shared charge, bins, clock and the response-specific spectra."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, omega_per_ns=self.omega_per_ns,
            relative_time_edges_ns=self.relative_time_edges_ns,
            **spectra, components_pe=self.components_pe,
            charge_components_pe=self.charge_components_pe,
            time_origin_ns=self.time_origin_ns, active=self.active,
            metadata=json.dumps(metadata, default=str))
        return path


@dataclass
class TransportResponse(OrderSums):
    """Detector response already folded over wavelength and OM efficiency.

    Attributes
    ----------
    detector : DetectorArray
        The D OMs that produced the response.
    omega_per_ns : (F,) array
        Frequency grid of ``spectrum_pe``, rad/ns.
    relative_time_edges_ns : (B + 1,) array
        Bin edges relative to the time origin of each OM, ns.
    spectrum_pe : (F, D, 3) complex array
        Frequency-domain photoelectrons on ``omega_per_ns``. The last axis
        holds the collision orders 0, 1 and >=2.
    components_pe : (D, B, 3) array
        Charge in each time bin by order, pe.
    charge_components_pe : (D, 3) array
        All-time charge by order, pe.
    time_origin_ns : (D,) array
        Time origin of each OM, ns.
    active : (D,) bool array
        OMs at or above the activity threshold.
    method : str
        Name of the transport method that produced the response, for example
        ``"isotropic"`` for :meth:`TransportKernel.transport`.
    metadata : dict
        Numerical and physical details of the calculation.
    """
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

    def save(self, path: str | Path) -> Path:
        """Write the three order spectra, bins and metadata to a compressed NPZ.

        Parameters
        ----------
        path : str or Path
            Output filename with optional ``.npz`` suffix.

        Returns
        -------
        Path
            The supplied path (NumPy appends the suffix to the filename if needed).

        Example
        -------
        >>> from tempfile import TemporaryDirectory
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> charge = np.ones((1, 3))
        >>> count = len(kernel.config.relative_time_edges_ns) - 1
        >>> response = kernel.response(spectrum=charge[None], components=np.zeros((1, count, 3)),
        ...     charge=charge, origins=np.zeros(1), active=np.ones(1, bool), method="flash", metadata={})
        >>> with TemporaryDirectory() as directory:
        ...     with np.load(response.save(Path(directory) / "flash.npz")) as archive:
        ...         float(archive["charge_components_pe"].sum())
        3.0
        """
        return self._save(path, spectrum_pe=self.spectrum_pe,
                          metadata={"method": self.method, **self.metadata})


@dataclass
class HybridTransportResponse(OrderSums):
    """Physical-time orders 0+1 and frequency-domain order >=2.

    Only the >=2 spectrum is available.  Keeping it separate prevents the
    prompt bins from being mistaken for an RTE approximation to order 1.

    Attributes
    ----------
    detector : DetectorArray
        The D OMs that produced the response.
    omega_per_ns : (F,) array
        Frequency grid of ``spectrum_ge2_pe``, rad/ns.
    relative_time_edges_ns : (B + 1,) array
        Bin edges relative to the time origin of each OM, ns.
    spectrum_ge2_pe : (F, D) complex array
        Frequency-domain photoelectrons of the orders >=2 on ``omega_per_ns``.
    components_pe : (D, B, 3) array
        Charge in each time bin by order 0, 1, >=2, pe.
    charge_components_pe : (D, 3) array
        All-time charge by order 0, 1, >=2, pe.
    time_origin_ns : (D,) array
        Time origin of each OM, ns.
    active : (D,) bool array
        OMs at or above the activity threshold.
    method : str
        Name of the method that produced the response.
    metadata : dict
        Numerical and physical details of the calculation.
    computed_orders : tuple of int
        Orders present in the response, from 0, 1, 2 (2 means >=2).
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
    computed_orders: tuple[int, ...] = (0, 1, 2)

    def save(self, path: str | Path) -> Path:
        """Write the ≥2 spectrum, all bins and metadata to a compressed NPZ.

        Parameters
        ----------
        path : str or Path
            Output filename with optional ``.npz`` suffix.

        Returns
        -------
        Path
            The supplied path (NumPy appends the suffix to the filename if needed).

        Example
        -------
        >>> from tempfile import TemporaryDirectory
        >>> from lighthit.direct_ring import example_kernel
        >>> detector = example_kernel([[3.0, 0.0, 0.0]]).detector
        >>> charge = np.ones((1, 3))
        >>> response = HybridTransportResponse(detector=detector, omega_per_ns=np.zeros(1),
        ...     relative_time_edges_ns=np.array([0., 1.]), spectrum_ge2_pe=np.ones((1, 1)),
        ...     components_pe=charge[:, None], charge_components_pe=charge,
        ...     time_origin_ns=np.zeros(1), active=np.ones(1, bool), method="hybrid", metadata={})
        >>> with TemporaryDirectory() as directory:
        ...     with np.load(response.save(Path(directory) / "hybrid.npz")) as archive:
        ...         archive["spectrum_ge2_pe"].shape
        (1, 1)
        """
        return self._save(
            path, spectrum_ge2_pe=self.spectrum_ge2_pe,
            metadata={"schema": "lighthit/hybrid-response/1", "method": self.method,
                      "computed_orders": list(self.computed_orders), **self.metadata})


class TransportKernel:
    """One water, one detector and their tables, for many sources.

    A table is built or read at its first use and then serves every source.

    Parameters
    ----------
    medium : SpectralMedium
        The water.
    detector : DetectorArray
        The OMs.
    config : KernelConfig, optional
        Grids, thresholds and the place of the tables.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
    >>> len(kernel.detector), len(kernel.wavelength.wavelength_nm)
    (1, 32)
    """

    def __init__(self, medium: SpectralMedium, detector: DetectorArray,
                 config: KernelConfig | None = None) -> None:
        self.medium = medium
        self.detector = detector
        self.config = config or KernelConfig()
        low, high = self.config.wavelength_range_nm or self.medium.wavelength_range_nm
        self.wavelength = WavelengthQuadrature.gauss_legendre(low, high, self.config.wavelength_nodes)
        self._acceptance: AcceptanceExpansion | None = None
        self.directional_caches: dict[str, DirectionalCache] = {}
        """Open tables by physics key. Clearing entries releases the kernel's references."""
        self.first_entry_prompt: FirstEntryPrompt | None = None
        """Order 1 prompt evaluator, attached on first use of the prompt route."""
        self.first_entry_geometry: ReceiverGeometry | None = None
        """Spherical-receiver geometry loaded on first use of the segment integration."""
        self._table_files: dict[tuple[str, float], Path] = {}
        self._table_index: dict[str, list[_StoredTable]] = {}
        self._ge2_store = None
        self.last_build_report = CacheBuildReport()

    def solver_settings(self) -> SolverSettings:
        r"""Translate the kernel settings to the directional RTE solve.

        Returns
        -------
        SolverSettings
            Multipole degrees, spatial wavenumber quadrature and taper.
            The taper suppresses ringing from the sharp wavenumber cutoff.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.solver_settings().spatial_degree == kernel.config.source_degree
        True
        """
        config = self.config
        panel_per_m = config.k_panel_per_m
        if panel_per_m is None:
            panel_per_m = panel_width_per_m(config.radial_range_m[1])
        return SolverSettings(scattering_degree=config.scattering_degree, spatial_degree=config.source_degree,
                              k_max_per_m=config.k_max_per_m, k_panel_per_m=panel_per_m,
                              k_order=config.k_order, taper=True)

    def receiver_contract(self) -> dict:
        """Physical and numerical boundary shared by directional table keys.

        Returns
        -------
        dict
            Common glass radius (m) and boundary solver settings. Unequal
            radii would require separate banks and raise ``ValueError``.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.receiver_contract()["radius_m"] == float(kernel.detector.receiver_surface.radius_m)
        True
        """
        surface = self.detector.receiver_surface
        if not isinstance(surface, SphereSurface):
            raise ValueError("first-entry scattered transport requires spherical glass geometry")
        radii = surface.radii(len(self.detector))
        if not np.allclose(radii, radii[0], rtol=_GLASS_RADIUS_RTOL, atol=0.0):
            raise ValueError("one directional receiver bank requires a common glass radius")
        config = self.config.receiver_vertex or ReceiverVertexConfig()
        return first_entry_contract(radius_m=float(radii[0]), config=config,
                                    scattering_degree=self.config.scattering_degree)

    def receiver_matches(self, contract: Mapping) -> bool:
        """Compare a stored receiver boundary with the one required by this kernel.

        Parameters
        ----------
        contract : mapping
            Stored radius and numerical boundary settings. Extra annotations
            such as a convergence flag are allowed.

        Returns
        -------
        bool
            Whether every required setting matches within the portable tolerance.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.receiver_matches(dict(kernel.receiver_contract(), convergence_verified=True))
        True
        """
        expected = self.receiver_contract()
        return same_values({key: contract.get(key) for key in expected}, expected)

    def bundle_matches(self, bundle: Mapping) -> bool:
        """Match the boundary and all wavelength keys of an order ≥2 bundle.

        Parameters
        ----------
        bundle : mapping
            Bundle with receiver contract and directional keys in spectral order.

        Returns
        -------
        bool
            Whether the bundle belongs to this kernel.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> example_kernel([[3.0, 0.0, 0.0]]).bundle_matches({})
        False
        """
        if not self.receiver_matches(bundle.get("receiver_contract") or {}):
            return False
        keys = bundle.get("kernel_keys")
        wavelengths = self.wavelength.wavelength_nm
        return (keys is not None and len(keys) == len(wavelengths)
                and all(key in self.directional_cache_names(float(wavelength_nm))
                        for key, wavelength_nm in zip(keys, wavelengths)))

    def resolved_angular_backend(self) -> str:
        """Concrete angular backend selected by the configuration.

        ``auto`` uses Numba when the optional dependency is installed and the
        NumPy reference implementation otherwise. An explicit ``numba`` choice
        still fails clearly when the dependency is absent.

        Returns
        -------
        str
            ``"numpy"`` or ``"numba"``.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.config = replace(kernel.config, angular_backend="numpy")
        >>> kernel.resolved_angular_backend()
        'numpy'
        """
        if self.config.angular_backend != "auto":
            return self.config.angular_backend
        try:
            available = find_spec("numba") is not None
        except (ImportError, ValueError):
            available = False
        return "numba" if available else "numpy"

    def acceptance(self) -> AcceptanceExpansion:
        r"""Projected Legendre coefficients and bandwidth of the module response.

        1. Project :math:`A(\mu)` on the Legendre polynomials up to the probe
           degree :math:`\max(2L, 64)`:
           :math:`\alpha_\ell=2\pi\int_{-1}^{1}A(\mu)P_\ell(\mu)\,d\mu`.
        2. Retain the band limit :math:`L_A` of :math:`A` (or
           ``acceptance_degree``); the residual is
           :math:`\max_{\ell>L_A}|\alpha_\ell|/\max_\ell|\alpha_\ell|`.
        3. Require :math:`L_A\le L`, the scattering degree of the tables.

        Cached on the kernel. The acceptance shape :math:`A(\mu)` is the same
        for every module of a BGVD-like array; only its axis differs. The
        coefficients :math:`\alpha_\ell` are therefore computed once, and
        each route rotates them to the axis of its OM.

        Returns
        -------
        AcceptanceExpansion
            Degree, retained coefficients, relative residual above the degree,
            and all coefficients computed on the probe.

        Raises
        ------
        ValueError
            If the acceptance is not band-limited below the probe degree and
            ``acceptance_degree`` is not set, or if :math:`L_A > L`.

        Notes
        -----
        The example detector has a unit acceptance, so :math:`\alpha_0=4\pi`
        and all other coefficients vanish.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> bool(np.isclose(kernel.acceptance().alpha[0], 4 * np.pi))
        True
        """
        if self._acceptance is None:
            probe = self._acceptance_probe_degree()
            bandwidth, alpha, residual = acceptance_bandwidth(
                self.detector.angular_acceptance, max_degree=probe,
                tolerance=self.config.acceptance_tolerance)
            if bandwidth >= probe and self.config.acceptance_degree is None:
                raise ValueError(
                    "the module acceptance is not band-limited: its Legendre "
                    f"coefficients are still above the tolerance at degree {probe}. "
                    "A response clipped at zero inside [-1, 1] does this. Set "
                    "KernelConfig.acceptance_degree explicitly to accept a "
                    "truncation, and read the reported residual.")
            retained = self._retained_degree(bandwidth, alpha, residual)
            if retained.degree > self.config.scattering_degree:
                raise ValueError(
                    f"module acceptance needs degree {retained.degree}, above "
                    f"scattering_degree={self.config.scattering_degree}")
            self._acceptance = AcceptanceExpansion(
                degree=int(retained.degree), alpha=alpha[:retained.degree + 1].copy(),
                residual_above_degree=float(retained.residual_above_degree), full_alpha=alpha)
        return self._acceptance

    def _acceptance_probe_degree(self) -> int:
        """Probe degree max(2 L, 64): beyond the usable degree L, to detect truncation."""
        return max(2 * self.config.scattering_degree, _ACCEPTANCE_PROBE_MIN_DEGREE)

    def _retained_degree(self, bandwidth: int, alpha: np.ndarray,
                         residual: float) -> RetainedDegree:
        r"""Apply ``acceptance_degree`` and recompute the residual above a lower degree.

        Parameters
        ----------
        bandwidth : int
            Band limit found on the probe.
        alpha : (probe + 1,) array
            Coefficients :math:`\alpha_\ell` computed on the probe.
        residual : float
            Residual above the band limit.

        Returns
        -------
        RetainedDegree
            Retained degree :math:`L_A` and the residual
            :math:`\max_{\ell>L_A}|\alpha_\ell|/\max_\ell|\alpha_\ell|`.
        """
        requested = self.config.acceptance_degree
        if requested is None:
            return RetainedDegree(degree=bandwidth, residual_above_degree=residual)
        requested = int(requested)
        if requested < bandwidth:
            residual = float(np.max(np.abs(alpha[requested + 1:])) / np.max(np.abs(alpha)))
        return RetainedDegree(degree=requested, residual_above_degree=residual)

    def band_key(self, wavelength_nm: float) -> dict:
        """Band properties used by the table key and portable file matching.

        Parameters
        ----------
        wavelength_nm : float
            Band wavelength, nm.

        Returns
        -------
        dict
            Sampled medium fields with the provenance label omitted.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> example_kernel([[3.0, 0.0, 0.0]]).band_key(450.0)["wavelength_nm"]
        450.0
        """
        band = self.medium.band(wavelength_nm).record()
        band.pop("provenance")
        return band

    def table_path(self, kind: str, key: str) -> Path | None:
        """Form a cache filename ``<kind>-<key>.npz`` from its table kind and key.

        Parameters
        ----------
        kind : str
            Table kind; the only kind of this kernel is ``"directional"``.
        key : str
            Physics hash or a glob pattern used for the directory scan.

        Returns
        -------
        Path or None
            Expected filename, or None for an in-memory cache.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.config = replace(kernel.config, cache_directory="cache")
        >>> kernel.table_path("directional", "example").name
        'directional-example.npz'
        """
        if self.config.cache_directory is None:
            return None
        directory = Path(self.config.cache_directory).expanduser().resolve()
        return directory / f"{kind}-{key}.npz"

    def _stored_tables(self, kind: str) -> list[_StoredTable]:
        """Read the metadata and axes of every table of this kind in the directory.

        A file that cannot be read is left out with a warning that names it.
        """
        if kind not in self._table_index:
            entries = []
            path = self.table_path(kind, "*")
            for candidate in (sorted(path.parent.glob(path.name)) if path else ()):
                try:
                    with np.load(candidate, allow_pickle=False) as data:
                        entries.append(_StoredTable(
                            path=candidate, metadata=json.loads(str(data["metadata"])),
                            radii_m=np.asarray(data["radii_m"], float),
                            omega_per_ns=np.asarray(data["omega_per_ns"], float)))
                except (OSError, ValueError, KeyError, EOFError, BadZipFile) as error:
                    warnings.warn(f"the table {candidate} cannot be read and is left out "
                                  f"({type(error).__name__}: {error}); delete it and build it again",
                                  stacklevel=2)
            self._table_index[kind] = entries
        return self._table_index[kind]

    def _table_grid(self) -> CacheGrid:
        """Geometric radius grid and frequency grid of the configured tables."""
        low, high = self.config.radial_range_m
        return CacheGrid.geometric(low, high, n_radii=self.config.radial_nodes,
                                   omega_per_ns=self.config.omega_per_ns)

    def _table_matches(self, wavelength_nm: float, stored: _StoredTable) -> bool:
        """Check the boundary, band coefficients, solver, angular storage and axes."""
        metadata = stored.metadata
        if table_method(metadata) != KERNEL_KIND:
            return False
        if not self.receiver_matches(metadata.get("receiver_contract") or {}):
            return False
        band = dict(metadata.get("medium") or {})
        band.pop("provenance", None)
        # Interpolated coefficients may differ in the last bits on another platform.
        if (not same_values(band, self.band_key(wavelength_nm))
                or metadata.get("settings") != asdict(self.solver_settings())
                or metadata.get("radial_phase") != _RADIAL_PHASE):
            return False
        if (metadata.get("detector_angular_model") != _DETECTOR_ANGULAR_MODEL
                or metadata.get("acceptance_degree") != self.acceptance().degree):
            return False
        grid = self._table_grid()
        return (np.array_equal(stored.omega_per_ns, grid.omega_per_ns)
                and stored.radii_m.shape == grid.radii_m.shape
                and np.allclose(stored.radii_m, grid.radii_m, rtol=_GRID_RTOL, atol=0))

    def stored_table(self, kind: str, wavelength_nm: float) -> Path | None:
        """Find the existing table file of this kind and band (step 3).

        Try the physics-key filename first. If absent, match the stored
        settings and grids and compare interpolated band coefficients using
        :func:`lighthit._portable.same_values`. This lets tables prepared with
        another model object with the same water, or on a platform whose
        interpolated coefficients differ in the last bits, serve this kernel.

        Parameters
        ----------
        kind : str
            Table kind, ``"directional"``.
        wavelength_nm : float
            Band wavelength, nm.

        Returns
        -------
        Path or None
            Matching on-disk table, if found.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> example_kernel([[3.0, 0.0, 0.0]]).stored_table("directional", 450.0) is None
        True
        """
        wavelength_nm = float(wavelength_nm)
        table_file_key = (kind, wavelength_nm)
        known = self._table_files.get(table_file_key)
        if known is not None and known.is_file():
            return known
        if self.config.cache_directory is None:
            return None
        path = self.table_path(kind, self.directional_cache_key(wavelength_nm))
        if not path.is_file():
            path = next((stored.path for stored in self._stored_tables(kind)
                         if self._table_matches(wavelength_nm, stored)), None)
        if path is not None:
            self._table_files[table_file_key] = path
        return path

    def directional_cache_names(self, wavelength_nm: float) -> tuple[str, ...]:
        """Identify a band in prepared order ≥2 packs by key or matching filename.

        Parameters
        ----------
        wavelength_nm : float
            Band wavelength, nm.

        Returns
        -------
        tuple of str
            Physics key, with the stored filename's key appended if it differs.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.directional_cache_names(450.0) == (kernel.directional_cache_key(450.0),)
        True
        """
        key = self.directional_cache_key(wavelength_nm)
        stored = self.stored_table(_DIRECTIONAL_KIND, wavelength_nm)
        if stored is None:
            return (key,)
        stored_key = stored.stem.removeprefix(_DIRECTIONAL_PREFIX)
        return (key,) if stored_key == key else (key, stored_key)

    @staticmethod
    def _notify_cache(progress: Callable[[CacheProgress], None] | None,
                      event: CacheProgress) -> None:
        if progress is not None:
            progress(event)

    @staticmethod
    def _atomic_cache_save(cache: DirectionalCache, path: Path) -> None:
        temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npz")
        try:
            cache.save(temporary)
            temporary.replace(path)
        finally:
            if temporary.exists():
                temporary.unlink()

    @staticmethod
    def _json_value(value: object) -> object:
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
        raise TypeError(type(value).__name__)

    def _write_cache_manifest(self, *, wavelengths: np.ndarray,
                              report: CacheBuildReport) -> Path | None:
        if self.config.cache_directory is None:
            return None
        directory = Path(self.config.cache_directory).expanduser().resolve()
        directory.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "lighthit/cache-manifest/1",
            "package_version": VERSION,
            "wavelength_nm": np.asarray(wavelengths, float).tolist(),
            "medium": self.medium.record(),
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

    def directional_cache_key(self, wavelength_nm: float) -> str:
        """Physics hash of a band, solver, grids and glass boundary (step 2).

        Parameters
        ----------
        wavelength_nm : float
            Band wavelength, nm.

        Returns
        -------
        str
            Hash prefix defined by :func:`lighthit.directional.table_key`.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.directional_cache_key(450.0) == kernel.directional_cache_key(460.0)
        False
        """
        config = self.config
        return table_key(band=self.band_key(wavelength_nm), settings=self.solver_settings(),
                         omega_per_ns=config.omega_per_ns, radial_range_m=config.radial_range_m,
                         radial_nodes=config.radial_nodes, radial_phase=_RADIAL_PHASE,
                         acceptance_degree=self.acceptance().degree,
                         receiver_contract=self.receiver_contract())

    def directional_cache_for(self, wavelength_nm: float, *, force: bool = False,
                              progress: Callable[[CacheProgress], None] | None = None,
                              allow_build: bool | None = None,
                              entries: list[CacheBuildEntry] | None = None) -> DirectionalCache:
        """Reuse, load or solve one directional table (step 3).

        Parameters
        ----------
        wavelength_nm : float
            Band wavelength, nm.
        force : bool
            Skip memory and disk reuse.
        progress : callable, optional
            Receive completion and frequency-progress events.
        allow_build : bool, optional
            Override the configured cache policy for this call.
        entries : list of CacheBuildEntry, optional
            Collect the final status for an explicit multi-band build.

        Returns
        -------
        DirectionalCache
            Open table of the requested band, kept on the kernel.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.directional_cache_for(450.0, allow_build=False)
        Traceback (most recent call last):
        ...
        FileNotFoundError: no cache_directory is configured and cache_policy forbids solving the RTE; run kernel.build(...) before transport or use cache_policy='build'
        """
        wavelength_nm = float(wavelength_nm)
        key = self.directional_cache_key(wavelength_nm)
        start_seconds = perf_counter()
        # 3a. An open table of this key.
        table = None if force else self.directional_caches.get(key)
        path = None
        if table is not None:
            status = "memory"
        else:
            # 3b. A table file with this key or with matching physics and grids.
            path = None if force else self.stored_table(_DIRECTIONAL_KIND, wavelength_nm)
            if path is not None:
                table = self._load_directional_table(path)
                status = "loaded"
            else:
                # 3c. Solve the RTE.
                path = self.table_path(_DIRECTIONAL_KIND, key)
                table = self._build_directional_table(
                    wavelength_nm=wavelength_nm, path=path, allow_build=allow_build,
                    progress=progress, start_seconds=start_seconds)
                status = "built"
        self._record_table_status(wavelength_nm=wavelength_nm, status=status, path=path,
                                  start_seconds=start_seconds, entries=entries, progress=progress)
        if status != "memory":
            self.directional_caches[key] = table
        return table

    def _record_table_status(self, *, wavelength_nm: float, status: str, path: Path | None,
                             start_seconds: float, entries: list[CacheBuildEntry] | None,
                             progress: Callable[[CacheProgress], None] | None) -> None:
        """Append the final status of a band to ``entries`` and send it to ``progress``."""
        entry = CacheBuildEntry(kind=_DIRECTIONAL_KIND, wavelength_nm=wavelength_nm, status=status,
                                path=None if path is None else str(path),
                                elapsed_seconds=perf_counter() - start_seconds)
        if entries is not None:
            entries.append(entry)
        self._notify_cache(progress, CacheProgress(
            kind=entry.kind, wavelength_nm=entry.wavelength_nm, action=entry.status,
            path=entry.path, elapsed_seconds=entry.elapsed_seconds))

    def _load_directional_table(self, path: Path) -> DirectionalCache:
        try:
            cache = DirectionalCache.load(path)
        except (OSError, EOFError, BadZipFile) as error:
            raise OSError(f"the table {path} cannot be read ({type(error).__name__}: {error}); "
                          "delete it and build it again") from error
        if not self.receiver_matches(cache.receiver_contract):
            raise ValueError("directional cache has another receiver boundary")
        return cache

    def _missing_table_message(self, wavelength_nm: float, path: Path) -> str:
        """What is missing in the directory of the tables, what is there and what to do."""
        there = sorted({float(table.metadata["medium"]["wavelength_nm"])
                        for table in self._stored_tables(_DIRECTIONAL_KIND) if "medium" in table.metadata})
        if not there:
            found = "the directory has no tables"
        elif any(abs(stored_nm - wavelength_nm) < SAME_WAVELENGTH_NM for stored_nm in there):
            found = "the directory has a table of this wavelength for another water, OM or settings"
        else:
            found = "the directory has tables at " + ", ".join(f"{stored_nm:g}" for stored_nm in there) + " nm"
        return (f"directional table {path} is missing: {found}, needed is one at {wavelength_nm:g} nm; "
                "run kernel.build(...) before transport or use cache_policy='build'")

    def _build_directional_table(self, *, wavelength_nm: float, path: Path | None,
                                 allow_build: bool | None,
                                 progress: Callable[[CacheProgress], None] | None,
                                 start_seconds: float) -> DirectionalCache:
        """Solve the RTE and publish the table file atomically when configured."""
        can_build = self.config.cache_policy == "build" if allow_build is None else bool(allow_build)
        if not can_build:
            if path is None:
                raise FileNotFoundError(
                    "no cache_directory is configured and cache_policy forbids solving the RTE; "
                    "run kernel.build(...) before transport or use cache_policy='build'")
            raise FileNotFoundError(self._missing_table_message(wavelength_nm, path))
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)

        def update(done: int, total: int) -> None:
            self._notify_cache(progress, CacheProgress(
                kind=_DIRECTIONAL_KIND, wavelength_nm=wavelength_nm, action="frequency",
                completed=done, total=total, path=None if path is None else str(path),
                elapsed_seconds=perf_counter() - start_seconds))

        cache = DirectionalCache.build(
            medium=self.medium.band(wavelength_nm), settings=self.solver_settings(),
            grid=self._table_grid(), acceptance_degree=self.acceptance().degree,
            angular_backend=self.resolved_angular_backend(), progress=update, radial_phase=_RADIAL_PHASE,
            receiver_surface=SphereSurface(self.receiver_contract()["radius_m"]),
            receiver_config=self.config.receiver_vertex)
        if path is not None:
            self._atomic_cache_save(cache, path)
            self._table_files[(_DIRECTIONAL_KIND, wavelength_nm)] = path
        return cache

    def source_wavelengths(self, source: LightSource) -> np.ndarray:
        """The wavelengths a transport of ``source`` will actually ask for.

        A monochromatic flash needs only its own line. The kernel quadrature
        would prepare unrelated bands and leave the line missing. A broadband
        flash and the other source types use the configured quadrature.

        Parameters
        ----------
        source : IsotropicFlash or DirectedFlash or track or shower
            Source that will read the tables.

        Returns
        -------
        (W,) array
            Requested wavelengths, nm.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> flash = IsotropicFlash.monochromatic([0.0, 0.0, 0.0], 1.0, 450.0)
        >>> example_kernel([[3.0, 0.0, 0.0]]).source_wavelengths(flash)
        array([450.])
        """
        if isinstance(source, IsotropicFlash):
            return np.atleast_1d(np.asarray(self.flash_nodes(source).wavelength_nm, float))
        if isinstance(source, DirectedFlash):
            return np.array([source.wavelength_nm])
        return self.wavelength.wavelength_nm

    def build(self, wavelengths_nm: ArrayLike | None = None, *, source: LightSource | None = None,
              force: bool = False, progress: bool | str | Callable[[CacheProgress], None] | None = None,
              ge2: bool = True) -> TransportKernel:
        """Build the first-entry directional tables at the wavelengths they will be read.

        When the tables of every kernel wavelength are built, the kernel has a
        ``cache_directory`` and ``ge2`` is true, the order ≥2 pack over all
        frequencies is prepared too (``ge2_kernel_store()``), so that
        ``ge2_kernel_store().save(path)`` writes a complete pack. The directional
        tables then stay on disk and leave memory. The pack holds their order ≥2 part.

        Parameters
        ----------
        wavelengths_nm : array, optional
            Explicit wavelengths in nm, overriding the source or kernel quadrature.
        source : IsotropicFlash or track or shower, optional
            Resolve its bands exactly. A monochromatic flash reads its own line.
        force : bool
            Recompute even if a compatible file exists.
        progress : callable or bool or str, optional
            Receiver for progress events. True or ``"console"`` logs progress.
        ge2 : bool
            Prepare the ≥2 pack if the full quadrature and an on-disk cache are used.

        Returns
        -------
        TransportKernel
            This kernel with the requested tables and build report.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.build(wavelengths_nm=[]).last_build_report.entries
        ()
        """
        # 1. Resolve the requested bands.
        wavelengths = self._build_wavelengths(wavelengths_nm, source)
        reporter = self._build_reporter(progress, wavelengths, force)
        # 2–3. Identify and prepare the directional table of each band.
        entries = []
        for wavelength in wavelengths:
            self.directional_cache_for(float(wavelength), force=force, progress=reporter,
                                       allow_build=True, entries=entries)
        self.last_build_report = CacheBuildReport(tuple(entries))
        # 4. Contract the tables into the order ≥2 pack, then record the build.
        if ge2:
            self._prepare_ge2_pack(wavelengths)
        self._finish_build(wavelengths, reporter)
        return self

    def _finish_build(self, wavelengths: np.ndarray,
                      reporter: Callable[[CacheProgress], None] | None) -> None:
        """Write the cache manifest and report the finished build to the console."""
        self._write_cache_manifest(wavelengths=wavelengths, report=self.last_build_report)
        if isinstance(reporter, _ConsoleCacheProgress):
            reporter.complete(self.last_build_report)

    def _build_wavelengths(self, wavelengths_nm: ArrayLike | None,
                           source: LightSource | None) -> np.ndarray:
        if wavelengths_nm is not None:
            return np.atleast_1d(np.asarray(wavelengths_nm, float))
        if source is not None:
            return self.source_wavelengths(source)
        return self.wavelength.wavelength_nm

    def _build_reporter(self, progress: bool | str | Callable[[CacheProgress], None] | None,
                        wavelengths: np.ndarray, force: bool) -> Callable[[CacheProgress], None] | None:
        if progress in (True, "console"):
            reporter = _ConsoleCacheProgress()
            reporter.plan(self, wavelengths, force)
            return reporter
        if progress is None or progress is False:
            return None
        if callable(progress):
            return progress
        raise ValueError("progress must be None, False, True, 'console' or callable")

    def _prepare_ge2_pack(self, wavelengths: np.ndarray) -> None:
        """Prepare the full frequency pack for a complete on-disk quadrature."""
        if self.config.cache_directory is not None and np.array_equal(
                np.unique(wavelengths), np.unique(self.wavelength.wavelength_nm)):
            self.ge2_kernel_store().bundle(self, np.arange(len(self.config.omega_per_ns)))

    def transport(self, source: IsotropicFlash | DirectedFlash) -> TransportResponse | HybridTransportResponse:
        """Expected photoelectrons of a point flash (the laser route).

        Showers, muons and whole events go through
        :class:`lighthit.shower.ShowerTransport`,
        :class:`lighthit.muon.MuonTransport` and
        :class:`lighthit.event.EventTransport`.

        Parameters
        ----------
        source : IsotropicFlash or DirectedFlash
            Photon count, position, spectral shape or line, and emission time;
            axis and angular law of a directed flash.

        Returns
        -------
        TransportResponse or HybridTransportResponse
            Charge, spectra and bins by collision order at each OM; the second
            for a directed flash (:mod:`lighthit.directed_flash`).

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> flash = IsotropicFlash.monochromatic([0.0, 0.0, 0.0], 1.0, 450.0)
        >>> kernel.config = replace(kernel.config, cache_policy="require")
        >>> kernel.transport(flash)
        Traceback (most recent call last):
        ...
        FileNotFoundError: no cache_directory is configured and cache_policy forbids solving the RTE; run kernel.build(...) before transport or use cache_policy='build'
        """
        if isinstance(source, DirectedFlash):
            from .directed_flash import transport_directed_flash
            return transport_directed_flash(self, source)
        if not isinstance(source, IsotropicFlash):
            raise TypeError("kernel.transport takes an IsotropicFlash or a DirectedFlash; showers, muons and "
                            "events go through ShowerTransport, MuonTransport and EventTransport")
        return transport_flash_first_entry(self, source, method="isotropic")

    def transport_prompt(self, source: LightSource, config: PromptConfig | None = None, *,
                         compute_bins_for_all: bool = False, selection_extra_charge: ArrayLike | None = None,
                         time_origin_ns: ArrayLike | None = None) -> PromptTransportResponse:
        """Prompt signal: scattering orders 0 and exactly 1.

        Returns a :class:`lighthit.prompt_response.PromptTransportResponse` whose
        ``computed_orders`` is ``(0, 1)``; order >= 2 is *not computed* and
        cannot be selected from it.  Order 0 is the point-module quadrature
        (none with ``ballistic_method="external"``); order 1 is the direct
        single-scattering integral with the full HG phase function, counted
        at the first entry into the glass from the prepared
        ``first_entry_tables``.  See :mod:`lighthit.prompt`.

        Parameters
        ----------
        source : track or shower
            Cherenkov source for the prompt solver.
        config : PromptConfig, optional
            Prompt quadrature and screening settings.
        compute_bins_for_all : bool
            Compute bins even below the selection threshold.
        selection_extra_charge : (D,) array, optional
            Additional charge per OM used in the selection, pe.
        time_origin_ns : (D,) array, optional
            Override the reference readout time per OM, ns.

        Returns
        -------
        PromptTransportResponse
            Charge and bins for the prompt orders.

        Example
        -------
        >>> from lighthit.examples.glass_tables import example_glass_kernel
        >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
        >>> track = CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
        >>> kernel.transport_prompt(track).computed_orders
        (0, 1)
        """
        from .prompt import transport_prompt
        return transport_prompt(self, source, config,
                                compute_bins_for_all=compute_bins_for_all,
                                selection_extra_charge=selection_extra_charge,
                                time_origin_ns=time_origin_ns)

    def ge2_kernel_store(self, path: str | Path | None = None) -> Ge2KernelStore:
        """The prepared order >=2 kernels of the shower and muon routes.

        With ``path`` naming a directory written by
        :meth:`lighthit.ge2_kernel_store.Ge2KernelStore.save`, the pack is memory
        mapped instead of being rebuilt from the directional caches.  The
        store is kept on the kernel and reused by every later event.

        Parameters
        ----------
        path : str or Path, optional
            Directory of an order ≥2 pack.

        Returns
        -------
        Ge2KernelStore
            The order ≥2 store attached to this kernel.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> kernel.ge2_kernel_store() is kernel.ge2_kernel_store()
        True
        """
        from .ge2_kernel_store import Ge2KernelStore
        if path is not None:
            self._ge2_store = Ge2KernelStore.load(path)
        elif self._ge2_store is None:
            self._ge2_store = Ge2KernelStore()
        return self._ge2_store

    def response(self, *, spectrum: np.ndarray, components: np.ndarray, charge: np.ndarray,
                 origins: np.ndarray, active: np.ndarray, method: str, metadata: dict) -> TransportResponse:
        """Attach detector and time axes to the wavelength-folded order arrays.

        Parameters
        ----------
        spectrum : (F, D, 3) complex array
            Frequency-domain photoelectrons by order on ``omega_per_ns``,
            with F = len(omega_per_ns) frequencies.
        components : (D, B, 3) array
            Binned charge by order, pe.
        charge : (D, 3) array
            Integrated charge by order, pe.
        origins : (D,) array
            OM time origins, ns.
        active : (D,) bool array
            OM selection mask.
        method : str
            Transport method name.
        metadata : dict
            Numerical and physical details of the calculation.

        Returns
        -------
        TransportResponse
            Input arrays with the detector, frequency grid and relative time bins.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
        >>> charge = np.ones((1, 3))
        >>> bins = np.zeros((1, len(kernel.config.relative_time_edges_ns) - 1, 3))
        >>> kernel.response(spectrum=charge[None], components=bins, charge=charge,
        ...     origins=np.zeros(1), active=np.ones(1, bool), method="flash", metadata={}).charge_pe
        array([3.])
        """
        return TransportResponse(
            detector=self.detector, omega_per_ns=self.config.omega_per_ns.copy(),
            relative_time_edges_ns=self.config.relative_time_edges_ns.copy(),
            spectrum_pe=spectrum, components_pe=components, charge_components_pe=charge,
            time_origin_ns=origins, active=active, method=method, metadata=metadata)

    def flash_nodes(self, source: IsotropicFlash) -> FlashBands:
        r"""Distribute a flash's emitted photons over its wavelength bands.

        For a shape :math:`f` and quadrature weights :math:`w_i`, band :math:`i`
        receives :math:`N_i=N w_i f(\lambda_i)/\sum_j w_j f(\lambda_j)`.
        A line puts every photon at the line wavelength.

        Parameters
        ----------
        source : IsotropicFlash
            Flash with total photon count and a line or spectral shape.

        Returns
        -------
        FlashBands
            Band wavelengths in nm and emitted photon counts.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> flash = IsotropicFlash.monochromatic([0.0, 0.0, 0.0], 5.0, 450.0)
        >>> example_kernel([[3.0, 0.0, 0.0]]).flash_nodes(flash).photons
        array([5.])
        """
        if source.wavelength_nm is not None:
            return FlashBands(wavelength_nm=np.array([source.wavelength_nm]),
                              photons=np.array([source.photons]))
        nodes, weights = self.wavelength.wavelength_nm, self.wavelength.weight_nm
        shape = np.asarray(source.spectral_shape(nodes), float)
        if shape.shape != nodes.shape or not np.isfinite(shape).all() or np.any(shape < 0):
            raise ValueError("flash spectral_shape must return finite nonnegative values")
        norm = float(weights @ shape)
        if norm <= 0:
            raise ValueError("flash spectral_shape has zero integral")
        return FlashBands(wavelength_nm=nodes, photons=source.photons * weights * shape / norm)

    def source_elements(self, source: LightSource) -> SpectralLightElements:
        r"""Read shower elements or discretize a track for the prompt and axial routes.

        Parameters
        ----------
        source : G4Shower, SyntheticShower, SpectralLightElements or CherenkovTrack
            Source that emits Cherenkov light.

        Returns
        -------
        SpectralLightElements
            The existing elements, or track elements of at most ``track_step_m``.

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel, example_step
        >>> elements = example_step()
        >>> example_kernel([[3.0, 0.0, 0.0]]).source_elements(elements) is elements
        True
        """
        if isinstance(source, (G4Shower, SyntheticShower)):
            return source.elements
        if isinstance(source, SpectralLightElements):
            return source
        if isinstance(source, CherenkovTrack):
            return source.to_elements(step_m=self.config.track_step_m)
        raise TypeError("axial/track methods require G4Shower, SyntheticShower, "
                        "SpectralLightElements or CherenkovTrack")


def kernel_on_prepared_cache(kernel: TransportKernel, settings: dict | None, *,
                             cache_directory: str | Path, omega_per_ns: np.ndarray,
                             readout_omega_per_ns: np.ndarray) -> TransportKernel:
    """The kernel of a route on its prepared RTE cache and frequency grids.

    The shower and muon routes call this when binding their prepared data.
    A prepared cache contains on-disk first-entry RTE tables for each band
    on the route's radial and frequency grids. The manifest describes that
    grid and the solver and boundary settings used to produce it.

    The route's ``settings`` (``kernel_settings`` of its data manifest)
    replace fields of the kernel's configuration. The given kernel is
    returned when there are no settings and it already reads
    ``cache_directory`` with both frequency grids; otherwise a sibling
    keeps its medium, detector, bins, threshold and other settings, on that
    cache with the policy ``"require"`` (the cache is never built here).

    Parameters
    ----------
    kernel : TransportKernel
    settings : dict or None
        Configuration fields of the route.
    cache_directory : str or Path
        Directory of the prepared RTE cache; stored unchanged (str or Path)
        in ``KernelConfig.cache_directory``.
    omega_per_ns, readout_omega_per_ns : arrays
        The frequency grids of the tables and of the readout, rad/ns.

    Returns
    -------
    TransportKernel

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> grid = np.linspace(0.0, 1.2, 65)
    >>> sibling = kernel_on_prepared_cache(example_kernel([[3.0, 0.0, 0.0]]), None, cache_directory="rte",
    ...                                    omega_per_ns=grid, readout_omega_per_ns=grid)
    >>> sibling.config.cache_policy
    'require'
    >>> kernel_on_prepared_cache(sibling, None, cache_directory="rte", omega_per_ns=grid,
    ...                          readout_omega_per_ns=grid) is sibling
    True
    """
    config = kernel.config
    if settings:
        config = replace(config, **settings)
    same = (config.cache_directory is not None
            and Path(config.cache_directory).expanduser().resolve() == Path(cache_directory).expanduser().resolve()
            and np.array_equal(np.asarray(config.omega_per_ns), omega_per_ns)
            and config.readout_omega_per_ns is not None
            and np.array_equal(np.asarray(config.readout_omega_per_ns), readout_omega_per_ns))
    if same and not settings:
        return kernel
    sibling_config = replace(config, omega_per_ns=omega_per_ns,
                             readout_omega_per_ns=readout_omega_per_ns,
                             cache_directory=cache_directory, cache_policy="require")
    return TransportKernel(medium=kernel.medium, detector=kernel.detector, config=sibling_config)


__all__ = ["KernelConfig", "CacheProgress", "CacheBuildEntry",
           "CacheBuildReport", "AcceptanceExpansion", "TransportComponent", "TransportResponse",
           "HybridTransportResponse", "FlashBands", "OrderSums", "DetailThreshold",
           "TransportKernel", "kernel_on_prepared_cache"]
