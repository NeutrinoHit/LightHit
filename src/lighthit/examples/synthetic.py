r"""Optical demonstration on a synthetic array of identical modules.

Why
---
A deterministic geometry, response and water model let students calculate
an optical signal with public inputs. Two attenuation curves and two
refractive-index curves define the synthetic water over a visible band.

Notation
--------
=========================  ==========================  ====  ===============================
symbol                     code                        unit  meaning
=========================  ==========================  ====  ===============================
:math:`r`                  ``radii_m``                 m     source-to-module distance
:math:`x`                  ``cosine``                  1     arrival cosine at the module
:math:`\lambda`            ``wavelength_nm``           nm    wavelength
:math:`A(x)`               ``angular_acceptance``      1     angular acceptance
:math:`\eta(\lambda)`      ``spectral_efficiency``     1     spectral efficiency
:math:`\eta_0`             ``PEAK_EFFICIENCY``         1     peak of :math:`\eta`
:math:`\sigma_\eta`        ``EFFICIENCY_SIGMA_NM``     nm    Gaussian width of :math:`\eta`
:math:`\lambda_{flash}`    ``FLASH_WAVELENGTH_NM``     nm    wavelength of the flash
:math:`N_\gamma`           ``FLASH_PHOTONS``           1     photons emitted by the flash
:math:`a`                  ``OM_RADIUS_M``             m     radius of the glass sphere
:math:`g`                  ``g``                       1     mean cosine of the HG law
=========================  ==========================  ====  ===============================

An OM is an optical module. The module response is

.. math::
    A(x) = 0.45 + 0.45\,x + 0.10\,x^2, \qquad
    \eta(\lambda) = \eta_0 \exp\left[-\frac{(\lambda - \lambda_{flash})^2}
    {2\sigma_\eta^2}\right],

with :math:`A(1) = 1`, :math:`A(0) = 0.45`, :math:`A(-1) = 0.10`,
:math:`\eta_0 =` ``PEAK_EFFICIENCY`` and :math:`\sigma_\eta =`
``EFFICIENCY_SIGMA_NM``.

Method
------
1. Place strings on a regular polygon and place modules at equal height
   intervals around its midplane: OM :math:`m` of string :math:`s` of
   cluster :math:`c` sits at
   :math:`\mathbf r_{c,s,m} = \mathbf R_c + \boldsymbol\rho_s + z_m \hat z`,
   :math:`z_m = (m - (N_m - 1)/2)\,\Delta z`. ``lighthit-demo geometry``
   writes the array bounds and centres as JSON.
2. Build the four first-entry products and the directional solution for
   the flash wavelength with ``lighthit-demo cache``.
3. Read this cache, transport the flash of :math:`N_\gamma` photons at
   :math:`\lambda_{flash}`, ``FLASH_HEIGHT_M`` above the array centre, and
   save the response and offline viewer with ``lighthit-demo run``.

See ``docs/synthetic-demo.md`` for the model and numerical settings.
"""
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
import argparse
import json
import logging
import shlex
import sys
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike

import lighthit as lh

from ..receiver_first_adaptive import AdaptiveFirstEntry
from ..receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from ..prompt import spectral_tables
from ..receiver_first_rows import optical_tables
from ..receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig, geometry_signature
from ..receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig
from ..shower.api import FREQUENCIES_PER_NS, READOUT_PER_NS
from .glass_tables import build_first_entry_tables

#: Wavelength of the flash, nm, and centre of the spectral efficiency; a
#: definition of the synthetic flash (``docs/synthetic-demo.md``).
FLASH_WAVELENGTH_NM = 450.0
#: Height of the flash above the centre of the array, m (``docs/synthetic-demo.md``).
FLASH_HEIGHT_M = 30.0
#: Photons emitted by the flash (``docs/synthetic-demo.md``).
FLASH_PHOTONS = 1e10
#: Radius of the glass sphere of an OM, m; the effective area is
#: :math:`\pi a^2` (``docs/synthetic-demo.md``).
OM_RADIUS_M = 0.20
#: Peak of the spectral efficiency, at the flash wavelength; a definition of
#: the synthetic OM (``docs/synthetic-demo.md``).
PEAK_EFFICIENCY = 0.20
#: Gaussian width :math:`\sigma_\eta` of the spectral efficiency, nm; a
#: definition of the synthetic OM (``docs/synthetic-demo.md``).
EFFICIENCY_SIGMA_NM = 90.0
#: Window of the time bins relative to the direct arrival, ns: the readout
#: starts 60 ns before the direct light and ends 740 ns after it. A chosen
#: window; no derivation or measurement is recorded for it (open).
TIME_WINDOW_NS = (-60.0, 740.0)
#: Logarithmic radial step of the tables, :math:`\ln(r_{next}/r)`; the
#: interpolation study in ``docs/order1-tables.md`` uses :math:`r_{next}/r = e^{0.05}`.
LOG_RADIAL_STEP = 0.05

logger = logging.getLogger(__name__)


def synthetic_medium_model() -> lh.SpectralMedium:
    """Return the public water fixture evaluated at three visible wavelengths.

    Returns
    -------
    lighthit.SpectralMedium
        Piecewise linear optical properties. See the inputs in
        ``docs/synthetic-demo.md``.

    Example
    -------
    >>> synthetic_medium_model().band(FLASH_WAVELENGTH_NM).g
    0.9
    """
    return lh.SpectralMedium(
        wavelength_nm=[400., 450., 500.], absorption_per_m=[.030, .020, .040],
        scattering_per_m=[.030, .022, .017], phase_index=[1.344, 1.339, 1.336],
        group_index=[1.386, 1.374, 1.367], g=.9,
        provenance="synthetic Baikal-like demo; not a calibration")


def angular_acceptance(cosine: ArrayLike) -> np.ndarray:
    """Acceptance :math:`A(x) = 0.45 + 0.45x + 0.10x^2` at the arrival cosine ``x``.

    The coefficients are the definition of the synthetic fixture
    (``docs/synthetic-demo.md``). Limits: :math:`A(1) = 1` head-on,
    :math:`A(0) = 0.45` transverse, :math:`A(-1) = 0.10` from the rear.

    Example
    -------
    >>> angular_acceptance([1.0, 0.0, -1.0]).tolist()
    [1.0, 0.45, 0.1]
    """
    x = np.asarray(cosine, float)
    return .45 + .45 * x + .10 * x * x


def spectral_efficiency(wavelength_nm: ArrayLike) -> np.ndarray:
    r"""Efficiency :math:`\eta(\lambda) = \eta_0 \exp[-(\lambda - \lambda_{flash})^2 / (2\sigma_\eta^2)]`.

    Parameters
    ----------
    wavelength_nm : array_like
        Wavelength :math:`\lambda`, nm.

    Returns
    -------
    ndarray
        :math:`\eta` of the same shape: :data:`PEAK_EFFICIENCY` at
        :data:`FLASH_WAVELENGTH_NM`, and times :math:`e^{-1/2}` at one
        :data:`EFFICIENCY_SIGMA_NM` away.

    Example
    -------
    >>> float(spectral_efficiency(450.0))
    0.2
    """
    wavelength = np.asarray(wavelength_nm, float)
    return PEAK_EFFICIENCY * np.exp(
        -0.5 * ((wavelength - FLASH_WAVELENGTH_NM) / EFFICIENCY_SIGMA_NM) ** 2)


def baikal_like_detector(*, clusters: int = 1, strings: int = 8, modules: int = 6,
                         cluster_pitch_m: float = 180., string_radius_m: float = 25.,
                         vertical_spacing_m: float = 15.) -> lh.DetectorArray:
    r"""Return a small deterministic array inspired by Baikal-GVD.

    The down-looking OMs occupy a regular polygon, using the dimensions
    in ``docs/synthetic-demo.md``. Their effective area is π times the
    squared sphere radius :data:`OM_RADIUS_M`. The position of OM
    :math:`m` of string :math:`s` of cluster :math:`c` is

    .. math::
        \mathbf r_{c,s,m} = \mathbf R_c + \boldsymbol\rho_s + z_m \hat z,

    with the cluster centre :math:`\mathbf R_c` at :math:`c` times the
    cluster pitch along :math:`x`, the string offset :math:`\boldsymbol\rho_s`
    on a polygon of ``string_radius_m`` at azimuth :math:`2\pi s / N_s`, and
    :math:`z_m = (m - (N_m - 1)/2)` times the vertical spacing.

    The angular polynomial :math:`A(x) = 0.45 + 0.45x + 0.10x^2` has unit
    head-on acceptance :math:`A(1) = 1`, a rear acceptance :math:`A(-1) = 0.10`
    and a transverse acceptance :math:`A(0) = 0.45`. The spectral response
    :math:`\eta(\lambda) = \eta_0 \exp[-(\lambda - \lambda_{flash})^2 /
    (2\sigma_\eta^2)]` is Gaussian, with its maximum at the flash line.

    Parameters
    ----------
    clusters : int
        Number of clusters, placed along :math:`x`.
    strings : int
        Strings per cluster, on a regular polygon.
    modules : int
        OMs per string.
    cluster_pitch_m : float
        Distance between cluster centres, m.
    string_radius_m : float
        Radius of the polygon of strings, m.
    vertical_spacing_m : float
        Distance between OMs on a string, m.

    Returns
    -------
    lighthit.DetectorArray
        Positions and orientations, response functions and integer IDs.

    Example
    -------
    >>> len(baikal_like_detector())
    48

    The acceptance at the rear is 0.10 and the efficiency at the flash line
    is its peak:

    >>> detector = baikal_like_detector()
    >>> float(detector.angular_acceptance(-1.0)), float(detector.spectral_efficiency(450.0))
    (0.1, 0.2)
    """
    cluster_centres = np.zeros((clusters, 3))
    cluster_centres[:, 0] = np.arange(clusters) * cluster_pitch_m
    azimuth = np.arange(strings) * 2 * np.pi / strings
    string_offsets = np.column_stack((string_radius_m * np.cos(azimuth),
                                      string_radius_m * np.sin(azimuth),
                                      np.zeros(strings)))
    heights = (np.arange(modules) - (modules - 1) / 2) * vertical_spacing_m
    module_offsets = np.column_stack((np.zeros(modules), np.zeros(modules), heights))
    # r_{c,s,m} = R_c + rho_s + z_m e_z, ordered cluster, string, module.
    positions = (cluster_centres[:, None, None, :]
                 + string_offsets[None, :, None, :]
                 + module_offsets[None, None, :, :]).reshape(-1, 3)
    count = len(positions)
    orientations = np.tile([0., 0., -1.], (count, 1))
    return lh.DetectorArray(
        positions_m=positions, orientations=orientations,
        effective_area_m2=np.pi * OM_RADIUS_M ** 2,
        angular_acceptance=angular_acceptance, spectral_efficiency=spectral_efficiency,
        receiver_surface=lh.SphereSurface(OM_RADIUS_M),
        identifiers={
            "cluster_id": np.repeat(np.arange(clusters), strings * modules),
            "string_id": np.tile(np.repeat(np.arange(strings), modules), clusters),
            "module_id": np.tile(np.arange(modules), clusters * strings),
        },
        provenance="synthetic Baikal-like geometry and OM; not a calibration")


#: The acceptance :math:`0.45 + 0.45x + 0.10x^2` as a polynomial in
#: :math:`-x`, ascending powers: the form :class:`lighthit.OMResponse` stores.
ANGULAR_PARAMETERS = (0.45, -0.45, 0.10)


def tabulated_response(medium: lh.SpectralMedium) -> lh.OMResponse:
    """The synthetic OM response as tables at the wavelengths of ``medium``.

    The acceptance is the polynomial :data:`ANGULAR_PARAMETERS`; the
    efficiency is :func:`spectral_efficiency` at the stored wavelengths and
    linear between them; the transmission of the glass is one.

    Example
    -------
    >>> tabulated_response(synthetic_medium_model()).efficiency.round(4).tolist()
    [0.1714, 0.2, 0.1714]
    """
    wavelength_nm = np.asarray(medium.wavelength_nm, float)
    return lh.OMResponse(
        angular_parameters=np.array(ANGULAR_PARAMETERS),
        efficiency_wavelength_nm=wavelength_nm, efficiency=spectral_efficiency(wavelength_nm),
        transmission_wavelength_nm=wavelength_nm, transmission=np.ones(len(wavelength_nm)))


def baikal_like_model(**geometry) -> lh.BGVDModel:
    """The synthetic water and array as one model: it can be saved and given tables.

    Parameters
    ----------
    **geometry
        Arguments of :func:`baikal_like_detector`.

    Returns
    -------
    lighthit.BGVDModel
        Water, OMs and their tabulated response (:func:`tabulated_response`).

    Example
    -------
    >>> model = baikal_like_model(strings=8, modules=36, string_radius_m=60.0)
    >>> len(model.detector)
    288
    """
    medium = synthetic_medium_model()
    response = tabulated_response(medium)
    angular, spectral = response.functions()
    detector = replace(baikal_like_detector(**geometry),
                       angular_acceptance=angular, spectral_efficiency=spectral)
    return lh.BGVDModel(medium=medium, detector=detector, dataset="synthetic", fingerprint="",
                        om_response=response)


def standard_config(cache_directory: str | Path, *, require: bool = False,
                    bin_ns: float = 5.) -> lh.KernelConfig:
    """Kernel configuration of the monochromatic isotropic flash.

    The isotropic source has only the monopole and the flash needs one
    wavelength node. The directional cache and the finer readout use the
    standard transport grids described in ``docs/synthetic-demo.md``.
    The spatial and scattering grids use :class:`lighthit.KernelConfig` defaults.

    Parameters
    ----------
    cache_directory : str or Path
        Folder of the directional and first-entry tables.
    require : bool
        If true the cache policy is ``"require"`` (existing tables only),
        otherwise ``"build"``.
    bin_ns : float
        Width of the time bins, ns, over :data:`TIME_WINDOW_NS`. The default
        5 ns is a chosen readout resolution; no derivation is recorded (open).

    Returns
    -------
    lighthit.KernelConfig
        Configuration pointing to the directional and first-entry tables.

    Example
    -------
    >>> standard_config("demo-cache", require=True).cache_policy
    'require'
    """
    cache_directory = Path(cache_directory).expanduser()
    return lh.KernelConfig(
        relative_time_edges_ns=np.arange(TIME_WINDOW_NS[0], TIME_WINDOW_NS[1] + bin_ns, bin_ns),
        omega_per_ns=FREQUENCIES_PER_NS, readout_omega_per_ns=READOUT_PER_NS,
        source_degree=0, azimuthal_degree=0, wavelength_nodes=1,
        cache_directory=cache_directory,
        cache_policy="require" if require else "build",
        first_entry_tables=cache_directory / "first-entry")


def example_sources(detector: lh.DetectorArray) -> dict[str, lh.IsotropicFlash]:
    """The demonstration sources: a 450 nm laser flash 30 m above the array centre.

    The flash emits :data:`FLASH_PHOTONS` = 1e10 photons at
    :data:`FLASH_WAVELENGTH_NM`, at :data:`FLASH_HEIGHT_M` above the centroid
    of ``detector``.

    Showers and muons need the prepared route tables of a data bundle
    (:class:`lighthit.shower.ShowerTransport`, :class:`lighthit.muon.MuonTransport`).

    Returns
    -------
    dict of str to lighthit.IsotropicFlash
        Flash indexed by its ``"laser"`` label.

    Example
    -------
    >>> list(example_sources(baikal_like_detector()))
    ['laser']
    """
    centre = lh.describe_geometry(detector).centroid_m
    position_m = centre + np.array([0., 0., FLASH_HEIGHT_M])
    return {"laser": lh.IsotropicFlash.monochromatic(
        position_m=position_m, photons=FLASH_PHOTONS, wavelength_nm=FLASH_WAVELENGTH_NM)}


def _demo_kernel(cache: str | Path, detector: lh.DetectorArray, *, require: bool) -> lh.TransportKernel:
    """Kernel of the synthetic water and ``detector`` with the cache in ``cache``."""
    return lh.TransportKernel(synthetic_medium_model(), detector,
                              standard_config(cache, require=require))


def _demo_radii_m(kernel: lh.TransportKernel) -> np.ndarray:
    r"""OM distances of the full tables: log-spaced nodes over the radial range of the kernel.

    The number of nodes is :math:`N = \lceil \ln(r_{max}/r_{min}) / \Delta \rceil + 1`
    with :math:`\Delta` = ``LOG_RADIAL_STEP``. ``geomspace`` then spaces the
    nodes by :math:`\ln(r_{max}/r_{min})/(N-1) \le \Delta`.
    """
    r_min_m, r_max_m = kernel.config.radial_range_m
    radial_nodes = int(np.ceil(np.log(r_max_m / r_min_m) / LOG_RADIAL_STEP)) + 1
    return np.geomspace(r_min_m, r_max_m, radial_nodes)


def _first_entry_ready(kernel: lh.TransportKernel) -> bool:
    """Whether the four first-entry products of ``kernel`` are stored and match its inputs.

    The products are ``q1-reference``, ``q1-adaptive``, ``geometry`` and
    ``q1-bands``. They must load, carry the default full grids, and agree
    with the kernel on the sphere radius, the phase function, the radial nodes, the
    optical tables and the geometry signature of the bands.
    """
    root = kernel.config.first_entry_tables
    phase = kernel.medium.phase_function
    radius_m = float(kernel.detector.receiver_surface.radii(1)[0])
    radii_m = _demo_radii_m(kernel)
    tables = optical_tables(spectral_tables(kernel))
    geometry_config = ReceiverGeometryConfig()
    try:
        reference = FirstEntryAtlas.load(root / "q1-reference")
        AdaptiveFirstEntry.load(root / "q1-adaptive", fine=reference)
        geometry = ReceiverGeometry.load(root / "geometry")
        bands = SpectralFirstEntry.load(root / "q1-bands")
    except (OSError, ValueError, KeyError, TypeError):
        return False
    grids_match = (
        reference.config == FirstEntryAtlasConfig(path_nodes=geometry_config.path_nodes)
        and geometry.config == geometry_config
        and bands.config == SpectralFirstEntryConfig())
    radius_matches = reference.radius_m == bands.radius_m == radius_m
    phase_matches = reference.phase_function == geometry.phase_function == bands.phase_function == phase
    radii_match = (np.array_equal(reference.radii_m, radii_m)
                   and np.array_equal(geometry.radii_unit, radii_m / radius_m))
    signature_matches = bands.metadata.get("geometry_signature") == geometry_signature(geometry)
    optics_match = all(np.array_equal(values, reference.tables[key])
                       and np.array_equal(values, bands.tables[key])
                       for key, values in tables.items())
    return (grids_match and radius_matches and phase_matches and radii_match
            and signature_matches and optics_match)


def _cache_ready(kernel: lh.TransportKernel) -> bool:
    """Whether the directional table of the flash and the first-entry products are stored."""
    return (kernel.stored_table("directional", FLASH_WAVELENGTH_NM) is not None
            and _first_entry_ready(kernel))


def load_demo_kernel(cache: str | Path, detector: lh.DetectorArray) -> lh.TransportKernel:
    """Open the synthetic kernel with a prepared cache.

    Parameters
    ----------
    cache : str or Path
        Folder written by :func:`prepare_demo_cache`.
    detector : lighthit.DetectorArray
        The array whose cache is read, normally :func:`baikal_like_detector`.

    Returns
    -------
    lighthit.TransportKernel
        Kernel whose cache policy requires existing tables.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     load_demo_kernel(directory, baikal_like_detector())  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    FileNotFoundError: ...lighthit-demo cache --cache ...
    """
    kernel = _demo_kernel(cache, detector, require=True)
    if not _cache_ready(kernel):
        command = shlex.join(["lighthit-demo", "cache", "--cache", str(cache)])
        raise FileNotFoundError(f"The full demonstration tables are missing. Run {command}")
    return kernel


def _log_rows(table: str, done: int, total: int) -> None:
    """Log the progress of ``table`` about every tenth of its ``total`` rows."""
    if done == total or done % max(1, total // 10) == 0:
        logger.info("%s: %d/%d rows", table, done, total)


def _build_demo_first_entry(kernel: lh.TransportKernel) -> None:
    """Write the four first-entry products on the default full grids."""
    geometry_config = ReceiverGeometryConfig()
    build_first_entry_tables(
        kernel, kernel.config.first_entry_tables, _demo_radii_m(kernel),
        atlas=FirstEntryAtlasConfig(path_nodes=geometry_config.path_nodes),
        geometry=geometry_config, bands=SpectralFirstEntryConfig(), progress=_log_rows)


def prepare_demo_cache(cache: str | Path, detector: lh.DetectorArray, *,
                       force: bool = False) -> lh.TransportKernel:
    """Method step 2: prepare the full first-entry tables and the RTE solution of the flash.

    Parameters
    ----------
    cache : str or Path
        Folder of the tables.
    detector : lighthit.DetectorArray
        The array whose tables are built.
    force : bool
        Rebuild the tables even when a compatible cache exists.

    Returns
    -------
    lighthit.TransportKernel
        Kernel with the tables saved to the cache directory.

    Example
    -------
    This is the same full calculation as ``lighthit-demo cache --cache demo-cache``.

    >>> kernel = prepare_demo_cache("demo-cache", baikal_like_detector())  # doctest: +SKIP
    >>> load_demo_kernel("demo-cache", kernel.detector).config.cache_policy  # doctest: +SKIP
    'require'
    """
    kernel = _demo_kernel(cache, detector, require=False)
    if _cache_ready(kernel) and not force:
        logger.info("Reusing full demonstration tables in %s", cache)
        return kernel

    start = perf_counter()
    logger.info("Integrating the full glass tables and solving the flash RTE. "
                "The build takes about 20 minutes and 1.48 GiB with four threads "
                "(measured with scripts/synthetic_measurements.py, docs/synthetic-demo.md).")
    # 2a. Integrate the glass time profiles and fold the optics.
    if force or not _first_entry_ready(kernel):
        _build_demo_first_entry(kernel)
    # 2b. Solve the RTE for the isotropic flash's wavelength.
    kernel.build(source=example_sources(detector)["laser"], force=force, progress="console", ge2=False)
    logger.info("Built demonstration tables in %.1f s", perf_counter() - start)
    return kernel


def _json_default(value):
    """``json.dumps`` fallback: arrays become lists and paths become strings."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _geometry_command(arguments: argparse.Namespace) -> None:
    """Method step 1: print the bounds and centres of the array as JSON."""
    detector = baikal_like_detector(clusters=arguments.clusters)
    sys.stdout.write(json.dumps(lh.describe_geometry(detector).as_dict(), indent=2) + "\n")


def _cache_command(arguments: argparse.Namespace) -> None:
    """Method step 2: build or validate the cache."""
    detector = baikal_like_detector(clusters=arguments.clusters)
    prepare_demo_cache(arguments.cache, detector, force=arguments.force)


@dataclass(frozen=True)
class EventSummary:
    """The result of one transported source, as written to the manifest.

    Attributes
    ----------
    event : str
        Label of the source.
    active_modules : int
        Number of OMs with a charge of at least ``KernelConfig.threshold_pe``, pe.
    total_charge_pe : float
        Charge summed over the OMs, pe.
    response : str
        Path of the saved response file.
    """
    event: str
    active_modules: int
    total_charge_pe: float
    response: str


@dataclass(frozen=True)
class TransportedEvent:
    """A transported source: its manifest summary and its viewer payload."""
    summary: EventSummary
    viewer_payload: dict


def _transport_and_save(*, kernel: lh.TransportKernel, name: str, source: lh.IsotropicFlash,
                        output: Path, allow_empty: bool) -> TransportedEvent:
    """Transport ``source``, save its response and return its summary and viewer payload."""
    logger.info("Transport %s", name)
    response = kernel.transport(source)
    active = int(response.active.sum())
    if active == 0 and not allow_empty:
        raise RuntimeError(
            f"{name}: no active modules; inspect the explicit source pose, "
            "threshold and detector bounds, or pass --allow-empty")
    response_path = response.save(output / f"{name}-response.npz")
    payload = lh.viewer_payload(
        response, source=source, event_id=name, label=name,
        detector_label="synthetic Baikal-like detector")
    summary = EventSummary(event=name, active_modules=active,
                           total_charge_pe=float(response.charge_pe.sum()),
                           response=str(response_path))
    return TransportedEvent(summary=summary, viewer_payload=payload)


def _write_manifest(output: Path, *, kernel: lh.TransportKernel, detector: lh.DetectorArray,
                    profile: str, events: list[EventSummary], viewer: Path) -> None:
    """Write ``manifest.json``: version, geometry, kernel configuration, events and viewer."""
    manifest = {
        "schema": "lighthit/synthetic-demo/1",
        "version": lh.__version__, "profile": profile,
        "geometry": lh.describe_geometry(detector).as_dict(),
        "config": asdict(kernel.config), "events": [asdict(event) for event in events],
        "viewer": str(viewer),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")


def _run_command(arguments: argparse.Namespace) -> None:
    """Method step 3: transport the flash and write the responses, the viewer and the manifest."""
    detector = baikal_like_detector(clusters=arguments.clusters)
    # 3a. Read the prepared cache.
    kernel = load_demo_kernel(arguments.cache, detector)
    output = Path(arguments.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # 3b. Transport every source and save its response.
    events = []
    payloads = []
    for name, source in example_sources(detector).items():
        transported = _transport_and_save(kernel=kernel, name=name, source=source,
                                          output=output, allow_empty=arguments.allow_empty)
        events.append(transported.summary)
        payloads.append(transported.viewer_payload)
    # 3c. Write the viewer and the manifest.
    viewer = lh.write_event_viewer(lh.merge_event_viewers(*payloads), output / "viewer.html")
    _write_manifest(output, kernel=kernel, detector=detector, profile=arguments.profile,
                    events=events, viewer=viewer)
    sys.stdout.write(json.dumps([asdict(event) for event in events], indent=2) + "\n")
    logger.info("Viewer: %s", viewer)


def _parser() -> argparse.ArgumentParser:
    """Command line with the subcommands ``geometry``, ``cache`` and ``run``."""
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(dest="command", required=True)
    geometry = subcommands.add_parser("geometry", help="print explicit array bounds and centres")
    geometry.add_argument("--clusters", type=int, default=1)
    geometry.set_defaults(function=_geometry_command)
    cache = subcommands.add_parser("cache", help="build or validate reusable transport tables")
    cache.add_argument("--cache", required=True)
    cache.add_argument("--clusters", type=int, default=1)
    cache.add_argument("--force", action="store_true")
    cache.set_defaults(function=_cache_command)
    run = subcommands.add_parser("run", help="transport events using an already prepared cache")
    run.add_argument("--cache", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--profile", choices=("standard",), default="standard",
                     help="written to the manifest")
    run.add_argument("--clusters", type=int, default=1)
    run.add_argument("--allow-empty", action="store_true")
    run.set_defaults(function=_run_command)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """Dispatch the geometry, cache or flash calculation.

    Returns
    -------
    None
        The selected command writes its result to stdout or disk.

    Example
    -------
    >>> _parser().parse_args(["geometry"]).clusters
    1
    """
    parser = _parser()
    arguments = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        arguments.function(arguments)
    except FileNotFoundError as error:
        parser.exit(2, f"{error}\n")


if __name__ == "__main__":
    main()
