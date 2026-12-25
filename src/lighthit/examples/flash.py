r"""A laser flash in one cluster of Baikal-GVD, with tables of its own.

Why
---
The light of a flash of one wavelength needs small tables. They are built in
minutes on a laptop, so all the steps of a calculation, from the water to the
page of the event, can be repeated without the large tables of the events.

Notation
--------
=========================  ==========================  ====  ===============================
symbol                     code                        unit  meaning
=========================  ==========================  ====  ===============================
:math:`r`                  ``radii_m``                 m     source-to-module distance
:math:`\lambda_{flash}`    ``FLASH_WAVELENGTH_NM``     nm    wavelength of the flash
:math:`N_\gamma`           ``FLASH_PHOTONS``           1     photons emitted by the flash
=========================  ==========================  ====  ===============================

Method
------
1. Take the water, the optical modules (OMs) and the array of
   :func:`lighthit.baikal_model`. ``lighthit-demo geometry`` writes the bounds
   and centres of the array as JSON.
2. Build the four first-entry products and the directional solution for
   the flash wavelength with ``lighthit-demo cache``.
3. Read this cache, transport the flash of :math:`N_\gamma` photons at
   :math:`\lambda_{flash}`, ``FLASH_HEIGHT_M`` above the array centre, and
   save the response and offline viewer with ``lighthit-demo run``.

See ``docs/flash-demo.md`` for the numerical settings.
"""
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import json
import logging
import shlex
import sys
from time import perf_counter

import numpy as np

import lighthit as lh

from ..receiver_first_adaptive import AdaptiveFirstEntry
from ..receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from ..prompt import spectral_tables
from ..receiver_first_rows import optical_tables
from ..receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig, geometry_signature
from ..receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig
from ..readout import FREQUENCIES_PER_NS, READOUT_PER_NS
from .glass_tables import build_first_entry_tables

#: Wavelength of the flash, nm: a common blue calibration laser.
FLASH_WAVELENGTH_NM = 450.0
#: Height of the flash above the centre of the array, m (``docs/flash-demo.md``).
FLASH_HEIGHT_M = 30.0
#: Photons emitted by the flash (``docs/flash-demo.md``).
FLASH_PHOTONS = 1e10
#: Window of the time bins relative to the direct arrival, ns: the readout
#: starts 60 ns before the direct light and ends 740 ns after it. A chosen
#: window; no derivation or measurement is recorded for it (open).
TIME_WINDOW_NS = (-60.0, 740.0)
#: Logarithmic radial step of the tables, :math:`\ln(r_{next}/r)`; the
#: interpolation study in ``docs/order1-tables.md`` uses :math:`r_{next}/r = e^{0.05}`.
LOG_RADIAL_STEP = 0.05

logger = logging.getLogger(__name__)


def standard_config(cache_directory: str | Path, *, require: bool = False,
                    bin_ns: float = 5.) -> lh.KernelConfig:
    """Kernel configuration of the monochromatic isotropic flash.

    The isotropic source has only the monopole and the flash needs one
    wavelength node. The directional cache and the finer readout use the
    standard transport grids described in ``docs/flash-demo.md``.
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
    >>> list(example_sources(lh.baikal_model().detector))
    ['laser']
    """
    centre = lh.describe_geometry(detector).centroid_m
    position_m = centre + np.array([0., 0., FLASH_HEIGHT_M])
    return {"laser": lh.IsotropicFlash.monochromatic(
        position_m=position_m, photons=FLASH_PHOTONS, wavelength_nm=FLASH_WAVELENGTH_NM)}


def _demo_kernel(cache: str | Path, detector: lh.DetectorArray, *, require: bool) -> lh.TransportKernel:
    """Kernel of the Baikal water and ``detector`` with the cache in ``cache``."""
    return lh.TransportKernel(lh.baikal_model().medium, detector,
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
    """Open the kernel with a prepared cache.

    Parameters
    ----------
    cache : str or Path
        Folder written by :func:`prepare_demo_cache`.
    detector : lighthit.DetectorArray
        The array whose cache is read, normally that of :func:`lighthit.baikal_model`.

    Returns
    -------
    lighthit.TransportKernel
        Kernel whose cache policy requires existing tables.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     load_demo_kernel(directory, lh.baikal_model().detector)  # doctest: +ELLIPSIS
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

    >>> kernel = prepare_demo_cache("demo-cache", lh.baikal_model().detector)  # doctest: +SKIP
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
                "(measured with scripts/flash_demo_measurements.py, docs/flash-demo.md).")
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
    detector = lh.baikal_model(clusters=arguments.clusters).detector
    sys.stdout.write(json.dumps(lh.describe_geometry(detector).as_dict(), indent=2) + "\n")


def _cache_command(arguments: argparse.Namespace) -> None:
    """Method step 2: build or validate the cache."""
    detector = lh.baikal_model(clusters=arguments.clusters).detector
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
        detector_label="Baikal-GVD, one cluster")
    summary = EventSummary(event=name, active_modules=active,
                           total_charge_pe=float(response.charge_pe.sum()),
                           response=str(response_path))
    return TransportedEvent(summary=summary, viewer_payload=payload)


def _write_manifest(output: Path, *, kernel: lh.TransportKernel, detector: lh.DetectorArray,
                    profile: str, events: list[EventSummary], viewer: Path) -> None:
    """Write ``manifest.json``: version, geometry, kernel configuration, events and viewer."""
    manifest = {
        "schema": "lighthit/flash-demo/1",
        "version": lh.__version__, "profile": profile,
        "geometry": lh.describe_geometry(detector).as_dict(),
        "config": asdict(kernel.config), "events": [asdict(event) for event in events],
        "viewer": str(viewer),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")


def _run_command(arguments: argparse.Namespace) -> None:
    """Method step 3: transport the flash and write the responses, the viewer and the manifest."""
    detector = lh.baikal_model(clusters=arguments.clusters).detector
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
