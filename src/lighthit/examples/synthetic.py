"""Optical demonstration on a synthetic array of identical modules.

Why
---
A deterministic geometry, response and water model let students calculate
an optical signal with public inputs. Two attenuation curves and two
refractive-index curves define the synthetic water over a visible band.

Notation
--------
``r`` is the source-to-module distance in metres, ``x`` the arrival cosine,
and ``λ`` the wavelength in nm. An OM is an optical module.

Method
------
1. Place strings on a regular polygon and place modules at equal height
   intervals around its midplane. ``lighthit-demo geometry`` writes the
   array bounds and centres as JSON.
2. Build the four first-entry products and the directional solution for
   the flash wavelength with ``lighthit-demo cache``.
3. Read this cache, transport the flash and save the response and offline
   viewer with ``lighthit-demo run``.

See ``docs/synthetic-demo.md`` for the model and numerical settings.
"""
from collections.abc import Sequence
from dataclasses import asdict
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
from ..shower.api import FREQUENCIES_PER_NS, READOUT_PER_NS
from .glass_tables import build_first_entry_tables

FLASH_WAVELENGTH_NM = 450.0
# The interpolation study in docs/order1-tables.md uses r_next / r = exp(0.05).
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


def baikal_like_detector(*, clusters: int = 1, strings: int = 8, modules: int = 6,
                         cluster_pitch_m: float = 180., string_radius_m: float = 25.,
                         vertical_spacing_m: float = 15.) -> lh.DetectorArray:
    """Return a small deterministic array inspired by Baikal-GVD.

    The down-looking OMs occupy a regular polygon, using the dimensions
    in ``docs/synthetic-demo.md``. Their effective area is π times the
    squared sphere radius. The angular polynomial has unit head-on
    acceptance, zero rear acceptance and a transverse acceptance of 0.45.
    The spectral response is Gaussian, with its maximum at the flash line.

    Returns
    -------
    lighthit.DetectorArray
        Positions and orientations, response functions and integer IDs.

    Example
    -------
    >>> len(baikal_like_detector())
    48
    """
    cluster_centres = np.zeros((clusters, 3))
    cluster_centres[:, 0] = np.arange(clusters) * cluster_pitch_m
    azimuth = np.arange(strings) * 2 * np.pi / strings
    string_offsets = np.column_stack((string_radius_m * np.cos(azimuth),
                                      string_radius_m * np.sin(azimuth),
                                      np.zeros(strings)))
    heights = (np.arange(modules) - (modules - 1) / 2) * vertical_spacing_m
    positions = (cluster_centres[:, None, None, :]
                 + string_offsets[None, :, None, :]
                 + np.column_stack((np.zeros(modules), np.zeros(modules), heights))
                 [None, None, :, :]).reshape(-1, 3)
    count = len(positions)
    orientations = np.tile([0., 0., -1.], (count, 1))

    def angular_acceptance(cosine):
        x = np.asarray(cosine, float)
        return .45 + .45 * x + .10 * x * x

    def spectral_efficiency(wavelength_nm):
        wavelength = np.asarray(wavelength_nm, float)
        return .20 * np.exp(-0.5 * ((wavelength - FLASH_WAVELENGTH_NM) / 90.) ** 2)

    return lh.DetectorArray(
        positions_m=positions, orientations=orientations, effective_area_m2=np.pi * .20 ** 2,
        angular_acceptance=angular_acceptance, spectral_efficiency=spectral_efficiency,
        receiver_surface=lh.SphereSurface(.20),
        identifiers={
            "cluster_id": np.repeat(np.arange(clusters), strings * modules),
            "string_id": np.tile(np.repeat(np.arange(strings), modules), clusters),
            "module_id": np.tile(np.arange(modules), clusters * strings),
        },
        provenance="synthetic Baikal-like geometry and OM; not a calibration")


def standard_config(cache_directory: str | Path, *, require: bool = False,
                    bin_ns: float = 5.) -> lh.KernelConfig:
    """Full transport resolution for an isotropic line source.

    The isotropic source has only the monopole and the line needs one
    wavelength node. The directional cache and the finer readout use the
    standard transport grids described in ``docs/synthetic-demo.md``.
    The spatial and scattering grids use :class:`lighthit.KernelConfig` defaults.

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
        relative_time_edges_ns=np.arange(-60., 740. + bin_ns, bin_ns),
        omega_per_ns=FREQUENCIES_PER_NS, readout_omega_per_ns=READOUT_PER_NS,
        source_degree=0, azimuthal_degree=0, wavelength_nodes=1,
        cache_directory=cache_directory,
        cache_policy="require" if require else "build",
        first_entry_tables=Path(cache_directory) / "first-entry")


def example_sources(detector: lh.DetectorArray) -> dict[str, lh.IsotropicFlash]:
    """The demonstration sources: a 450 nm laser flash 30 m above the array centre.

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
    return {"laser": lh.IsotropicFlash.monochromatic(
        centre + np.array([0., 0., 30.]), 1e10, FLASH_WAVELENGTH_NM)}


def _demo_kernel(cache: str | Path, detector: lh.DetectorArray, *, require: bool) -> lh.TransportKernel:
    return lh.TransportKernel(synthetic_medium_model(), detector,
                              standard_config(cache, require=require))


def _demo_radii_m(kernel: lh.TransportKernel) -> np.ndarray:
    r_min_m, r_max_m = kernel.config.radial_range_m
    radial_nodes = int(np.ceil(np.log(r_max_m / r_min_m) / LOG_RADIAL_STEP)) + 1
    return np.geomspace(r_min_m, r_max_m, radial_nodes)


def _first_entry_ready(kernel: lh.TransportKernel) -> bool:
    root = kernel.config.first_entry_tables
    g = kernel.medium.g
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
    return (
        reference.config == FirstEntryAtlasConfig(path_nodes=geometry_config.path_nodes)
        and geometry.config == geometry_config
        and bands.config == SpectralFirstEntryConfig()
        and reference.radius_m == bands.radius_m == radius_m
        and reference.g == geometry.g == bands.g == g
        and np.array_equal(reference.radii_m, radii_m)
        and np.array_equal(geometry.radii_unit, radii_m / radius_m)
        and bands.metadata.get("geometry_signature") == geometry_signature(geometry)
        and all(np.array_equal(values, reference.tables[key])
                and np.array_equal(values, bands.tables[key]) for key, values in tables.items()))


def _cache_ready(kernel: lh.TransportKernel) -> bool:
    return (kernel.stored_table("directional", FLASH_WAVELENGTH_NM) is not None
            and _first_entry_ready(kernel))


def load_demo_kernel(cache: str | Path, detector: lh.DetectorArray) -> lh.TransportKernel:
    """Open the synthetic kernel with a prepared cache.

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
    if done == total or done % max(1, total // 10) == 0:
        logger.info("%s: %d/%d rows", table, done, total)


def _build_demo_first_entry(kernel: lh.TransportKernel) -> None:
    geometry = ReceiverGeometryConfig()
    build_first_entry_tables(
        kernel, kernel.config.first_entry_tables, _demo_radii_m(kernel),
        atlas=FirstEntryAtlasConfig(path_nodes=geometry.path_nodes),
        geometry=geometry, bands=SpectralFirstEntryConfig(), progress=_log_rows)


def prepare_demo_cache(cache: str | Path, detector: lh.DetectorArray, *,
                       force: bool = False) -> lh.TransportKernel:
    """Prepare the full first-entry tables and the RTE solution of the flash.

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
                "A first build took about 20 minutes and used 1.48 GiB with four threads "
                "(docs/synthetic-demo.md).")
    # 1. Integrate the glass time profiles and fold the optics.
    if force or not _first_entry_ready(kernel):
        _build_demo_first_entry(kernel)
    # 2. Solve the RTE for the isotropic flash's wavelength.
    kernel.build(source=example_sources(detector)["laser"], force=force, progress="console", ge2=False)
    logger.info("Built demonstration tables in %.1f s", perf_counter() - start)
    return kernel


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def _geometry_command(arguments: argparse.Namespace) -> None:
    detector = baikal_like_detector(clusters=arguments.clusters)
    sys.stdout.write(json.dumps(lh.describe_geometry(detector).as_dict(), indent=2) + "\n")


def _cache_command(arguments: argparse.Namespace) -> None:
    detector = baikal_like_detector(clusters=arguments.clusters)
    prepare_demo_cache(arguments.cache, detector, force=arguments.force)


def _run_command(arguments: argparse.Namespace) -> None:
    detector = baikal_like_detector(clusters=arguments.clusters)
    kernel = load_demo_kernel(arguments.cache, detector)
    config = kernel.config
    output = Path(arguments.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    selected = example_sources(detector)
    payloads = []
    rows = []
    for name, source in selected.items():
        logger.info("Transport %s", name)
        response = kernel.transport(source)
        active = int(response.active.sum())
        if active == 0 and not arguments.allow_empty:
            raise RuntimeError(
                f"{name}: no active modules; inspect the explicit source pose, "
                "threshold and detector bounds, or pass --allow-empty")
        response_path = response.save(output / f"{name}-response.npz")
        payloads.append(lh.viewer_payload(
            response, source=source, event_id=name, label=name,
            detector_label="synthetic Baikal-like detector"))
        rows.append({"event": name, "active_modules": active,
                     "total_charge_pe": float(response.charge_pe.sum()),
                     "response": str(response_path)})
    payload = lh.merge_event_viewers(*payloads)
    viewer = lh.write_event_viewer(payload, output / "viewer.html")
    manifest = {
        "schema": "lighthit/synthetic-demo/1",
        "version": lh.__version__, "profile": arguments.profile,
        "geometry": lh.describe_geometry(detector).as_dict(),
        "config": asdict(config), "events": rows, "viewer": str(viewer),
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, default=_json_default), encoding="utf-8")
    sys.stdout.write(json.dumps(rows, indent=2) + "\n")
    logger.info("Viewer: %s", viewer)


def _parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    sub = value.add_subparsers(dest="command", required=True)
    geometry = sub.add_parser("geometry", help="print explicit array bounds and centres")
    geometry.add_argument("--clusters", type=int, default=1)
    geometry.set_defaults(function=_geometry_command)
    cache = sub.add_parser("cache", help="build or validate reusable transport tables")
    cache.add_argument("--cache", required=True)
    cache.add_argument("--profile", choices=("standard",), default="standard")
    cache.add_argument("--clusters", type=int, default=1)
    cache.add_argument("--sources", nargs="+", choices=("all", "laser"),
                       default=["all"])
    cache.add_argument("--force", action="store_true")
    cache.set_defaults(function=_cache_command)
    run = sub.add_parser("run", help="transport events using an already prepared cache")
    run.add_argument("--cache", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--profile", choices=("standard",), default="standard")
    run.add_argument("--clusters", type=int, default=1)
    run.add_argument("--sources", nargs="+", choices=("all", "laser"),
                     default=["all"])
    run.add_argument("--allow-empty", action="store_true")
    run.set_defaults(function=_run_command)
    return value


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
