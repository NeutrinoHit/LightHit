"""Point Green function from a TOML description (the ``lighthit`` command).

Why
---
Compute the optical response per unit effective area without detector geometry.
The command reads medium, source, observation, solver and readout settings.
The preset replaces the TOML solver settings when specified.

Notation
--------
``omega_per_ns`` is angular frequency in rad/ns and ``front_time_ns`` is the
light-front arrival time. Orders 0, 1 and ≥2 denote the number of collisions.

Method
------
1. Load synthetic, explicit parameter or file-backed water and resolve the
   source as a directed pencil or an isotropic point flash.
2. Solve for frequency coefficients with :class:`PointGreenSolver`.
   With ``--charge-only``, evaluate only zero frequency, the all-time charge.
3. Write ``spectrum.npz`` and ``report.json``. A frequency scan also writes
   ``profiles.npz`` with unsmoothed and convolved time bins. ``--plots`` adds
   separate figures for each observation.
"""
import argparse
from collections.abc import Sequence
from dataclasses import asdict
import json
import logging
from pathlib import Path
import platform
import sys
from time import perf_counter
import tomllib
from typing import Any, NamedTuple

import numpy as np
import scipy

from . import __version__
from .medium import Medium, synthetic_medium
from .green import GreenResult, PointGreenSolver, SolverSettings
from .readout import TimeProfile
from .providers import load_bgvd_water


def peak_rss_mib() -> float | None:
    """Return the process high-water mark in MiB.

    Returns
    -------
    float or None
        Peak resident memory if the operating system reports it.

    Example
    -------
    >>> peak = peak_rss_mib()
    >>> peak is None or peak > 0
    True
    """
    try:
        import resource
        value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return value / (1024**2 if sys.platform == "darwin" else 1024)
    except (ImportError, AttributeError):
        return None


class PointConfiguration(NamedTuple):
    """The original input alongside the water and solver settings it selects."""

    input: dict[str, Any]
    medium: Medium
    settings: SolverSettings


def configure(path: str | Path, preset: str | None = None) -> PointConfiguration:
    r"""Read the TOML settings and construct the medium and numerical solver settings.

    Parameters
    ----------
    path : str or Path
        Point calculation TOML file.
    preset : str or None
        Solver preset replacing the TOML solver section, if specified.

    Returns
    -------
    PointConfiguration
        Original TOML mapping, resolved water and resolved solver settings.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "point.toml"
    ...     _ = path.write_text('[medium]\nkind = "synthetic"\n')
    ...     config, medium, settings = configure(path, "quick")
    >>> config["medium"]["kind"], settings == SolverSettings.quick()
    ('synthetic', True)
    """
    with open(path, "rb") as stream:
        config = tomllib.load(stream)
    water = config.get("medium", {})
    kind = water.get("kind", "synthetic")
    if kind == "synthetic":
        medium = synthetic_medium()
    elif kind == "parameters":
        medium = Medium(**{name: value for name, value in water.items() if name != "kind"})
    elif kind == "bgvd_water":
        band = {name: water[name] for name in ("wavelength_nm", "g") if name in water}
        medium = load_bgvd_water(water.get("path"), **band)
    else:
        raise ValueError(f"Unknown medium kind: {kind}")
    settings = SolverSettings(**config.get("solver", {}))
    if preset is not None:
        settings = {"quick": SolverSettings.quick, "balanced": SolverSettings,
                    "refined": SolverSettings.refined}[preset]()
    return PointConfiguration(config, medium, settings)


def save_figures(result: GreenResult, raw: TimeProfile, smooth: TimeProfile, output: Path) -> None:
    """Draw the spectrum and both time readouts of each observation.

    Returns
    -------
    None
        Figures are written under ``output / "figures"``.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> solver = PointGreenSolver(synthetic_medium(), SolverSettings.quick())
    >>> result = solver.solve([0.0, 0.1], [10.0, 0.0, 0.0], direction=None)
    >>> raw = result.readout([0.0, 40.0, 80.0])
    >>> smooth = result.readout([0.0, 40.0, 80.0], sigma_ns=5.0)
    >>> with TemporaryDirectory() as directory:
    ...     output = Path(directory)
    ...     save_figures(result, raw=raw, smooth=smooth, output=output)
    ...     sorted(path.name for path in (output / "figures").iterdir())
    ['raw-0.png', 'readout-0.png', 'spectrum-0.png']
    """
    import matplotlib.pyplot as plt
    directory = output / "figures"
    directory.mkdir(parents=True, exist_ok=True)
    # Independent figures, default matplotlib colors. Rates are bin averages.
    for d in range(len(result.radii_m)):
        for profile, name in ((raw, "raw"), (smooth, "readout")):
            fig, ax = plt.subplots(figsize=(8, 4.8))
            for p, label in enumerate(("0 scattering", "1 scattering", ">=2 scattering")):
                ax.plot(profile.centers_ns, profile.components[d, :, p] / np.diff(profile.edges_ns), label=label)
            ax.plot(profile.centers_ns, profile.rate_per_m2_ns[d], label="total", linewidth=2)
            ax.axvline(result.front_time_ns[d], linestyle=":", label="r / c_g")
            ax.set(xlabel="Time since emission origin [ns]", ylabel="Response [m^-2 ns^-1]",
                   title=f"Point {d}, sigma = {profile.sigma_ns:g} ns")
            ax.legend()
            fig.tight_layout()
            fig.savefig(directory / f"{name}-{d}.png", dpi=150)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 4.8))
        spectrum = result.spectrum[:, d] * np.exp(-1j * result.omega_per_ns * result.front_time_ns[d])
        ax.plot(result.omega_per_ns, spectrum.real, label="Re")
        ax.plot(result.omega_per_ns, spectrum.imag, label="Im")
        ax.set(xlabel="omega [rad/ns]", ylabel="Spectrum [m^-2]", title="Spectrum with light-front phase removed")
        ax.legend()
        fig.tight_layout()
        fig.savefig(directory / f"spectrum-{d}.png", dpi=150)
        plt.close(fig)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="LightHit: point Green function, per unit effective detector area")
    parser.add_argument("--config", required=True, help="TOML file with medium and solver settings")
    parser.add_argument("--output", default="lighthit-point-green")
    parser.add_argument("--preset", choices=["quick", "balanced", "refined"])
    parser.add_argument("--repeat", type=int, default=1, help="Number of successive solves")
    parser.add_argument("--angular-backend", choices=["numpy", "numba"], default="numpy",
                        help="Free-tail backend. Numba requires .[accelerate]. First-call JIT is timed.")
    parser.add_argument("--single-backend", choices=["auto", "numpy", "numba"], default="auto",
                        help="Exact first-order scalar backend. Auto uses numba when installed.")
    parser.add_argument("--charge-only", action="store_true")
    parser.add_argument("--plots", action="store_true")
    return parser


def _solve(args, config, medium, settings):
    source = config.get("source", {})
    mode = source.get("kind", "directed")
    if mode not in ("directed", "isotropic"):
        raise ValueError("source.kind must be directed or isotropic")
    direction = source.get("direction", [0, 0, 1]) if mode == "directed" else None
    # Default observation is 20 m from the source at 60 degrees to +z.
    displacement_m = config.get("detector", {}).get("displacement_m", [10 * np.sqrt(3), 0, 10])
    frequency = config.get("frequency", {})
    omega_per_ns = (np.array([0.0]) if args.charge_only else
                    np.linspace(0, frequency.get("max_per_ns", 1.2), frequency.get("nodes", 241)))
    solver = PointGreenSolver(medium, settings, angular_backend=args.angular_backend,
                              single_backend=args.single_backend)
    runs = []
    for index in range(args.repeat):
        result = solver.solve(omega_per_ns, displacement_m, direction=direction,
                              photons=source.get("photons", 1),
                              emission_time_ns=source.get("time_ns", 0))
        runs.append(result.timings_s)
        logging.info("solve %d: %.6f s", index + 1, result.timings_s["total"])
    return result, runs


def _report(config, medium, settings, result, runs):
    return dict(version=__version__, medium=asdict(medium), settings=asdict(settings),
                  angular_backend=result.angular_backend,
                  single_backend=result.single_backend,
                  timing_note="Each run includes its real costs; first numba use may include JIT compilation/cache loading",
                  source=config.get("source", {}), displacement_m=result.displacement_m.tolist(),
                  charge_per_m2=result.charge_per_m2.tolist(),
                  charge_components_per_m2=result.components[0].real.tolist(),
                  front_time_ns=result.front_time_ns.tolist(),
                  solve_runs=runs, median_solve_s=float(np.median([r['total'] for r in runs])),
                  first_quadrature_error=result.first_quadrature_error,
                  environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                   platform=platform.platform(), machine=platform.machine(), processor=platform.processor()),
                  approximation="Exact 0 and full-HG 1; all >=2 use HG coefficients through L and exact free angular tail",
                  units="m^-2 per photon; detector efficiency=1; multiply by small effective area for expected counts",
                  cache="none; the angular solve is shared by observations within a call",
                  private_data_note="Results from a private medium must remain local")


def _write_readout(args, config, result, output, report):
    tr = config.get("readout", {})
    front = float(np.min(result.front_time_ns))
    width = tr.get("bin_width_ns", 2.0)
    if not np.isfinite(width) or width <= 0:
        raise ValueError("readout.bin_width_ns must be positive")
    edges = np.arange(front + tr.get("start_relative_front_ns", -30),
                      front + tr.get("stop_relative_front_ns", 650) + width * 0.5, width)
    raw = result.readout(edges, 0)
    smooth = result.readout(edges, tr.get("sigma_ns", 3.0))
    report["raw"] = dict(elapsed_s=raw.elapsed_s, **raw.diagnostics)
    report["readout"] = dict(sigma_ns=smooth.sigma_ns, elapsed_s=smooth.elapsed_s, **smooth.diagnostics)
    np.savez_compressed(output / "profiles.npz", edges_ns=edges,
                        raw_components=raw.components, readout_components=smooth.components,
                        sigma_ns=smooth.sigma_ns)
    if args.plots:
        save_figures(result, raw=raw, smooth=smooth, output=output)


def main(argv: Sequence[str] | None = None) -> int:
    """Solve a point Green function and write the selected outputs.

    Returns
    -------
    int
        Zero on success. Invalid command-line arguments cause an argparse exit.

    Example
    -------
    >>> _parser().parse_args(["--config", "point.toml", "--charge-only"]).charge_only
    True
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    start = perf_counter()

    # 1. Set up the point source, water and solver.
    config, medium, settings = configure(args.config, args.preset)
    # 2. Evaluate the selected frequencies.
    result, runs = _solve(args, config, medium=medium, settings=settings)
    # 3. Save the spectrum and optional time readout.
    report = _report(config, medium, settings, result=result, runs=runs)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    result.save(output / "spectrum.npz")
    if not args.charge_only:
        _write_readout(args, config, result=result, output=output, report=report)
    report["peak_process_rss_mib"] = peak_rss_mib()
    report["peak_rss_note"] = "Whole-process high-water mark, not incremental kernel memory"
    report["elapsed_before_report_write_s"] = perf_counter() - start
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    logging.info("charge [m^-2]: %s", result.charge_per_m2)
    logging.info("report: %s", output / "report.json")
    return 0
