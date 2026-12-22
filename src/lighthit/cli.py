r"""Point Green function from a TOML description (the ``lighthit`` command).

Why
---
Compute the optical response per unit effective area without detector geometry.
The command reads medium, source, observation, solver and readout settings.
The preset replaces the TOML solver settings when specified.

Notation
--------
=========================  ==========================  ===========================
Symbol                     Code                        Unit
=========================  ==========================  ===========================
:math:`\omega`             ``omega_per_ns``            rad/ns
:math:`\mathbf{r}`         ``displacement_m``          m
:math:`r=|\mathbf{r}|`     ``displacement_m`` (norm)   m
:math:`t_f = r/c_g`        ``front_time_ns``           ns
:math:`\Phi(\omega)`       ``spectrum``                m⁻² per photon
:math:`\Delta t`           ``bin_width_ns``            ns
:math:`\sigma`             ``sigma_ns``                ns
=========================  ==========================  ===========================

Orders 0, 1 and ≥2 denote the number of collisions. :math:`c_g` is the group
velocity of light in the water. The spectrum follows the convention
:math:`\Phi(\omega)=\int\phi(t)\,e^{+i\omega t}\,dt` of :mod:`lighthit.green`,
so the arrival of the light front at :math:`t_f` appears as the phase
:math:`e^{i\omega t_f}`; the figures of the spectrum remove it,
:math:`\tilde\Phi(\omega)=\Phi(\omega)\,e^{-i\omega t_f}`.

Method
------
1. Load synthetic, explicit parameter or file-backed water and resolve the
   source as a directed pencil or an isotropic point flash.
2. Solve for frequency coefficients with :class:`PointGreenSolver`.
   With ``--charge-only``, evaluate only zero frequency, the all-time charge.
3. Write ``spectrum.npz`` and ``report.json``. A frequency scan also writes
   ``profiles.npz`` with unsmoothed and convolved time bins. ``--plots`` adds
   separate figures for each observation.

Approximations: order 0 is exact and order 1 uses the full Henyey-Greenstein
phase function; order ≥2 uses its Legendre coefficients up to the degree
:math:`L` of the solver settings and the exact free angular tail beyond it.

See :mod:`lighthit.green` for the solver and the section on the point Green
function in ``docs/``.
"""
import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields
import json
import logging
from pathlib import Path
import platform
import sys
from time import perf_counter
import tomllib
from typing import Any

import numpy as np
import scipy

from . import __version__
from .medium import Medium, synthetic_medium
from .green import GreenResult, PointGreenSolver, SolverSettings
from .phase_functions import phase_function_from_record
from .readout import TimeProfile
from .providers import load_bgvd_water

#: Default observation: 20 m from the source at 60 degrees to +z,
#: :math:`\mathbf{r} = 20\,(\sin 60^\circ, 0, \cos 60^\circ)` m, written as
#: :math:`(10\sqrt3, 0, 10)` m. :math:`|\mathbf{r}|^2 = 300 + 100 = 400` m².
DEFAULT_DISPLACEMENT_M = (10 * np.sqrt(3), 0.0, 10.0)

def _known_fields(cls, section: dict[str, Any]) -> dict[str, Any]:
    """Entries of a TOML section that are fields of the dataclass ``cls``; others are ignored."""
    names = {field.name for field in fields(cls)}
    return {name: value for name, value in section.items() if name in names}


#: Bytes per MiB.
_BYTES_PER_MIB = 1024**2

#: Kibibytes per MiB.
_KIB_PER_MIB = 1024


@dataclass(frozen=True)
class FrequencyGrid:
    r"""Uniform grid of angular frequencies, :math:`\omega_j = j\,\omega_\mathrm{max}/(N-1)`.

    The step is :math:`\Delta\omega=\omega_\mathrm{max}/(N-1)`. The time
    profile repeats with the period :math:`2\pi/\Delta\omega`, which has to
    exceed the readout window; the largest frequency resolves features of
    :math:`\pi/\omega_\mathrm{max}` in time.

    Attributes
    ----------
    max_per_ns : float
        :math:`\omega_\mathrm{max}`, rad/ns. The default 1.2 resolves
        :math:`\pi/1.2\approx2.6` ns, comparable to the default 2 ns bin and
        3 ns smoothing of :class:`ReadoutWindow`. It is a choice of this
        command, not a measured convergence limit.
    nodes : int
        :math:`N`, number of frequencies including 0 and :math:`\omega_\mathrm{max}`.
        The default 241 gives :math:`\Delta\omega = 1.2/240 = 0.005` rad/ns, a
        period :math:`2\pi/0.005\approx1257` ns, longer than the default
        window of 680 ns.

    Example
    -------
    >>> omega = FrequencyGrid(max_per_ns=1.2, nodes=241).omega_per_ns()
    >>> float(omega[1] - omega[0]), float(omega[-1])
    (0.005, 1.2)
    """

    max_per_ns: float = 1.2
    nodes: int = 241

    def omega_per_ns(self) -> np.ndarray:
        """The frequencies, rad/ns, shape ``(nodes,)``."""
        return np.linspace(0, self.max_per_ns, self.nodes)


@dataclass(frozen=True)
class ReadoutWindow:
    r"""Time bins and Gaussian smoothing of the readout, relative to the light front.

    The bin edges run from :math:`t_f^\mathrm{min}+t_\mathrm{start}` to
    :math:`t_f^\mathrm{min}+t_\mathrm{stop}` in steps of :math:`\Delta t`,
    where :math:`t_f^\mathrm{min}` is the earliest front over the observations.

    Attributes
    ----------
    bin_width_ns : float
        :math:`\Delta t`, ns, positive. Default 2 ns.
    start_relative_front_ns : float
        :math:`t_\mathrm{start}`, ns. Default -30 ns: leaves room before the
        front for the smoothing, :math:`10\sigma` at the default 3 ns.
    stop_relative_front_ns : float
        :math:`t_\mathrm{stop}`, ns. Default 650 ns. The window length
        680 ns stays below the period of :class:`FrequencyGrid`; the value is
        a choice of this command, not a measured limit.
    sigma_ns : float
        Gaussian time resolution :math:`\sigma`, ns. Default 3 ns.

    Example
    -------
    >>> window = ReadoutWindow(start_relative_front_ns=-4, stop_relative_front_ns=4)
    >>> window.edges_ns(front_time_ns=10.0).tolist()
    [6.0, 8.0, 10.0, 12.0, 14.0]
    """

    bin_width_ns: float = 2.0
    start_relative_front_ns: float = -30
    stop_relative_front_ns: float = 650
    sigma_ns: float = 3.0

    def __post_init__(self) -> None:
        if not np.isfinite(self.bin_width_ns) or self.bin_width_ns <= 0:
            raise ValueError("readout.bin_width_ns must be positive")

    def edges_ns(self, front_time_ns: float) -> np.ndarray:
        """Bin edges in the time of the source, ns, shape ``(B + 1,)``."""
        # Half a bin past the stop, so that arange includes the stop edge.
        return np.arange(front_time_ns + self.start_relative_front_ns,
                         front_time_ns + self.stop_relative_front_ns + self.bin_width_ns * 0.5,
                         self.bin_width_ns)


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
        # ru_maxrss is in bytes on macOS and in KiB on Linux (getrusage(2)).
        return value / (_BYTES_PER_MIB if sys.platform == "darwin" else _KIB_PER_MIB)
    except (ImportError, AttributeError):
        return None


@dataclass(frozen=True)
class PointConfiguration:
    """The original input alongside the water and solver settings it selects.

    Unpacks as ``input, medium, settings``.

    Attributes
    ----------
    input : dict
        The TOML mapping as read.
    medium : Medium
        Resolved water.
    settings : SolverSettings
        Resolved solver settings.
    """

    input: dict[str, Any]
    medium: Medium
    settings: SolverSettings

    def __iter__(self):
        return iter((self.input, self.medium, self.settings))


@dataclass(frozen=True)
class SolveRuns:
    """Result of the last solve and the timings of every repeated solve.

    Attributes
    ----------
    result : GreenResult
        Result of the last of the repeated solves.
    timings_s : list of dict
        ``GreenResult.timings_s`` of each solve, s.
    """

    result: GreenResult
    timings_s: list[dict[str, float]]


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
    medium = _medium_from_config(config.get("medium", {}))
    settings = SolverSettings(**config.get("solver", {}))
    if preset is not None:
        settings = {"quick": SolverSettings.quick, "balanced": SolverSettings,
                    "refined": SolverSettings.refined}[preset]()
    return PointConfiguration(config, medium, settings)


def _medium_from_config(water: dict[str, Any]) -> Medium:
    """Water of the ``[medium]`` section: synthetic, explicit parameters or the bgvd water file.

    A table ``[medium.phase_function]`` with ``kind`` and the parameters of the
    function stands in place of ``g`` (:func:`lighthit.phase_functions.phase_function_from_record`).

    Example
    -------
    >>> _medium_from_config({"kind": "parameters", "absorption_per_m": 0.02, "scattering_per_m": 0.03,
    ...                      "group_index": 1.37, "phase_function": {"kind": "rayleigh"}}).phase_function
    Rayleigh(depolarization=0.039)
    """
    water = dict(water)
    if "phase_function" in water:
        water["phase_function"] = phase_function_from_record(water["phase_function"])
    kind = water.get("kind", "synthetic")
    if kind == "synthetic":
        return synthetic_medium()
    if kind == "parameters":
        return Medium(**{name: value for name, value in water.items() if name != "kind"})
    if kind == "bgvd_water":
        band = {name: water[name] for name in ("wavelength_nm", "g", "phase_function") if name in water}
        return load_bgvd_water(water.get("path"), **band)
    raise ValueError(f"Unknown medium kind: {kind}")


def save_figures(result: GreenResult, raw: TimeProfile, smooth: TimeProfile, output: Path) -> None:
    r"""Draw the spectrum and both time readouts of each observation.

    For observation :math:`d` three files are written: the unsmoothed time
    profile (``raw-d.png``), the smoothed one (``readout-d.png``) and the
    spectrum with the light-front phase removed,
    :math:`\tilde\Phi(\omega)=\Phi(\omega)\,e^{-i\omega t_f}`, :math:`t_f=r/c_g`
    (``spectrum-d.png``).

    Parameters
    ----------
    result : GreenResult
        Solved point Green function, one column of the spectrum per observation.
    raw : TimeProfile
        Unsmoothed time bins of ``result``.
    smooth : TimeProfile
        Time bins of ``result`` convolved with the Gaussian resolution.
    output : Path
        Output directory; the figures go to ``output / "figures"``.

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
    for point in range(len(result.radii_m)):
        for profile, name in ((raw, "raw"), (smooth, "readout")):
            figure = _time_profile_figure(profile, result.front_time_ns[point], point)
            figure.savefig(directory / f"{name}-{point}.png", dpi=150)
            plt.close(figure)
        figure = _spectrum_figure(result, point)
        figure.savefig(directory / f"spectrum-{point}.png", dpi=150)
        plt.close(figure)


def _time_profile_figure(profile: TimeProfile, front_time_ns: float, point: int):
    """Rate per bin of the three orders and their total, with the light front marked."""
    import matplotlib.pyplot as plt
    figure, ax = plt.subplots(figsize=(8, 4.8))
    bin_widths_ns = np.diff(profile.edges_ns)
    for order, label in enumerate(("0 scattering", "1 scattering", ">=2 scattering")):
        ax.plot(profile.centers_ns, profile.components[point, :, order] / bin_widths_ns, label=label)
    ax.plot(profile.centers_ns, profile.rate_per_m2_ns[point], label="total", linewidth=2)
    ax.axvline(front_time_ns, linestyle=":", label="r / c_g")
    ax.set(xlabel="Time since emission origin [ns]", ylabel="Response [m^-2 ns^-1]",
           title=f"Point {point}, sigma = {profile.sigma_ns:g} ns")
    ax.legend()
    figure.tight_layout()
    return figure


def _spectrum_figure(result: GreenResult, point: int):
    r"""Real and imaginary part of :math:`\tilde\Phi=\Phi\,e^{-i\omega t_f}` of one observation."""
    import matplotlib.pyplot as plt
    figure, ax = plt.subplots(figsize=(8, 4.8))
    # Phi(omega) = int phi(t) exp(+i omega t) dt, so the front at t_f is the phase exp(+i omega t_f).
    spectrum = (result.spectrum[:, point]
                * np.exp(-1j * result.omega_per_ns * result.front_time_ns[point]))
    ax.plot(result.omega_per_ns, spectrum.real, label="Re")
    ax.plot(result.omega_per_ns, spectrum.imag, label="Im")
    ax.set(xlabel="omega [rad/ns]", ylabel="Spectrum [m^-2]",
           title="Spectrum with light-front phase removed")
    ax.legend()
    figure.tight_layout()
    return figure


def _parser() -> argparse.ArgumentParser:
    """Command-line arguments of the ``lighthit`` command."""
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


def _solve(args: argparse.Namespace, config: dict[str, Any], medium: Medium,
           settings: SolverSettings) -> SolveRuns:
    """Solve the point Green function ``args.repeat`` times for the configured source.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments: ``charge_only``, ``angular_backend``,
        ``single_backend`` and ``repeat``.
    config : dict
        TOML mapping; sections ``source`` (``kind``, ``direction``,
        ``photons``, ``time_ns`` in ns), ``detector`` (``displacement_m``, m)
        and ``frequency`` (see :class:`FrequencyGrid`).
    medium : Medium
        Water.
    settings : SolverSettings
        Numerical settings of the solver.

    Returns
    -------
    SolveRuns
        The last result and the timing of each solve.
    """
    source = config.get("source", {})
    mode = source.get("kind", "directed")
    if mode not in ("directed", "isotropic"):
        raise ValueError("source.kind must be directed or isotropic")
    direction = source.get("direction", [0, 0, 1]) if mode == "directed" else None
    displacement_m = config.get("detector", {}).get("displacement_m", list(DEFAULT_DISPLACEMENT_M))
    # The all-time charge is the spectrum at omega = 0.
    omega_per_ns = (np.array([0.0]) if args.charge_only
                    else FrequencyGrid(**_known_fields(FrequencyGrid, config.get("frequency", {}))).omega_per_ns())
    solver = PointGreenSolver(medium, settings, angular_backend=args.angular_backend,
                              single_backend=args.single_backend)
    timings_s = []
    for index in range(args.repeat):
        result = solver.solve(omega_per_ns, displacement_m, direction=direction,
                              photons=source.get("photons", 1),
                              emission_time_ns=source.get("time_ns", 0))
        timings_s.append(result.timings_s)
        logging.info("solve %d: %.6f s", index + 1, result.timings_s["total"])
    return SolveRuns(result=result, timings_s=timings_s)


def _report(config: dict[str, Any], medium: Medium, settings: SolverSettings,
            result: GreenResult, runs: list[dict[str, float]]) -> dict[str, Any]:
    """The ``report.json`` content of a solve.

    Keys: ``version``, ``medium``, ``settings``, ``angular_backend``,
    ``single_backend``, ``source``, ``displacement_m`` (m), ``charge_per_m2``
    (m⁻² per photon, per observation), ``charge_components_per_m2`` (orders 0,
    1, ≥2), ``front_time_ns`` (ns), ``solve_runs`` and ``median_solve_s`` (s),
    ``first_quadrature_error``, ``environment``, ``approximation``, ``units``.
    """
    return dict(version=__version__, medium=medium.record(), settings=asdict(settings),
                angular_backend=result.angular_backend,
                single_backend=result.single_backend,
                timing_note="Each run includes its real costs; first numba use may include JIT compilation/cache loading",
                source=config.get("source", {}), displacement_m=result.displacement_m.tolist(),
                charge_per_m2=result.charge_per_m2.tolist(),
                charge_components_per_m2=result.components[0].real.tolist(),
                front_time_ns=result.front_time_ns.tolist(),
                solve_runs=runs, median_solve_s=float(np.median([run['total'] for run in runs])),
                first_quadrature_error=result.first_quadrature_error,
                environment=dict(python=sys.version, numpy=np.__version__, scipy=scipy.__version__,
                                 platform=platform.platform(), machine=platform.machine(),
                                 processor=platform.processor()),
                approximation="Exact 0 and full-HG 1; all >=2 use HG coefficients through L and exact free angular tail",
                units="m^-2 per photon; detector efficiency=1; multiply by small effective area for expected counts",
                cache="none; the angular solve is shared by observations within a call",
                private_data_note="Results from a private medium must remain local")


def _write_readout(args: argparse.Namespace, config: dict[str, Any], result: GreenResult,
                   output: Path) -> dict[str, Any]:
    """Write ``profiles.npz`` (and the figures with ``--plots``); return the report entries.

    The readout starts at the earliest light front among the observations.

    Returns
    -------
    dict
        ``raw`` and ``readout`` entries of the report: elapsed time and
        diagnostics of the unsmoothed and the smoothed time bins.
    """
    window = ReadoutWindow(**_known_fields(ReadoutWindow, config.get("readout", {})))
    edges_ns = window.edges_ns(front_time_ns=float(np.min(result.front_time_ns)))
    raw = result.readout(edges_ns, sigma_ns=0)
    smooth = result.readout(edges_ns, sigma_ns=window.sigma_ns)
    np.savez_compressed(output / "profiles.npz", edges_ns=edges_ns,
                        raw_components=raw.components, readout_components=smooth.components,
                        sigma_ns=smooth.sigma_ns)
    if args.plots:
        save_figures(result, raw=raw, smooth=smooth, output=output)
    return dict(raw=dict(elapsed_s=raw.elapsed_s, **raw.diagnostics),
                readout=dict(sigma_ns=smooth.sigma_ns, elapsed_s=smooth.elapsed_s,
                             **smooth.diagnostics))


def _write_outputs(args: argparse.Namespace, point: PointConfiguration, solved: SolveRuns,
                   start_s: float) -> None:
    """Write ``spectrum.npz``, the time readout and ``report.json`` into ``args.output``.

    Parameters
    ----------
    args : argparse.Namespace
        Command-line arguments: ``output``, ``charge_only``, ``plots``.
    point : PointConfiguration
        Input, water and solver settings.
    solved : SolveRuns
        Result and timings of the solves.
    start_s : float
        ``perf_counter()`` at the start of the command, s.
    """
    result = solved.result
    report = _report(point.input, point.medium, point.settings,
                     result=result, runs=solved.timings_s)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    result.save(output / "spectrum.npz")
    if not args.charge_only:
        report.update(_write_readout(args, point.input, result=result, output=output))
    report["peak_process_rss_mib"] = peak_rss_mib()
    report["peak_rss_note"] = "Whole-process high-water mark, not incremental kernel memory"
    report["elapsed_before_report_write_s"] = perf_counter() - start_s
    (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    logging.info("charge [m^-2]: %s", result.charge_per_m2)
    logging.info("report: %s", output / "report.json")


def main(argv: Sequence[str] | None = None) -> int:
    """Solve a point Green function and write the selected outputs.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments; ``sys.argv[1:]`` when omitted.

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
    start_s = perf_counter()

    # 1. Set up the point source, water and solver.
    point = configure(args.config, args.preset)
    # 2. Evaluate the selected frequencies.
    solved = _solve(args, point.input, medium=point.medium, settings=point.settings)
    # 3. Save the spectrum and optional time readout.
    _write_outputs(args, point, solved, start_s)
    return 0
