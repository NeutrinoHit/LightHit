r"""What the settings of the shower and muon routes are worth: each one halved and doubled on stored events.

Every row of ``SCANS`` is one setting: a module constant (``module:NAME``) or a
field of a settings class (``module:Class.field``), and the values to try. For
each value a process of its own puts the value in place, runs the route once on
the first event to load the code and the tables, then on every event of the row,
and compares the response with that of the defaults:

``charge``
    :math:`\max_d |\Delta Q_d| / \sqrt{Q_d}`: the largest change of the charge
    of an OM in units of its Poisson error, over the OMs with at least the
    threshold in either run;
``bins``
    the same for the time bins of these OMs, a bin counted as at least 0.1 pe;
``lost``
    OMs that reach the threshold in one of the two runs only;
``time``
    the time of all the events over that of the defaults.

A setting may stay where it is when finer values change nothing that matters
(``charge`` and ``bins`` below 0.1, no OM lost) and coarser ones save no time or
change more. The setting of speed only shows zeros and its times.

    LIGHTHIT_DATA=TABLES PYTHONPATH=src python scripts/settings_scan.py --shower EVENT.npz ... --muon EVENT.npz ...
        --event EVENT.npz ... [--only TEXT] [--workers 4] [--threads 8] [--output FOLDER]

``EVENT.npz`` holds ``tracks`` and ``particles`` of lighthit-g4. ``--muon`` takes
events of one muon, ``--event`` those whose first particle is a muon and the
rest a shower.
"""
from __future__ import annotations

import argparse
import importlib
import inspect
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import is_dataclass, replace
from pathlib import Path

import numpy as np

#: name: (route, target, values); the default stands in the package.
SCANS = {
    "order-1 budget of the spectrum": ("shower", "lighthit.receiver_prompt:COMMON_RELATIVE_TOLERANCE", (0.001, 0.004)),
    "order-1 share of the charge": ("shower", "lighthit.receiver_prompt:COMMON_CHARGE_BUDGET", (0.0005, 0.002)),
    "order-1 budget of a band": ("shower", "lighthit.receiver_first_spectral:BAND_RELATIVE_TOLERANCE", (0.0015, 0.006)),
    "delay of a prompt step": ("shower", "lighthit.shower.api:ShowerConfig.prompt_delay_ns", (5.0, 10.0, 40.0)),
    "delay cell": ("shower", "lighthit.shower.api:ShowerConfig.delayed_cell_ns", (5.0, 10.0, 40.0)),
    "midpoint of a chord": ("shower", "lighthit.axial_slices:MIDPOINT_CHORD_FRACTION", (0.02, 0.05, 0.2)),
    "gain that keeps the cells": ("shower", "lighthit.emission_cells:EmissionCells.min_reduction", (1.0, 4.0, 1e9)),
    "gain that keeps ring cells": ("shower", "lighthit.ring_cells:RingCells.min_reduction", (1.0, 2.0, 1e9)),
    "elements per thread": ("shower", "lighthit.shower.ge2:ELEMENTS_PER_THREAD", (5000, 80000)),
    "dense keys": ("shower", "lighthit.axial_slices:DENSE_KEYS_PER_LINK", (2, 32)),
    "preview cell": ("muon", "lighthit.muon.preview:CELL_M", (2.0, 8.0)),
    "preview direction step": ("muon", "lighthit.muon.preview:DIRECTION_STEP", (0.25, 0.75)),
    "preview uncertain OM": ("muon", "lighthit.muon.preview:UNCERTAIN_FRACTION", (0.125, 0.5)),
    "preview spread multiple": ("muon", "lighthit.muon.preview:SPREAD_MULTIPLE", (0, 2, 8)),
    "preview reach": ("muon", "lighthit.muon.preview:REACH_FRACTION", (1 / 16, 1 / 4, 1 / 2)),
    "screen margin": ("muon", "lighthit.muon.api:PREVIEW_SCATTER_MARGIN", (1.0, 1.5, 4.0)),
    "screen feedback": ("muon", "lighthit.muon.adaptive_screen:AdaptiveScreenConfig.feedback_safety", (1.0, 3.0)),
    "screen sentinels": ("muon", "lighthit.muon.adaptive_screen:AdaptiveScreenConfig.sentinel_fraction", (1 / 256, 1 / 16)),
    "screen rounds": ("muon", "lighthit.muon.adaptive_screen:AdaptiveScreenConfig.max_rounds", (2, 6)),
    "screen largest margin": ("muon", "lighthit.muon.adaptive_screen:AdaptiveScreenConfig.maximum_margin", (32.0, 512.0)),
    "screen blind OM": ("muon", "lighthit.muon.adaptive_screen:BLIND_FRACTION", (1e-5, 1e-11)),
    "order-1 omission": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.first_skip_epsilon", (0.0, 3e-4, 3e-3)),
    "order-1 seed": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.first_skip_seed_fraction", (0.2, 0.8)),
    "order-1 radius": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.prompt_radius_m", (100.0, 200.0, 800.0)),
    "order-1 axial piece": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.first_axial_m", (50.0, 200.0)),
    "order >=2 batch": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.ge2_batch_points", (500, 8000)),
    "order >=2 omission": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.ge2_skip_epsilon", (0.0, 3e-4, 3e-3)),
    "order >=2 omission safety": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.ge2_skip_safety", (1.0, 6.0)),
    "order >=2 near factor": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.ge2_skip_near_factor", (1.0, 2.0, 6.0)),
    "order >=2 axial cell": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.ge2_z_step_m", (0.125, 0.5)),
    "order >=2 time cell": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.ge2_tau_step_ns", (0.25, 1.0)),
    "order >=2 transverse cell": ("muon", "lighthit.muon.joint_muon:JointMuonConfig.ge2_transverse_step_m", (0.05, 0.2)),
    "centroid block": ("muon", "lighthit.muon.ge2_omission:CENTROID_PAIR_BLOCK", (32, 512)),
    "tail cell": ("muon", "lighthit.muon.ge2_beta_response:TAIL_CELL_M", (0.125, 0.5)),
    "tail harmonic": ("muon", "lighthit.muon.ge2_beta_response:TAIL_AZIMUTHAL_DEGREE", (2, 3)),
    "tail time step": ("muon", "lighthit.muon.ge2_beta_response:TAIL_TIME_STEP_NS", (0.01, 0.1, 0.5)),
    "tail window": ("muon", "lighthit.muon.ge2_beta_response:TAIL_RADIAL_TOLERANCE_PE", (1e-6, 1e-2)),
    "tail fused bands": ("muon", "lighthit.spectral_hybrid:FUSED_BANDS", (1, 4, 9)),
    "chord length": ("muon", "lighthit.muon.primary_polyline:PrimaryPolylineConfig.max_length_m", (60.0, 1000.0)),
    "chord position": ("muon", "lighthit.muon.primary_polyline:PrimaryPolylineConfig.position_tolerance_m", (0.0025, 0.04)),
    "chord time": ("muon", "lighthit.muon.primary_polyline:PrimaryPolylineConfig.time_tolerance_ns", (0.0025, 0.04)),
    "chord direction": ("muon", "lighthit.muon.primary_polyline:PrimaryPolylineConfig.direction_rms_tolerance_rad",
                        (0.0015, 0.006)),
    "chord beta": ("muon", "lighthit.muon.primary_polyline:PrimaryPolylineConfig.beta_tolerance", (5e-5, 8e-4)),
    "chord light": ("muon", "lighthit.muon.primary_polyline:PrimaryPolylineConfig.yield_relative_tolerance", (2.5e-4, 4e-3)),
    "residual clock": ("muon", "lighthit.muon.first_time_beta:RESIDUAL_CLOCK_NS", (1e-4, 1e-5, 1e-6)),
    "soft family": ("muon", "lighthit.streamed:DEFAULT_SOFT_FAMILY_GEV", (0.03, 0.3)),
    "completion safety": ("event", "lighthit.event:CompletionSettings.safety", (1.0, 10.0)),
    "negative reconstruction": ("muon", "lighthit.muon.track_first_atlas:NEGATIVE_RECONSTRUCTION_RTOL",
                                tuple(n * 2.0 ** -52 for n in (1, 4, 16, 64))),
}

#: Constants that compiled loops hold: a process that changes one compiles for itself.
COMPILED = ("lighthit.muon.track_first_atlas:NEGATIVE_RECONSTRUCTION_RTOL",)


# ---------------------------------------------------------------------------
# One process: a value in place, the events through the route
# ---------------------------------------------------------------------------

def functions(module):
    """Functions and methods defined in the module."""
    for thing in list(vars(module).values()):
        if inspect.isfunction(thing) and thing.__module__ == module.__name__:
            yield thing
        elif inspect.isclass(thing) and thing.__module__ == module.__name__:
            yield from (m for m in vars(thing).values() if inspect.isfunction(m))


def put(target, value):
    """Set a module constant or the default of a field of a settings class; return the former value.

    A constant is replaced in every module that imported it and in every default that is the same
    object; an integer, which Python shares, only where the argument is named like the constant.
    """
    module_name, name = target.split(":")
    module = importlib.import_module(module_name)
    if "." not in name:
        former = getattr(module, name)
        package = [m for n, m in list(sys.modules.items()) if n.startswith("lighthit")]
        for user in package:
            if getattr(user, name, None) is former:
                setattr(user, name, value)
        for thing in (f for user in package for f in functions(user)):
            arguments = inspect.signature(thing).parameters
            defaults = {k: p.default for k, p in arguments.items() if p.default is not inspect.Parameter.empty}
            changed = {k: value if d is former and (isinstance(d, float) or name.lower().endswith(k)) else d for k, d in defaults.items()}
            if thing.__defaults__:
                positional = [k for k in defaults if k not in (thing.__kwdefaults__ or {})]
                thing.__defaults__ = tuple(changed[k] for k in positional)
            if thing.__kwdefaults__:
                thing.__kwdefaults__ = {k: changed[k] for k in thing.__kwdefaults__}
        if name == "DIRECTION_STEP":
            module.SHORTEST_AXIS = np.sqrt(1 - 1.5 * value ** 2)     # its own formula
        return former
    owner, field = name.split(".")
    settings = getattr(module, owner)
    assert is_dataclass(settings)
    parameters = [p for p in inspect.signature(settings.__init__).parameters.values()
                  if p.default is not inspect.Parameter.empty]
    names = [p.name for p in parameters]
    defaults = list(settings.__init__.__defaults__)
    former = defaults[names.index(field)]
    defaults[names.index(field)] = value
    settings.__init__.__defaults__ = tuple(defaults)
    return former


def run_job(route, target, value, events, output):
    """Charges and bins of the events with the value in place."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
    from harness.inputs import route_kernel

    import lighthit as lh
    import lighthit.muon.api
    from lighthit.event import CompletionSettings, EventTransport, SourceComponent
    import lighthit.muon.first_time_beta
    import lighthit.muon.ge2_beta_response
    import lighthit.muon.track_first_atlas
    import lighthit.shower.api  # noqa: F401
    from lighthit.shower import ShowerTransport
    from lighthit.sources import G4Shower
    from lighthit.streamed import particle_ancestry
    result = {}
    if target:
        former = put(target, type_of(value)(value))
        result["former"] = np.array(str(former))
    kernel = route_kernel()
    transport = {"muon": lh.MuonTransport, "shower": ShowerTransport,
                 "event": lambda k: EventTransport(k, safety=CompletionSettings().safety)}[route](kernel)
    for number, path in enumerate(events):
        with np.load(path, allow_pickle=True) as stored:
            rows = stored["tracks"]
            particles = stored["particles"] if route != "shower" else None
        steps = replace(G4Shower.from_rows(rows).elements, cone_model="spectral")
        if route != "shower":
            ancestry = particle_ancestry(particles, steps.uid, 1)
            known = ancestry["element_family"] >= 0
            rest = steps.subset(~known) if route == "event" else None
            steps, ancestry = steps.subset(known), dict(ancestry, element_family=ancestry["element_family"][known])
        if route == "event":
            def call():
                return transport([SourceComponent("muon", steps, ancestry, 1), SourceComponent("shower", replace(rest))])
        elif route == "muon":

            def call():
                return transport(steps, ancestry, primary_uid=1)
        else:
            def call():
                return transport(replace(steps))
        if number == 0:
            call()                                 # compiled code and tables are loaded
        began = time.perf_counter()
        response = call()
        result[f"seconds{number}"] = time.perf_counter() - began
        result[f"charge{number}"] = np.asarray(response.charge_components_pe)
        result[f"bins{number}"] = np.asarray(response.components_pe)
        result["threshold"] = kernel.config.threshold_pe
    np.savez(output, **result)


def type_of(text):
    """int for a text without a point or exponent."""
    return float if any(c in text for c in ".en") else int


# ---------------------------------------------------------------------------
# All processes and the table
# ---------------------------------------------------------------------------

def compared(changed, default, events):
    """(charge, bins, lost, time) of the module docstring, the worst over the events."""
    charge = bins = lost = 0.0
    threshold = float(default["threshold"])
    times = [0.0, 0.0]
    for k in range(events):
        q, q0 = changed[f"charge{k}"].sum(axis=1), default[f"charge{k}"].sum(axis=1)
        b, b0 = changed[f"bins{k}"].sum(axis=2), default[f"bins{k}"].sum(axis=2)
        seen = np.maximum(q, q0) >= threshold
        charge = max(charge, np.max(np.abs(q - q0)[seen] / np.sqrt(np.maximum(q0, threshold)[seen]), initial=0.0))
        bins = max(bins, np.max(np.abs(b - b0)[seen] / np.sqrt(np.maximum(b0[seen], 0.1)), initial=0.0))
        lost += np.count_nonzero((q >= threshold) != (q0 >= threshold))
        times[0] += float(changed[f"seconds{k}"])
        times[1] += float(default[f"seconds{k}"])
    return charge, bins, int(lost), times[0] / times[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shower", type=Path, nargs="+", default=[])
    parser.add_argument("--muon", type=Path, nargs="+", default=[])
    parser.add_argument("--event", type=Path, nargs="+", default=[])
    parser.add_argument("--only", default="", help="settings whose name or target holds this text")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--output", type=Path, help="folder of the responses (default: temporary)")
    parser.add_argument("--job", nargs=4, metavar=("ROUTE", "TARGET", "VALUE", "FILE"), help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    events = {"shower": arguments.shower, "muon": arguments.muon, "event": arguments.event}
    if arguments.job:
        route, target, value, file = arguments.job
        run_job(route, target, value, events[route], file)
        return
    folder = arguments.output or Path(tempfile.mkdtemp(prefix="settings-scan-"))
    folder.mkdir(parents=True, exist_ok=True)
    rows = [(name, *scan) for name, scan in SCANS.items()
            if events[scan[0]] and (arguments.only in name or arguments.only in scan[1])]
    environment = dict(os.environ, NUMBA_NUM_THREADS=str(arguments.threads), OMP_NUM_THREADS=str(arguments.threads),
                       OPENBLAS_NUM_THREADS=str(arguments.threads))

    def one(job):
        route, target, value = job
        file = folder / f"{route}-{target.replace(':', '-').replace('/', '-') or 'default'}-{value}.npz"
        if not file.exists():
            own = environment
            if target in COMPILED:
                own = dict(environment, NUMBA_CACHE_DIR=tempfile.mkdtemp(prefix="settings-scan-numba-"))
            done = subprocess.run([sys.executable, __file__, f"--{route}", *map(str, events[route]),
                                   "--job", route, target, str(value), str(file)],
                                  env=own, capture_output=True, text=True)
            if done.returncode:
                return done.stderr.strip().splitlines()[-1]
        return np.load(file)

    routes = [r for r in events if any(row[1] == r for row in rows)]
    # the defaults run among the others, under the same load of the machine
    jobs: list[tuple] = [(route, "", "0") for route in routes]
    jobs += [(route, target, value) for _, route, target, values in rows for value in values]
    with ThreadPoolExecutor(arguments.workers) as pool:
        results = dict(zip(jobs, pool.map(one, jobs)))
    default = {route: results[route, "", "0"] for route in routes}
    print(f"{'setting':32} {'default':>10} {'value':>10} {'charge':>9} {'bins':>9} {'lost':>5} {'time':>6}")
    for name, route, target, values in rows:
        for value in values:
            result = results[route, target, value]
            if isinstance(result, str):
                print(f"{name:32} {'':>10} {value:10.3g} refused: {result}")
                continue
            charge, bins, lost, times = compared(result, default[route], len(events[route]))
            former = float(str(result["former"]))
            print(f"{name:32} {former:10.3g} {value:10.3g} {charge:9.1e} {bins:9.1e} {lost:5d} {times:6.2f}")


if __name__ == "__main__":
    main()
