r"""The cone that all bands share in order 1: its error against a cone per band, by the path of its average.

Order 1 of a shower and of the secondaries of a muon takes all wavelength
nodes on one Cherenkov cone, opened at the mean index of the light left after
``SHARED_CONE_PATH_M`` of water (:func:`lighthit.prompt_units.shared_cone_index`).
This script computes an event with a cone at the index of every node
(``fuse_bands=False``) and with the shared cone for several paths; path 0 is
the mean over the emitted light.

Columns, for the OMs with at least 0.1 pe of order 1 per band: ``sum`` the
summed order 1 over that per band minus 1; ``rms`` and ``max`` of the relative
error of an OM; ``pull`` the largest ``|dQ_1| / sqrt(Q)`` over all OMs, ``Q``
all orders, so 1 is the Poisson error of the OM; ``bin pull`` the same for the
time bins, with at least 0.1 pe in the denominator; ``s`` the time of the event.

    LIGHTHIT_DATA=TABLES PYTHONPATH=src python scripts/route_speed/shared_cone.py EVENT.npz [--near 10] [--paths 0 40]

``EVENT.npz`` holds the rows of lighthit-g4 as ``tracks`` and ``particles``;
``--near`` moves the event so that the OM nearest to the centre of its steps
lies at this distance from it, m, on its Cherenkov ray. On 8 threads the cone
per band takes 7 minutes for an electron of 1 TeV, the shared cone 1 minute.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import lighthit as lh
from lighthit import prompt_units

#: Phase index of the Cherenkov ray on which ``--near`` puts the OM.
RAY_INDEX = 1.34


def event_rows(path: Path, near_m: float | None, positions_m: np.ndarray) -> SimpleNamespace:
    """The event of the file, moved next to an OM if asked."""
    with np.load(path) as stored:
        event = SimpleNamespace(tracks=stored["tracks"].copy(), particles=stored["particles"].copy())
    if near_m is None:
        return event
    columns = ("x_m", "y_m", "z_m")
    places = np.stack([event.tracks[c] for c in columns], axis=1)
    centre = np.average(places, axis=0, weights=event.tracks["step_length_m"])
    target = positions_m[np.argmin(np.linalg.norm(positions_m - centre, axis=1))]
    axis = np.array([event.particles[c][0] for c in ("dx", "dy", "dz")], float)
    side = np.cross(axis, [0.0, 0.0, 1.0])
    side /= np.linalg.norm(side)
    ray = axis / RAY_INDEX + side * np.sqrt(1 - 1 / RAY_INDEX ** 2)
    for column, value in zip(columns, target - near_m * ray - centre):
        event.tracks[column] += value
        event.particles[column] += value
    return event


def set_fusion(detector: lh.Detector, fuse: bool) -> None:
    """One cone for all bands, or a cone per band, in both routes of the detector."""
    routes = detector.transport()
    shower, muon = routes.shower_route(), routes.muon_route()
    shower.config = replace(shower.config, prompt=replace(shower.config.prompt, fuse_bands=fuse))
    muon.config = replace(muon.config, first_fuse_bands=fuse)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("event", type=Path)
    parser.add_argument("--near", type=float, metavar="M")
    parser.add_argument("--paths", type=float, nargs="+", default=[0.0, 20.0, 40.0], metavar="M")
    arguments = parser.parse_args()
    detector = lh.Detector.open()
    event = event_rows(arguments.event, arguments.near, np.asarray(detector.model.detector.positions_m))

    def run():
        start = time.perf_counter()
        response = detector.response(event)
        return np.asarray(response.charge_components_pe), np.asarray(response.components_pe), time.perf_counter() - start

    set_fusion(detector, True)
    run()                                          # compilation
    set_fusion(detector, False)
    charge, bins, seconds = run()
    lit = charge[:, 1] > 0.1
    print(f"{arguments.event.stem}, near {arguments.near}: order 1 {charge[:, 1].sum():.4g} pe, "
          f"{lit.sum()} OMs above 0.1 pe; a cone per band {seconds:.0f} s")
    print(f"{'path, m':>8} {'sum':>8} {'rms':>7} {'max':>7} {'pull':>8} {'bin pull':>8} {'s':>6}")
    set_fusion(detector, True)
    om_error = np.sqrt(np.maximum(charge.sum(axis=1), 0.1))
    bin_error = np.sqrt(np.maximum(bins.sum(axis=2), 0.1))
    for path_m in arguments.paths:
        prompt_units.SHARED_CONE_PATH_M = path_m
        q, b, seconds = run()
        relative = q[lit, 1] / charge[lit, 1] - 1
        pull = np.abs((q[:, 1] - charge[:, 1]) / om_error).max()
        bin_pull = np.abs((b[..., 1] - bins[..., 1]) / bin_error).max()
        print(f"{path_m:8g} {100 * (q[:, 1].sum() / charge[:, 1].sum() - 1):+7.3f}% "
              f"{100 * np.sqrt(np.mean(relative ** 2)):6.2f}% {100 * np.abs(relative).max():6.2f}% "
              f"{pull:8.4f} {bin_pull:8.4f} {seconds:6.0f}", flush=True)


if __name__ == "__main__":
    main()
