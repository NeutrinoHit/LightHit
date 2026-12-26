r"""What ``KernelConfig.track_step_m`` is worth: a straight track cut into elements of falling length.

The track is ``LENGTH_M`` long, has :math:`\beta = 1` and is parallel to a string of
Baikal OMs at each of ``DISTANCES_M`` from it. The shower route computes it with
elements of ``STEPS_M``; the finest is the reference. For every step the script prints
the time of the second run, the number of elements and, for orders 0, 1 and
:math:`\ge 2`, the largest relative change of the charge over the OMs of at least
``COUNTED`` of the largest charge of that order, and for the sum of the orders the
largest change of the charge of an OM in units of its Poisson error.

    LIGHTHIT_DATA=TABLES PYTHONPATH=src python scripts/track_step.py [DISTANCE_M ...]

The tables of the shower route are needed. The distances do not depend on each
other and can run at the same time.
"""
from __future__ import annotations

import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from harness.inputs import route_kernel  # noqa: E402

import lighthit as lh  # noqa: E402
from lighthit.shower import ShowerConfig, ShowerTransport  # noqa: E402

#: Length of the track, m: one gap between the OMs of a string and a half.
LENGTH_M = 20.0
#: Distances of the track from the nearest string, m.
DISTANCES_M = (2.0, 10.0, 30.0)
#: Longest elements, m; the last is the reference.
STEPS_M = (1.0, 0.5, 0.25, 0.125, 0.0625)
#: OMs that count in the relative change: this fraction of the largest charge of the order.
COUNTED = 1e-3


def main() -> None:
    base = route_kernel()
    settings = ShowerConfig()
    settings = replace(settings, prompt=replace(settings.prompt, element_method="grouped"))
    route = ShowerTransport(base, config=settings)
    centres = base.detector.positions_m
    string = centres[np.argmin(np.hypot(*(centres[:, :2] - centres[:, :2].mean(axis=0)).T))]
    middle_m = np.median(centres[:, 2])
    outward = string[:2] - centres[:, :2].mean(axis=0)
    outward = outward / np.hypot(*outward) if np.hypot(*outward) > 0 else np.array([1.0, 0.0])
    print(f"{'distance, m':>11} {'step, m':>8} {'elements':>8} {'s':>6} {'order 0':>9} {'order 1':>9} "
          f"{'order>=2':>9} {'/noise':>9}", flush=True)
    for distance_m in map(float, sys.argv[1:] or DISTANCES_M):
        start_m = np.array([*(string[:2] + distance_m * outward), middle_m - LENGTH_M / 2])
        track = lh.CherenkovTrack(start_m, [0.0, 0.0, 1.0], LENGTH_M)
        rows = []
        for step_m in STEPS_M:
            steps = replace(track.to_elements(step_m=step_m), cone_model="spectral")
            route(steps)
            began = time.perf_counter()
            charge = np.asarray(route(steps).charge_components_pe)
            rows.append((step_m, len(steps), time.perf_counter() - began, charge))
        reference = rows[-1][-1]
        counted = np.abs(reference) >= COUNTED * np.abs(reference).max(axis=0)
        for step_m, elements, seconds, charge in rows:
            change = [np.max(np.abs(charge / reference - 1)[counted[:, k], k]) for k in range(3)]
            total = reference.sum(axis=1)
            noise = np.max(np.abs(charge.sum(axis=1) - total) / np.sqrt(np.maximum(total, base.config.threshold_pe)))
            print(f"{distance_m:11g} {step_m:8g} {elements:8d} {seconds:6.2f} {change[0]:9.1e} {change[1]:9.1e} "
                  f"{change[2]:9.1e} {noise:9.1e}", flush=True)


if __name__ == "__main__":
    main()
