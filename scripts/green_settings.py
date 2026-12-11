"""Accuracy and time of the presets of the point solver (lighthit.green.SolverSettings).

Order >= 2 against a converged reference (L = 160, J = 640, k_max = 20 /m,
panels of 0.015 /m with 12 nodes), in the synthetic medium, at frequencies
0, 0.1 and 0.3 rad/ns, for a photon directed along +z and for an isotropic
flash, at 7 detectors from 9.5 to 30 m and 18 to 180 degrees from +z.

Three tables:

1. accuracy of the reference: the reference against a finer one
   (L = 192, J = 768, k_max = 24 /m, panels of 0.0125 /m with 12 nodes);
2. the presets ``quick``, the defaults and ``refined``;
3. the defaults with one setting changed at a time (L, J, the k grid), to
   tell which setting limits the defaults at each detector.

Per detector and setting the script prints the signed relative difference
of the charge, (G(0) - G_ref(0)) / G_ref(0), and the largest |G - G_ref| /
|G_ref| over the three frequencies. An entry below three times the accuracy
of the reference at that detector is marked with ``*``: it only says that
the setting is at least as good as the reference. Each detector is solved
alone to keep the memory of the finer reference below 1 GB.

Usage::

    PYTHONPATH=src python scripts/green_settings.py
"""
from __future__ import annotations

import time
import warnings
from dataclasses import replace

import numpy as np

import lighthit as lh

#: Detectors, m: angles 18, 45, 55, 90, 135, 171 and 180 degrees from +z.
DETECTORS_M = np.array([[3.0, 0.0, 9.0], [10.0, 0.0, 10.0], [8.0, 3.0, 6.0], [20.0, 0.0, 0.0],
                        [10.0, 0.0, -10.0], [0.0, 5.0, -30.0], [0.0, 0.0, -10.0]])
OMEGA_PER_NS = np.array([0.0, 0.1, 0.3])
REFERENCE = lh.SolverSettings(scattering_degree=160, spatial_degree=640, k_max_per_m=20.0,
                              k_panel_per_m=0.015, k_order=12)
FINER = lh.SolverSettings(scattering_degree=192, spatial_degree=768, k_max_per_m=24.0,
                          k_panel_per_m=0.0125, k_order=12)
PRESETS = {"quick": lh.SolverSettings.quick(), "default": lh.SolverSettings(),
           "refined": lh.SolverSettings.refined()}
DEFAULT = lh.SolverSettings()
ONE_AT_A_TIME = {"default": DEFAULT,
                 "L=160": replace(DEFAULT, scattering_degree=160),
                 "J=320": replace(DEFAULT, spatial_degree=320),
                 "J=640": replace(DEFAULT, spatial_degree=640),
                 "fine k": replace(DEFAULT, k_max_per_m=20.0, k_panel_per_m=0.015, k_order=12)}
#: An entry below this multiple of the reference accuracy is not meaningful.
MEANINGFUL = 3.0


def multiple(settings, displacement_m, direction):
    """Order >= 2 at one detector, (frequencies,), and the time of the solve."""
    solver = lh.PointGreenSolver(lh.synthetic_medium(), settings)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = solver.solve(OMEGA_PER_NS, displacement_m, direction=direction)
    return result.components[:, 0, 2], time.perf_counter() - start


def differences(values, reference):
    """Signed relative difference of the charge and the largest relative difference."""
    signed = (values[0].real - reference[0].real) / reference[0].real
    largest = float(np.max(np.abs(values - reference) / np.abs(reference)))
    return signed, largest


def table(title, settings_by_name, direction, references, accuracy):
    """Print one table; return the solve time of every setting, s."""
    radius_m = np.linalg.norm(DETECTORS_M, axis=1)
    angle_deg = np.degrees(np.arccos(DETECTORS_M[:, 2] / radius_m))
    print(f"\n{title}: charge (G - G_ref)/G_ref at omega = 0 / largest |G - G_ref|/|G_ref|")
    print(f"{'r, m':>6} {'angle':>6} " + " ".join(f"{name:>21}" for name in settings_by_name))
    seconds = dict.fromkeys(settings_by_name, 0.0)
    for d, (displacement, r, angle) in enumerate(zip(DETECTORS_M, radius_m, angle_deg)):
        cells = []
        for name, settings in settings_by_name.items():
            values, elapsed = multiple(settings, displacement, direction)
            seconds[name] += elapsed
            signed, largest = differences(values, references[d])
            mark = ["*" if abs(signed) < MEANINGFUL * accuracy[d][0] else " ",
                    "*" if largest < MEANINGFUL * accuracy[d][1] else " "]
            cells.append(f"{signed:+10.2e}{mark[0]}{largest:9.2e}{mark[1]}")
        print(f"{r:6.1f} {angle:6.0f} " + " ".join(cells))
    print("solve time, s (all detectors): "
          + ", ".join(f"{name} {s:.2f}" for name, s in seconds.items()))
    return seconds


def main() -> None:
    radius_m = np.linalg.norm(DETECTORS_M, axis=1)
    angle_deg = np.degrees(np.arccos(DETECTORS_M[:, 2] / radius_m))
    for label, direction in (("directed +z", (0.0, 0.0, 1.0)), ("isotropic", None)):
        references, accuracy = [], []
        print(f"\n{label}: reference against the finer reference")
        print(f"{'r, m':>6} {'angle':>6} {'G_ref(0), m^-2':>15} {'charge':>10} {'largest':>9}")
        for displacement, r, angle in zip(DETECTORS_M, radius_m, angle_deg):
            reference, _ = multiple(REFERENCE, displacement, direction)
            finer, _ = multiple(FINER, displacement, direction)
            signed, largest = differences(reference, finer)
            references.append(reference)
            accuracy.append((abs(signed), largest))
            print(f"{r:6.1f} {angle:6.0f} {reference[0].real:15.4e} {signed:+10.2e} {largest:9.2e}")
        table(f"{label}, presets", PRESETS, direction, references, accuracy)
        table(f"{label}, defaults with one setting changed", ONE_AT_A_TIME, direction,
              references, accuracy)


if __name__ == "__main__":
    main()
