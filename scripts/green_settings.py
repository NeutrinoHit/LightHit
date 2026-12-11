"""Accuracy and time of the presets of the point solver (lighthit.green.SolverSettings).

Order >= 2 of the presets ``quick``, the defaults and ``refined`` against a
converged solution (L = 160, J = 640, k_max = 20 /m, panels of 0.015 /m with
12 nodes), in the synthetic medium, at frequencies 0, 0.1 and 0.3 rad/ns, for
a photon directed along +z and for an isotropic flash. Printed per detector:
its distance, its angle to the photon direction, the reference charge
G_ref(0) and, per preset, the relative difference |G - G_ref| / |G_ref| of
the charge (omega = 0) and the largest one over the three frequencies.

The reference itself changes by about 1e-4 relative between
(128, 480, 16 /m, 0.015 /m, 12) and these settings. Each detector is solved
alone to keep the memory of the reference below 200 MB.

Usage::

    PYTHONPATH=src python scripts/green_settings.py
"""
from __future__ import annotations

import time
import warnings

import numpy as np

import lighthit as lh

#: Detectors, m: angles 18, 45, 55, 90, 135, 171 and 180 degrees from +z.
DETECTORS_M = np.array([[3.0, 0.0, 9.0], [10.0, 0.0, 10.0], [8.0, 3.0, 6.0], [20.0, 0.0, 0.0],
                        [10.0, 0.0, -10.0], [0.0, 5.0, -30.0], [0.0, 0.0, -10.0]])
OMEGA_PER_NS = np.array([0.0, 0.1, 0.3])
REFERENCE = lh.SolverSettings(scattering_degree=160, spatial_degree=640, k_max_per_m=20.0,
                              k_panel_per_m=0.015, k_order=12)
PRESETS = {"quick": lh.SolverSettings.quick(), "default": lh.SolverSettings(),
           "refined": lh.SolverSettings.refined()}


def multiple(settings, displacement_m, direction):
    """Order >= 2 at one detector, (frequencies,), and the time of the solve."""
    solver = lh.PointGreenSolver(lh.synthetic_medium(), settings)
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = solver.solve(OMEGA_PER_NS, displacement_m, direction=direction)
    return result.components[:, 0, 2], time.perf_counter() - start


def main() -> None:
    radius_m = np.linalg.norm(DETECTORS_M, axis=1)
    angle_deg = np.degrees(np.arccos(DETECTORS_M[:, 2] / radius_m))
    for label, direction in (("directed +z", (0.0, 0.0, 1.0)), ("isotropic", None)):
        print(f"\n{label}: |G - G_ref| / |G_ref| of order >= 2, at omega = 0 / largest")
        print(f"{'r, m':>6} {'angle':>6} {'G_ref(0), m^-2':>15} "
              + " ".join(f"{name:>19}" for name in PRESETS))
        seconds = dict.fromkeys(PRESETS, 0.0)
        for displacement, r, angle in zip(DETECTORS_M, radius_m, angle_deg):
            reference, _ = multiple(REFERENCE, displacement, direction)
            errors = []
            for name, settings in PRESETS.items():
                values, elapsed = multiple(settings, displacement, direction)
                seconds[name] += elapsed
                relative = np.abs(values - reference) / np.abs(reference)
                errors.append(f"{relative[0]:9.2e} {relative.max():9.2e}")
            print(f"{r:6.1f} {angle:6.0f} {reference[0].real:15.4e} " + " ".join(errors))
        print("solve time, s (all detectors): "
              + ", ".join(f"{name} {s:.2f}" for name, s in seconds.items()))


if __name__ == "__main__":
    main()
