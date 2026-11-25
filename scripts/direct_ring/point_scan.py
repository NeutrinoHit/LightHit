"""One short step and one OM: lighthit.direct_ring against first_entry_ballistic.

    LIGHTHIT_DATA=<glass bundle> PYTHONPATH=src python scripts/direct_ring/point_scan.py [--om 89]

The step (1 mm, beta 1 or 0.95) sits at distance r from the OM; its direction
makes the angle alpha with the line to the OM centre, scanned across the
Cherenkov band in 0.05 degree steps, with the OM looking at the step (head-on)
or turned sideways. Printed per (orientation, beta, r): the ratio of the
summed charges over the scan, the charge-weighted L1 of the scan and the
largest deviation where the exact charge exceeds 10% of its maximum.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments")]
from harness.context import Context                  # noqa: E402
from harness.inputs import subset_kernel             # noqa: E402

import lighthit as lh                                 # noqa: E402
from lighthit.ballistic_interval import first_entry_ballistic   # noqa: E402
from lighthit.direct_ring import RingConfig, direct_ring         # noqa: E402

LENGTH_M = 1e-3


def perpendicular(v):
    helper = np.array([1.0, 0, 0]) if abs(v[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(v, helper)
    return u / np.linalg.norm(u)


def step(position, direction, beta, photons=1e4):
    return lh.SpectralLightElements(
        (position - 0.5 * LENGTH_M * direction)[None], direction[None], np.array([LENGTH_M]),
        np.array([photons]), np.array([-photons / beta ** 2]), np.array([beta]), np.zeros(1),
        np.array([LENGTH_M / (beta * 0.299792458)]), np.zeros(1, int), np.zeros(1, int),
        cone_model="spectral")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--om", type=int, default=89)
    a = p.parse_args()
    kernel = subset_kernel(Context().kernel(), [a.om])
    position, orientation = kernel.detector.positions_m[0], kernel.detector.orientations[0]
    n = kernel.medium.sample(np.linspace(350.0, 600.0, 251))["phase_index"]
    edges = np.asarray(kernel.config.relative_time_edges_ns, float)
    exact_config = RingConfig(pair_tolerance_pe=0.0)
    for name, to_om in (("head-on", -orientation), ("side", perpendicular(orientation))):
        across = perpendicular(to_om)
        for beta in (1.0, 0.95):
            theta = np.degrees(np.arccos(1 / (beta * n)))
            for r in (2.0, 5.0, 10.0, 20.0, 40.0, 80.0, 150.0):
                exact, ring = [], []
                for alpha in np.radians(np.arange(theta.min() - 0.6, theta.max() + 0.6, 0.05)):
                    d = np.cos(alpha) * to_om + np.sin(alpha) * across
                    source = step(position - r * to_om, d, beta)
                    exact.append(first_entry_ballistic(kernel, source).charge_pe[0])
                    ring.append(direct_ring(kernel, source, np.zeros(1), edges,
                                            config=exact_config)[0][0])
                exact, ring = np.array(exact), np.array(ring)
                bright = exact > 0.1 * exact.max()
                print(f"{name:7s} beta {beta:.2f} r {r:5.0f} m: sum ratio {ring.sum() / exact.sum():.5f}  "
                      f"L1 {np.abs(ring - exact).sum() / exact.sum() * 100:.3f}%  "
                      f"max {np.max(np.abs(ring[bright] / exact[bright] - 1)) * 100:.2f}%", flush=True)


if __name__ == "__main__":
    main()
