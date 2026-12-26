r"""Convergence of the segment references of ``lighthit.experimental.segment_reference``.

Each setting of the flight quadrature and of the ray counting is made coarser and finer and the
light at two receivers, one lit by the cone and one off it, is compared with the finest run:

``epsrel``   relative tolerance of an adaptive panel, against 1e-13;
``limit``    subdivision limit of a panel;
``panels``   panels at the quantiles of the closest approaches;
``hints``    largest number of closest approaches given to one panel;
``scan``     scan points along the segment that find the stretch seen by the receiver;
``margin``   acceptance radii added to that stretch.

    PYTHONPATH=src python scripts/reference_settings.py
"""
from __future__ import annotations

from time import perf_counter

import numpy as np

from lighthit.experimental import segment_reference as reference
from lighthit.medium import Medium

MEDIUM = Medium(absorption_per_m=0.04, scattering_per_m=0.05, g=0.7, group_index=1.35)
SEGMENT = reference.SegmentGeometry((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 8.0, 0.99, 1.34, 1.0)
RECEIVERS_M = {"lit": np.array([10.0, 0.0, 14.0]), "off the cone": np.array([12.0, 0.0, -6.0])}
#: Frequencies, rad/ns: the charge and one of the pulse.
OMEGA_PER_NS = [0.0, 0.3]
#: Emission nodes per variable: the flight integral is studied, not these.
NODES = dict(radial_order=6, polar_order=6)
FINEST = dict(epsrel=1e-13, limit=2000, panels=64)
CHANGES = {"epsrel": (1e-6, 1e-8, 1e-10, 1e-12), "limit": (50, 100, 400), "panels": (4, 16, 32)}


def main() -> None:
    for name, receiver in RECEIVERS_M.items():
        def light(**options):
            began = perf_counter()
            value = reference.segment_first_order(OMEGA_PER_NS, SEGMENT, receiver, MEDIUM, **NODES, **options)
            return value, perf_counter() - began

        exact, seconds = light(**FINEST)
        print(f"{name}: {abs(exact[0]):.4e} photons/m2, finest run {seconds:.1f} s")
        for setting, values in CHANGES.items():
            for value in values:
                found, seconds = light(**{setting: value})
                print(f"  {setting:7} {value:8g}  relative error {np.max(np.abs(found - exact) / np.abs(exact)):8.1e}  {seconds:6.2f} s")
        for value in (0, 8, 64):
            former, reference._MAX_INTERIOR_PEAK_HINTS = reference._MAX_INTERIOR_PEAK_HINTS, value
            found, seconds = light()
            reference._MAX_INTERIOR_PEAK_HINTS = former
            print(f"  {'hints':7} {value:8g}  relative error {np.max(np.abs(found - exact) / np.abs(exact)):8.1e}  {seconds:6.2f} s")
    exact = reference.segment_ballistic_field(RECEIVERS_M["lit"][None], SEGMENT, MEDIUM)
    exact = float(np.ravel(exact.fluence_per_m2)[0])
    for name, values in (("_RAY_SCAN_POINTS", (101, 1001, 4001)), ("_RAY_SCAN_MARGIN_RADII", (1, 2, 8, 16))):
        for value in values:
            former = getattr(reference, name)
            setattr(reference, name, value)
            count = reference.ballistic_by_ray_counting(SEGMENT, RECEIVERS_M["lit"], MEDIUM)
            setattr(reference, name, former)
            print(f"  {name} {value}: counted/exact - 1 = {count.fluence_per_m2 / exact - 1:+.4f} "
                  f"+- {count.standard_error_per_m2 / exact:.4f}, edge fraction {count.edge_fraction:.3f}")


if __name__ == "__main__":
    main()
