r"""Scattered light of a point flash over the estimate made for the OMs outside its table.

An OM farther than the table of a flash gets order 0 only, and the run is refused when
``OUTSIDE_RANGE_SAFETY`` times the absorption-only estimate

.. math:: E = N\eta A\,\max_c a(c)\,\frac{e^{-\mu_a(d-R)}}{4\pi(d-R)^2}

reaches the threshold (:mod:`lighthit._flash_receiver`). Inside the table both are known: the
script puts isotropic flashes of 450 nm beside and inside a cluster of the Baikal array and prints
per interval of distance the largest and the median of :math:`(Q_1 + Q_{\ge2})/E`.

    LIGHTHIT_DATA=TABLES LIGHTHIT_LASER_TABLES=FOLDER PYTHONPATH=src python scripts/flash_range_margin.py

``FOLDER`` holds the table of the flash (``laser-data.json``).
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from harness.inputs import laser_kernel  # noqa: E402

import lighthit as lh  # noqa: E402
from lighthit._flash_receiver import OUTSIDE_RANGE_SAFETY, _absorption_estimate  # noqa: E402

WAVELENGTH_NM = 450.0
#: Photons of the flash: every OM is far above the threshold.
PHOTONS = 1e20
#: Horizontal distances of the flash from the axis of the cluster and heights over its middle, m.
FLASHES_M = [(x, z) for x in (0.0, 15.0, 120.0, 220.0, 300.0) for z in (-150.0, 0.0, 150.0)]
INTERVALS_M = (3.0, 10.0, 30.0, 100.0, 200.0, 300.0, 400.0)


def main() -> None:
    kernel = laser_kernel()
    centres = kernel.detector.positions_m
    middle = np.array([*centres[:, :2].mean(axis=0), np.median(centres[:, 2])])
    band = kernel.medium.band(WAVELENGTH_NM)
    low, high = kernel.config.radial_range_m
    distances, ratios = [], []
    for x, z in FLASHES_M:
        flash = lh.IsotropicFlash.monochromatic(middle + [x, 0.0, z], PHOTONS, WAVELENGTH_NM)
        charge = np.asarray(kernel.transport(flash).charge_components_pe)
        distance = np.linalg.norm(centres - flash.position_m, axis=1)
        inside = (distance >= low) & (distance <= high)
        geometry = SimpleNamespace(distance_m=distance, radius_m=float(kernel.receiver_contract()["radius_m"]))
        efficiency = float(kernel.detector.spectral_weight(WAVELENGTH_NM))
        estimate = _absorption_estimate(kernel.detector, geometry, band.absorption_per_m,
                                        photons_eta_area_m2=PHOTONS * efficiency * kernel.detector.effective_area_m2)
        distances.append(distance[inside])
        ratios.append((charge[:, 1:].sum(axis=1) / estimate)[inside])
    distance, ratio = np.concatenate(distances), np.concatenate(ratios)
    print(f"table {low:g}-{high:g} m, OUTSIDE_RANGE_SAFETY = {OUTSIDE_RANGE_SAFETY}")
    for a, b in zip(INTERVALS_M, INTERVALS_M[1:]):
        here = ratio[(distance >= a) & (distance < b)]
        if len(here):
            print(f"{a:5g}-{b:3g} m {len(here):5d} OMs  largest {here.max():7.3f}  median {np.median(here):7.3f}")


if __name__ == "__main__":
    main()
