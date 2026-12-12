"""The node bands of the band fold against the number of points of its beta grid.

The synthetic water and OM of ``lighthit.examples.synthetic`` (not a
calibration), 32 Gauss-Legendre nodes on 400-500 nm, source degree L = 32,
three bands: for 400, 800 (``band_fold.BETA_GRID_POINTS``) and 1600 points
the chosen bands and the worst residual for beta above 0.8.

Usage::

    PYTHONPATH=src python scripts/band_fold_grid.py
"""
from __future__ import annotations

import lighthit as lh
from lighthit import band_fold
from lighthit.examples.synthetic import baikal_like_detector, synthetic_medium_model

GRID_POINTS = (400, 800, 1600)


def main() -> None:
    water = synthetic_medium_model()
    detector = baikal_like_detector()
    quadrature = lh.WavelengthQuadrature.gauss_legendre(400.0, 500.0, 32)
    wavelength = quadrature.wavelength_nm
    phase_index = water.sample(wavelength)["phase_index"]
    scale = quadrature.weight_nm * detector.spectral_weight(wavelength)
    default = band_fold.BETA_GRID_POINTS
    try:
        for points in GRID_POINTS:
            band_fold.BETA_GRID_POINTS = points
            fold = band_fold.BandFold.fit(wavelength_nm=wavelength, scale=scale,
                                          phase_index=phase_index, degree=32, rank=3)
            metadata = fold.metadata()
            print(f"{points} points: bands {metadata['bands']}, "
                  f"worst residual above beta 0.8 {metadata['worst_residual_design']:.3g}")
    finally:
        band_fold.BETA_GRID_POINTS = default


if __name__ == "__main__":
    main()
