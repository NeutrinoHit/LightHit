"""The figures of the water model and of the OM response draw on small synthetic inputs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import medium as medium_figures
from lighthit.model import DetectorArray, SpectralMedium, WavelengthQuadrature
from lighthit.phase_functions import FournierForand, Rayleigh


def synthetic_water():
    wavelength = np.linspace(350.0, 600.0, 6)
    return SpectralMedium(wavelength, np.linspace(0.3, 0.05, 6), np.full(6, 0.02),
                          np.linspace(1.35, 1.33, 6), np.linspace(1.40, 1.35, 6))


def synthetic_detector():
    return DetectorArray(np.zeros((2, 3)), np.tile([0.0, 0.0, -1.0], (2, 1)), 0.15,
                         lambda c: np.maximum(0.3 + 0.5 * c, 0.0),
                         lambda w: 0.25 * np.exp(-((np.asarray(w) - 420.0) / 80.0) ** 2))


def test_every_medium_figure_draws():
    water = synthetic_water()
    detector = synthetic_detector()
    drawn = [
        medium_figures.attenuation_lengths(water),
        medium_figures.phase_function([0.0, 0.9]),
        medium_figures.phase_functions({"FF": FournierForand(1.10, 3.58), "Rayleigh": Rayleigh()}),
        medium_figures.refractive_indices(water),
        medium_figures.quadrature_nodes(WavelengthQuadrature.gauss_legendre(350.0, 600.0, 5), water),
        medium_figures.angular_acceptance(detector),
        medium_figures.spectral_efficiency(detector, (300.0, 650.0)),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)

