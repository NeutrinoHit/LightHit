"""The figures of lighthit.axial_source and lighthit.band_fold draw on synthetic inputs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.axial_source import AxialSource, AxisFrame
from lighthit.band_fold import BandFold, cherenkov_columns
from lighthit.figures import axial as figures
from test_axial_source import make_event


def test_every_step_draws():
    event = make_event(count=300)
    frame = AxisFrame.of(event)
    coordinates = frame.coordinates(event)
    omega = np.array([0.0, 0.3, 0.6])
    source = AxialSource.of(event, 6, omega, azimuthal_degree=2, cell_m=0.3, frame=frame)
    wavelength = np.linspace(400.0, 500.0, 5)
    phase = np.linspace(1.345, 1.335, 5)
    columns = cherenkov_columns(wavelength, scale=np.ones(5), phase_index=phase, degree=4)
    fold = BandFold.fit(wavelength_nm=wavelength, scale=np.ones(5), phase_index=phase,
                        degree=4, rank=2)
    drawn = [
        figures.light_around_axis(coordinates, event.photons),
        figures.axial_light_profile(coordinates, event.photons, source),
        figures.cell_map(source),
        figures.direction_moments(source),
        figures.phase_coherence(source, omega),
        figures.spectral_columns(columns, degree=2, beta=(1.0, 0.8)),
        figures.fold_residual(fold),
        figures.fold_interpolation(fold, wavelength, degree=2),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
