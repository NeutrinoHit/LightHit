"""The figures of the axial-slice basis draw on synthetic inputs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("numba")

import lighthit as lh  # noqa: E402
from lighthit.axial_slices import compile_axial_slices  # noqa: E402
from lighthit.figures import shower_basis as figures  # noqa: E402


def test_every_step_draws():
    elements = lh.SyntheticShower.gaussian(lh.SourcePose([0., 0., 0.], [.1, .2, .97], 0.),
                                           charged_track_length_m=3., elements=200,
                                           seed=3).elements.field(0)
    omega = np.array([0.0, 0.3, 0.6])
    source = compile_axial_slices(elements, 6, omega, azimuthal_degree=2, cell_m=0.3,
                                  stencil_threshold_m=0.03)
    assert source.summary["stencil_slices"] > 0
    drawn = [
        figures.slices_on_shower(source.frame.coordinates(elements), elements.photons, source),
        figures.interpolation_weights(),
        figures.stencil_slice(source.frame.coordinates(elements), elements.photons, source),
        figures.stencil_slice(source.frame.coordinates(elements), elements.photons, source,
                              slice_z_m=float(source.z_m[0])),
        figures.slice_coefficients(source),
        figures.slice_coefficients(source, frequency=2),
        figures.om_response(omega, {"OM 1": np.exp(-omega), "OM 2": 0.5 * np.exp(-2 * omega)}),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
