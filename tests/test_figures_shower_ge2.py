"""The figures of order >=2 on the shower route draw on synthetic inputs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("numba")

import lighthit as lh  # noqa: E402
from lighthit.axial_slices import compile_axial_slices  # noqa: E402
from lighthit.figures import shower_ge2 as figures  # noqa: E402
from lighthit.shower.ge2 import collapse  # noqa: E402


def test_every_step_draws():
    elements = lh.SyntheticShower.gaussian(lh.SourcePose([0., 0., 0.], [.1, .2, .97], 0.),
                                           charged_track_length_m=3., elements=200,
                                           seed=3).elements.field(0)
    source = compile_axial_slices(elements, 4, np.zeros(1), azimuthal_degree=2, cell_m=0.3,
                                  stencil_threshold_m=0.03)
    other = compile_axial_slices(elements, 4, np.zeros(1), azimuthal_degree=2, cell_m=0.5,
                                 stencil_threshold_m=0.03)
    reduced = collapse([source], 1.0)[0]
    edges = np.arange(-10.0, 50.0, 2.0)
    bins = np.exp(-np.abs(edges[:-1]) / 8.0)
    drawn = [
        figures.step_delays(np.array([0.0, 3.0, 25.0, 61.0]), prompt_delay_ns=20.0, cell_ns=20.0),
        figures.node_points([source, other], (0, 2), np.array([380.0, 450.0, 520.0])),
        figures.predictor_cubes(source, reduced, 1.0),
        figures.predicted_charge(np.array([10.0, 20.0, 30.0]), np.array([1.0, 0.4, 0.1]),
                                 np.array([1.02, 0.39, 0.1])),
        figures.predicted_charge(np.array([10.0, 20.0, 30.0]), np.array([1.0, 0.4, -0.1]),
                                 np.array([1.02, 0.39, 0.1]), counted=np.array([True, True, False])),
        figures.time_profiles(edges, {"OM 1": (bins, 1.01 * bins), "OM 2": (0.5 * bins, 0.5 * bins)}),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
