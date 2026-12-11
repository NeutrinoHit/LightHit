"""Analytic cases of lighthit.emission_cells: a cell of identical steps, light conservation."""
import numpy as np
import pytest

from lighthit.emission_cells import (CellFrame, CellLevel, EmissionCells, assign_cells, cell_index,
                                     cell_keys, cell_sums, merge, merge_sums, step_coordinates)
from lighthit.sources import SourcePose, SpectralLightElements, SyntheticShower


def identical_steps(count, *, kappa=None):
    """``count`` copies of one step."""
    direction = np.tile(np.array([0.3, -0.2, 0.93]) / np.linalg.norm([0.3, -0.2, 0.93]), (count, 1))
    return SpectralLightElements(
        start_m=np.tile([1.0, 2.0, 3.0], (count, 1)), direction=direction,
        length_m=np.full(count, 0.004), coefficient0=np.full(count, 2.0),
        coefficient2=np.full(count, -2.0 / 0.95 ** 2), beta=np.full(count, 0.95),
        start_ns=np.full(count, 5.0), end_ns=np.full(count, 5.014),
        row_index=np.arange(count), uid=np.zeros(count, np.int64),
        cone_model="spectral",
        direction_kappa=None if kappa is None else np.full(count, kappa))


def shower(size=3000, seed=2):
    """A synthetic shower with spread step directions."""
    elements = SyntheticShower.gaussian(SourcePose([0.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
                                        elements=size, seed=seed).elements
    kappa = np.random.default_rng(seed).uniform(50.0, 5000.0, size)
    return SpectralLightElements(**{**elements.__dict__, "direction_kappa": kappa,
                                    "cone_model": "spectral"})


@pytest.mark.parametrize("stencil", [True, False])
def test_a_cell_of_identical_steps_is_the_step(stencil):
    steps = identical_steps(7)
    for merged, info in (merge(steps, EmissionCells(stencil=stencil)),
                         merge_sums(cell_sums(steps), EmissionCells(stencil=stencil))):
        assert info["cells"] == 1 and len(merged) == 1
        assert merged.coefficient0[0] == pytest.approx(7 * 2.0, rel=1e-15)
        assert merged.coefficient2[0] == pytest.approx(7 * steps.coefficient2[0], rel=1e-15)
        assert merged.beta[0] == pytest.approx(0.95, rel=1e-15)
        np.testing.assert_allclose(merged.direction[0], steps.direction[0], atol=1e-15)
        np.testing.assert_allclose(merged.midpoints_m[0], steps.midpoints_m[0], atol=1e-15)
        assert merged.length_m[0] == pytest.approx(0.004, rel=1e-14)
        assert merged.start_ns[0] == pytest.approx(5.0, rel=1e-14)
        assert merged.end_ns[0] == pytest.approx(5.014, rel=1e-14)


def test_a_cell_of_identical_spread_steps_keeps_the_spread():
    """Four elements whose mean is the step direction and whose transverse moment is that of the vMF."""
    steps = identical_steps(5, kappa=400.0)
    merged, _ = merge(steps)
    assert len(merged) == 4
    mean = (merged.coefficient0[:, None] * merged.direction).sum(axis=0)
    np.testing.assert_allclose(mean / np.linalg.norm(mean), steps.direction[0], atol=1e-14)


@pytest.mark.parametrize("min_fraction", [1e-5, 1e-3])
def test_merging_conserves_the_light_at_every_wavelength(min_fraction):
    steps = shower()
    cells = EmissionCells(min_fraction=min_fraction)
    wavelength_nm = np.array([350.0, 450.0, 600.0])
    n = np.array([1.36, 1.345, 1.33])
    light = steps.photon_density_per_nm(wavelength_nm, n).sum(axis=0)
    for merged, info in (merge(steps, cells), merge_sums(cell_sums(steps), cells)):
        assert info["cells"] < len(steps)
        np.testing.assert_allclose(merged.photon_density_per_nm(wavelength_nm, n).sum(axis=0),
                                   light, rtol=1e-12)


def test_the_cascade_bounds_the_number_of_cells():
    steps = shower(size=5000)
    cells = EmissionCells(min_fraction=1e-2)
    merged, info = merge(steps, cells)
    coarsest = len(np.unique(cell_keys(step_coordinates(steps, CellFrame.of(steps).vectors()),
                                       cells.levels[-1]), axis=0))
    assert info["cells"] <= (len(cells.levels) - 1) / cells.min_fraction + coarsest
    assert sum(info["per_level"]) == info["cells"]


def test_cells_with_enough_light_are_kept_at_the_finest_level():
    light = np.array([1.0, 1.0, 1e-9])
    keys = lambda index, level, rows: np.c_[rows] if index == 0 else np.zeros((len(rows), 1))
    cells = EmissionCells(levels=(CellLevel(1.0, 1.0, 1.0, 1.0, 1.0),) * 2, min_fraction=1e-6)
    assigned = assign_cells(light, keys, cells=cells, numbering=cell_index)
    assert assigned.per_level == [2, 1]
    assert assigned.cell.tolist() == [0, 1, 2]
