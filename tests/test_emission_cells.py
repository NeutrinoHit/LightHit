"""Analytic cases of lighthit.emission_cells: a cell of identical steps, light conservation,
the spread inside a step."""
from dataclasses import replace

import numpy as np
import pytest

from lighthit.cell_numbering import cell_index
from lighthit.emission_cells import (DEFAULT_LEVELS, CellAssignment, CellFrame, CellLevel,
                                     EmissionCells, TangentMoments, assign_cells, cell_keys,
                                     cell_means, cell_sums, direction_stencil, frame_of_steps,
                                     merge, merge_sums, step_coordinates, step_sum_columns,
                                     sums_by_cell, tangent_basis, tangent_moments_of_steps,
                                     tangent_moments_of_sums)
from lighthit.sources import SourcePose, SpectralLightElements, SyntheticShower
from lighthit.vmf import moments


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


def transverse_moment(elements, mean_direction):
    """Light-weighted second moment of the directions normal to ``mean_direction``, 3x3."""
    projector = np.eye(3) - np.outer(mean_direction, mean_direction)
    normal = elements.direction @ projector
    return (elements.coefficient0[:, None, None] * normal[:, :, None] * normal[:, None, :]).sum(
        axis=0) / elements.coefficient0.sum()


def test_a_cell_of_identical_spread_steps_keeps_the_spread():
    """Four elements with the step direction as mean and S = b I normal to it.

    A vMF step of kappa has S = b I in the plane normal to its direction,
    b = r'/kappa (lighthit.vmf.moments). The stencil m +- sqrt(2b) e_a,
    normalised, has the second moment b/(1 + 2b) along e_a.
    """
    kappa = 400.0
    steps = identical_steps(5, kappa=kappa)
    merged, _ = merge(steps)
    assert len(merged) == 4
    direction = steps.direction[0]
    mean = (merged.coefficient0[:, None] * merged.direction).sum(axis=0)
    np.testing.assert_allclose(mean / np.linalg.norm(mean), direction, atol=1e-14)
    _, b = moments(np.array([kappa]))
    expected = b[0] / (1 + 2 * b[0]) * (np.eye(3) - np.outer(direction, direction))
    np.testing.assert_allclose(transverse_moment(merged, direction), expected, atol=1e-15)


@pytest.mark.parametrize("s11, s22, s12", [(0.01, 0.0, 0.0), (4e-3, 1e-3, 1.5e-3), (2e-4, 2e-4, 0.0)])
def test_the_stencil_keeps_the_mean_and_the_second_moments(s11, s22, s12):
    """The four directions: mean m, second moment lambda/(1 + 2 lambda) along each eigenvector of S."""
    direction = np.array([[0.2, -0.4, 0.8]]) / np.linalg.norm([0.2, -0.4, 0.8])
    e1, e2 = tangent_basis(direction)
    tangent = TangentMoments(e1=e1, e2=e2, s11=np.array([s11]), s22=np.array([s22]),
                             s12=np.array([s12]))
    stencil = direction_stencil(direction, tangent)
    share = stencil.share[:, None]
    mean = (share * stencil.direction).sum(axis=0)
    np.testing.assert_allclose(mean / np.linalg.norm(mean), direction[0], atol=1e-15)
    plane = np.stack([e1[0], e2[0]])                       # rows e1, e2
    projected = stencil.direction @ plane.T
    second = (share * projected).T @ projected
    eigenvalues, eigenvectors = np.linalg.eigh(np.array([[s11, s12], [s12, s22]]))
    for value, vector in zip(eigenvalues, eigenvectors.T):
        assert vector @ second @ vector == pytest.approx(value / (1 + 2 * value), abs=1e-16)


def test_the_moments_from_the_steps_equal_the_moments_from_the_sums():
    steps = shower(size=3000)
    count = 40
    cell = np.random.default_rng(5).integers(0, count, len(steps))
    sums = sums_by_cell(step_sum_columns(steps), cell, count)
    means = cell_means(sums)
    of_steps = tangent_moments_of_steps(steps, CellAssignment(cell=cell, count=count, per_level=[count]),
                                        means)
    of_sums = tangent_moments_of_sums(sums, means)
    scale = np.maximum(of_steps.s11, of_steps.s22)
    for name in ("s11", "s22", "s12"):
        np.testing.assert_allclose(getattr(of_sums, name), getattr(of_steps, name),
                                   rtol=0, atol=1e-10 * scale.max())
        assert np.all(np.abs(getattr(of_sums, name) - getattr(of_steps, name)) <= 1e-9 * scale)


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


@pytest.mark.parametrize("levels", [DEFAULT_LEVELS, DEFAULT_LEVELS[:2], DEFAULT_LEVELS * 2])
def test_the_cascade_bounds_the_number_of_cells(levels):
    """Cells kept before the last level: disjoint, each with >= min_fraction of the light, so <= 1/min_fraction."""
    steps = shower(size=5000)
    cells = EmissionCells(levels=levels, min_fraction=1e-2)
    coordinates = step_coordinates(steps, frame_of_steps(steps))
    assigned = assign_cells(steps.coefficient0,
                            lambda index, level, rows: cell_keys(coordinates.take(rows), level),
                            cells=cells, numbering=cell_index)
    light_of_cell = np.bincount(assigned.cell, weights=steps.coefficient0)
    before_last = sum(assigned.per_level[:-1])
    assert np.all(light_of_cell[:before_last] >= cells.min_fraction * steps.coefficient0.sum())
    assert before_last <= 1 / cells.min_fraction
    coarsest = len(np.unique(cell_keys(coordinates, levels[-1]), axis=0))
    assert assigned.count <= 1 / cells.min_fraction + coarsest
    _, info = merge(steps, cells)
    assert info["per_level"] == assigned.per_level and sum(info["per_level"]) == info["cells"]


def test_the_default_levels_double_from_the_third_on():
    """Five levels; from the third on every size of a level but the delay is twice the one before."""
    sizes = np.array([[level.axial_m, level.transverse_m, level.angle_deg, level.inverse_beta, level.delay_ns]
                      for level in DEFAULT_LEVELS])
    assert sizes.shape == (5, 5)
    assert np.all(np.diff(sizes, axis=0) > 0)
    np.testing.assert_allclose(sizes[3:, :4], 2 * sizes[2:-1, :4], rtol=1e-12)
    assert sizes[4].tolist() == [4.0, 2.0, 40.0, 0.2, 40.0]


def wide_halo(size=20000, seed=4):
    """A forward core and steps of 1e-7 of its light each, isotropic, over 10 m, 2 m and 30 ns."""
    random = np.random.default_rng(seed)
    cosine = random.uniform(-1, 1, size)
    azimuth = random.uniform(-np.pi, np.pi, size)
    sine = np.sqrt(1 - cosine ** 2)
    direction = np.column_stack((sine * np.cos(azimuth), sine * np.sin(azimuth), cosine))
    direction[0] = [0.0, 0.0, 1.0]
    start_m = np.column_stack((random.uniform(-1, 1, size), random.uniform(-1, 1, size), random.uniform(0, 10, size)))
    start_ns = start_m[:, 2] / 0.299792458 + random.uniform(0, 30, size)
    light = np.full(size, 1e-7)
    light[0] = 1.0
    beta = random.uniform(0.8, 1.0, size)
    return SpectralLightElements(
        start_m=start_m, direction=direction, length_m=np.full(size, 0.001), coefficient0=light,
        coefficient2=-light / beta ** 2, beta=beta, start_ns=start_ns, end_ns=start_ns + 0.004,
        row_index=np.arange(size), uid=np.zeros(size, np.int64), cone_model="spectral")


def test_the_coarsest_level_shortens_a_wide_dim_halo():
    """The fifth level takes over the halo that four levels leave in small cells; its light keeps
    its total, its mean direction and the second moments of its directions."""
    steps = wide_halo()
    four, info_four = merge(steps, EmissionCells(levels=DEFAULT_LEVELS[:4]))
    five, info_five = merge(steps)
    assert info_five["cells"] < 0.25 * info_four["cells"]

    def moments_of_halo(elements):
        # the core is one cell of more than half of the light
        halo = elements.coefficient0 < 0.5
        light, d = elements.coefficient0[halo], elements.direction[halo]
        return light.sum(), light @ d / light.sum(), (light[:, None] * d).T @ d / light.sum()

    total, mean, second = moments_of_halo(steps)
    for merged, tolerance in ((four, 1e-5), (five, 1e-3)):
        merged_total, merged_mean, merged_second = moments_of_halo(merged)
        assert merged_total == pytest.approx(total, rel=1e-9)
        np.testing.assert_allclose(merged_mean, mean, atol=tolerance)
        np.testing.assert_allclose(merged_second, second, atol=tolerance)


def test_cells_with_enough_light_are_kept_at_the_finest_level():
    light = np.array([1.0, 1.0, 1e-9])
    keys = lambda index, level, rows: np.c_[rows] if index == 0 else np.zeros((len(rows), 1))
    cells = EmissionCells(levels=(CellLevel(1.0, 1.0, 1.0, 1.0, 1.0),) * 2, min_fraction=1e-6)
    assigned = assign_cells(light, keys, cells=cells, numbering=cell_index)
    assert assigned.per_level == [2, 1]
    assert assigned.cell.tolist() == [0, 1, 2]


# ---------------------------------------------------------------------------
# Cells of synthetic and spread steps, the default of the shower route
# ---------------------------------------------------------------------------

def test_cells_keep_the_spectrum_and_mean_direction():
    shower = SyntheticShower.gaussian(SourcePose([0., 0., 0.], [0.3, 0.2, 0.93], 0.),
                                      charged_track_length_m=200., elements=4000, seed=7)
    e = shower.elements
    merged, info = merge(e, EmissionCells(min_fraction=1e-3))
    assert info["cells"] < len(e) and sum(info["per_level"]) == info["cells"]
    np.testing.assert_allclose(merged.coefficient0.sum(), e.coefficient0.sum(), rtol=1e-12)
    np.testing.assert_allclose(merged.coefficient2.sum(), e.coefficient2.sum(), rtol=1e-12)
    mean = lambda x: np.sum(x.coefficient0[:, None] * x.direction, axis=0) / x.coefficient0.sum()
    np.testing.assert_allclose(mean(merged), mean(e), atol=1e-3)


def test_cells_are_the_default():
    from lighthit.shower import ShowerConfig
    assert ShowerConfig().cells == EmissionCells()
    assert ShowerConfig(cells=None).cells is None


def test_cells_carry_the_spread_inside_the_steps():
    """One step whose chord is shorter than its path: the stencil of its cell holds the
    von Mises-Fisher moments of the spread (mean r' d, transverse second moment r'/kappa)."""
    from lighthit.g4_source import STEP_SPREAD
    d = np.array([[0.3, -0.2, 0.93]]) / np.linalg.norm([0.3, -0.2, 0.93])
    ratio = np.array([0.97])
    step = SpectralLightElements(np.zeros((1, 3)), d, np.array([0.01]), np.array([1.0]),
                                 np.array([-1.0]), np.array([1.0]), np.zeros(1),
                                 np.array([0.0334]), np.zeros(1, np.int64), np.zeros(1, np.int64),
                                 1.35, None, "spectral", STEP_SPREAD.kappa(ratio))
    b = moments(STEP_SPREAD.kappa(ratio))[1][0]
    for merged, _ in (merge(step, EmissionCells(min_fraction=1e-9)),
                      merge_sums(cell_sums(step), EmissionCells(min_fraction=1e-9))):
        assert len(merged) == 4
        assert merged.coefficient0.sum() == pytest.approx(1.0, rel=1e-14)
        mean = (merged.coefficient0[:, None] * merged.direction).sum(0)
        np.testing.assert_allclose(mean / np.linalg.norm(mean), d[0], atol=1e-12)
        e1 = np.cross(d[0], [1.0, 0, 0]); e1 /= np.linalg.norm(e1)
        second = (merged.coefficient0 * (merged.direction @ e1) ** 2).sum()
        # the stencil directions are normalised: their transverse moment is 2b/(1 + 2b) per axis
        assert second == pytest.approx(b / (1 + 2 * b), rel=1e-7)
    # a sharp step stays one element
    straight = replace(step, direction_kappa=None)
    assert len(merge(straight, EmissionCells(min_fraction=1e-9))[0]) == 1
