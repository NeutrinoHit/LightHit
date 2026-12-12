"""The muon preview: groups, the estimate of a point source against the RTE, forced OMs, the golden selection."""
import os
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("numba")

from lighthit.green import PointGreenSolver, SolverSettings  # noqa: E402
from lighthit.medium import synthetic_medium  # noqa: E402
from lighthit.muon import preview  # noqa: E402
from lighthit.muon.positive_fluence import (  # noqa: E402
    PositiveFluenceAtlas, cell_volumes_m3, endpoint_histogram, path_weights, photon_endpoints)
from lighthit.muon.preview import SPREAD_MULTIPLE, group_elements, query_groups  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
#: Phase index of the test water; sets the cone, cos theta_c = 1/(beta n).
PHASE_INDEX = 1.35


def elements(count, seed):
    """Random Cherenkov elements, some of the primary (uid 0)."""
    rng = np.random.default_rng(seed)
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    beta = rng.uniform(.75, 1., count)
    c0 = rng.uniform(.1, 2., count)
    return SimpleNamespace(coefficient0=c0, coefficient2=-c0/beta**2, beta=beta,
                           uid=rng.integers(0, 3, count), midpoints_m=rng.uniform(-10., 10., (count, 3)),
                           direction=direction, length_m=rng.uniform(0., .5, count))


def test_groups_keep_the_light_at_every_index():
    source = elements(500, 1)
    groups = group_elements(source)
    assert groups.counts.sum() == 500
    np.testing.assert_allclose(groups.coefficient0.sum(), source.coefficient0.sum(), rtol=1e-13)
    for n in (1.33, 1.36, 1.4):
        light = groups.coefficient0*(1-1/(groups.beta*n)**2)
        np.testing.assert_allclose(light.sum(), np.sum(source.coefficient0+source.coefficient2/n**2),
                                   rtol=1e-12)
    np.testing.assert_allclose(np.linalg.norm(groups.directions, axis=1), 1., atol=1e-14)
    assert groups.primary.sum() < len(groups.primary)


def cone_atlas(medium, count=1_000_000):
    """Atlas of one wavelength with the Cherenkov light per unit C0 set to 1: fluence per photon."""
    mut = medium.extinction_per_m
    albedo = medium.scattering_per_m/mut
    rho = np.r_[0., np.geomspace(.5, 120., 33)]
    z = np.unique(np.r_[np.linspace(-60., -10., 6), np.linspace(-8., 60., 35)])
    beta = np.array([.8, .9, 1.])
    volume = cell_volumes_m3(rho, z)
    density = np.zeros((len(beta), 2, len(rho)-1, len(z)-1))
    sigma = np.zeros_like(density)
    for kind, order in enumerate((1, 2)):
        xyz, scatterings, _ = photon_endpoints(count, order, 5+kind, medium.g)
        weights = path_weights(scatterings, order=order, albedo=albedo, extinction_per_m=mut)
        for b, value in enumerate(beta):
            sums, squares = endpoint_histogram(xyz, weights, 1/(value*PHASE_INDEX), 1/mut, rho, z)
            density[b, kind] = sums/(count*volume)
            sigma[b, kind] = np.sqrt(squares)/(count*volume)
    return PositiveFluenceAtlas(rho, z, beta, density, sigma, {})


def green_on_cone(medium, positions_m, azimuths=12):
    """Orders 1 and >=2 of a photon on the cone of beta = 1 about +z, averaged over the cone."""
    cos_theta = 1/PHASE_INDEX
    phi = np.linspace(0., 2*np.pi, azimuths, endpoint=False)
    displacement = np.concatenate([np.column_stack((rho*np.cos(phi), rho*np.sin(phi), np.full(azimuths, z)))
                                   for rho, z in positions_m])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = PointGreenSolver(medium, SolverSettings.quick()).solve(
            [0.], displacement, direction=(np.sqrt(1-cos_theta**2), 0., cos_theta))
    return np.real(result.components[0]).reshape(len(positions_m), azimuths, 3).mean(1)[:, 1:]


def test_point_source_preview_against_the_rte():
    """Preview of a point emitter against PointGreenSolver: within SPREAD_MULTIPLE sigma off the ridge.

    On the Cherenkov ridge (rho/z = tan theta_c) the fluence varies faster than
    the cells: the cell value is lower than the point value, an error that the
    sampling spread does not contain.
    """
    medium = synthetic_medium()
    atlas = cone_atlas(medium)
    source = SimpleNamespace(coefficient0=np.ones(1), coefficient2=-np.ones(1), beta=np.ones(1),
                             uid=np.zeros(1, int), midpoints_m=np.zeros((1, 3)),
                             direction=np.array([[0., 0., 1.]]), length_m=np.zeros(1))
    centres = 0.5*(atlas.z_edges_m[1:]+atlas.z_edges_m[:-1])
    off_ridge = [(atlas.rho_nodes[a], centres[b]) for a, b in
                 [(20, 12), (20, 24), (23, 12), (23, 30), (26, 12), (26, 18), (28, 18), (28, 24)]]
    ridge = [(atlas.rho_nodes[a], centres[b]) for a, b in [(20, 18), (23, 24)]]
    positions = np.array(off_ridge+ridge)
    receivers = np.column_stack((positions[:, 0], np.zeros(len(positions)), positions[:, 1]))
    estimate = query_groups(atlas, group_elements(source), receivers)
    green = green_on_cone(medium, positions)
    off = slice(0, len(off_ridge))
    deviation = np.abs(estimate.charge[off]-green[off])
    assert np.all(deviation <= SPREAD_MULTIPLE*estimate.sigma_sum[off])
    assert np.all(estimate.charge[len(off_ridge):] < green[len(off_ridge):])


def test_near_and_uncertain_oms_are_forced(monkeypatch):
    monkeypatch.setattr(preview, "check_atlas_optics", lambda *args, **options: None)
    density = np.ones((2, 2, 2, 1))
    atlas = PositiveFluenceAtlas(np.array([0., 50., 100.]), np.array([-100., 100.]), np.array([.8, 1.]),
                                 density, np.zeros_like(density), {})
    uncertain = PositiveFluenceAtlas(atlas.rho_edges_m, atlas.z_edges_m, atlas.beta_nodes, density,
                                     density, {})
    detector = SimpleNamespace(positions_m=np.array([[1., 0., 0.], [20., 0., 0.]]),
                               orientations=np.array([[0., 0., -1.]]*2), effective_area_m2=np.ones(2))
    kernel = SimpleNamespace(detector=detector, config=SimpleNamespace(threshold_pe=1.),
                             acceptance=lambda: dict(alpha=np.array([4*np.pi])))
    source = SimpleNamespace(coefficient0=np.ones(1), coefficient2=-np.ones(1), beta=np.ones(1),
                             uid=np.zeros(1, int), midpoints_m=np.zeros((1, 3)),
                             direction=np.array([[0., 0., 1.]]), length_m=np.zeros(1))
    sure = preview.independent_preview(kernel, source, atlas)
    assert sure.unsafe_mask.tolist() == [True, False]
    np.testing.assert_allclose(sure.charge_components_pe, [[0., 1., 1.]]*2)
    assert preview.independent_preview(kernel, source, uncertain).unsafe_mask.tolist() == [True, True]


@pytest.mark.skipif(not os.environ.get("GOLDEN_INPUTS") or not os.environ.get("LIGHTHIT_DATA"),
                    reason="set GOLDEN_INPUTS (golden data/inputs) and LIGHTHIT_DATA; about 10 min")
@pytest.mark.parametrize("case", ["muon-300GeV", "muon-1TeV"])
def test_golden_selection_misses_no_active_om(case):
    """Every OM at or above the threshold in the full solve of every OM is selected by the route."""
    sys.path[:0] = [str(ROOT / "scripts" / "muon_preview"), str(ROOT / "experiments")]
    from selection import measure
    record = measure(case, Path(os.environ["GOLDEN_INPUTS"]))
    active = record["full_pe"].sum(1) >= record["threshold_pe"]
    assert active.any()
    assert not np.any(active & ~record["selected"])
