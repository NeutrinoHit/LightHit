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
    PositiveFluenceAtlas, cell_fluence, cell_volumes_m3, endpoint_histogram, path_weights, photon_endpoints)
from lighthit.muon.preview import group_elements, query_groups  # noqa: E402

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


def normal_tolerance(comparisons, false_alarm=1e-3):
    r"""Multiple :math:`k` of the spread such that a correct estimate fails one of ``comparisons``
    independent normal comparisons with probability ``false_alarm`` (Bonferroni):
    :math:`k = \Phi^{-1}(1 - \alpha/(2M))`."""
    from scipy.stats import norm
    return float(norm.ppf(1 - false_alarm/(2*comparisons)))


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
        xyz, scatterings, _ = photon_endpoints(count=count, order=order, seed=5+kind, g=medium.g)
        weights = path_weights(scatterings, order=order, albedo=albedo, extinction_per_m=mut)
        for b, value in enumerate(beta):
            sums, squares = endpoint_histogram(xyz=xyz, weights=weights, cone_cos=1/(value*PHASE_INDEX),
                                               scale=1/mut, rho_edges=rho, z_edges=z)
            density[b, kind], sigma[b, kind] = cell_fluence(sums, squares, count=count, volumes_m3=volume)
    return PositiveFluenceAtlas(rho_edges_m=rho, z_edges_m=z, beta_nodes=beta, density=density,
                                sigma=sigma, metadata={})


def green_on_cone(medium, positions_m, *, cone_cos, azimuths=12):
    """Orders 1 and >=2 of a photon on the cone about +z, averaged over the cone."""
    phi = np.linspace(0., 2*np.pi, azimuths, endpoint=False)
    displacement = np.concatenate([np.column_stack((rho*np.cos(phi), rho*np.sin(phi), np.full(azimuths, z)))
                                   for rho, z in positions_m])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = PointGreenSolver(medium, SolverSettings.quick()).solve(
            [0.], displacement, direction=(np.sqrt(1-cone_cos**2), 0., cone_cos))
    return np.real(result.components[0]).reshape(len(positions_m), azimuths, 3).mean(1)[:, 1:]


def test_point_source_preview_against_the_rte():
    """Preview of a point emitter against PointGreenSolver, one wavelength.

    Off the Cherenkov ridge the preview agrees within the normal tolerance of
    its sampling spread (16 comparisons, false alarm 1e-3: 4.0 sigma; measured
    at most 1.8 sigma). On the ridge (rho/z = tan theta_c) the fluence varies
    faster than the cells and the cell value is lower than the point value, an
    error that the spread does not contain.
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
    estimate = query_groups(atlas=atlas, groups=group_elements(source), receivers=receivers)
    green = green_on_cone(medium, positions, cone_cos=1/PHASE_INDEX)
    off = slice(0, len(off_ridge))
    deviation = np.abs(estimate.charge[off]-green[off])
    assert np.all(deviation <= normal_tolerance(deviation.size)*estimate.sigma_sum[off])
    assert np.all(estimate.charge[len(off_ridge):] < green[len(off_ridge):])


@pytest.mark.skipif(not os.environ.get("LIGHTHIT_DATA"), reason="set LIGHTHIT_DATA to the data bundle; about 1 min")
def test_bundle_atlas_against_the_rte_summed_over_wavelengths():
    r"""The selection atlas of the bundle at beta = 1 against the RTE summed over its wavelength nodes,

    .. math:: D(\rho, z) = \sum_\lambda s_\lambda (1 - \cos^2\theta_{c,\lambda})\,
              \bar G_\lambda(\rho, z), \qquad \cos\theta_{c,\lambda} = 1/n_\lambda,

    with :math:`\bar G_\lambda` the cone average of :class:`lighthit.green.PointGreenSolver`
    in the water of node :math:`\lambda`, at OMs on the :math:`\rho` nodes and :math:`z` cell
    centres. Off the ridge the deviation stays within the normal tolerance of the summed spread
    (16 comparisons, false alarm 1e-3: 4.0 sigma). On the ridge the cell value is below the
    point value. ``pytest -s`` prints the measured deviations and ratios; on the glass bundle
    the deviations are at most 2.9 sigma and the ratios on the ridge 0.18 and 0.17 for order 1,
    0.49 and 0.60 for order >= 2.
    """
    import lighthit as lh
    from lighthit.medium import Medium
    from lighthit.prompt import spectral_tables
    bundle = Path(os.environ["LIGHTHIT_DATA"])
    model = lh.load_model(bundle / "model" / "bgvd-model.npz")
    tables = spectral_tables(model.kernel(lh.KernelConfig()))
    atlas = PositiveFluenceAtlas.load(bundle / "tables" / "muon" / "preview-proposal.npz", include_angular=False)
    centres = 0.5*(atlas.z_edges_m[1:]+atlas.z_edges_m[:-1])
    off_ridge = [(70, 258), (58, 147), (41, 94), (70, 251), (67, 202), (47, 133), (65, 261), (59, 159)]
    ridge = [(49, 272), (47, 265)]
    cells = off_ridge+ridge
    positions = [(atlas.rho_nodes[a], centres[b]) for a, b in cells]
    reference = np.zeros((len(cells), 2))
    for node in range(len(tables["wavelength_nm"])):
        water = Medium(absorption_per_m=tables["mua"][node], scattering_per_m=tables["mus"][node],
                       g=model.medium.g, group_index=tables["group_index"][node],
                       wavelength_nm=tables["wavelength_nm"][node], provenance="bundle wavelength node")
        cone_cos = 1/tables["phase_index"][node]
        reference += (tables["s0w"][node]*(1-cone_cos**2)
                      * green_on_cone(water, positions, cone_cos=cone_cos, azimuths=8))
    lookup = atlas.points(np.array([p[0] for p in positions]), np.array([p[1] for p in positions]), 1.0)
    sigma = np.array([atlas.sigma[-1, :, a, b] for a, b in cells])
    off = slice(0, len(off_ridge))
    deviation = np.abs(lookup.fluence[off]-reference[off])
    assert np.all(deviation <= normal_tolerance(deviation.size)*sigma[off])
    ratio = lookup.fluence[len(off_ridge):]/reference[len(off_ridge):]
    print(f"\nlargest |atlas - RTE| / sigma off the ridge: {np.max(deviation/sigma[off]):.3g}; "
          f"atlas / RTE on the ridge (rows: cells, columns: orders 1, >= 2): {ratio.round(3).tolist()}")
    assert np.all(ratio < 1)


def test_near_and_uncertain_oms_are_forced(monkeypatch):
    monkeypatch.setattr(preview, "check_atlas_optics", lambda *args, **options: None)
    density = np.ones((2, 2, 2, 1))
    atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0., 50., 100.]), z_edges_m=np.array([-100., 100.]),
                                 beta_nodes=np.array([.8, 1.]), density=density, sigma=np.zeros_like(density),
                                 metadata={})
    uncertain = PositiveFluenceAtlas(rho_edges_m=atlas.rho_edges_m, z_edges_m=atlas.z_edges_m,
                                     beta_nodes=atlas.beta_nodes, density=density, sigma=density, metadata={})
    detector = SimpleNamespace(positions_m=np.array([[1., 0., 0.], [20., 0., 0.]]),
                               orientations=np.array([[0., 0., -1.]]*2), effective_area_m2=np.ones(2))
    kernel = SimpleNamespace(detector=detector, config=SimpleNamespace(threshold_pe=1., radial_range_m=(3., 300.)),
                             acceptance=lambda: dict(alpha=np.array([4*np.pi])))
    source = SimpleNamespace(coefficient0=np.ones(1), coefficient2=-np.ones(1), beta=np.ones(1),
                             uid=np.zeros(1, int), midpoints_m=np.zeros((1, 3)),
                             direction=np.array([[0., 0., 1.]]), length_m=np.zeros(1))
    sure = preview.independent_preview(kernel, source, atlas)
    assert sure.forced.tolist() == [True, False]
    np.testing.assert_allclose(sure.charge_components_pe, [[0., 1., 1.]]*2)
    assert preview.independent_preview(kernel, source, uncertain).forced.tolist() == [True, True]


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


def test_zero_threshold_makes_every_uncertain_om_reachable_and_the_near_ones_forced():
    from lighthit.muon.preview import ScatteredCharge, forced_oms
    scattered = ScatteredCharge(charge_pe=np.array([[1., 1.], [1., 1.], [1., 1.]]),
                                sigma_pe=np.array([[.9, .9], [0., 0.], [0., 0.]]))
    forced = forced_oms(np.array([9., 9., 1.]), scattered, direct_pe=np.zeros(3), r_min_m=3., threshold_pe=0.)
    assert forced.tolist() == [True, False, True]


def test_a_spread_without_reach_does_not_force():
    from lighthit.muon.preview import ScatteredCharge, forced_oms
    scattered = ScatteredCharge(charge_pe=np.full((1, 2), 1e-6), sigma_pe=np.full((1, 2), 1e-6))
    assert not forced_oms(np.array([9.]), scattered, direct_pe=np.zeros(1), r_min_m=3., threshold_pe=1.).any()
