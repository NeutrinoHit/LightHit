"""Direct-ring order 0 (lighthit.direct_ring) and emission cells (lighthit.emission_cells)."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")
from lighthit.ballistic_interval import first_entry_ballistic  # noqa: E402
from lighthit.direct_ring import RingConfig, direct_ring, ring_tables  # noqa: E402
from lighthit.emission_cells import EmissionCells, merge  # noqa: E402


def medium():
    return lh.SpectralMedium([350., 450., 610.], [0.06, 0.03, 0.09], [0.03, 0.02, 0.01],
                             [1.352, 1.341, 1.333], [1.40, 1.37, 1.35], g=0.9)


def kernel_with(positions, orientations, identifiers=None):
    detector = lh.DetectorArray(
        positions, orientations, 0.15, lambda c: 0.3 + 0.7 * np.clip((np.asarray(c) + 1) / 2, 0, 1),
        lambda w: 0.2 + 0.1 * np.sin(np.asarray(w, float) / 40.),
        receiver_surface=lh.SphereSurface(0.216), identifiers=identifiers or {})
    return lh.TransportKernel(medium(), detector, lh.KernelConfig(
        omega_per_ns=np.array([0.]), acceptance_degree=6, threshold_pe=0.,
        relative_time_edges_ns=np.arange(-20., 300., 5.)))


def step(position, direction, beta=1.0, length=1e-3, photons=1e4):
    d = np.asarray(direction, float) / np.linalg.norm(direction)
    return lh.SpectralLightElements(
        np.asarray(position, float)[None] - 0.5 * length * d[None], d[None], np.array([length]),
        np.array([photons]), np.array([-photons / beta ** 2]), np.array([beta]), np.zeros(1),
        np.array([length / (beta * 0.299792458)]), np.zeros(1, int), np.zeros(1, int),
        cone_model="spectral")


@pytest.mark.parametrize("distance,beta", [(20.0, 1.0), (60.0, 1.0), (40.0, 0.95)])
def test_ring_matches_first_entry_across_the_cone(distance, beta):
    kernel = kernel_with([[0., 0., 0.]], [[0., 0., -1.]])
    n = kernel.medium.sample(np.array([350., 610.]))["phase_index"]
    theta = np.arccos(1 / (beta * n))
    ring, exact = [], []
    for alpha in np.linspace(theta.min() - 0.01, theta.max() + 0.01, 41):
        to_om = np.array([0., 0., 1.])                       # source below the OM
        d = np.cos(alpha) * to_om + np.sin(alpha) * np.array([1., 0., 0.])
        source = step(-distance * to_om, d, beta)
        exact.append(first_entry_ballistic(kernel, source).charge_pe[0])
        ring.append(direct_ring(kernel, source, np.zeros(1), kernel.config.relative_time_edges_ns,
                                config=RingConfig(pair_tolerance_pe=0.0))[0][0])
    ring, exact = np.array(ring), np.array(exact)
    assert abs(ring.sum() / exact.sum() - 1) < 2e-3
    bright = exact > 0.1 * exact.max()
    assert np.max(np.abs(ring[bright] / exact[bright] - 1)) < 0.03


def test_string_search_equals_testing_every_om():
    rng = np.random.default_rng(4)
    strings = rng.uniform(-60, 60, size=(6, 2))
    positions = np.array([[x + rng.normal(0, 0.5), y + rng.normal(0, 0.5), z]
                          for x, y in strings for z in np.arange(-100., 101., 15.)])
    ids = {"string_id": np.repeat(np.arange(len(strings)), len(positions) // len(strings))}
    with_strings = kernel_with(positions, np.tile([0., 0., -1.], (len(positions), 1)), ids)
    every_om = kernel_with(positions, np.tile([0., 0., -1.], (len(positions), 1)))
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([3., -2., 5.], [0.3, 0.2, 0.93], 0.),
                                         charged_track_length_m=20., elements=60, seed=2)
    source = replace(shower.elements, cone_model="spectral")
    edges = with_strings.config.relative_time_edges_ns
    origins = np.zeros(len(positions))
    a = direct_ring(with_strings, source, origins, edges, config=RingConfig(pair_tolerance_pe=0.0))
    b = direct_ring(every_om, source, origins, edges, config=RingConfig(pair_tolerance_pe=0.0))
    assert ring_tables(every_om, RingConfig()).s_count.max() == 1
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    assert a[0].sum() > 0


def test_bins_hold_the_charge_and_chunks_do_not_change_it():
    kernel = kernel_with([[0., 0., 0.], [5., 0., 0.]], [[0., 0., -1.], [0., 0., -1.]])
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([0., 0., -30.], [0., 0.1, 1.], 0.),
                                         charged_track_length_m=10., elements=40, seed=5)
    source = replace(shower.elements, cone_model="spectral")
    edges = np.arange(-1000., 1000., 5.)
    q1, b1, _ = direct_ring(kernel, source, np.zeros(2), edges, config=RingConfig(chunks=1))
    q7, b7, _ = direct_ring(kernel, source, np.zeros(2), edges, config=RingConfig(chunks=7))
    np.testing.assert_allclose(b1.sum(axis=1), q1, rtol=1e-12)
    np.testing.assert_allclose(q7, q1, rtol=1e-12)


def test_cells_keep_the_spectrum_and_mean_direction():
    shower = lh.SyntheticShower.gaussian(lh.SourcePose([0., 0., 0.], [0.3, 0.2, 0.93], 0.),
                                         charged_track_length_m=200., elements=4000, seed=7)
    e = shower.elements
    merged, info = merge(e, EmissionCells(min_fraction=1e-3))
    assert info["cells"] < len(e) and sum(info["per_level"]) == info["cells"]
    np.testing.assert_allclose(merged.coefficient0.sum(), e.coefficient0.sum(), rtol=1e-12)
    np.testing.assert_allclose(merged.coefficient2.sum(), e.coefficient2.sum(), rtol=1e-12)
    mean = lambda x: np.sum(x.coefficient0[:, None] * x.direction, axis=0) / x.coefficient0.sum()
    np.testing.assert_allclose(mean(merged), mean(e), atol=1e-3)


def test_ring_and_cells_are_the_default():
    from lighthit.shower import ShowerConfig
    default = ShowerConfig()
    assert default.direct == "ring" and default.cells == EmissionCells()
    with pytest.raises(ValueError):
        ShowerConfig(direct="first-entry")             # cells need the ring order 0
    assert ShowerConfig(direct="first-entry", cells=None).cells is None


def test_cells_carry_the_spread_inside_the_steps():
    """One step whose chord is shorter than its path: the stencil of its cell holds the
    von Mises-Fisher moments of the spread (mean r' d, transverse second moment r'/kappa)."""
    from lighthit.emission_cells import cell_sums, merge_sums
    from lighthit.g4_source import STEP_SPREAD
    from lighthit.vmf import moments
    d = np.array([[0.3, -0.2, 0.93]]) / np.linalg.norm([0.3, -0.2, 0.93])
    ratio = np.array([0.97])
    step = lh.SpectralLightElements(np.zeros((1, 3)), d, np.array([0.01]), np.array([1.0]),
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


def test_sampled_peak_of_the_spread_cone_is_within_the_margin():
    """The peak of the cone's direction density, sampled at PEAK_SAMPLES_SIGMA about the cone
    and multiplied by spread_peak_margin, bounds the density everywhere."""
    from lighthit import vmf
    from lighthit._direct_ring_numba import PEAK_SAMPLES_SIGMA, _vmf_ring
    margin = RingConfig().spread_peak_margin
    for kappa in np.geomspace(0.5, 1e5, 12):
        sigma = np.sqrt(vmf.moments(kappa)[1])
        for theta in np.linspace(0.05, 1.4, 8):
            sampled = max(_vmf_ring(kappa, min(max(theta + f * sigma, 0.0), np.pi), theta)
                          for f in PEAK_SAMPLES_SIGMA)
            alpha = np.linspace(max(theta - 6 * sigma, 0.0), min(theta + 6 * sigma, np.pi), 2001)
            peak = max(_vmf_ring(kappa, a, theta) for a in alpha)
            assert peak <= margin * sampled
