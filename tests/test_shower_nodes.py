"""Axial nodes of an electromagnetic shower for order 0 (lighthit.shower_nodes)."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh
from lighthit.medium import C_VACUUM_M_PER_NS as C
from lighthit.shower_nodes import (NodeBasis, NodeConfig, component_light, shower_nodes,
                                   time_at_node)
from lighthit.vmf import legendre as vmf_legendre

AXIS = np.array([0.3, -0.2, 0.93]) / np.linalg.norm([0.3, -0.2, 0.93])
GROUP_INDEX = 1.37


def frame(d):
    u = np.cross(d, [1.0, 0.0, 0.0])
    u /= np.linalg.norm(u)
    return u, np.cross(d, u)


def sample_vmf(rng, kappa, axis):
    """Directions of vMF(kappa) about ``axis`` (inverse CDF of cos alpha, uniform azimuth)."""
    q = rng.uniform(size=len(kappa))
    cosine = 1.0 + np.log(q + (1.0 - q) * np.exp(-2.0 * kappa)) / kappa
    phi = rng.uniform(0.0, 2.0 * np.pi, len(kappa))
    u, v = frame(axis)
    sine = np.sqrt(np.clip(1.0 - cosine ** 2, 0.0, None))
    return cosine[:, None] * axis + sine[:, None] * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)


def synthetic_shower(size=6000, seed=3, basis=None):
    """Steps of a shower-like source: profile along AXIS, beta from the basis bins, directions
    from the bin's vMF mixture, a spread inside each step, times on the light front."""
    basis = basis or NodeBasis.load()
    rng = np.random.default_rng(seed)
    edges = np.asarray(basis.beta_edges)
    b = rng.integers(0, basis.bins, size)
    beta = np.minimum(rng.uniform(np.maximum(edges[b], 0.76), edges[b + 1]), 1.0)
    kappa = np.empty(size)
    for k in range(basis.bins):
        members = basis.components(k)
        pick = members[rng.choice(len(members), (b == k).sum(), p=np.asarray(basis.prior)[members])]
        kappa[b == k] = np.asarray(basis.kappa)[pick]
    direction = sample_vmf(rng, kappa, AXIS)
    s = rng.gamma(4.0, 0.5, size)
    u, v = frame(AXIS)
    middle = np.outer(s, AXIS) + rng.normal(0, 0.05, (size, 1)) * u + rng.normal(0, 0.05, (size, 1)) * v
    length = np.full(size, 0.01)
    photons = rng.uniform(0.5, 1.5, size) * 1e3
    start_ns = s / C - 0.5 * length / C + rng.exponential(0.05, size)
    return lh.SpectralLightElements(
        middle - 0.5 * length[:, None] * direction, direction, length, photons, -photons / beta ** 2, beta,
        start_ns, start_ns + length / (beta * C), np.arange(size), np.zeros(size, int), 1.35,
        None, "spectral", rng.uniform(5.0, 500.0, size))


def light(elements):
    return elements.coefficient0 + elements.coefficient2 / elements.reference_phase_index ** 2


def test_packaged_basis_and_its_checks():
    basis = NodeBasis.load()
    assert basis.bins == 7 and len(basis.bin) == 13
    assert "Geant4" in basis.provenance
    with pytest.raises(ValueError, match="priors"):
        replace(basis, prior=tuple(0.9 * p for p in basis.prior))
    with pytest.raises(ValueError, match="bin"):
        replace(basis, beta=(0.95,) + basis.beta[1:])


def test_vmf_legendre_is_the_mean_legendre_of_the_vmf():
    c = np.linspace(-1, 1, 200001)
    for kappa in (0.5, 5.0, 500.0):
        density = np.exp(kappa * (c - 1))
        for ell, value in enumerate(vmf_legendre(kappa, 5)):
            p = np.polynomial.legendre.Legendre.basis(ell)(c)
            assert value == pytest.approx(np.trapezoid(p * density, c) / np.trapezoid(density, c), abs=1e-6)
    np.testing.assert_array_equal(vmf_legendre(np.inf, 4), np.ones(5))
    huge = vmf_legendre(1e12, 20)
    assert np.all(np.isfinite(huge)) and huge[20] == pytest.approx(np.exp(-210 / 1e12), rel=1e-12)


def test_light_is_kept_and_the_nodes_follow_the_directions():
    steps = synthetic_shower()
    nodes, info = shower_nodes(steps, group_index=GROUP_INDEX)
    assert info["kept_steps"] == 0 and info["nodes"] < len(steps) / 10
    assert light(nodes).sum() == pytest.approx(light(steps).sum(), rel=1e-12)
    # the mean direction cosine about the axis: steps (spread inside) against nodes
    a = vmf_legendre(steps.direction_kappa, 1)[1] * (steps.direction @ AXIS)
    b = vmf_legendre(nodes.direction_kappa, 1)[1] * (nodes.direction @ AXIS)
    assert (light(nodes) @ b) / light(nodes).sum() == pytest.approx((light(steps) @ a) / light(steps).sum(),
                                                                     rel=0.01)
    np.testing.assert_allclose(info["axis"]["direction"], AXIS, atol=0.01)


def test_late_off_axis_and_dim_steps_stay_steps():
    steps = synthetic_shower(size=3000)
    u, _ = frame(AXIS)
    late = replace(steps.subset(np.arange(len(steps)) < 3), start_ns=steps.start_ns[:3] + 50.0,
                   end_ns=steps.end_ns[:3] + 50.0)
    far = replace(steps.subset(np.arange(len(steps)) < 2), start_m=steps.start_m[:2] + 3.0 * u)
    dim = replace(steps.subset(np.arange(len(steps)) < 1), beta=np.array([0.73]),
                  coefficient2=-steps.coefficient0[:1] / 0.73 ** 2)
    source = lh.SpectralLightElements.joined(steps, late, far, dim)
    nodes, info = shower_nodes(source, group_index=GROUP_INDEX)
    assert info["kept_steps"] == 6 and info["kept_late"] >= 3 and info["kept_below_reference"] == 1
    kept = nodes.subset(nodes.length_m < NodeConfig().slice_m)
    assert len(kept) == 6
    assert np.isin(late.start_ns, kept.start_ns).all() and np.isin(far.start_m[:, 0], kept.start_m[:, 0]).all()
    assert light(nodes).sum() == pytest.approx(light(source).sum(), rel=1e-12)


def test_steps_near_a_receiver_stay_steps():
    steps = synthetic_shower(size=3000)
    receiver = 2.0 * AXIS
    nodes, info = shower_nodes(steps, group_index=GROUP_INDEX, receivers_m=[receiver])
    near = np.linalg.norm(steps.midpoints_m - receiver, axis=1) < NodeConfig().near_receiver_m
    assert info["kept_near_receiver"] == near.sum() > 0
    kept = nodes.subset(nodes.length_m < NodeConfig().slice_m)
    np.testing.assert_array_equal(np.sort(kept.start_ns), np.sort(steps.start_ns[near]))
    assert light(nodes).sum() == pytest.approx(light(steps).sum(), rel=1e-12)


def test_order0_of_the_nodes_matches_the_steps():
    pytest.importorskip("numba")
    from lighthit.direct_ring import RingConfig, direct_ring
    from test_direct_ring import kernel_with

    steps = synthetic_shower(size=40000)
    nodes, _ = shower_nodes(steps, group_index=GROUP_INDEX)
    u, v = frame(AXIS)
    positions, centre = [], 2.0 * AXIS
    for radius in (15.0, 25.0, 40.0):
        for theta in np.radians([0, 30, 60, 90, 120, 150]):
            for phi in np.radians([0, 120, 240]):
                to = np.cos(theta) * AXIS + np.sin(theta) * (np.cos(phi) * u + np.sin(phi) * v)
                positions.append(centre + radius * to)
    positions = np.array(positions)
    kernel = kernel_with(positions, np.tile([0.0, 0.0, -1.0], (len(positions), 1)))
    edges = kernel.config.relative_time_edges_ns
    origins = np.linalg.norm(positions, axis=1) * GROUP_INDEX / C - 10.0
    ring = RingConfig(pair_tolerance_pe=0.0)
    q_steps, b_steps, _ = direct_ring(kernel, steps, origins, edges, config=ring)
    q_nodes, b_nodes, _ = direct_ring(kernel, nodes, origins, edges, config=ring)
    assert q_nodes.sum() == pytest.approx(q_steps.sum(), rel=0.02)
    # the nodes are symmetric about the axis, a finite set of steps is not: compare the
    # sums over the three azimuths of each (radius, polar angle)
    ring_sum = lambda x: x.reshape((-1, 3) + x.shape[1:]).sum(axis=1)
    q_steps, q_nodes, b_steps, b_nodes = map(ring_sum, (q_steps, q_nodes, b_steps, b_nodes))
    assert np.max(np.abs(q_nodes / q_steps - 1)) < 0.05
    centre_bins = 0.5 * (edges[1:] + edges[:-1])
    mean = lambda b: (b @ centre_bins) / b.sum(axis=1)
    assert np.max(np.abs(mean(b_nodes) - mean(b_steps))) < 0.4  # backward: few wide steps


def test_nodes_need_the_direct_ring():
    from lighthit.shower.api import ShowerConfig
    with pytest.raises(ValueError, match="nodes"):
        ShowerConfig(direct="first-entry", cells=None, nodes=NodeConfig())


def test_vmf_legendre_matches_the_bessel_ratios():
    from scipy.special import ive
    kappa = np.geomspace(1e-6, 1e5, 2000)
    for degree in (1, 5, 20):
        ell = np.arange(degree + 1)[:, None]
        np.testing.assert_allclose(vmf_legendre(kappa, degree), ive(ell + 0.5, kappa) / ive(0.5, kappa),
                                   rtol=0, atol=1e-13)


def test_time_at_node_on_and_below_the_cone():
    """t_e = t_mid - (n_g / c) cos(theta_c) (d . u), cos(theta_c) = min(1 / (beta n), 1)."""
    d = np.array([[0.3, -0.4, 2.0], [0.3, -0.4, 2.0]])
    u = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]])
    beta = np.array([0.9, 0.7])                     # 0.7 * 1.35 < 1: below the threshold
    t_e = time_at_node(np.array([5.0, 5.0]), d, u, beta, n_phase=1.35, n_group=1.4)
    expected = 5.0 - 1.4 / C * np.array([1.0 / (0.9 * 1.35), 1.0]) * 2.0
    np.testing.assert_allclose(t_e, expected, rtol=0, atol=1e-13)


def test_component_light_recovers_an_exact_mixture():
    """Moments of a known mixture, M_l = sum_j pi_j A_l(kappa_j), give back pi."""
    kappa = np.array([3.0, 40.0, 900.0])
    pi = np.array([[0.2, 0.5, 0.3], [0.0, 1.5, 0.5]])
    coefficients = vmf_legendre(kappa, 20)           # (21, 3)
    moments = pi @ coefficients.T                    # (2, 21)
    fitted = component_light(moments, coefficients, light_row_weight=1e3)
    np.testing.assert_allclose(fitted, pi, rtol=0, atol=1e-9)
    np.testing.assert_allclose(fitted.sum(axis=1), moments[:, 0], rtol=1e-14)
