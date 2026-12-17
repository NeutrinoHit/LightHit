"""Finite-segment primitive invariants, including tiny remote positive tails."""
import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon.positive_fluence import (
    PositiveFluenceAtlas, cell_volumes_m3, endpoint_histogram, henyey_greenstein_cosine, path_weights,
    photon_endpoints, scattered_direction, z_prefixes)


def atlas(z_edges=None, profile=None):
    z_edges = np.asarray([-5., -2., 0., 1., 4., 9.] if z_edges is None else z_edges)
    profile = np.asarray([.2, 1., 3., .4, .01] if profile is None else profile)
    # Distinct beta, order and radial factors exercise all interpolation lanes.
    density = (np.array([1., 2.])[:, None, None, None]
               * np.array([1., 7.])[None, :, None, None]
               * np.array([1., 3., 2.])[None, None, :, None]
               * profile[None, None, None, :])
    return PositiveFluenceAtlas(rho_edges_m=np.array([0., 1., 3., 6.]), z_edges_m=z_edges,
                                beta_nodes=np.array([.8, 1.]), density=density, sigma=np.zeros_like(density),
                                metadata={})


def test_primitive_matches_independent_cell_overlap_integral():
    a = atlas()
    lo, hi = -3.3, 6.2
    value, outside = a.segments(rho=a.rho_nodes[1], z_low=lo, z_high=hi, beta=.9)
    overlaps = np.maximum(0., np.minimum(hi, a.z_edges_m[1:])
                          - np.maximum(lo, a.z_edges_m[:-1]))
    expected = ((a.density[0, :, 1] + a.density[1, :, 1])/2) @ overlaps
    np.testing.assert_allclose(value[0], expected, rtol=3e-15)
    assert not outside[0]


def test_segment_additivity_positivity_and_zero_length():
    a = atlas()
    rho = np.linspace(.01, a.rho_nodes[-1], 101)
    beta = np.linspace(.8, 1., 101)
    whole, flags = a.segments(rho=rho, z_low=-4.7, z_high=8.5, beta=beta)
    first, _ = a.segments(rho=rho, z_low=-4.7, z_high=-.3, beta=beta)
    last, _ = a.segments(rho=rho, z_low=-.3, z_high=8.5, beta=beta)
    np.testing.assert_allclose(first+last, whole, rtol=4e-15)
    assert np.all(whole > 0) and not np.any(flags)
    zero, _ = a.segments(rho=rho, z_low=.7, z_high=.7, beta=beta)
    np.testing.assert_array_equal(zero, 0.)


def test_right_tail_avoids_saturated_left_prefix_cancellation():
    a = atlas(np.array([-2., 0., 1., 2., 3.]), np.array([1e20, 1., 1e-12, 2e-12]))
    assert a.left[0, 0, 0, -1] - a.left[0, 0, 0, -2] == 0.
    value, outside = a.segments(rho=a.rho_nodes[0], z_low=2.1, z_high=2.9, beta=.8)
    np.testing.assert_allclose(value[0], [1.6e-12, 1.12e-11], rtol=2e-15)
    assert not outside[0]


def test_left_tail_avoids_saturated_right_prefix_cancellation():
    a = atlas(np.array([-3., -2., -1., 0., 2.]), np.array([2e-12, 1e-12, 1., 1e20]))
    value, outside = a.segments(rho=a.rho_nodes[0], z_low=-2.9, z_high=-2.1, beta=.8)
    np.testing.assert_allclose(value[0], [1.6e-12, 1.12e-11], rtol=2e-15)
    assert not outside[0]


def test_outside_queries_are_explicit_and_clipped_not_certified_zero():
    a = atlas()
    rho = [a.rho_nodes[0], a.rho_nodes[-1]+.1, -1., a.rho_nodes[0]]
    value, outside = a.segments(rho=rho, z_low=[-100., -1., -1., -1.], z_high=[100., 1., 1., 1.],
                                beta=[.9, .9, .9, 1.1])
    assert outside.tolist() == [True, True, True, True]
    inside, _ = a.segments(rho=rho[0], z_low=a.z_edges_m[0], z_high=a.z_edges_m[-1], beta=.9)
    np.testing.assert_allclose(value[0], inside[0])
    np.testing.assert_array_equal(value[1:3], 0.)
    assert np.all(value[3] > 0)  # Clamped beta is also flagged, not silently trusted.


def test_histogram_retains_weight_and_weight_squared():
    xyz = np.array([[.3, .4, .1], [.6, .8, .2], [0., 1., -2.]])
    counts, squares = endpoint_histogram(xyz=xyz, weights=np.array([2., 3., 5.]), cone_cos=1., scale=1.,
                                         rho_edges=np.array([0., 2.]), z_edges=np.array([-3., 0., 3.]))
    np.testing.assert_array_equal(counts, [[5., 5.]])
    np.testing.assert_array_equal(squares, [[25., 13.]])


def test_atlas_rejects_nonfinite_metadata(tmp_path):
    a = atlas()
    a.metadata['condition'] = np.inf
    with pytest.raises(ValueError, match='JSON'):
        a.save(tmp_path / 'invalid.npz')


def test_rejects_negative_density_and_preserves_roundtrip(tmp_path):
    a = atlas()
    path = tmp_path/'atlas.npz'
    a.save(path)
    b = PositiveFluenceAtlas.load(path)
    np.testing.assert_array_equal(a.segments(rho=2., z_low=-3., z_high=4., beta=.91)[0],
                                  b.segments(rho=2., z_low=-3., z_high=4., beta=.91)[0])
    a.density[0, 0, 0, 0] = -1.
    with pytest.raises(ValueError, match='positive atlas'):
        PositiveFluenceAtlas(rho_edges_m=a.rho_edges_m, z_edges_m=a.z_edges_m, beta_nodes=a.beta_nodes,
                             density=a.density, sigma=a.sigma, metadata={})


@pytest.mark.parametrize('g', [0., .5, .9, -.4])
def test_henyey_greenstein_mean_cosine_is_g(g):
    # the mean of cos(theta) over u in (0, 1) by the midpoint rule
    u = (np.arange(200000)+.5)/200000
    mean = np.mean(np.vectorize(henyey_greenstein_cosine)(g, u))
    np.testing.assert_allclose(mean, g, atol=2e-4)


def test_scattered_direction_keeps_the_angle_and_the_unit_length():
    rng = np.random.default_rng(5)
    for s in np.vstack((rng.normal(size=(20, 3)), [[0., 0., 1.], [0., .1, -.995]])):
        s = s/np.linalg.norm(s)
        cos_theta, phi = rng.uniform(-1., 1.), rng.uniform(0., 2*np.pi)
        new = np.array(scattered_direction(*s, cos_theta, phi))
        np.testing.assert_allclose(np.linalg.norm(new), 1., atol=1e-14)
        np.testing.assert_allclose(new @ s, cos_theta, atol=1e-14)


def test_one_scattering_moves_the_endpoint_by_one_plus_g_mean_free_paths():
    # first flight Exp(1) along z, second along a direction with <cos> = g
    g = .9
    xyz, scatterings, _ = photon_endpoints(count=200000, order=1, seed=11, g=g)
    assert np.all(scatterings == 1)
    error = 4*xyz.std(axis=0)/np.sqrt(len(xyz))
    assert np.all(np.abs(xyz.mean(axis=0)-[0., 0., 1+g]) < error)


def test_path_weights_give_the_collision_mass_of_each_order():
    # int Phi_1 dV = p/mu_t and int Phi_>=2 dV = sum_n>=2 p^n/mu_t = p^2/mu_a
    albedo, extinction = .3, .1
    absorption = extinction*(1-albedo)
    _, first, _ = photon_endpoints(count=1000, order=1, seed=1, g=.9)
    np.testing.assert_allclose(path_weights(first, order=1, albedo=albedo, extinction_per_m=extinction),
                               albedo/extinction)
    _, scatterings, _ = photon_endpoints(count=400000, order=2, seed=2, g=.9)
    assert scatterings.min() == 2
    w = path_weights(scatterings, order=2, albedo=albedo, extinction_per_m=extinction)
    assert abs(w.mean()-albedo**2/absorption) < 4*w.std()/np.sqrt(len(w))


def test_cell_volumes_and_prefixes():
    rho, z = np.array([0., 1., 3.]), np.array([-1., 0., 2.])
    np.testing.assert_allclose(cell_volumes_m3(rho, z), np.pi*np.array([[1., 2.], [8., 16.]]))
    density = np.array([[1., 2.], [3., 4.]])
    left, right = z_prefixes(density, z)
    np.testing.assert_allclose(left[:, -1], right[:, 0])
    np.testing.assert_allclose(left[:, -1], density @ np.diff(z))
