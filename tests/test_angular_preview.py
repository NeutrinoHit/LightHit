"""Directional fluence moments against independent photon-ensemble averages."""
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('numba')
from lighthit.muon.angular_preview import (
    acceptance_polynomial, angular_histogram, axial_average, cubic_response, query_angular_groups)
from lighthit.muon.positive_fluence import (
    PositiveFluenceAtlas, endpoint_histogram, photon_endpoints)


@pytest.mark.parametrize('order', [1, 2])
@pytest.mark.parametrize('g', [0., .9])
def test_final_rays_are_unit_vectors(order, g):
    _, _, directions = photon_endpoints(count=1000, order=order, seed=19, g=g)
    np.testing.assert_allclose(np.linalg.norm(directions, axis=1), 1., atol=3e-15)


def test_acceptance_polynomial_is_the_legendre_series():
    alpha = np.array([2., -1., .5, .3])
    polynomial = acceptance_polynomial(alpha)
    c = np.linspace(-1., 1., 7)
    legendre = sum(alpha[l]*(2*l+1)/(4*np.pi)*np.polynomial.legendre.Legendre.basis(l)(c) for l in range(4))
    np.testing.assert_allclose(np.polynomial.polynomial.polyval(c, polynomial), legendre, rtol=1e-13)
    with pytest.raises(ValueError, match='degree <= 3'):
        acceptance_polynomial(np.ones(5))


def test_axial_average_equals_the_mean_over_the_meridian():
    # photons at random directions; their moments averaged over a rotation of the meridian
    rng = np.random.default_rng(3)
    rays = rng.normal(size=(50, 3)); rays /= np.linalg.norm(rays, axis=1)[:, None]
    angles = np.linspace(0., 2*np.pi, 64, endpoint=False)
    mean = np.zeros(10)
    for angle in angles:
        dr = np.cos(angle)*rays[:, 0]+np.sin(angle)*rays[:, 1]
        dz = rays[:, 2]
        mean += np.array([np.sum(dr**i*dz**j) for i, j in
                          [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]])
    mean /= len(angles)
    dz = rays[:, 2]
    row = np.array([np.sum(rays[:, 0]**i*dz**j) for i, j in
                    [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]])
    np.testing.assert_allclose(axial_average(row), mean, atol=1e-12)


@pytest.mark.parametrize('cosine', [.7, 1.])
def test_directional_histogram_preserves_scalar_counts_and_sampling_spread(cosine):
    xyz, orders, directions = photon_endpoints(count=2000, order=2, seed=21, g=.9)
    weights = .3**orders/.5**(orders-1)
    rho, z = np.linspace(0., 20., 17), np.linspace(-20., 20., 31)
    moments, squares = angular_histogram(xyz=xyz, directions=directions, weights=weights, cone_cos=cosine,
                                         scale=2., rho_edges=rho, z_edges=z)
    old, old_squares = endpoint_histogram(xyz=xyz, weights=weights, cone_cos=cosine, scale=2., rho_edges=rho,
                                          z_edges=z)
    np.testing.assert_array_equal(moments[..., 0], old)
    np.testing.assert_array_equal(squares, old_squares)


def test_cubic_contraction_equals_weighted_photon_acceptance_for_tilted_om():
    rng = np.random.default_rng(7)
    rays = rng.normal(size=(300, 3)); rays /= np.linalg.norm(rays, axis=1)[:, None]
    weights = rng.uniform(.1, 2., len(rays))
    # Every endpoint lies on +x; the local meridian directions are (ray_x, ray_z).
    xyz = np.tile([1., 0., 0.], (len(rays), 1))
    moments, _ = angular_histogram(xyz=xyz, directions=rays, weights=weights, cone_cos=1., scale=1.,
                                   rho_edges=np.array([0., 2.]), z_edges=np.array([-1., 1.]))
    polynomial = np.array([.5, .3, .1, .1])
    for look in np.vstack((np.eye(3), rng.normal(size=(12, 3)))):
        look = look / np.linalg.norm(look)
        reflected = rays.copy(); reflected[:, 1] *= -1
        expected = .5*np.dot(weights, np.polynomial.polynomial.polyval(rays@look, polynomial)
                             + np.polynomial.polynomial.polyval(reflected@look, polynomial))
        actual = cubic_response(row=moments[0, 0], radial=look[0], axial=look[2], azimuthal_squared=look[1]**2,
                                polynomial=polynomial)
        np.testing.assert_allclose(actual, expected, rtol=3e-15)


def directional_atlas():
    xyz = np.tile([1., 0., 0.], (2, 1))
    rays = np.array([[.6, 0., .8], [-.2, np.sqrt(.87), -.3]])
    row, _ = angular_histogram(xyz=xyz, directions=rays, weights=np.array([2., 1.]), cone_cos=1., scale=1.,
                               rho_edges=np.array([0., 2.]), z_edges=np.array([-2., 2.]))
    moments = np.broadcast_to(row[0, 0], (2, 2, 2, 2, 10)).copy()
    return PositiveFluenceAtlas(rho_edges_m=np.array([0., 1., 3.]), z_edges_m=np.array([-2., 0., 2.]),
                                beta_nodes=np.array([.8, 1.]), density=moments[..., 0].copy(),
                                sigma=np.zeros(moments.shape[:-1]), metadata={}, angular_moments=moments)


def test_lookup_uses_actual_orientation_and_is_invariant_under_rotation():
    atlas = directional_atlas()
    groups = SimpleNamespace(points=np.zeros((1, 3)), directions=np.array([[0., 0., 1.]]),
                             coefficient0=np.array([2.]), beta=np.array([.9]))
    detector = SimpleNamespace(positions_m=np.array([[1., 0., 0.], [1., 0., 0.]]),
        orientations=np.array([[0., 0., -1.], [0., 0., 1.]]), effective_area_m2=np.array([.1, .2]))
    # A(c) = 1 + .5 c.  z=0 is a histogram edge: use the same right cell as the scalar query.
    alpha = 4*np.pi*np.array([1., .5/3])
    result = query_angular_groups(atlas=atlas, groups=groups, detector=detector, alpha=alpha)
    np.testing.assert_allclose(result, [[.73, .73], [.94, .94]], atol=2e-15)
    rotation = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
    groups.directions = groups.directions@rotation.T
    detector.positions_m = detector.positions_m@rotation.T
    detector.orientations = detector.orientations@rotation.T
    np.testing.assert_allclose(query_angular_groups(atlas=atlas, groups=groups, detector=detector, alpha=alpha), result)


def test_selection_proposal_does_not_change_output_angular_charge(monkeypatch):
    from lighthit.muon import preview
    from lighthit.muon.preview import independent_preview
    # the optics and glass checks of the atlas are tested in test_receiver_contract
    monkeypatch.setattr(preview,'check_atlas_optics',lambda *args,**options:None)
    atlas=directional_atlas()
    proposal=PositiveFluenceAtlas(rho_edges_m=atlas.rho_edges_m, z_edges_m=atlas.z_edges_m,
                                  beta_nodes=atlas.beta_nodes, density=10*atlas.density,
                                  sigma=np.ones_like(atlas.sigma), metadata={})
    detector=SimpleNamespace(positions_m=np.array([[1.,0.,0.]]),orientations=np.array([[0.,0.,-1.]]),
        effective_area_m2=np.array([.1]))
    kernel=SimpleNamespace(detector=detector,config=SimpleNamespace(threshold_pe=.1,radial_range_m=(3.,300.)),
        acceptance=lambda:dict(alpha=4*np.pi*np.array([1.,.5/3])))
    source=SimpleNamespace(coefficient0=np.array([1.]),coefficient2=np.array([-1/.9**2]),beta=np.array([.9]),
        uid=np.array([0]),midpoints_m=np.zeros((1,3)),direction=np.array([[0.,0.,1.]]),length_m=np.array([.01]))
    plain=independent_preview(kernel,source,atlas)
    guarded=independent_preview(kernel,source,atlas,proposal=proposal)
    np.testing.assert_allclose(guarded.charge_components_pe,10*plain.charge_components_pe)
    np.testing.assert_array_equal(guarded.angular_scattered_pe,plain.angular_scattered_pe)


def test_isotropic_acceptance_and_axis_limit_match_scalar_fluence():
    atlas = directional_atlas()
    groups = SimpleNamespace(points=np.zeros((1, 3)), directions=np.array([[0., 0., 1.]]),
                             coefficient0=np.array([2.]), beta=np.array([.9]))
    detector = SimpleNamespace(positions_m=np.array([[1., 0., .5], [0., 0., .5], [0., 0., .5]]),
        orientations=np.array([[0., 0., -1.], [1., 0., 0.], [0., 1., 0.]]), effective_area_m2=np.ones(3))
    scalar, _ = atlas.points([1., 0., 0.], .5, .9)
    np.testing.assert_allclose(query_angular_groups(atlas=atlas, groups=groups, detector=detector, alpha=[4*np.pi]), 2*scalar)
    alpha = 4*np.pi*np.array([1., .5/3])
    actual = query_angular_groups(atlas=atlas, groups=groups, detector=detector, alpha=alpha)
    np.testing.assert_array_equal(actual[1], actual[2])


def test_angular_atlas_roundtrip_and_zeroth_moment_contract(tmp_path):
    atlas = directional_atlas()
    path = tmp_path/'directional.npz'
    atlas.save(path)
    restored = PositiveFluenceAtlas.load(path)
    np.testing.assert_array_equal(restored.angular_moments, atlas.angular_moments)
    atlas.angular_moments[..., 0] *= 2
    with pytest.raises(ValueError, match='arrival-direction moments'):
        PositiveFluenceAtlas(rho_edges_m=atlas.rho_edges_m, z_edges_m=atlas.z_edges_m, beta_nodes=atlas.beta_nodes,
                             density=atlas.density, sigma=atlas.sigma, metadata={},
                             angular_moments=atlas.angular_moments)


def test_lookups_are_the_same_on_one_thread_and_on_all():
    # the OMs run in parallel, each OM's sum over the groups in order: the bytes do not change
    import numba
    from lighthit.muon.preview import query_groups
    rng = np.random.default_rng(11)
    atlas = directional_atlas()
    groups = SimpleNamespace(points=rng.uniform(-1., 1., (300, 3)),
                             directions=np.tile([0., 0., 1.], (300, 1)),
                             coefficient0=rng.uniform(.5, 2., 300), beta=rng.uniform(.8, 1., 300),
                             radius=np.full(300, .1))
    receivers = rng.uniform(-2., 2., (37, 3))
    looks = rng.normal(size=(37, 3))
    detector = SimpleNamespace(positions_m=receivers, effective_area_m2=np.ones(37),
                               orientations=looks/np.linalg.norm(looks, axis=1)[:, None])
    alpha = 4*np.pi*np.array([1., .5/3])

    def lookups():
        estimate = query_groups(atlas, groups, receivers)
        return [*vars(estimate).values(),
                query_angular_groups(atlas=atlas, groups=groups, detector=detector, alpha=alpha)]

    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        one = lookups()
    finally:
        numba.set_num_threads(threads)
    for a, b in zip(one, lookups()):
        assert a.dtype == b.dtype and a.tobytes() == b.tobytes()


def test_a_negative_contracted_response_is_refused():
    # A(c) = 1 + 1.5 c on photons all along -z: the OM looking along +z gets 1 - 1.5 < 0
    atlas = directional_atlas()
    moments = atlas.angular_moments.copy()
    moments[..., :] = 0.
    moments[..., [0, 5]] = 1.
    moments[..., [2, 9]] = -1.
    atlas = PositiveFluenceAtlas(rho_edges_m=atlas.rho_edges_m, z_edges_m=atlas.z_edges_m,
                                 beta_nodes=atlas.beta_nodes, density=moments[..., 0].copy(),
                                 sigma=np.zeros(moments.shape[:-1]), metadata={}, angular_moments=moments)
    groups = SimpleNamespace(points=np.zeros((1, 3)), directions=np.array([[0., 0., 1.]]),
                             coefficient0=np.ones(1), beta=np.array([.9]))
    detector = SimpleNamespace(positions_m=np.array([[.5, 0., 0.5]]), orientations=np.array([[0., 0., -1.]]),
                               effective_area_m2=np.ones(1))
    with pytest.raises(ValueError, match='negative angular fluence response'):
        query_angular_groups(atlas=atlas, groups=groups, detector=detector, alpha=4*np.pi*np.array([1., .5]))
