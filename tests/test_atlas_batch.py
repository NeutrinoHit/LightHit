"""Many-pair atlas time queries against the scalar queries, pair by pair."""
import json
import hashlib
import numpy as np
import pytest

pytest.importorskip('numba')
from lighthit.muon.track_first_atlas import TrackFirstAtlas, orientation_nodes
from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas
from lighthit.muon.track_ge2_primitive import build_track_ge2_orientation_row, look_polynomials, orientation_basis_looks


def random_first_atlas(seed=3, causal=False, nt=40):
    rng = np.random.default_rng(seed)
    _, powers, _ = orientation_nodes()
    radii = np.array([2., 3., 5., 8.]); x = np.linspace(-3., 3., 13); t = np.linspace(-4. if not causal else 0., 25., nt)
    amplitude = np.r_[1., .05*rng.uniform(-1, 1, 9)]
    spatial = np.cumsum(rng.uniform(.5, 1.5, len(x))); spatial -= spatial[0]
    q = np.exp(-.1*radii[:, None, None])*spatial[None, :, None]*amplitude*(1+.1*rng.uniform(size=(len(radii), 1, 1)))
    right = q[:, -1:, :]-q
    cdf = np.cumsum(rng.uniform(0, 1, (len(radii), 1, len(t))), axis=2)*np.ones((1, len(x), 1))
    cdf = (cdf-cdf[..., :1])/(cdf[..., -1:]-cdf[..., :1])
    c = q[:, :, None, :]*cdf[..., None]
    cr = right[:, :, None, :]*cdf[..., None]
    return TrackFirstAtlas(radii_m=radii, x_edges=x, time_over_rho_edges=t, powers=powers, charge_left=q,
                           charge_right=right, cdf_left=c, cdf_right=cr,
                           metadata={'beta': 1., 'speed_m_per_ns': .3, 'causal_zero_before_tau0': causal})


def random_looks(rng, n):
    v = rng.normal(size=(n, 3))
    return v/np.linalg.norm(v, axis=1)[:, None]


@pytest.mark.parametrize('causal,origin', [(False, 0.), (True, .4)])
def test_first_query_many_matches_scalar(causal, origin):
    atlas = random_first_atlas(causal=causal); rng = np.random.default_rng(7)
    n = 300
    rho = rng.uniform(1.5, 8.5, n); look = random_looks(rng, n)
    lo = rho*rng.uniform(-3.2, 2.5, n); hi = lo+rho*rng.uniform(0, 2., n)
    edges = np.linspace(-2., 30., 41); shift = rng.uniform(-3, 8, n); density = rng.uniform(0, 2, n)
    q, b, ok = atlas.query_many(rho, look, lo, hi, edges, shift, coefficient0_per_m=density,
                                radial_time_origin_ns=origin)
    accepted = 0
    for p in range(n):
        try:
            qs, bs = atlas.query(rho[p], look[p], lo[p], hi[p], edges-shift[p], coefficient0_per_m=density[p],
                                 radial_time_origin_ns=origin)
        except ValueError:
            assert not ok[p]
            continue
        accepted += 1
        assert ok[p]
        np.testing.assert_allclose(q[p], qs, rtol=1e-13, atol=1e-300)
        np.testing.assert_allclose(b[p], bs, rtol=1e-12, atol=1e-13*max(qs, 1e-300))
    assert 50 < accepted < n
    assert not q[~ok].any() and not b[~ok].any()


def make_ge2_atlas(tmp_path, front=0.):
    omega = np.array([0., .1, .25, .4]); rows = []
    looks = orientation_basis_looks()
    for i, rho in enumerate([4., 5., 6., 7., 8.]):
        edges = np.linspace(-10, 10, 21)
        def evaluator(u, rho=rho):
            angular = look_polynomials(looks)@np.arange(1, 11)
            shape = np.exp(-((u/rho)**2))[None, :, None]*np.exp(1j*omega*u[:, None]*.2)[None]
            return (angular[:, None, None]*shape).astype(complex)
        row = build_track_ge2_orientation_row(evaluator, edges, omega, order=8)
        np.savez(tmp_path/f'full{i}.npz', edges_m=edges, integrated_coefficients=row.integrated_coefficients, prefix=row.prefix)
        n = len(omega)
        np.savez(tmp_path/f'charge{i}.npz', edges_m=edges,
                 integrated_coefficients=row.integrated_coefficients.reshape(20, 9, 10, n)[..., 0].real,
                 prefix=row.prefix.reshape(21, 10, n)[..., 0].real)
        rows.append(dict(impact_m=rho, file=f'full{i}.npz', charge_file=f'charge{i}.npz', normalization=1.+.1*i,
                         sha256=hashlib.sha256((tmp_path/f'full{i}.npz').read_bytes()).hexdigest(),
                         charge_sha256=hashlib.sha256((tmp_path/f'charge{i}.npz').read_bytes()).hexdigest()))
    validation = [dict(low_m=4., high_m=6., passed=True), dict(low_m=6., high_m=8., passed=True, backward_passed=False)]
    manifest = dict(schema='lighthit/track-ge2-disk-atlas/1', status='complete', validation=validation,
                    metadata={'clock_ns_per_m': 1/.299792458, 'radius_window_m': [3., 12.]},
                    omega_per_ns=omega.tolist(), front_ns_per_m=front, rows=rows)
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    return DiskTrackGe2Atlas(tmp_path)


def test_ge2_supported_many_matches_scalar(tmp_path):
    atlas = make_ge2_atlas(tmp_path); rng = np.random.default_rng(1)
    rho = np.r_[rng.uniform(3.5, 8.5, 200), atlas.impact_nodes_m]; a = rng.uniform(-3, 3, len(rho))
    for charge_only in (False, True):
        many = atlas.query_supported_many(rho, a, a-1, charge_only=charge_only)
        scalar = [atlas.query_supported(r, x, x-1, charge_only=charge_only) for r, x in zip(rho, a)]
        np.testing.assert_array_equal(many, scalar)


@pytest.mark.parametrize('alignment,front', [('scaled', 0.), ('scaled', 3.1), ('front', 3.1), ('raw', 3.1)])
def test_ge2_segment_many_matches_scalar(tmp_path, alignment, front):
    atlas = make_ge2_atlas(tmp_path, front); rng = np.random.default_rng(5)
    n = 120
    rho = rng.uniform(4., 6., n); look = random_looks(rng, n)
    b = rng.uniform(-9, 6, n); a = b+rng.uniform(0, 4, n)
    closest = rng.uniform(-20, 20, n); density = rng.uniform(0, 3, n)
    many = atlas.segment_many(rho, look, a, b, closest_time_ns=closest, coefficient0_per_m=density, alignment=alignment)
    scalar = np.array([atlas.segment(r, l, x, y, alignment=alignment, closest_time_ns=c, coefficient0_per_m=d)
                       for r, l, x, y, c, d in zip(rho, look, a, b, closest, density)])
    scale = np.abs(scalar).max()
    np.testing.assert_allclose(many, scalar, rtol=1e-12, atol=1e-13*scale)


def test_ge2_monomials_equal_the_look_polynomials_of_the_primitive():
    from lighthit.muon._atlas_batch_numba import GE2_MONOMIALS, _ge2_look_monomials
    look = np.array([.6, 0., .8])
    angular = np.empty(GE2_MONOMIALS)
    _ge2_look_monomials(look[0], look[2], angular)
    np.testing.assert_allclose(angular, look_polynomials(look), rtol=1e-15)


def test_front_time_is_continuous_at_the_stationary_point_and_minimal_beyond_it():
    from lighthit.muon._atlas_batch_numba import _front_at
    kappa, phi, radius = 3.3, .5, 4.
    slowness = np.hypot(kappa, phi)
    u_star = radius * kappa / phi
    args = dict(radius=radius, lo=-1e3, hi=1e3, clock=kappa, front=phi, slowness=slowness)
    np.testing.assert_allclose(_front_at(u=u_star * (1 - 1e-9), **args), radius * phi, rtol=1e-12)
    assert _front_at(u=u_star * 3, **args) == radius * phi
    # the branch before the stationary point decreases towards it
    assert _front_at(u=0., **args) > _front_at(u=u_star / 2, **args) > radius * phi
    assert _front_at(u=1e9, **args) == radius * phi


def test_prefix_difference_takes_the_side_that_cancels_less():
    from lighthit.muon._atlas_batch_numba import _prefix_difference
    assert _prefix_difference(1., 3., 100., 98.) == 2.
    assert _prefix_difference(100., 103., 5., 2.) == 3.


def test_radial_mix_returns_the_nodes_at_w_zero_and_one():
    from lighthit.muon._atlas_batch_numba import _mix_radial_nodes
    a = np.array([2., 8.]); v = np.array([3., 5.])
    np.testing.assert_allclose(_mix_radial_nodes(0., a, v), 3.)
    np.testing.assert_allclose(_mix_radial_nodes(1., a, v), 5.)
    np.testing.assert_allclose(_mix_radial_nodes(.5, a, v), 4. * (.5 * 3 / 2 + .5 * 5 / 8))


def test_source_range_is_clipped_within_roundoff_and_refused_beyond_it():
    from lighthit.muon._atlas_batch_numba import _source_cells
    x_edges = np.linspace(-3., 3., 13)
    cells = np.empty(2, np.int64); fractions = np.empty(2)
    assert _source_cells(-3. * 2., 1. * 2., 2., x_edges, cells, fractions)
    assert cells.tolist() == [0, 8] and fractions.tolist() == [0., 0.]
    assert _source_cells(-6. * (1 + 1e-15), 6., 2., x_edges, cells, fractions)
    assert cells.tolist() == [0, 11] and fractions[1] == 1.
    assert not _source_cells(-8., 2., 2., x_edges, cells, fractions)
    assert not _source_cells(2., -2., 2., x_edges, cells, fractions)
    assert not _source_cells(np.nan, 2., 2., x_edges, cells, fractions)
