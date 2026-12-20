"""Constant panel densities agree with the general cubic CDF integrator."""
import numpy as np
import pytest
from lighthit._receiver_geometry_lookup import (fold_linear_moments, fold_weighted_pencil, moment_profile,
                                                pencil_path)
from lighthit._receiver_geometry_fold import fold_coefficients


@pytest.mark.parametrize('mu',[0.,.03,.3])
def test_linear_density_fold_matches_general_integrator(mu):
    rng=np.random.default_rng(421)
    path=3.+np.r_[0.,np.geomspace(1e-6,300.,70)]
    moments=np.vstack((np.zeros((1,10)),np.cumsum(rng.normal(size=(len(path)-1,10)),axis=0)))
    coefficients=np.zeros((4,len(path)-1,10))
    coefficients[2]=np.diff(moments,axis=0)/np.diff(path)[:,None];coefficients[3]=moments[:-1]
    edges=np.r_[-10.,path/.22,np.linspace(0.,1500.,117)]
    before=fold_coefficients(path=path,coeff=coefficients,extinction_per_m=mu,scattering_per_m=.02,
        speed_m_per_ns=.22,edges=edges,clock_width=0.)
    after=fold_linear_moments(path_m=path,moments=moments,extinction_per_m=mu,scattering_per_m=.02,
        speed_m_per_ns=.22,edges=edges)
    np.testing.assert_allclose(after.charge,before.charge,rtol=2e-12,atol=3e-16)
    np.testing.assert_allclose(after.cdf,before.cdf,rtol=2e-12,atol=3e-16)


@pytest.mark.parametrize('theta', [0.02, 0.4, 2.6])
@pytest.mark.parametrize('extinction_per_m', [0., .05, 3.])
def test_one_pass_fold_equals_the_contracted_moment_profile(theta, extinction_per_m):
    """Hitting and missing pencils, edges before, inside and after the path, coincident nodes."""
    rng = np.random.default_rng(5)
    nodes = 33
    cumulative = lambda shape: np.cumsum(rng.random(shape), axis=2) / nodes
    hit, miss = cumulative((2, 4, nodes, 10)), cumulative((2, 4, nodes, 10))
    tables = dict(R=.2, g=.9, log_radii=np.log([2., 12.]), max_excess=50., hit_cdf=hit, hit_total=hit[:, :, -1] + .1,
                  miss_cdf=miss, miss_total=miss[:, :, -1] + .1)
    weights, edges, clock = rng.normal(size=10), np.linspace(-5., 120., 60), 3.2
    mu_s, speed = .02, .22
    for u_max in (float(np.arcsinh(62.)), 1e-18):   # the second one puts all nodes at one path
        profile = moment_profile(r=5., theta=theta, u_max=u_max, **tables)
        expected = fold_linear_moments(path_m=profile.path_m, moments=(profile.moments @ weights)[:, None],
                                       extinction_per_m=extinction_per_m, scattering_per_m=mu_s,
                                       speed_m_per_ns=speed, edges=edges - clock)
        cdf = np.empty(len(edges))
        stops_m = edges * speed
        charge = fold_weighted_pencil(
            pencil_path(r=5., theta=theta, **tables), weights, np.sinh(u_max * np.arange(nodes) / (nodes - 1)),
            tables['R'], extinction_per_m, mu_s, stops_m, np.exp(-extinction_per_m * stops_m), speed * clock, cdf)
        scale = abs(expected.cdf).max() + abs(expected.charge[0])
        np.testing.assert_allclose(charge, expected.charge[0], rtol=1e-12, atol=1e-13 * scale)
        np.testing.assert_allclose(cdf, expected.cdf[:, 0], rtol=1e-11, atol=1e-12 * scale)
