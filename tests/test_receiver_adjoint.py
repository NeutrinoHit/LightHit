"""First-entry exterior transport and compatibility with fast multipoles."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from lighthit.cache import CacheGrid
from lighthit.directional import DirectionalCache, directional_response
from lighthit.green import SolverSettings
from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_adjoint import (SphereTransportConfig, first_entry_cache,
    galerkin_operators, ballistic_moments, solve_exterior)
from lighthit.receiver_first import first_entry_profile


@pytest.mark.parametrize('lam',[0,1,2,3])
def test_free_ray_moments_obey_streaming_and_orientation_rotation(lam):
    operators=galerkin_operators(lam,8)
    modes,streaming,angular=operators.modes,operators.streaming,operators.angular
    r=np.array([1.,3.,30.]);step=r*1e-5;d=.12-.07j
    def moments(radii):
        return ballistic_moments(radii,glass_radius_m=.216,sigma_t_per_m=d,acceptance_degree=lam,modes=modes)
    h=moments(r)
    derivative=(moments(r+step)-moments(r-step))/(2*step[:,None])
    # The free streaming equation follows from actual cap rays. Low modes
    # do not meet the finite Galerkin boundary, so they must satisfy it
    # independently of the closure used for the highest modes.
    residual=derivative@streaming.T+h@angular.T/r[:,None]-d*h@(streaming+np.eye(len(modes))).T
    low=modes[:,1]<8
    assert np.max(abs(residual[:,low])/abs(h).max(axis=1)[:,None])<2e-8


def _isotropic_first_entry_q1(medium,r,R):
    x,w=np.polynomial.legendre.leggauss(16)
    gx,gw=np.polynomial.legendre.leggauss(6)
    cap=np.arcsin(R/r)
    cuts=np.unique([0.,cap,2*cap,.3,1.,np.pi]);result=0.
    for lo,hi in zip(cuts[:-1],cuts[1:]):
        for theta,weight in zip((lo+hi)/2+(hi-lo)/2*x,(hi-lo)/2*w):
            profile=first_entry_profile(SphereSurface(R),distance_m=r,
                direction_cosine=np.cos(theta),g=medium.g,
                max_path_m=r-np.log(1e-12)/medium.extinction_per_m,
                path_nodes=96,path_order=6,scatter_order=16)
            curve=PchipInterpolator(profile.path_m,profile.cumulative_m_inv[:,0])
            half=np.diff(profile.path_m)/2
            path=(profile.path_m[1:]+profile.path_m[:-1])[:,None]/2+half[:,None]*gx
            value=np.sum(half[:,None]*gw*np.exp(-medium.extinction_per_m*path)*curve.derivative()(path))
            result+=weight*np.sin(theta)/2*value
    return result*medium.scattering_per_m


def test_stationary_isotropic_q1_matches_independent_first_flight_profiles():
    medium=replace(synthetic_medium(),g=0.)
    grid=CacheGrid(np.array([3.,30.]),np.array([0.]))
    cache=first_entry_cache(medium,SolverSettings(8,8,4.,.1,6),grid,SphereSurface(.216),0,
        config=SphereTransportConfig(angular_pairs=24,radial_nodes=500))
    expected=np.array([_isotropic_first_entry_q1(medium,r,.216) for r in grid.radii_m])
    # Unit isotropic source and unit isotropic acceptance contract t_000
    # directly: the two Y00 factors cancel alpha0=4*pi.
    np.testing.assert_allclose(cache.coefficients[0,:,0,0,0].real,expected,rtol=.006)
    assert np.all(cache.coefficients[0,:,0,0,1].real>0)


def test_zero_scattering_and_persistence_keep_the_receiver_contract(tmp_path):
    cache=first_entry_cache(replace(synthetic_medium(),scattering_per_m=0.),
        SolverSettings(4,4,2.,.1,4),CacheGrid(np.array([2.,5.]),np.array([0.,.1])),
        SphereSurface([.2,.4]),2,receiver=1,
        config=SphereTransportConfig(angular_pairs=4,radial_nodes=32))
    assert not np.any(cache.coefficients)
    path=tmp_path/'sphere.npz';cache.save(path);loaded=DirectionalCache.load(path)
    assert loaded.receiver_contract==cache.receiver_contract
    assert loaded.receiver_contract['radius_m']==.4
    assert loaded.receiver_contract['schema']=='lighthit/first-entry-sphere/1'
    assert loaded.receiver_contract['convergence_verified'] is False


def test_new_multipoles_use_the_existing_fused_apply_without_a_geometry_loop():
    pytest.importorskip('numba')
    from lighthit._directional_numba import PreparedDirectionalKernel
    from lighthit.axial_source import AxialSource,AxisFrame,channel_index
    from lighthit.axial_source import real_spherical_harmonics
    degree=4;omega=np.array([0.,.03]);medium=replace(synthetic_medium(),g=0.)
    cache=first_entry_cache(medium,SolverSettings(4,degree,2.,.1,4),
        CacheGrid(np.array([3.,5.,8.]),omega),SphereSurface(.216),2,
        config=SphereTransportConfig(angular_pairs=8,radial_nodes=80))
    frame=AxisFrame(np.zeros(3),np.array([0.,0.,1.]),np.array([1.,0.,0.]),np.array([0.,1.,0.]))
    angular_channels=channel_index(degree,degree);kept,channel_degree=angular_channels.flat_index,angular_channels.degree
    u=np.array([[.6,0.,.8]])
    channels=np.broadcast_to(real_spherical_harmonics(degree,u)[:,:,None],(1,len(kept),len(omega))).astype(complex)
    source=AxialSource(frame,np.zeros(1),np.zeros((1,2)),channels,kept,channel_degree,degree,degree,0.,{})
    positions=np.array([[0.,0.,5.],[4.,0.,3.]])
    looks=np.array([[0.,0.,1.],[.6,.8,0.]])
    alpha=np.array([4*np.pi,.3,.1])
    reference=directional_response(cache,source,positions,looks,alpha,source_omega_per_ns=omega)
    fast=PreparedDirectionalKernel.from_cache(cache).apply(source,positions,looks,alpha,source_omega_per_ns=omega)
    np.testing.assert_allclose(fast,reference,rtol=1e-11,atol=1e-15)
    assert fast.shape==(len(omega),len(positions),2)


@pytest.mark.parametrize('options',[dict(angular_pairs=True),dict(angular_pairs=1),
    dict(radial_nodes=8),dict(ballistic_quadrature=2),dict(exterior_relative_bound=0.),
    dict(exterior_relative_bound=np.nan)])
def test_invalid_resolutions_are_rejected(options):
    with pytest.raises(ValueError):SphereTransportConfig(**options)


def test_source_inside_glass_and_insufficient_output_degree_are_rejected():
    args=(synthetic_medium(),SolverSettings(4,8,2.,.1,4),
          CacheGrid(np.array([.1,3.]),np.array([0.])),SphereSurface(.216),0)
    with pytest.raises(ValueError,match='outside'):first_entry_cache(*args)
    args=args[:2]+(CacheGrid(np.array([1.,3.]),np.array([0.])),)+args[3:]
    with pytest.raises(ValueError,match='source degree'):
        first_entry_cache(*args,config=SphereTransportConfig(angular_pairs=4))


@pytest.mark.parametrize('frequency',[0.,.1])
def test_bounded_collision_series_matches_full_exterior_resummation(frequency):
    args=dict(angular_pairs=8,radial_nodes=100,farthest_m=10.,omega_per_ns=frequency,
              exterior_relative_bound=1e-9)
    direct=solve_exterior(synthetic_medium(),.216,0,**args,collision_solver='direct').components
    series=solve_exterior(synthetic_medium(),.216,0,**args,collision_solver='series',
        collision_relative_bound=1e-10)
    np.testing.assert_allclose(series.components,direct,rtol=1e-9,atol=1e-14)
    assert series.report['first_omitted_collision']>2


@pytest.mark.parametrize('extinction', [0., .1])
def test_order0_of_an_isotropic_source_is_the_solid_angle_of_the_sphere(extinction):
    # An isotropic source at r sends the share Omega/(4 pi) of its photons to the sphere,
    # Omega = 2 pi (1 - sqrt(1 - R^2/r^2)); with attenuation each direction mu in the cap
    # carries exp(-mu_t l), l = r|mu| - sqrt(R^2 - r^2 (1 - mu^2)). Per collection area
    # pi R^2 this is the angular mean of the importance, h_00 / sqrt(8 pi) for lambda = 0.
    from scipy.integrate import quad
    R = .216
    radii = np.array([.3, 1., 5., 30.])
    modes = galerkin_operators(0, 4).modes
    h = ballistic_moments(radii, glass_radius_m=R, sigma_t_per_m=extinction+0j, acceptance_degree=0,
                          modes=modes, sigma_a_per_m=0j)
    for r, value in zip(radii, h[:, 0]):
        edge = -np.sqrt(1 - (R/r)**2)
        path = lambda mu: r*abs(mu) - np.sqrt(R*R - r*r*(1 - mu*mu))
        share = quad(lambda mu: np.exp(-extinction*path(mu)), -1., edge, epsrel=1e-13)[0] / 2
        if extinction == 0:
            np.testing.assert_allclose(share, 2*np.pi*(1 - np.sqrt(1 - R*R/(r*r)))/(4*np.pi), rtol=1e-12)
        # quad meets the square-root edge of the cap to about 1e-7 at 30 m
        np.testing.assert_allclose(value.real/np.sqrt(8*np.pi), share/(np.pi*R*R), rtol=1e-6)


@pytest.mark.parametrize('g,tolerance', [(0., .012), (.5, .001), (.9, .018)])
def test_order1_is_reciprocal_to_forward_pencils(g, tolerance):
    # Source and receiver exchanged: the importance of order 1 at r for the direction mu
    # (adjoint, solve_exterior) is the order 1 of a forward pencil from r along mu
    # (first_entry_profile folded with mu_s exp(-mu_t S)). Compared are the Legendre moments
    # j = 0..3 in mu, with 64 Gauss nodes in mu on each side of the edge of the glass cone
    # (64 against 128 nodes: 0.01-0.12 %). With 96 pairs the adjoint is within
    # 0.12-0.57 % (g = 0), 0.015-0.043 % (g = 0.5) and 0.75-0.88 % (g = 0.9) of these
    # forward moments; the tolerances are about twice that
    # (scripts/glass_entry_settings.py adjoint).
    medium = replace(synthetic_medium(), g=g)
    R, r = .216, 3.
    edge = -np.sqrt(1 - (R/r)**2)
    x, w = np.polynomial.legendre.leggauss(64)
    mu = np.concatenate([(edge+1)/2*x + (edge-1)/2, (1-edge)/2*x + (1+edge)/2])
    weights = np.concatenate([w*(edge+1)/2, w*(1-edge)/2])
    forward = []
    for cosine in mu:
        profile = first_entry_profile(SphereSurface(R), distance_m=r, direction_cosine=-cosine, g=g,
                                      max_path_m=r+300., path_nodes=128)
        curve = PchipInterpolator(profile.path_m, profile.cumulative_m_inv[:, 0])
        gx, gw = np.polynomial.legendre.leggauss(8)
        half = np.diff(profile.path_m)/2
        path = (profile.path_m[1:]+profile.path_m[:-1])[:, None]/2 + half[:, None]*gx
        forward.append(medium.scattering_per_m*np.sum(half[:, None]*gw*np.exp(-medium.extinction_per_m*path)
                                                      *curve.derivative()(path)))
    from lighthit.receiver_adjoint import normalized_legendre
    forward_moments = normalized_legendre(mu, 0, np.arange(4)).T @ (weights*np.asarray(forward))
    solution = solve_exterior(medium, R, 0, angular_pairs=96, radial_nodes=600, farthest_m=r,
                              omega_per_ns=0., exterior_relative_bound=1e-10)
    from scipy.interpolate import CubicSpline
    h1 = CubicSpline(np.log(solution.radii_m), solution.components[:, :, 1], axis=0)(np.log(r))
    # the acceptance alpha_0 Y_0^0 = 2 sqrt(pi) of lambda = 0 is the flat response times 2 sqrt(pi)
    np.testing.assert_allclose(h1[:4].real/(2*np.sqrt(np.pi)), forward_moments, rtol=tolerance)
