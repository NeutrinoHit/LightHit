"""Boundary-jump normalization and the unchanged exact free-tail resolvent."""
import numpy as np
import pytest
from dataclasses import replace
from lighthit.receiver_vertex import incoming_vertex,receiver_rows,first_entry_vertex,ReceiverVertexConfig
from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.directional import CouplingTable
from lighthit.angular import resolvent_rows
from lighthit.axial_source import real_spherical_harmonics


def test_return_vertex_preserves_the_solved_outgoing_characteristic_flux():
    from lighthit.receiver_vertex import outgoing_flux
    from lighthit.receiver_adjoint import galerkin_operators
    for m in range(3):
        operators=galerkin_operators(m,8);modes,M=operators.modes,operators.streaming
        pick=np.flatnonzero(modes[:,0]==m)
        block=M[np.ix_(pick,pick)];values,vectors=np.linalg.eigh(block)
        positive=values>0;amplitudes=np.arange(1,positive.sum()+1.)[:,None]
        field=vectors[:,positive]@amplitudes
        expected=(vectors[:,positive]*values[positive])@amplitudes
        np.testing.assert_allclose(outgoing_flux(field,m,6),expected[:7-m],rtol=2e-12,atol=1e-13)


def test_inward_vertex_matches_direct_visible_surface_phase_and_tilt():
    k=np.array([0.,.5,3.,8.]);R=.216
    table,vertex=incoming_vertex(k,R,3,spatial_degree=18)
    u=np.array([.6,0.,.8]);look=np.array([.3,.4,np.sqrt(.75)])
    source=real_spherical_harmonics(table.source_degree,u[None,:])[0]
    detector=real_spherical_harmonics(3,look[None,:])[0]
    x,w=np.polynomial.legendre.leggauss(32);q=(x+1)/2;w=w/2
    phi=(np.arange(64)+.5)*2*np.pi/64
    e1=np.array([.8,0.,-.6]);e2=np.array([0.,1.,0.])
    normals=-q[:,None,None]*u+np.sqrt(1-q*q)[:,None,None]*(np.cos(phi)[None,:,None]*e1+np.sin(phi)[None,:,None]*e2)
    D=np.einsum('q,kqp->k',w*q*2/len(phi),np.exp(1j*k[:,None,None]*R*normals[None,:,:,2]))
    for lam in range(4):
        got=np.zeros(len(k),complex);alpha=4*np.pi/(2*lam+1)
        for p in np.flatnonzero(table.pair_lambda==lam):
            m=table.pair_mu[p]
            for j in range(m,table.source_degree+1):
                got+=alpha*vertex[:,j,p,0]*source[j*j+j+m]*detector[lam*lam+lam+m]
        expected=D*np.polynomial.legendre.legval(np.dot(u,look),[0.]*lam+[1.])
        np.testing.assert_allclose(got,expected,rtol=1e-11,atol=2e-13)


def test_unit_vertex_reproduces_the_point_resolvent_orders():
    k=np.array([0.,.2,1.]);table=CouplingTable.build(6,2)
    vertex=np.zeros((len(k),7,table.pairs,3),complex)
    for p,lam in enumerate(table.pair_lambda):vertex[:,lam,p,0]=1.
    medium=replace(synthetic_medium(),g=.7)
    got=receiver_rows(k,.03,medium,8,6,2,vertex,table)
    expected=resolvent_rows(k,.03,medium,8,6,2)
    for a,b in zip(got,expected):
        for key in a:np.testing.assert_allclose(a[key],b[key],rtol=1e-13,atol=1e-14)


def test_no_water_scattering_has_no_outward_return_source():
    medium=replace(synthetic_medium(),scattering_per_m=0.)
    table,vertex=first_entry_vertex(np.array([0.,1.]),.1,medium,SphereSurface(.216),4,2,
        config=ReceiverVertexConfig(angular_pairs=4,radial_nodes=32))
    np.testing.assert_array_equal(vertex[...,1:],0.)
    first,multiple=receiver_rows(np.array([0.,1.]),.1,medium,4,4,2,vertex,table)
    for rows in (first,multiple):
        for values in rows.values():np.testing.assert_array_equal(values,0.)


def test_geometric_first_return_is_positive_and_converges_at_the_glass():
    from lighthit.receiver_vertex import first_return
    from lighthit.medium import Medium
    medium=Medium(.076,.019,.9,1.3713237239062512,450.)
    table=CouplingTable.build(4,0)
    coarse=first_return(0.,medium,glass_radius_m=.216,table=table,velocity_degree=4,
        config=ReceiverVertexConfig(return_angle_nodes=32,return_path_nodes=256))
    fine=first_return(0.,medium,glass_radius_m=.216,table=table,velocity_degree=4,
        config=ReceiverVertexConfig(return_angle_nodes=64,return_path_nodes=512))
    assert fine[0,0].real>0
    np.testing.assert_allclose(fine[0,0].real,8.68921337e-5,rtol=2e-7)
    np.testing.assert_allclose(coarse,fine,rtol=2e-5,atol=1e-11)


@pytest.mark.parametrize('kr', [0., .5, 3., 10., 30.])
@pytest.mark.parametrize('tolerance', [1e-6, 1e-12])
def test_plane_wave_degree_bounds_the_omitted_bessel_terms(kr, tolerance):
    # sum_{l > J} (2l+1)|j_l(kR)| <= tolerance, with the terms summed directly
    from scipy.special import spherical_jn
    from lighthit.receiver_vertex import plane_wave_degree
    degree = plane_wave_degree(kr, tolerance)
    l = np.arange(degree + 1, degree + 400)
    assert np.sum((2*l + 1)*np.abs(spherical_jn(l, kr))) <= tolerance


def test_first_return_of_isotropic_scattering_is_the_attenuated_solid_angle():
    # g = 0: a photon leaves the unit glass at the outward cosine mu_u, scatters once
    # isotropically after l and flies back along a direction in the cone of the sphere,
    # D^2 = 1 + l^2 + 2 l mu_u, c = cos(alpha) >= sqrt(1 - 1/D^2), l2 = D c - sqrt(1 - D^2 (1 - c^2)).
    # Per collection area pi (unit sphere), tau = mu_t R,
    #   F(mu_u) = (1/pi) int_0^inf dl e^(-tau l) int dc/2 e^(-tau l2),
    # and for the acceptance Y_0^0 = 1/(2 sqrt pi), N_0 = sqrt(2 pi), the outward vertex is
    #   l_j = sum_u w_u mu_u P_j^0(mu_u) (mu_s/R) F(mu_u)/sqrt 2.
    from scipy.integrate import quad
    from lighthit.receiver_adjoint import normalized_legendre
    from lighthit.receiver_vertex import first_return
    from lighthit.medium import Medium
    medium = Medium(.076, .019, 0., 1.3713237239062512, 450.)
    R = .216
    tau = medium.extinction_per_m*R
    config = ReceiverVertexConfig(return_angle_nodes=8, return_path_nodes=256)
    table = CouplingTable.build(3, 0)
    computed = first_return(0., medium, glass_radius_m=R, table=table, velocity_degree=3, config=config)

    def returned(mu_u):
        def cap(ell):
            # with s = sqrt(1 - D^2 (1 - c^2)) in [0, 1], c = sqrt(1 - (1 - s^2)/D^2) and
            # dc = s ds / (D^2 c): the square root at the edge of the cone becomes smooth
            D = np.sqrt(1 + ell*ell + 2*ell*mu_u)

            def integrand(s):
                c = np.sqrt(1 - (1 - s*s)/(D*D))
                return np.exp(-tau*(D*c - s))/2*s/(D*D*c)

            back = quad(integrand, 0., 1., epsabs=0., epsrel=1e-11)[0]
            return np.exp(-tau*ell)*back
        return sum(quad(cap, lo, hi, epsabs=0., epsrel=1e-11, limit=200)[0]
                   for lo, hi in [(0., 1.), (1., 10.), (10., 100.), (100., np.inf)])/np.pi

    x, w = np.polynomial.legendre.leggauss(8)
    mu, weights = (x + 1)/2, w/2
    response = np.array([medium.scattering_per_m/R*returned(m)/np.sqrt(2) for m in mu])
    expected = normalized_legendre(mu, 0, np.arange(4)).T @ (weights*mu*response)
    # measured: within 1.4e-7 (the path grid of 256 intervals per piece)
    np.testing.assert_allclose(computed[:, 0].real, expected, rtol=3e-7)
    assert np.all(computed[:, 0].imag == 0)
