"""Boundary-jump normalization and the unchanged exact free-tail resolvent."""
import numpy as np
import pytest
from dataclasses import replace
from lighthit.receiver_vertex import (ReceiverVertexConfig, exterior_return, first_entry_vertex, incoming_vertex,
                                      receiver_contract, receiver_rows)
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


def test_inward_moments_are_the_integrals_of_the_flux_weight():
    from scipy.integrate import quad
    from lighthit.receiver_adjoint import normalized_legendre
    from lighthit.receiver_vertex import inward_moments
    R = .216
    table = CouplingTable.build(5, 2)
    local = inward_moments(table, R, velocity_degree=5, acceptance_degree=2)
    for pair, (lam, m) in enumerate(zip(table.pair_lambda, table.pair_mu)):
        for j in range(m, 6):
            def integrand(mu):
                p_j = normalized_legendre(np.array([mu]), m, np.array([j]))[0, 0]
                p_lambda = normalized_legendre(np.array([mu]), m, np.array([lam]))[0, 0]
                return -mu * p_j * p_lambda
            expected = quad(integrand, -1., 0.)[0] / (np.pi * R * R)
            assert local[j, pair, 0].real == pytest.approx(expected, rel=1e-11, abs=1e-13)
    assert np.all(local[..., 1:] == 0) and np.all(local.imag == 0)


def test_harmonic_fit_reproduces_the_harmonics_even_in_y_and_zeroes_the_odd_ones():
    from lighthit.receiver_vertex import fit_directions, harmonic_fit, FIRST_RETURN_DEGREE
    fit = fit_directions()
    for mu in (.05, .3, .77, .99):
        coefficients = harmonic_fit(mu, fit)
        sine = np.sqrt(1 - mu * mu)
        rotated = np.stack((mu * fit.directions[:, 0] + sine * fit.directions[:, 2], fit.directions[:, 1],
                            -sine * fit.directions[:, 0] + mu * fit.directions[:, 2]), axis=-1)
        harmonics = real_spherical_harmonics(FIRST_RETURN_DEGREE, rotated)
        flipped_rotated = rotated * np.array([1., -1., 1.])
        even = np.all(abs(real_spherical_harmonics(FIRST_RETURN_DEGREE, flipped_rotated) - harmonics) < 1e-14, axis=0)
        assert even.any() and not even.all()
        np.testing.assert_allclose((fit.design @ coefficients)[:, even], harmonics[:, even], atol=1e-13)
        np.testing.assert_allclose(coefficients[:, ~even], 0., atol=1e-13)


def test_harmonic_fit_rotates_the_pencil_frame_to_the_frame_of_the_glass_normal():
    from lighthit.receiver_vertex import fit_directions, harmonic_fit
    # Y_1^0 = sqrt(3/4 pi) z' with z' = -s x + mu z: the direction of the glass normal in the pencil frame
    # is (-s, 0, mu), s = sqrt(1 - mu^2); the moments x and z are the columns 1 and 2
    for mu in (.2, .6, .9):
        s = np.sqrt(1 - mu * mu)
        coefficients = harmonic_fit(mu, fit_directions())[:, 2]
        expected = np.zeros(10)
        expected[1], expected[2] = -s, mu
        np.testing.assert_allclose(coefficients, np.sqrt(3 / (4 * np.pi)) * expected, atol=1e-13)


def test_return_geometry_is_cached_and_equals_the_uncached_build():
    from lighthit.phase_functions import HenyeyGreenstein
    from lighthit.receiver_vertex import build_return_geometry, return_geometry
    cached = return_geometry(HenyeyGreenstein(.9), 12., angle_nodes=3, path_nodes=8)
    assert cached is return_geometry(HenyeyGreenstein(.9), 12., angle_nodes=3, path_nodes=8)
    fresh = build_return_geometry(HenyeyGreenstein(.9), 12., angle_nodes=3, path_nodes=8)
    for a, b in zip(cached, fresh):
        np.testing.assert_array_equal(a, b)


def test_complex_extinction_and_harmonic_norm():
    from lighthit.receiver_vertex import complex_extinction_per_m, harmonic_norm
    medium = synthetic_medium()
    assert complex_extinction_per_m(medium, 0.) == medium.extinction_per_m
    sigma_t = complex_extinction_per_m(medium, .3)
    assert sigma_t.imag == pytest.approx(-.3 / medium.speed_m_per_ns, rel=1e-15)
    assert harmonic_norm(0)**2 == pytest.approx(2 * np.pi, rel=1e-15)
    assert harmonic_norm(2)**2 == pytest.approx(np.pi, rel=1e-15)


def test_first_entry_vertex_rejects_bad_input():
    medium = synthetic_medium()
    for k in (np.array([]), np.array([-1.]), np.array([np.nan]), np.ones((2, 2))):
        with pytest.raises(ValueError, match='finite nonnegative wave numbers'):
            first_entry_vertex(k, 0., medium, SphereSurface(.2), 4, 0)
    with pytest.raises(ValueError, match='one explicit spherical receiver radius'):
        first_entry_vertex(np.array([0.]), 0., medium, SphereSurface(np.array([.2, .3])), 4, 0)
    with pytest.raises(ValueError, match='cover scattering degree'):
        first_entry_vertex(np.array([0.]), 0., medium, SphereSurface(.2), 40, 0,
                           config=ReceiverVertexConfig(angular_pairs=4, radial_nodes=32))


def test_first_entry_vertex_orders_come_from_their_steps_and_the_report_has_the_contract():
    from lighthit.receiver_vertex import (
        exterior_return, first_return, inward_moments, wave_frame_vertex, receiver_contract)
    medium = synthetic_medium()
    config = ReceiverVertexConfig(angular_pairs=16, radial_nodes=32, return_angle_nodes=8, return_path_nodes=16,
                                  later_return=True)
    k, R, L, lam_max = np.array([0., .5]), .216, 4, 1
    report = {}
    vertex = first_entry_vertex(k, .1, medium, SphereSurface(R), L, lam_max, config=config, report=report)
    degree = report['receiver_vertex_degree']
    table = vertex.table
    local = inward_moments(table, R, velocity_degree=degree + lam_max, acceptance_degree=lam_max)
    local[:, :, 1] = first_return(.1, medium, glass_radius_m=R, table=table, velocity_degree=degree + lam_max,
                                  config=config)
    exterior = exterior_return(medium, glass_radius_m=R, table=table, velocity_degree=degree + lam_max,
                               omega_per_ns=.1, scattering_degree=L, config=config)
    local[:, :, 2] = exterior.local
    expected = wave_frame_vertex(k, R, acceptance_degree=lam_max, vertex_degree=degree, local=local)
    np.testing.assert_array_equal(vertex.vertex, expected.vertex)
    assert report['receiver_velocity_degree'] == degree + lam_max
    assert len(report['boundary_solvers']) == lam_max + 1
    assert report['receiver_contract'] == receiver_contract(R, config, L)
    assert report['receiver_contract']['convergence_verified'] is False


def test_the_return_after_two_scatterings_is_left_out_unless_asked_for():
    config = ReceiverVertexConfig(angular_pairs=16, radial_nodes=32, return_angle_nodes=8, return_path_nodes=16)
    kwargs = dict(k=np.array([0., .5]), omega_per_ns=.1, medium=synthetic_medium(), surface=SphereSurface(.216),
                  scattering_degree=4, acceptance_degree=1)
    report = {}
    plain = first_entry_vertex(**kwargs, config=config, report=report)
    solved = first_entry_vertex(**kwargs, config=replace(config, later_return=True))
    np.testing.assert_array_equal(plain.vertex[..., :2], solved.vertex[..., :2])
    assert not plain.vertex[..., 2].any() and solved.vertex[..., 2].any()
    assert report['boundary_solvers'] == []


def test_settings_without_the_later_return_are_those_of_a_table_with_the_solve():
    """Tables of versions up to 0.4.0a4 do not name the field; their contract must not change."""
    written = ReceiverVertexConfig(angular_pairs=96, later_return=True).record()
    assert 'later_return' not in written
    assert ReceiverVertexConfig.from_record(written).record() == written


def test_minimum_return_degree_skips_the_exterior_solves_of_lower_degrees():
    medium = synthetic_medium()
    config = ReceiverVertexConfig(angular_pairs=16, radial_nodes=32, return_angle_nodes=8, return_path_nodes=16,
                                  later_return=True)
    kwargs = dict(k=np.array([0., .5]), omega_per_ns=0., medium=medium, surface=SphereSurface(.216),
                  scattering_degree=4, acceptance_degree=1, config=config)
    full, skipped = first_entry_vertex(**kwargs), first_entry_vertex(**kwargs, _minimum_return_degree=1)
    lam0 = np.flatnonzero(full.table.pair_lambda == 0)
    # the skipped solve only removes the order >= 2 of lambda = 0; the inward and geometric orders stay
    np.testing.assert_array_equal(full.vertex[..., :2], skipped.vertex[..., :2])
    assert not np.array_equal(full.vertex[..., 2][:, :, lam0], skipped.vertex[..., 2][:, :, lam0])


def test_plane_wave_degree_is_zero_without_a_wave_and_grows_with_the_wave_number():
    from lighthit.receiver_vertex import plane_wave_degree
    assert plane_wave_degree(0., 1e-12) == 0
    degrees = [plane_wave_degree(kr, 1e-12) for kr in (.5, 1., 2., 5., 10.)]
    assert degrees == sorted(degrees) and len(set(degrees)) == len(degrees)


def test_angular_extrapolation_removes_the_leading_error_of_the_exterior_solve():
    """Vertices with p and 2p pairs combined are closer to the fine solve than the one with 2p pairs."""
    medium = synthetic_medium()
    table = CouplingTable.build(4, 1)

    def outward(pairs, extrapolate=False):
        config = ReceiverVertexConfig(angular_pairs=pairs, radial_nodes=64, angular_extrapolation=extrapolate)
        return exterior_return(medium, glass_radius_m=.2, table=table, velocity_degree=4, omega_per_ns=0.,
                               scattering_degree=8, config=config).local
    coarse, double, both = outward(24), outward(48), outward(24, extrapolate=True)
    np.testing.assert_allclose(both, (4. * double - coarse) / 3., rtol=1e-12)
    fine = outward(192)
    assert np.linalg.norm(both - fine) < .5 * np.linalg.norm(double - fine) < .25 * np.linalg.norm(coarse - fine)


def test_the_contract_names_the_extrapolation_only_when_it_is_on():
    """Tables built before the field existed keep their contract."""
    plain, extrapolated = ReceiverVertexConfig(), ReceiverVertexConfig(angular_extrapolation=True)
    assert 'angular_extrapolation' not in receiver_contract(.2, plain, 96)['numerics']
    assert receiver_contract(.2, extrapolated, 96)['numerics']['angular_extrapolation'] is True
    assert ReceiverVertexConfig.from_record(extrapolated.record()) == extrapolated
