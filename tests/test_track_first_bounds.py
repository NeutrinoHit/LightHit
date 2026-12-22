"""Independent convolution, photon normalization and positive omission controls."""
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import k0,i0e,k0e
from lighthit.phase_functions import HenyeyGreenstein
from lighthit.muon.track_first_bounds import (
    yukawa_convolution_upper,yukawa_convolution_elementary_upper,
    infinite_track_first_scattering_bounds,combined_first_scattering_segment_bounds,
    hg_angle_integral_over_sine_upper)
from lighthit.sources import SpectralLightElements


@pytest.mark.parametrize('g',[0.,.5,.9,.99])
def test_analytic_hg_angular_bound_against_independent_quadrature(g):
    norm=(1-g*g)/(4*np.pi)
    values=[]
    for theta in np.r_[np.geomspace(1e-6,.1,6),np.linspace(.2,3.,8),np.pi-1e-7]:
        exact=quad(lambda chi:norm/(1+g*g-2*g*np.cos(chi))**1.5,
            theta,np.pi,epsabs=1e-12,epsrel=2e-10)[0]/np.sin(theta)
        upper=float(hg_angle_integral_over_sine_upper(theta,g))
        assert upper>=exact*(1-1e-9)
        values.append(exact)
    # Monotonicity allows minimum cone separation to bound every source ray.
    assert np.all(np.diff(values)<=1e-8*np.max(values))
    assert np.isinf(hg_angle_integral_over_sine_upper(0.,g))
    np.testing.assert_allclose(hg_angle_integral_over_sine_upper(np.pi,g),
        norm/(1+g)**3,rtol=5e-14)


def test_new_finite_ray_bound_exceeds_independent_first_flight_integral():
    from lighthit.muon.track_first_bounds import first_scattering_segment_bounds
    from dataclasses import replace
    kernel,source=case()
    source=replace(source,start_m=np.zeros((1,3)),length_m=np.array([.2]),
        coefficient0=np.array([.2]),coefficient2=np.array([-.2]))
    phase=1.34;cone=1/phase;sincone=np.sqrt(1-cone**2)
    px,pw=np.polynomial.legendre.leggauss(24);phi=np.pi*(px+1);pw=pw/2
    ax,aw=np.polynomial.legendre.leggauss(8)
    directions=np.column_stack((sincone*np.cos(phi),sincone*np.sin(phi),np.full(len(phi),cone)))
    for receiver in [[40.,0.,20.],[180.,0.,-50.],[20.,0.,100.]]:
        bound,_=first_scattering_segment_bounds(kernel,source,receiver)
        value=0.
        for a,w in zip((ax+1)*.1,aw*.1):
            R=np.array(receiver)-np.array([0.,0.,a])
            for direction,phiw in zip(directions,pw):
                def integrand(ell):
                    last=R-ell*direction;distance=np.linalg.norm(last);cosine=last@direction/distance
                    hg=(1-.9**2)/(4*np.pi*(1+.9**2-2*.9*cosine)**1.5)
                    return .015*np.exp(-.065*(ell+distance))*hg/distance**2
                value+=w*phiw*quad(integrand,0,np.inf,epsabs=1e-20,epsrel=1e-8)[0]
        value*=(1-cone**2)/480**2
        assert 0<value<=bound[0]


@pytest.mark.parametrize('rho,a,b',[(.1,.12,.06),(3.,.12,.06),(30.,.12,.06),(300.,.12,.06),(100.,.065,.065)])
def test_bounds_exceed_independent_bessel_integral_and_elliptic_coordinate_identity(rho,a,b):
    direct=4*quad(lambda t:k0(rho*np.hypot(a*np.sin(t),b*np.cos(t))),0,np.pi/2,epsabs=1e-30,epsrel=1e-11)[0]
    c=rho*(a+b)/2;d=rho*(a-b)/2
    closed=2*np.pi*i0e(d)*k0e(c)*np.exp(-rho*b)
    np.testing.assert_allclose(direct,closed,rtol=2e-11)
    assert direct<=yukawa_convolution_upper(rho,a,b,nodes=32)
    assert direct<=yukawa_convolution_elementary_upper(rho,a,b)
    # The equality a=b reduces to 2*pi*K0(b*rho).
    if a==b:np.testing.assert_allclose(direct,2*np.pi*k0(b*rho),rtol=1e-12)


def case():
    def sample(w):
        return {key:np.full_like(w,value) for key,value in dict(absorption_per_m=.05,
            scattering_per_m=.015,phase_index=1.34,group_index=1.37).items()}
    kernel=SimpleNamespace(medium=SimpleNamespace(phase_function=HenyeyGreenstein(.9),sample=sample),
        wavelength=SimpleNamespace(wavelength_nm=np.array([480.]),weight_nm=np.array([1.])),
        detector=SimpleNamespace(spectral_weight=lambda w:1.,effective_area_m2=np.array([1.])),
        acceptance=lambda:{'alpha':np.array([4*np.pi])},receiver_contract=lambda:{'radius_m':.216})
    source=SpectralLightElements(np.array([[0.,0.,-70.]]),np.array([[0.,0.,1.]]),
        np.array([60.]),np.array([60.]),np.array([-60.]),np.array([1.]),
        np.array([0.]),np.array([60/.299792458]),np.array([0]),np.array([0]),cone_model='spectral')
    return kernel,source


def test_cone_crossing_is_finite_and_exceeds_independent_direct_segment_integral():
    from lighthit.muon.track_first_bounds import first_scattering_segment_bounds
    kernel,source=case();receiver=np.array([30.,0.,0.])
    old,_=first_scattering_segment_bounds(kernel,source,receiver)
    assert np.isinf(old[0])
    result,meta=combined_first_scattering_segment_bounds(kernel,source,receiver)
    assert np.isfinite(result[0]) and result[0]>0 and meta['line_tighter_pieces']==1
    # Independent quadrature of emitting position, cone azimuth and first flight.
    # Gauss azimuth excludes the measure-zero ray exactly through the point OM.
    x,w=np.polynomial.legendre.leggauss(24);positions=-70+(x+1)*30;sw=w*30
    az,aw=np.polynomial.legendre.leggauss(96);phi=np.pi*(az+1);aw=aw/2
    cone=1/1.34;directions=np.column_stack((np.sqrt(1-cone**2)*np.cos(phi),np.sqrt(1-cone**2)*np.sin(phi),np.full(len(phi),cone)))
    y,v=np.polynomial.legendre.leggauss(128);t=(y+1)/2;ell=30*t/(1-t);lw=v/2*30/(1-t)**2
    response=0.
    for z,weight in zip(positions,sw):
        R=np.array([30.,0.,-z]);last=R-directions[:,None,:]*ell[None,:,None]
        distance=np.linalg.norm(last,axis=2)
        cosine=np.sum(last*directions[:,None,:],axis=2)/distance
        phase=(1-.9**2)/(4*np.pi*(1+.9**2-2*.9*cosine)**1.5)
        values=.015*np.exp(-.065*(ell[None,:]+distance))*phase/distance**2
        response+=weight*(aw@(values@lw))
    response*=(1-1/1.34**2)/480**2
    assert 0<response<result[0]
    assert meta['continuum_spectral_error_included'] is False


def test_uniform_track_extension_normalization_and_zero_area():
    from dataclasses import replace
    kernel,source=case();receiver=np.array([300.,0.,0.])
    base,_=infinite_track_first_scattering_bounds(kernel,source,receiver)
    double=replace(source,length_m=source.length_m*2,coefficient0=source.coefficient0*2,coefficient2=source.coefficient2*2)
    same,_=infinite_track_first_scattering_bounds(kernel,double,receiver)
    np.testing.assert_allclose(base,same,rtol=0,atol=0)  # Same infinite yield/m.
    scaled,_=infinite_track_first_scattering_bounds(kernel,source,receiver,effective_area_m2=2.)
    np.testing.assert_allclose(scaled,base*2,rtol=1e-14)
    zero,_=infinite_track_first_scattering_bounds(kernel,source,[0.,0.,0.],effective_area_m2=0.)
    np.testing.assert_array_equal(zero,[0.])


def test_axis_and_bad_parameters_are_explicit():
    assert np.isinf(yukawa_convolution_elementary_upper(0.,.1,.05))
    for fn in (yukawa_convolution_elementary_upper,yukawa_convolution_upper):
        for args in [(-1.,.1,.05),(1.,.03,.05),(1.,.1,0.)]:
            with pytest.raises(ValueError):fn(*args)


def test_zero_scattering_transparent_medium_is_exactly_dark():
    kernel,source=case();sample=kernel.medium.sample
    def transparent(w):
        values=sample(w);values['scattering_per_m'][:]=0.;values['absorption_per_m'][:]=0.
        return values
    kernel.medium.sample=transparent
    line,_=infinite_track_first_scattering_bounds(kernel,source,[30.,0.,0.])
    combined,_=combined_first_scattering_segment_bounds(kernel,source,[30.,0.,0.])
    np.testing.assert_array_equal(line,[0.])
    np.testing.assert_array_equal(combined,[0.])


def test_combined_bound_exceeds_the_order1_charge_of_polyline_pieces_at_many_oms():
    """The bound of the pieces of a primary is >= the order 1 they give, at OMs from 3 m to 25 m.

    The OMs and the track stay within the 40 m of the example glass tables.
    """
    pytest.importorskip("numba")
    import lighthit as lh
    from lighthit.examples.glass_tables import example_glass_kernel
    from lighthit.muon.muon_integral import order1_integrals
    from lighthit.muon.optics_contract import primary_spectral_quadrature
    from lighthit.muon.primary_polyline import PrimaryPolylineConfig, fit_primary_polyline
    oms = np.array([[3., 0., 0.], [0., 6., 5.], [12., 5., -8.], [-20., 0., 10.], [15., 15., 0.], [0., -25., 5.]])
    kernel = example_glass_kernel(oms)
    kernel.wavelength = primary_spectral_quadrature(kernel.medium, kernel.detector, order=2, efficiency_knots_nm=[])
    steps = lh.CherenkovTrack([0., 0., -15.], [0., 0., 1.], 30., cone_model="spectral").to_elements(step_m=1.)
    pieces = fit_primary_polyline(steps, config=PrimaryPolylineConfig(max_length_m=10.)).elements
    charge = order1_integrals(kernel, pieces, time_origin_ns=np.zeros(len(oms))).charge_pe
    for om, position in enumerate(oms):
        bound = combined_first_scattering_segment_bounds(kernel, pieces, position,
                                                         effective_area_m2=kernel.detector.effective_area_m2[om])
        assert np.isfinite(bound.bounds_pe).all()
        assert charge[om] > 0 and bound.bounds_pe.sum() >= charge[om]


def bound_case(start_z=-400.,length=100.):
    from types import SimpleNamespace
    from lighthit.sources import SpectralLightElements
    def sample(w):
        return {key:np.full_like(w,value) for key,value in dict(absorption_per_m=.05,
            scattering_per_m=.015,phase_index=1.34,group_index=1.37).items()}
    kernel=SimpleNamespace(medium=SimpleNamespace(phase_function=HenyeyGreenstein(.9),sample=sample),
        wavelength=SimpleNamespace(wavelength_nm=np.array([480.]),weight_nm=np.array([1.])),
        detector=SimpleNamespace(spectral_weight=lambda w:1.,effective_area_m2=np.array([1.])),
        acceptance=lambda:{'alpha':np.array([4*np.pi])},receiver_contract=lambda:{'radius_m':.216})
    source=SpectralLightElements(np.array([[0.,0.,start_z]]),np.array([[0.,0.,1.]]),
        np.array([length]),np.array([length]),np.array([-length]),np.array([1.]),
        np.array([0.]),np.array([length/.299792458]),np.array([0]),np.array([0]),cone_model='spectral')
    return kernel,source


def test_far_segment_charge_bound_exceeds_independent_positive_ray_integral():
    from lighthit.muon.track_first_bounds import first_scattering_segment_bounds
    kernel,source=bound_case();receiver=np.array([30.,0.,0.])
    bound,meta=first_scattering_segment_bounds(kernel,source,receiver)
    # Independent Gauss quadrature of source position, cone azimuth and complete
    # first flight. No cached prompt or atlas code enters this reference.
    x,w=np.polynomial.legendre.leggauss(16);positions=-400+(x+1)*50;sw=w*50
    phi=(np.arange(96)+.5)*2*np.pi/96;cone=1/1.34
    directions=np.column_stack((np.sqrt(1-cone**2)*np.cos(phi),np.sqrt(1-cone**2)*np.sin(phi),np.full(len(phi),cone)))
    y,v=np.polynomial.legendre.leggauss(128);t=(y+1)/2
    ell=30*t/(1-t);lw=v/2*30/(1-t)**2
    result=0.
    for z,weight in zip(positions,sw):
        R=np.array([30.,0.,-z]);last=R-directions[:,None,:]*ell[None,:,None]
        distance=np.linalg.norm(last,axis=2)
        cosine=np.sum(last*directions[:,None,:],axis=2)/distance
        phase=(1-.9**2)/(4*np.pi*(1+.9**2-2*.9*cosine)**1.5)
        integral=.015*np.exp(-.065*(ell[None,:]+distance))*phase/distance**2
        result+=weight*np.mean(integral@lw)
    result*=(1-1/1.34**2)/480**2
    assert 0 < result < bound[0]
    assert meta['continuum_spectral_error_included'] is False


def test_cone_intersection_is_unsupported_by_far_bound_instead_of_pruned():
    from lighthit.muon.track_first_bounds import first_scattering_segment_bounds
    kernel,source=bound_case(-40.,20.)
    bound,meta=first_scattering_segment_bounds(kernel,source,np.array([30.,0.,0.]))
    assert np.isinf(bound[0])
    assert meta['unsupported_pieces']==1


def test_piece_geometry_beside_the_middle_and_beyond_the_end():
    """z_+ and z_- from the projection, r_min the distance to the nearest point of the piece."""
    from types import SimpleNamespace
    from lighthit.muon.track_first_bounds import piece_geometry
    piece=SimpleNamespace(start_m=np.zeros((2,3)),direction=np.tile([0.,0.,1.],(2,1)),length_m=np.array([4.,4.]))
    beside=piece_geometry(piece,np.array([3.,0.,2.]))
    assert beside.z_plus_m[0]==2. and beside.z_minus_m[0]==-2. and beside.r_min_m[0]==3.
    beyond=piece_geometry(piece,np.array([3.,0.,8.]))
    np.testing.assert_allclose(beyond.r_min_m,np.hypot(3.,4.))
    np.testing.assert_allclose(beyond.theta_minus,np.arctan2(3.,8.))


def test_ray_response_limits():
    """A node that does not emit gives 0, the cone through the glass gives inf."""
    from lighthit.muon.track_first_bounds import ConeSeparation,ray_response
    tables=dict(mus=np.array([.01]),mut=np.array([.05]))
    separation=ConeSeparation(emitting=np.array([[False],[True],[True]]),delta=np.array([[.5],[0.],[.5]]))
    response=ray_response(separation,glass_distance_m=np.array([10.,10.,10.]),tables=tables,phase=HenyeyGreenstein(.9))
    assert response[0,0]==0. and np.isinf(response[1,0]) and 0.<response[2,0]<np.inf


def test_point_om_bound_takes_the_area_once_and_records_it():
    """A point OM (glass radius 0) takes A_OM, not 4 A_OM, and the record says 1; the bound still exceeds
    the independent order-1 integral of a point OM."""
    from lighthit.muon.track_first_bounds import first_scattering_segment_bounds
    kernel,source=bound_case();receiver=np.array([30.,0.,0.])
    glass,glass_meta=first_scattering_segment_bounds(kernel,source,receiver)
    kernel.receiver_contract=lambda:{'radius_m':0.}
    point,point_meta=first_scattering_segment_bounds(kernel,source,receiver)
    line,line_meta=infinite_track_first_scattering_bounds(kernel,source,receiver)
    assert glass_meta['receiver_surface_factor']==4. and point_meta['receiver_surface_factor']==1.
    assert line_meta['receiver_surface_factor']==1.
    # the glass is nearer (r_min - a) and takes 4 A_OM
    assert point[0]<glass[0]
    # the point bound is the recorded factor times A_OM A_max sum_b N_b R_b
    from lighthit.prompt import spectral_tables
    from lighthit.muon.track_first_bounds import (BOUND_ROUNDOFF,acceptance_upper,cone_separation,
                                                  photons_at_nodes,piece_geometry,ray_response,round_up)
    tables=spectral_tables(kernel);geometry=piece_geometry(source,receiver)
    separation=cone_separation(geometry,beta=source.beta,n_phase=tables['phase_index'][None,:],glass_radius_m=0.)
    response=ray_response(separation,glass_distance_m=geometry.r_min_m,tables=tables,phase=HenyeyGreenstein(.9))
    photons=photons_at_nodes(source.coefficient0,source.coefficient2,tables)
    acceptance_max=acceptance_upper(np.asarray(kernel.acceptance()['alpha']))
    expected=round_up(point_meta['receiver_surface_factor']*1.*acceptance_max*(photons*response).sum(axis=1),
                      BOUND_ROUNDOFF)
    np.testing.assert_allclose(point,expected,rtol=1e-15)
    # the point integral of test_far_segment_charge_bound_exceeds_independent_positive_ray_integral
    x,w=np.polynomial.legendre.leggauss(16);positions=-400+(x+1)*50;sw=w*50
    phi=(np.arange(96)+.5)*2*np.pi/96;cone=1/1.34
    directions=np.column_stack((np.sqrt(1-cone**2)*np.cos(phi),np.sqrt(1-cone**2)*np.sin(phi),np.full(len(phi),cone)))
    y,v=np.polynomial.legendre.leggauss(128);t=(y+1)/2
    ell=30*t/(1-t);lw=v/2*30/(1-t)**2
    result=0.
    for z,weight in zip(positions,sw):
        R=np.array([30.,0.,-z]);last=R-directions[:,None,:]*ell[None,:,None]
        distance=np.linalg.norm(last,axis=2)
        cosine=np.sum(last*directions[:,None,:],axis=2)/distance
        phase=(1-.9**2)/(4*np.pi*(1+.9**2-2*.9*cosine)**1.5)
        integral=.015*np.exp(-.065*(ell[None,:]+distance))*phase/distance**2
        result+=weight*np.mean(integral@lw)
    result*=(1-1/1.34**2)/480**2
    assert 0<result<point[0]


def test_ray_response_covers_the_roundoff_of_delta_near_the_cone_crossing():
    """Just above CONE_CROSSING_RAD the true angle may be smaller than the computed one by the roundoff of
    delta (5.5 eps pi, DELTA_ROUNDOFF_RAD); the rounded-up response still bounds the response there."""
    from lighthit.muon.track_first_bounds import (BOUND_ROUNDOFF,CONE_CROSSING_RAD,ConeSeparation,ray_response,
                                                  round_up)
    g,mus,mut,r=.9,.015,.065,10.
    def closed_form(delta):
        hg=(1-g*g)/(4*np.pi*(1+g*g-2*g*np.cos(delta))**1.5)
        pencil=mus*hg*np.exp(-mut*r)/(mut*2*np.sin(delta/2)**2*(r*np.sin(delta))**2)
        angle=mus*np.exp(-mut*r)/r*float(hg_angle_integral_over_sine_upper(delta,g))
        return min(pencil,angle)
    tables=dict(mus=np.array([mus]),mut=np.array([mut]))
    for delta in (2*CONE_CROSSING_RAD,1e-9,1e-6):
        response=ray_response(ConeSeparation(emitting=np.array([[True]]),delta=np.array([[delta]])),
                              glass_distance_m=np.array([r]),tables=tables,phase=HenyeyGreenstein(g))[0,0]
        true_delta=delta-5.5*np.finfo(float).eps*np.pi
        assert round_up(response,BOUND_ROUNDOFF)>=closed_form(true_delta)


def test_finite_ray_bound_without_extinction_is_zero_not_nan():
    """mu_t = 0 (and so mu_s = 0) gives no order 1: the finite-ray bound is 0, with no 0/0."""
    import warnings
    from lighthit.muon.track_first_bounds import ConeSeparation,first_scattering_segment_bounds,ray_response
    kernel,source=bound_case();sample=kernel.medium.sample
    def transparent(w):
        values=sample(w);values['scattering_per_m'][:]=0.;values['absorption_per_m'][:]=0.
        return values
    kernel.medium.sample=transparent
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        bound,_=first_scattering_segment_bounds(kernel,source,np.array([30.,0.,0.]))
    np.testing.assert_array_equal(bound,[0.])
    # mu_t = 0 alone: the pencil form is no bound, the angular form is
    response=ray_response(ConeSeparation(emitting=np.array([[True]]),delta=np.array([[.5]])),
                          glass_distance_m=np.array([10.]),tables=dict(mus=np.array([.01]),mut=np.array([0.])),phase=HenyeyGreenstein(.9))
    assert 0<response[0,0]<np.inf
