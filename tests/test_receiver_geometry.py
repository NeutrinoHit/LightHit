"""Wavelength-independent sphere geometry and analytic one-band folding."""
import numpy as np
import pytest
from scipy.integrate import quad_vec
from scipy.interpolate import PchipInterpolator
from lighthit.receiver import SphereSurface
from lighthit.receiver_geometry import ReceiverGeometry,ReceiverGeometryConfig
from lighthit.receiver_first import first_entry_profile
from lighthit.receiver_first_fold import fold_first_entry,acceptance_moment_weights
from lighthit._receiver_geometry_fold import fold_coefficients


def test_exponential_polynomial_fold_and_positive_clock_ramps():
    paths=np.array([1.,1.2,2.,5.]);cdf=np.stack([paths,paths**2,paths**3],axis=-1)
    curve=PchipInterpolator(paths,cdf,axis=0);edges=np.arange(2.,26.,.3)
    for mu in [.0001,.2,10.]:
        for width in [0.,1e-7,.8,8.]:
            folded=fold_coefficients(path=paths,coeff=curve.c,extinction_per_m=mu,scattering_per_m=.02,
                speed_m_per_ns=.22,edges=edges,
                clock_width=width)
            charge=folded.charge
            value=folded.cdf
            density=lambda s:np.exp(-mu*s)*curve(s,1)*.02
            expected=quad_vec(density,paths[0],paths[-1],points=paths[1:-1],epsabs=1e-14,epsrel=1e-12)[0]
            np.testing.assert_allclose(charge,expected,rtol=2e-12,atol=1e-14)
            for i in [0,15,40,70]:
                lo=.22*(edges[i]-width/2);hi=.22*(edges[i]+width/2)
                weight=(lambda s:float(s<=hi)) if width==0 else (lambda s:np.clip((hi-s)/(.22*width),0.,1.))
                points=[s for s in [*paths[1:-1],lo,hi] if paths[0]<s<paths[-1]]
                ref=quad_vec(lambda s:density(s)*weight(s),paths[0],paths[-1],points=points,epsabs=1e-14)[0]
                np.testing.assert_allclose(value[i],ref,rtol=2e-10,atol=1e-14)


@pytest.fixture(scope='module')
def geometry():
    return ReceiverGeometry.build(radii_unit=np.array([14.,14.7,15.435]),g=.5,max_excess_unit=300.,
        config=ReceiverGeometryConfig(hit_nodes=17,miss_nodes=65,path_grid_nodes=513,path_nodes=256))


def test_geometry_fold_matches_direct_physical_paths_and_radius_scaling(geometry,tmp_path):
    R=.216;r=14.3*R;cap=np.arcsin(R/r);edges=np.arange(12.,60.,.5)
    angular=acceptance_moment_weights([.3,.4,np.sqrt(.75)],[1.,.2,.1])
    for theta in [0.,.7*cap,1.02*cap,.6,2.5]:
        extent=np.nextafter(np.sqrt((r-R)*(r+R)),np.inf) if theta<=cap else R*(14.3+300.)
        direct=first_entry_profile(SphereSurface(R),distance_m=r,direction_cosine=np.cos(theta),g=.5,
            max_path_m=extent,path_nodes=256)
        ref=fold_first_entry(direct,extinction_per_m=[.1],scattering_per_m=[.02],speed_m_per_ns=[.22],
            spectral_weights=[[1.,0.]],time_edges_ns=edges)
        folded=geometry.fold(r,theta,SphereSurface(R),extinction_per_m=.1,
            scattering_per_m=.02,speed_m_per_ns=.22,time_edges_ns=edges)
        q=folded.charge
        f=folded.cdf
        tail=folded.tail_bound
        target=ref.charge[0]@angular
        assert abs(q@angular/target-1)<.03
        assert np.sum(abs(np.diff(f@angular)-np.diff(ref.cumulative[:,0]@angular)))/target<.03
        assert (tail==0)==(theta<=cap)
    geometry.save(tmp_path);loaded=ReceiverGeometry.load(tmp_path)
    before=geometry.profile(r,.4,SphereSurface(R))
    after=loaded.profile(r,.4,SphereSurface(R))
    np.testing.assert_array_equal(after.path_m,before.path_m)
    np.testing.assert_array_equal(after.cumulative_m_inv,before.cumulative_m_inv)
    # A geometrically similar receiver rescales paths by R and geometry by 1/R.
    larger=geometry.profile(2*r,.4,SphereSurface(2*R))
    np.testing.assert_array_equal(larger.path_m,2*before.path_m)
    np.testing.assert_array_equal(larger.cumulative_m_inv,before.cumulative_m_inv/2)


def test_parallel_geometry_uses_one_path_coordinate_for_all_blocks(tmp_path):
    cfg=ReceiverGeometryConfig(hit_nodes=3,miss_nodes=3,path_grid_nodes=17,path_nodes=16,path_order=4,scatter_order=8)
    options=dict(radii_unit=np.array([2.,2.1,2.2,2.3]),g=.5,max_excess_unit=20.,config=cfg)
    direct=ReceiverGeometry.build(**options)
    parallel=ReceiverGeometry.build_parallel(**options,output=tmp_path,jobs=2)
    for name in ('hit_cdf','hit_total','hit_entry','miss_cdf','miss_total'):
        np.testing.assert_array_equal(getattr(parallel,name),getattr(direct,name))


def test_compiled_scalar_pchip_matches_nonuniform_flat_and_turning_panels():
    from lighthit._receiver_geometry_lookup import pchip_coefficients
    path=np.array([1.,1.01,1.7,2.,5.,8.])
    for y in [np.array([0.,.3,.3,.35,.8,1.]),np.array([0.,.3,-.1,.35,.8,.6])]:
        actual=pchip_coefficients(path,y)[:,:,0]
        np.testing.assert_allclose(actual,PchipInterpolator(path,y).c,rtol=1e-12,atol=1e-12)


def test_compiled_partial_spectrum_matches_readable_moment_folds(geometry):
    R=.216;r=np.array([14.1,14.3,15.])*R
    angle=np.array([.01,.2,2.]);clock=np.array([.1,-.2,.3]);spread=np.array([0.,.8,.4])
    angular=acceptance_moment_weights([.3,.4,np.sqrt(.75)],[1.,.2,.1])
    moments=np.stack([np.array([[w],[-w]])*angular for w in [1.,.4,.2]])
    t=dict(mut=np.array([.1]),mus=np.array([.02]),speed=np.array([.22]),s0w=np.array([1.]),s2w=np.array([.5]))
    edges=np.arange(10.,70.,.5);q0=0.;f0=np.zeros(len(edges))
    for ri,ai,ci,wi,mi in zip(r,angle,clock,spread,moments):
        folded=geometry.fold(ri,ai,SphereSurface(R),extinction_per_m=.1,scattering_per_m=.02,
            speed_m_per_ns=.22,time_edges_ns=edges-ci,clock_width_ns=wi)
        coef=mi[0]+.5*mi[1]
        q0+=folded.charge@coef
        f0+=folded.cdf@coef
    response=geometry.sum_groups(r,angle,clock,spread,moments,edges,surface=SphereSurface(R),tables=t)
    q=response.charge
    b=response.bins
    bound=response.tail_bound
    assert abs(q/q0-1)<.001
    assert np.sum(abs(b-np.diff(f0)))/q0<.003
    assert bound>=0
    assert b.min()>-1e-13


def test_orientation_linear_panels_match_refined_moment_folds(geometry):
    from lighthit._receiver_geometry_lookup import sum_linear_pencils
    r=14.3*.216;theta=.2;edges=np.arange(10.,70.,.5)
    looks=np.array([[0.,0.,1.],[.3,.4,np.sqrt(.75)],[.8,.6,0.]])
    poly=np.array([1.,.2,.1,.03]);R=.216
    response=sum_linear_pencils(radii=np.array([r]),angles=np.array([theta]),clocks=np.array([.1]),
        source_weight=np.array([1.]),direction=np.array([[0.,0.,1.]]),basis_x=np.array([[1.,0.,0.]]),
        looks=looks,polynomial=poly,edges=edges,R=R,g=geometry.g,log_radii=np.log(geometry.radii_unit*R),
        maximum=geometry.path_u_max,max_excess=geometry.max_excess_unit,hit_cdf=geometry.hit_cdf,
        hit_total=geometry.hit_total,miss_cdf=geometry.miss_cdf,miss_total=geometry.miss_total,
        extinction_per_m=.1,scattering_per_m=.02,speed_m_per_ns=.22)
    q=response.charge
    b=response.bins
    reference=geometry.fold(r,theta,SphereSurface(R),extinction_per_m=.1,scattering_per_m=.02,
        speed_m_per_ns=.22,time_edges_ns=edges-.1)
    refq=reference.charge
    reff=reference.cdf
    for j,look in enumerate(looks):
        weight=acceptance_moment_weights(look,poly);expected=refq@weight
        assert abs(q[j]/expected-1)<.003
        assert abs(b[j]-np.diff(reff@weight)).sum()/expected<.005
        assert b[j].min()>-1e-14


def test_segment_cone_quadrature_preserves_mass_at_glass_grazing():
    from lighthit._receiver_segment_numba import segment_pencils
    axis=np.array([0.,0.,1.]);receiver=np.array([3.2,0.,0.]);cone=1/1.35
    root=3.2*cone/np.sqrt(1-cone*cone)
    ax,aw=np.polynomial.legendre.leggauss(3);gx,gw=np.polynomial.legendre.leggauss(4)
    rays=segment_pencils(receiver=receiver,start=np.array([0.,0.,-root-.5]),axis=axis,length=1.,density=1.,
        cone=cone,t0=0.,dtda=3.4,origin=0.,R=.216,speed=.22,front_width=2.5,grade_ratio=.3,grade_min=1e-4,
        max_relative=.5,phi_panel=1.,phi_uniform=16,max_breaks=20000,ax=ax,aw=aw,gx=gx,gw=gw)
    assert np.sum(rays.weights)==pytest.approx(1.,rel=3e-8)
    np.testing.assert_allclose(np.linalg.norm(rays.directions,axis=1),1.,atol=1e-14)
    hit=rays.angles<np.arcsin(.216/rays.radii)
    assert hit.any() and (~hit).any()
