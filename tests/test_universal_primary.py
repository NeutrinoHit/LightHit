"""Routing/selection controls for the universal primary assembler."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import pytest

pytest.importorskip('numba')
import lighthit as lh
import lighthit.muon.universal_primary as transport
from lighthit.muon.track_ge2_atlas import track_ge2_optics_metadata


def setup():
    m=lh.SpectralMedium([350.,610.],[.05,.05],[0.,0.],[1.35,1.35],[1.4,1.4])
    def efficiency(w):return np.ones_like(w)*.2
    efficiency.wavelength_knots_nm=np.array([350.,610.])
    d=lh.DetectorArray([[10.,0.,25.]],[[0.,0.,-1.]],.05,lambda x:np.ones_like(x),efficiency,
        receiver_surface=lh.SphereSurface(.216))
    k=lh.TransportKernel(m,d,lh.KernelConfig(omega_per_ns=np.linspace(0,1.2,65),threshold_pe=.01))
    s=lh.SpectralLightElements(np.zeros((1,3)),np.array([[0.,0.,1.]]),np.array([50.]),
        np.array([1e8]),np.array([-1e8]),np.ones(1),np.zeros(1),np.array([50/.299792458]),
        np.zeros(1,int),np.zeros(1,int),cone_model='spectral')
    return k,s


class First:
    radii_m=np.array([3.,300.]);x_edges=np.array([-8.5,8.5])
    metadata={'speed_m_per_ns':.299792458};resident_bytes=0;time_row_loads=0
    def __init__(self,value):self.value=value;self.time_calls=0
    def validate_kernel(self,k):return True
    def query_charge_many(self,rho_m,*a,**kw):return np.full(len(rho_m),self.value)
    def query(self,rho,look,lo,hi,t,**kw):
        self.time_calls+=1
        return self.value,np.full(len(t)-1,self.value/(len(t)-1))
    def query_many(self,rho_m,orientation,u_low_m,u_high_m,edges_ns,shift_ns,**kw):
        self.time_calls += 1
        count = len(rho_m)
        bins = len(edges_ns) - 1
        return (np.full(count, self.value), np.full((count, bins), self.value / bins), np.ones(count, bool))


class Ge2:
    impact_nodes_m=np.array([3.01,300.]);omega_per_ns=np.linspace(0,1.2,65)
    resident_bytes=0;full_row_loads=0
    def __init__(self,k,value):
        self.metadata=track_ge2_optics_metadata(k);self.value=value;self.time_calls=0
    def query_supported(self,*a,**kw):return True
    def query_supported_many(self,rho,*a,**kw):return np.ones(len(rho),bool)
    def segment_charge_many(self,impact_m,*a,**kw):return np.full(len(impact_m),self.value)
    def segment(self,*a,**kw):
        self.time_calls+=1
        return self.value*np.exp(-self.omega_per_ns)
    def segment_many(self,impact_m,*a,**kw):
        self.time_calls += 1
        return np.tile(self.value * np.exp(-self.omega_per_ns), (len(impact_m), 1))


@pytest.mark.parametrize('level,expected_active',[(.2,True),(0.,False)])
def test_charge_then_selected_time_profiles(monkeypatch,level,expected_active):
    k,s=setup();first=First(level);ge2=Ge2(k,level)
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    r=transport.transport_universal_primary(k, s, first_store=first, ge2_store=ge2)
    np.testing.assert_allclose(r.charge_orders_pe,[[0.,level,level]])
    assert r.active.tolist()==[expected_active]
    assert first.time_calls==int(expected_active) and ge2.time_calls==int(expected_active)
    assert r.metadata['q1_fallback_oms']==0 and r.metadata['ge2_fallback_pairs']==0
    assert r.metadata['secondaries_computed'] is False
    if not expected_active:np.testing.assert_array_equal(r.bins_orders_pe,0.)


def test_optical_mismatch_and_missing_primary_rejected():
    k,s=setup();first=First(.2);ge2=Ge2(k,.2)
    ge2.metadata['optics_fingerprint']='different'
    with pytest.raises(ValueError,match='optical contract'):
        transport.transport_universal_primary(k, s, first_store=first, ge2_store=ge2)
    with pytest.raises(ValueError,match='primary UID'):
        transport.transport_universal_primary(k, replace(s, uid=np.array([9])), first_store=first, ge2_store=Ge2(k, .2))


def test_batched_geometry_preserves_independent_track_receiver_frames(monkeypatch):
    k,s=setup();d=k.detector
    positions=np.array([[10.,4.,25.],[-20.,3.,60.]])
    normals=np.array([[0.,0.,-1.],[.6,.8,0.]])
    k.detector=replace(d,positions_m=positions,orientations=normals,effective_area_m2=np.repeat(d.effective_area_m2,2))
    directions=np.array([[0.,0.,1.],[.1,.02,np.sqrt(1-.1**2-.02**2)]])
    starts=np.array([[0.,0.,0.],[2.,1.,50.]])
    s=lh.SpectralLightElements(starts,directions,np.array([50.,48.]),np.full(2,1e8),np.full(2,-1e8),
        np.ones(2),np.array([0.,200.]),np.array([50/.299792458,200+48/.299792458]),
        np.arange(2),np.zeros(2,int),cone_model='spectral')
    def zero(k,s,*a,**kw):
        n=len(k.detector.positions_m)
        return np.zeros(n),np.zeros((n,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    first=First(0.);captured=[]
    def query(rho_m,orientation,u_low_m,u_high_m,**kw):
        captured.append((rho_m.copy(), orientation.copy(), u_low_m.copy(), u_high_m.copy()))
        return np.zeros(len(rho_m))
    first.query_charge_many=query
    transport.transport_universal_primary(k, s, first_store=first, ge2_store=Ge2(k,0.))
    expected=[]
    for pos,normal in zip(positions,normals):
        for start,axis,length in zip(starts,directions,s.length_m):
            delta=pos-start;z=delta@axis;radial=delta-z*axis;rho=np.linalg.norm(radial)
            ex=radial/rho;ey=np.cross(axis,ex)
            expected.append((rho,np.array([normal@ex,normal@ey,normal@axis]),z-length,z))
    assert len(captured)==1
    for column,values in zip(captured[0],zip(*expected)):
        np.testing.assert_allclose(column,np.array(values),rtol=1e-14,atol=1e-14)


def test_weak_beta_tail_has_one_charge_pass_and_no_time_pass(monkeypatch):
    import lighthit.muon.ge2_beta_response as beta_response
    k,s=setup();s=replace(s,beta=np.array([.99]),coefficient2=-s.coefficient0/.99**2)
    calls=[]
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    monkeypatch.setattr(transport,'combined_first_scattering_segment_bounds',lambda k,s,*a,**kw:(np.ones(len(s)),{}))
    monkeypatch.setattr(transport,'first_scattering_charge_only',lambda *a,**kw:(np.array([.001]),{}))
    def batch(k,s,*a,**kw):
        calls.append(len(s))
        return SimpleNamespace(charge_pe=np.array([.002]),metadata={'test':True})
    monkeypatch.setattr(beta_response,'transport_ge2_tail_batch',batch)
    def forbidden(*a,**kw):pytest.fail('weak OM must not trigger time or per-pair charge transport')
    monkeypatch.setattr(transport,'order1_integrals',forbidden)
    monkeypatch.setattr(transport.DirectGe2,'__call__',forbidden)
    result=transport.transport_universal_primary(k, s, first_store=First(0.), ge2_store=Ge2(k,0.))
    assert calls==[1]
    np.testing.assert_allclose(result.charge_orders_pe,[[0.,.001,.002]])
    assert result.metadata['ge2_direct_charge_pairs']==0
    assert result.metadata['q1_fallback_time_oms']==0


def test_charge_atlas_does_not_depend_on_clock(monkeypatch):
    k,s=setup();s=replace(s,end_ns=s.end_ns+10.)
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    def forbidden(*a,**kw):pytest.fail('stationary charge must not fall back because of clock')
    monkeypatch.setattr(transport,'first_scattering_charge_only',forbidden)
    monkeypatch.setattr(transport.DirectGe2,'__call__',forbidden)
    result=transport.transport_universal_primary(k, s, first_store=First(.001), ge2_store=Ge2(k,.002))
    np.testing.assert_allclose(result.charge_orders_pe,[[0.,.001,.002]])


@pytest.mark.parametrize('time_validated',[False,True])
def test_reduced_charge_preserves_beta_and_requires_separate_time_validation(monkeypatch,time_validated):
    from lighthit.model import WavelengthQuadrature
    k,s=setup()
    s=lh.SpectralLightElements(np.array([[0.,0.,0.],[0.,0.,50.]]),np.tile([0.,0.,1.],(2,1)),
        np.array([50.,50.]),np.array([1e8,1e8]),-np.array([1e8/.99**2,1e8/.9**2]),
        np.array([.99,.9]),np.array([0.,50/.299792458]),np.array([50/.299792458,100/.299792458]),
        np.arange(2),np.zeros(2,int),cone_model='spectral')
    cube=SimpleNamespace(metadata={'beta_min':.95},quadrature=WavelengthQuadrature([480.],[260.]),validate_optics=lambda k,**options:True)
    if time_validated:cube.metadata['first_entry_waveform_validation']={'passed':True,'betas':[.95,1.]}
    calls=[];time_calls=[]
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    monkeypatch.setattr(transport,'combined_first_scattering_segment_bounds',lambda k,s,*a,**kw:(np.ones(len(s)),{}))
    def stationary(local,source,**kw):
        calls.append((len(local.wavelength.weight_nm),source.beta.copy()))
        return np.array([.01]),{}
    def timed(local,source,**kw):
        time_calls.append((len(local.wavelength.weight_nm),source.beta.copy()))
        return np.array([.02]),np.zeros((1,len(local.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'first_scattering_charge_only',stationary)
    monkeypatch.setattr(transport,'order1_integrals',timed)
    monkeypatch.setattr(transport.DirectGe2,'__call__',lambda *a,**kw:np.zeros(65,complex) if kw["full"] else np.zeros(1,complex))
    result=transport.transport_universal_primary(k, s, first_store=First(0.), ge2_store=Ge2(k,0.),batch_beta_charge=False,first_cubature=cube)
    assert result.active.tolist()==[True]
    assert [c[0] for c in calls]==[1,2]
    np.testing.assert_array_equal(calls[0][1],[.99])
    np.testing.assert_array_equal(calls[1][1],[.9])
    if time_validated:
        assert [c[0] for c in time_calls]==[1,2]
        np.testing.assert_array_equal(time_calls[0][1],[.99])
        np.testing.assert_array_equal(time_calls[1][1],[.9])
    else:
        assert len(time_calls)==1 and time_calls[0][0]==2
        np.testing.assert_array_equal(time_calls[0][1],[.99,.9])


def test_selected_batch_integrates_unsupported_q1_only_once(monkeypatch):
    import lighthit.muon.first_time_beta as time_beta
    k,s=setup();k.config=replace(k.config,threshold_pe=0.)
    s=replace(s,beta=np.array([.99]),coefficient2=-s.coefficient0/.99**2)
    monkeypatch.setattr(transport,'direct_ring',lambda *a,**kw:(
        np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}))
    monkeypatch.setattr(transport,'combined_first_scattering_segment_bounds',lambda k,s,*a,**kw:(np.ones(len(s)),{}))
    def forbidden(*a,**kw):pytest.fail('selected receivers must not duplicate the direct charge integral')
    monkeypatch.setattr(transport,'first_scattering_charge_only',forbidden)
    monkeypatch.setattr(transport.DirectGe2,'__call__',lambda *a,**kw:np.zeros(65,complex) if kw["full"] else np.zeros(1,complex))
    monkeypatch.setattr(time_beta,'supported_time_part',lambda kernel,part,position,normal,origin,edges,atlas:
        (0.,np.zeros(len(edges)-1),(np.arange(len(part)),np.zeros(len(part)),part.length_m),0))
    calls=[]
    def timed(local,part,**kw):
        calls.append(len(part));return np.array([.02]),np.zeros((1,len(local.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'order1_integrals',timed)
    cache=SimpleNamespace(validate_kernel=lambda k:True)
    result=transport.transport_universal_primary(k, s, first_store=First(0.), ge2_store=Ge2(k,0.),batch_beta_charge=False,first_time_beta_atlas=cache)
    assert calls==[1]
    np.testing.assert_allclose(result.charge_orders_pe,[[0.,.02,0.]])
    assert result.metadata['q1_charge_deferred_to_time']


@pytest.mark.parametrize('beta_charge',[.02,-2e-6])
def test_beta_charge_modes_replace_charge_fallback_but_keep_actual_beta_time(monkeypatch,beta_charge):
    k,s=setup();s=replace(s,beta=np.array([.995]),coefficient2=-s.coefficient0/.995**2)
    calls=[]
    beta_atlas=SimpleNamespace(metadata={'beta_min':.99},resident_bytes=100,
        validate_kernel=lambda k:True,supports=lambda *a:True,supports_many=lambda rho,*a,**kw:np.ones(len(rho),bool),
        segment_charge_many=lambda rho,*a,**kw:np.full(len(rho),beta_charge))
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    monkeypatch.setattr(transport,'combined_first_scattering_segment_bounds',lambda k,s,*a,**kw:(np.ones(len(s)),{}))
    monkeypatch.setattr(transport,'first_scattering_charge_only',lambda *a,**kw:(np.array([.03]),{}))
    monkeypatch.setattr(transport,'order1_integrals',lambda k,s,**kw:(np.array([.01]),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}))
    def direct(self,rho,look,beta,clock,lo,hi,density,closest,full):
        assert full, 'charge must already be provided by the beta modes'
        calls.append(beta)
        return np.zeros(65,complex)
    monkeypatch.setattr(transport.DirectGe2,'__call__',direct)
    result=transport.transport_universal_primary(k, s, first_store=First(0.), ge2_store=Ge2(k,0.),ge2_beta_atlas=beta_atlas)
    np.testing.assert_allclose(result.charge_orders_pe,[[0.,.03,beta_charge]])
    assert result.metadata['ge2_beta_charge_pairs']==1
    assert result.metadata['ge2_direct_charge_pairs']==0
    assert result.metadata['beta_charge_batch'] is None
    assert result.metadata['ge2_beta_negative_reconstructions']==int(beta_charge<0)
    assert calls==[.995]


def test_relativistic_source_automatically_skips_unneeded_beta_modes(monkeypatch):
    k,s=setup()
    def forbidden(*a,**kw):pytest.fail('beta-one source should use the existing charge atlas')
    beta_atlas=SimpleNamespace(metadata={'beta_min':.99},resident_bytes=100,
        validate_kernel=lambda k:True,supports=forbidden,supports_many=forbidden,segment_charge_many=forbidden)
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    result=transport.transport_universal_primary(k, s, first_store=First(.001), ge2_store=Ge2(k,.002),ge2_beta_atlas=beta_atlas)
    np.testing.assert_allclose(result.charge_orders_pe,[[0.,.001,.002]])
    assert result.metadata['ge2_beta_charge_requested'] is True
    assert result.metadata['ge2_beta_charge_active'] is False


@pytest.mark.parametrize('bad',[False,True])
def test_q1_beta_charge_partition_and_selected_exact_refinement(monkeypatch,bad):
    k,s=setup();s=replace(s,length_m=np.array([200.]),end_ns=np.array([200/.299792458]),
        beta=np.array([.9995]),coefficient2=-s.coefficient0/.9995**2)
    total=float(s.coefficient0.sum());direct_mass=[]
    def cache(rho,look,lo,hi,beta,**kw):
        return np.full(len(rho),-.001) if bad else .03*np.asarray(kw['coefficient0_per_m'])*(hi-lo)/total
    beta_atlas=SimpleNamespace(metadata={'beta_min':.999},resident_bytes=100,
        validate_kernel=lambda k:True,supports=lambda *a:True,supports_many=lambda rho,*a,**kw:np.ones(len(rho),bool),query_charge_many=cache)
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    monkeypatch.setattr(transport,'combined_first_scattering_segment_bounds',lambda k,s,*a,**kw:(np.ones(len(s)),{}))
    def stationary(k,part,**kw):
        direct_mass.append(float(part.coefficient0.sum()))
        return np.array([.02*part.coefficient0.sum()/total]),{}
    def timed(k,part,**kw):
        np.testing.assert_allclose(part.coefficient0.sum(),total)
        return np.array([.02]),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'first_scattering_charge_only',stationary)
    monkeypatch.setattr(transport,'order1_integrals',timed)
    monkeypatch.setattr(transport.DirectGe2,'__call__',lambda *a,**kw:np.zeros(65,complex) if kw["full"] else np.zeros(1,complex))
    result=transport.transport_universal_primary(k, s, first_store=First(0.), ge2_store=Ge2(k,0.),batch_beta_charge=False,first_beta_atlas=beta_atlas)
    np.testing.assert_allclose(result.charge_orders_pe,[[0.,.02,0.]])
    assert result.metadata['q1_beta_failed_pairs']==int(bad)
    assert result.metadata['q1_beta_charge_pairs']==int(not bad)
    np.testing.assert_allclose(sum(direct_mass),total if bad else .45*total)


def test_relativistic_source_skips_q1_shape_mode(monkeypatch):
    k,s=setup()
    def forbidden(*a,**kw):pytest.fail('no Q1 beta correction needed for beta-one source')
    mode=SimpleNamespace(metadata={'beta_min':.999},resident_bytes=100,
        validate_kernel=lambda k:True,supports=forbidden,supports_many=forbidden,query_charge_many=forbidden)
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    r=transport.transport_universal_primary(k, s, first_store=First(.001), ge2_store=Ge2(k,.002),first_beta_atlas=mode)
    assert r.metadata['q1_beta_charge_requested'] is True
    assert r.metadata['q1_beta_charge_active'] is False


def _far_short_piece(om_position):
    """A 5 cm piece at the origin along z and one OM at ``om_position``."""
    k,s=setup()
    k.detector=replace(k.detector,positions_m=np.array([om_position],float))
    s=replace(s,length_m=np.array([.05]),coefficient0=np.array([1e5]),coefficient2=np.array([-1e5]),
        end_ns=np.array([.05/.299792458]))
    return k,s


def _no_first_order(monkeypatch):
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    monkeypatch.setattr(transport,'combined_first_scattering_segment_bounds',lambda k,s,*a,**kw:(np.ones(len(s)),{}))
    monkeypatch.setattr(transport,'first_scattering_charge_only',lambda *a,**kw:(np.zeros(1),{}))


def test_line_passing_an_om_far_from_the_piece_is_not_near_field(monkeypatch):
    # The line of the piece passes 0.5 m from the OM, the piece itself is 100 m
    # away: the order >=2 integral goes to the direct fallback, not to an error.
    k,s=_far_short_piece([.5,0.,100.])
    _no_first_order(monkeypatch)
    calls=[]
    def direct(self,rho,look,beta,clock,lo,hi,density,closest,full):
        calls.append((rho,lo,hi));return np.zeros(65,complex)
    monkeypatch.setattr(transport.DirectGe2,'__call__',direct)
    result=transport.transport_universal_primary(k, s, first_store=First(0.), ge2_store=Ge2(k,0.))
    assert result.metadata['ge2_fallback_pairs']==1
    (rho,lo,hi),=calls
    assert rho==pytest.approx(.5) and lo==pytest.approx(99.95) and hi==pytest.approx(100.)


def test_part_of_a_piece_inside_the_inner_radius_is_left_to_the_near_field(monkeypatch):
    # A 10 m piece passes 1 m from the OM: only its part closer than 3 m
    # (|x| < sqrt(8)) leaves the tables; the rest goes to the direct fallback.
    k,s=_far_short_piece([1.,0.,5.])
    s=replace(s,length_m=np.array([10.]),end_ns=np.array([10/.299792458]))
    _no_first_order(monkeypatch)
    calls=[]
    def direct(self,rho,look,beta,clock,lo,hi,density,closest,full):
        calls.append((lo,hi));return np.zeros(65,complex)
    monkeypatch.setattr(transport.DirectGe2,'__call__',direct)
    result=transport.transport_universal_primary(k, s, first_store=First(0.), ge2_store=Ge2(k,0.))
    inner=np.sqrt(8.)
    np.testing.assert_allclose(sorted(calls),[(-5.,-inner),(inner,5.)])
    assert result.metadata['ge2_near_field_oms']==[0]


def test_cone_evaluator_accepts_small_impact_only_outside_the_radial_minimum():
    from lighthit.muon.track_ge2_primitive import cone_point_evaluator
    coefficients=np.zeros((1,2,3,3,4,3),np.complex64)
    bundle=dict(degree=2,acceptance_degree=1,omega=np.array([0.,.3,.6]),
        pair_lambda=np.array([0,1,1]),pair_mu=np.array([0,0,1]),
        log_r=np.log([3.,20.,300.]),coefficients=coefficients,absorption=np.array([.03]),
        speed=np.array([.22]),phase='flight')
    evaluate=cone_point_evaluator(bundle,impact_m=.5,look=np.array([0.,0.,1.]),alpha=np.array([4*np.pi,1.]),
        wavelength_nm=np.array([480.]),wavelength_weight_nm=np.ones(1),phase_index=np.array([1.35]),
        efficiency=np.ones(1),effective_area_m2=.05,backend='fused-looks')
    assert np.isfinite(evaluate(np.array([-100.,-50.]))).all()
    with pytest.raises(ValueError,match='radial minimum'):
        evaluate(np.array([-100.,-1.]))


def test_piece_inside_atlas_agrees_with_direct_charge(tmp_path):
    """Check the builder's 1% charge target between nodes against spatial Gauss quadrature."""
    from test_track_ge2_disk_atlas import OPTICS, cone_atlas
    from lighthit.muon.track_ge2_primitive import cone_point_evaluator
    from lighthit.muon.filon_ge2 import gauss_points

    atlas, bundle = cone_atlas(tmp_path)
    look = np.array([.6, 0., .8])
    points = gauss_points(-20., 20., order=24)
    for impact_m in (5., 7.5, 11.):
        evaluate = cone_point_evaluator(bundle, impact_m=impact_m, look=look, **OPTICS)
        direct = points.weights_m @ evaluate(points.u_m)[:, 0].real
        cached = atlas.segment_charge(impact_m, look, u_start_m=20., u_end_m=-20.)
        assert cached == pytest.approx(direct, rel=.01)


def test_omitted_prefix_bounds_the_measured_tail():
    """Compare a nonempty, proper omitted prefix with the explicit positive spectral integral."""
    from lighthit.examples.glass_tables import example_glass_kernel
    from lighthit.muon.optics_contract import primary_spectral_quadrature

    kernel = example_glass_kernel(np.array([[12., 0., 0.]]))
    kernel.wavelength = primary_spectral_quadrature(kernel.medium, kernel.detector, efficiency_knots_nm=[])
    source = lh.CherenkovTrack([0., 0., -15.], [0., 0., 1.], 30., cone_model="spectral").to_elements(step_m=5.)
    bounds = transport.combined_first_scattering_segment_bounds(
        kernel, source, kernel.detector.positions_m[0], effective_area_m2=kernel.detector.effective_area_m2[0]).bounds_pe
    budget = np.sort(bounds)[:2].sum()
    omit = transport._omitted(bounds, budget)
    assert omit.sum() == 2
    measured = transport.first_scattering_charge_only(kernel, source.subset(omit)).charge_pe[0]
    assert 0 < measured <= bounds[omit].sum() <= budget


def test_physical_tolerance_after_two_splits():
    """A common fraction changes the ratio of the coefficients by roundoff only."""
    from lighthit.direct_ring import example_step
    piece = example_step(beta=.995, length_m=1.)
    for divisor in (3, 7):
        piece = transport.split_source(piece, transport.PieceIntervals.from_rows([(0, 0., piece.length_m[0] / divisor)]))
    assert transport._physical(piece).all()
    assert not transport._physical(replace(piece, coefficient2=piece.coefficient2 * (1 + 2 * transport.PHYSICAL_RTOL))).any()


def test_example_inputs_pass_the_atlas_charge_through_in_orders_one_and_two():
    kernel,muon,first,ge2=transport._example_inputs()
    r=transport.transport_universal_primary(kernel,muon,first_store=first,ge2_store=ge2,skip_ballistic=True)
    np.testing.assert_allclose(r.charge_orders_pe,[[0.,.2,.2]])
    np.testing.assert_allclose(r.bins_orders_pe[0,:,1].sum(),.2)
    assert r.spectrum_ge2_pe.shape==(65,1)


def test_closest_approach_and_axial_frame_of_a_piece():
    from lighthit.muon.primary_polyline import example_track
    frame=transport.piece_frame(example_track(),np.array([3.,4.,1.]))
    np.testing.assert_allclose(frame.rho_m,5.)
    one=transport.piece_frame(transport.split_source(example_track(),transport.PieceIntervals.from_rows([(0,0.,1.)])),
                              np.array([0.,0.,.5]))
    assert one.rho_m.tolist()==[0.]


def test_piece_intervals_from_columns_and_empty_rows():
    empty=transport.PieceIntervals.from_rows([])
    assert len(empty)==0 and empty.low_m.dtype==float
    columns=transport.PieceIntervals.from_columns((np.array([2,0]),np.array([0.,1.]),np.array([1.,2.])))
    assert columns.index.tolist()==[2,0] and len(columns)==2


def test_absolute_spectrum_has_the_readout_sign_and_active_mask_uses_nonnegative_charge():
    omega=np.array([0.,.5])
    spectra=np.array([[1.,1.]],complex)
    np.testing.assert_allclose(transport._absolute_spectrum(spectra,omega,np.array([4.]))[:,0],np.exp(1j*omega*4.))
    charge=np.array([[0.,-5.,1.],[.2,.2,.2]])
    assert transport._active_mask(charge,.5).tolist()==[True,True]
    assert transport._active_mask(charge,.7).tolist()==[True,False]


def test_result_carries_time_mask_omitted_bounds_and_near_field_oms_as_fields(monkeypatch):
    k,s=setup();first=First(.2);ge2=Ge2(k,.2)
    def zero(k,s,*a,**kw):return np.zeros(1),np.zeros((1,len(k.config.relative_time_edges_ns)-1)),{}
    monkeypatch.setattr(transport,'direct_ring',zero)
    result=transport.transport_universal_primary(k, s, first_store=first, ge2_store=ge2)
    assert result.time_computed.tolist()==result.metadata['time_computed_mask']
    assert result.omitted_order1_bound_pe.tolist()==result.metadata['q1_omitted_bound_pe']
    assert list(result.near_field_oms)==result.metadata['ge2_near_field_oms']


def test_stopwatch_records_wall_and_cpu_and_adds_on_request():
    timings={}
    with transport._stopwatch(timings,'a'):pass
    first=dict(timings)
    with transport._stopwatch(timings,'a',add=True):pass
    assert sorted(first)==['a_cpu_seconds','a_wall_seconds']
    assert all(timings[key]>=first[key]>=0. for key in first)


def test_omitted_tail_keeps_the_intervals_outside_the_budget():
    bounds=np.array([.4,.1,.3])
    assert transport._omitted(bounds,.05).tolist()==[False,False,False]
    assert transport._omitted(bounds,1.).tolist()==[True,True,True]


def test_input_errors_name_the_wrong_value():
    k,s=setup()
    with pytest.raises(ValueError,match='uid 0'):
        transport.transport_universal_primary(k, replace(s,uid=np.array([9])), first_store=First(.2), ge2_store=Ge2(k,.2))
    with pytest.raises(ValueError,match='got shape'):
        transport.transport_universal_primary(k, s, first_store=First(.2), ge2_store=Ge2(k,.2), time_origin_ns=np.zeros(3))
    with pytest.raises(ValueError,match="'bad'"):
        transport.DirectGe2(k,None,quadrature='bad')


def test_axial_piece_raises_inside_the_outer_radius_not_only_the_inner_ball():
    """rho = 0 with u in [2, 12]: outside r_min = 1, inside r_max = 20, so the shell refuses it."""
    frame=transport.PieceFrame(z_m=np.array([12.]),radial_m=np.zeros((1,3)),rho_m=np.array([0.]))
    with pytest.raises(transport.MuonTrackRefused,match='centre of OM 0'):
        transport._radial_shell(frame,np.array([10.]),(1.,20.),om=0,near_oms=set())


def test_axial_piece_beyond_the_outer_radius_is_left_out_without_error():
    frame=transport.PieceFrame(z_m=np.array([40.]),radial_m=np.zeros((1,3)),rho_m=np.array([0.]))
    assert len(transport._radial_shell(frame,np.array([10.]),(1.,20.),om=0,near_oms=set()))==0


def test_om_areas_that_differ_are_refused_before_any_direct_charge():
    # DirectGe2 and the packs carry one area (the first OM's); the optics
    # contract of the packs and of the atlas refuses a detector whose areas
    # differ, so no charge is ever computed with another OM's area.
    k,_=setup()
    k.detector=replace(k.detector,positions_m=np.array([[.5,0.,100.],[-.5,0.,100.]]),
        orientations=np.array([[0.,0.,-1.],[0.,0.,-1.]]),effective_area_m2=np.array([.05,.15]))
    with pytest.raises(ValueError,match='one shared OM area'):
        track_ge2_optics_metadata(k)
