"""Beta interpolation preserves FT yield, source clocks and exact fallbacks."""
from types import SimpleNamespace
from dataclasses import replace
import numpy as np
import lighthit as lh
from lighthit.muon.first_time_beta import FirstTimeBetaAtlas,supported_time_part
from lighthit.constants import C_VACUUM_M_PER_NS


class UniformResponse:
    radii_m=np.array([3.,10.]);x_edges=np.array([-8.5,8.5])
    def __init__(self,beta):self.beta=beta
    def query(self,rho_m,orientation,u_low_m,u_high_m,tau_edges_ns,*,coefficient0_per_m):
        rho,lo,hi,edges=rho_m,u_low_m,u_high_m,tau_edges_ns
        # Exact one-band FT yield times a normalized positive time measure.
        charge=coefficient0_per_m*(hi-lo)*(1-.5/self.beta**2)
        cdf=np.clip(np.asarray(edges)/10,0.,1.)
        return charge,charge*np.diff(cdf)
    def query_many(self,rho_m,orientation,u_low_m,u_high_m,edges_ns,shift_ns,*,coefficient0_per_m,radial_time_origin_ns=0.):
        rho,lo,hi,edges,shift=rho_m,u_low_m,u_high_m,edges_ns,shift_ns
        values=[self.query(r,o,a,b,edges-s,coefficient0_per_m=d)
                for r,o,a,b,s,d in zip(rho,orientation,lo,hi,shift,coefficient0_per_m)]
        q=np.array([v[0] for v in values]);bins=np.array([v[1] for v in values]).reshape(len(rho),len(edges)-1)
        return q,bins,np.ones(len(rho),bool)


def atlas():
    beta=np.array([.999,1.])
    return FirstTimeBetaAtlas.from_stores(beta,[UniformResponse(b) for b in beta])


def test_at_an_anchor_the_response_is_that_anchor():
    """w = 0 or 1: the anchor's own query, bit for bit."""
    data=atlas();edges=np.array([-1.,0.,3.,7.,10.,15.]);look=np.array([0.,0.,1.])
    for beta,store in zip(data.beta,data.stores):
        q,b=data.query(4.,look,-2.,3.,edges,beta,coefficient0_per_m=2.)
        qa,ba=store.query(4.,look,-2.,3.,edges,coefficient0_per_m=2.)
        assert q==qa
        np.testing.assert_array_equal(b,ba)


def test_beta_parameter_preserves_physical_spectral_yield_and_time_mass():
    beta=.9996;edges=np.array([-1.,0.,3.,7.,10.,15.])
    q,b=atlas().query(4.,np.array([0.,0.,1.]),-2.,3.,edges,beta,coefficient0_per_m=2.)
    expected=10*(1-.5/beta**2)
    np.testing.assert_allclose(q,expected,rtol=2e-15)
    np.testing.assert_allclose(b,expected*np.array([0.,.3,.4,.3,0.]),rtol=2e-15)


def test_beta_time_uses_actual_source_origin_and_keeps_residual_clock_guard():
    beta=.9995;length=4.;clock=1/(beta*C_VACUUM_M_PER_NS)
    source=lh.SpectralLightElements(np.zeros((1,3)),np.array([[0.,0.,1.]]),np.array([length]),
        np.array([length]),np.array([-length/beta**2]),np.array([beta]),np.array([2.]),
        np.array([2.+length*clock]),np.array([0]),np.array([0]),cone_model='spectral')
    edges=np.arange(-10.,31.,2.);position=np.array([3.2,0.,2.]);normal=np.array([0.,0.,1.])
    q,b,left,count=supported_time_part(SimpleNamespace(),source,position,normal,1.,edges,atlas())
    expected_q=length*(1-.5/beta**2);shift=2.+2*clock-1.
    np.testing.assert_allclose(q,expected_q,rtol=2e-15)
    np.testing.assert_allclose(b,expected_q*np.diff(np.clip((edges-shift)/10,0,1)),rtol=2e-14,atol=1e-15)
    assert len(left[0])==0 and count==1
    changed=replace(source,end_ns=source.end_ns+.1)
    q,b,left,count=supported_time_part(SimpleNamespace(),changed,position,normal,1.,edges,atlas())
    assert q==0 and not b.any() and count==0
    assert [tuple(v) for v in zip(*left)]==[(0,0.,length)]


def test_radial_coordinate_aligns_glass_front_and_preserves_stored_nodes():
    from lighthit.muon.track_first_atlas import TrackFirstAtlas, orientation_nodes
    radii=np.array([3.,5.]);origin=1.;front=3.;width=2.
    time=np.unique(np.r_[-5.,0.,front-origin/radii,front+width-origin/radii,10.])
    _,powers,_=orientation_nodes();ql=np.zeros((2,2,10));qr=np.zeros_like(ql)
    cl=np.zeros((2,2,len(time),10));cr=np.zeros_like(cl)
    for j,r in enumerate(radii):
        ql[j,1,0]=1.;qr[j,0,0]=1.
        cdf=np.clip((time+origin/r-front)/width,0.,1.)
        cl[j,1,:,0]=cdf;cr[j,0,:,0]=cdf
    data=TrackFirstAtlas(radii,np.array([-1.,1.]),time,powers,ql,qr,cl,cr,{})
    look=np.array([0.,0.,1.]);edges=np.linspace(0.,25.,101);rho=4.
    _,actual=data.query(rho,look,-rho,rho,edges,radial_time_origin_ns=origin)
    expected=np.diff(np.clip(((edges+origin)/rho-front)/width,0.,1.))
    np.testing.assert_allclose(actual,expected,rtol=1e-13,atol=2e-16)
    for r in radii:
        before=data.query(r,look,-r,r,edges)[1]
        after=data.query(r,look,-r,r,edges,radial_time_origin_ns=origin)[1]
        np.testing.assert_array_equal(before,after)


def test_many_matches_scalar_between_and_at_anchors():
    data=atlas();edges=np.array([-1.,0.,3.,7.,10.,15.])
    beta=np.array([.9993,.9996,.999,1.,.998]);rho=np.array([4.,5.,6.,7.,8.])
    look=np.tile([0.,0.,1.],(5,1));lo=np.full(5,-2.);hi=np.full(5,3.);shift=np.array([0.,1.,-1.,2.,0.])
    q,b,ok=data.query_many(rho,look,lo,hi,edges,shift,beta,coefficient0_per_m=2.)
    assert ok.tolist()==[True,True,True,True,False]
    for p in range(4):
        qs,bs=data.query(rho[p],look[p],lo[p],hi[p],edges-shift[p],beta[p],coefficient0_per_m=2.)
        assert q[p]==qs
        np.testing.assert_array_equal(b[p],bs)


def test_leftover_intervals_cover_each_piece_once_with_the_answered_range():
    """Answered range [z - u_2, z - u_1] plus the leftovers is the whole piece; whole pieces come back [0, L]."""
    from lighthit.muon.first_time_beta import PieceFrame,leftover_intervals
    length=np.array([4.,4.,6.]);z=np.array([2.,2.,5.])
    frame=PieceFrame(z_m=z,radial_m=np.zeros((3,3)),rho_m=np.ones(3),u_low_m=np.array([-2.,-1.,0.]),
                     u_high_m=np.array([2.,1.,3.]))
    cached=np.array([1,2])
    left=leftover_intervals(length,frame,cached)
    assert left.piece.tolist()==[0,1,1,2,2]
    for piece in (1,2):
        rows=left.piece==piece
        answered=(z[piece]-frame.u_high_m[piece])-(z[piece]-frame.u_low_m[piece])
        assert np.isclose((left.high_m[rows]-left.low_m[rows]).sum()-answered,length[piece])
    assert (left.low_m[0],left.high_m[0])==(0.,4.)


def test_piece_clocks_and_shift_at_the_ideal_clock():
    """kappa = kappa_beta gives the shift t_c = t_start + kappa z - origin."""
    from lighthit.muon.first_time_beta import PieceFrame,anchor_time_shift,piece_clocks
    beta=.9995;length=4.;clock=1/(beta*C_VACUUM_M_PER_NS)
    piece=SimpleNamespace(start_ns=np.array([5.]),end_ns=np.array([5.+length*clock]),length_m=np.array([length]),
                          beta=np.array([beta]))
    kappa,kappa_beta=piece_clocks(piece)
    np.testing.assert_allclose(kappa,kappa_beta,rtol=1e-14)
    frame=PieceFrame(z_m=np.array([2.]),radial_m=np.zeros((1,3)),rho_m=np.ones(1),u_low_m=np.array([-1.]),
                     u_high_m=np.array([3.]))
    shift=anchor_time_shift(piece,frame,origin=1.,index=np.array([0]))
    np.testing.assert_allclose(shift,5.+2*clock-1.,rtol=1e-14)
