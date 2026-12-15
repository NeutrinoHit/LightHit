"""Exact conservative query identities and explicit finite-window failures."""
import numpy as np
import pytest
from lighthit.muon.track_first_primitive import TrackFirstPrimitive


def row():
    # Piecewise-uniform emitting source with deliberately different time laws.
    # This provides an independent analytic finite-rectangle integral.
    return TrackFirstPrimitive(np.array([-3.,-1.,2.,5.]),np.array([-2.,0.,3.,8.]),
        np.array([2.,7.,4.]),np.array([[.1,.4,.5],[.3,3.,1.],[.2,.8,2.]]),.25,{})


def rectangular_integral(r,lo,hi,edges):
    fraction=np.maximum(0,np.minimum(hi,r.u_edges_m[1:])-np.maximum(lo,r.u_edges_m[:-1]))/np.diff(r.u_edges_m)
    temporal=np.maximum(0,np.minimum(np.asarray(edges)[1:,None],r.tau_edges_ns[None,1:])-
                           np.maximum(np.asarray(edges)[:-1,None],r.tau_edges_ns[None,:-1]))/np.diff(r.tau_edges_ns)
    return fraction@r.charge_cells,temporal@(fraction@r.bins_cells)


def test_offgrid_rectangle_matches_independent_overlap_integral():
    r=row();edges=np.array([-1.7,.8,2.1,6.4])
    expected=rectangular_integral(r,-2.4,3.7,edges)
    actual=r.query(-2.4,3.7,edges)
    np.testing.assert_allclose(actual[0],expected[0],rtol=1e-14)
    np.testing.assert_allclose(actual[1],expected[1],rtol=1e-14)


def test_segment_translation_and_clock_use_correct_retarded_sign():
    r=row();tau=np.array([-1.,.5,4.,7.])
    for z,t0 in [(3.,12.),(2.,-9.)]:
        length=z+2.5
        absolute=tau+t0+z/r.speed_m_per_ns
        q,b=r.segment(z,length,t0,absolute,coefficient0_per_m=4.)
        qr,br=rectangular_integral(r,-2.5,z,tau)
        np.testing.assert_allclose(q,4*qr)
        np.testing.assert_allclose(b,4*br,atol=1e-14)


def test_arbitrary_partition_is_additive_and_empty_interval_zero():
    r=row();t=np.array([-2.,1.,5.,8.])
    q,b=r.query(-3.,5.,t)
    q0,b0=r.query(-3.,.13,t);q1,b1=r.query(.13,5.,t)
    np.testing.assert_allclose(q,q0+q1)
    np.testing.assert_allclose(b,b0+b1)
    qz,bz=r.query(.23,.23,t)
    assert qz==0 and np.all(bz==0)
    assert q>b.sum()  # Late/out-of-window photons remain in all-time charge.


def test_unsupported_tail_and_time_are_not_silently_clipped():
    r=row()
    for lo,hi in [(-4.,3.),(-2.,6.),(3.,2.),(np.nan,3.)]:
        with pytest.raises(ValueError,match='source interval'):
            r.query(lo,hi,[-1.,2.])
    for edges in [[-3.,2.],[-1.,9.],[2.,1.],[0.,np.inf]]:
        with pytest.raises(ValueError,match='time edges'):
            r.query(-2.,3.,edges)


def test_nonphysical_cells_are_rejected():
    r=row()
    for bins in [-r.bins_cells,r.bins_cells*100]:
        with pytest.raises(ValueError):
            TrackFirstPrimitive(r.u_edges_m,r.tau_edges_ns,r.charge_cells,bins,.25,{})


def test_parallel_preparation_compiles_first_real_cell_before_worker_calls(monkeypatch):
    import threading
    import lighthit as lh
    from test_model_file import model
    from lighthit.muon import muon_integral
    from lighthit.muon.track_first_primitive import build_track_first_rows
    main=threading.get_ident();calls=[]
    def integrate(kernel,source,**options):
        calls.append(threading.get_ident());count=len(kernel.detector);n=len(kernel.config.relative_time_edges_ns)-1
        q=np.repeat(source.coefficient0.sum(),count)
        return muon_integral.Order1Integrals(charge_pe=q,bins_pe=np.repeat((q/(n+1))[:,None],n,axis=1),metadata={})
    monkeypatch.setattr(muon_integral,'order1_integrals',integrate)
    monkeypatch.setattr('lighthit.receiver_segment.geometry_for',lambda kernel:None)
    result=build_track_first_rows(model().kernel(lh.KernelConfig()),rho_m=3.,orientations=[[0.,0.,1.]],beta=1.,
        speed_m_per_ns=.299792458,u_edges_m=[-3.,-1.,1.,3.],tau_edges_ns=[-1.,0.,1.],workers=3)
    assert calls[0]==main and all(t!=main for t in calls[1:]) and len(calls)==3
    np.testing.assert_array_equal(result[0].charge_cells,[2.,2.,2.])


def test_negative_roundoff_is_clipped_and_a_real_negative_raises():
    import pytest
    from lighthit.muon.track_first_primitive import clip_negative_roundoff
    clip=clip_negative_roundoff(np.array([[1.]]),np.array([[[.5,-1e-17]]]))
    assert clip.bins_pe.tolist()==[[[.5,0.]]] and clip.mass_removed_pe==1e-17 and clip.bins_clipped==1
    with pytest.raises(ValueError,match='negative bins beyond roundoff'):
        clip_negative_roundoff(np.array([[1.]]),np.array([[[.5,-1e-3]]]))


def test_row_inputs_are_checked():
    import pytest
    from lighthit.muon.track_first_primitive import check_row_parameters,check_workers
    good=dict(rho_m=3.,beta=1.,speed_m_per_ns=.3,orientations=[[0.,0.,1.]])
    assert check_row_parameters(**good).orientations.shape==(1,3)
    for change in (dict(rho_m=0.),dict(beta=1.1),dict(speed_m_per_ns=-1.),dict(orientations=[[0.,0.,2.]])):
        with pytest.raises(ValueError):
            check_row_parameters(**{**good,**change})
    assert check_workers(np.int64(3))==3
    for bad in (0,True,1.5):
        with pytest.raises(ValueError):
            check_workers(bad)


def test_earliest_glass_arrival_is_the_minimum_over_the_track_and_the_group_indices():
    """tau_min = min over u and n_g of -u/v + (sqrt(rho^2 + u^2) - R) n_g/c, by brute force."""
    from lighthit.constants import C_VACUUM_M_PER_NS as c
    from lighthit.examples.glass_tables import example_glass_kernel
    from lighthit.muon.track_first_primitive import earliest_glass_arrival_ns
    kernel=example_glass_kernel([[3.,0.,0.]])
    radius=kernel.receiver_contract()['radius_m']
    u=np.linspace(-5.,5.,200001)
    for rho in (.25,.5,3.):
        brute=min(float(np.min(-u/c+(np.hypot(rho,u)-radius)*n/c)) for n in kernel.medium.group_index)
        # the grid in u (step 5e-5 m) finds the minimum to about 1e-9 ns, from above
        tau_min=earliest_glass_arrival_ns(kernel,rho_m=rho,speed_m_per_ns=c)
        assert brute-1e-8<=tau_min<=brute


def test_a_time_grid_that_starts_after_the_glass_front_is_refused():
    """At rho = 0.25 m light reaches the glass before tau = 0 (39 % of the charge of a 1 m track with the
    example optics); a grid from tau = 0 would leave it in no bin, so the builder refuses it."""
    from lighthit.constants import C_VACUUM_M_PER_NS as c
    from lighthit.examples.glass_tables import example_glass_kernel
    from lighthit.muon.track_first_primitive import build_track_first_rows,earliest_glass_arrival_ns
    kernel=example_glass_kernel([[.25,0.,0.]])
    assert earliest_glass_arrival_ns(kernel,rho_m=.25,speed_m_per_ns=c)<0
    with pytest.raises(ValueError,match='earliest arrival at the glass'):
        build_track_first_rows(kernel,rho_m=.25,orientations=[[-1.,0.,0.]],beta=1.,speed_m_per_ns=c,
                               u_edges_m=[-.5,0.,.5],tau_edges_ns=np.arange(0.,41.,.25))


def test_earliest_glass_arrival_refuses_a_clock_not_faster_than_light_in_the_medium():
    """For v <= c/n_g the square root of tau_min has no real value; the call raises instead of returning nan."""
    from lighthit.constants import C_VACUUM_M_PER_NS as c
    from lighthit.examples.glass_tables import example_glass_kernel
    from lighthit.muon.track_first_primitive import earliest_glass_arrival_ns
    kernel=example_glass_kernel([[3.,0.,0.]])
    slowest_allowed=c/kernel.medium.group_index.min()
    with pytest.raises(ValueError,match='exceed every photon group velocity'):
        earliest_glass_arrival_ns(kernel,rho_m=3.,speed_m_per_ns=slowest_allowed)


def test_map_cells_timed_keeps_the_order_and_reports_every_cell():
    from lighthit.muon.track_first_primitive import map_cells_timed
    done=[]
    timed=map_cells_timed(lambda bounds:bounds[0]*10,[(1.,2.),(2.,3.),(3.,4.)],workers=8,
                          progress=lambda finished,total:done.append((finished,total)))
    assert timed.results==[10.,20.,30.] and timed.workers==3
    assert done==[(1,3),(2,3),(3,3)]


def test_prefix_sums_are_the_sums_below_and_above_each_edge():
    from lighthit.muon.track_first_primitive import prefix_sums
    prefixes=prefix_sums(np.array([2.,1.]),np.array([[2.,0.],[.5,.5]]))
    np.testing.assert_array_equal(prefixes.cdf_left,[[0,0,0],[0,2,2],[0,2.5,3]])
    np.testing.assert_array_equal(prefixes.cdf_right,[[0,2.5,3],[0,.5,1],[0,0,0]])
