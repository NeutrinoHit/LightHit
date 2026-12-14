"""Spectral first-entry interpolation, grazing branches and source clocks."""
from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import quad_vec
from lighthit.receiver import SphereSurface
from lighthit.receiver_first import first_entry_profile
from lighthit.receiver_first_atlas import FirstEntryAtlas,FirstEntryAtlasConfig
from lighthit.receiver_first_rows import miss_path_extent
from lighthit.receiver_first_fold import fold_first_entry,acceptance_moment_weights


@pytest.fixture(scope='module')
def atlas():
    tables=dict(mut=np.array([.1,.13]),mus=np.array([.02,.025]),speed=np.array([.22,.215]),
        s0w=np.array([.4,.6]),s2w=np.array([.4,.6])/1.35**2)
    return FirstEntryAtlas.build(radii_m=np.array([3.,3.15,3.3075]),surface=SphereSurface(.216),g=.5,
        tables=tables,config=FirstEntryAtlasConfig(hit_nodes=17,miss_nodes=65,
            time_nodes=257,path_nodes=128))


def _evaluate(atlas,pencils,receiver,look,polynomial,config,*,time_edges_ns):
    """Charge, bins and metadata of the pencils at one receiver: groups, then their sum."""
    grouping=atlas.pencil_groups(pencils,receiver,look,polynomial,config)
    groups=grouping.groups
    response=atlas.sum_groups(groups.radii,groups.angles,groups.clocks,groups.spreads,groups.moments,time_edges_ns)
    return response.charge,response.bins,grouping.metadata


def test_interpolated_charge_and_bins_match_direct_glass_profiles(atlas):
    r=np.sqrt(3*3.15);R=atlas.radius_m;cap=np.arcsin(R/r)
    edges=(r-R)/max(atlas.tables['speed'])+np.arange(-1.,60.1,.5)
    angular=acceptance_moment_weights([.3,.4,np.sqrt(.75)],[1.,.3,.1])
    for theta in [0.,.5*cap,.99*cap,1.01*cap,.7,2.5]:
        pencil=atlas.moments(r,theta,edges)
        q=pencil.charge
        cdf=pencil.cdf
        extent=np.sqrt((r-R)*(r+R)) if theta<=cap else miss_path_extent(r=r,R=R,g=atlas.g,tables=atlas.tables,relative=1e-8)
        profile=first_entry_profile(SphereSurface(R),distance_m=r,direction_cosine=np.cos(theta),
            g=atlas.g,max_path_m=extent,path_nodes=256)
        t=atlas.tables
        ref=fold_first_entry(profile,extinction_per_m=t['mut'],scattering_per_m=t['mus'],
            speed_m_per_ns=t['speed'],spectral_weights=np.stack((t['s0w'],t['s2w']),axis=-1),time_edges_ns=edges)
        actual=(q[0]-q[1])@angular;expected=(ref.charge[0]-ref.charge[1])@angular
        assert abs(actual/expected-1)<.03
        bins=np.diff((cdf[:,0]-cdf[:,1])@angular)
        target=(ref.bins[:,0]-ref.bins[:,1])@angular
        assert np.sum(abs(bins-target))/np.sum(abs(target))<.03
        assert bins.min()>-1e-14


def test_uniform_source_clock_uses_the_time_antiderivative(atlas):
    r=3.08;theta=.2;edges=np.arange(12.,35.,1.);width=.8
    pencil=atlas.moments(r,theta,edges,clock_width_ns=width)
    exact=quad_vec(lambda shift:atlas.moments(r,theta,edges-shift).cdf,
                   -width/2,width/2,epsabs=1e-11,epsrel=1e-8)[0]/width
    np.testing.assert_allclose(pencil.cdf,exact,rtol=3e-7,atol=2e-11)
    np.testing.assert_array_equal(pencil.charge,atlas.moments(r,theta).charge)


def test_mmap_round_trip_and_optical_contract(atlas,tmp_path):
    atlas.save(tmp_path);loaded=FirstEntryAtlas.load(tmp_path)
    assert isinstance(loaded.hit_cdf,np.memmap)
    assert loaded.metadata['convergence_verified'] is False
    query=(3.1,.3,np.array([10.,15.,20.,200.]))
    before=atlas.moments(*query)
    after=loaded.moments(*query)
    np.testing.assert_array_equal(before.charge,after.charge)
    np.testing.assert_array_equal(before.cdf,after.cdf)
    loaded.validate(tables=atlas.tables,surface=SphereSurface(.216),g=.5)
    with pytest.raises(ValueError,match='another'):
        loaded.validate(tables=atlas.tables,surface=SphereSurface(.217),g=.5)
    changed=dict(atlas.tables,mut=atlas.tables['mut']*1.01)
    with pytest.raises(ValueError,match='another'):
        loaded.validate(tables=changed,surface=SphereSurface(.216),g=.5)


def test_cdf_is_zero_before_first_glass_arrival(atlas):
    pencil=atlas.moments(3.1,.2,[-10.,0.,5.])
    np.testing.assert_array_equal(pencil.cdf,0.)
    assert pencil.charge[0,0]>0
    with pytest.raises(ValueError,match='outside'):atlas.moments(.2,.2)
    with pytest.raises(ValueError,match='clock'):atlas.moments(3.1,.2,clock_width_ns=-1.)


def test_compiled_group_sum_matches_folded_moments_and_clocks(atlas):
    radii=np.array([3.01,3.2,3.1]);angles=np.array([.02,.5,2.1])
    clocks=np.array([.1,.7,-.3]);spreads=np.array([0.,.8,.4]);edges=np.arange(10.,70.,.5)
    coefficients=np.array([[1.,-1.],[.5,-.4],[.2,-.15]])
    looks=np.array([[0.,0.,1.],[.3,.4,np.sqrt(.75)],[.8,.6,0.]])
    moments=np.stack([coefficients[j,:,None]*acceptance_moment_weights(look,[1.,.2,.1])
                      for j,look in enumerate(looks)])
    expected_charge=0.;expected_bins=np.zeros(len(edges)-1)
    for r,theta,clock,spread,m in zip(radii,angles,clocks,spreads,moments):
        pencil=atlas.moments(r,theta,edges-clock,clock_width_ns=spread)
        expected_charge+=np.sum(pencil.charge*m)
        expected_bins+=np.diff(np.einsum('tfm,fm->t',pencil.cdf,m))
    response=atlas.sum_groups(radii,angles,clocks,spreads,moments,edges)
    assert response.charge==pytest.approx(expected_charge,rel=1e-13)
    np.testing.assert_allclose(response.bins,expected_bins,rtol=2e-8,atol=1e-13)


@pytest.mark.parametrize('quadratic',[False,True])
def test_time_contiguous_rows_preserve_charge_bins_and_cancellation_guard(atlas,tmp_path,quadratic):
    atlas.save(tmp_path);data=FirstEntryAtlas.load(tmp_path)
    node=data.radii_m[1]
    r=np.array([3.01,np.nextafter(node,0.),node,np.nextafter(node,np.inf),3.2,3.3])
    angles=np.array([0.,.01,.07,.2,2.,np.pi-1e-12]);clocks=np.array([0.,.1,.7,-.3,-1e6,1e6])
    spread=np.array([0.,.8,.4,20.,.1,.5]);edges=np.arange(10.,70.,.5)
    rng=np.random.default_rng(918);moments=rng.normal(size=(len(r),2,10))
    args=(r,angles,clocks,spread,moments,edges)
    before=data.sum_groups(*args,quadratic_time=quadratic,contiguous_time=False)
    after=data.sum_groups(*args,quadratic_time=quadratic)
    assert after.charge==before.charge
    np.testing.assert_array_equal(after.bins,before.bins)
    assert after.contiguous_time and not before.contiguous_time
    assert after.guard_refinements==before.guard_refinements


def test_insufficient_memory_retains_the_canonical_time_interpolator(atlas,tmp_path,monkeypatch):
    import lighthit._memory as memory
    atlas.save(tmp_path);data=FirstEntryAtlas.load(tmp_path)
    moments=np.zeros((1,2,10));moments[0,0,0]=1.
    args=(np.array([3.1]),np.array([.2]),np.zeros(1),np.array([.5]),moments,np.arange(10.,70.,1.))
    before=data.sum_groups(*args,contiguous_time=False)
    monkeypatch.setattr(memory,'available_bytes',lambda:0)
    after=data.sum_groups(*args)
    assert after.charge==before.charge and not after.contiguous_time
    np.testing.assert_array_equal(after.bins,before.bins)


def test_concurrent_time_rows_match_the_canonical_interpolator(atlas,tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    atlas.save(tmp_path);data=FirstEntryAtlas.load(tmp_path)
    moments=np.zeros((64,2,10));moments[:,0,0]=1.;edges=np.arange(10.,70.,.5)
    cases=[(np.full(64,r),np.full(64,.2),np.zeros(64),np.full(64,.5),moments,edges) for r in [3.01,3.3]]
    expected=[data.sum_groups(*args,contiguous_time=False) for args in cases]
    barrier=Barrier(2)
    def query(args):
        barrier.wait()
        return data.sum_groups(*args)
    with ThreadPoolExecutor(max_workers=2) as pool:actual=list(pool.map(query,cases))
    for before,after in zip(expected,actual):
        assert before.charge==after.charge
        np.testing.assert_array_equal(before.bins,after.bins)


@pytest.mark.parametrize('quadratic',[False,True])
def test_geometry_and_spectrum_reuse_preserves_the_time_response(atlas,tmp_path,quadratic):
    from lighthit._receiver_first_lookup import charge_and_time_bounds
    atlas.save(tmp_path);data=FirstEntryAtlas.load(tmp_path)
    r=np.array([3.01,3.2,3.1]);angles=np.array([.02,.5,2.1]);clocks=np.array([.1,.7,-.3])
    spreads=np.array([0.,.8,20.]);edges=np.arange(10.,70.,.5)
    moments=np.random.default_rng(1334).normal(size=(3,2,10));t=data.tables
    cells=charge_and_time_bounds(radii=r,angles=angles,moments=moments,log_radii=np.log(data.radii_m),
        R=data.radius_m,g=data.g,mu=t['mut'],mus=t['mus'],s0w=t['s0w'],s2w=t['s2w'],
        speed_max=float(max(t['speed'])),hit_charge=data.hit_charge,miss_charge=data.miss_charge,
        hit_error=np.zeros_like(data.hit_charge),miss_error=np.zeros_like(data.miss_charge)).cells
    args=(r,angles,clocks,spreads,moments,edges)
    before=data.sum_groups(*args,quadratic_time=quadratic)
    after=data.sum_groups(*args,quadratic_time=quadratic,cells=cells)
    assert after.charge==before.charge and before.guard_refinements==after.guard_refinements
    np.testing.assert_array_equal(after.bins,before.bins)


@pytest.mark.parametrize('quadratic',[False,True])
def test_clock_window_keeps_all_time_charge_and_edge_overlaps(atlas,quadratic):
    r=np.array([3.1]);angle=np.array([.2]);spread=np.array([20.]);edges=np.arange(10.,71.,1.)
    moments=np.zeros((1,2,10));moments[0,0,0]=1.
    q0=atlas.sum_groups(r,angle,np.zeros(1),spread,moments).charge
    front=(r[0]-atlas.radius_m)/max(atlas.tables['speed'])
    for clock in [-1e6,1e6,edges[-1]-front+spread[0]/2]:
        response=atlas.sum_groups(r,angle,np.array([clock]),spread,moments,edges,quadratic_time=quadratic)
        assert response.charge==q0
        np.testing.assert_array_equal(response.bins,0.)
    clock=edges[-1]-front+spread[0]/2-1.
    response=atlas.sum_groups(r,angle,np.array([clock]),spread,moments,edges,quadratic_time=quadratic)
    assert response.charge==q0 and response.bins[-1]>0


def _pencils(angles,variance=0.):
    angles=np.asarray(angles);n=len(angles)
    directions=np.stack((np.sin(angles),np.zeros(n),np.cos(angles)),axis=1)
    major=np.stack((np.cos(angles),np.zeros(n),-np.sin(angles)),axis=1)
    return dict(position=np.zeros((n,3)),direction=directions,major=major,
        w0=np.full(n,1./n),w2=np.full(n,-1./n),time=np.zeros(n),
        var_major=np.full(n,variance),var_minor=np.full(n,variance),pos_cov=np.zeros((n,6)))


@pytest.mark.parametrize('radial_only',[False,True])
@pytest.mark.parametrize('select',[False,True])
def test_exact_shared_emission_geometry_preserves_groups_bitwise(atlas,radial_only,select):
    from lighthit.prompt import PromptConfig
    from lighthit._receiver_emission_geometry import share_pencil_geometry
    angles=np.r_[.01,.03,.1,.2,.8,1.5,2.5,3.]*1.
    pencils=_pencils(angles,variance=.0003)
    pencils['position'][2,0]=-0.;pencils['time'][3]=1e-12
    receiver=np.array([0.,0.,3.08]);look=np.array([.3,.4,np.sqrt(.75)])
    settings=PromptConfig();options=dict(radial_only=radial_only)
    if select:options['selected']=np.arange(len(angles))%2==0
    before=atlas.pencil_groups(pencils,receiver,look,[.3082,.54192,.19831,-.04912],settings,**options).groups
    share_pencil_geometry(pencils)
    grouping=atlas.pencil_groups(pencils,receiver,look,[.3082,.54192,.19831,-.04912],settings,**options)
    after=grouping.groups
    assert grouping.metadata['cached_emission_geometries']==1
    for a,b in zip(before,after):np.testing.assert_array_equal(a,b)


def test_grazing_hit_and_miss_cannot_merge_into_one_source_group(atlas):
    from lighthit.prompt import PromptConfig
    r=3.08;cap=np.arcsin(atlas.radius_m/r);angles=[.999*cap,1.001*cap]
    pencils=_pencils(angles);receiver=np.array([0.,0.,r]);look=np.array([.3,.4,np.sqrt(.75)])
    edges=np.arange(10.,70.,.5);poly=[1.,.2,.1]
    q,b,meta=_evaluate(atlas,pencils,receiver,look,poly,PromptConfig(),time_edges_ns=edges)
    assert meta['groups']==2
    expected_q=0.;expected_b=np.zeros(len(edges)-1)
    for angle in angles:
        one=_pencils([angle])
        part=_evaluate(atlas,one,receiver,look,poly,PromptConfig(),time_edges_ns=edges)
        expected_q+=part[0]/2;expected_b+=part[1]/2
    assert q==pytest.approx(expected_q,rel=1e-12)
    np.testing.assert_allclose(b,expected_b,rtol=1e-9,atol=1e-14)


def test_source_width_uses_cubature_without_changing_emitted_photon_mass(atlas):
    from lighthit._receiver_first_groups import pencil_groups
    from lighthit._prompt_numba import pencil_shape
    from lighthit.receiver_first_atlas import normal_rule
    from lighthit.prompt import PromptConfig
    p=_pencils([0.],variance=.001)
    cfg=PromptConfig()
    rule=normal_rule(3)
    x=rule.nodes
    w=rule.weights
    shape=pencil_shape(p['direction'],p['major'],p['pos_cov'])
    out=pencil_groups(receiver=np.array([0.,0.,3.08]),look=np.array([0.,0.,1.]),origin=0.,
        position=p['position'],direction=p['direction'],w0=p['w0'],w2=p['w2'],clocks=p['time'],
        major=p['major'],var_major=p['var_major'],var_minor=p['var_minor'],shape=shape,
        polynomial=np.array([1.,0.,0.,0.]),R=atlas.radius_m,radial_log_step=cfg.merge_log_r,
        clock_step=cfg.merge_tau_ns,theta_min=cfg.merge_theta_min,theta_ratio=cfg.merge_theta_ratio,
        speed_ref=max(atlas.tables['speed']),gauss_x=x,gauss_w=w,covariance_tolerance=0.)
    assert out.shape_samples==9
    assert out.moments[:,0,0].sum()==pytest.approx(1.,rel=1e-14)
    assert out.moments[:,1,0].sum()==pytest.approx(-1.,rel=1e-14)


def test_pencils_outside_the_atlas_radii_are_skipped_and_counted(atlas):
    # an event's light can reach beyond the last atlas radius (a muon from a
    # hadron decay hundreds of metres away): such pencils give no order-1
    # light to this OM instead of stopping the event
    from lighthit.prompt import PromptConfig
    receiver=np.array([0.,0.,3.08]);look=np.array([.3,.4,np.sqrt(.75)])
    edges=np.arange(10.,70.,.5);poly=[1.,.2,.1];cfg=PromptConfig()
    both=_pencils([.2,.2,.2])
    both['position'][1]=[0.,0.,3.08-5.]           # 5 m: beyond the last radius
    both['position'][2]=[0.,0.,3.08-1.]           # 1 m: before the first radius
    q,b,meta=_evaluate(atlas,both,receiver,look,poly,cfg,time_edges_ns=edges)
    assert meta['pencils_outside_atlas']==2
    one=_pencils([.2])
    q1,b1,_=_evaluate(atlas,one,receiver,look,poly,cfg,time_edges_ns=edges)
    assert q==pytest.approx(q1/3,rel=1e-12)
    np.testing.assert_allclose(b,b1/3,rtol=1e-9,atol=1e-14)
    far=_pencils([.2]);far['position'][0]=[0.,0.,3.08-5.]
    q,b,meta=_evaluate(atlas,far,receiver,look,poly,cfg,time_edges_ns=edges)
    assert q==0. and not b.any() and meta['groups']==0


def test_coarse_hierarchy_uses_parent_or_children_once(atlas):
    p=_pencils([0.,-.01,.01],variance=.001)
    parent=np.array([-2,0,0]);next_node=np.array([3,2,3])
    for receiver,expected in [(np.array([0.,0.,3.]),[False,True,True]),
                              (np.array([3.,0.,0.]),[True,False,False])]:
        selected=np.array(expected)
        assert np.array([1.,.3,.7])[selected].sum()==pytest.approx(1.)
        from lighthit.prompt import PromptConfig
        config=PromptConfig()
        p['hierarchy_parent']=parent;p['next_node']=next_node
        arguments=(p,receiver,np.array([0.,0.,1.]),np.array([.3,.5,.2,-.05]),config)
        explicit=atlas.pencil_groups(*arguments,selected=selected).groups
        integrated=atlas.pencil_groups(*arguments).groups
        for before,after in zip(explicit,integrated):np.testing.assert_array_equal(before,after)


def test_parallel_radial_blocks_preserve_the_common_physical_time_coordinate(tmp_path):
    tables=dict(mut=np.array([.1]),mus=np.array([.02]),speed=np.array([.22]),
                s0w=np.array([1.]),s2w=np.array([.5]))
    options=dict(radii_m=np.array([3.,3.05,3.1,3.15]),surface=SphereSurface(.216),g=.5,tables=tables,
        config=FirstEntryAtlasConfig(hit_nodes=3,miss_nodes=3,time_nodes=17,path_nodes=16,path_order=4,scatter_order=8))
    direct=FirstEntryAtlas.build(**options)
    parallel=FirstEntryAtlas.build_parallel(**options,output=tmp_path/'blocks',jobs=2)
    for name in ('hit_charge','hit_cdf','hit_integral','miss_charge','miss_cdf','miss_integral'):
        np.testing.assert_array_equal(getattr(parallel,name),getattr(direct,name))
    assert parallel.metadata['parallel_workers']==2
    assert parallel.metadata['maximum_scaled_tail_bound']<1e-7


def test_near_glass_grazing_sides_use_impact_resolution_not_cosine_ulps():
    from lighthit.receiver_first_rows import row_direction
    R=.216;r=R*1.001
    for branch,x in [('hit',1.),('miss',0.)]:
        row=row_direction(r=r,R=R,branch=branch,x=x)
        c=row.cosine
        impact=(r/R)*np.sqrt((1-c)*(1+c))
        assert (c>0 and impact<=1)==(branch=='hit')
        assert np.isfinite(row.theta)


def test_far_glass_grazing_uses_cosine_resolution_without_a_long_impact_loop(monkeypatch):
    from lighthit.receiver_first_rows import row_direction
    original=np.nextafter;calls=0
    def counted(*args):
        nonlocal calls
        calls+=1
        assert calls<64,'grazing classification must not walk unresolved impact ulps'
        return original(*args)
    monkeypatch.setattr(np,'nextafter',counted)
    for r in [1.001,14.,1790.,5000.,12000.,1e6]:
        for branch,x in [('hit',1.),('miss',0.)]:
            c=row_direction(r=r,R=1.,branch=branch,x=x).cosine
            hit=c>0 and r*np.sqrt((1-c)*(1+c))<=1
            assert hit==(branch=='hit')


def test_adaptive_time_error_bounds_actual_bin_changes(atlas,tmp_path):
    from lighthit.receiver_first_adaptive import AdaptiveFirstEntry
    a=AdaptiveFirstEntry.of(atlas,stride=4)
    radii=np.array([3.02,3.1,3.2]);theta=np.array([.01,.3,2.5])
    clocks=np.array([.1,-.3,.6]);spreads=np.array([0.,.8,.1]);edges=np.arange(10.,70.,.5)
    angular=acceptance_moment_weights([.3,.4,np.sqrt(.75)],[1.,.2,.1])
    moments=np.stack([np.array([[w],[-w]])*angular for w in [1.,.4,.2]])
    args=(radii,theta,clocks,spreads,moments,edges)
    reference=atlas.sum_groups(*args).bins
    response=a.sum_groups(*args,relative_tolerance=.02)
    assert abs(response.bins-reference).sum()<=response.numerics['bin_l1_bound']+1e-11
    assert response.numerics['bin_l1_bound']<=response.numerics['bin_l1_budget']+1e-14
    exact=a.sum_groups(*args,relative_tolerance=0.).bins
    np.testing.assert_array_equal(exact,reference)
    a.save(tmp_path/'time-level');loaded=AdaptiveFirstEntry.load(tmp_path/'time-level',fine=atlas)
    np.testing.assert_array_equal(loaded.hit_error,a.hit_error)


def test_a_source_inside_the_glass_is_left_out_for_that_om_only(atlas):
    """A particle crossing an OM: its pencil inside the glass gives that OM no order 1."""
    from lighthit.prompt import PromptConfig
    p=_pencils([0.,.3])
    p['position']=np.array([[0.,0.,3.08-.1],[0.,0.,0.]])     # the first 0.1 m from the centre
    receiver=np.array([0.,0.,3.08]);look=np.array([0.,0.,1.]);edges=np.arange(10.,70.,.5)
    q,b,meta=_evaluate(atlas,p,receiver,look,[1.,.2,.1],PromptConfig(),time_edges_ns=edges)
    alone={k:v[1:] for k,v in p.items()}
    q1,b1,meta1=_evaluate(atlas,alone,receiver,look,[1.,.2,.1],PromptConfig(),time_edges_ns=edges)
    assert meta['pencils_inside_glass']==1 and meta1['pencils_inside_glass']==0
    assert q==pytest.approx(q1,rel=1e-12)
    np.testing.assert_allclose(b,b1,rtol=1e-12,atol=1e-15)


def test_theta_cells_count_matches_the_formula():
    import math
    from lighthit.receiver_first_atlas import theta_cells
    cells = theta_cells(2e-3, 0.08)
    expected_cells = 2 + math.floor(math.log(math.pi / 2e-3) / math.log1p(0.08))
    assert expected_cells == 97
    assert len(cells.thresholds) == expected_cells - 1


def test_time_edges_helper_refuses_a_single_or_decreasing_edge():
    from lighthit.receiver_first_atlas import _checked_time_edges
    assert len(_checked_time_edges(())) == 0
    for bad in ([1.0], [2.0, 1.0], [0.0, float('nan')]):
        with pytest.raises(ValueError):
            _checked_time_edges(bad)


def test_table_shapes_follow_the_config():
    from lighthit.receiver_first_atlas import ARRAY_NAMES, FirstEntryAtlasConfig, table_shapes
    shapes = table_shapes(FirstEntryAtlasConfig(hit_nodes=3, miss_nodes=5, time_nodes=9), 4)
    assert list(shapes) == list(ARRAY_NAMES[1:])
    assert shapes['miss_integral'] == (4, 5, 9, 2, 10)
