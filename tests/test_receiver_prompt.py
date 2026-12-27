"""Finite Q1 keeps fused spectra, partial spectra, source mass and screening."""
from dataclasses import replace
import numpy as np
import pytest
import lighthit as lh
from lighthit.receiver import SphereSurface
from lighthit.receiver_first_atlas import FirstEntryAtlas,FirstEntryAtlasConfig
from lighthit.receiver_first_adaptive import AdaptiveFirstEntry
from lighthit.receiver_geometry import ReceiverGeometry,ReceiverGeometryConfig
from lighthit.prompt import PromptConfig,spectral_tables
from test_prompt import config,spectral_medium,detector


@pytest.fixture(scope='module')
def kernel(tmp_path_factory):
    root=tmp_path_factory.mktemp('finite-prompt')
    d=replace(detector(count=2),positions_m=np.array([[0.,0.,3.2],[3.2,0.,0.]]),receiver_surface=SphereSurface(.216))
    d.spectral_efficiency.wavelength_knots_nm=np.empty(0)
    k=lh.TransportKernel(spectral_medium(),d,config(root/'cache',
        first_entry_tables=root,relative_time_edges_ns=np.arange(-10.,80.,2.)))
    radii=np.array([3.,3.15,3.3075,3.472875]);tables=spectral_tables(k)
    fine=FirstEntryAtlas.build(radii_m=radii,surface=SphereSurface(.216),g=k.medium.g,tables=tables,
        config=FirstEntryAtlasConfig(hit_nodes=9,miss_nodes=33,time_nodes=65,path_nodes=64))
    fine.save(root/'q1-reference');AdaptiveFirstEntry.of(fine).save(root/'q1-adaptive')
    geometry=ReceiverGeometry.build(radii_unit=np.geomspace(3.,6.,16)/.216,g=k.medium.g,max_excess_unit=700.,
        config=ReceiverGeometryConfig(hit_nodes=9,miss_nodes=33,path_grid_nodes=129,path_nodes=64))
    geometry.save(root/'geometry')
    from lighthit.receiver_first_spectral import SpectralFirstEntry,SpectralFirstEntryConfig
    SpectralFirstEntry.build(geometry=geometry,radius_m=.216,tables=tables,
        config=SpectralFirstEntryConfig(33)).save(root/'q1-bands')
    return k


def _source(beta=1.,scale=1.):
    return lh.SpectralLightElements(np.array([[-.01,0.,0.]]),np.array([[0.,0.,1.]]),
        np.array([.02]),np.array([scale]),np.array([-scale/beta**2]),np.array([beta]),
        np.array([0.]),np.array([.1]),np.array([0]),np.array([0]),cone_model='spectral')


@pytest.mark.parametrize('single_band',[False,True])
@pytest.mark.parametrize('threads',[1,2])
def test_batched_screen_matches_individual_coarse_queries(kernel,single_band,threads,monkeypatch):
    from lighthit import prompt
    monkeypatch.setattr(prompt,'thread_count',lambda:threads)
    from lighthit.receiver_prompt import FirstEntryPrompt
    from lighthit.prompt import Segments
    from lighthit.prompt_pencils import compress_screen
    from lighthit._prompt_numba import pencil_shape
    tables=spectral_tables(kernel)
    source=replace(_source(),cone_model='frozen',reference_phase_index=float(np.mean(tables['phase_index'])))
    config=PromptConfig(pixel_face=4,ring_nodes=16,screen_pixel_face=2,screen_ring_nodes=16)
    pencils=compress_screen(source,Segments.of_elements(source),config)
    pencils['_first_entry_shape']=pencil_shape(pencils['direction'],pencils['major'],pencils['pos_cov'])
    if single_band:tables={key:value[:1] for key,value in tables.items()}
    backend=FirstEntryPrompt(kernel);positions=kernel.detector.positions_m;looks=-kernel.detector.orientations
    origins=np.array([.1,-.3]);polynomial=np.array([.3,.5,.2,-.05]);targets=np.array([1,0])
    response=backend.screen(pencils,positions,looks,origins,targets,polynomial,config,tables)
    actual=response.charge
    counts=response.groups
    for j,om in enumerate(targets):
        response=backend.evaluate(pencils,positions[om],looks[om],origins[om],
            polynomial,config,tables,np.empty(0),coarse=True)
        expected=response.charge
        metadata=response.metadata
        assert actual[j]==pytest.approx(expected,rel=2e-14)
        assert counts[j]==metadata['groups']


@pytest.mark.parametrize('beta',[1.,.745])
def test_prompt_preserves_emission_linearity_for_common_and_partial_spectra(kernel,beta,monkeypatch):
    cfg=PromptConfig(element_method='grouped',fuse_bands=True,screen=False,pixel_face=4,ring_nodes=16,
        fused_pixel_face=4,fused_ring_nodes=16)
    first=kernel.transport_prompt(_source(beta),config=cfg)
    second=kernel.transport_prompt(_source(beta,2.),config=cfg)
    assert np.all(first.charge_orders_pe[:,1]>0)
    np.testing.assert_allclose(second.charge_orders_pe[:,1],2*first.charge_orders_pe[:,1],rtol=2e-12)
    np.testing.assert_allclose(second.bins_orders_pe[:,:,1],2*first.bins_orders_pe[:,:,1],rtol=2e-10,atol=1e-16)
    assert np.all(first.bins_orders_pe[:,:,1]>=-1e-14)
    if beta<1:
        details=[m for unit in first.metadata['order1_by_wavelength']
                 for m in unit['order1_surface_numerics'].values()]
        assert all(m.get('prepared_band') for m in details)
        # A previous event's bright common spectrum cannot subsidize this one.
        for j in range(len(first.detector)):
            budget=sum(unit['order1_surface_numerics'][str(j)]['bin_l1_budget_pe']
                       for unit in first.metadata['order1_by_wavelength'])
            assert budget==pytest.approx(.003*first.charge_orders_pe[j,1],rel=1e-12)


def test_shared_bin_budget_covers_all_spectral_units(kernel):
    a,b=_source(),_source(.745,1e-5)
    keys=('start_m','direction','length_m','coefficient0','coefficient2','beta','start_ns','end_ns','row_index','uid')
    source=lh.SpectralLightElements(**{key:np.concatenate((getattr(a,key),getattr(b,key))) for key in keys},cone_model='spectral')
    cfg=PromptConfig(element_method='grouped',fuse_bands=True,screen=False,pixel_face=4,ring_nodes=16,
        fused_pixel_face=4,fused_ring_nodes=16)
    response=kernel.transport_prompt(source,config=cfg)
    for j in range(len(response.detector)):
        bound=sum(unit['order1_surface_numerics'][str(j)]['bin_l1_bound_pe']
                  for unit in response.metadata['order1_by_wavelength'])
        assert bound<=.003*response.charge_orders_pe[j,1]+1e-15


def test_continuous_primary_rows_keep_glass_and_exact_cubic_orientation(kernel):
    from lighthit.muon.track_first_primitive import build_track_first_rows
    from lighthit.muon.track_first_atlas import orientation_nodes
    nodes,powers,matrix=orientation_nodes();look=np.array([.23,.61,np.sqrt(1-.23**2-.61**2)])
    kwargs=dict(rho_m=3.2,beta=1.,speed_m_per_ns=.299792458,u_edges_m=[3.2,3.6],tau_edges_ns=np.arange(0.,81.,1.))
    rows=build_track_first_rows(kernel,orientations=nodes,**kwargs)
    direct=build_track_first_rows(kernel,orientations=look[None,:],**kwargs)[0]
    monomial=look[0]**powers[:,0]*look[2]**powers[:,1]
    inverse=np.linalg.inv(matrix)
    q=monomial@inverse@np.array([r.charge_cells[0] for r in rows])
    b=monomial@inverse@np.stack([r.bins_cells[0] for r in rows])
    np.testing.assert_allclose(q,direct.charge_cells[0],rtol=1e-11)
    np.testing.assert_allclose(b,direct.bins_cells[0],rtol=2e-10,atol=1e-20)
    assert direct.metadata['receiver_contract']['radius_m']==.216


def test_atlas_at_its_grid_points_equals_the_direct_rows(kernel):
    """At a radius node, on cell edges and time edges the atlas is the direct row (no interpolation left)."""
    from lighthit.muon.track_first_atlas import build_track_first_atlas
    from lighthit.muon.track_first_primitive import build_track_first_rows
    x=np.array([1.,1.05,1.1]);y=np.arange(0.,24.1,.5)
    atlas=build_track_first_atlas(kernel,radii_m=[3.2,3.3],x_edges=x,time_over_rho_edges=y,
                                  beta=1.,speed_m_per_ns=.299792458)
    look=np.array([.23,.61,np.sqrt(1-.23**2-.61**2)])
    for rho in atlas.radii_m:
        direct=build_track_first_rows(kernel,rho_m=rho,orientations=[look],beta=1.,speed_m_per_ns=.299792458,
                                      u_edges_m=rho*x,tau_edges_ns=rho*y)[0]
        # rho*y/rho may pass the last edge by roundoff: stop one edge before it
        tau=rho*y[:-1]
        for low,high in [(x[0],x[1]),(x[0],x[2]),(x[1],x[2])]:
            expected=direct.query(rho*low,rho*high,tau)
            actual=atlas.query(rho_m=rho,orientation=look,u_low_m=rho*low,u_high_m=rho*high,tau_edges_ns=tau)
            np.testing.assert_allclose(actual.charge_pe,expected.charge_pe,rtol=1e-10)
            np.testing.assert_allclose(actual.bins_pe,expected.bins_pe,rtol=1e-9,atol=1e-12*expected.charge_pe)
            assert atlas.query_charge(rho_m=rho,orientation=look,u_low_m=rho*low,u_high_m=rho*high)==pytest.approx(
                expected.charge_pe,rel=1e-10)


def test_parallel_primary_cells_preserve_rows(kernel):
    from lighthit.muon.track_first_primitive import build_track_first_rows
    from lighthit.muon.track_first_atlas import orientation_nodes
    looks,_,_=orientation_nodes()
    options=dict(rho_m=3.2,orientations=looks,beta=1.,speed_m_per_ns=.299792458,
                 u_edges_m=[-.4,.1,.5],tau_edges_ns=np.arange(0.,81.,2.))
    direct=build_track_first_rows(kernel,**options)
    completed=[]
    parallel=build_track_first_rows(kernel,workers=2,progress=lambda n,total:completed.append((n,total)),**options)
    assert completed==[(1,2),(2,2)]
    for a,b in zip(direct,parallel):
        np.testing.assert_array_equal(a.charge_cells,b.charge_cells)
        np.testing.assert_array_equal(a.bins_cells,b.bins_cells)
        assert b.metadata['build_workers']==2


@pytest.mark.parametrize('beta',[1.,.745])
def test_surface_cone_preview_matches_dense_pencil_average(kernel,beta):
    from lighthit.muon._surface_preview import cone_first_moments
    from lighthit.receiver_prompt import FirstEntryPrompt
    from lighthit.receiver_first_fold import acceptance_moment_weights
    from lighthit._receiver_band_first import BandCharge, GroupColumns, charge_only
    from lighthit.muon.angular_preview import cubic_response
    data=FirstEntryPrompt(kernel).spectral;t=spectral_tables(kernel)
    rho=2.1;z=np.sqrt(3.2**2-rho*rho);gx,gw=np.polynomial.legendre.leggauss(4)
    args=(rho,np.array([z]),beta,.216,kernel.medium.g,np.log(data.radii_m),data.hit_charge,data.miss_charge,
          t['mut'],t['mus'],t['speed'],t['s0w'],t['s2w'],t['phase_index'],gx,gw)
    raw=cone_first_moments(*args,.5)[0]
    poly=np.array([.3,.5,.2,-.05]);r=3.2;h=np.array([rho/r,0.,z/r]);n=8192
    phi=2*np.pi*(np.arange(n)+.5)/n
    for look in [np.array([0.,0.,1.]),np.array([.8,0.,.6]),np.array([-.3,.4,np.sqrt(.75)])]:
        reference=0.
        for band,phase in enumerate(t['phase_index']):
            if beta*phase<=1:continue
            c=1/(beta*phase);s=np.sqrt(1-c*c)
            direction=np.column_stack((s*np.cos(phi),s*np.sin(phi),np.full(n,c)))
            cosine=direction@h;x=h-cosine[:,None]*direction;x/=np.linalg.norm(x,axis=1)[:,None]
            y=np.cross(direction,x);angles=np.arccos(np.clip(cosine,-1.,1.))
            local=np.column_stack((x@look,y@look,direction@look))
            weights=np.stack([acceptance_moment_weights(v,poly) for v in local])/n
            moments=np.stack((weights,-weights/beta**2),axis=1)
            groups=GroupColumns(radii=np.full(n,r),angles=angles,clocks=np.zeros(n),spreads=np.zeros(n),moments=moments)
            reference+=charge_only(groups,BandCharge(R=.216,g=kernel.medium.g,log_radii=np.log(data.radii_m),
                mu=t['mut'][band],mus=t['mus'][band],speed=t['speed'][band],s0=t['s0w'][band],s2=t['s2w'][band],
                hit_charge=data.hit_charge[band],miss_charge=data.miss_charge[band],
                hit_error=data.hit_charge[band],miss_error=data.miss_charge[band])).sum()
        actual=cubic_response(raw,look[0],look[2],look[1]**2,poly)
        assert actual==pytest.approx(reference,rel=.003)


def test_first_entry_charge_only_does_not_use_emission_clocks(kernel):
    from lighthit.muon.first_charge_only import first_scattering_charge_only
    source=_source();changed=replace(source,start_ns=source.start_ns+1e6,end_ns=source.end_ns+3e6)
    a,metadata=first_scattering_charge_only(kernel,source)
    b,_=first_scattering_charge_only(kernel,changed)
    np.testing.assert_array_equal(a,b)
    assert metadata['computed_bins'] is False and np.all(a>0)


def test_spherical_primary_tail_bound_exceeds_actual_first_entry_charge(kernel):
    from lighthit.muon.track_first_bounds import combined_first_scattering_segment_bounds
    from lighthit.muon.first_charge_only import first_scattering_charge_only
    for beta in [1.,.745]:
        source=_source(beta);actual,_=first_scattering_charge_only(kernel,source)
        for om,position in enumerate(kernel.detector.positions_m):
            bound,metadata=combined_first_scattering_segment_bounds(kernel,source,position,
                effective_area_m2=kernel.detector.effective_area_m2[om])
            assert bound.sum()>=actual[om]
            assert metadata['ray']['receiver_surface_factor']==4.
            assert metadata['infinite_line']['receiver_radius_m']==pytest.approx(.216)


def test_spherical_packet_bound_exceeds_actual_first_entry_charge(kernel):
    from lighthit.muon.packet_skip import packet_first_bounds,bound_constants
    from lighthit.muon.first_charge_only import first_scattering_charge_only
    for beta in [1.,.745]:
        source=_source(beta)
        bound=packet_first_bounds(source,kernel.detector.positions_m,kernel.detector.effective_area_m2,
            spectral_tables(kernel),bound_constants(kernel),receiver_radius_m=.216,azimuth_nodes=16).sum(0)
        actual,_=first_scattering_charge_only(kernel,source)
        assert np.all(bound>=actual)


def test_secondary_packets_keep_independent_time_error_budgets(kernel):
    from lighthit.muon.secondary_first import evaluate_secondary_first
    from lighthit.muon.muon_packets import SourcePacket
    a,b=_source(),_source(.745,1e-5)
    keys=('start_m','direction','length_m','coefficient0','coefficient2','beta','start_ns','end_ns','row_index','uid')
    source=lh.SpectralLightElements(**{key:np.concatenate((getattr(a,key),getattr(b,key))) for key in keys},cone_model='spectral')
    packets=[SourcePacket('shower',np.array([0]),1),SourcePacket('general',np.array([1]),2)]
    cfg=PromptConfig(element_method='grouped',screen=False,pixel_face=4,ring_nodes=16,
                     fused_pixel_face=4,fused_ring_nodes=16)
    q,bins,meta=evaluate_secondary_first(kernel,source,packets,np.arange(2),np.zeros(2),config=cfg,
        fuse_bands=True,skip_epsilon=.001)
    partial=[row for row in meta['packets'] if row['packet']==1][0]
    for entry in partial['wavelengths']:
        for j,numerics in entry['prompt_metadata']['order1_surface_numerics'].items():
            own_charge=meta['wavelengths'][0]['charge_pe_per_om'][int(j)]
            assert numerics['bin_l1_budget_pe']==pytest.approx(.003*own_charge,rel=1e-12)
    assert np.all(q>0) and np.isfinite(bins).all()


def test_order1_reach_is_the_atlas_range_on_the_first_entry_grouped_path():
    from types import SimpleNamespace
    from lighthit.prompt import order1_reach_m
    backend=SimpleNamespace(radius_range=(.216216,1000.))
    first=SimpleNamespace(first_entry_prompt=backend)
    assert order1_reach_m(first,'grouped',300.)==1000.
    assert order1_reach_m(first,'segment',300.)==300.


# ------------------------------------------------------- public semantics

def test_zero_scattering_leaves_only_order_zero(kernel):
    from copy import copy
    from test_prompt import spectral_medium
    local=copy(kernel);local.medium=spectral_medium((0.,0.))
    response=local.transport_prompt(_source())
    assert np.all(response.charge_orders_pe[:,1]==0)
    assert np.all(response.bins_orders_pe[:,:,1]==0)
    np.testing.assert_array_equal(response.select('0+1').charge_pe,response.charge_orders_pe[:,0])


def test_prompt_response_semantics_and_round_trip(kernel,tmp_path):
    from lighthit.prompt_response import OrderNotComputedError, PromptTransportResponse
    response=kernel.transport_prompt(_source())
    assert isinstance(response,PromptTransportResponse)
    assert response.computed_orders==(0,1)
    assert response.metadata['order_ge2']=='not computed'
    assert response.metadata['computed_orders']==[0,1]
    for choice in (2,'2','>=2','all'):
        with pytest.raises(OrderNotComputedError):
            response.select(choice)
    prompt=response.select('0+1')
    np.testing.assert_allclose(prompt.charge_pe,response.charge_orders_pe.sum(axis=1))
    np.testing.assert_allclose(prompt.bins_pe,response.bins_pe)
    assert response.charge_orders_pe[:,1].sum()>0
    path=response.save(tmp_path/'prompt.npz')
    loaded=PromptTransportResponse.load(path,kernel.detector)
    np.testing.assert_array_equal(loaded.charge_orders_pe,response.charge_orders_pe)
    np.testing.assert_array_equal(loaded.bins_orders_pe,response.bins_orders_pe)
    assert loaded.computed_orders==(0,1)
    with pytest.raises(OrderNotComputedError):
        loaded.select('>=2')


def test_viewer_distinguishes_not_computed_from_zero(kernel):
    from lighthit.viewer import validate_event_viewer,viewer_payload
    response=kernel.transport_prompt(_source())
    payload=viewer_payload(response,source=_source())
    event=payload['events'][0]
    assert event['computed_orders']==[0,1]
    assert np.all(np.asarray(event['components'])[:,:,2]==0)
    event['components'][0][0][2]=1.     # a placeholder may never hold data
    with pytest.raises(ValueError,match='not computed'):
        validate_event_viewer(payload)


def test_prompt_never_touches_the_rte_tables(kernel,monkeypatch):
    from lighthit import directional,transport
    def forbidden(*args,**kwargs):
        raise AssertionError('transport_prompt must not use the RTE tables')
    monkeypatch.setattr(directional.DirectionalCache,'build',forbidden)
    monkeypatch.setattr(directional.DirectionalCache,'load',forbidden)
    monkeypatch.setattr(transport.TransportKernel,'directional_cache_for',forbidden)
    monkeypatch.setattr(transport.TransportKernel,'transport',forbidden)
    monkeypatch.setattr(transport.TransportKernel,'build',forbidden)
    response=kernel.transport_prompt(_source())
    assert response.charge_orders_pe[:,1].sum()>0
    cache=kernel.config.cache_directory
    assert not cache.exists() or not any(cache.iterdir())


def test_the_screening_source_has_one_clock_cell_and_two_angles(kernel):
    from lighthit.prompt import PromptConfig
    from lighthit.receiver_prompt import CHARGE_ONLY_CLOCK_STEP_NS, SCREEN_THETA_RATIO, FirstEntryPrompt
    backend = FirstEntryPrompt(kernel)
    pencils = dict.fromkeys(['position', 'direction', 'w0', 'w2', 'time', 'major', 'var_major', 'var_minor',
                             '_first_entry_shape'], np.zeros((1, 3)))
    config = PromptConfig()
    source = backend.screening_source(pencils, np.ones(4), config)
    assert source.grid.clock_step == CHARGE_ONLY_CLOCK_STEP_NS and source.grid.last_arrival == np.inf
    assert source.grid.theta_min == config.merge_theta_min
    assert source.grid.log_theta_ratio == np.log1p(SCREEN_THETA_RATIO)
    assert source.width.radial_only and source.width.covariance_tolerance == 1 / config.smoothing_factor ** 2
    assert tuple(source.radii) == tuple(backend.radius_range)
    assert len(source.parents.parent) == 0 and source.shared.count == 0

    # parents keep the smoothing of the settings; their time spread does not matter without bins
    tree = dict(pencils, hierarchy_parent=np.array([-2]), next_node=np.array([1]), hierarchy_time_var=np.ones(1))
    parents = backend.screening_source(tree, np.ones(4), config).parents
    assert parents.parent.tolist() == [-2] and parents.smoothing == config.smoothing_factor
    assert len(parents.time_var) == 0


@pytest.mark.parametrize("beta", [1., .745])
def test_receiver_fine_batch_keeps_scalar_results_across_threads(kernel, beta, monkeypatch, tmp_path):
    """The grouped bins, charges and error budgets agree for one and two threads."""
    import numba
    from lighthit.receiver_prompt import FirstEntryPrompt, first_entry_backend

    backend = first_entry_backend(kernel)
    if beta != 1.:
        bands = replace(backend.spectral, metadata=backend.spectral.metadata.copy())
        bands.prepare_quadratic(backend.geometry, tmp_path)
        monkeypatch.setattr(backend, "spectral", bands)
    settings = PromptConfig(element_method="grouped", fuse_bands=True, screen=False, pixel_face=4,
                            ring_nodes=16, fused_pixel_face=4, fused_ring_nodes=16)
    previous = numba.get_num_threads()
    if numba.config.NUMBA_NUM_THREADS < 2:
        pytest.skip("Two threads are required")
    try:
        results = []
        for threads in (1, 2):
            numba.set_num_threads(threads)
            results.append(kernel.transport_prompt(_source(beta), config=settings))
        assert any(detail.get("quadratic_time")
                   for unit in results[0].metadata["order1_by_wavelength"]
                   for detail in unit["order1_surface_numerics"].values())
        monkeypatch.setattr(FirstEntryPrompt, "fine_tables", lambda self, unit: None)
        reference = kernel.transport_prompt(_source(beta), config=settings)
    finally:
        numba.set_num_threads(previous)

    for result in results:
        np.testing.assert_array_equal(result.bins_orders_pe, reference.bins_orders_pe)
        np.testing.assert_array_equal(result.charge_orders_pe, reference.charge_orders_pe)
        for batch, scalar in zip(result.metadata["order1_by_wavelength"],
                                 reference.metadata["order1_by_wavelength"], strict=True):
            for om, expected in scalar["order1_surface_numerics"].items():
                actual = batch["order1_surface_numerics"][om]
                for key, value in expected.items():
                    if not key.endswith("_seconds"):
                        assert actual[key] == value
