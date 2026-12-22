"""The order-1 atlas: looks, interpolation in rho, x and y, the disk store and its lazy rows."""
from pathlib import Path
import json,hashlib
import numpy as np
import pytest
from lighthit.muon.track_first_atlas import (TrackFirstAtlasStore, orientation_nodes, prefix_difference,
                                             radius_bracket, radius_mix, source_cells)


def store_files(folder):
    radii=np.array([2.,3.,4.]);x=np.array([-2.,-1.,0.,2.]);t=np.array([-1.,0.,1.,3.])
    _,powers,_=orientation_nodes()
    ql=[];qr=[];records=[]
    for radius in radii:
        charge=np.zeros((4,10));charge[:,0]=(x-x[0])*np.exp(-.1*radius)
        right=charge[-1]-charge
        cdf=charge[:,None,:]*np.array([0.,.1,.5,.8])[None,:,None]
        cdf_right=right[:,None,:]*np.array([0.,.1,.5,.8])[None,:,None]
        path=folder/f'row{radius}.npz'
        np.savez_compressed(path,cdf_left=cdf,cdf_right=cdf_right)
        records.append(dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        ql.append(charge);qr.append(right)
    path=folder/'charges.npz';np.savez_compressed(path,charge_left=np.array(ql),charge_right=np.array(qr))
    manifest=dict(status='complete',physics=dict(beta=1.,speed_m_per_ns=.3),radii_m=radii.tolist(),
        x_edges=x.tolist(),time_over_rho_edges=t.tolist(),powers=powers.tolist(),rows=records,
        charge_file=dict(file=path.name,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    (folder/'manifest.json').write_text(json.dumps(manifest))
    return manifest


def test_charge_queries_do_not_load_any_cdf_and_match_full_response(tmp_path):
    store_files(tmp_path);store=TrackFirstAtlasStore(tmp_path)
    kept=lambda:store.rows.resident_bytes(tmp_path)
    look=np.array([.3,.4,np.sqrt(.75)])
    for rho in np.linspace(2.,4.,50):
        q=store.query_charge(rho,look,-rho,1.2*rho)
        np.testing.assert_allclose(q,np.exp(-.1*rho)*2.2)
    assert store.time_row_loads==0 and kept()==0
    rho=2.5;q=store.query_charge(rho,look,-rho,1.2*rho)
    full,bins=store.query(rho,look,-rho,1.2*rho,np.array([-.5,.5,2.])*rho)
    np.testing.assert_allclose(q,full,rtol=1e-14)
    row_bytes=kept()/2
    assert store.time_row_loads==2 and row_bytes==sum(table.nbytes for table in store.time_row(0))
    store.query(3.5,look,-3.5,3.5,[-1.,1.,5.])
    assert store.time_row_loads==3 and kept()==3*row_bytes
    store.query(rho,look,-rho,1.2*rho,np.array([-.5,.5,2.])*rho)
    assert store.time_row_loads==3


def test_charge_query_survives_missing_time_rows_but_time_query_reports_error(tmp_path):
    manifest=store_files(tmp_path);store=TrackFirstAtlasStore(tmp_path)
    (tmp_path/manifest['rows'][0]['file']).unlink()
    assert store.query_charge(2.5,[0.,0.,1.],-1.,1.)>0
    with pytest.raises(FileNotFoundError):store.query(2.5,[0.,0.,1.],-1.,1.,[-1.,1.])


def test_changed_payload_and_incomplete_manifest_are_rejected(tmp_path):
    manifest=store_files(tmp_path)
    path=tmp_path/manifest['rows'][0]['file'];path.write_bytes(path.read_bytes()+b'changed')
    store=TrackFirstAtlasStore(tmp_path)
    with pytest.raises(ValueError,match='checksum'):
        store.query(2.5,[0.,0.,1.],-1.,1.,[-1.,1.])
    manifest['status']='building';(tmp_path/'manifest.json').write_text(json.dumps(manifest))
    with pytest.raises(ValueError,match='incomplete'):TrackFirstAtlasStore(tmp_path)


def test_causal_zero_extension_precedes_stored_time_axis_without_late_extrapolation(tmp_path):
    manifest=store_files(tmp_path)
    manifest['physics']['causal_zero_before_tau0']=True
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    store=TrackFirstAtlasStore(tmp_path)
    q,b=store.query(2.5,[0.,0.,1.],-1.,1.,[-100.,-10.,-3.,-.5,1.])
    assert b[0]==0 and b[1]==0
    with pytest.raises(ValueError,match='time edges'):
        store.query(2.5,[0.,0.,1.],-1.,1.,[-100.,100.])


def test_vector_charge_queries_match_scalar_and_never_load_time_rows(tmp_path):
    store_files(tmp_path);store=TrackFirstAtlasStore(tmp_path)
    rng=np.random.default_rng(821)
    rho=rng.uniform(2.,4.,500);look=rng.normal(size=(500,3));look/=np.linalg.norm(look,axis=1)[:,None]
    low=rng.uniform(-2.,.2,500)*rho;high=rng.uniform(.3,2.,500)*rho
    density=rng.uniform(0.,2.,500)
    actual=store.query_charge_many(rho,look,low,high,coefficient0_per_m=density)
    expected=np.array([store.query_charge(r,n,a,b,coefficient0_per_m=c) for r,n,a,b,c in zip(rho,look,low,high,density)])
    np.testing.assert_allclose(actual,expected,rtol=2e-14,atol=1e-15)
    assert store.time_row_loads==0
    with pytest.raises(ValueError,match='radius outside'):
        store.query_charge_many(np.array([2.5,5.]),look[:2],[-1.,-1.],[1.,1.])
    with pytest.raises(ValueError,match='source interval'):
        store.query_charge_many(np.array([2.5,3.]),look[:2],[-100.,-1.],[1.,1.])
    assert store.query_charge_many(np.array([]),np.empty((0,3)),[],[]).shape==(0,)


def test_edge_times_radius_roundoff_is_accepted_by_all_three_queries(tmp_path):
    manifest=store_files(tmp_path)
    manifest['x_edges']=[-8.5,-1.,0.,8.5]
    (tmp_path/'manifest.json').write_text(json.dumps(manifest))
    store=TrackFirstAtlasStore(tmp_path)
    rho=np.random.default_rng(4281).uniform(2.,4.,500)
    low=-8.5*rho;high=8.5*rho
    # Reproduce the actual multiply/divide failure, not an invented epsilon.
    assert np.any(low/rho < -8.5) and np.any(high/rho > 8.5)
    looks=np.tile([0.,0.,1.],(len(rho),1))
    batch=store.query_charge_many(rho,looks,low,high)
    expected=[]
    for r,a,b in zip(rho,low,high):
        q=store.query_charge(r,[0.,0.,1.],a,b)
        full,bins=store.query(r,[0.,0.,1.],a,b,[-1.,1.])
        np.testing.assert_allclose(q,full,rtol=1e-14)
        expected.append(q)
    np.testing.assert_allclose(batch,expected,rtol=1e-14)
    # A genuine 1e-8 excursion in normalized source coordinate still fails.
    for a,b in [((-8.5-1e-8)*rho[0],high[0]),(low[0],(8.5+1e-8)*rho[0])]:
        with pytest.raises(ValueError,match='source interval'):
            store.query_charge(rho[0],[0.,0.,1.],a,b)
        with pytest.raises(ValueError,match='source interval'):
            store.query(rho[0],[0.,0.,1.],a,b,[-1.,1.])
        with pytest.raises(ValueError,match='source interval'):
            store.query_charge_many(rho[:1],looks[:1],[a],[b])


def toy_atlas():
    from lighthit.muon.track_first_atlas import TrackFirstAtlas, orientation_nodes
    _,powers,_=orientation_nodes()
    radius=np.array([2.,4.]);x=np.array([-2.,-1.,0.,2.]);t=np.array([-1.,0.,1.,3.])
    amplitude=np.array([1.,.1,.2,0.,.1,0.,0.,0.,0.,0.])
    spatial=x-x[0];cdf=np.array([0.,.1,.5,.8])
    q=np.exp(-.1*radius[:,None,None])*spatial[None,:,None]*amplitude
    right=q[:,-1:, :]-q
    c=q[:,:,None,:]*cdf[None,None,:,None]
    cr=right[:,:,None,:]*cdf[None,None,:,None]
    return TrackFirstAtlas(radius,x,t,powers,q,right,c,cr,{'beta':1.,'speed_m_per_ns':.3})


def test_orientation_basis_is_complete_well_conditioned_cubic():
    from lighthit.muon.track_first_atlas import orientation_nodes
    nodes,powers,matrix=orientation_nodes()
    assert np.linalg.cond(matrix)<32
    np.testing.assert_allclose(np.linalg.norm(nodes,axis=1),1.)
    coefficients=np.arange(10)*.123
    recovered=np.linalg.solve(matrix,matrix@coefficients)
    looks=np.array([[.23,.61,np.sqrt(1-.23**2-.61**2)],[-.8,.6,0.]])
    design=looks[:,0,None]**powers[:,0]*looks[:,2,None]**powers[:,1]
    np.testing.assert_allclose(design@recovered,design@coefficients,atol=1e-14)


def test_atlas_joint_rho_orientation_time_interpolation_and_additivity(tmp_path):
    from lighthit.muon.track_first_atlas import TrackFirstAtlas
    atlas=toy_atlas();rho=3.;look=np.array([.3,.4,np.sqrt(.75)])
    time=np.array([-.8,.2,1.8])*rho
    q,b=atlas.query(rho,look,-1.7*rho,1.1*rho,time)
    angular=1+.1*look[2]+.2*look[0]+.1*look[0]*look[2]
    expected_q=np.exp(-.3)*2.8*angular
    expected_b=expected_q*np.diff(np.interp(time/rho,atlas.time_over_rho_edges,[0.,.1,.5,.8]))
    np.testing.assert_allclose(q,expected_q,rtol=1e-14)
    np.testing.assert_allclose(b,expected_b,rtol=1e-14)
    q0,b0=atlas.query(rho,look,-1.7*rho,-.13*rho,time)
    q1,b1=atlas.query(rho,look,-.13*rho,1.1*rho,time)
    np.testing.assert_allclose(q,q0+q1,rtol=1e-14)
    np.testing.assert_allclose(b,b0+b1,rtol=1e-14)
    reflected=look.copy();reflected[1]*=-1
    qr,br=atlas.query(rho,reflected,-1.7*rho,1.1*rho,time)
    np.testing.assert_array_equal(b,br)
    assert qr==q
    path=tmp_path/'atlas.npz';atlas.save(path)
    loaded=TrackFirstAtlas.load(path)
    ql,bl=loaded.query(rho,look,-1.7*rho,1.1*rho,time)
    assert ql==q
    np.testing.assert_array_equal(b,bl)


def test_atlas_rejects_unsupported_geometry_and_negative_angular_reconstruction():
    from dataclasses import replace
    atlas=toy_atlas()
    for rho in [1.,5.]:
        with pytest.raises(ValueError,match='radius outside'):
            atlas.query(rho,[0.,0.,1.],-1.,1.,[-.5,.5])
    broken=replace(atlas,charge_left=-atlas.charge_left,charge_right=-atlas.charge_right)
    with pytest.raises(ValueError,match='negative physical'):
        broken.query(3.,[0.,0.,1.],-1.,1.,[-.5,.5])


def test_helpers_reproduce_a_cubic_row_and_the_geometric_amplitude():
    # one monomial (constant), prefixes linear in x: the difference is the length of [x_1, x_2]
    left = np.zeros((2, 4, 10)); left[:, :, 0] = [0., 1., 2., 4.]
    right = left[:, -1:, :] - left
    ends = source_cells(np.array([-2., -1., 0., 2.]), np.array([[-1.5, 1.]]))
    features = np.zeros((1, 10)); features[0, 0] = 1.
    q = prefix_difference(left, right, radius=np.array([0]), ends=ends, features=features)
    np.testing.assert_allclose(q, [2.5], rtol=1e-15)
    # A = a_0^(1-w) a_1^w with a_j = r_j^-2 at the nodes 2 and 4 and w = 1/2 + ...: the formula itself
    bracket = radius_bracket(np.array([1., 2., 4.]), 2.**1.5)
    mix = radius_mix(weight=bracket.weight, value_low=1., total_low=2.**-2, value_high=1., total_high=4.**-2)
    assert bracket.bracket == 1
    np.testing.assert_allclose(mix.amplitude, 2.**-2 * (4. / 2.)**(-2 * bracket.weight), rtol=1e-15)
    # exact for an exponential: a = exp(-rho/L) has ln a linear in rho
    exponential = radius_mix(weight=0.3, value_low=1., total_low=np.exp(-1.), value_high=1., total_high=np.exp(-2.))
    np.testing.assert_allclose(exponential.amplitude, np.exp(-(1. + 0.3)), rtol=1e-15)
    np.testing.assert_allclose(mix.shape, 1. / 2.**-2 * (1 - bracket.weight) + 1. / 4.**-2 * bracket.weight)


def test_charge_at_radius_clips_roundoff_and_refuses_a_negative_response():
    from lighthit.muon.track_first_atlas import (NEGATIVE_RECONSTRUCTION_RTOL, SourceCells, charge_at_radius)
    ends = SourceCells(cells=np.array([0, 1]), fractions=np.array([0., 1.]))
    features = np.eye(10)[0]
    # constant monomial, charge prefix 0, 2, 3 at the edges: the whole track has a_j = 3
    left = np.zeros((1, 3, 10)); left[0, :, 0] = [0., 2., 3.]
    right = left[:, -1:, :] - left
    node = charge_at_radius(left, right, radius=0, ends=ends, features=features)
    assert (node.charge_pe, node.total_pe) == (3., 3.)
    # a charge below zero by less than N eps a_j is roundoff: clipped to 0
    tiny = np.zeros((1, 3, 10)); tiny[0, :, 0] = [0., 1., 1. - 0.5 * NEGATIVE_RECONSTRUCTION_RTOL]
    assert charge_at_radius(tiny, tiny[:, -1:] - tiny, radius=0, ends=ends, features=features).charge_pe >= 0.
    # by more than that: refused, as is a_j <= 0
    for sign in (-1., 0.):
        with pytest.raises(ValueError, match='negative physical'):
            charge_at_radius(sign * left, sign * right, radius=0, ends=ends, features=features)


def test_charge_at_radius_of_many_pieces_equals_the_scalar_one():
    from lighthit.muon.track_first_atlas import charge_at_radius, source_cells
    rng = np.random.default_rng(17)
    left = np.zeros((2, 4, 10)); left[:, :, 0] = np.array([0., 1., 2., 4.]) * np.array([[1.], [2.]])
    right = left[:, -1:, :] - left
    ends = source_cells(np.array([-2., -1., 0., 2.]), np.sort(rng.uniform(-2., 2., (6, 2)), axis=1))
    features = np.tile(np.eye(10)[0], (6, 1))
    radius = np.array([0, 1, 0, 1, 1, 0])
    many = charge_at_radius(left, right, radius=radius, ends=ends, features=features)
    for p in range(6):
        one = charge_at_radius(left, right, radius=radius[p], features=features[p],
                               ends=type(ends)(cells=ends.cells[p], fractions=ends.fractions[p]))
        np.testing.assert_allclose([many.charge_pe[p], many.total_pe[p]], [one.charge_pe, one.total_pe], rtol=1e-15)


def test_monomial_prefixes_are_a_mapping_of_the_four_tables():
    from lighthit.muon.track_first_atlas import MonomialPrefixes
    table = np.zeros((2, 10))
    prefixes = MonomialPrefixes(charge_left=table, charge_right=table, cdf_left=table, cdf_right=table)
    assert list(prefixes) == ['charge_left', 'charge_right', 'cdf_left', 'cdf_right']
    assert prefixes['cdf_left'] is prefixes.cdf_left and len(dict(prefixes)) == 4
    with pytest.raises(KeyError):prefixes['powers']


def test_written_store_answers_as_the_atlas_in_memory(tmp_path):
    from lighthit.muon.track_first_atlas import example_atlas, write_atlas_store
    atlas = example_atlas()
    store = TrackFirstAtlasStore(write_atlas_store(atlas, tmp_path))
    look = np.array([0., 0., 1.])
    piece = dict(rho_m=2.7, orientation=look, u_low_m=-3., u_high_m=2.5, tau_edges_ns=np.array([0., 2., 5.]))
    in_memory, on_disk = atlas.query(**piece), store.query(**piece)
    assert on_disk.charge_pe == in_memory.charge_pe
    np.testing.assert_array_equal(on_disk.bins_pe, in_memory.bins_pe)
    assert store.query_charge(rho_m=2.7, orientation=look, u_low_m=-3., u_high_m=2.5) == in_memory.charge_pe
    assert store.resident_bytes > store.charge_left.nbytes
    assert store.time_row_loads == 2


def test_orientation_basis_matches_the_monomials_of_its_looks():
    from lighthit.muon.track_first_atlas import acceptance_features
    basis = orientation_nodes()
    np.testing.assert_array_equal(basis.matrix, acceptance_features(basis.looks, basis.powers))
    np.testing.assert_allclose(np.linalg.norm(basis.looks, axis=1), 1.)
    assert np.all(basis.looks[:, 1] >= 0.)


def test_query_many_matches_the_scalar_query_and_marks_a_refused_piece():
    from lighthit.muon.track_first_atlas import example_atlas
    atlas = example_atlas()
    look = np.tile([0., 0., 1.], (3, 1))
    rho = np.array([2.5, 3.5, 9.])  # the last radius is outside the atlas
    edges = np.array([0., 2., 4.])
    many = atlas.query_many(rho_m=rho, orientation=look, u_low_m=-2., u_high_m=2., edges_ns=edges, shift_ns=0.,
                            coefficient0_per_m=2.)
    assert list(many.ok) == [True, True, False]
    assert many.charge_pe[2] == 0. and not many.bins_pe[2].any()
    for p in range(2):
        one = atlas.query(rho_m=rho[p], orientation=look[p], u_low_m=-2., u_high_m=2., tau_edges_ns=edges,
                          coefficient0_per_m=2.)
        np.testing.assert_allclose(many.charge_pe[p], one.charge_pe, rtol=1e-14)
        np.testing.assert_allclose(many.bins_pe[p], one.bins_pe, rtol=1e-14)
    with pytest.raises(ValueError, match='radius outside'):
        atlas.query(rho_m=9., orientation=look[0], u_low_m=-2., u_high_m=2., tau_edges_ns=edges)


def test_charge_scales_linearly_with_c0_and_is_zero_for_an_empty_source():
    from lighthit.muon.track_first_atlas import example_atlas
    atlas = example_atlas()
    look = np.array([0., 0., 1.])
    one = atlas.query_charge(rho_m=3., orientation=look, u_low_m=-3., u_high_m=3.)
    three = atlas.query_charge(rho_m=3., orientation=look, u_low_m=-3., u_high_m=3., coefficient0_per_m=3.)
    assert three == pytest.approx(3. * one, rel=1e-15)
    assert atlas.query_charge(rho_m=3., orientation=look, u_low_m=1., u_high_m=1.) == 0.
    with pytest.raises(ValueError, match='radius outside'):
        atlas.query_charge(rho_m=3., orientation=look, u_low_m=-3., u_high_m=3., coefficient0_per_m=-1.)


def test_aligned_times_before_a_positive_first_y_are_refused_as_the_query_edges_are():
    # causal atlas whose time axis starts at y = 0.5 ns/m: the light between y = 0 and 0.5 is not stored
    from dataclasses import replace
    from lighthit.muon.track_first_atlas import example_atlas
    toy = example_atlas()
    atlas = replace(toy, time_over_rho_edges=toy.time_over_rho_edges + 0.5,
                    metadata={"beta": 1.0, "speed_m_per_ns": 0.3, "causal_zero_before_tau0": True})
    look = np.array([0., 0., 1.])
    # y = [0.6, 1.5, 2.3] lies inside; T_0 = 1.2 ns aligns it at r = 2 m by 1.2 (1/3 - 1/2) = -0.2 to y = 0.4
    tau_edges = np.array([1.8, 4.5, 6.9])
    with pytest.raises(ValueError, match="aligned time edges"):
        atlas.query(3., look, -3., 3., tau_edges, radial_time_origin_ns=1.2)
    many = atlas.query_many(np.array([3.]), look[None], -3., 3., tau_edges, 0., radial_time_origin_ns=1.2)
    assert not many.ok[0] and not many.bins_pe.any()
    # without the radial shift the edges stay inside and are answered
    assert atlas.query_many(np.array([3.]), look[None], -3., 3., tau_edges, 0.).ok[0]
