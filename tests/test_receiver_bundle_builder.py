"""Portable cache preparation, interruption handling and publication gates."""
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import json
import os
import shutil
import subprocess
import sys

import numpy as np
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools/tables'))
import build_receiver_bundle as bundle
from test_model_file import model as example_model
from lighthit.receiver import SphereSurface


@pytest.fixture
def model_path(tmp_path):
    m=example_model();m=replace(m,detector=replace(m.detector,receiver_surface=SphereSurface(.216)))
    p=tmp_path/'model.npz';m.save(p);return p


def test_plan_is_read_only_and_keeps_all_fast_components(model_path,tmp_path,capsys):
    root=tmp_path/'output'
    assert bundle.main(['--model',str(model_path),'--output',str(root),'--jobs','3','--plan'])==0
    plan=json.loads(capsys.readouterr().out);assert not root.exists()
    names=[s['name'] for s in plan['stages']]
    assert names.index('q1-reference')<names.index('q1-adaptive')
    assert names.index('fast-packs')<names.index('primary-ge2')
    assert {'time-beta1','time-beta0999','glass-cubature','surface-preview','time-validation'}<=set(names)
    cmd=next(s['commands'][0] for s in plan['stages'] if s['name']=='fast-packs')
    assert cmd[cmd.index('--manifest-name')+1]=='shower-data.pending.json'
    cubature = next(stage['commands'][0] for stage in plan['stages']
                    if stage['name'] == 'charge-cubature')
    assert Path(cubature[cubature.index('--first-entry-tables') + 1]) == root / 'tables/first-entry'
    for stage in plan['stages']:
        for command in stage['commands']:
            assert Path(command[1]).is_file()
            assert '--model' in command
    axes=bundle._grids(.216,1000.)
    assert len(axes)==308 and axes[0]>.216 and axes[-1]==1000.
    assert len(bundle.TIME_RADII)==30 and 5.75 in bundle.TIME_RADII and 6.5 in bundle.TIME_RADII


def test_every_program_of_the_recipe_is_in_the_identity(model_path, tmp_path):
    """A change of any program that a stage runs must stop the reuse of its tables."""
    stages = bundle.preparation(model_path, tmp_path / 'bundle', jobs=1)
    programs = {Path(command[1]).relative_to(bundle.REPOSITORY) for stage in stages for command in stage.commands}
    assert Path('tools/tables/validate_receiver_cubature.py') in programs
    assert {str(program) for program in programs} <= set(bundle.identity(model_path)['code'])


def test_real_subprocess_resume_and_failed_stage_do_not_publish(tmp_path):
    root=tmp_path/'out';a=root/'a.txt';b=root/'b.txt';ready=root/'ready'
    first=bundle.Stage('a',(a,),[[sys.executable,'-c',f"from pathlib import Path;Path({str(a)!r}).write_text('a')"]])
    failed=bundle.Stage('b',(b,),[[sys.executable,'-c','raise SystemExit(3)']])
    engine=bundle.Builder(root,{'physics':'same'})
    with pytest.raises(subprocess.CalledProcessError):engine.run([first,failed],finalize=lambda:ready.touch())
    assert not ready.exists()
    state=json.loads((root/'.prepare/build.json').read_text());assert set(state['completed'])=={'a'}
    stamp=a.stat().st_mtime_ns
    second=bundle.Stage('b',(b,),action=lambda:b.write_text('b'))
    engine.run([first,second],finalize=lambda:ready.touch())
    assert ready.exists() and a.stat().st_mtime_ns==stamp
    assert (root/'.prepare/logs/b.log').exists()


def test_resume_refuses_changed_model_and_preserves_existing_files(tmp_path):
    root=tmp_path/'out';p=root/'data';stage=bundle.Stage('data',(p,),action=lambda:p.write_text('science'))
    bundle.Builder(root,{'model':'one'}).run([stage])
    with pytest.raises(ValueError,match='changed'):
        bundle.Builder(root,{'model':'two'}).run([stage])
    assert p.read_text()=='science'
    p.write_text('changed')
    with pytest.raises(ValueError,match='changed|truncated'):
        bundle.Builder(root,{'model':'one'}).run([stage])


@pytest.mark.parametrize('worker_flag',['--jobs','--workers','--radius-workers'])
def test_worker_count_can_change_without_rebuilding_completed_science(tmp_path,worker_flag):
    root=tmp_path/'out';p=root/'science';calls=[]
    def run(command,log):calls.append(command);p.write_text('result')
    stage=lambda jobs:bundle.Stage('same',(p,),[['program',worker_flag,str(jobs)]])
    engine=bundle.Builder(root,{},runner=run);engine.run([stage(1)]);engine.run([stage(3)])
    assert len(calls)==1


def test_component_validator_gates_checkpoint_and_final_publication(tmp_path):
    root=tmp_path/'out';p=root/'unvalidated';ready=root/'ready'
    def reject():raise ValueError('physical check failed')
    stage=bundle.Stage('check',(p,),action=lambda:p.write_text('candidate'),validate=reject)
    with pytest.raises(ValueError,match='physical check'):bundle.Builder(root,{}).run([stage],finalize=lambda:ready.touch())
    assert not ready.exists() and not json.loads((root/'.prepare/build.json').read_text())['completed']


def test_output_lock_covers_finalization_and_is_released_after_failure(tmp_path):
    root=tmp_path/'out';p=root/'data'
    stage=bundle.Stage('data',(p,),action=lambda:p.write_text('x'))
    def finalize():
        with pytest.raises(RuntimeError,match='another builder'):
            with bundle.build_lock(root/'.prepare'):pass
        raise RuntimeError('interrupted final validation')
    with pytest.raises(RuntimeError,match='interrupted'):bundle.Builder(root,{}).run([stage],finalize=finalize)
    with bundle.build_lock(root/'.prepare'):pass


def test_inventory_verifies_portable_content_and_rejects_escaping_paths(tmp_path):
    root=tmp_path/'one';root.mkdir();(root/'data').write_text('abc')
    inv=bundle.inventory(root,[root/'data']);moved=tmp_path/'two';shutil.move(root,moved)
    bundle.verify_inventory(moved,inv)
    with pytest.raises(ValueError,match='escapes'):bundle.verify_inventory(moved,{'../outside':{'size':1,'sha256':''}})
    outside=tmp_path/'outside';outside.write_text('secret');(moved/'link').symlink_to(outside)
    with pytest.raises(ValueError,match='escapes'):bundle.inventory(moved,[moved/'link'])


def test_original_bundle_is_not_overwritten(tmp_path):
    root=tmp_path/'existing';root.mkdir();p=root/'model.npz';p.write_bytes(b'original')
    with pytest.raises(FileExistsError):bundle.Builder(root,{}).run([])
    assert p.read_bytes()==b'original'


def _candidate(root,model_path):
    from lighthit.receiver_data import encode_settings
    root.mkdir();(root/'model').mkdir();shutil.copyfile(model_path,root/'model/bgvd-model.npz')
    tables=root/'tables';muon=tables/'muon';muon.mkdir(parents=True)
    for p in ['rte-cache','ge2-pack','ge2-band-fold','first-entry','muon/q1-atlas','muon/ge2-atlas']:(tables/p).mkdir()
    for p in ['first-beta/first-beta-charge.npz','ge2-beta/beta-charge.npz','surface-preview/surface-preview.npz','preview-proposal.npz','first-time-beta.json','surface-rule.npz']:
        p=muon/p;p.parent.mkdir(exist_ok=True);p.write_text('fixture')
    settings={'scattered_receiver':'first-entry','first_entry_tables':tables/'first-entry'}
    bundle.write_json(tables/'shower-data.pending.json',dict(rte_cache='rte-cache',ge2_pack='ge2-pack',ge2_band_fold='ge2-band-fold',kernel_settings=encode_settings(settings,tables)))


def test_real_manifests_publish_after_component_checks_and_work_after_move(tmp_path,model_path,monkeypatch):
    import lighthit.shower,lighthit.muon,lighthit.receiver_prompt
    root=tmp_path/'cache';_candidate(root,model_path);calls=[]
    class Engine:
        def __init__(self,kernel,data):self.kernel=kernel
        def tables(self):calls.append('tables')
    monkeypatch.setattr(lighthit.shower,'ShowerTransport',Engine)
    monkeypatch.setattr(lighthit.muon,'MuonTransport',Engine)
    monkeypatch.setattr(lighthit.receiver_prompt,'FirstEntryPrompt',lambda k:calls.append('geometry'))
    bundle.publish(root);assert calls==['tables','geometry','tables']
    bundle.write_json(root/'bundle.json',dict(schema=bundle.RECIPE,complete=True,files=bundle.inventory(root,[root/'model',root/'tables'])))
    moved=tmp_path/'relocated';shutil.move(root,moved);bundle.check(moved)
    data=lighthit.muon.MuonData.load(moved/'tables/muon-data.json')
    assert all(Path(p).is_relative_to(moved) for p in [data.rte_cache,data.preview_atlas,data.primary_first_time_beta,data.primary_first_cubature,data.kernel_settings['first_entry_tables']])


def test_publication_failure_leaves_no_final_runtime_manifests(tmp_path,model_path,monkeypatch):
    import lighthit.shower,lighthit.muon,lighthit.receiver_prompt
    root=tmp_path/'cache';_candidate(root,model_path)
    class Good:
        def __init__(self,kernel,data):self.kernel=kernel
        def tables(self):pass
    class Bad(Good):
        def tables(self):raise ValueError('optics mismatch')
    monkeypatch.setattr(lighthit.shower,'ShowerTransport',Good);monkeypatch.setattr(lighthit.muon,'MuonTransport',Bad)
    monkeypatch.setattr(lighthit.receiver_prompt,'FirstEntryPrompt',lambda k:None)
    with pytest.raises(ValueError,match='optics mismatch'):bundle.publish(root)
    assert not (root/'tables/shower-data.json').exists() and not (root/'tables/muon-data.json').exists()


def test_zero_support_row_check_is_finite_without_relaxing_nonzero_checks(monkeypatch):
    import build_track_first_atlas
    import lighthit.muon.track_first_primitive as primitive
    monkeypatch.setattr(primitive,'build_track_first_rows',lambda *a,**k:[SimpleNamespace(charge_cells=np.array([0.]),bins_cells=np.zeros((1,162)),metadata={'build_cpu_s':0.})])
    result=build_track_first_atlas.check_geometry(None,lambda *args:(0.,np.zeros(162)),300.,1.)
    assert all(r['bins_l1_relative']==0 and r['charge_relative_error']==0 for r in result)
    with pytest.raises(ValueError,match='outside'):
        build_track_first_atlas.check_geometry(None,lambda *args:(0.,np.ones(162)),300.,1.)


def test_row_view_reads_a_row_as_the_complete_atlas_does():
    import build_track_first_atlas
    from lighthit.muon.track_first_atlas import example_atlas
    atlas=example_atlas();j=0;radius=float(atlas.radii_m[j]);look=np.array([.6,0.,.8])
    row={key:getattr(atlas,key)[j] for key in ('charge_left','charge_right','cdf_left','cdf_right')}
    edges=np.array([0.,.5*radius,radius])
    view=build_track_first_atlas.row_view(row,radius,x=atlas.x_edges,t=atlas.time_over_rho_edges,powers=atlas.powers)
    one=view.query(radius,look,-.5*radius,.5*radius,edges)
    full=atlas.query(radius,look,-.5*radius,.5*radius,edges)
    assert one.charge_pe==pytest.approx(full.charge_pe,rel=1e-12) and full.charge_pe>0
    np.testing.assert_allclose(one.bins_pe,full.bins_pe,rtol=1e-12)


def test_model_based_optics_loader_does_not_import_private_provider(tmp_path,model_path,monkeypatch):
    import lighthit as lh
    import build_track_ge2_atlas
    from lighthit.ge2_kernel_store import Ge2KernelStore
    k=lh.load_model(model_path).kernel(lh.KernelConfig(omega_per_ns=np.linspace(0.,1.2,65)))
    keys=tuple('band-'+str(j) for j in range(32));cache=tmp_path/'rte';cache.mkdir()
    for key,w in zip(keys,k.wavelength.wavelength_nm):
        np.savez_compressed(cache/('directional-'+key+'.npz'),metadata=json.dumps({'medium':dict(wavelength_nm=float(w),**{name:float(value) for name,value in k.medium.sample(float(w)).items()},g=k.medium.g)}))
    pack={'omega':k.config.omega_per_ns,'degree':32,'acceptance_degree':3,'log_r':np.log([3.,300.])}
    monkeypatch.setattr(Ge2KernelStore,'load',lambda *a,**k:SimpleNamespace(bundles={(keys,32,tuple(range(65))):pack}))
    monkeypatch.setitem(sys.modules,'bgvd_model',None)
    kernel,_,_=build_track_ge2_atlas.load_optics(tmp_path/'pack',cache,model_path)
    np.testing.assert_array_equal(kernel.medium.absorption_per_m,k.medium.absorption_per_m)


def test_checkpoint_failure_never_exposes_partial_arrays(tmp_path,monkeypatch):
    from lighthit import _atomic
    old=tmp_path/'old.npz';fresh=tmp_path/'fresh.npz'
    _atomic.savez(old,value=np.array([3.,4.]))
    def fail(path,**arrays):
        Path(path).write_bytes(b'partial')
        raise OSError('interrupted write')
    monkeypatch.setattr(_atomic.np,'savez_compressed',fail)
    for path in [old,fresh]:
        with pytest.raises(OSError,match='interrupted'):_atomic.savez(path,value=np.ones(1))
    assert not fresh.exists()
    with np.load(old) as data:np.testing.assert_array_equal(data['value'],[3.,4.])


def test_interrupted_temporary_files_are_not_runtime_products(tmp_path):
    root=tmp_path/'cache';root.mkdir();(root/'preview-proposal.npz').write_bytes(b'complete')
    partial=root/'table-orphan';partial.mkdir();(partial/'checkpoint.npz').write_bytes(b'incomplete')
    (root/'other.tmp.npz').write_bytes(b'incomplete')
    assert set(bundle.inventory(root,[root]))=={'preview-proposal.npz'}


def test_real_bootstrap_needs_no_preexisting_cache(model_path,tmp_path):
    root=tmp_path/'new';stages=bundle.preparation(model_path,root,2)
    bundle.Builder(root,{'model':bundle.digest(model_path)}).run(stages[:1])
    assert bundle.digest(root/'model/bgvd-model.npz')==bundle.digest(model_path)
    assert len(np.load(root/'.prepare/radii.npy'))==308
    assert len(np.load(root/'.prepare/primary-radii.npy'))==328
    np.testing.assert_array_equal(np.load(root/'.prepare/primary-radii.npy')[:308],np.load(root/'.prepare/radii.npy'))
    assert json.loads((root/'.prepare/fold-template.json').read_text())['band_fold']['bands']==[10,16,21]
    assert not (root/'bundle.json').exists()


def test_primary_grid_extends_the_ordinary_grid_to_the_farthest_atlas_point(model_path, tmp_path):
    root = tmp_path / 'new'
    stage = bundle.preparation(model_path, root, 1)[0]
    stage.action()
    ordinary = np.load(root / '.prepare/radii.npy')
    primary = np.load(root / '.prepare/primary-radii.npy')
    rho_max = bundle.PRIMARY_RADII[-1]
    assert np.array_equal(primary[:len(ordinary)], ordinary)
    assert primary[-1] == pytest.approx(np.hypot(rho_max, rho_max * bundle.PRIMARY_AXIAL_HALF_WIDTH))
    assert len(primary) == len(ordinary) + bundle.PRIMARY_EXTENSION_INTERVALS


@pytest.mark.parametrize('radius_m', [2.998, 3.5])
def test_the_recipe_refuses_a_glass_radius_beyond_the_near_grid(tmp_path, radius_m):
    m = example_model()
    path = tmp_path / 'large.npz'
    replace(m, detector=replace(m.detector, receiver_surface=SphereSurface(radius_m))).save(path)
    with pytest.raises(ValueError, match='below 3 m'):
        bundle._check_model(path)


@pytest.mark.parametrize('parameters,accepted',[((.45,-.45,.10),True),((.3,-.3,.2,.1,.05),False)])
def test_model_check_takes_acceptance_up_to_cubic(tmp_path,parameters,accepted):
    """A quadratic acceptance is a cubic one with zero top coefficient; degree 4 is refused."""
    m=example_model();om=replace(m.om_response,angular_parameters=np.array(parameters))
    angular,spectral=om.functions()
    m=replace(m,om_response=om,detector=replace(m.detector,angular_acceptance=angular))
    p=tmp_path/'model.npz';m.save(p)
    if accepted:
        assert bundle._check_model(p).glass_radius_m==pytest.approx(.216)
    else:
        with pytest.raises(ValueError,match='degree at most 3'):
            bundle._check_model(p)


def test_far_step_adds_rows_above_60_m_and_keeps_the_default_recipe(model_path, tmp_path):
    def radii(stages, name):
        command = next(stage for stage in stages if stage.name == name).commands[0]
        values = command[command.index('--radii') + 1:]
        return [float(v) for v in values[:next((i for i, v in enumerate(values) if v.startswith('--')), None)]]

    default, dense = (bundle.preparation(model_path, tmp_path / 'new', 1, step) for step in (None, 6.))
    assert radii(default, 'primary-q1') == bundle.PRIMARY_RADII
    assert radii(default, 'time-validation') == bundle.TIME_CHECK_RADII
    for name, recipe_rows in (('primary-q1', bundle.PRIMARY_RADII), ('time-beta1', bundle.TIME_RADII),
                              ('time-beta0999', bundle.TIME_RADII)):
        rows = np.array(radii(dense, name))
        assert set(recipe_rows) <= set(rows.tolist())
        assert np.diff(rows)[rows[:-1] >= 60.].max() <= 6. and np.all(np.diff(rows) > 0)
        assert rows[rows <= 60.].tolist() == [v for v in recipe_rows if v <= 60.]
    rows, checks = radii(dense, 'time-beta1'), radii(dense, 'time-validation')
    assert not {v for v in checks if v > 60.} & set(rows)
    for name in ('time-beta1', 'time-beta0999'):
        plain, fine = (next(s for s in plan if s.name == name).commands[0] for plan in (default, dense))
        assert '--time-step' not in plain
        assert float(fine[fine.index('--time-step') + 1]) == bundle.FAR_TIME_STEP_NS


def test_a_bundle_with_the_standard_rows_is_not_taken_for_one_with_a_far_step(model_path, tmp_path, monkeypatch):
    root = tmp_path / 'new'
    root.mkdir()
    (root / 'bundle.json').write_text('{}')
    monkeypatch.setattr(bundle, 'check', lambda path, **options: dict(identity=bundle.identity(model_path)))
    bundle._prepare_bundle(root, model_path, [])
    with pytest.raises(ValueError, match='another model, recipe or environment'):
        bundle._prepare_bundle(root, model_path, [], 6.)


def test_oms_of_two_areas_are_refused_before_the_build(model_path, tmp_path):
    from dataclasses import replace
    from lighthit import load_model
    model = load_model(model_path)
    area_m2 = np.full(len(model.detector), .1)
    area_m2[-1] = np.nextafter(.1, 1.)
    path = replace(model, detector=replace(model.detector, effective_area_m2=area_m2)).save(tmp_path / 'two.npz')
    with pytest.raises(ValueError, match='one effective area'):
        bundle.preparation(path, tmp_path / 'out', 1)


def test_the_cone_reference_stays_inside_the_water(model_path):
    from dataclasses import replace
    from lighthit import load_model
    import build_response_cubature as cubature
    model = load_model(model_path)
    water = replace(model.medium, wavelength_nm=np.linspace(400., 440., len(model.medium.wavelength_nm)))
    kernel = replace(model, medium=water).kernel()
    expected = water.sample([440.])['phase_index'][0]
    assert cubature.reference_phase_index(kernel) == expected
