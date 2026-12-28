"""Independent radius subprocesses join only checked, compatible checkpoints."""
import hashlib,json,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'tools/tables'))
from build_track_first_atlas import _AtlasBuild


@pytest.fixture
def child(tmp_path):
    script=tmp_path/'radius.py'
    script.write_text('''import argparse,json,hashlib
from pathlib import Path
import numpy as np
p=argparse.ArgumentParser();p.add_argument('--output',type=Path);p.add_argument('--radii',nargs='+',type=float);p.add_argument('--build-radii',type=float);a,_=p.parse_known_args()
r=a.build_radii
if (Path(__file__).parent/'fail').exists() and r==5:raise SystemExit(7)
a.output.mkdir(parents=True,exist_ok=True);name='row-'+str(r)+'.npz';path=a.output/name
np.savez(path,values=np.array([r,r*r]))
sha=hashlib.sha256(path.read_bytes()).hexdigest()
if (Path(__file__).parent/'corrupt').exists():sha='bad'
m=dict(optics_grid_hash='contract',radii_m=a.radii,rows=[dict(rho_m=r,file=name,sha256=sha)],row_checks={str(r):[dict(passed=True)]})
(a.output/'manifest.json').write_text(json.dumps(m))
''')
    return script


def atlas_build(tmp_path, workers=2):
    """The state of a build of the rows at 3 and 5 m in a new directory."""
    output = tmp_path / 'atlas'
    output.mkdir()
    args = SimpleNamespace(
        output=output, radius_workers=workers, workers=1, model=None, first_entry_tables=None, settings=None,
        beta=1., cells=96, time_step=.1, max_time_ns=900., check_rows=True, row_storage='compressed')
    radii = np.array([3., 5.])
    return _AtlasBuild(args=args, kernel=None, radii=radii, selected=radii, grid=SimpleNamespace(digest='contract'),
                       x_cone=1., manifest=dict(rows=[], row_checks={}), records={},
                       manifest_path=output / 'manifest.json')


def saved_radii(build):
    """The radii of the manifest on disk, m."""
    return [row['rho_m'] for row in json.loads(build.manifest_path.read_text())['rows']]


def test_real_radius_subprocesses_join_in_radius_order_and_preserve_completed_rows(tmp_path, child):
    build = atlas_build(tmp_path)
    build.build_in_processes(script=child)
    assert saved_radii(build) == [3., 5.]
    paths = [build.args.output / build.records[radius]['file'] for radius in (3., 5.)]
    for radius, path in zip((3., 5.), paths):
        with np.load(path) as row:
            np.testing.assert_array_equal(row['values'], [radius, radius * radius])
    written = [path.stat().st_mtime_ns for path in paths]
    build.args.radius_workers = 1
    build.build_in_processes(script=child)
    assert written == [path.stat().st_mtime_ns for path in paths]


def test_failed_radius_keeps_other_committed_rows_for_resume(tmp_path, child):
    build = atlas_build(tmp_path, workers=1)
    marker = tmp_path / 'fail'
    marker.touch()
    with pytest.raises(RuntimeError, match='radius 5.0 build failed'):
        build.build_in_processes(script=child)
    assert set(build.records) == {3.} and saved_radii(build) == [3.]
    path = build.args.output / build.records[3.]['file']
    original = path.read_bytes()
    marker.unlink()
    build.build_in_processes(script=child)
    assert set(build.records) == {3., 5.} and path.read_bytes() == original


def test_corrupt_radius_payload_is_not_joined(tmp_path, child):
    build = atlas_build(tmp_path)
    (tmp_path / 'corrupt').touch()
    with pytest.raises(ValueError, match='checksum'):
        build.build_in_processes(script=child)
    assert not build.records and not list(build.args.output.glob('row-*.npz'))


def test_stored_rows_retain_identical_npy_members_and_load_without_inflation(tmp_path):
    import zipfile
    from build_track_first_atlas import _write_row
    row=dict(cdf_left=np.arange(240.,dtype=float).reshape(4,6,10),
        cdf_right=np.linspace(0.,1.,240).reshape(4,6,10),charge_left=np.ones((4,10)),charge_right=np.zeros((4,10)))
    compressed=tmp_path/'compressed.npz';stored=tmp_path/'stored.npz'
    _write_row(compressed,row,'compressed');_write_row(stored,row,'stored')
    with zipfile.ZipFile(compressed) as a,zipfile.ZipFile(stored) as b:
        assert a.namelist()==b.namelist()
        for name in a.namelist():assert a.read(name)==b.read(name)
        assert all(i.compress_type==zipfile.ZIP_STORED for i in b.infolist())
    with np.load(stored,allow_pickle=False) as data:
        for key,value in row.items():np.testing.assert_array_equal(data[key],value)


def test_time_grid_starts_before_the_front_by_the_glass_advance_and_ends_at_the_longest_time():
    from build_track_first_atlas import GRID,time_over_rho_edges
    t=time_over_rho_edges(np.array([4.,5.]),glass_advance=.5,time_step_ns=3.,min_radius=3.,max_time_ns=900.)
    first_uniform=4.-.5-GRID.early_margin_ns/GRID.reference_rho_m
    assert t[0]==GRID.first_time_edge and t[-1]==300.
    assert np.isclose(t[1],first_uniform) and np.isclose(t[2]-t[1],3./GRID.reference_rho_m)


def test_place_verified_row_links_once_and_refuses_a_different_file(tmp_path):
    from build_track_first_atlas import place_verified_row
    source = tmp_path / 'source.npz'
    source.write_bytes(b'row')
    sha = hashlib.sha256(b'row').hexdigest()
    target = tmp_path / 'target.npz'
    place_verified_row(source, target, sha)
    assert target.read_bytes() == b'row'
    place_verified_row(source, target, sha)
    target.write_bytes(b'other')
    with pytest.raises(FileExistsError):
        place_verified_row(source, target, sha)
    with pytest.raises(ValueError, match='checksum differs'):
        place_verified_row(source, tmp_path / 'new.npz', 'bad')
    assert not (tmp_path / 'new.join.tmp').exists()
