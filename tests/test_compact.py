"""Exact and reduced transports of a runtime bundle, unpack and file checks."""
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from lighthit import compact
from lighthit.examples.glass_tables import example_tables
from lighthit.receiver_first_spectral import SpectralFirstEntry
from lighthit.receiver_geometry import ReceiverGeometry


def _digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _bundle(root):
    """Small runtime: a smooth CDF table, an RTE-like npz with two orders, a plain file."""
    rng = np.random.default_rng(3)
    u = np.linspace(0., 1., 64)
    rate = rng.uniform(.5, 3., (5, 3, 1, 2))
    cdf = 1. - np.exp(-rate * u[None, None, :, None])
    (root / 'tables/cdf').mkdir(parents=True)
    np.save(root / 'tables/cdf/hit_cdf.npy', cdf)
    coefficients = (rng.normal(size=(6, 9, 2)) + 1j * rng.normal(size=(6, 9, 2))) * 10. ** rng.uniform(-6, 0, (6, 1, 1))
    (root / 'tables/rte-cache').mkdir(parents=True)
    np.savez(root / 'tables/rte-cache/directional-a.npz', coefficients=coefficients, omega=np.arange(9.))
    (root / 'tables/notes.json').write_text('{"kept": true}\n')
    np.save(root / 'tables/big.npy', np.arange(300000, dtype=float))
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            rel = str(path.relative_to(root))
            files[rel] = dict(size=path.stat().st_size, sha256=_digest(path))
    (root / 'bundle.json').write_text(json.dumps(dict(complete=True, files=files)))
    return cdf, coefficients


@pytest.fixture
def groups(monkeypatch):
    monkeypatch.setattr(compact, 'DERIVED', {})
    monkeypatch.setattr(compact, 'GROUPS', [
        compact.CodedGroup('cdf', 'tables/cdf/hit_cdf.npy', None, 2, 'pod', 'cdf'),
        compact.CodedGroup('rte-cache', 'tables/rte-cache/directional-*.npz', ('coefficients',), 0,
                           'scaled32', 'field')])


def _pack(source, output, *extra):
    return compact.main(['pack', '--bundle', str(source), '--output', str(output), '--deflate', '--jobs', '1', *extra])


def _unpack(transport, output):
    return compact.main(['unpack', '--input', str(transport), '--output', str(output), '--jobs', '1'])


def test_shuffled_deflate_is_bit_exact(tmp_path):
    a = np.random.default_rng(0).normal(size=(37, 11)).astype(np.float32)
    compact.shz_write(tmp_path / 'a.shz', a)
    assert np.array_equal(compact.shz_read(tmp_path / 'a.shz'), a)


def test_exact_transport_restores_every_file(tmp_path, groups):
    source = tmp_path / 'full'; source.mkdir(); _bundle(source)
    assert _pack(source, tmp_path / 'exact') == 0
    manifest = json.loads((tmp_path / 'exact/compact.json').read_text())
    assert manifest['form'] == 'exact' and manifest['tolerance'] is None
    assert _unpack(tmp_path / 'exact', tmp_path / 'runtime') == 0
    report = json.loads((tmp_path / 'runtime/unpack-report.json').read_text())
    assert report['form'] == 'exact' and not report['differing']
    assert compact.main(['verify', '--bundle', str(tmp_path / 'runtime')]) == 0


def test_only_top_level_preparation_is_omitted(tmp_path, groups):
    source = tmp_path / 'full'
    _bundle(source)
    for name in ('.prepare/rows', 'tables/.prepare/rows', 'validation/result'):
        path = source / name
        path.parent.mkdir(parents=True)
        path.write_text('data')
    assert _pack(source, tmp_path / 'exact') == 0
    assert _unpack(tmp_path / 'exact', tmp_path / 'runtime') == 0
    runtime = tmp_path / 'runtime'
    assert not (runtime / '.prepare').exists()
    assert (runtime / 'tables/.prepare/rows').read_text() == 'data'
    assert (runtime / 'validation/result').read_text() == 'data'


def test_reduced_transport_keeps_row_error_and_marks_order1(tmp_path, groups):
    source = tmp_path / 'full'; source.mkdir(); cdf, coefficients = _bundle(source)
    assert _pack(source, tmp_path / 'reduced', '--tolerance', '1e-6', '--drop-rte-order1') == 0
    assert _unpack(tmp_path / 'reduced', tmp_path / 'runtime') == 0
    got = np.load(tmp_path / 'runtime/tables/cdf/hit_cdf.npy')
    rows, back = compact._rows(cdf, 2), compact._rows(got, 2)
    assert np.max(np.abs(back - rows) / np.abs(rows).max(axis=1)[:, None]) <= 1e-6
    assert np.array_equal(back[:, 0], rows[:, 0]) and np.array_equal(back[:, -1], rows[:, -1])
    assert np.all(np.diff(back, axis=1) >= 0)
    with np.load(tmp_path / 'runtime/tables/rte-cache/directional-a.npz') as d:
        restored, omega = d['coefficients'], d['omega']
    assert np.isnan(restored[..., 0]).all() and np.array_equal(omega, np.arange(9.))
    scale = np.abs(coefficients[..., 1]).max(axis=1, keepdims=True)
    assert np.max(np.abs(restored[..., 1] - coefficients[..., 1]) / scale) <= 1e-6
    report = json.loads((tmp_path / 'runtime/unpack-report.json').read_text())
    assert report['form'] == 'reduced' and report['drop_rte_order1']
    assert compact.main(['verify', '--bundle', str(tmp_path / 'runtime')]) == 0


def test_verify_and_unpack_refuse_changed_exact_files(tmp_path, groups):
    source = tmp_path / 'full'; source.mkdir(); _bundle(source)
    assert compact.main(['verify', '--bundle', str(source)]) == 0
    (source / 'tables/notes.json').write_text('{"kept": false}\n')
    assert compact.main(['verify', '--bundle', str(source)]) == 2
    (source / 'tables/notes.json').write_text('{"kept": true}\n')
    _pack(source, tmp_path / 'exact')
    (tmp_path / 'exact/files/tables/notes.json').write_text('{"kept": 0}\n')
    with pytest.raises(ValueError, match='transport files missing or changed'):
        _unpack(tmp_path / 'exact', tmp_path / 'runtime')


def test_compare_reports_decoding_error(tmp_path, groups):
    source = tmp_path / 'full'
    source.mkdir()
    _bundle(source)
    reduced, runtime = tmp_path / 'reduced', tmp_path / 'runtime'
    assert _pack(source, reduced, '--tolerance', '1e-6') == 0
    assert _unpack(reduced, runtime) == 0
    path = tmp_path / 'compare.json'
    assert compact.main(['compare', '--reference', str(source), '--candidate', str(runtime),
                         '--report', str(path)]) == 0
    rows = json.loads(path.read_text())
    cdf = next(row for row in rows if row['path'].endswith('hit_cdf.npy'))
    assert 0 < cdf['max_abs_over_max'] <= 1e-6


def test_exact_round_trip_rebuilds_first_entry_products(tmp_path, monkeypatch):
    source = tmp_path / 'full'
    tables = source / compact.FIRST
    shutil.copytree(example_tables().name, tables)
    bands = SpectralFirstEntry.load(tables / 'q1-bands')
    bands.prepare_quadratic(ReceiverGeometry.load(tables / 'geometry'), tables / 'q1-bands')
    recipes = {name: compact.DERIVED[name] for name in ('q1-integral', 'q1-adaptive', 'q1-bands')}
    monkeypatch.setattr(compact, 'DERIVED', recipes)
    files = {str(path.relative_to(source)): dict(size=path.stat().st_size, sha256=_digest(path))
             for path in source.rglob('*.npy')}
    (source / 'bundle.json').write_text(json.dumps(dict(complete=True, files=files)))
    packed, runtime = tmp_path / 'packed', tmp_path / 'runtime'
    assert compact.main(['pack', '--bundle', str(source), '--output', str(packed), '--jobs', '1']) == 0
    assert _unpack(packed, runtime) == 0
    for paths in recipes.values():
        for rel in paths:
            np.testing.assert_array_equal(np.load(runtime / rel), np.load(source / rel))


def test_pod_is_kept_when_it_is_smaller():
    u = np.linspace(0., 1., 40)
    rows = np.outer(np.linspace(1., 2., 30), 1. - np.exp(-3. * u))
    encoded = compact.encode([rows], 1, codec='pod', kind='cdf', tolerance=1e-6)
    assert encoded.metadata['codec'] == 'pod' and encoded.metadata['rank'] == 1
    assert encoded.metadata['max_row_error'] <= 1e-6


def test_pod_falls_back_to_scaled32_when_it_is_not_smaller():
    rows = np.random.default_rng(1).normal(size=(50, 8))
    encoded = compact.encode([rows], 1, codec='pod', kind='field', tolerance=1e-6)
    assert encoded.metadata['codec'] == 'scaled32' and encoded.basis is None


def test_pod_of_complex_rows_falls_back_to_complex_double_precision():
    """Below the single-precision round-off the coefficients of complex rows are complex128, not float64."""
    u = np.linspace(0., 1., 40)
    rows = np.outer(np.linspace(1., 2., 30), np.exp(-3. * u) * np.exp(2j * u))
    encoded = compact.encode([rows], 1, codec='pod', kind='field', tolerance=1e-12)
    assert encoded.metadata['codec'] == 'pod' and encoded.metadata['dtype'] == 'complex128'
    back = compact.decode_rows(encoded, 0, shape=rows.shape, axis=1)
    np.testing.assert_allclose(back, rows, rtol=0, atol=1e-12 * np.abs(rows).max())


def test_tolerance_below_round_off_is_refused():
    rows = np.random.default_rng(1).normal(size=(50, 8))
    with pytest.raises(ValueError, match='representable'):
        compact.encode([rows], 1, codec='scaled32', kind='field', tolerance=1e-12)


def test_cdf_endpoints_and_monotonicity_survive_decoding():
    u = np.linspace(0., 1., 33)
    rows = 1. - np.exp(-np.outer(np.linspace(.5, 4., 20), u))
    encoded = compact.encode([rows], 1, codec='scaled32', kind='cdf', tolerance=1e-6)
    back = compact.decode_rows(encoded, 0, shape=rows.shape, axis=1)
    assert np.array_equal(back[:, [0, -1]], rows[:, [0, -1]])
    assert np.all(np.diff(back, axis=1) >= 0)


def test_zero_row_has_scale_one_and_no_division_by_zero():
    constraints = compact._row_constraints(np.zeros((1, 4)), 'cdf')
    assert constraints.scale.tolist() == [1.0]
    encoded = compact.encode([np.zeros((1, 4))], 1, codec='scaled32', kind='cdf', tolerance=1e-6)
    assert encoded.metadata['max_row_error'] == 0.0


def test_rows_and_unrows_are_inverse_on_every_axis():
    array = np.random.default_rng(2).normal(size=(2, 3, 4))
    for axis in range(3):
        assert np.array_equal(compact._unrows(compact._rows(array, axis), array.shape, axis), array)


def test_npy_header_matches_the_file_layout(tmp_path):
    np.save(tmp_path / 'a.npy', np.zeros((2, 3)))
    header = compact._npy_header_of(tmp_path / 'a.npy')
    assert header.shape == (2, 3)
    assert (tmp_path / 'a.npy').stat().st_size == header.size_bytes + 6 * 8


def test_row_constraints_of_a_field_hold_only_the_scale():
    constraints = compact._row_constraints(np.array([[1., -3.]]), 'field')
    assert constraints.scale.tolist() == [3.0]
    assert constraints.flags is None and list(constraints.factors()) == ['scale']


def test_row_constraints_block_selects_rows():
    rows = np.array([[0., 1.], [0., 2.], [0., 4.]])
    block = compact._row_constraints(rows, 'cdf').block(slice(1, 3))
    assert block.last.tolist() == [2.0, 4.0]


def test_pod_rank_never_exceeds_the_vectors_of_the_basis_when_rows_are_fewer_than_samples():
    """Three rows of length 40 span at most three POD vectors."""
    u = np.linspace(0., 1., 40)
    rows = np.array([1. - np.exp(-k * u) for k in (1., 2., 3.)])
    encoded = compact.encode([rows], 1, codec='pod', kind='cdf', tolerance=1e-6)
    assert encoded.metadata['codec'] == 'pod'
    assert encoded.metadata['rank'] <= 3
    assert encoded.basis.shape == (40, encoded.metadata['rank'])


def test_pod_of_complex_rows_decodes_with_the_conjugate_basis():
    u = np.linspace(0., 1., 40)
    rows = np.outer(np.linspace(1., 2., 30), np.exp(-3. * u) * np.exp(2j * u))
    encoded = compact.encode([rows], 1, codec='pod', kind='field', tolerance=1e-6)
    back = compact.decode_rows(encoded, 0, shape=rows.shape, axis=1)
    assert np.abs(back - rows).max() <= 1e-6 * np.abs(rows).max()


def test_the_arrays_of_the_pack_are_found_under_the_names_of_its_index(tmp_path):
    """The table recipe writes ``0.npy``, ``1.npy``; an exported bundle has ``array-000.npy``."""
    index = tmp_path / compact.GE2_PACK_INDEX
    index.parent.mkdir(parents=True)
    index.write_text(json.dumps(dict(bundles=[dict(file='0.npy'), dict(file='1.npy')])))
    derived = compact._derived_products(tmp_path)
    assert {path for path, recipe in derived.items() if recipe == 'ge2'} == {
        'tables/ge2-pack/0.npy', 'tables/ge2-pack/1.npy', 'tables/ge2-band-fold/folded.npy'}


@pytest.mark.parametrize('member', ['../full/0.npy', '../../../outside.npy'])
def test_relative_ge2_array_stays_in_bundle(tmp_path, member):
    root = tmp_path / 'bundle'
    index = root / compact.GE2_PACK_INDEX
    index.parent.mkdir(parents=True)
    work = tmp_path / 'work'
    (work / 'pack').mkdir(parents=True)
    key = [['band'], 4, [0]]
    index.write_text(json.dumps(dict(bundles=[dict(file=member, key=key)])))
    (work / 'pack/pack.json').write_text(json.dumps(dict(bundles=[dict(file='0.npy', key=key)])))
    np.save(work / 'pack/0.npy', [1.])
    manifest = dict(ge2_pack='ge2-pack')
    if member == '../full/0.npy':
        assert compact._derived_products(root)['tables/full/0.npy'] == 'ge2'
        compact._install_ge2_pack(work, root / 'tables', manifest)
        np.testing.assert_array_equal(np.load(root / 'tables/full/0.npy'), [1.])
    else:
        with pytest.raises(ValueError):
            compact._derived_products(root)
        with pytest.raises(ValueError):
            compact._install_ge2_pack(work, root / 'tables', manifest)
        assert not (tmp_path / 'outside.npy').exists()
