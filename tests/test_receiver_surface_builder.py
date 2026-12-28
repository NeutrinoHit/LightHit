"""The programs that build the first-entry tables and pack a directional bank, on small grids."""
from dataclasses import replace
from pathlib import Path
import importlib
import json

import numpy as np
import pytest

from lighthit.directional import DirectionalCache
from lighthit.receiver import SphereSurface
from test_model_file import model as example_model

SCRIPTS = Path(__file__).resolve().parents[1] / 'tools/tables'
GLASS_RADIUS_M = .216

#: Three distances from 3 to 10 m.
DISTANCES = ('--r-min', 3, '--r-max', 10, '--radii', 3)
#: Coarse transport: the tests compare two tables of one resolution, not the physics of the light.
TRANSPORT = ('--source-degree', 4, '--scattering-degree', 8, '--k-max', 1, '--angular-pairs', 8,
             '--radial-nodes', 16, '--wavelength-nodes', 3, '--frequencies', 0)
#: Coarse arrival profiles of order 1.
PROFILES = ('--hit-nodes', 3, '--miss-nodes', 3, '--time-nodes', 9, '--path-nodes', 8)


@pytest.fixture
def surface(monkeypatch):
    """The module ``receiver_surface``."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module('receiver_surface')


@pytest.fixture
def route(monkeypatch):
    """The module ``prepare_receiver_route``."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    return importlib.import_module('prepare_receiver_route')


@pytest.fixture
def model_path(tmp_path):
    """The example model with glass spheres."""
    model = example_model()
    model = replace(model, detector=replace(model.detector, receiver_surface=SphereSurface(GLASS_RADIUS_M)))
    return model.save(tmp_path / 'model.npz')


def run(program, *words):
    """Run ``main`` of a program with the words of its command line."""
    assert program.main([str(word) for word in words]) == 0


def test_two_jobs_write_the_atlas_of_one(surface, model_path, tmp_path):
    """Order 1 built in radial blocks and joined has the arrays of the build in one process."""
    for name, extra in (('one', ()), ('two', ('--jobs', 2, '--discard-blocks'))):
        run(surface, 'q1', '--model', model_path, '--output', tmp_path / name, *DISTANCES, *PROFILES, *extra)
    arrays = sorted(path.name for path in (tmp_path / 'one').glob('*.npy'))
    assert arrays and arrays == sorted(path.name for path in (tmp_path / 'two').glob('*.npy'))
    for name in arrays:
        np.testing.assert_array_equal(np.load(tmp_path / 'one' / name), np.load(tmp_path / 'two' / name))


def test_one_wavelength_table_is_the_band_of_the_bank(surface, model_path, tmp_path):
    """``vertex --band-index b`` solves the same light as band ``b`` of ``bank``."""
    band = 1
    run(surface, 'bank', '--model', model_path, '--output', tmp_path / 'bank', *DISTANCES, *TRANSPORT)
    run(surface, 'vertex', '--model', model_path, '--output', tmp_path / 'vertex.npz', *DISTANCES, *TRANSPORT,
        '--band-index', band)
    entry = json.loads((tmp_path / 'bank/manifest.json').read_text())['bands'][band]
    record = json.loads((tmp_path / 'vertex.json').read_text())
    assert record['wavelength_nm'] == entry['wavelength_nm'] and record['radius_m'] == GLASS_RADIUS_M
    from_bank = DirectionalCache.load(tmp_path / 'bank' / entry['file'])
    alone = DirectionalCache.load(tmp_path / 'vertex.npz')
    np.testing.assert_allclose(alone.coefficients, from_bank.coefficients, rtol=1e-12)


def test_paths_of_the_geometry_cover_the_farthest_missing_pencil(surface):
    """More scattering light needs longer paths; the grid takes the largest excess over the distance."""
    from lighthit.receiver_first_rows import optical_tables
    tables = optical_tables(dict(mut=[.05], mus=[.02], speed=[.22], s0w=[1.], s2w=[.5]))
    water = dict(radius_m=GLASS_RADIUS_M, g=.9, tables=tables)
    alone = [surface.largest_excess_unit(np.array([distance_m]), **water) for distance_m in (3., 10., 30.)]
    assert surface.largest_excess_unit(np.array([3., 10., 30.]), **water) == max(alone)
    assert min(alone) > 1.


@pytest.mark.parametrize('words, error, message', [
    (('q1', '--r-min', .1), ValueError, 'glass radius < r-min'),
    (('q1', '--receiver-index', 1000), ValueError, 'receiver index'),
    (('q1-time',), ValueError, '--fine-atlas is required'),
    (('q1-bands',), ValueError, '--geometry is required for q1-bands'),
    (('vertex', '--band-index', 32), ValueError, 'band index outside'),
])
def test_incomplete_commands_are_refused(surface, model_path, tmp_path, words, error, message):
    """A command that cannot give a table stops before anything is written to the output."""
    with pytest.raises(error, match=message):
        surface.main([str(word) for word in (*words, '--model', model_path, '--output', tmp_path / 'table')])
    assert not (tmp_path / 'table').exists()


def test_a_finished_table_is_not_overwritten(surface, model_path, tmp_path):
    """An existing output needs ``--force``."""
    (tmp_path / 'table').mkdir()
    with pytest.raises(FileExistsError, match='--force'):
        surface.main(['q1', '--model', str(model_path), '--output', str(tmp_path / 'table')])


def test_stationary_route_repeats_and_refuses_a_changed_bank(surface, route, model_path, tmp_path):
    """The bank is linked under the cache names; a second run accepts the links, a damaged table does not pass."""
    bank = tmp_path / 'bank'
    run(surface, 'bank', '--model', model_path, '--output', bank, *DISTANCES, *TRANSPORT)
    words = ('--model', model_path, '--bank', bank, '--first-entry-tables', tmp_path / 'first-entry',
             '--fold-template', tmp_path / 'unused.json', '--output', tmp_path / 'route', '--stationary-only')
    run(route, *words)
    run(route, *words)
    files = [bank / band['file'] for band in json.loads((bank / 'manifest.json').read_text())['bands']]
    linked = {path.stat().st_ino for path in (tmp_path / 'route/rte-cache').glob('directional-*.npz')}
    assert linked == {path.stat().st_ino for path in files}
    report = json.loads((tmp_path / 'route/preparation.json').read_text())
    assert report['frequency_nodes'] == 1 and report['source_degree'] == 4
    # an event route needs the grid of frequencies
    with pytest.raises(ValueError, match='frequency grid'):
        run(route, *words[:-1])
    damaged = files[1].read_bytes()
    files[1].unlink()
    files[1].write_bytes(damaged + b' ')
    with pytest.raises(ValueError, match='checksum mismatch'):
        run(route, *words)


def test_the_manifest_name_stays_in_the_output(route, tmp_path):
    """The manifest may not leave the folder of the route."""
    words = [word for name in ('model', 'bank', 'first-entry-tables', 'output', 'fold-template')
             for word in ('--' + name, str(tmp_path / name))]
    with pytest.raises(SystemExit):
        route.main([*words, '--manifest-name', '../shower-data.json'])
