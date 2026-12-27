"""Small optical table builds run from their CLI entry points."""
import doctest
import importlib
import json
import runpy
import sys
from dataclasses import asdict, replace
from pathlib import Path

import numba
import numpy as np
import pytest

from lighthit import DetectorArray, KernelConfig, OMResponse, SphereSurface, laser_table
from lighthit.bgvd import _example_model
from lighthit.constants import C_VACUUM_M_PER_NS, FRANK_TAMM_PREFACTOR_NM_PER_M
from lighthit.directional import DirectionalCache
from lighthit.muon.positive_fluence import PositiveFluenceAtlas
from lighthit.prompt import spectral_tables
from lighthit.receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
from lighthit.receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig
from lighthit.receiver_vertex import ReceiverVertexConfig


@pytest.fixture
def build(monkeypatch):
    scripts = Path(__file__).resolve().parents[1] / "tools/tables"
    monkeypatch.syspath_prepend(str(scripts))

    def run(script, *arguments):
        path = scripts / script
        monkeypatch.setattr(sys, "argv", [str(path), *map(str, arguments)])
        threads = numba.get_num_threads()
        try:
            numba.set_num_threads(1)
            try:
                runpy.run_path(str(path), run_name="__main__")
            except SystemExit as exit_:
                assert exit_.code == 0
        finally:
            numba.set_num_threads(threads)

    return run


def build_laser_table(*arguments):
    """The command ``lighthit-laser-table`` with these arguments."""
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        assert laser_table.main([str(argument) for argument in arguments]) == 0
    finally:
        numba.set_num_threads(threads)


@pytest.fixture
def optics(tmp_path, request):
    model = _example_model()
    response = OMResponse(
        getattr(request, 'param', [1., -.2, .1, -.05]), [400., 500.], [1., 1.], [400., 500.], [1., 1.],
    )
    angular, spectral = response.functions()
    detector = DetectorArray(
        positions_m=[[-5., 0., 0.], [5., 0., 0.]], orientations=[[0., 0., -1.]] * 2,
        effective_area_m2=np.pi * .25**2, angular_acceptance=angular,
        spectral_efficiency=spectral, receiver_surface=SphereSurface(.25),
    )
    model = replace(model, detector=detector, om_response=response)
    model_path = tmp_path / "model.npz"
    model.save(model_path)
    vertex = ReceiverVertexConfig(
        angular_pairs=8, radial_nodes=32, return_angle_nodes=8, return_path_nodes=16,
    )
    return model, model_path, vertex


@pytest.fixture
def first_entry(tmp_path, optics):
    model, _, _ = optics
    kernel = model.kernel(KernelConfig(wavelength_nodes=2))
    geometry = ReceiverGeometry.build(
        radii_unit=[1.004, 2., 4., 8., 16., 24., 32., 40., 48., 56., 64., 128., 256., 512., 1024.],
        g=model.medium.g, max_excess_unit=64.,
        config=ReceiverGeometryConfig(hit_nodes=3, miss_nodes=3, path_grid_nodes=9, path_nodes=8),
    )
    root = tmp_path / 'first-entry'
    geometry.save(root / 'geometry')
    SpectralFirstEntry.build(
        geometry=geometry, radius_m=.25, tables=spectral_tables(kernel),
        config=SpectralFirstEntryConfig(5),
    ).save(root / 'q1-bands')
    return root


def test_charge_pack_contains_exact_stationary_slice(tmp_path, build):
    source = tmp_path / "full"
    source.mkdir()
    omega = np.linspace(0., 1., 65)
    full = (1. - 1.j) * np.arange(2 * len(omega)).reshape(2, len(omega))
    np.save(source / "full.npy", full)
    item = dict(file="full.npy", key=[["example"], 4, list(range(len(omega)))],
                meta=dict(omega=omega.tolist()))
    (source / "pack.json").write_text(json.dumps(dict(bundles=[item])))
    output = tmp_path / "pack"

    build("build_ge2_charge_pack.py", "--source", source, "--output", output)

    alias, stationary = json.loads((output / "pack.json").read_text())["bundles"]
    assert (output / alias["file"]).resolve() == source / "full.npy"
    assert stationary["key"][-1] == [0]
    assert stationary["meta"]["omega"] == [0.]
    saved = np.load(output / stationary["file"])
    assert saved.dtype == full.dtype
    assert saved.tobytes() == full[..., :1].tobytes()


def test_charge_pack_records_the_bundles_it_leaves_out(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    pack = importlib.import_module("build_ge2_charge_pack")
    source = tmp_path / "full"
    source.mkdir()
    omega = np.linspace(0., 1.2, pack.FULL_FREQUENCY_NODES)
    np.save(source / "full.npy", np.ones((2, len(omega))))
    np.save(source / "short.npy", np.ones((2, 3)))
    bundles = [dict(file="full.npy", key=[["a"], 4, list(range(len(omega)))], meta=dict(omega=omega.tolist())),
               dict(file="short.npy", key=[["a"], 4, [0, 1, 2]], meta=dict(omega=[0., .1, .2]))]
    (source / "pack.json").write_text(json.dumps(dict(bundles=bundles)))

    audit = pack.build_charge_pack(source, tmp_path / "pack")

    assert len(audit.audit) == 1
    skipped = pack.SkippedBundle(index=1, file="short.npy", frequencies=3, first_frequency_per_ns=0.)
    assert audit.skipped == [skipped]
    saved = json.loads((tmp_path / "pack" / "charge-pack-audit.json").read_text())
    assert saved["skipped"] == [asdict(skipped)]


def test_charge_pack_leaves_out_a_full_length_grid_that_does_not_start_at_zero(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    pack = importlib.import_module("build_ge2_charge_pack")
    source = tmp_path / "full"
    source.mkdir()
    omega = np.linspace(0.1, 1.2, pack.FULL_FREQUENCY_NODES)
    np.save(source / "shifted.npy", np.ones((2, len(omega))))
    bundle = dict(file="shifted.npy", key=[["a"], 4, list(range(len(omega)))], meta=dict(omega=omega.tolist()))
    (source / "pack.json").write_text(json.dumps(dict(bundles=[bundle])))

    with pytest.raises(ValueError, match="full"):
        pack.build_charge_pack(source, tmp_path / "pack")


def test_fluence_replay_and_resume(tmp_path, build):
    rho = np.array([0., 2., 20.])
    z = np.array([-20., 0., 20.])
    beta = np.array([.9, 1.])
    shape = (len(beta), 2, len(rho) - 1, len(z) - 1)
    tables = dict(wavelength_nm=[500.], mut=[.3], mus=[.2], mua=[.1],
                  phase_index=[1.5], s0w=[1.])
    template = tmp_path / "template.npz"
    PositiveFluenceAtlas(
        rho_edges_m=rho, z_edges_m=z, beta_nodes=beta, density=np.zeros(shape),
        sigma=np.zeros(shape), metadata=dict(g=.5, tables=tables, model_fingerprint="test"),
    ).save(template)
    output, replay = tmp_path / "first.npz", tmp_path / "replay.npz"
    command = ("build_positive_fluence.py", "--template", template, "--count", 128)
    build(*command, "--output", output)
    build(*command, "--output", replay)
    a, b = PositiveFluenceAtlas.load(output), PositiveFluenceAtlas.load(replay)
    assert np.all(a.density.sum(axis=(2, 3)) > 0.)
    np.testing.assert_allclose(a.angular_moments[..., 0], a.density)
    for name in ("density", "sigma", "angular_moments"):
        assert getattr(a, name).tobytes() == getattr(b, name).tobytes()
    saved = output.read_bytes()
    build(*command, "--output", output, "--resume")
    assert output.read_bytes() == saved


def test_glass_flash_publishes_matching_directional_table(tmp_path, optics):
    _, model_path, vertex = optics
    vertex = replace(vertex, angular_pairs=12, return_angle_nodes=64, return_path_nodes=256)
    settings_path = tmp_path / "shower-data.json"
    settings_path.write_text(json.dumps(dict(kernel_settings=dict(
        scattering_degree=4, receiver_vertex=asdict(vertex),
    ))))
    output = tmp_path / "flash"
    build_laser_table("--model", model_path, "--settings", settings_path,
                      "--output", output, "--wavelength", 450, "--frequencies", 1)

    manifest = json.loads((output / "cache-manifest.json").read_text())
    assert manifest["last_build"]["loaded"] == 1
    assert manifest["last_build"]["built"] == 0
    table = DirectionalCache.load(next(output.glob("directional-*.npz")))
    assert table.degree == 0
    assert table.settings.k_max_per_m == KernelConfig.k_max_per_m
    np.testing.assert_array_equal(table.grid.omega_per_ns, [0.])
    assert table.receiver_contract["radius_m"] == .25


def test_every_laser_table_declares_its_frequencies_and_those_of_the_readout(tmp_path, optics):
    """An isotropic flash reads its bins from a few frequencies crowded at zero, on 321 equal steps."""
    from lighthit.event import laser_config
    from lighthit.readout import READOUT_PER_NS, table_frequencies
    model, model_path, vertex = optics
    vertex = replace(vertex, angular_pairs=12, return_angle_nodes=64, return_path_nodes=256)
    settings_path = tmp_path / "shower-data.json"
    settings_path.write_text(json.dumps(dict(kernel_settings=dict(
        scattering_degree=4, receiver_vertex=asdict(vertex),
    ))))
    output = tmp_path / "flash"
    build_laser_table("--model", model_path, "--settings", settings_path,
                      "--output", output, "--wavelength", 450, "--frequencies", 3)
    config = laser_config(model.detector, cache_directory=output)
    np.testing.assert_array_equal(config.omega_per_ns, table_frequencies(3))
    np.testing.assert_array_equal(config.readout_omega_per_ns, READOUT_PER_NS)


def test_a_laser_table_declares_its_range_and_serves_a_subset(tmp_path, optics):
    from lighthit.event import laser_config, laser_kernel
    model, model_path, vertex = optics
    vertex = replace(vertex, angular_pairs=12, return_angle_nodes=64, return_path_nodes=256)
    settings_path = tmp_path / "shower-data.json"
    settings_path.write_text(json.dumps(dict(kernel_settings=dict(
        scattering_degree=4, receiver_vertex=asdict(vertex),
    ))))
    output = tmp_path / "flash"
    build_laser_table("--model", model_path, "--settings", settings_path,
                      "--output", output, "--wavelength", 450, "--frequencies", 1, "--max-radius", 25)

    whole = laser_config(model.detector, cache_directory=output)
    one = model.detector.subset(np.array([0]))
    assert whole.radial_range_m[1] == 25.
    assert laser_config(one, cache_directory=output).radial_range_m == whole.radial_range_m
    assert laser_config(one, cache_directory=output, radial_range_m=(3., 9.)).radial_range_m == (3., 9.)
    assert laser_kernel(model.medium, one, cache_directory=output).directional_cache_for(450.).degree == 0


def test_a_table_with_source_harmonics_serves_a_directed_flash(tmp_path, optics):
    """Frequencies omega ~ x^2, a uniform readout grid in the manifest, a response of a matte diffuser."""
    from lighthit import DirectedFlash, LambertianEmission
    from lighthit.event import DIRECTED_K_MAX_PER_M, laser_kernel
    model, model_path, vertex = optics
    vertex = replace(vertex, angular_pairs=20, return_angle_nodes=64, return_path_nodes=256, later_return=True)
    settings_path = tmp_path / "shower-data.json"
    settings_path.write_text(json.dumps(dict(kernel_settings=dict(
        scattering_degree=4, receiver_vertex=vertex.record(),
    ))))
    output = tmp_path / "laser"
    build_laser_table("--model", model_path, "--settings", settings_path, "--output", output,
                      "--wavelength", 450, "--source-degree", 4, "--frequencies", 3, "--max-radius", 25,
                      "--angular-extrapolation")

    kernel = laser_kernel(model.medium, model.detector, cache_directory=output)
    table = kernel.directional_cache_for(450.)
    assert table.degree == 4
    # the harmonics of the source need larger wavenumbers than an isotropic flash
    assert table.settings.k_max_per_m == DIRECTED_K_MAX_PER_M
    # the bundle was built without the extrapolation of the vertex, the option turns it on
    assert table.receiver_contract["numerics"]["angular_extrapolation"] is True
    omega_per_ns = table.grid.omega_per_ns
    np.testing.assert_allclose(omega_per_ns / omega_per_ns[-1], [0., .25, 1.])
    readout = kernel.config.readout_omega_per_ns
    assert len(readout) == 321 and readout[-1] == pytest.approx(omega_per_ns[-1])

    laser = DirectedFlash([0., 0., 4.], 1e6, 450., axis=[0., 0., -1.], emission=LambertianEmission())
    charge_pe = kernel.transport(laser).charge_components_pe
    # the two OMs mirror each other about the axis
    np.testing.assert_allclose(charge_pe[0], charge_pe[1], rtol=1e-9)
    assert np.all(charge_pe[:, :2] > 0)


def test_ge2_track_and_beta_publish_matched_rows(tmp_path, build, optics):
    model, model_path, vertex = optics
    cache, pack = tmp_path / "cache", tmp_path / "pack"
    config = KernelConfig(
        wavelength_nodes=2, omega_per_ns=np.linspace(0., 1.2, 65),
        scattering_degree=4, source_degree=4, k_max_per_m=2., k_panel_per_m=.2,
        k_order=4, radial_range_m=(3., 12.), radial_nodes=8, cache_directory=cache,
        receiver_vertex=vertex,
    )
    model.kernel(config).build().ge2_kernel_store().save(pack)
    output = tmp_path / "ge2"
    build("build_track_ge2_atlas.py", "--model", model_path, "--cache", cache, "--pack", pack,
          "--output", output, "--nodes", 10.7, 11.2, 11.6, "--order", 3,
          "--passes", 1, "--tolerance", 1, "--bright-charge-pe", 1)

    manifest = json.loads((output / "manifest.json").read_text())
    assert [row["impact_m"] for row in manifest["rows"]] == [10.7, 11.2, 11.6]
    assert len(manifest["validation"]) == 2
    for row in manifest["rows"]:
        assert (output / row["file"]).is_file()
        assert (output / row["charge_file"]).is_file()

    beta = tmp_path / 'beta'
    build("build_ge2_beta_charge.py", "--model", model_path, "--cache", cache, "--pack", pack,
          "--base", output, "--output", beta, "--check-radii", 11.1,
          "--check-betas", 1, "--check-cuts", 0, 1)
    assert (beta / 'beta-charge.npz').is_file()
    details = json.loads((beta / 'report.json').read_text())['details']
    assert len(details) == 12
    # The window of the pack ends at 12 m: at rho = 11.1 m the whole track
    # (cut 0) and |u| <= rho (cut 1) are both clipped to |u| <= sqrt(12^2 - rho^2).
    reference = {(row['beta'], row['cut'], row['look']): row['reference_pe'] for row in details}
    for (beta_, cut, look), charge in reference.items():
        if cut == 0:
            assert charge == reference[beta_, 1, look]


def test_q1_track_and_beta_publish_matched_rows(tmp_path, build, optics, first_entry):
    model, model_path, _ = optics
    output = tmp_path / 'q1'
    build('build_track_first_atlas.py', '--model', model_path, '--first-entry-tables', first_entry,
          '--output', output, '--radii', 3, 4.5, 5, '--cells', 16, '--time-step', 10, '--max-time-ns', 200)

    from lighthit.muon.track_first_atlas import TrackFirstAtlasStore
    atlas = TrackFirstAtlasStore(output)
    np.testing.assert_array_equal(atlas.radii_m, [3., 4.5, 5.])

    from lighthit.muon.optics_contract import primary_spectral_quadrature, track_first_optical_contract
    from build_track_first_atlas import optical_kernel

    kernel = optical_kernel(model_path, first_entry)
    rule = primary_spectral_quadrature(model.medium, model.detector, order=2)
    _, fingerprint = track_first_optical_contract(kernel)
    nodes = len(rule.wavelength_nm)
    rule_path = tmp_path / 'rule.npz'
    np.savez(rule_path, wavelength_nm=rule.wavelength_nm, weight_nm=rule.weight_nm,
             selected_indices=np.arange(nodes), modes=np.ones((1, nodes)), singular_values=[1.],
             metadata=json.dumps(dict(rank=1, reference_nodes=nodes, selected_nodes=nodes,
                                      optics_fingerprint=fingerprint)))
    beta = tmp_path / 'beta'
    build('build_first_beta_charge.py', '--model', model_path, '--first-entry-tables', first_entry,
          '--base', output, '--cubature', rule_path, '--output', beta,
          '--anchor', .9999, '--check-cuts', 0)
    with np.load(beta / 'first-beta-charge.npz') as data:
        domain = json.loads(str(data['metadata']))['synthetic_validation_domain']
    assert domain == dict(radii_m=[4.], betas=[1., .99999, .9999], cuts=[0])


def test_first_beta_validation_domain(tmp_path, monkeypatch):
    from types import SimpleNamespace
    monkeypatch.syspath_prepend(str(SCRIPTS))
    import build_first_beta_charge as beta
    monkeypatch.setattr(numba, 'get_num_threads', lambda: 1)
    argv = ['beta', '--model', 'model', '--first-entry-tables', 'tables', '--base', 'base',
            '--cubature', 'rule', '--output', str(tmp_path), '--anchor', '.9999']
    monkeypatch.setattr(sys, 'argv', argv)
    args = beta.parse_arguments()
    assert args.check_betas == [1., .99999, .9999]
    for speed in ('.9995', '1.1', 'nan'):
        monkeypatch.setattr(sys, 'argv', argv + ['--check-betas', speed])
        with pytest.raises(SystemExit):
            beta.parse_arguments()

    base = SimpleNamespace(radii_m=np.array([3., 5., 8., 12.]))
    monkeypatch.setattr(beta, 'parse_arguments', lambda: args)
    monkeypatch.setattr(beta, 'load_inputs', lambda args: SimpleNamespace(base=base, full=None))
    args.check_radii = [4., 30.]
    with pytest.raises(ValueError, match='check radii'):
        beta.main()
    args.check_radii = None
    base.radii_m = np.array([3., 5.])
    with pytest.raises(ValueError, match='3 increasing radii'):
        beta.main()
    base.radii_m = np.array([5., 6., 7.])
    with pytest.raises(ValueError, match='--check-radii'):
        beta.main()


@pytest.mark.parametrize('optics', [[1., -.2, .1], [1., -.2, .1, -.05]], indirect=True)
def test_surface_preview_publishes_stationary_moments(tmp_path, build, optics, first_entry):
    model, model_path, vertex = optics
    cache, pack = tmp_path / 'cache', tmp_path / 'pack'
    config = KernelConfig(
        wavelength_nodes=2, omega_per_ns=[0.], scattering_degree=4, source_degree=4,
        k_max_per_m=2., k_panel_per_m=.2, k_order=4, radial_range_m=(3., 12.),
        radial_nodes=8, cache_directory=cache, receiver_vertex=vertex,
    )
    kernel = model.kernel(config).build()
    kernel.ge2_kernel_store().save(pack)
    tables = {name: np.asarray(value).tolist() for name, value in spectral_tables(kernel).items()}
    shape = (2, 2, 2, 2)
    def build_from(g):
        template = tmp_path / f'proposal-{g:g}.npz'
        PositiveFluenceAtlas(
            rho_edges_m=np.array([0., 8., 18.]), z_edges_m=np.array([-2., 0., 2.]),
            beta_nodes=np.array([.999, 1.]),
            density=np.zeros(shape), sigma=np.zeros(shape), angular_moments=np.zeros(shape + (10,)),
            metadata=dict(g=g, tables=tables, units='', coefficient_contract='', model_fingerprint='example'),
        ).save(template)
        build('build_surface_preview.py', '--model', model_path, '--pack', pack, '--cache', cache,
              '--first-entry-tables', first_entry, '--template', template, '--output', output,
              '--phi-panel', 4, '--spatial-order', 1, '--positive-reference-samples', 256)

    output = tmp_path / 'preview'
    with pytest.raises(ValueError, match=r'optics differ from the kernel \(phase function\)'):
        build_from(model.medium.g / 2)
    build_from(model.medium.g)

    from build_positive_fluence import inputs_from_template
    path = output / 'surface-preview.npz'
    preview = PositiveFluenceAtlas.load(path)
    condition = preview.metadata['angular_design_condition']
    assert condition is None or np.isfinite(condition)
    assert inputs_from_template(path).optics.fingerprint == 'example'
    np.testing.assert_array_equal(preview.density, preview.angular_moments[..., 0])
    assert np.any(preview.density[:, 0] > 0.)
    assert np.any(preview.density[:, 1] > 0.)


SCRIPTS = Path(__file__).resolve().parents[1] / "tools/tables"


@pytest.mark.parametrize("script", sorted(path.stem for path in SCRIPTS.glob("*.py")))
def test_builder_docstring_examples_run(script, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    module = importlib.import_module(script)
    result = doctest.testmod(module)
    assert result.failed == 0


def test_builders_scale_charges_by_the_frank_tamm_prefactor_of_the_package(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    for script in ("build_track_ge2_atlas", "build_first_beta_charge", "build_ge2_beta_charge"):
        assert importlib.import_module(script).FRANK_TAMM_PREFACTOR_NM_PER_M == FRANK_TAMM_PREFACTOR_NM_PER_M


def test_export_names_the_time_atlases_as_the_build_does(monkeypatch, optics, tmp_path):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    export = importlib.import_module("export_receiver_bundle")
    bundle = importlib.import_module("build_receiver_bundle")
    _, model_path, _ = optics
    stages = bundle.preparation(model_path, tmp_path / "bundle", jobs=1)
    built = {product.name for stage in stages for product in stage.products}
    assert {export.time_atlas_name(1.), export.time_atlas_name(bundle.TIME_BETA_ANCHOR)} <= built


def test_builder_formulas_reach_their_limits(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    ge2 = importlib.import_module("build_track_ge2_atlas")
    ge2_beta = importlib.import_module("build_ge2_beta_charge")
    preview = importlib.import_module("build_surface_preview")
    bundle = importlib.import_module("build_receiver_bundle")

    # n_g = 1 and beta = 1: light and muon travel together, the front has no slope.
    assert ge2.front_slope_ns_per_m(1., 1. / C_VACUUM_M_PER_NS) == 0.
    # A dark piece is judged against the bright scale.
    dark = ge2.cut_errors(atlas_spectrum=np.array([1e-9 + 0j]), reference_spectrum=np.array([0j]),
                          atlas_bins=np.zeros(2), reference_bins=np.zeros(2), bright_charge_pe=1e-5)
    assert dark.charge_scaled_error == pytest.approx(1e-4) and dark.bins_scaled_l1 == 0.
    # The weights of the reference quadrature add up to the length of the piece.
    rule = ge2_beta.gauss_panels(-3., 4.)
    assert rule.weights_m.sum() == pytest.approx(7.) and rule.u_m.min() > -3. and rule.u_m.max() < 4.
    # A check radius at or beyond the window of the pack has no axial extent and is refused.
    with pytest.raises(ValueError, match="r_max"):
        ge2_beta.check_radii([5., 12.5], radius_max_m=12.)
    # A lowest speed at the Cherenkov threshold of the thinnest wavelength node is refused.
    with pytest.raises(ValueError, match="beta-min"):
        ge2_beta.check_beta_min(1. / 1.25, np.array([1.25, 1.3]))
    # At the Cherenkov threshold beta n = 1 a band gives no light.
    tables = dict(phase_index=np.array([1.25]), s0w=np.array([1.]), s2w=np.array([.64]))
    weights, cosines = preview.cherenkov_band_weights(.8, tables)
    assert weights.tolist() == [0.] and cosines.tolist() == [1.]
    # An acceptance above degree 3 has no exact representation by ten moments.
    with pytest.raises(ValueError, match="degree <= 3"):
        preview.acceptance_power_polynomial(np.ones(5))
    # The area average of a ring puts its single node at the root mean square radius.
    assert preview.radial_nodes(np.array([0., 2.]), np.array([0.])).tolist() == [np.sqrt(2.)]
    # The radial grid has no node on or inside the glass and ends at the requested radius.
    nodes = bundle._grids(.25, 500.)
    assert nodes[0] > .25 and nodes[-1] == 500. and np.all(np.diff(nodes) > 0)


def test_surface_preview_helpers_reach_their_limits(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    preview = importlib.import_module("build_surface_preview")
    # An acceptance of lower degree sees fewer moments (rank 1 for A = 1, 6 for a
    # quadratic); the pseudo-inverse reproduces the response of every direction.
    rng = np.random.default_rng(1)
    looks = rng.normal(size=(200, 3))
    looks /= np.linalg.norm(looks, axis=1)[:, None]
    for alpha in (np.array([4. * np.pi]), 4. * np.pi * np.array([1., .5 / 3., .1])):
        design = preview.ge2_orientation_design(alpha)
        moments = rng.normal(size=(10, 5))
        every = preview.orientation_design(looks, design.polynomial)
        np.testing.assert_allclose(every @ design.inverse @ design.design @ moments,
                                   every @ moments, atol=1e-12)
    # A cubic acceptance gives an invertible design, and D^-1 D = 1.
    cubic = preview.ge2_orientation_design(4. * np.pi * np.array([1., .5 / 3., .1, .05]))
    np.testing.assert_allclose(cubic.inverse @ cubic.design, np.eye(10), atol=1e-8)
    # The light of a band is S_0 (1 - 1 / (beta n)^2), the cone cosine is 1 / (beta n).
    n, speed = 1.35, .999
    tables = dict(phase_index=np.array([n]), s0w=np.array([2.]), s2w=np.array([2. / n**2]))
    light, cosines = preview.cherenkov_band_weights(speed, tables)
    assert light[0] == pytest.approx(2. * (1. - 1. / (speed * n)**2), rel=1e-14)
    assert cosines[0] == pytest.approx(1. / (speed * n), rel=1e-14)
    # z nodes: the nodes of each cell are its centre plus half its width times the rule nodes.
    rule = preview.cell_average_rule(2)
    z = preview.cell_z_nodes(np.array([0., 2., 6.]), rule)
    np.testing.assert_allclose(z, [1. + rule.nodes[0], 1. + rule.nodes[1], 4. + 2. * rule.nodes[0],
                                   4. + 2. * rule.nodes[1]])
    # A band that does not absorb has no convergent Neumann series.
    with pytest.raises(ValueError, match="absorbing"):
        preview.reference_proposal_of(dict(mus=np.array([1.]), mut=np.array([1.])))


def test_first_beta_charge_yield_slope_and_mode_reach_their_limits(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    beta = importlib.import_module("build_first_beta_charge")
    # Y' = S_2 / (S_0 - S_2) is Y' = 1 / (n^2 - 1) for one index n, and r(s) is the yield ratio of beta n.
    n, speed = 1.35, .999
    tables = dict(s0w=np.array([1.]), s2w=np.array([1. / n**2]))
    slope = beta.cherenkov_yield_slope(tables)
    assert slope == pytest.approx(1. / (n**2 - 1.))
    exact = (1. - 1. / (speed * n)**2) / (1. - 1. / n**2)
    assert beta.yield_ratio(beta.s_of_beta(speed), slope) == pytest.approx(exact, rel=1e-14)
    # The mode of a charge that is the yield alone is zero, and q_0 + s d reproduces q_a / r at the anchor.
    s_anchor = beta.s_of_beta(speed)
    ratio = beta.yield_ratio(s_anchor, slope)
    q_one, q_anchor = np.array([3., 5.]), np.array([2.5, 6.])
    mode = beta.charge_slope_in_s(q_one, q_anchor, s_anchor=s_anchor, yield_ratio_anchor=ratio)
    np.testing.assert_allclose(ratio * (q_one + s_anchor * mode), q_anchor, rtol=1e-14)
    # Prefixes: D_L(x_{k+1}) - D_L(x_k) = D_R(x_k) - D_R(x_{k+1}) = c_k, and D_L + D_R is the total.
    cells = np.array([[1., -2.], [3., .5], [-4., 7.]])
    prefixes = beta.prefix_sums(cells)
    np.testing.assert_array_equal(np.diff(prefixes.left, axis=0), cells)
    np.testing.assert_array_equal(-np.diff(prefixes.right, axis=0), cells)
    np.testing.assert_allclose(prefixes.left + prefixes.right, np.tile(cells.sum(axis=0), (4, 1)))
    # The narrow cut at the cone point does not enter the verdict; a bad regular cut does.
    narrow = [i for i, cut in enumerate(beta.VALIDATION_CUTS) if not cut.in_verdict]
    assert len(narrow) == 1
    bad_narrow = beta.ValidationRecord(4., 1., narrow[0], 0, 1., 2., 1., 1.)
    good = beta.ValidationRecord(4., 1., 0, 0, 1., 1., 0., 0.)
    assert beta.verdict([good, bad_narrow])
    assert not beta.verdict([good, beta.ValidationRecord(4., 1., 0, 1, 1., 2., 1., 1.)])
    # A reference of zero gives finite errors; a weak signal is judged against the floor.
    errors = beta.validation_errors(np.array([0.]), np.array([0.]))
    assert errors.relative[0] == 0. and errors.scaled[0] == 0.
    weak = beta.validation_errors(np.array([2e-20]), np.array([1e-20]))
    assert weak.scaled[0] == pytest.approx(1e-20 * FRANK_TAMM_PREFACTOR_NM_PER_M / beta.CHARGE_FLOOR_PE)
    # The speed of the base atlas and of the builder use one spectral order.
    assert beta.SPECTRAL_ORDER == importlib.import_module("build_track_first_atlas").NUMERICS.spectral_order


def test_ge2_atlas_judges_the_piece_behind_the_om_by_bins_but_refines_on_its_charge(monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    ge2 = importlib.import_module("build_track_ge2_atlas")
    # A good time-bin error behind the OM, a 50 % charge error.
    errors = ge2.CutErrors(charge_error_pe=.5, bins_l1_error_pe=5e-3, charge_scaled_error=.5,
                           bins_scaled_l1=5e-3, reference_bins_sum_pe=1.)
    verdict = ge2.cut_verdict(errors, is_backward=True, tolerance=.01, bright_charge_pe=1e-5,
                              backward_absolute_pe=1e-6)
    assert verdict.backward_passed and verdict.front_passed and not verdict.charge_passed
    detail = ge2.CutDetail(orientation=0, cut=ge2.BACKWARD_CUT, charge_pe=1., charge_error_pe=.5,
                           bins_l1_error_pe=5e-3, charge_scaled_error=.5, bins_scaled_l1=5e-3,
                           bins_l1_over_whole_track=0., passed=False)
    assert ge2.interval_check([detail], [verdict], impact_m=6., low_m=5., high_m=8.).refine


def test_ge2_atlas_settings_follow_the_command_line(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    ge2 = importlib.import_module("build_track_ge2_atlas")
    args = ge2._argument_parser().parse_args(
        ["--pack", "p", "--cache", "c", "--output", str(tmp_path), "--nodes", "5", "10", "--order", "8"])
    settings = ge2.AtlasBuildSettings.from_arguments(args)
    assert settings.nodes == (5., 10.) and settings.order == 8
    assert (settings.tolerance, settings.passes, settings.max_nodes) == (.01, 3, 65)


def test_ge2_beta_check_leaves_out_radii_that_failed_the_base_check(monkeypatch, tmp_path):
    """The muon route integrates directly there, so only the parabola of the cone is checked."""
    monkeypatch.syspath_prepend(str(SCRIPTS))
    beta_charge = importlib.import_module("build_ge2_beta_charge")
    from lighthit.muon.ge2_charge_beta_atlas import example_beta_atlas
    model = example_beta_atlas(tmp_path)
    flat = lambda u_m: np.ones((3, len(u_m), 1))
    evaluators = beta_charge.PointEvaluators(exact=flat, parabola=flat)
    query = dict(rho=5.5, beta=1.0, evaluators=evaluators, piece_m=(3.0, -2.0), beta_min=0.99)
    assert beta_charge.piece_charges(model, **query).q_atlas.shape == (3,)
    model._validated[:] = False
    charges = beta_charge.piece_charges(model, **query)
    assert charges.q_atlas is None
    records = beta_charge.validation_records(charges, rho=5.5, beta=1.0, cut=0)
    summary = beta_charge.summary_by_beta(records, betas=[1.0])
    assert summary[0].max_atlas_scaled_error is None and summary[0].max_cone_scaled_error == 0.0
    assert not beta_charge.validation_passed(summary, beta_min=0.99)
