"""Exercise the installed command entry points on synthetic inputs."""

import json

import numpy as np
import pytest

from lighthit import cli, compact, selftest
from lighthit.examples import pencil_validation, synthetic
from lighthit.providers import load_bgvd_water


@pytest.mark.parametrize(("main", "args"), [
    (cli.main, []),
    (compact.main, []),
    *((compact.main, [name]) for name in ("pack", "unpack", "verify", "compare")),
    (selftest.main, []),
    (pencil_validation.main, []),
    (synthetic.main, []),
    *((synthetic.main, [name]) for name in ("geometry", "cache", "run")),
])
def test_command_help(main, args, capsys):
    with pytest.raises(SystemExit) as error:
        main([*args, "--help"])
    assert error.value.code == 0
    assert "usage:" in capsys.readouterr().out


def test_point_green_writes_spectrum_and_readout(tmp_path):
    config = tmp_path / "point.toml"
    config.write_text('''[medium]
kind = "synthetic"
[source]
kind = "isotropic"
[frequency]
max_per_ns = 0.03
nodes = 2
[readout]
start_relative_front_ns = -2
stop_relative_front_ns = 2
''')
    output = tmp_path / "point"
    assert cli.main(["--config", str(config), "--output", str(output), "--preset", "quick"]) == 0
    report = json.loads((output / "report.json").read_text())
    assert np.asarray(report["charge_per_m2"]).min() > 0
    assert (output / "spectrum.npz").is_file()
    with np.load(output / "profiles.npz") as profiles:
        assert np.isfinite(profiles["readout_components"]).all()


def test_selftest_writes_cache_and_viewer(tmp_path):
    assert selftest.main(["--output", str(tmp_path), "--viewer"]) is None
    assert list((tmp_path / "cache").glob("directional-*.npz"))
    assert (tmp_path / "viewer.html").is_file()


def test_pencil_validation_saves_analytic_controls(tmp_path):
    assert pencil_validation.main(["--output", str(tmp_path), "--batches", "2",
                                   "--photons-per-batch", "32", "--no-plots"]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["no_scattering_maximum_absolute_error"] <= 1e-10


def test_demo_geometry_reports_detector_bounds(capsys):
    detector = synthetic.baikal_like_detector()
    assert synthetic.main(["geometry"]) is None
    bounds = json.loads(capsys.readouterr().out)["array"]
    assert bounds["modules"] == len(detector)
    np.testing.assert_array_equal(bounds["bounds_min_m"], detector.positions_m.min(axis=0))
    np.testing.assert_array_equal(bounds["bounds_max_m"], detector.positions_m.max(axis=0))


def test_missing_demo_cache_explains_how_to_build_it(tmp_path, capsys):
    cache = tmp_path / "with spaces"
    with pytest.raises(SystemExit) as error:
        synthetic.main(["run", "--cache", str(cache), "--output", str(tmp_path / "out")])
    assert error.value.code == 2
    assert "lighthit-demo cache --cache" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_water_provider_interpolates_explicit_checkout(tmp_path, monkeypatch):
    root = tmp_path / "bgvd_model"
    root.mkdir()
    (root / "__init__.py").write_text("")
    path = root / "BaikalWater.py"
    path.write_text('''class BaikalWater:
    wavelength = [400, 500]
    absorption_inv_length = [0.02, 0.04]
    scattering_inv_length = [0.02, 0.06]
    group_refraction_index = [1.3, 1.4]
''')
    explicit = load_bgvd_water(tmp_path)
    assert explicit == load_bgvd_water(root)
    monkeypatch.syspath_prepend(str(tmp_path))
    assert explicit == load_bgvd_water()
    np.testing.assert_allclose([explicit.absorption_per_m, explicit.scattering_per_m, explicit.group_index],
                               [0.03, 0.04, 1.35])
    assert len(explicit.provenance.rsplit(":", 1)[1]) == 64


def test_frequency_grid_step_and_period_exceed_the_default_window():
    omega = cli.FrequencyGrid().omega_per_ns()
    step = omega[1] - omega[0]
    assert step == pytest.approx(0.005)
    window = cli.ReadoutWindow()
    assert 2 * np.pi / step > window.stop_relative_front_ns - window.start_relative_front_ns


def test_default_observation_is_20_m_from_the_source_at_60_degrees():
    displacement = np.array(cli.DEFAULT_DISPLACEMENT_M)
    assert np.linalg.norm(displacement) == pytest.approx(20.0)
    assert displacement[2] / np.linalg.norm(displacement) == pytest.approx(np.cos(np.pi / 3))


def test_readout_window_edges_include_the_stop_edge():
    window = cli.ReadoutWindow(bin_width_ns=2.0, start_relative_front_ns=-4, stop_relative_front_ns=4)
    assert window.edges_ns(front_time_ns=10.0).tolist() == [6., 8., 10., 12., 14.]


def test_readout_window_refuses_a_nonpositive_bin_width():
    with pytest.raises(ValueError, match="bin_width_ns"):
        cli.ReadoutWindow(bin_width_ns=0.0)
