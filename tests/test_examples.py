import json

import numpy as np
import pytest

import lighthit as lh
from lighthit.examples import flash, synthetic


def test_the_small_array_is_marked_synthetic_and_the_demo_takes_a_baikal_cluster(capsys):
    detector = synthetic.baikal_like_detector(clusters=2, strings=3, modules=4)
    assert len(detector) == 24
    assert detector.provenance.startswith("synthetic Baikal-like")
    assert set(lh.describe_geometry(detector).clusters) == {0, 1}
    flash.main(["geometry", "--clusters", "1"])
    report = json.loads(capsys.readouterr().out)
    assert report["array"]["modules"] == 288


def test_the_installed_example_source_is_a_laser_above_the_array():
    detector = synthetic.baikal_like_detector(strings=2, modules=3)
    sources = flash.example_sources(detector)
    assert set(sources) == {"laser"}
    assert isinstance(sources["laser"], lh.IsotropicFlash)
    centre = lh.describe_geometry(detector).centroid_m
    np.testing.assert_allclose(sources["laser"].position_m - centre, [0., 0., 30.])


def test_acceptance_limits_are_head_on_transverse_and_rear():
    np.testing.assert_allclose(synthetic.angular_acceptance([1.0, 0.0, -1.0]), [1.0, 0.45, 0.10])


def test_efficiency_has_its_peak_and_falls_by_exp_minus_half_at_one_sigma():
    peak = synthetic.spectral_efficiency(synthetic.PEAK_WAVELENGTH_NM)
    one_sigma = synthetic.spectral_efficiency(synthetic.PEAK_WAVELENGTH_NM + synthetic.EFFICIENCY_SIGMA_NM)
    assert peak == synthetic.PEAK_EFFICIENCY
    np.testing.assert_allclose(one_sigma / peak, np.exp(-0.5), rtol=1e-14)


def test_module_positions_are_cluster_string_and_height_offsets():
    detector = synthetic.baikal_like_detector(clusters=2, strings=4, modules=3,
                                              cluster_pitch_m=100., string_radius_m=10.,
                                              vertical_spacing_m=5.)
    positions = detector.positions_m.reshape(2, 4, 3, 3)
    np.testing.assert_allclose(positions[1, 0, 1], [110., 0., 0.])
    np.testing.assert_allclose(positions[0, 1, 2], [0., 10., 5.], atol=1e-12)
    np.testing.assert_allclose(positions[0, 2, 0], [-10., 0., -5.], atol=1e-12)


def test_the_flash_is_30_m_above_the_centre_with_1e10_photons():
    detector = synthetic.baikal_like_detector(strings=2, modules=3)
    source = flash.example_sources(detector)["laser"]
    assert flash.FLASH_HEIGHT_M == 30.0 and flash.FLASH_PHOTONS == 1e10
    np.testing.assert_allclose(source.position_m[2] - lh.describe_geometry(detector).centroid_m[2], 30.0)


def test_the_ready_model_is_the_synthetic_array_and_survives_a_file(tmp_path):
    geometry = dict(strings=3, modules=4, string_radius_m=60.0)
    array = synthetic.baikal_like_detector(**geometry)
    model = lh.load_model(synthetic.baikal_like_model(**geometry).save(tmp_path / "model.npz"))
    np.testing.assert_array_equal(model.detector.positions_m, array.positions_m)
    cosine, knots_nm = np.linspace(-1.0, 1.0, 9), model.medium.wavelength_nm
    np.testing.assert_allclose(model.detector.angular_acceptance(cosine),
                               array.angular_acceptance(cosine), rtol=1e-14)
    np.testing.assert_allclose(model.detector.spectral_efficiency(knots_nm),
                               array.spectral_efficiency(knots_nm), rtol=1e-14)


def test_the_default_detector_is_one_cluster_of_baikal_gvd(tmp_path):
    model = lh.baikal_model()
    detector = lh.Detector()
    np.testing.assert_array_equal(detector.model.detector.positions_m, model.detector.positions_m)
    np.testing.assert_array_equal(detector.model.medium.absorption_per_m, model.medium.absorption_per_m)
    stored = lh.load_model(model.save(tmp_path / "model.npz"))
    assert stored.dataset == "baikal-2021" and stored.medium.provenance == model.medium.provenance
    np.testing.assert_array_equal(stored.om_response.efficiency, model.om_response.efficiency)


def test_a_baikal_cluster_has_a_central_string_and_seven_around_it():
    positions = lh.baikal_model(clusters=2).detector.positions_m.reshape(2, 8, 36, 3)
    distance_m = np.linalg.norm(positions[:, :, 0, :2] - positions[:, :1, 0, :2], axis=-1)
    np.testing.assert_allclose(distance_m, [[0.] + [60.] * 7] * 2, atol=1e-12)
    np.testing.assert_allclose(np.diff(positions[..., 2], axis=2), 15.0)
    np.testing.assert_allclose(positions[1, 0, :, 0] - positions[0, 0, :, 0], 250.0)


def test_eight_clusters_stand_at_least_one_step_apart():
    centres_m = lh.baikal_model(clusters=8).detector.positions_m.reshape(8, 8, 36, 3)[:, 0, 0, :2]
    distance_m = np.linalg.norm(centres_m[:, None] - centres_m[None], axis=-1)
    nearest_m = np.where(np.eye(8, dtype=bool), np.inf, distance_m).min(axis=1)
    np.testing.assert_allclose(nearest_m, 250.0)


def test_the_stored_water_and_om_are_those_of_bgvd_model():
    water = pytest.importorskip("bgvd_model.BaikalWater").BaikalWater()
    om = pytest.importorskip("bgvd_model.OpticalModule")
    if len(water.wavelength) != 26:
        pytest.skip("another version of the water of bgvd-model")
    model = lh.baikal_model()
    np.testing.assert_array_equal(model.medium.wavelength_nm, water.wavelength)
    np.testing.assert_array_equal(model.medium.absorption_per_m, water.absorption_inv_length)
    np.testing.assert_array_equal(model.medium.scattering_per_m, water.scattering_inv_length)
    np.testing.assert_array_equal(model.medium.phase_index, water.phase_refraction_index)
    np.testing.assert_array_equal(model.medium.group_index, water.group_refraction_index)
    np.testing.assert_array_equal(model.om_response.angular_parameters, om.angular_parameters)
    np.testing.assert_array_equal(model.om_response.efficiency, om.eff_values)
    np.testing.assert_array_equal(model.om_response.transmission, om.transmission_values)
    assert model.detector.receiver_surface.radii(1)[0] == om.radius


def test_the_om_of_baikal_gvd_has_the_response_of_the_book():
    detector = lh.baikal_model().detector
    np.testing.assert_allclose(detector.angular_acceptance(np.array([1.0, 0.0, -1.0])), [0.999, 0.308, 0.014], atol=5e-4)
    np.testing.assert_allclose(detector.spectral_efficiency(np.array([350.0, 400.0, 500.0, 600.0])),
                               [0.0005, 0.203, 0.198, 0.045], atol=5e-4)
    wavelength_nm = np.linspace(350.0, 600.0, 2501)
    efficiency = detector.spectral_efficiency(wavelength_nm)
    np.testing.assert_allclose(wavelength_nm[efficiency.argmax()], 419.0, atol=0.5)
    np.testing.assert_allclose(efficiency.max(), 0.266, atol=5e-4)
