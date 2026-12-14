import json

import numpy as np

import lighthit as lh
from lighthit.examples import synthetic


def test_baikal_like_example_is_public_synthetic_geometry(capsys):
    detector = synthetic.baikal_like_detector(clusters=2, strings=3, modules=4)
    assert len(detector) == 24
    assert detector.provenance.startswith("synthetic Baikal-like")
    assert set(lh.describe_geometry(detector).clusters) == {0, 1}
    synthetic.main(["geometry", "--clusters", "1"])
    report = json.loads(capsys.readouterr().out)
    assert report["array"]["modules"] == 48


def test_the_installed_example_source_is_a_laser_above_the_array():
    detector = synthetic.baikal_like_detector(strings=2, modules=3)
    sources = synthetic.example_sources(detector)
    assert set(sources) == {"laser"}
    assert isinstance(sources["laser"], lh.IsotropicFlash)
    centre = lh.describe_geometry(detector).centroid_m
    np.testing.assert_allclose(sources["laser"].position_m - centre, [0., 0., 30.])


def test_acceptance_limits_are_head_on_transverse_and_rear():
    np.testing.assert_allclose(synthetic.angular_acceptance([1.0, 0.0, -1.0]), [1.0, 0.45, 0.10])


def test_efficiency_peaks_at_the_flash_and_falls_by_exp_minus_half_at_one_sigma():
    peak = synthetic.spectral_efficiency(synthetic.FLASH_WAVELENGTH_NM)
    one_sigma = synthetic.spectral_efficiency(synthetic.FLASH_WAVELENGTH_NM + synthetic.EFFICIENCY_SIGMA_NM)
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
    flash = synthetic.example_sources(detector)["laser"]
    assert synthetic.FLASH_HEIGHT_M == 30.0 and synthetic.FLASH_PHOTONS == 1e10
    np.testing.assert_allclose(flash.position_m[2] - lh.describe_geometry(detector).centroid_m[2], 30.0)
