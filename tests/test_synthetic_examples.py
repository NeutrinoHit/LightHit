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
