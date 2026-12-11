"""The source contract, and the reader that feeds it.

The stored showers are private inputs, so the tests that need a file run only
when one is pointed at through ``LIGHTHIT_G4_FILE``. Everything that can be
checked without one is checked always.
"""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from lighthit.g4_source import (LightElements, SourceContract,
                                             cherenkov_yield_per_m, load_event)

def make_elements(count=50, seed=3):
    rng = np.random.default_rng(seed)
    start = rng.normal(scale=1.0, size=(count, 3))
    direction = rng.normal(size=(count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    length = rng.uniform(0.01, 0.1, count)
    times = rng.uniform(0, 5, count)
    return LightElements(start, direction, length, rng.uniform(1, 10, count),
                         np.full(count, 1 / 1.35), times, times + 0.1,
                         np.arange(count), np.zeros(count, np.int64),
                         SourceContract(), {"synthetic": True})


def test_yield_is_zero_below_threshold_and_grows_with_the_band():
    assert cherenkov_yield_per_m(1 / 1.35 - 1e-6, 1.35, 400, 500) == 0.0
    narrow = cherenkov_yield_per_m(1.0, 1.35, 440.0, 460.0)
    wide = cherenkov_yield_per_m(1.0, 1.35, 400.0, 500.0)
    assert 0 < narrow < wide


def test_yield_matches_frank_tamm():
    beta, index = 0.95, 1.33
    value = cherenkov_yield_per_m(beta, index, 350.0, 600.0)
    expected = (2 * np.pi * 7.2973525693e-3 * (1 - 1 / (beta * index) ** 2)
                * (1 / 350e-9 - 1 / 600e-9))
    assert value == pytest.approx(expected, rel=1e-12)


def test_a_reversed_band_is_refused():
    with pytest.raises(ValueError):
        cherenkov_yield_per_m(1.0, 1.35, 500.0, 400.0)


def test_moving_an_event_is_rigid():
    elements = make_elements()
    matrix = Rotation.from_rotvec([0.2, 0.5, -0.3]).as_matrix()
    shift = np.array([4.0, -2.0, 7.0])
    moved = elements.moved(rotation=matrix, translation=shift, delay_ns=11.0)
    np.testing.assert_allclose(moved.start_m, elements.start_m @ matrix.T + shift, atol=1e-12)
    np.testing.assert_allclose(moved.length_m, elements.length_m)
    np.testing.assert_allclose(moved.photons, elements.photons)
    np.testing.assert_allclose(moved.start_ns, elements.start_ns + 11.0)
    np.testing.assert_allclose(np.linalg.norm(moved.direction, axis=1), 1.0, atol=1e-12)
    assert moved.extent_m == pytest.approx(elements.extent_m, rel=1e-12)


def test_an_improper_rotation_is_refused():
    with pytest.raises(ValueError):
        make_elements().moved(rotation=np.diag([1.0, 1.0, 2.0]))


def test_centroid_is_photon_weighted():
    elements = make_elements()
    weight = elements.photons / elements.photons.sum()
    expected = (weight[:, None] * elements.midpoints_m).sum(axis=0)
    np.testing.assert_allclose(elements.centroid_m, expected, atol=1e-12)


def test_reading_a_stored_event_keeps_the_provenance(stored_g4_file):
    elements = load_event(stored_g4_file, 5)
    summary = elements.summary()
    assert summary["elements"] > 0
    assert summary["photons"] > 0
    assert summary["contract"]["emission_line"].startswith("chord")
    assert summary["true_path_over_chord_median"] >= 1.0 - 1e-9
    assert elements.row_index.max() < summary["rows"]
    assert np.all(elements.cone_cosine > 0) and np.all(elements.cone_cosine <= 1)


def test_the_band_scales_the_photon_count_but_not_the_geometry(stored_g4_file):
    narrow = load_event(stored_g4_file, 5, SourceContract(wavelength_low_nm=440,
                                                          wavelength_high_nm=460))
    wide = load_event(stored_g4_file, 5, SourceContract(wavelength_low_nm=400,
                                                        wavelength_high_nm=500))
    assert len(narrow) == len(wide)
    np.testing.assert_allclose(narrow.start_m, wide.start_m)
    ratio = wide.photons.sum() / narrow.photons.sum()
    expected = ((1 / 400e-9 - 1 / 500e-9) / (1 / 440e-9 - 1 / 460e-9))
    assert ratio == pytest.approx(expected, rel=1e-9)


def _brute_step_light(b0, b1, t, n, samples=400001):
    """Midpoint sums of the radiating length and of 1/beta^2 along the step, gamma linear in path."""
    g = lambda b: 1.0 / np.sqrt((1 - b) * (1 + b))
    u = (np.arange(samples) + 0.5) / samples
    gamma = g(b0) + (g(b1) - g(b0)) * u
    beta2 = 1 - 1 / gamma ** 2
    radiates = beta2 * n * n > 1
    path = t * radiates.mean()
    inverse = np.where(radiates, 1 / beta2, 0.0).mean() * t
    return path, inverse / path if path > 0 else 1.0


def test_step_light_integrates_frank_tamm_along_the_step():
    from lighthit.g4_source import step_light
    n = 1.35
    cases = [(0.99999, 0.99998, 0.01), (0.95, 0.80, 0.002), (0.80, 0.60, 0.001),
             (0.73, 0.70, 0.001), (1.0, 1.0, 1.0)]
    b0, b1, t = (np.array(c) for c in zip(*cases))
    path, mean = step_light(b0, b1, t, n)
    for i, case in enumerate(cases):
        ref_path, ref_mean = _brute_step_light(*case, n) if case[0] < 1 else (case[2], 1.0)
        assert path[i] == pytest.approx(ref_path, rel=1e-5, abs=1e-12)
        assert mean[i] == pytest.approx(ref_mean, rel=1e-5)
    # a step whose start is below the threshold gives no light; one crossing it radiates part way
    assert path[3] == 0 and mean[3] == 1.0
    assert 0 < path[2] < t[2] and path[1] == t[1]


def test_rows_give_the_integrated_light_of_their_steps():
    from lighthit.constants import FINE_STRUCTURE
    from lighthit.g4_source import step_light
    from lighthit.sources import G4Shower
    rows = np.zeros(4, dtype=[("uid", "<i8"), ("x_m", "<f8"), ("y_m", "<f8"), ("z_m", "<f8"),
                              ("t_ns", "<f8"), ("beta", "<f8"), ("step_length_m", "<f8")])
    rows["uid"] = [1, 1, 1, 1]
    rows["z_m"] = [0.0, 0.002, 0.0035, 0.004]
    rows["t_ns"] = [0.0, 0.007, 0.012, 0.014]
    rows["beta"] = [0.95, 0.85, 0.73, 0.70]
    rows["step_length_m"] = [0.0, 0.0021, 0.0016, 0.0006]
    e = G4Shower.from_rows(rows, reference_phase_index=1.35).elements
    path, mean = step_light(rows["beta"][:-1], rows["beta"][1:], rows["step_length_m"][1:], 1.35)
    assert len(e) == 2                                   # the last step starts below the threshold
    common = 2 * np.pi * FINE_STRUCTURE * 1e9 * path[:2]
    np.testing.assert_allclose(e.coefficient0, common, rtol=1e-15)
    np.testing.assert_allclose(e.coefficient2, -common * mean[:2], rtol=1e-15)
    np.testing.assert_allclose(e.beta, 1 / np.sqrt(mean[:2]), rtol=1e-15)
    assert path[1] < rows["step_length_m"][2]            # the second step stops radiating part way
