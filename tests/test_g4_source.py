"""The light of Geant4 steps (lighthit.g4_source): Frank-Tamm along a step, its spread, the band reader.

The stored showers are private inputs, so the tests that need a file run only
when one is pointed at through ``LIGHTHIT_G4_FILE``. Everything that can be
checked without one is checked always.
"""
import numpy as np
import pytest

from lighthit.constants import FRANK_TAMM_PREFACTOR_NM_PER_M
from lighthit.g4_source import (STEP_NODES, STEP_SPREAD, STEP_WEIGHTS, SourceContract,
                                cherenkov_yield_per_m, load_event, lorentz_factor,
                                radiating_fraction, step_light)
from lighthit.sources import G4Shower
from lighthit.vmf import moments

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
    n = 1.35
    cases = [(0.99999, 0.99998, 0.01), (0.95, 0.80, 0.002), (0.80, 0.60, 0.001),
             (0.73, 0.70, 0.001), (1.0, 1.0, 1.0)]
    b0, b1, t = (np.array(c) for c in zip(*cases))
    light = step_light(b0, b1, t, n)
    path, mean = light.path_m, light.mean_inverse_beta2
    for i, case in enumerate(cases):
        ref_path, ref_mean = _brute_step_light(*case, n) if case[0] < 1 else (case[2], 1.0)
        assert path[i] == pytest.approx(ref_path, rel=1e-5, abs=1e-12)
        assert mean[i] == pytest.approx(ref_mean, rel=1e-5)
    # a step whose start is below the threshold gives no light; one crossing it radiates part way
    assert path[3] == 0 and mean[3] == 1.0
    assert 0 < path[2] < t[2] and path[1] == t[1]


def test_rows_give_the_integrated_light_of_their_steps():
    rows = np.zeros(4, dtype=[("uid", "<i8"), ("x_m", "<f8"), ("y_m", "<f8"), ("z_m", "<f8"),
                              ("t_ns", "<f8"), ("beta", "<f8"), ("step_length_m", "<f8")])
    rows["uid"] = [1, 1, 1, 1]
    rows["z_m"] = [0.0, 0.002, 0.0035, 0.004]
    rows["t_ns"] = [0.0, 0.007, 0.012, 0.014]
    rows["beta"] = [0.95, 0.85, 0.73, 0.70]
    rows["step_length_m"] = [0.0, 0.0021, 0.0016, 0.0006]
    e = G4Shower.from_rows(rows, reference_phase_index=1.35).elements
    light = step_light(rows["beta"][:-1], rows["beta"][1:], rows["step_length_m"][1:], 1.35)
    path, mean = light.path_m, light.mean_inverse_beta2
    assert len(e) == 2                                   # the last step starts below the threshold
    common = FRANK_TAMM_PREFACTOR_NM_PER_M * path[:2]
    np.testing.assert_allclose(e.coefficient0, common, rtol=1e-15)
    np.testing.assert_allclose(e.coefficient2, -common * mean[:2], rtol=1e-15)
    np.testing.assert_allclose(e.beta, 1 / np.sqrt(mean[:2]), rtol=1e-15)
    assert path[1] < rows["step_length_m"][2]            # the second step stops radiating part way


def rows_of_one_particle(beta, step_length_m, z_m):
    """Track rows of one particle along z."""
    rows = np.zeros(len(beta), dtype=[("uid", "<i8"), ("x_m", "<f8"), ("y_m", "<f8"), ("z_m", "<f8"),
                                      ("t_ns", "<f8"), ("beta", "<f8"), ("step_length_m", "<f8")])
    rows["uid"] = 1
    rows["z_m"] = z_m
    rows["beta"] = beta
    rows["step_length_m"] = step_length_m
    return rows


def test_a_beta_one_step_gives_the_frank_tamm_closed_form():
    """beta = 1 along the step: dN/dlambda = K t (1 - 1/n^2) / lambda^2 at every n."""
    true_path_m = 0.37
    light = step_light(beta_before=np.array([1.0]), beta_after=np.array([1.0]),
                       true_path_m=np.array([true_path_m]), phase_index=1.35)
    assert light.path_m[0] == true_path_m and light.mean_inverse_beta2[0] == pytest.approx(1.0, abs=1e-15)
    steps = G4Shower.from_rows(rows_of_one_particle([1.0, 1.0], [0.0, true_path_m], [0.0, 0.3])).elements
    for wavelength_nm, n in ((350.0, 1.36), (480.0, 1.34), (610.0, 1.33)):
        closed = FRANK_TAMM_PREFACTOR_NM_PER_M * true_path_m * (1 - 1 / n ** 2) / wavelength_nm ** 2
        got = steps.photon_density_per_nm([wavelength_nm], [n])[0, 0]
        assert got == pytest.approx(closed, rel=1e-14)


def mean_inverse_beta2_closed_form(gamma0, gamma_end):
    """<1/beta^2> = 1 + [1/2 ln((gamma - 1)/(gamma + 1))] from gamma0 to gamma_end, over gamma_end - gamma0."""
    def primitive(gamma):
        return 0.5 * np.log((gamma - 1.0) / (gamma + 1.0))
    return 1.0 + (primitive(gamma_end) - primitive(gamma0)) / (gamma_end - gamma0)


def test_the_step_quadrature_against_the_closed_form():
    """The 16 nodes against the closed form, the bounds stated in the g4_source docstring.

    Steps from gamma0 that cross the threshold of n = 1.30-1.40 (gamma_end =
    gamma_threshold), and steps that end above it.
    """
    worst, worst_light = 0.0, 0.0
    for n in np.linspace(1.30, 1.40, 11):
        gamma_threshold = 1 / np.sqrt(1 - 1 / n ** 2)
        gamma0 = np.logspace(np.log10(gamma_threshold * 1.0001), 8, 4000)
        beta0 = np.sqrt(1 - 1 / gamma0 ** 2)
        light = step_light(beta_before=beta0, beta_after=np.full_like(beta0, 0.5),
                           true_path_m=np.ones_like(beta0), phase_index=n)
        closed = mean_inverse_beta2_closed_form(gamma0, gamma_threshold)
        error = light.mean_inverse_beta2 / closed - 1
        assert np.all(error <= 1e-12)                      # the nodes are never high
        assert np.all(np.abs(error[gamma0 <= 10]) < 2e-7)
        worst = min(worst, error.min())
        light_error = (1 - light.mean_inverse_beta2 / n ** 2) / (1 - closed / n ** 2) - 1
        worst_light = max(worst_light, light_error.max())
        for end_fraction in (0.5, 0.9):                   # steps that end above the threshold
            gamma_end = gamma_threshold + (gamma0 - gamma_threshold) * end_fraction
            g = gamma0[:, None] + (gamma_end - gamma0)[:, None] * STEP_NODES
            nodes = np.sum(STEP_WEIGHTS / (1 - 1 / g ** 2), axis=1)
            assert np.all(np.abs(nodes / mean_inverse_beta2_closed_form(gamma0, gamma_end) - 1) < 6.8e-4)
    assert -6.8e-4 < worst < -6.7e-4                     # at n = 1.40, gamma0 about 355
    assert 7.1e-4 < worst_light < 7.2e-4
    gamma_threshold = 1 / np.sqrt(1 - 1 / 1.35 ** 2)
    for gamma0, expected in ((30.0, -1.8e-5), (100.0, -2.7e-4), (1000.0, -4.6e-4)):
        light = step_light(beta_before=np.array([np.sqrt(1 - 1 / gamma0 ** 2)]),
                           beta_after=np.array([0.5]), true_path_m=np.array([1.0]), phase_index=1.35)
        error = light.mean_inverse_beta2[0] / mean_inverse_beta2_closed_form(gamma0, gamma_threshold) - 1
        assert error == pytest.approx(expected, rel=0.03)


def test_a_step_of_constant_beta_has_its_own_inverse_beta_squared():
    for beta in (0.75, 0.9, 0.999):
        light = step_light(beta_before=np.array([beta]), beta_after=np.array([beta]),
                           true_path_m=np.array([0.01]), phase_index=1.35)
        assert light.mean_inverse_beta2[0] == pytest.approx(1 / beta ** 2, rel=1e-14)
        assert light.beta[0] == pytest.approx(beta, rel=1e-14)


def test_no_light_below_the_threshold():
    n = 1.35
    below = 1 / n - 1e-6
    light = step_light(beta_before=np.array([below]), beta_after=np.array([below - 0.1]),
                       true_path_m=np.array([0.01]), phase_index=n)
    assert light.path_m[0] == 0 and light.mean_inverse_beta2[0] == 1.0
    rows = rows_of_one_particle([0.9, below, below - 0.05], [0.0, 0.002, 0.001], [0.0, 0.002, 0.003])
    steps = G4Shower.from_rows(rows, reference_phase_index=n).elements
    assert len(steps) == 1                           # the step that starts below radiates nothing
    assert cherenkov_yield_per_m(below, n, 400.0, 500.0) == 0.0


def test_the_radiating_fraction_is_where_gamma_reaches_the_threshold():
    n = 1.35
    gamma_threshold = 1 / np.sqrt(1 - 1 / n ** 2)
    gamma0, gamma1 = 3.0, 1.0
    fraction = radiating_fraction(np.array([gamma0]), np.array([gamma1]), gamma_threshold)[0]
    # gamma linear in the path: gamma0 + (gamma1 - gamma0) f = gamma_threshold
    assert gamma0 + (gamma1 - gamma0) * fraction == pytest.approx(gamma_threshold, rel=1e-15)
    assert lorentz_factor(np.array([0.6]))[0] == pytest.approx(1.25, rel=1e-15)


def test_the_radiating_fraction_of_rising_and_flat_steps():
    # gamma linear in the path: the share above the threshold, f = (max - th) / (max - min)
    gamma_threshold = 2.0
    before = np.array([3.0, 1.0, 1.5, 2.5, 2.0, 2.0, 2.0, 1.0, 3.0, 2.0, 2.5])
    after = np.array([1.0, 3.0, 2.5, 1.5, 2.0, 2.5, 1.0, 2.0, 2.0, 3.0, 2.5])
    expected = [0.5, 0.5, 0.5, 0.5, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    assert radiating_fraction(before, after, gamma_threshold).tolist() == expected
    # the fraction does not depend on the direction in which gamma runs
    rng = np.random.default_rng(5)
    gamma0, gamma1 = rng.uniform(1.0, 4.0, size=(2, 1000))
    np.testing.assert_array_equal(radiating_fraction(gamma0, gamma1, gamma_threshold),
                                  radiating_fraction(gamma1, gamma0, gamma_threshold))


def test_a_rising_step_has_the_light_of_the_same_step_run_backwards():
    n = 1.35
    beta0 = np.array([0.70, 0.73, 0.95])
    beta1 = np.array([0.80, 0.99, 0.97])
    path = np.array([0.002, 0.001, 0.003])
    rising = step_light(beta_before=beta0, beta_after=beta1, true_path_m=path, phase_index=n)
    slowing = step_light(beta_before=beta1, beta_after=beta0, true_path_m=path, phase_index=n)
    np.testing.assert_array_equal(rising.path_m, slowing.path_m)
    np.testing.assert_array_equal(rising.mean_inverse_beta2, slowing.mean_inverse_beta2)
    # the radiating part of the first step runs from the threshold up to gamma_1:
    # <1/beta^2> = 1 + [ln((g - 1)/(g + 1))/2] / (g_1 - g_th) between g_th and g_1
    g_th = 1 / np.sqrt(1 - 1 / n ** 2)
    g1 = lorentz_factor(beta1[:1])[0]
    closed = 1 + 0.5 * (np.log((g1 - 1) / (g1 + 1)) - np.log((g_th - 1) / (g_th + 1))) / (g1 - g_th)
    assert rising.mean_inverse_beta2[0] == pytest.approx(closed, rel=1e-12)


def test_the_spread_vanishes_for_a_straight_step_and_follows_its_formula():
    assert np.isinf(STEP_SPREAD.kappa(np.array([1.0, 1.2]))).all()
    u = np.array([1e-4, 0.0055, 0.02, 0.055, 0.3])
    rise = np.clip(np.log10(u / 0.0055), 0, 1)
    np.testing.assert_allclose(STEP_SPREAD(1 - u), (0.4 + 0.25 * rise) * u, rtol=1e-12)
    # the vMF of kappa has the mean resultant 1 - spread
    resultant, _ = moments(STEP_SPREAD.kappa(1 - u))
    np.testing.assert_allclose(1 - resultant, STEP_SPREAD(1 - u), rtol=1e-9)


def test_rows_with_a_short_chord_carry_the_spread_of_their_steps():
    rows = rows_of_one_particle([0.99, 0.98], [0.0, 0.004], [0.0, 0.0036])
    steps = G4Shower.from_rows(rows).elements
    assert steps.direction_kappa[0] == pytest.approx(STEP_SPREAD.kappa(np.array([0.9]))[0], rel=1e-12)
