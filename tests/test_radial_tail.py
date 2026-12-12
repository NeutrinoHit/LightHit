"""Light beyond the radial window of the tables (lighthit.radial_tail): counts, estimate, screen."""
import warnings

import numpy as np
import pytest

import lighthit.radial_tail as radial_tail
from lighthit.ge2_kernel_store import example_ge2_kernel
from lighthit.radial_tail import (TAIL_MARGIN, detected_spectrum, radial_window_counts,
                                  screen_radial_tail, spectral_attenuation, two_field_photons)
from lighthit.shower_basis import ShowerBasis


@pytest.fixture(scope="module")
def kernel():
    return example_ge2_kernel()


def peak_acceptance(kernel):
    return float(np.max(np.abs(kernel.detector.angular_acceptance(np.linspace(-1, 1, 257)))))


def test_detected_spectrum_is_weight_efficiency_and_frank_tamm(kernel):
    spectrum = detected_spectrum(kernel)
    wavelength = kernel.wavelength.wavelength_nm
    expected = (kernel.wavelength.weight_nm * kernel.detector.spectral_weight(wavelength)
                / wavelength ** 2)
    np.testing.assert_array_equal(spectrum.wavelength_nm, wavelength)
    np.testing.assert_allclose(spectrum.weight, expected, rtol=1e-15)


def test_absorption_factor_is_the_spectral_mean(kernel):
    spectrum = detected_spectrum(kernel)
    absorption = kernel.medium.sample(spectrum.wavelength_nm)["absorption_per_m"]
    radius = np.array([1e-3, 1.0, 30.0, 300.0])
    expected = np.exp(-np.outer(radius, absorption)) @ spectrum.weight / spectrum.weight.sum()
    np.testing.assert_allclose(spectral_attenuation(kernel)(radius), expected, rtol=1e-5)


def test_window_counts_and_tail_of_single_points(kernel):
    receiver = kernel.detector.positions_m[0]
    low, high = 2.0, 20.0
    # below, on both edges, inside and beyond the window
    distances = np.array([1.0, low, 10.0, high, 25.0, 40.0])
    points = receiver + distances[:, None] * np.array([1.0, 0.0, 0.0])
    photons = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    mu = 0.02
    counts = radial_window_counts(kernel, points_m=points, photons=photons,
                                  receivers_m=receiver[None], radial_window_m=(low, high),
                                  attenuation=mu, efficiency=0.3)
    assert (counts.near[0], counts.used[0], counts.far[0]) == (1, 3, 2)
    far = distances > high
    # T = F S a_max eta sum N e^{-mu r} / (4 pi r^2)
    expected = (TAIL_MARGIN * kernel.detector.effective_area_m2[0] * peak_acceptance(kernel) * 0.3
                * np.sum(photons[far] * np.exp(-mu * distances[far])
                         / (4 * np.pi * distances[far] ** 2)))
    np.testing.assert_allclose(counts.tail_pe[0], expected, rtol=1e-14)
    as_function = radial_window_counts(kernel, points_m=points, photons=photons,
                                       receivers_m=receiver[None], radial_window_m=(low, high),
                                       attenuation=lambda r: np.exp(-mu * r), efficiency=0.3)
    np.testing.assert_array_equal(as_function.tail_pe, counts.tail_pe)


def test_blocks_of_oms_do_not_change_the_counts(monkeypatch):
    from types import SimpleNamespace
    rng = np.random.default_rng(1)
    points = rng.uniform(-30, 30, size=(40, 3))
    receivers = rng.uniform(-30, 30, size=(7, 3))
    kernel = SimpleNamespace(detector=SimpleNamespace(
        angular_acceptance=lambda cosine: 0.5 + 0.5 * cosine, effective_area_m2=np.linspace(.04, .06, 7)))
    arguments = dict(points_m=points, photons=rng.uniform(1, 2, 40), receivers_m=receivers,
                     radial_window_m=(2.0, 20.0), attenuation=0.01, efficiency=1.0)
    whole = radial_window_counts(kernel, **arguments)
    monkeypatch.setattr(radial_tail, "PAIRS_PER_BLOCK", 80)
    blocked = radial_window_counts(kernel, **arguments)
    for name in ("used", "far", "near", "tail_pe"):
        np.testing.assert_array_equal(getattr(blocked, name), getattr(whole, name))


def test_two_field_photons_take_the_largest_channel(kernel):
    from types import SimpleNamespace
    channels0 = np.zeros((2, 3, 1), complex)
    channels2 = np.zeros((2, 3, 1), complex)
    channels0[0, 1, 0] = -2.0
    channels0[1, 0, 0] = 1.0 + 1.0j
    channels2[1, 2, 0] = 0.5
    wavelength = kernel.wavelength.wavelength_nm
    weight = kernel.wavelength.weight_nm
    phase = kernel.medium.sample(wavelength)["phase_index"]
    photons = two_field_photons(kernel, SimpleNamespace(channels=channels0),
                                SimpleNamespace(channels=channels2))
    first = np.sum(weight / wavelength ** 2)
    second = np.sum(weight / (wavelength ** 2 * phase ** 2))
    np.testing.assert_allclose(photons, np.sqrt(4 * np.pi) * np.array(
        [2.0 * first, np.sqrt(2.0) * first + 0.5 * second]), rtol=1e-14)


def test_screen_warns_refuses_or_stays_silent():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = screen_radial_tail([1e-5, 0.0], ShowerBasis(), 300.0)
    assert quiet["oms_above_tolerance"] == [] and quiet["max_estimate_pe"] == 1e-5
    with pytest.warns(RuntimeWarning, match="estimated light beyond 30 m"):
        loud = screen_radial_tail([1e-3, 0.0, 2e-3], ShowerBasis(), 30.0)
    assert loud["oms_above_tolerance"] == [0, 2] and loud["estimate_pe"] == [1e-3, 2e-3]
    with pytest.raises(ValueError, match="estimated light beyond"):
        screen_radial_tail([1e-3], ShowerBasis(radial_tail_policy="raise"), 30.0)
    # at the tolerance itself nothing is reported
    assert screen_radial_tail([1e-4], ShowerBasis(), 30.0)["oms_above_tolerance"] == []
