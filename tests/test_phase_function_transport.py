"""Transport with other phase functions than Henyey-Greenstein: limits, linearity and independent quadratures."""
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import quad, simpson

import lighthit as lh
from lighthit.phase_functions import (FournierForand, HenyeyGreenstein, Mixture, Rayleigh, TabulatedPhaseFunction)
from lighthit.single import single_bins, single_scattering_rate, single_spectrum

PETZOLD = FournierForand(particle_index=1.10, size_slope=3.5835)
WATER = dict(absorption_per_m=0.02, scattering_per_m=0.022, group_index=1.37)


def medium(phase_function):
    return lh.Medium(**WATER, phase_function=phase_function)


def hidden_hg(g):
    """HG given as a mixture of one component: the same function on the way of the tables."""
    return Mixture([HenyeyGreenstein(g)], shares=[1.0])


# ---------------------------------------------------------------------------
# The medium
# ---------------------------------------------------------------------------

def test_g_and_the_hg_object_are_the_same_medium():
    by_number = lh.Medium(**WATER, g=0.9)
    by_object = medium(HenyeyGreenstein(0.9))
    assert by_number == by_object and by_object.g == 0.9
    assert replace(by_number, scattering_per_m=0.03).g == 0.9
    # the third positional argument stays g
    assert lh.Medium(0.02, 0.022, 0.9, 1.37) == by_number


def test_g_together_with_another_function_is_refused():
    with pytest.raises(ValueError, match="both given"):
        lh.Medium(**WATER, g=0.9, phase_function=Rayleigh())
    with pytest.raises(ValueError, match="give g"):
        lh.Medium(**WATER)
    with pytest.raises(ValueError, match="one band"):
        medium(Mixture([Rayleigh(), PETZOLD], shares=[[0.1, 0.2], [0.9, 0.8]]))


def test_the_record_of_hg_is_that_of_the_first_tables():
    """The keys of stored tables are hashes of these fields."""
    record = lh.Medium(**WATER, g=0.9).record()
    assert record == dict(absorption_per_m=0.02, scattering_per_m=0.022, g=0.9, group_index=1.37,
                          wavelength_nm=450.0, provenance="user-specified")
    other = medium(PETZOLD)
    assert "g" not in other.record() and lh.Medium.from_record(other.record()) == other


def test_a_spectral_medium_interpolates_the_shares():
    mix = Mixture([Rayleigh(), PETZOLD], shares=[[0.3, 0.1], [0.7, 0.9]])
    water = lh.SpectralMedium([400.0, 500.0], [0.02, 0.02], [0.022, 0.022], [1.34, 1.33], [1.38, 1.37],
                              phase_function=mix)
    band = water.band(425.0).phase_function
    assert band.shares == pytest.approx((0.25, 0.75))
    with pytest.raises(ValueError, match="wavelengths"):
        lh.SpectralMedium([400.0, 450.0, 500.0], [0.02] * 3, [0.022] * 3, [1.34] * 3, [1.38] * 3, phase_function=mix)


# ---------------------------------------------------------------------------
# Order 1 at a point receiver
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("cosine", [None, 0.5, -0.8])
def test_hg_through_the_tables_agrees_with_the_closed_formulas(cosine):
    direct = single_spectrum([0.0, 0.3], 20.0, cosine, lh.Medium(**WATER, g=0.9))[0]
    tabulated = single_spectrum([0.0, 0.3], 20.0, cosine, medium(hidden_hg(0.9)))[0]
    np.testing.assert_allclose(tabulated, direct, rtol=2e-8)


@pytest.mark.parametrize("backend", ["numpy", "numba"])
def test_order_one_of_a_beam_is_the_integral_over_the_scattering_point(backend):
    """The charge at 20 m, 60 degrees off the beam, for FF: int mu_s e^{-mu_t (a + b)} p / b^2 da."""
    if backend == "numba":
        pytest.importorskip("numba")
    r, cosine = 20.0, 0.5
    mu_t = WATER["absorption_per_m"] + WATER["scattering_per_m"]

    def light(a):
        b = np.sqrt(r * r - 2 * a * r * cosine + a * a)
        angle = np.arccos((r * cosine - a) / b)
        return WATER["scattering_per_m"] * np.exp(-mu_t * (a + b)) * float(PETZOLD.density(angle)) / b ** 2

    expected = quad(light, 0, 800.0, epsabs=0, epsrel=1e-10, limit=500, points=[r])[0]
    value = single_spectrum([0.0], r, cosine, medium(PETZOLD), backend=backend)[0][0].real
    assert value == pytest.approx(expected, rel=1e-7)


def test_order_one_of_a_flash_is_the_integral_over_the_spheroids():
    """The light of a flash up to 100 ns: 2 mu_s int e^{-mu_t S} Y <p> / (r S) dS on a grid in ln(S - r)."""
    r = 20.0
    water = medium(PETZOLD)
    q = np.linspace(np.log(1e-14), np.log(100.0 * water.speed_m_per_ns - r), 801)
    x, w = np.polynomial.legendre.leggauss(200)
    excess = np.exp(q)
    path = r + excess
    top = 0.5 * np.log1p(2 * r / excess)
    delta = excess * (path + r) / path ** 2
    # 1 - cos of the scattering angle at the spheroid coordinate y = top (1 + x)/2
    one_minus_cosine = np.clip(2 * delta[:, None] * np.cosh(top[:, None] * (1 + x) / 2) ** 2, 0, 2)
    mean = PETZOLD.density(2 * np.arcsin(np.sqrt(one_minus_cosine / 2))) @ (w / 2)
    light = (2 * water.scattering_per_m * np.exp(-water.extinction_per_m * path) * top * mean / (r * path) * excess)
    assert single_bins([0.0, 100.0], r, None, water)[0] == pytest.approx(simpson(light, x=q), rel=5e-6)


def test_order_one_is_linear_in_the_phase_function():
    shares = [0.3, 0.7]
    mix = Mixture([Rayleigh(), PETZOLD], shares=shares)
    time_ns = np.array([95.0, 110.0, 150.0])
    parts = [single_scattering_rate(time_ns, 20.0, 0.2, medium(c)) for c in mix.components]
    np.testing.assert_allclose(single_scattering_rate(time_ns, 20.0, 0.2, medium(mix)),
                               shares[0] * parts[0] + shares[1] * parts[1], rtol=1e-12)


# ---------------------------------------------------------------------------
# Orders two and more
# ---------------------------------------------------------------------------

def test_the_same_function_as_numbers_gives_the_same_green_function():
    settings = lh.SolverSettings.quick()
    direct = lh.PointGreenSolver(lh.Medium(**WATER, g=0.9), settings).solve([0.0, 0.2], [10.0, 0.0, 0.0])
    other = lh.PointGreenSolver(medium(hidden_hg(0.9)), settings).solve([0.0, 0.2], [10.0, 0.0, 0.0])
    np.testing.assert_allclose(other.components, direct.components, rtol=2e-8, atol=1e-18)


def test_the_diffusion_limit_depends_on_the_mean_cosine_only():
    """Far from the source the light decays with the same length for equal mu_s (1 - <cos>) when absorption is weak."""
    strong = dict(absorption_per_m=1e-4, group_index=1.37)
    reduced = 0.05
    fall = []
    for phase in (HenyeyGreenstein(0.0), Rayleigh(), PETZOLD):
        water = lh.Medium(**strong, scattering_per_m=reduced / (1 - phase.mean_cosine), phase_function=phase)
        settings = lh.SolverSettings(scattering_degree=48, k_max_per_m=2.0, k_panel_per_m=0.05)
        charge = [lh.PointGreenSolver(water, settings).solve([0.0], [r, 0.0, 0.0], direction=None).charge_per_m2[0]
                  for r in (150.0, 200.0)]
        fall.append(charge[1] / charge[0])
    kappa = np.sqrt(3 * 1e-4 * (1e-4 + reduced))
    expected = 150.0 / 200.0 * np.exp(-kappa * 50.0)
    np.testing.assert_allclose(fall, expected, rtol=3e-3)
