"""The von Mises-Fisher functions against their analytic values and limits."""
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_legendre, ive

from lighthit import vmf

KAPPAS = np.array([1e-3, 0.1, 1.0, 7.5, 40.0, 300.0, 1e4])


def bessel_ratio(kappa, degree):
    """A_l = I_{l+1/2}(kappa) / I_{1/2}(kappa) from scipy (scaled Bessel functions)."""
    ell = np.arange(degree + 1)[:, None]
    return ive(ell + 0.5, kappa[None, :]) / ive(0.5, kappa[None, :])


@pytest.mark.parametrize("kappa", [1e-3, 0.5, 3.0, 50.0, 2000.0])
def test_density_is_normalised(kappa):
    # 2 pi int_{-1}^{1} f(x) dx = 1
    total = 2 * np.pi * quad(lambda x: np.exp(vmf.log_density(kappa, x)), -1, 1,
                             points=[1 - 10 / kappa] if kappa > 10 else None,
                             epsabs=0, epsrel=1e-12, limit=200)[0]
    assert total == pytest.approx(1.0, rel=1e-10)


def test_density_limits():
    cosine = np.linspace(-1, 1, 7)
    # kappa -> 0: isotropic 1/(4 pi)
    np.testing.assert_allclose(np.exp(vmf.log_density(1e-6, cosine)), 1 / (4 * np.pi), rtol=3e-6)
    # kappa -> inf: Gaussian of variance 1/kappa per transverse axis near the mean
    kappa, alpha = 1e5, np.array([0.0, 1e-3, 3e-3])
    gauss = kappa / (2 * np.pi) * np.exp(-kappa * alpha ** 2 / 2)
    np.testing.assert_allclose(np.exp(vmf.log_density(kappa, np.cos(alpha))), gauss, rtol=1e-5)


def test_mean_cosine_is_mean_cosine_and_its_limits():
    for kappa in [0.2, 2.0, 30.0]:
        mean = quad(lambda x: x * np.exp(vmf.log_density(kappa, x)) * 2 * np.pi, -1, 1,
                    epsabs=0, epsrel=1e-13)[0]
        assert float(vmf.mean_cosine(kappa)) == pytest.approx(mean, rel=1e-11)
    # kappa -> 0: kappa / 3; kappa -> inf: 1 - 1/kappa; kappa = inf: 1
    assert float(vmf.mean_cosine(1e-3)) == pytest.approx(1e-3 / 3, rel=1e-6)
    assert float(vmf.mean_cosine(1e4)) == pytest.approx(1 - 1e-4, rel=1e-14)
    assert float(vmf.mean_cosine(np.inf)) == 1.0


def test_transverse_moment_is_half_of_sine_squared():
    for kappa in [0.5, 5.0, 80.0]:
        sine_squared = quad(lambda x: (1 - x * x) * np.exp(vmf.log_density(kappa, x)) * 2 * np.pi,
                            -1, 1, epsabs=0, epsrel=1e-13)[0]
        assert float(vmf.moments(kappa).transverse_second_moment) == pytest.approx(sine_squared / 2, rel=1e-10)


def test_kappa_of_spread_inverts_the_mean_cosine():
    kappa = vmf.kappa_of_spread(1 - vmf.mean_cosine(KAPPAS[1:]))
    np.testing.assert_allclose(kappa, KAPPAS[1:], rtol=1e-10)
    assert np.isinf(vmf.kappa_of_spread(0.0))


@pytest.mark.parametrize("degree, tolerance", [(20, 1e-14), (40, 1e-12)])
def test_legendre_against_bessel_ratios(degree, tolerance):
    np.testing.assert_allclose(vmf.legendre(KAPPAS, degree), bessel_ratio(KAPPAS, degree),
                               rtol=0, atol=tolerance)


def test_legendre_is_the_mean_of_legendre_polynomials():
    kappa, degree = 4.0, 6
    means = [quad(lambda x: eval_legendre(ell, x) * np.exp(vmf.log_density(kappa, x)) * 2 * np.pi,
                  -1, 1, epsabs=1e-15, epsrel=1e-13)[0] for ell in range(degree + 1)]
    np.testing.assert_allclose(vmf.legendre(kappa, degree), means, rtol=1e-10, atol=1e-14)


def test_legendre_limits():
    # kappa = inf: a sharp direction, A_l = 1; small kappa: A_l ~ kappa^l / (2l + 1)!!
    np.testing.assert_array_equal(vmf.legendre(np.array([np.inf]), 5), np.ones((6, 1)))
    small = vmf.legendre(np.array([1e-3]), 3)[:, 0]
    np.testing.assert_allclose(small, [1, 1e-3 / 3, 1e-6 / 15, 1e-9 / 105], rtol=1e-5)


def test_sampled_cosines_follow_the_distribution():
    kappa = 3.0
    rng = np.random.default_rng(1)
    cosine = vmf.sample_cosine(kappa, rng.random(200_000))
    assert cosine.min() >= -1 and cosine.max() <= 1
    # mean and second Legendre moment within five standard errors
    for ell in (1, 2):
        values = eval_legendre(ell, cosine)
        expected = float(vmf.legendre(kappa, ell)[ell])
        assert abs(values.mean() - expected) < 5 * values.std() / np.sqrt(len(values))
    # u is the cumulative distribution of the angle: P(alpha <= arccos x) = u
    u = np.array([0.0, 0.25, 0.5, 0.99])
    x = vmf.sample_cosine(kappa, u)
    cumulative = (1 - np.exp(kappa * (x - 1))) / (1 - np.exp(-2 * kappa))
    np.testing.assert_allclose(cumulative, u, atol=1e-14)


def test_ranges_of_kappa():
    # kappa = inf: the limits of a sharp direction; log_density needs a finite kappa
    sharp = vmf.moments(np.inf)
    assert (float(sharp.mean_cosine), float(sharp.transverse_second_moment)) == (1.0, 0.0)
    assert vmf.sample_cosine(np.inf, np.array([0.0, 0.5, 0.99])).tolist() == [1.0, 1.0, 1.0]
    with np.errstate(invalid="ignore"):
        assert np.isnan(vmf.log_density(np.inf, 0.5))


def test_kappa_of_spread_range_and_steps():
    # every spread up to 0.98 converges in at most 5 Newton steps; the mean
    # cosine is exact to 1e-15 up to the largest step spread 0.65, to 5e-15 above
    spread = np.linspace(0.0, 0.98, 2001)
    for s in spread[1:]:
        kappa = vmf.kappa_of_spread(s, max_iterations=5)
        assert abs(1 - float(vmf.mean_cosine(kappa)) - s) <= (1e-15 if s <= 0.65 else 5e-15)
    # an array of spreads converges together up to 0.9
    many = np.linspace(0.0, 0.9, 100_001)
    kappa = vmf.kappa_of_spread(many)
    assert np.max(np.abs(1 - vmf.mean_cosine(kappa[1:]) - many[1:])) <= 5e-15
    # above about 0.984 the round-off of h(kappa) exceeds rtol
    with pytest.raises(RuntimeError):
        vmf.kappa_of_spread(0.99)


def test_miller_start_is_converged(monkeypatch):
    kappa = np.geomspace(1e-3, 80.0, 400)
    for degree in (20, 40):
        default = vmf.legendre(kappa, degree)
        monkeypatch.setattr(vmf, "MILLER_START_FACTOR", 6)
        monkeypatch.setattr(vmf, "MILLER_START_OFFSET", 40)
        np.testing.assert_array_equal(vmf.legendre(kappa, degree), default)
        monkeypatch.undo()


def test_log_density_error_for_small_kappa():
    # exact f = kappa e^{kappa (x - 1)} / (2 pi (1 - e^{-2 kappa})), with expm1
    for x in (-1.0, 0.3, 1.0):
        for kappa in np.geomspace(1e-300, 1.0, 301):
            exact = kappa * np.exp(kappa * (x - 1)) / (2 * np.pi * -np.expm1(-2 * kappa))
            relative = abs(np.exp(vmf.log_density(kappa, x)) / exact - 1)
            assert relative <= 2 * np.finfo(float).eps


def test_log_density_tends_to_the_isotropic_value():
    # kappa -> 0: f -> 1/(4 pi) at every cosine, without loss of digits
    cosine = np.linspace(-1, 1, 5)
    for kappa in (1e-18, 1e-100, 1e-300):
        np.testing.assert_allclose(vmf.log_density(kappa, cosine), -np.log(4 * np.pi), rtol=2e-16, atol=0)
    # both forms agree at the switch 2 kappa = ln 2
    kappa = vmf.LOG1MEXP_SWITCH / 2
    large = np.log(kappa) - np.log(2 * np.pi) - kappa - np.log1p(-np.exp(-2 * kappa))
    assert float(vmf.log_density(kappa, 0.0)) == pytest.approx(large, rel=4e-16)


@pytest.mark.parametrize("spread", [-0.1, np.nan, 1.0, 2.0])
def test_kappa_of_spread_rejects_a_spread_outside_zero_one(spread):
    with pytest.raises(ValueError, match="must lie in"):
        vmf.kappa_of_spread(spread)
