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


def test_mean_resultant_is_mean_cosine_and_its_limits():
    for kappa in [0.2, 2.0, 30.0]:
        mean = quad(lambda x: x * np.exp(vmf.log_density(kappa, x)) * 2 * np.pi, -1, 1,
                    epsabs=0, epsrel=1e-13)[0]
        assert float(vmf.mean_resultant(kappa)) == pytest.approx(mean, rel=1e-11)
    # kappa -> 0: kappa / 3; kappa -> inf: 1 - 1/kappa; kappa = inf: 1
    assert float(vmf.mean_resultant(1e-3)) == pytest.approx(1e-3 / 3, rel=1e-6)
    assert float(vmf.mean_resultant(1e4)) == pytest.approx(1 - 1e-4, rel=1e-14)
    assert float(vmf.mean_resultant(np.inf)) == 1.0


def test_transverse_moment_is_half_of_sine_squared():
    for kappa in [0.5, 5.0, 80.0]:
        sine_squared = quad(lambda x: (1 - x * x) * np.exp(vmf.log_density(kappa, x)) * 2 * np.pi,
                            -1, 1, epsabs=0, epsrel=1e-13)[0]
        r, b = vmf.moments(kappa)
        assert float(b) == pytest.approx(sine_squared / 2, rel=1e-10)
    r, b = vmf.moments(np.inf)
    assert (float(r), float(b)) == (1.0, 0.0)


def test_kappa_of_spread_inverts_the_mean_cosine():
    kappa = vmf.kappa_of_spread(1 - vmf.mean_resultant(KAPPAS[1:]))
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
