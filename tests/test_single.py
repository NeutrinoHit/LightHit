import numpy as np
import pytest
from dataclasses import replace
from scipy.integrate import quad
from lighthit import Medium, synthetic_medium
from lighthit.single import (single_scattering_rate, single_spectrum, single_bins,
                             single_quadrature_backend, hg_phase)


def test_hg_normalization():
    for g in [-0.7, 0, 0.7, 0.9]:
        value = 2*np.pi*quad(lambda mu: hg_phase(mu, g), -1, 1, epsabs=1e-11)[0]
        assert abs(value-1) < 1e-10


def test_isotropic_first_analytic_time():
    m = replace(synthetic_medium(), g=0.0)
    r = 20.0
    t = r/m.speed_m_per_ns + np.geomspace(.01, 500, 35)
    path = t*m.speed_m_per_ns
    exact = m.scattering_per_m*np.exp(-m.extinction_per_m*path)/(4*np.pi*r*t)*np.log((path+r)/(path-r))
    np.testing.assert_allclose(single_scattering_rate(t, radius_m=r, cosine=None, medium=m), exact, rtol=1e-12)


@pytest.mark.parametrize("mu", [-1.0, -0.3, 0.5, 0.9])
def test_directed_charge_against_independent_first_flight_integral(mu):
    m = synthetic_medium(); r = 20.0
    def flight(a):
        b = np.sqrt(r*r+a*a-2*r*mu*a)
        c = (r*mu-a)/b
        return m.scattering_per_m*hg_phase(c,m.g)*np.exp(-m.extinction_per_m*(a+b))/(b*b)
    reference = quad(flight,0,np.inf,epsabs=1e-14,epsrel=1e-10)[0]
    result, _ = single_spectrum(np.array([0.0]), radius_m=r, cosine=mu, medium=m)
    np.testing.assert_allclose(result[0], reference, rtol=1e-9, atol=1e-14)


def test_single_raw_bins_are_causal_and_integrate_charge():
    m=synthetic_medium(); r=20.; front=r/m.speed_m_per_ns
    edges=np.r_[0,front-1,front,front+1,front+20,front+200,front+2000]
    bins=single_bins(edges, radius_m=r, cosine=0.5, medium=m)
    assert bins[0] == bins[1] == 0
    assert np.all(bins>=0)
    spectrum,_=single_spectrum([0.0], radius_m=r, cosine=0.5, medium=m)
    np.testing.assert_allclose(bins.sum(),spectrum[0].real,rtol=1e-8)


def test_zero_scattering():
    m=replace(synthetic_medium(),scattering_per_m=0)
    assert single_scattering_rate(100, radius_m=20, cosine=0.5, medium=m)==0
    np.testing.assert_array_equal(single_spectrum([0, .1], radius_m=20, cosine=0.5, medium=m)[0],0)


def test_isotropic_spectrum_is_finite_at_the_integrable_front():
    m = synthetic_medium()
    spectrum, error = single_spectrum(np.linspace(0.0, 0.4, 9), radius_m=20.0, cosine=None,
                                      medium=m)
    assert np.isfinite(spectrum).all()
    assert np.isfinite(error)
    assert spectrum[0].real > 0


@pytest.mark.parametrize("function,args", [
    (single_spectrum, ([0.0], 20.0, None, synthetic_medium())),
    (single_bins, ([0.0, 100.0], 20.0, None, synthetic_medium())),
])
def test_single_backend_name_is_validated(function, args):
    with pytest.raises(ValueError, match="single_backend"):
        function(*args, backend="typo")


def test_auto_backend_resolves_to_an_available_implementation():
    assert single_quadrature_backend() in ("numpy", "numba")


@pytest.mark.parametrize("excess_m", [1e-3, 0.5, 5.0, 60.0])
def test_isotropic_rate_is_the_mean_of_the_directed_rate_over_directions(excess_m):
    """An isotropic flash is the mean of directed photons: rate = 1/2 int rate(c) dc,
    an independent check of the spheroid formula and of its 48-point rule."""
    m = synthetic_medium(); r = 20.0
    t = (r + excess_m) / m.speed_m_per_ns
    def directed(c):
        return single_scattering_rate(np.array([t]), radius_m=r, cosine=c, medium=m)[0]
    mean = 0.5 * quad(directed, -1, 1 - 1e-15, epsabs=0, epsrel=1e-12, limit=500,
                      points=[0.9, 0.99, 0.999])[0]
    np.testing.assert_allclose(single_scattering_rate(np.array([t]), radius_m=r, cosine=None, medium=m)[0], mean,
                               rtol=1e-9)


def test_spheroid_rule_is_converged():
    from lighthit.single import path_rate_numpy, spheroid_rule
    r = 20.0
    path = r + np.geomspace(1e-6, 500.0, 200)
    for g, bound in ((0.5, 1e-13), (0.9, 1e-13), (0.95, 1e-13), (0.99, 1e-12)):
        rates = []
        for order in (48, 200):
            nodes, weights = spheroid_rule(order)
            rates.append(path_rate_numpy(path, radius_m=r, cosine=np.nan, speed_m_per_ns=0.2,
                                         scattering_per_m=0.02, extinction_per_m=0.09, g=g,
                                         nodes=nodes, weights=weights))
        assert np.max(np.abs(rates[0] / rates[1] - 1)) < bound


@pytest.mark.parametrize("cosine", [None, 0.5])
def test_smeared_bins_add_up_to_the_charge(cosine):
    m = synthetic_medium(); r = 20.0
    front = r / m.speed_m_per_ns
    edges = np.r_[front - 30.0, np.linspace(front - 5.0, front + 2000.0, 41)]
    bins = single_bins(edges, radius_m=r, cosine=cosine, medium=m, sigma_ns=3.0)
    charge = single_spectrum([0.0], radius_m=r, cosine=cosine, medium=m).spectrum[0].real
    np.testing.assert_allclose(bins.sum(), charge, rtol=1e-8)


def test_first_order_is_linear_in_mu_s_at_fixed_extinction():
    a = Medium(absorption_per_m=0.06, scattering_per_m=0.03, g=0.9, group_index=1.36)
    b = replace(a, absorption_per_m=0.075, scattering_per_m=0.015)
    t = 20.0 / a.speed_m_per_ns + np.array([0.1, 10.0, 100.0])
    for cosine in (None, 0.3):
        np.testing.assert_allclose(single_scattering_rate(t, radius_m=20.0, cosine=cosine, medium=a),
                                   2 * single_scattering_rate(t, radius_m=20.0, cosine=cosine, medium=b), rtol=1e-14)


def test_single_bins_keeps_the_square_of_its_absolute_tolerance():
    """epsabs of single_bins is scaled by e^{-mu_t r}/(4 pi r**2) with r**2, as before.

    The bins are compared bit for bit with the same quadrature run with the old
    tolerance, at a radius where r * r and r**2 differ in the last bit. Which
    radii do depends on pow() of the C library, so the first one is searched for.
    """
    from lighthit.single import (BIN_SUBINTERVALS, BINS_ABSOLUTE, BINS_RELATIVE, TINY,
                                 path_rate_numpy, spheroid_rule)
    medium = synthetic_medium()
    radii_m = np.random.default_rng(1).uniform(20, 40, 20000).round(6).tolist()
    radius_m = next((r for r in radii_m if r * r != r**2), None)
    if radius_m is None:
        pytest.skip("r * r equals r**2 at every radius with this C library")
    cosine = 0.5
    speed = medium.speed_m_per_ns
    front = radius_m / speed
    edges_ns = np.array([front, front + 5.0, front + 50.0])
    nodes, weights = spheroid_rule()
    old_scale = np.exp(-medium.extinction_per_m * radius_m) / (4 * np.pi * radius_m**2)
    epsabs = max(old_scale * BINS_ABSOLUTE, TINY)

    def rate(t):
        return path_rate_numpy(speed * t, radius_m, cosine, speed, medium.scattering_per_m,
                               medium.extinction_per_m, medium.g, nodes, weights)

    expected = [quad(rate, lo, hi, epsabs=epsabs, epsrel=BINS_RELATIVE,
                     limit=BIN_SUBINTERVALS)[0] for lo, hi in zip(edges_ns[:-1], edges_ns[1:])]
    bins = single_bins(edges_ns, radius_m=radius_m, cosine=cosine, medium=medium,
                       backend="numpy")
    assert np.array_equal(bins, expected)
