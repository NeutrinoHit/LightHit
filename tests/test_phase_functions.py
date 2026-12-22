"""The phase functions against their formulas, limits and independent quadratures (``lighthit.phase_functions``)."""
import numpy as np
import pytest
from scipy.integrate import quad

from lighthit.phase_functions import (CORE_ANGLE_DEG, FournierForand, HenyeyGreenstein, Mixture, PhaseFunction,
                                      Rayleigh, TabulatedPhaseFunction, hg_phase, phase_function_from_record)

#: The parameters of Mobley, Sundman and Boss (2002) for the Petzold data.
PETZOLD = FournierForand(particle_index=1.10, size_slope=3.5835)
#: Two components with shares independent of the wavelength.
MIX = Mixture([Rayleigh(), PETZOLD], shares=[0.2, 0.8])
#: The FF function read off at the angles of a table.
TABLE_DEG = np.concatenate((np.geomspace(0.1, 10.0, 60), np.linspace(12.0, 180.0, 85)))
MEASURED = TabulatedPhaseFunction(TABLE_DEG, PETZOLD(np.cos(np.radians(TABLE_DEG))), below_first_angle="power")
ALL = [HenyeyGreenstein(0.9), HenyeyGreenstein(0.0), HenyeyGreenstein(-0.4), Rayleigh(), Rayleigh(0.0), PETZOLD,
       FournierForand(1.05, 3.26), MIX, MEASURED]
NAMES = ["hg", "isotropic", "backward", "water", "classical", "petzold", "soft", "mixture", "table"]
each = pytest.mark.parametrize("phase", ALL, ids=NAMES)


def integral(function, low_deg=0.0, high_deg=180.0):
    """``2 pi int f(chi) sin(chi) dchi`` by adaptive quadrature in ln(chi), without the code of the module."""
    low = max(np.radians(low_deg), 1e-9)
    points = np.log(np.radians([CORE_ANGLE_DEG, 0.1, 1.0, 10.0, 90.0]))
    total = 0.0
    edges = np.unique(np.concatenate(([np.log(low)], points[points > np.log(low)], [np.log(np.radians(high_deg))])))
    edges = edges[edges <= np.log(np.radians(high_deg))]
    for a, b in zip(edges[:-1], edges[1:]):
        total += quad(lambda q: float(function(np.exp(q))) * np.sin(np.exp(q)) * np.exp(q), a, b, limit=400,
                      epsabs=1e-12, epsrel=1e-10)[0]
    return 2 * np.pi * total


@each
def test_the_function_is_normalised(phase):
    assert integral(phase.density) == pytest.approx(1.0, abs=2e-8)


@each
def test_mean_cosine_and_backward_share_are_integrals(phase):
    mean = integral(lambda chi: phase.density(chi) * np.cos(chi))
    assert phase.mean_cosine == pytest.approx(mean, abs=2e-7)
    assert phase.backward_share == pytest.approx(integral(phase.density, 90.0), abs=2e-7)


@each
def test_the_legendre_coefficients_are_integrals(phase):
    coefficients = phase.legendre_coefficients(40)
    assert coefficients[0] == 1.0
    for ell in (1, 2, 7, 40):
        polynomial = np.polynomial.legendre.Legendre.basis(ell)
        expected = integral(lambda chi: phase.density(chi) * polynomial(np.cos(chi)))
        assert coefficients[ell] == pytest.approx(expected, abs=3e-7)


@each
def test_the_generic_code_agrees_with_the_formulas_of_a_class(phase):
    """Coefficients and shares of a class against the quadrature of the base class."""
    angles = np.radians([0.003, 0.05, 1.0, 20.0, 90.0, 150.0, 179.0])
    np.testing.assert_allclose(PhaseFunction.share_beyond(phase, angles), phase.share_beyond(angles), atol=1e-7)
    np.testing.assert_allclose(PhaseFunction.legendre_coefficients(phase, 60), phase.legendre_coefficients(60),
                               atol=1e-12)


@each
def test_angle_of_share_inverts_the_share(phase):
    share = np.linspace(0.0, 1.0, 501)
    np.testing.assert_allclose(phase.share_beyond(phase.angle_of_share(share)), share, atol=2e-7)


@each
def test_density_and_call_are_the_same_function(phase):
    angles = np.radians([0.0, 0.5, 10.0, 60.0, 120.0, 180.0])
    np.testing.assert_allclose(phase(np.cos(angles)), phase.density(angles), rtol=1e-9)


@each
def test_the_record_gives_the_same_object(phase):
    again = phase_function_from_record(phase.record())
    assert again == phase and hash(again) == hash(phase)


# ---------------------------------------------------------------------------
# HG and Rayleigh
# ---------------------------------------------------------------------------

def test_hg_is_the_old_formula_bit_for_bit():
    cosine = np.linspace(-1, 1, 1001)
    np.testing.assert_array_equal(HenyeyGreenstein(0.9)(cosine), hg_phase(cosine, 0.9))
    np.testing.assert_array_equal(HenyeyGreenstein(0.9).legendre_coefficients(96), 0.9 ** np.arange(97))


def test_rayleigh_ratio_of_total_to_side_scattering():
    """b/beta(90) = 16 pi (2 + d)/(6 + 6 d), and 16 pi/3 without depolarisation."""
    for ratio in (0.0, 0.039, 0.3):
        expected = 16 * np.pi * (2 + ratio) / (6 + 6 * ratio)
        assert 1 / float(Rayleigh(ratio)(0.0)) == pytest.approx(expected, rel=1e-14)


# ---------------------------------------------------------------------------
# Fournier-Forand
# ---------------------------------------------------------------------------

def test_fournier_forand_backward_share_of_the_paper():
    """Mobley et al. (2002): 0.0183 for the Petzold data; eq. 3 gives the diffraction part."""
    assert PETZOLD.backward_share == pytest.approx(0.0183, abs=5e-5)
    n, m = 1.10, 3.5835
    nu = (3 - m) / 2
    delta90 = 4 / (3 * (n - 1) ** 2) * np.sin(np.pi / 4) ** 2
    eq3 = 1 - (1 - delta90 ** (nu + 1) - 0.5 * (1 - delta90 ** nu)) / ((1 - delta90) * delta90 ** nu)
    assert PETZOLD.backward_share == pytest.approx(eq3, rel=1e-10)


def test_fournier_forand_is_smooth_where_its_denominator_vanishes():
    # delta = 1 at sin(chi/2) = sqrt(3)/2 (n - 1): 9.94 degrees for n = 1.10
    centre = 2 * np.arcsin(np.sqrt(3) / 2 * 0.10)
    angles = centre * (1 + np.linspace(-0.05, 0.05, 2001))
    value = np.log(PETZOLD.density(angles))
    # no jump between the series and the direct form: the second difference stays at its smooth size
    assert np.max(np.abs(np.diff(value, 2))) < 1e-8
    assert np.all(np.diff(value) < 0)


def test_the_core_is_continuous_and_keeps_its_share():
    edge = np.radians(CORE_ANGLE_DEG)
    below, above = PETZOLD.density(np.array([edge * (1 - 1e-9), edge]))
    assert below == pytest.approx(above, rel=1e-7)
    assert integral(PETZOLD.density, high_deg=CORE_ANGLE_DEG) == pytest.approx(
        float(PETZOLD.share_inside(edge)), rel=1e-5)


def test_from_backscatter_returns_the_share():
    for share in (0.002, 0.0183, 0.05):
        dust = FournierForand.from_backscatter(share)
        assert dust.backward_share == pytest.approx(share, rel=1e-10)
        assert dust.particle_index == pytest.approx(1.01 + 0.1542 * (dust.size_slope - 3), rel=1e-14)
    with pytest.raises(ValueError, match="backward_share"):
        FournierForand.from_backscatter(0.7)


# ---------------------------------------------------------------------------
# Table
# ---------------------------------------------------------------------------

def test_a_table_of_fournier_forand_reproduces_it():
    # inside the table by its interpolation, below 0.1 degrees by the power of its first two points
    inside = np.radians([0.15, 3.0, 45.0, 100.0, 170.0])
    np.testing.assert_allclose(MEASURED.density(inside), PETZOLD.density(inside), rtol=3e-3)
    below = np.radians([0.005, 0.03])
    np.testing.assert_allclose(MEASURED.density(below), PETZOLD.density(below), rtol=3e-2)
    np.testing.assert_allclose(MEASURED.legendre_coefficients(96), PETZOLD.legendre_coefficients(96), atol=1e-3)


def test_a_table_is_normalised_and_says_so():
    angles = np.linspace(0.0, 180.0, 181)
    values = 7.0 * Rayleigh(0.0)(np.cos(np.radians(angles)))
    with pytest.warns(UserWarning, match="integrate to 7"):
        table = TabulatedPhaseFunction(angles, values)
    assert table.integral_of_values == pytest.approx(7.0, rel=1e-4)
    np.testing.assert_allclose(table(np.linspace(-1, 1, 50)), Rayleigh(0.0)(np.linspace(-1, 1, 50)), rtol=3e-4)


def test_a_table_asks_what_happens_below_its_first_angle():
    with pytest.raises(ValueError, match="below_first_angle"):
        TabulatedPhaseFunction([1.0, 90.0, 180.0], [1.0, 1.0, 1.0])
    with pytest.raises(ValueError, match="diverges"):
        TabulatedPhaseFunction([1.0, 2.0, 180.0], [100.0, 1.0, 0.5], below_first_angle="power")
    with pytest.raises(ValueError, match="180"):
        TabulatedPhaseFunction([1.0, 90.0, 170.0], [1.0, 1.0, 1.0], below_first_angle="constant")


# ---------------------------------------------------------------------------
# Mixture
# ---------------------------------------------------------------------------

def test_a_mixture_is_the_sum():
    cosine = np.linspace(-1, 1, 21)
    np.testing.assert_allclose(MIX(cosine), 0.2 * Rayleigh()(cosine) + 0.8 * PETZOLD(cosine), rtol=1e-14)
    assert MIX.mean_cosine == pytest.approx(0.8 * PETZOLD.mean_cosine, rel=1e-14)


def test_shares_over_the_wavelength():
    grid = np.array([400.0, 500.0])
    mix = Mixture([Rayleigh(), PETZOLD], shares=[[0.2, 0.1], [0.8, 0.9]])
    assert mix.at_wavelength(450.0, grid).shares == pytest.approx((0.15, 0.85))
    with pytest.raises(ValueError, match="wavelength"):
        mix.mean_cosine
    with pytest.raises(ValueError, match="add to 1"):
        Mixture([Rayleigh(), PETZOLD], shares=[0.2, 0.7])


# ---------------------------------------------------------------------------
# The arrays of the compiled loops
# ---------------------------------------------------------------------------

@each
def test_the_compiled_lookups(phase):
    pytest.importorskip("numba")
    from lighthit._phase_function_numba import azimuth_integrals, phase_density, scattered_cosine
    table = phase.table()
    # the density at random angles, half of them near forward
    rng = np.random.default_rng(1)
    angles = np.concatenate((np.radians(10.0 ** rng.uniform(-1.9, 2.0, 200)), rng.uniform(0, np.pi, 200)))
    values = np.array([phase_density(2 * np.sin(angle / 2) ** 2, table) for angle in angles])
    tolerance = 3e-3 if phase is MEASURED else 1e-6
    np.testing.assert_allclose(values, phase.density(angles), rtol=tolerance)
    # the azimuth integrals against a plain trapezoid over a period, exact for a smooth periodic function
    phi = np.linspace(0, np.pi, 20001)
    step = np.full(len(phi), phi[1])
    step[[0, -1]] /= 2
    for z0, z1 in [(0.2, 0.3), (0.9, 0.05), (0.97, -0.02), (-0.8, 0.1), (0.0, 0.9)]:
        density = phase(z0 + z1 * np.cos(phi))
        expected = [np.sum(step * density * np.cos(phi) ** k) for k in range(4)]
        np.testing.assert_allclose(azimuth_integrals(z0, z1, table), expected, rtol=0,
                                   atol=(3e-4 if phase is MEASURED else 3e-6) * expected[0])
    # equal steps of the share reproduce the mean cosine
    share = (np.arange(20000) + 0.5) / 20000
    cosine = np.array([scattered_cosine(u, table) for u in share])
    assert cosine.mean() == pytest.approx(phase.mean_cosine, abs=2e-5)


@each
def test_the_bounds_hold_between_the_nodes(phase):
    from lighthit.phase_functions import BOUND_MARGIN, _angle_of_x, _bound_nodes, _node_density
    x, nodes = _bound_nodes(phase), _node_density(phase)
    larger, smaller = np.maximum(nodes[:-1], nodes[1:]), np.minimum(nodes[:-1], nodes[1:])
    for fraction in np.linspace(0.05, 0.95, 19):
        between = phase.density(_angle_of_x(x[:-1] + fraction * np.diff(x)))
        assert np.all(between <= larger * (1 + 1e-9))
        assert np.all(between >= smaller * (1 - 5e-6))
    # the bounds of the whole function
    extremes = phase.extremes()
    assert extremes.minimum <= nodes.min() * (1 + 1e-9)
    assert nodes.max() * (1 - 1e-9) <= extremes.maximum <= BOUND_MARGIN * nodes.max() * (1 + 1e-9)
    assert np.all(np.diff(phase.largest_beyond(np.linspace(0, 2, 1001))) <= 0)


def test_plot_draws_the_density():
    pytest.importorskip("matplotlib").use("Agg")
    line = PETZOLD.plot().get_lines()[0]
    assert np.allclose(line.get_ydata(), PETZOLD.density(np.radians(line.get_xdata())))
