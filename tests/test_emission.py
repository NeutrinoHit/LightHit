"""Angular laws of a point source: normalisation, harmonics, limits, wrong input."""
import numpy as np
import pytest

from lighthit.emission import (EmissionFunction, EmissionTable, GaussianEmission, LambertianEmission,
                               emission_nodes)
from lighthit.phase_functions import HenyeyGreenstein, angle_rule

LAWS = {"matte": LambertianEmission(), "wide": GaussianEmission(30.0), "narrow": GaussianEmission(2.0),
        "table": EmissionTable((0.0, 40.0, 70.0, 180.0), (1.0, 0.8, 0.1, 0.0)),
        "function": EmissionFunction(lambda angle: 1 + np.cos(angle) ** 2)}


@pytest.mark.parametrize("name", LAWS)
def test_every_law_emits_one_photon(name):
    rule = angle_rule(LAWS[name], degree=10)
    assert rule.solid_angle_sr @ LAWS[name].density(rule.angle_rad) == pytest.approx(1.0, rel=1e-10)


def test_harmonics_of_the_matte_diffuser():
    """f_l = 2 int_0^1 x P_l(x) dx: 1, 2/3, 1/4, 0, -1/24."""
    harmonics = LambertianEmission().legendre_coefficients(4)
    np.testing.assert_allclose(harmonics, [1.0, 2 / 3, 1 / 4, 0.0, -1 / 24], atol=1e-12)


def test_harmonics_of_a_quadratic_law():
    """1 + cos^2 = 4/3 P_0 + 2/3 P_2 gives f_2 = (2/3)/(4/3)/5 = 1/10 and nothing beyond."""
    harmonics = LAWS["function"].legendre_coefficients(4)
    np.testing.assert_allclose(harmonics, [1.0, 0.0, 0.1, 0.0, 0.0], atol=1e-12)


def test_harmonics_of_a_narrow_cone_are_gaussian():
    """On the plane the transform of a Gaussian: f_l = exp(-l(l + 1) sigma^2 / 2)."""
    ell = np.arange(41)
    want = np.exp(-0.5 * ell * (ell + 1) * np.radians(2.0) ** 2)
    np.testing.assert_allclose(LAWS["narrow"].legendre_coefficients(40), want, atol=5e-4)


def test_table_and_function_of_one_law_agree():
    angle = np.arange(0.0, 181.0)
    table = EmissionTable(tuple(angle), tuple(1 + np.cos(np.radians(angle)) ** 2))
    np.testing.assert_allclose(table.density(np.radians(angle)), LAWS["function"].density(np.radians(angle)), rtol=1e-4)


def test_nodes_hold_the_law():
    nodes = emission_nodes(LAWS["narrow"])
    angle = np.linspace(0.0, np.pi, len(nodes.density_per_sr))
    np.testing.assert_array_equal(nodes.density_per_sr, LAWS["narrow"].density(angle))
    # half of a plane Gaussian is inside sigma sqrt(2 ln 2)
    assert np.degrees(nodes.half_light_rad) == pytest.approx(2.0 * np.sqrt(2 * np.log(2)), rel=1e-3)


def test_a_phase_function_is_an_emission_law():
    assert np.degrees(emission_nodes(HenyeyGreenstein(0.0)).half_light_rad) == pytest.approx(90.0, abs=1e-6)


@pytest.mark.parametrize("wrong", [
    lambda: GaussianEmission(0.0),
    lambda: EmissionTable((0.0,), (1.0,)),
    lambda: EmissionTable((0.0, 0.0), (1.0, 1.0)),
    lambda: EmissionTable((0.0, 190.0), (1.0, 1.0)),
    lambda: EmissionTable((0.0, 90.0), (1.0, -1.0)),
    lambda: EmissionTable((0.0, 90.0), (0.0, 0.0)),
    lambda: EmissionFunction(lambda angle: np.cos(angle)).density(3.0),
    lambda: EmissionFunction(lambda angle: 0 * angle).density(0.0)])
def test_wrong_laws_are_refused(wrong):
    with pytest.raises(ValueError):
        wrong()
