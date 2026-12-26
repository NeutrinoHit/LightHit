"""scripts/track_tables_mc.py: the photon count of a track against closed forms."""
import sys
from pathlib import Path

import numpy as np
import pytest

SCATTERING_PER_M, ABSORPTION_PER_M, G = 0.1, 0.1, 0.5
INDEX, GROUP_INDEX, CLOCK_NS_PER_M = 1.34, 1.37, 1 / 0.299792458


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    try:
        import track_tables_mc
    finally:
        sys.path.pop(0)
    return track_tables_mc


def test_the_light_of_all_distances_is_the_path_of_a_photon(script):
    r"""Over all space the path of a photon after two scatterings is mu_s^2 / (mu_a (mu_a + mu_s)^2)."""
    rho_m = np.geomspace(0.02, 150.0, 90)
    optics = np.array([[SCATTERING_PER_M, ABSORPTION_PER_M, G, 1 / INDEX, 1 / (CLOCK_NS_PER_M * GROUP_INDEX), 1.0]])
    front = CLOCK_NS_PER_M * np.sqrt(GROUP_INDEX**2 - 1)
    looks, everything = np.array([[1.0, 0.0, 0.0]]), np.array([[-np.inf, np.inf], [0.0, np.inf], [-np.inf, 0.0]])
    charge, time = script.tubes(1500, optics, np.array([1.0]), np.array([1.0]), looks, everything, rho_m, 0.2, np.inf,
                                CLOCK_NS_PER_M, front)
    whole, ahead, behind = np.moveaxis(charge[:, :, 0], -1, 0)
    np.testing.assert_allclose(ahead + behind, whole, rtol=1e-12)
    path_m = np.trapezoid(whole * 2 * np.pi * rho_m**2, np.log(rho_m), axis=1)
    mean, error = script.mean_and_error(path_m)
    exact = SCATTERING_PER_M**2 / (ABSORPTION_PER_M * (ABSORPTION_PER_M + SCATTERING_PER_M)**2)
    assert error < 0.02 * exact
    assert abs(mean - exact) < 4 * error
    # nothing arrives before the front of the light, and within 50 m hardly anything after 750 ns
    near = rho_m < 50.0
    assert time[..., script.EDGES_NS[1:] < -1.0].sum() == 0
    np.testing.assert_allclose(time.sum((0, 3))[near], charge[..., 0].sum(0)[near], rtol=1e-3)


def test_the_shares_of_the_wavelengths_do_not_change_the_yield(script):
    metadata = dict(wavelength_nm=[400.0, 500.0], wavelength_weight_nm=[100.0, 100.0], phase_index=[1.35, 1.34],
                    efficiency=[0.1, 0.2], absorption_per_m=[0.08, 0.04], scattering_per_m=[0.03, 0.02],
                    group_index=[1.38, 1.36], effective_area_m2=0.15, clock_ns_per_m=CLOCK_NS_PER_M, g=0.9)
    optics, running = script.photon_optics(metadata, np.array([5.0, 100.0]))
    share = np.diff(np.r_[0.0, running])
    index = np.array(metadata["phase_index"])
    expected = 0.15 * 100 * np.array([0.1, 0.2]) * (1 - 1 / index**2) / np.array([400.0, 500.0])**2
    np.testing.assert_allclose(share * optics[:, 5], expected, rtol=1e-12)
    assert running[-1] == 1.0
