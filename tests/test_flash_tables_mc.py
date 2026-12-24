"""scripts/flash_tables_mc.py on a bundle whose OM curve is a cubic polynomial."""
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from lighthit import OMResponse
from lighthit.cache import CacheGrid
from lighthit.directional import DirectionalCache
from lighthit.examples.synthetic import baikal_like_model
from lighthit.green import SolverSettings
from lighthit.medium import Medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_vertex import ReceiverVertexConfig

#: A synthetic curve 0.42 + 0.43 c + 0.10 c^2 + 0.05 c^3 of the head-on cosine c, in powers of -c.
CUBIC_CURVE = (0.42, -0.43, 0.10, -0.05)
GLASS_M = 0.2
#: Wavelengths of the two tables, nm.
NODES_NM = (450.0, 500.0)
#: The distances that are compared, m.
NEAR_M, FAR_M = (4.0,), (20.0,)


@pytest.fixture(scope="module")
def script():
    sys.path.insert(0, str(Path(__file__).parents[1] / "scripts"))
    try:
        import flash_tables_mc
    finally:
        sys.path.pop(0)
    return flash_tables_mc


@pytest.fixture(scope="module")
def cubic_bundle(tmp_path_factory):
    """A bundle directory: the model and small tables of degree 3 at two wavelengths."""
    bundle = tmp_path_factory.mktemp("cubic-bundle")
    model = baikal_like_model(strings=2, modules=2)
    response = replace(model.om_response, angular_parameters=np.array(CUBIC_CURVE))
    angular, spectral = response.functions()
    detector = replace(model.detector, angular_acceptance=angular, spectral_efficiency=spectral)
    replace(model, detector=detector, om_response=response).save(bundle / "model/bgvd-model")

    grid = CacheGrid(np.geomspace(3.0, 40.0, 30), np.linspace(0.0, 1.2, 9))
    settings = SolverSettings(scattering_degree=24, spatial_degree=0, k_max_per_m=8.0, k_panel_per_m=0.04,
                              k_order=10, taper=True)
    vertex = ReceiverVertexConfig(angular_pairs=16, radial_nodes=48, return_angle_nodes=16, return_path_nodes=32)
    (bundle / "tables/rte-cache").mkdir(parents=True)
    for number, wavelength_nm in enumerate(NODES_NM):
        water = Medium(absorption_per_m=0.05, scattering_per_m=0.05, g=0.6, group_index=1.36,
                       wavelength_nm=wavelength_nm, provenance="synthetic")
        DirectionalCache.build(water, settings, grid, 3, radial_phase="flight",
                               receiver_surface=SphereSurface(GLASS_M), receiver_config=vertex
                               ).save(bundle / f"tables/rte-cache/directional-{number}.npz")
    return bundle


def test_the_curve_is_that_of_the_model(script, cubic_bundle):
    alpha = script.om_alpha(cubic_bundle, table_degree=3)
    polynomial = script.acceptance_polynomial(alpha)
    np.testing.assert_allclose(polynomial, np.array(CUBIC_CURVE) * [1, -1, 1, -1], atol=1e-14)
    for cosine in (-1.0, -0.3, 0.8):
        assert script.acceptance(cosine, polynomial) == pytest.approx(np.polyval(polynomial[::-1], cosine), abs=1e-15)


def test_the_blind_om_fits_a_table_of_any_degree_from_two(script, cubic_bundle):
    alpha = script.om_alpha(cubic_bundle, table_degree=3, blind=True)
    np.testing.assert_allclose(script.acceptance_polynomial(alpha), [0.25, 0.5, 0.25], atol=1e-15)
    with pytest.raises(ValueError, match="acceptance degree 2"):
        script.om_alpha(cubic_bundle, table_degree=1, blind=True)


def test_only_the_table_of_the_wavelength_is_read(script, cubic_bundle, monkeypatch, tmp_path):
    read = []
    load = DirectionalCache.load
    monkeypatch.setattr(script.DirectionalCache, "load", lambda path: read.append(path.name) or load(path))
    assert script.nearest_table(cubic_bundle, 490.0).medium.wavelength_nm == 500.0
    assert read == ["directional-1.npz"]
    with pytest.raises(FileNotFoundError, match="bundle"):
        script.nearest_table(tmp_path, 450.0)


def test_the_tables_agree_with_the_monte_carlo_on_a_cubic_curve(script, cubic_bundle, monkeypatch, capsys):
    monkeypatch.setattr(script, "NEAR_M", NEAR_M)
    monkeypatch.setattr(script, "FAR_M", FAR_M)
    monkeypatch.setattr(sys, "argv", ["flash_tables_mc.py", str(cubic_bundle), "--near-photons", "20000",
                                      "--far-photons", "3000"])
    script.main()
    lines = [line for line in capsys.readouterr().out.splitlines() if "table/MC" in line]
    assert len(lines) == 8
    for line in lines:
        ratio, error = (float(word) for word in line.split("table/MC")[1].split("+-"))
        # the small table is good to 2 %
        assert abs(ratio - 1) < 0.02 + 4 * error, line
