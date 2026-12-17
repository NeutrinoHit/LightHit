"""The water of one band, the spectral tables and the spectral quadrature."""
import os
from pathlib import Path

import numpy as np
import pytest

from lighthit.constants import C_VACUUM_M_PER_NS, FINE_STRUCTURE, FRANK_TAMM_PREFACTOR_NM_PER_M
from lighthit.medium import Medium, synthetic_medium
from lighthit.model import SpectralMedium, WavelengthQuadrature


def test_constants_are_the_codata_2018_values():
    # c = 299 792 458 m/s exactly, written in m/ns
    assert C_VACUUM_M_PER_NS == 299792458 / 1e9
    assert FINE_STRUCTURE == 7.2973525693e-3


def test_frank_tamm_prefactor_per_metre_and_nanometre():
    # the modules that write 2 pi alpha 1e9 out get the same number bit for bit
    assert FRANK_TAMM_PREFACTOR_NM_PER_M == 2 * np.pi * FINE_STRUCTURE * 1e9
    # 2 pi alpha / lambda^2 in SI units (per m of path, per m of wavelength),
    # times 1e-9 m per nm, is K / lambda_nm^2
    wavelength_nm = 400.0
    per_m_per_m = 2 * np.pi * FINE_STRUCTURE / (wavelength_nm * 1e-9) ** 2
    assert per_m_per_m * 1e-9 == pytest.approx(FRANK_TAMM_PREFACTOR_NM_PER_M / wavelength_nm ** 2,
                                               rel=1e-14)


def test_extinction_and_group_velocity():
    water = synthetic_medium()
    assert water.extinction_per_m == water.absorption_per_m + water.scattering_per_m
    # v_g = c / n_g
    assert water.speed_m_per_ns * water.group_index == pytest.approx(C_VACUUM_M_PER_NS, rel=1e-15)


@pytest.mark.parametrize("changes", [dict(absorption_per_m=0.0), dict(scattering_per_m=-1e-3),
                                     dict(g=1.0), dict(g=-1.0), dict(group_index=0.0),
                                     dict(wavelength_nm=np.nan)])
def test_medium_refuses_unphysical_values(changes):
    values = dict(absorption_per_m=0.05, scattering_per_m=0.02, g=0.9, group_index=1.38)
    with pytest.raises(ValueError):
        Medium(**{**values, **changes})


def test_spectral_medium_interpolates_linearly_and_returns_bands():
    wavelength = np.array([350., 450., 600.])
    # linear tables are reproduced exactly between the nodes
    water = SpectralMedium(wavelength, 0.01 + 1e-4 * wavelength, 0.03 - 2e-5 * wavelength,
                           1.40 - 1e-4 * wavelength, 1.45 - 1.5e-4 * wavelength, g=0.85)
    probe = np.array([360., 455.5, 599.])
    sample = water.sample(probe)
    np.testing.assert_allclose(sample["absorption_per_m"], 0.01 + 1e-4 * probe, rtol=1e-14)
    np.testing.assert_allclose(sample["group_index"], 1.45 - 1.5e-4 * probe, rtol=1e-14)
    band = water.band(455.5)
    assert (band.g, band.wavelength_nm) == (0.85, 455.5)
    assert band.absorption_per_m == pytest.approx(0.01 + 1e-4 * 455.5, rel=1e-14)
    with pytest.raises(ValueError):
        water.sample(349.0)


@pytest.mark.parametrize("nodes", [1, 3, 9])
def test_gauss_legendre_is_exact_for_degree_2n_minus_1(nodes):
    rule = WavelengthQuadrature.gauss_legendre(300.0, 600.0, nodes)
    degree = 2 * nodes - 1
    # int x^d over [300, 600] relative to 450^d to keep the numbers of order one
    x = rule.wavelength_nm / 450.0
    exact = ((600.0 / 450.0) ** (degree + 1) - (300.0 / 450.0) ** (degree + 1)) / (degree + 1) * 450.0
    assert float(rule.weight_nm @ x ** degree) == pytest.approx(exact, rel=1e-13)
    assert rule.weight_nm.sum() == pytest.approx(300.0, rel=1e-14)


def _bundle_model():
    data = os.environ.get("LIGHTHIT_DATA")
    path = Path(data) / "model" / "bgvd-model.npz" if data else None
    if path is None or not path.is_file():
        pytest.skip("set LIGHTHIT_DATA to the data bundle")
    from lighthit.bgvd import load_model
    model = load_model(path)
    if model.dataset == "synthetic":
        pytest.skip("LIGHTHIT_DATA holds the synthetic model")
    return model


def test_group_index_of_the_baikal_model_is_n_minus_lambda_dn_dlambda():
    # dn/dlambda from the five-point centred difference of the tabulated n,
    # (n_{i-2} - 8 n_{i-1} + 8 n_{i+1} - n_{i+2}) / (12 h), error O(h^4);
    # at the 22 inner wavelengths n - lambda dn/dlambda is the stored n_g to 2.6e-7
    water = _bundle_model().medium
    wavelength, n = water.wavelength_nm, water.phase_index
    step = wavelength[1] - wavelength[0]
    dn_dlambda = (n[:-4] - 8 * n[1:-3] + 8 * n[3:-1] - n[4:]) / (12 * step)
    np.testing.assert_allclose(n[2:-2] - wavelength[2:-2] * dn_dlambda, water.group_index[2:-2],
                               rtol=0, atol=5e-7)


def test_baikal_model_tables_are_its_source_table():
    # the tables of the stored model: 26 wavelengths, 350-600 nm in 10 nm steps
    water = _bundle_model().medium
    np.testing.assert_array_equal(water.wavelength_nm, np.linspace(350.0, 600.0, 26))
    sample = water.sample(water.wavelength_nm)
    for name in ("absorption_per_m", "scattering_per_m", "phase_index", "group_index"):
        np.testing.assert_array_equal(sample[name], getattr(water, name))
    assert water.g == 0.9
