"""The optical contract of the muon tables tolerates last-bit platform differences only."""
import numpy as np
import pytest

from lighthit.muon.optics_contract import contract_matches, fingerprint, same_values
from lighthit.phase_functions import HenyeyGreenstein


def contract():
    return dict(acceptance_alpha=[0.3, 0.5, 0.2, 0.0], effective_area_m2=0.1466, g=0.9,
                spectral_order=2, spectral_nodes=17,
                spectral_tables=dict(weight=np.linspace(0.1, 2.0, 17).tolist(),
                                     absorption=np.geomspace(0.04, 0.3, 17).tolist()),
                source="unit C0 per metre")


def perturbed(values, relative):
    out = dict(values)
    out["spectral_tables"] = {k: (np.asarray(v) * (1 + relative)).tolist()
                              for k, v in values["spectral_tables"].items()}
    return out


def test_same_values_compares_numbers_within_rtol_and_strings_exactly():
    a = contract()
    assert same_values(a, a)
    assert same_values(perturbed(a, 1e-14), a)
    assert not same_values(perturbed(a, 1e-6), a)
    assert not same_values(dict(a, source="other"), a)
    assert not same_values({k: v for k, v in a.items() if k != "g"}, a)


def test_contract_accepts_last_bit_differences_and_refuses_other_optics():
    stored = contract()
    recorded = dict(stored, extra_key="ignored", optical_fingerprint=fingerprint(stored))
    fp = recorded["optical_fingerprint"]
    assert contract_matches(stored, recorded, fp)                    # same platform
    assert fingerprint(perturbed(stored, 1e-13)) != fp
    assert contract_matches(perturbed(stored, 1e-13), recorded, fp)  # other platform
    assert not contract_matches(perturbed(stored, 1e-5), recorded, fp)
    tampered = dict(recorded, g=0.8)                                  # values not the fingerprinted ones
    assert not contract_matches(dict(stored, g=0.8), tampered, fp)
    assert not contract_matches(perturbed(stored, 1e-13), None, fp)


def test_optical_hash_ignores_geometry_but_detects_qe_and_area_changes():
    from types import SimpleNamespace
    from copy import copy
    from lighthit.muon.optics_contract import track_first_optical_contract
    def sample(w):
        return {key:np.full_like(w,value) for key,value in dict(absorption_per_m=.05,
            scattering_per_m=.015,phase_index=1.34,group_index=1.37).items()}
    def efficiency(w):return np.ones_like(w)
    efficiency.wavelength_knots_nm=np.array([350.,450.,610.])
    detector=SimpleNamespace(spectral_efficiency=efficiency,spectral_weight=lambda w:1.,
        effective_area_m2=np.array([1.]),positions_m=np.array([[0.,0.,0.]]),orientations=np.array([[0.,0.,1.]]))
    kernel=SimpleNamespace(medium=SimpleNamespace(phase_function=HenyeyGreenstein(.9),sample=sample,wavelength_nm=np.array([350.,450.,610.]),
        wavelength_range_nm=(350.,610.)),detector=detector,config=SimpleNamespace(wavelength_range_nm=(350.,610.)),
        acceptance=lambda:{'alpha':np.array([4*np.pi])},receiver_contract=lambda:{'radius_m':.216})
    _,original=track_first_optical_contract(kernel)
    other=copy(kernel);other.detector=copy(detector)
    other.detector.positions_m=np.array([[500.,100.,-30.]])
    other.detector.orientations=np.array([[1.,0.,0.]])
    assert track_first_optical_contract(other)[1]==original
    other.detector.effective_area_m2=np.array([2.])
    assert track_first_optical_contract(other)[1]!=original
    other.detector.effective_area_m2=np.array([1.]);other.detector.spectral_weight=lambda w:2.
    assert track_first_optical_contract(other)[1]!=original


def test_composite_spectrum_integrates_known_piecewise_quadratic_exactly():
    from types import SimpleNamespace
    from lighthit.muon.optics_contract import primary_spectral_quadrature
    medium=SimpleNamespace(wavelength_range_nm=(350.,610.),wavelength_nm=np.array([350.,400.,610.]))
    def efficiency(w):
        return np.maximum(w-450.,0.)**2
    efficiency.wavelength_knots_nm=np.array([300.,450.,650.])
    detector=SimpleNamespace(spectral_efficiency=efficiency)
    rule=primary_spectral_quadrature(medium,detector,order=2)
    np.testing.assert_allclose(rule.weight_nm.sum(),260.)
    np.testing.assert_allclose(rule.weight_nm@efficiency(rule.wavelength_nm),160.**3/3,rtol=1e-14)
    assert np.all(rule.weight_nm>0)
    assert np.all((rule.wavelength_nm>350)&(rule.wavelength_nm<610))


def test_composite_spectrum_requires_known_callable_structure():
    from types import SimpleNamespace
    from lighthit.muon.optics_contract import primary_spectral_quadrature
    medium=SimpleNamespace(wavelength_range_nm=(350.,610.),wavelength_nm=np.array([350.,610.]))
    detector=SimpleNamespace(spectral_efficiency=lambda x:np.ones_like(x))
    with pytest.raises(ValueError,match='known efficiency'):
        primary_spectral_quadrature(medium,detector)
    rule=primary_spectral_quadrature(medium,detector,efficiency_knots_nm=[])
    assert len(rule.weight_nm)==2
