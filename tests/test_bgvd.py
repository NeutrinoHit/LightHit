"""The OM response of the portable BGVD model: formulas, limits and the file schema."""
from dataclasses import replace

import numpy as np
import pytest

from lighthit.bgvd import (MODEL_FIELDS, AngularAcceptance, OMResponse, SpectralEfficiency,
                           _example_model, _model_arrays, load_model)
from lighthit.phase_functions import FournierForand, Mixture, Rayleigh


def response(**changes):
    tables = dict(angular_parameters=[1.], efficiency_wavelength_nm=[400., 500.],
                  efficiency=[.2, .4], transmission_wavelength_nm=[400., 500.],
                  transmission=[.25, 1.])
    tables.update(changes)
    return OMResponse(**tables)


def test_angular_acceptance_is_the_polynomial_in_minus_the_head_on_cosine():
    # a = p0 + p1 x with x = -eta: 1 + 2x = 1 - 2 eta
    acceptance = AngularAcceptance([1., 2.])
    np.testing.assert_allclose(acceptance([-1., 0., 0.25]), [3., 1., .5])


def test_angular_acceptance_is_clipped_at_zero():
    # 1 - 2 eta < 0 for eta > 1/2
    assert AngularAcceptance([1., 2.])([1.]).tolist() == [0.]


def test_spectral_efficiency_is_linear_in_E_and_exponential_in_T_between_knots():
    spectral = response().functions().spectral_efficiency
    # E(450) = 0.3 (linear), T(450) = sqrt(0.25 * 1) = 0.5 (ln T linear)
    assert spectral(450.) == pytest.approx(.3 * .5)


def test_spectral_efficiency_is_constant_beyond_the_end_knots():
    spectral = response().functions().spectral_efficiency
    assert spectral([100., 400.]).tolist() == [.2 * .25] * 2
    assert spectral([500., 900.]).tolist() == [.4] * 2


def test_spectral_efficiency_carries_the_knots_and_its_tables_by_name():
    spectral = response().functions().spectral_efficiency
    assert isinstance(spectral, SpectralEfficiency)
    np.testing.assert_array_equal(spectral.wavelength_knots_nm, [400., 500.])
    np.testing.assert_allclose(spectral.log_transmission, np.log([.25, 1.]))


def test_response_functions_unpack_as_the_pair():
    functions = response().functions()
    angular, spectral = functions
    assert angular is functions.angular_acceptance and spectral is functions.spectral_efficiency


def test_nonpositive_transmission_is_refused_because_of_the_logarithm():
    with pytest.raises(ValueError, match="positive"):
        response(transmission=[.25, 0.])


def test_the_archive_holds_exactly_the_schema_fields_and_the_identifiers():
    arrays = _model_arrays(_example_model())
    # Henyey-Greenstein is stored as the number g; phase_function appears only for another function
    assert set(arrays) == set(MODEL_FIELDS) - {"phase_function"}


@pytest.mark.parametrize("phase", [
    FournierForand(1.10, 3.58),
    Mixture([Rayleigh(), FournierForand(1.10, 3.58)], shares=[[.1, .2], [.9, .8]]),
])
def test_a_model_file_keeps_the_phase_function(phase, tmp_path):
    model = _example_model()
    count = len(model.medium.wavelength_nm)
    if phase.spectral:
        shares = np.array([np.linspace(first, last, count) for first, last in phase.shares])
        phase = Mixture(phase.components, shares=shares)
    model = replace(model, medium=replace(model.medium, g=None, phase_function=phase))
    arrays = _model_arrays(model)
    assert set(arrays) == set(MODEL_FIELDS) - {"g"}
    model.save(tmp_path / "model.npz")
    assert load_model(tmp_path / "model.npz").medium.phase_function == phase
