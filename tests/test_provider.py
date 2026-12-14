import numpy as np
import pytest
from lighthit.providers import load_bgvd_water


def test_private_interface_using_only_fake_test_data(tmp_path):
    package=tmp_path/'bgvd_model'; package.mkdir()
    (package/'BaikalWater.py').write_text('''class BaikalWater:
    wavelength = [400., 500.]
    absorption_inv_length = [0.02, 0.04]
    scattering_inv_length = [0.03, 0.05]
    group_refraction_index = [1.3, 1.4]
''')
    # Failing __init__/OM proves these modules are not imported by the adapter.
    (package/'__init__.py').write_text("raise RuntimeError('must not import package initializer')")
    (package/'OpticalModule.py').write_text("raise RuntimeError('must not import OM')")
    medium=load_bgvd_water(tmp_path,wavelength_nm=450,g=.8)
    assert medium.absorption_per_m == pytest.approx(.03)
    assert medium.group_index == pytest.approx(1.35)
    assert medium.g == .8
    with pytest.raises(ValueError):load_bgvd_water(tmp_path,wavelength_nm=600)


def test_missing_private_provider(tmp_path):
    with pytest.raises(FileNotFoundError):load_bgvd_water(tmp_path)


def _write_water(tmp_path, wavelength="[400., 500.]", absorption="[0.02, 0.04]"):
    (tmp_path / 'BaikalWater.py').write_text(f'''class BaikalWater:
    wavelength = {wavelength}
    absorption_inv_length = {absorption}
    scattering_inv_length = [0.01, 0.03]
    group_refraction_index = [1.36, 1.34]
''')


def test_linear_interpolation_is_exact_at_nodes_and_midpoint(tmp_path):
    _write_water(tmp_path)
    at_node = load_bgvd_water(tmp_path, wavelength_nm=400.)
    assert (at_node.absorption_per_m, at_node.scattering_per_m, at_node.group_index) == (0.02, 0.01, 1.36)
    middle = load_bgvd_water(tmp_path, wavelength_nm=450., g=.9)
    assert middle.absorption_per_m == pytest.approx(.03)
    assert middle.scattering_per_m == pytest.approx(.02)
    assert middle.group_index == pytest.approx(1.35)
    assert load_bgvd_water(tmp_path, wavelength_nm=500.).group_index == 1.34


def test_provenance_is_the_sha256_of_the_provider_file(tmp_path):
    from hashlib import sha256
    _write_water(tmp_path)
    expected = "private-bgvd-water:sha256:" + sha256((tmp_path / 'BaikalWater.py').read_bytes()).hexdigest()
    assert load_bgvd_water(tmp_path, wavelength_nm=450.).provenance == expected


def test_the_checkout_root_and_the_package_directory_give_the_same_water(tmp_path):
    package = tmp_path / 'bgvd_model'
    package.mkdir()
    _write_water(package)
    assert load_bgvd_water(tmp_path) == load_bgvd_water(package)


def test_out_of_range_wavelength_is_refused_with_the_range(tmp_path):
    _write_water(tmp_path)
    with pytest.raises(ValueError, match=r"600.*\[400.0, 500.0\]"):
        load_bgvd_water(tmp_path, wavelength_nm=600.)
    with pytest.raises(ValueError):
        load_bgvd_water(tmp_path, wavelength_nm=float('nan'))


@pytest.mark.parametrize("wavelength, message", [
    ("[400., 400.]", "strictly increasing"), ("[400.]", "at least two"), ("[400., float('nan')]", "finite")])
def test_invalid_provider_wavelength_nodes_are_refused(tmp_path, wavelength, message):
    _write_water(tmp_path, wavelength=wavelength)
    with pytest.raises(ValueError, match=message):
        load_bgvd_water(tmp_path, wavelength_nm=400.)


def test_a_provider_field_of_the_wrong_length_is_refused(tmp_path):
    _write_water(tmp_path, absorption="[0.02, 0.03, 0.04]")
    with pytest.raises(ValueError, match="absorption_inv_length"):
        load_bgvd_water(tmp_path, wavelength_nm=450.)
