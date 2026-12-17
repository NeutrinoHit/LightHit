from pathlib import Path

import pytest


def pytest_addoption(parser):
    parser.addoption(
        "--g4-file", default=None,
        help="stored G4 HDF5 input for opt-in reader integration tests")
    parser.addoption(
        "--notebooks", action="store_true", default=False,
        help="run the notebooks in notebooks/ (needs LIGHTHIT_DATA)")
    parser.addoption(
        "--book", action="store_true", default=False,
        help="run the examples of the chapters in docs/use (needs lighthit-g4 and the tables)")
    parser.addoption(
        "--bundle-e2e", action="store_true", default=False,
        help="build and read a synthetic receiver bundle and laser table")


@pytest.fixture
def stored_g4_file(request):
    value = request.config.getoption("--g4-file")
    path = Path(value) if value else None
    if path is None or not path.is_file():
        pytest.skip("pass --g4-file PATH to run stored-event integration tests")
    return path



@pytest.fixture(scope="session")
def secondary_glass(tmp_path_factory):
    """First-entry tables of the kernel in ``test_secondary_first.case``."""
    import numpy as np
    from lighthit.examples.glass_tables import build_first_entry_tables
    from test_secondary_first import case
    root = tmp_path_factory.mktemp("secondary-glass")
    kernel, _, _ = case(tmp_path_factory.mktemp("secondary-cache"), root)
    return build_first_entry_tables(kernel, root, np.geomspace(3., 800., 32))


def _prompt_glass(tmp_path_factory, name, bands=None, **changes):
    import numpy as np
    import lighthit as lh
    from lighthit.examples.glass_tables import build_first_entry_tables
    from lighthit.model import WavelengthQuadrature
    from test_prompt import config, detector, spectral_medium
    root = tmp_path_factory.mktemp(name)
    kernel = lh.TransportKernel(spectral_medium(), detector(),
                                config(tmp_path_factory.mktemp(name + "-cache"), **changes))
    if bands is not None:
        kernel.wavelength = WavelengthQuadrature(kernel.wavelength.wavelength_nm[bands].copy(),
                                                 kernel.wavelength.weight_nm[bands].copy())
    return build_first_entry_tables(kernel, root, np.geomspace(1., 200., 24))


@pytest.fixture(scope="session")
def prompt_glass(tmp_path_factory):
    """First-entry tables of ``test_prompt.spectral_medium`` on two wavelength nodes."""
    return _prompt_glass(tmp_path_factory, "prompt-glass")


@pytest.fixture(scope="session")
def prompt_glass_one_band(tmp_path_factory):
    """The same on the first wavelength node only (kernels that keep one band)."""
    return _prompt_glass(tmp_path_factory, "prompt-glass-one-band", slice(0, 1))


@pytest.fixture(scope="session")
def prompt_glass_four(tmp_path_factory):
    """The same on four wavelength nodes."""
    return _prompt_glass(tmp_path_factory, "prompt-glass-four", wavelength_nodes=4)
