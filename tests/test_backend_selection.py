"""Default compatibility and clear failures without the optional dependency."""
import os
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest
from lighthit import KernelConfig, PointGreenSolver, synthetic_medium
from lighthit.angular import free_moments_and_ratios


def test_backend_name_is_validated():
    with pytest.raises(ValueError, match="angular_backend"):
        PointGreenSolver(synthetic_medium(), angular_backend="typo")
    with pytest.raises(ValueError, match="angular_backend"):
        free_moments_and_ratios([1.], 0.1, 2, backend="typo")
    with pytest.raises(ValueError, match="angular_backend"):
        KernelConfig(angular_backend="typo")


@pytest.mark.parametrize("backend", ["numpy", "numba"])
@pytest.mark.parametrize("k,d0,N", [([], 1, 2), ([-1], 1, 2), ([1], 0, 2),
    ([1], np.nan, 2), ([1], 1, -1), ([1], 1, True)])
def test_invalid_input_precedes_backend_import(k, d0, N, backend):
    with pytest.raises(ValueError):
        free_moments_and_ratios(k, d0, N, backend=backend)


def test_default_import_and_numpy_work_without_numba():
    code = '''
import sys
sys.modules['numba'] = None
from lighthit.angular import free_moments_and_ratios
b, r = free_moments_and_ratios([0., 0.1], 0.2, 4)
assert 'lighthit._angular_numba' not in sys.modules
try:
    free_moments_and_ratios([0., 0.1], 0.2, 4, backend='numba')
except ImportError as exc:
    assert 'accelerate' in str(exc)
else:
    raise AssertionError('missing Numba must be reported')
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True, text=True)


def test_single_auto_falls_back_without_numba():
    code = '''
import sys
sys.modules["numba"] = None
from lighthit import synthetic_medium
from lighthit.single import single_quadrature_backend, single_spectrum
assert single_quadrature_backend("auto") == "numpy"
value, error = single_spectrum([0.0], 20.0, None, synthetic_medium())
assert value[0].real > 0 and error >= 0
try:
    single_quadrature_backend("numba")
except ImportError as exc:
    assert "accelerate" in str(exc)
else:
    raise AssertionError("explicit missing Numba must be reported")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run([sys.executable, "-c", code], env=env, check=True,
                   capture_output=True, text=True)


def test_receiver_first_imports_without_numba_and_reports_it_when_called():
    code = '''
import sys
sys.modules["numba"] = None
from lighthit.receiver import SphereSurface
from lighthit.receiver_first import first_entry_profile, pencil_geometry
assert pencil_geometry(5.0, direction_cosine=1.0, maximum=20.0).hits
try:
    first_entry_profile(SphereSurface(0.2), distance_m=1.0, direction_cosine=0.5, g=0.9,
                        max_path_m=10.0)
except ImportError as exc:
    assert "accelerate" in str(exc)
else:
    raise AssertionError("missing Numba must be reported")
'''
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
    subprocess.run([sys.executable, "-c", code], env=env, check=True,
                   capture_output=True, text=True)
