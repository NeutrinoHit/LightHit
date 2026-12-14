import numpy as np
import pytest
pytest.importorskip('numba')
from lighthit.experimental.shell_mc import Observable, shell_estimate, ratio_with_standard_error

def test_positive_weighted_paths_and_absorption_covariance():
    da=1e-5
    b=shell_estimate(absorptions=[.07-da,.07,.07+da],radii_m=[20.],photons_per_batch=300,batches=4)
    assert np.all(b[...,0]>=0)
    assert np.all(np.abs(b[...,1])<=b[...,0]+1e-30)
    mean=b.mean(0)
    ratio,_=ratio_with_standard_error(b)
    derivative=(ratio[2]-ratio[0])/(2*da)
    q=mean[1,...,0]
    covariance=mean[1,...,4]/q-(mean[1,...,1]/q)*(mean[1,...,3]/q)
    np.testing.assert_allclose(derivative,-covariance,rtol=2e-5,atol=1e-6)
    assert np.all(mean[0,...,0]>=mean[2,...,0])


def test_observable_indices_match_array_layout():
    b = shell_estimate(absorptions=[.07], radii_m=[20.], photons_per_batch=50, batches=2)
    assert b.shape == (2, 1, 1, 3, 5)
    same = ratio_with_standard_error(b, numerator=Observable.CURRENT)
    assert np.array_equal(same.ratio, ratio_with_standard_error(b).ratio)


def test_order_zero_matches_closed_form():
    mu_a, mu_s = 0.07, 0.5
    b = shell_estimate(scattering_per_m=mu_s, absorptions=[mu_a], radii_m=[2.], widths_m=1.,
                       photons_per_batch=20000, batches=4, max_path_m=60.)
    volume_m3 = 4 * np.pi / 3 * (2.5**3 - 1.5**3)
    exact = (np.exp(-(mu_a + mu_s) * 1.5) - np.exp(-(mu_a + mu_s) * 2.5)) / (mu_a + mu_s) / volume_m3
    mc = b[:, 0, 0, 0, Observable.FLUENCE].mean()
    assert mc == pytest.approx(exact, rel=0.01)


@pytest.mark.parametrize("kwargs, message", [
    ({"g": 1.0}, "g must lie in"),
    ({"scattering_per_m": 0.0}, "scattering_per_m"),
    ({"max_path_m": 10.0, "radii_m": [20.]}, "max_path_m"),
    ({"batches": 1}, "batches"),
])
def test_invalid_inputs_name_the_offending_value(kwargs, message):
    with pytest.raises(ValueError, match=message):
        shell_estimate(**kwargs)
