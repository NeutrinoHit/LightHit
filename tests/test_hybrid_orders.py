"""The order >= 2 bins of the hybrid routes, from a spectrum on its frequency grid."""
import numpy as np

from lighthit.hybrid_orders import ge2_bins


def test_readout_grid_of_the_same_length_but_other_frequencies_is_interpolated():
    # a flash of 1 pe at 9.5 ns, computed up to 12 rad/ns and read up to 6 rad/ns
    # on as many frequencies: the bins must equal those of the spectrum computed
    # on the readout grid itself
    omega = np.linspace(0.0, 12.0, 1201)
    readout = np.linspace(0.0, 6.0, 1201)
    clock = dict(time_origin_ns=np.array([2.0]), relative_time_edges_ns=np.array([0.0, 5.0, 10.0, 15.0]))
    interpolated = ge2_bins(np.exp(9.5j * omega)[:, None], omega_per_ns=omega,
                            output_omega_per_ns=readout, **clock)
    direct = ge2_bins(np.exp(9.5j * readout)[:, None], omega_per_ns=readout,
                      output_omega_per_ns=readout, **clock)
    np.testing.assert_allclose(interpolated, direct, rtol=0, atol=1e-6)
    # cut at 6 rad/ns the flash rings: 1.030 pe in its bin, -0.019 pe beside it
    np.testing.assert_allclose(direct, [[0.0, 1.0, 0.0]], rtol=0, atol=0.05)
