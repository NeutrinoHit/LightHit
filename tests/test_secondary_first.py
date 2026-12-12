"""The secondary order-1 case shared by the packet tests; receiver index checks."""
import numpy as np
import pytest

import lighthit as lh
from lighthit.muon.muon_packets import SourcePacket
from lighthit.muon.secondary_first import evaluate_secondary_first
from test_prompt import config, spectral_medium


def case(tmp_path, first_entry_tables=None):
    """Three glass OMs and six secondary steps; order 1 needs ``first_entry_tables``
    (see :mod:`lighthit.examples.glass_tables`) when it is evaluated."""
    detector = lh.DetectorArray(np.array([[11., 4., 10.], [-9., 5., 12.], [700., 0., 10.]]),
        np.array([[0., 0., 1.], [1., .5, .3], [.1, -.4, 1.]]), .05,
        lambda c: 1.+.2*c+.1*c**2+.03*c**3,
        lambda w: .17+.11*(np.asarray(w)-350.)/260.,
        receiver_surface=lh.SphereSurface(.216))
    kernel = lh.TransportKernel(spectral_medium(), detector,
        config(tmp_path, wavelength_nodes=9, relative_time_edges_ns=np.arange(-20., 201., 10.),
               first_entry_tables=first_entry_tables))
    phase = kernel.medium.sample(kernel.wavelength.wavelength_nm)['phase_index']
    beta = np.array([1., 1., .5*(1/phase.min()+1/phase.max()), .4, .92, 1.])
    direction = np.array([[0., 0., 1.], [1., 0., .4], [-.3, 1., .2],
                          [0., .4, 1.], [.2, -.7, 1.], [0., 1., .2]])
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    start = np.array([[1., 2., 0.], [0., 0., 1.], [.2, 0., 1.],
                      [-1., 1., 0.], [0., .5, 2.], [.1, .2, 1.]])
    times = np.array([0., 1., 2., 3., 4., 1e6])
    c0 = np.array([2e7, 1e7, 8e6, 5e6, 6e6, 7e6])
    source = lh.SpectralLightElements(start_m=start, direction=direction,
        length_m=np.full(6, .15), coefficient0=c0, coefficient2=-c0/beta**2,
        beta=beta, start_ns=times, end_ns=times+.15/.299792458,
        row_index=np.arange(6), uid=np.array([0, 1, 1, 1, 2, 3]), cone_model='spectral')
    packets = [SourcePacket('primary', np.array([0]), 0),
               SourcePacket('shower', np.array([3, 2, 1]), 1),
               SourcePacket('general', np.array([4]), 2),
               SourcePacket('late', np.array([5]), 3)]
    return kernel, source, packets


@pytest.mark.parametrize('indices', [[0, 0], [-1], [3], [0.5]])
def test_invalid_receivers_raise_before_indexing(tmp_path, indices):
    kernel, source, packets = case(tmp_path)
    with pytest.raises(ValueError, match='receiver indices'):
        evaluate_secondary_first(kernel, source, packets, indices, np.zeros(len(indices)))
