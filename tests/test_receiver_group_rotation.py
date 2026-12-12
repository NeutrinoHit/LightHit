"""Receiver-frame moments reproduce direct cubic acceptance mixtures."""
import numpy as np

from lighthit._receiver_acceptance_moments import EXPONENTS,rotate_weights_into
from lighthit.receiver_first_fold import acceptance_moment_weights


def test_rotated_mixture_matches_direct_cubic_weights():
    rng=np.random.default_rng(8361)
    looks=rng.normal(size=(31,3));looks/=np.linalg.norm(looks,axis=1)[:,None]
    masses=rng.normal(size=(2,len(looks)))
    raw=masses@np.prod(looks[:,None,:]**EXPONENTS[None,:,:],axis=-1)
    polynomial=np.array([.3082,.54192,.19831,-.04912])
    for _ in range(7):
        rotation=np.linalg.qr(rng.normal(size=(3,3)))[0]
        reference=masses@np.stack([acceptance_moment_weights(look@rotation,polynomial)
                                   for look in looks])
        out=np.empty((2,10));rotate_weights_into(out,raw,rotation,polynomial,1.)
        np.testing.assert_allclose(out,reference,
                                   rtol=2e-13,atol=4e-15)
