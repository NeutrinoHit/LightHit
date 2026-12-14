"""Measure the glass-flash quadrature on smooth synthetic acceptance laws.

Run with `PYTHONPATH=src python scripts/measure_flash_quadrature.py`.
Distances and optical depths are expressed in units of the sphere radius.
The phase of a direct photon uses the path relative to the centre flight
time. Each error is scaled by the reference DC charge at the same geometry.
"""
from itertools import product
import logging

import numpy as np
from scipy.special import i0

from lighthit._flash_receiver import direct_nodes


def reference(*, distance, cosine, attenuation, phase):
    """Integrate exp(cosine) analytically in azimuth and by Gauss in polar angle."""
    # Four times the production polar order.
    nodes, weights = np.polynomial.legendre.leggauss(4 * 24)
    psi = np.pi / 4 * (nodes + 1)
    sin_theta = np.sin(psi) / distance
    cos_theta = np.sqrt((1 - sin_theta) * (1 + sin_theta))
    path = distance * cos_theta - np.cos(psi)
    mean_acceptance = (np.exp(cosine * cos_theta)
                       * i0(np.sqrt(1 - cosine**2) * sin_theta))
    solid_angle = np.pi / 4 * weights * np.sin(psi) * np.cos(psi) / cos_theta
    return np.sum(solid_angle * mean_acceptance
                  * np.exp((-attenuation + 1j * phase) * (path - distance))) / (2 * distance**2)


def maximum_error(polar_nodes, azimuth_nodes):
    """Maximum error over cap, orientation, extinction and phase samples."""
    # Compare a far, intermediate and near-tangent cap, along and across the line.
    # Sample one optical depth and one radian of phase per sphere radius.
    samples = product((1 / 100, 1 / 2, 99 / 100), (-1, 0, 1), (0, 1), (0, 1))
    errors = []
    for ratio, cosine, attenuation, phase in samples:
        distance = 1 / ratio
        nodes = direct_nodes(distance_m=distance, head_on_cosine=cosine, radius_m=1,
                             acceptance=np.exp,
                             polar_nodes=polar_nodes, azimuth_nodes=azimuth_nodes)
        value = np.sum(nodes.weights * np.exp(
            (-attenuation + 1j * phase) * (nodes.paths_m - distance)))
        want = reference(distance=distance, cosine=cosine, attenuation=attenuation, phase=phase)
        charge = reference(distance=distance, cosine=cosine, attenuation=attenuation, phase=0).real
        errors.append(float(abs(value - want) / charge))
    return max(errors)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for polar_nodes, azimuth_nodes in ((12, 16), (24, 8), (24, 16), (48, 32)):
        logging.info("%d × %d: %.3g", polar_nodes, azimuth_nodes,
                     maximum_error(polar_nodes, azimuth_nodes))
