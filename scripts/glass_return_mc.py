r"""Photon Monte Carlo of the light that leaves the glass sphere and comes back.

Why
---
The tables of order :math:`\ge 2` hold a source on the glass: the light that an
OM, read backwards in time, sends out and receives again after scatterings
(:mod:`lighthit.receiver_vertex`). The return after one scattering is computed
there from geometry. The return after two and more is left out, and this script
measures how small it is.

Notation
--------
===================  ==================  ====  =========================================
symbol               code                unit  meaning
===================  ==================  ====  =========================================
:math:`R`            ``RADIUS_M``        m     radius of the glass
:math:`\mu`          ``cosine``          1     outward direction to the glass normal
:math:`\psi_n(\mu)`  ``returned``        1     chance to return after n scatterings
:math:`\ell_n`       ``moment``          1/m2  :math:`\int_0^1 \mu\,\psi_n\,d\mu/(2\pi R^2)`
===================  ==================  ====  =========================================

Method
------
1. A photon starts at the glass outward, with the density :math:`2\mu`.
2. It flies the path :math:`-\ln u/\mu_s` between scatterings, turns by the
   Henyey-Greenstein law and carries the weight :math:`e^{-\mu_a s}`.
3. If a flight after a scattering meets the sphere, the photon is counted by
   its number of scatterings and stops. It also stops after ``LONGEST_PATH_M``.
4. The mean :math:`\langle\psi_n\rangle` over the photons gives
   :math:`\ell_n = \langle\psi_n\rangle/(4\pi R^2)`, the first entry
   ``local[0, 0, n]`` of the vertex for an acceptance :math:`Y_0^0`. The errors
   come from the spread of ``BATCHES`` independent batches.

The line of order 1 is a check: ``first_return`` of the module gives the same
number without photons.

Example (repository root)::

    PYTHONPATH=src python scripts/glass_return_mc.py --photons 1e9
"""
import argparse

import numba as nb
import numpy as np

from lighthit.directional import CouplingTable
from lighthit.medium import Medium
from lighthit.receiver_vertex import ReceiverVertexConfig, exterior_return, first_return

#: Radius of the glass, m: that of the synthetic OM.
RADIUS_M = 0.2
#: Waters: scattering and absorption, 1/m, and mean cosine g. The first is the
#: synthetic water of the package at 450 nm; the others scatter more.
WATERS = ((0.022, 0.02, 0.9), (0.05, 0.02, 0.9), (0.2, 0.01, 0.9), (0.022, 0.02, 0.0))
BATCHES = 200
#: A photon with a longer path has the weight exp(-2) at most in these waters
#: and is tens of metres away.
LONGEST_PATH_M = 200.0


@nb.njit
def distance_to_sphere(position, direction, radius_m):
    """Path to the sphere from outside, m; infinite for a ray that misses it."""
    along = np.dot(position, direction)
    discriminant = along * along - (np.dot(position, position) - radius_m * radius_m)
    if along >= 0 or discriminant <= 0:
        return np.inf
    return -along - np.sqrt(discriminant)


@nb.njit
def turn(direction, g):
    """A new direction after a scattering by the Henyey-Greenstein law."""
    if g == 0:
        cosine = 2 * np.random.random() - 1
    else:
        ratio = (1 - g * g) / (1 - g + 2 * g * np.random.random())
        cosine = min(1.0, max(-1.0, (1 + g * g - ratio * ratio) / (2 * g)))
    sine = np.sqrt(1 - cosine * cosine)
    azimuth = 2 * np.pi * np.random.random()
    # two unit vectors across the direction; the helper axis is never parallel to it
    helper = np.array([1.0, 0.0, 0.0]) if abs(direction[2]) > 0.9 else np.array([0.0, 0.0, 1.0])
    first = np.cross(helper, direction)
    first /= np.sqrt(np.dot(first, first))
    second = np.cross(direction, first)
    return cosine * direction + sine * (np.cos(azimuth) * first + np.sin(azimuth) * second)


@nb.njit(parallel=True)
def returned(photons, mus, mua, g, radius_m):
    """Mean returned weight after 1, 2 and more than 2 scatterings, per batch (steps 1-3)."""
    weight = np.zeros((BATCHES, 3))
    for batch in nb.prange(BATCHES):
        np.random.seed(batch)
        for _ in range(photons):
            cosine = np.sqrt(np.random.random())
            position = np.array([0.0, 0.0, radius_m])
            direction = np.array([np.sqrt(1 - cosine * cosine), 0.0, cosine])
            path_m, scatterings = 0.0, 0
            while path_m < LONGEST_PATH_M:
                flight_m = -np.log(1 - np.random.random()) / mus
                if scatterings:
                    entry_m = distance_to_sphere(position, direction, radius_m)
                    if entry_m < flight_m:
                        weight[batch, min(scatterings, 3) - 1] += np.exp(-mua * (path_m + entry_m))
                        break
                position = position + flight_m * direction
                path_m += flight_m
                direction = turn(direction, g)
                scatterings += 1
    return weight / photons


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--photons", type=float, default=1e8, help="photons per water")
    args = parser.parse_args()
    table = CouplingTable.build(source_degree=2, acceptance_degree=0)
    print("moment local[0, 0] of the vertex, 1/m2, at omega = 0")
    for mus, mua, g in WATERS:
        batches = returned(int(args.photons / BATCHES), mus, mua, g, RADIUS_M) / (4 * np.pi * RADIUS_M ** 2)
        once, later = batches[:, 0], batches[:, 1] + batches[:, 2]
        water = Medium(scattering_per_m=mus, absorption_per_m=mua, g=g, group_index=1.37, wavelength_nm=450.0,
                       provenance="synthetic")
        geometric = first_return(0.0, water, glass_radius_m=RADIUS_M, table=table, velocity_degree=2,
                                 config=ReceiverVertexConfig())[0, 0].real
        print(f"mu_s {mus}, mu_a {mua}, g {g}: once {once.mean():.4e} +- {error(once):.0e} "
              f"(geometry {geometric:.4e}), later {later.mean():.3e} +- {error(later):.0e}")
        for pairs in (96, 192):
            solved = exterior_return(water, glass_radius_m=RADIUS_M, table=table, velocity_degree=2, omega_per_ns=0.0,
                                     scattering_degree=96, config=ReceiverVertexConfig(angular_pairs=pairs)).local
            print(f"    later by the exterior solve with {pairs} pairs: {solved[0, 0].real:.3e}", flush=True)


def error(batches: np.ndarray) -> float:
    """Standard error of the mean of independent batches."""
    return batches.std(ddof=1) / np.sqrt(len(batches))


if __name__ == "__main__":
    main()
