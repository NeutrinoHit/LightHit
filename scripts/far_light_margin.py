r"""Far light of order >=2 in deep Baikal water: the estimate of ``radial_tail`` against the tables, by distance.

The tables of order >=2 end at 300 m. The light of the source points farther
away is estimated without tables,

.. math::
    T_d = F\, S_d\, a_{max}\, \eta \sum_p \frac{N_p\, A(r_{pd})}{4\pi r_{pd}^2},

and compared with a tolerance. Below 300 m both sides are known, so this script
puts an electron of lighthit-g4 beside a cluster, turned in ``DIRECTIONS``
directions (the first towards the array, the second away from it, the others
even on the sphere) at each of ``DISTANCES_M`` from its axis, and prints per
interval of distance the largest and the median ratio of the order >=2 charge
of the tables to the estimate with :math:`F = 1`, for the two counts of photons
in use: the monopole of a point (shower route,
:func:`lighthit.shower.api._radial_screen`) and its strongest channel
(:func:`lighthit.spectral_hybrid.point_photons`). The largest ratio is the
smallest margin :math:`F` that makes the estimate a bound. OMs whose charge from
the tables is negative are counted in the last column: there the light is below
the error of the tables.

    LIGHTHIT_DATA=TABLES PYTHONPATH=src python scripts/far_light_margin.py [EVENT.npz]

``EVENT.npz`` holds the rows of lighthit-g4 as ``tracks``. Without it the source
is one straight step of 1 mm, whose cone is as sharp as light can be.
"""
from __future__ import annotations

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "experiments"))
from harness.inputs import route_kernel  # noqa: E402

import lighthit.shower.ge2 as ge2  # noqa: E402
from lighthit.axial_source import AxisFrame  # noqa: E402
from lighthit.band_fold import zero_frequency  # noqa: E402
from lighthit.radial_tail import TAIL_MARGIN, radial_window_counts, spectral_attenuation  # noqa: E402
from lighthit.shower import ShowerTransport  # noqa: E402
from lighthit.sources import CherenkovTrack, G4Shower  # noqa: E402

#: Horizontal distances of the vertex from the axis of the cluster, m.
DISTANCES_M = (80.0, 180.0, 260.0)
#: Directions of the electron at every distance.
DIRECTIONS = 26
#: Edges of the intervals of the distance from the light to the OM, m.
INTERVALS_M = (20.0, 50.0, 100.0, 150.0, 200.0, 250.0, 300.0)


def directions():
    """Towards the array (-x), away from it, and even directions on the sphere (Fibonacci spiral)."""
    k = np.arange(DIRECTIONS - 2) + 0.5
    cosine = 1 - 2 * k / (DIRECTIONS - 2)
    azimuth = np.pi * (1 + np.sqrt(5)) * k
    sine = np.sqrt(1 - cosine ** 2)
    spiral = np.column_stack((sine * np.cos(azimuth), sine * np.sin(azimuth), cosine))
    return np.vstack(([[-1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], spiral))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("event", type=Path, nargs="?", help="without it: one straight step of 1 mm, the sharpest cone")
    arguments = parser.parse_args()
    kernel = route_kernel()
    route = ShowerTransport(kernel)
    tables, kernel = route.tables(), route.kernel
    zero = zero_frequency(tables.folded)
    fold, basis = tables.fold, route.config.basis
    if arguments.event is None:
        steps = replace(CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1e-3, beta=1.0).to_elements(
            step_m=1e-3), cone_model="spectral")
    else:
        with np.load(arguments.event, allow_pickle=True) as stored:
            steps = replace(G4Shower.from_rows(stored["tracks"]).elements, cone_model="spectral")
    sample = kernel.medium.sample(kernel.wavelength.wavelength_nm)
    max_phase = float(np.max(sample["phase_index"]))
    steps = steps.subset(steps.beta * max_phase > 1)
    steps = replace(steps, start_m=steps.start_m - np.average(steps.start_m, axis=0, weights=steps.coefficient0))
    oms = kernel.detector.positions_m
    centre = oms.mean(axis=0)
    efficiency = np.asarray(kernel.detector.spectral_weight(kernel.wavelength.wavelength_nm), float)
    weight_ratio = float(np.sum(fold.scale) / np.sum(fold.scale[list(fold.bands)]))
    attenuation = spectral_attenuation(kernel)
    own_axis = steps.coefficient0 @ steps.direction
    own_axis /= np.linalg.norm(own_axis)
    where, ratios = [], []
    for distance in DISTANCES_M:
        for direction in directions():
            # the rotation that takes the axis of the shower to the direction
            vertex = centre + np.array([distance, 0.0, 0.0])
            placed = turned(steps, own_axis, direction, vertex)
            frame = AxisFrame.of(placed.field(0, phase_index=max_phase))
            sources = ge2.node_sources(kernel, placed, basis=basis, fold=fold,
                                       omega_per_ns=kernel.config.omega_per_ns[:1], frame=frame)
            charge = ge2.apply_folded(
                zero, sources, receivers_m=oms, look_directions=-kernel.detector.orientations,
                alpha=kernel.acceptance()["alpha"], area_m2=kernel.detector.effective_area_m2,
                radial_window_m=kernel.config.radial_range_m)[0].real
            estimates = np.zeros((2, len(oms)))
            for band, item in zip(fold.bands, sources):
                channels = np.sqrt(4 * np.pi) * np.abs(item.channels[:, :, 0]) / efficiency[band]
                for row, photons in enumerate((channels[:, 0], channels.max(axis=1))):
                    estimates[row] += weight_ratio * radial_window_counts(
                        kernel, points_m=item.points_m(), photons=photons, receivers_m=oms,
                        radial_window_m=(0.0, 0.0), attenuation=attenuation,
                        efficiency=float(efficiency[band])).tail_pe / TAIL_MARGIN
            where.append(np.linalg.norm(oms - vertex, axis=1))
            ratios.append(charge / estimates)
    where, ratios = np.concatenate(where), np.concatenate(ratios, axis=1)
    print(f"{len(steps.length_m)} steps, {len(DISTANCES_M)} places, {DIRECTIONS} directions, {len(oms)} OMs")
    print("charge of the tables over the estimate with F = 1")
    print(f"{'distance, m':>12} {'pairs':>7}   monopole: largest  median   strongest: largest  median   negative")
    for low, high in zip(INTERVALS_M[:-1], INTERVALS_M[1:]):
        inside = (where >= low) & (where < high - 10.0 * (high == INTERVALS_M[-1]))
        if not inside.any():
            continue
        part = ratios[:, inside]
        print(f"{low:5.0f}-{high:<6.0f} {inside.sum():7d} {part[0].max():19.2f} {np.median(part[0]):7.2f} "
              f"{part[1].max():21.2f} {np.median(part[1]):7.2f} {np.mean(part[0] < 0):10.4f}")


def turned(steps, axis, direction, vertex):
    """The steps with their axis turned to ``direction`` and their centre at ``vertex``."""
    cross, cosine = np.cross(axis, direction), float(axis @ direction)
    if cosine < -1 + 1e-12:
        side = np.cross(axis, np.eye(3)[np.argmin(np.abs(axis))])
        side /= np.linalg.norm(side)
        rotation = 2 * np.outer(side, side) - np.eye(3)
    else:
        k = np.array([[0, -cross[2], cross[1]], [cross[2], 0, -cross[0]], [-cross[1], cross[0], 0]])
        rotation = np.eye(3) + k + k @ k / (1 + cosine)
    return replace(steps, start_m=steps.start_m @ rotation.T + vertex, direction=steps.direction @ rotation.T)


if __name__ == "__main__":
    main()
