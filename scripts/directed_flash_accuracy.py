#!/usr/bin/env python
r"""Accuracy and speed of the directed flash (lighthit.directed_flash).

The numbers of ``docs/directed-flash.md`` and of the laser chapter of the
book come from here. Every section runs on its own:

    python scripts/directed_flash_accuracy.py nodes
    python scripts/directed_flash_accuracy.py direct
    python scripts/directed_flash_accuracy.py isotropic --laser ISOTROPIC_TABLE
    python scripts/directed_flash_accuracy.py harmonics --directed DIRECTED_TABLE
    python scripts/directed_flash_accuracy.py orders --laser ISOTROPIC_TABLE --directed DIRECTED_TABLE
    python scripts/directed_flash_accuracy.py mc --directed DIRECTED_TABLE
    python scripts/directed_flash_accuracy.py near --directed DIRECTED_TABLE
    python scripts/directed_flash_accuracy.py time --directed DIRECTED_TABLE

``LIGHTHIT_DATA`` names the data bundle; its model gives the water and the
OMs. The tables are directories of ``tools/tables/build_glass_laser.py`` for
the same model: the isotropic one and one with ``--source-degree``.

* ``nodes``: order 1 against a quadrature three times finer in every angle.
* ``direct``: order 0 against four times finer rings and azimuths.
* ``isotropic``: order 1 of the isotropic law against the glass table, charge and spectrum.
* ``harmonics``: orders >= 2 with the source harmonics cut at 32 and 48.
* ``orders``: orders >= 2 of the isotropic law, 65 frequencies against 321.
* ``mc``: orders 1 and >= 2 against a photon Monte Carlo written for this
  script, which shares no code with the solver.
* ``near``: orders >= 2 of a near OM that faces the laser or looks away, against
  a Monte Carlo of whole glass spheres. Needs only the zero frequency of the
  table (``build_glass_laser.py --frequencies 1``).
* ``time``: seconds of one flash on the whole detector.
"""
from __future__ import annotations

import argparse
import math
from dataclasses import replace
from time import perf_counter

import numpy as np
from numba import njit, prange

import lighthit as lh
from flash_tables_mc import BATCHES, NEAR_CUT, isotropic, mean_and_error, scattered, sphere_centres
from lighthit._directed_flash_numba import FlashReceivers
from lighthit._flash_receiver import DirectedBrightness, direct_nodes, first_entry_contraction
from lighthit.directed_flash import (direct_light, flash_nodes, flash_receivers, multiple_light, one_cell_source,
                                     order1_light, transport_directed_flash)
from lighthit.event import laser_kernel
from lighthit.prompt import acceptance_polynomial

#: Distances from the source to the OM, m.
DISTANCES_M = (3.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0)

#: Angles between the axis of the source and the direction to the OM, degrees.
AXIS_ANGLES_DEG = (0.0, 10.0, 45.0, 90.0, 135.0, 180.0)

#: Cosines between the look of the OM and the direction from the source: towards it, across, away.
LOOKS = (1.0, 0.0, -1.0)

#: Azimuth of the look from the plane of the axis, rad: a value without symmetry.
LOOK_AZIMUTH_RAD = 0.7


def emission_laws() -> dict:
    """The laws of the tables: broad, with an edge, with a sharp spot, narrow."""
    return {"isotropic": lh.HenyeyGreenstein(0.0), "matte": lh.LambertianEmission(),
            "disc 60": lh.EmissionTable((0.0, 60.0, 60.1, 180.0), (1.0, 1.0, 0.0, 0.0)),
            "gauss 15": lh.GaussianEmission(15.0), "gauss 5": lh.GaussianEmission(5.0),
            "gauss 2": lh.GaussianEmission(2.0)}


def receivers_on_grid(kernel, distances_m, axis_angles_deg, looks) -> FlashReceivers:
    """All combinations of a distance, an angle to the axis and a look, in this order."""
    distance, angle, look = (values.ravel() for values in np.meshgrid(distances_m, axis_angles_deg, looks,
                                                                     indexing="ij"))
    return FlashReceivers(distance_m=distance, axis_angle_rad=np.radians(angle), look_along=look,
                          look_across=np.sqrt(1 - look**2), look_azimuth_rad=np.full(len(look), LOOK_AZIMUTH_RAD),
                          acceptance=np.ascontiguousarray(acceptance_polynomial(kernel.acceptance()["alpha"])),
                          radius_m=float(kernel.receiver_contract()["radius_m"]))


def open_kernel(model, directory):
    """The laser kernel on a table."""
    return laser_kernel(model.medium, model.detector, cache_directory=directory)


def table_wavelength_nm(directory) -> float:
    """The wavelength of a laser table."""
    import json
    from pathlib import Path
    return float(json.loads((Path(directory) / "laser-data.json").read_text())["wavelength_nm"][0])


def order1_on_grid(kernel, medium, law, *, refine=1, distances_m=DISTANCES_M, looks=LOOKS):
    """Order 1 on the grid of OMs, shape (distance, angle, look)."""
    receivers = receivers_on_grid(kernel, distances_m, AXIS_ANGLES_DEG, looks)
    light = order1_light(receivers, law, medium, edges_ns=kernel.config.relative_time_edges_ns,
                         origins_ns=receivers.distance_m / medium.speed_m_per_ns, nodes=flash_nodes(refine))
    shape = (len(distances_m), len(AXIS_ANGLES_DEG), len(looks))
    return light.charge_per_m2.reshape(shape), light.bins_per_m2.reshape(*shape, -1)


def section_nodes(kernel, medium):
    """Order 1: default quadrature against three times finer."""
    print("law         charge: median, largest   bins (L1): median, largest")
    for name, law in emission_laws().items():
        charge, bins = order1_on_grid(kernel, medium, law)
        fine_charge, fine_bins = order1_on_grid(kernel, medium, law, refine=3)
        error = np.abs(charge / fine_charge - 1)
        bin_error = np.abs(bins - fine_bins).sum(axis=-1) / fine_bins.sum(axis=-1)
        print(f"{name:10s}  {np.median(error):.1e}  {error.max():.1e}        "
              f"{np.median(bin_error):.1e}  {bin_error.max():.1e}")


def section_direct(kernel, medium):
    """Order 0: default rings and azimuths against four times finer."""
    acceptance = kernel.detector.angular_acceptance
    print("law         largest error of the direct charge at 3, 10, 50 m over the brightest direction")
    for name, law in emission_laws().items():
        errors = []
        for distance_m in (3.0, 10.0, 50.0):
            receivers = receivers_on_grid(kernel, (distance_m,), AXIS_ANGLES_DEG, LOOKS)
            brightness = DirectedBrightness(law=law, axis_cosine=np.cos(receivers.axis_angle_rad),
                                            axis_azimuth_rad=receivers.look_azimuth_rad)
            charges = []
            for refine in (1, 4):
                nodes = direct_nodes(receivers.distance_m, receivers.look_along, radius_m=receivers.radius_m,
                                     acceptance=acceptance, polar_nodes=24 * refine, azimuth_nodes=16 * refine,
                                     brightness=brightness)
                charges.append((nodes.weights * np.exp(-medium.extinction_per_m * nodes.paths_m)).sum(axis=1))
            errors.append(np.max(np.abs(charges[0] - charges[1])) / charges[1].max())
        print(f"{name:10s}  " + "  ".join(f"{error:.1e}" for error in errors))


def section_isotropic(model, medium, directory):
    """Order 1 of the isotropic law against the glass table of the isotropic flash, in charge and in time.

    The table is a spectrum up to 1.2 rad/ns, damped at the end by the taper of
    its integral over k. The time is compared as spectra up to 0.6 rad/ns:
    that of order 1 is summed from bins of 0.05 ns.
    """
    isotropic = open_kernel(model, directory)
    table = isotropic.directional_cache_for(table_wavelength_nm(directory))
    omega = isotropic.config.omega_per_ns[:161:10]
    receivers = receivers_on_grid(isotropic, DISTANCES_M, (0.0,), LOOKS)
    edges_ns = np.arange(-5.0, 1000.0, 0.05)
    light = order1_light(receivers, lh.HenyeyGreenstein(0.0), medium, edges_ns=edges_ns,
                         origins_ns=receivers.distance_m / medium.speed_m_per_ns)
    middle_ns = 0.5 * (edges_ns[1:] + edges_ns[:-1])
    spectrum = np.exp(1j * omega[:, None] * middle_ns) @ light.bins_per_m2.T
    flight = np.exp(-1j * omega[:, None] * receivers.distance_m / medium.speed_m_per_ns)
    want = first_entry_contraction(table, receivers.distance_m, receivers.look_along,
                                   isotropic.acceptance()["alpha"])[:161:10, :, 0] * flight
    charge_error = (light.charge_per_m2 / want[0].real - 1).reshape(-1, len(LOOKS))
    time_error = (np.abs(spectrum - want).max(axis=0) / want[0].real).reshape(-1, len(LOOKS))
    print("r, m   order 1 over the table - 1 for the looks 1, 0, -1     largest error of the spectrum over the charge")
    for i, distance_m in enumerate(DISTANCES_M):
        print(f"{distance_m:5.0f}  " + "  ".join(f"{value:+.1e}" for value in charge_error[i]) + "        "
              + "  ".join(f"{value:.1e}" for value in time_error[i]))


def multiple_on_grid(kernel, wavelength_nm, law, *, degree=None, distances_m=DISTANCES_M[1:]):
    """Orders >= 2 at zero frequency on the grid of angles, looks across, (distance, angle), 1/m^2."""
    from lighthit._directional_numba import ORDER_GE2, PreparedDirectionalKernel
    table = kernel.directional_cache_for(wavelength_nm)
    prepared = PreparedDirectionalKernel.from_cache(table, degree=degree, frequency_indices=[0])
    distance, angle = (values.ravel() for values in np.meshgrid(distances_m, np.radians(AXIS_ANGLES_DEG),
                                                               indexing="ij"))
    line = np.stack([np.sin(angle), np.zeros(len(angle)), np.cos(angle)], axis=1)
    laser = lh.DirectedFlash([0.0, 0.0, 0.0], 1.0, wavelength_nm, axis=[0.0, 0.0, 1.0], emission=law)
    source = one_cell_source(laser, degree=prepared.degree, frequencies=1)
    light = prepared.apply(source, distance[:, None] * line, line, kernel.acceptance()["alpha"],
                           source_omega_per_ns=[0.0], ge2_only=True)
    return light[0, :, ORDER_GE2].real.reshape(len(distances_m), -1)


def section_harmonics(kernel, wavelength_nm):
    """Orders >= 2 with fewer source harmonics."""
    print("law         largest change of the orders >= 2 with L = 32, L = 48, per angle to the axis",
          *(f"{angle:.0f}" for angle in AXIS_ANGLES_DEG))
    for name, law in emission_laws().items():
        full = multiple_on_grid(kernel, wavelength_nm, law)
        for degree in (32, 48):
            change = np.abs(multiple_on_grid(kernel, wavelength_nm, law, degree=degree) / full - 1).max(axis=0)
            print(f"{name:10s}  {degree}  " + "  ".join(f"{value:.1e}" for value in change))


def section_orders(model, laser_directory, directed_directory):
    """Orders >= 2 of an isotropic flash from the directed table against the isotropic one."""
    wavelength_nm = table_wavelength_nm(directed_directory)
    position_m = model.detector.positions_m.mean(axis=0) + np.array([20.0, 0.0, 0.0])
    ball = lh.IsotropicFlash.monochromatic(position_m, 1.0, wavelength_nm)
    laser = lh.DirectedFlash(position_m, 1.0, wavelength_nm, axis=[0.0, 0.0, 1.0], emission=lh.HenyeyGreenstein(0.0))
    want = open_kernel(model, laser_directory).transport(ball)
    got = open_kernel(model, directed_directory).transport(laser)
    distance_m = np.linalg.norm(model.detector.positions_m - position_m, axis=1)
    charge_error = np.abs(got.charge_components_pe / want.charge_components_pe - 1)
    difference = np.abs(got.components_pe[:, :, 2] - want.components_pe[:, :, 2]).sum(axis=1)
    bin_error = difference / want.charge_components_pe[:, 2]
    print("distance, m   OMs   charge of orders 0, 1, >= 2: median   largest   >= 2 bins, L1: median, largest")
    for low, high in ((0, 30), (30, 60), (60, 100), (100, 200), (200, 300)):
        chosen = (distance_m >= low) & (distance_m < high)
        if np.any(chosen):
            print(f"{low:3d}-{high:3d}  {chosen.sum():4d}  ", np.median(charge_error[chosen], axis=0),
                  charge_error[chosen].max(axis=0), f"{np.median(bin_error[chosen]):.1e} {bin_error[chosen].max():.1e}")


# --- the photon Monte Carlo ----------------------------------------------------

#: Nodes of the angular laws in the Monte Carlo.
MC_NODES = 20001

#: Largest number of scatterings followed.
MC_SCATTERINGS = 30

#: Share of the turns drawn from the phase function; the others are drawn
#: uniformly over the sphere and carry the ratio of the densities as a weight.
MC_PEAKED_SHARE = 0.7

MC_BATCHES = 64


@njit(cache=True)
def _turned(direction, cosine, azimuth):
    """A unit vector at an angle to ``direction``."""
    sine = math.sqrt(max(0.0, 1.0 - cosine * cosine))
    if abs(direction[2]) < 0.9:
        first = np.array([direction[1], -direction[0], 0.0])
    else:
        first = np.array([0.0, direction[2], -direction[1]])
    first /= math.sqrt(first @ first)
    second = np.cross(direction, first)
    return cosine * direction + sine * (math.cos(azimuth) * first + math.sin(azimuth) * second)


@njit(cache=True)
def _drawn_cosine(share):
    """Cosine of a random angle; ``share`` is the share of the light within the angles of a uniform grid."""
    draw = np.random.random()
    node = np.searchsorted(share, draw, side="right") - 1
    step = node + (draw - share[node]) / (share[node + 1] - share[node])
    return math.cos(step * math.pi / (len(share) - 1))


#: Step between the scored points of a path, m.
MC_STEP_M = 1.0

#: Half-width of the shells in distance over the distance.
MC_HALF_SHELL = 0.1

#: Bins in the angle to the axis, deg.
MC_RINGS_DEG = ((0.0, 3.0), (5.0, 15.0), (40.0, 50.0), (85.0, 95.0), (130.0, 140.0))


#: Glass sphere of the comparison at a point, m.
POINT_RADIUS_M = 1e-3


@njit(parallel=True, cache=True)
def photon_mc(photons, distances_m, rings_rad, look_along, acceptance, *, emitted_share, turned_share, density,
              scattering, absorption, seed):
    """Accepted light of orders 1 and >= 2 per photon, 1/m^2, (batch, distance, angle, 2).

    The fluence is the length of the paths in a volume over the volume. The
    volumes are rings about the axis of the laser: a shell in the distance
    times a bin in the angle to the axis. A path is scored at points one step
    apart, the first at a random share of the step. The OM at a point looks at
    the angle arccos(look_along) to the line from the laser, across the plane
    of this line and the axis.
    """
    grid = len(density) - 1
    result = np.zeros((MC_BATCHES, len(distances_m), len(rings_rad), 2))
    farthest_m = distances_m[-1] * (1 + MC_HALF_SHELL)
    look_across = math.sqrt(1.0 - look_along**2)
    for batch in prange(MC_BATCHES):
        np.random.seed(seed + batch)
        for _ in range(photons):
            cosine = _drawn_cosine(emitted_share)
            direction = _turned(np.array([0.0, 0.0, 1.0]), cosine, 2 * math.pi * np.random.random())
            position = np.zeros(3)
            weight = 1.0
            for order in range(MC_SCATTERINGS):
                flight = -math.log(1.0 - np.random.random()) / scattering
                along = MC_STEP_M * np.random.random()
                while order > 0 and along < flight:
                    x = position[0] + along * direction[0]
                    y = position[1] + along * direction[1]
                    z = position[2] + along * direction[2]
                    distance = math.sqrt(x * x + y * y + z * z)
                    leaving = x * direction[0] + y * direction[1] + z * direction[2] > 0
                    if distance > farthest_m and leaving:
                        break
                    for i in range(len(distances_m)):
                        if abs(distance - distances_m[i]) > MC_HALF_SHELL * distances_m[i]:
                            continue
                        angle = math.acos(z / distance)
                        for j in range(len(rings_rad)):
                            if not rings_rad[j, 0] <= angle < rings_rad[j, 1]:
                                continue
                            # the look has the part look_along on the line and look_across on axis x line
                            across = math.sqrt(x * x + y * y)
                            on_line = (x * direction[0] + y * direction[1] + z * direction[2]) / distance
                            on_side = (x * direction[1] - y * direction[0]) / across
                            arrival = look_along * on_line + look_across * on_side
                            accepted = 0.0
                            for k in range(len(acceptance) - 1, -1, -1):
                                accepted = accepted * arrival + acceptance[k]
                            result[batch, i, j, min(order, 2) - 1] += (weight * math.exp(-absorption * along)
                                                                       * accepted * MC_STEP_M)
                    along += MC_STEP_M
                # the next scattering
                position += flight * direction
                weight *= math.exp(-absorption * flight)
                if np.random.random() < MC_PEAKED_SHARE:
                    cosine = _drawn_cosine(turned_share)
                else:
                    cosine = 2 * np.random.random() - 1
                node = min(int(math.acos(cosine) / math.pi * grid), grid - 1)
                peaked = density[node] * 4 * math.pi
                weight *= peaked / (MC_PEAKED_SHARE * peaked + 1 - MC_PEAKED_SHARE)
                direction = _turned(direction, cosine, 2 * math.pi * np.random.random())
                if weight < 1e-7:
                    break
    for i in range(len(distances_m)):
        shell = ((1 + MC_HALF_SHELL)**3 - (1 - MC_HALF_SHELL)**3) / 3 * distances_m[i]**3
        for j in range(len(rings_rad)):
            ring = math.cos(rings_rad[j, 0]) - math.cos(rings_rad[j, 1])
            result[:, i, j] /= photons * 2 * math.pi * shell * ring
    return result


def _share_within(law):
    """Share of the light within an angle, on a uniform grid from 0 to pi."""
    angle = np.linspace(0.0, np.pi, 40 * MC_NODES)
    light = law.density(angle) * np.sin(angle)
    inside = np.append(0.0, np.cumsum(0.5 * (light[1:] + light[:-1])))
    return inside / inside[-1]


def section_mc(kernel, medium, wavelength_nm, photons):
    """Orders 1 and >= 2 against the Monte Carlo, both averaged over the same rings.

    The Monte Carlo counts light at a point. Order 1 is therefore also given
    for a glass sphere of 1 mm; the table of the orders >= 2 has the sphere of
    the OM built in.
    """
    distances_m, rings_rad, look_along = np.array([10.0, 40.0, 100.0]), np.radians(MC_RINGS_DEG), 0.6
    # Gauss nodes of a ring in r^3 and in the cosine of the angle
    x, x_weight = np.polynomial.legendre.leggauss(5)
    low, high = (1 - MC_HALF_SHELL)**3, (1 + MC_HALF_SHELL)**3
    shell = np.cbrt(0.5 * (high + low) + 0.5 * (high - low) * x)
    near, far = np.cos(rings_rad).T
    cosine = 0.5 * (near + far)[:, None] + 0.5 * (near - far)[:, None] * x
    # OMs: (distance, angle, node in r, node in the cosine)
    distance, _, _ = np.broadcast_arrays((distances_m[:, None] * shell)[:, None, :, None], cosine[None, :, None, :], 0)
    cosine = np.broadcast_to(cosine[None, :, None, :], distance.shape)
    line = np.stack([np.sqrt(1 - cosine**2), np.zeros(cosine.shape), cosine], axis=-1).reshape(-1, 3)
    centres_m = distance.reshape(-1, 1) * line
    looks = look_along * line + np.sqrt(1 - look_along**2) * np.array([0.0, 1.0, 0.0])
    area_m2 = float(np.ravel(kernel.detector.effective_area_m2)[0])
    oms = lh.DetectorArray(positions_m=centres_m, orientations=-looks, effective_area_m2=area_m2,
                           angular_acceptance=kernel.detector.angular_acceptance,
                           spectral_efficiency=kernel.detector.spectral_efficiency,
                           receiver_surface=lh.SphereSurface(float(kernel.receiver_contract()["radius_m"])))
    observer = lh.TransportKernel(kernel.medium, oms, kernel.config)
    grid = np.linspace(0.0, np.pi, MC_NODES)
    middle = 0.5 * (grid[1:] + grid[:-1])
    density = np.append(medium.phase_function.density(middle), 0.0)
    print("LightHit/MC - 1 and the error of the MC")
    print("r, m  ring, deg   order 1          >= 2             share of >= 2   order 1 at a point")
    for name in ("matte", "gauss 15", "gauss 5", "gauss 2"):
        law = emission_laws()[name]
        light = photon_mc(photons, distances_m, rings_rad, look_along,
                          acceptance_polynomial(kernel.acceptance()["alpha"]),
                          emitted_share=_share_within(law),
                          turned_share=_share_within(medium.phase_function), density=density,
                          scattering=medium.scattering_per_m, absorption=medium.absorption_per_m, seed=11)
        mean = light.mean(axis=0)
        error = light.std(axis=0, ddof=1) / math.sqrt(MC_BATCHES) / mean
        laser = lh.DirectedFlash([0.0, 0.0, 0.0], 1.0, wavelength_nm, axis=[0.0, 0.0, 1.0], emission=law)
        charge = transport_directed_flash(observer, laser).charge_components_pe / area_m2
        charge = charge / oms.spectral_weight(wavelength_nm)
        receivers = flash_receivers(observer, laser)._replace(radius_m=POINT_RADIUS_M)
        point = order1_light(receivers, law, medium, edges_ns=kernel.config.relative_time_edges_ns,
                             origins_ns=receivers.distance_m / medium.speed_m_per_ns).charge_per_m2
        charge = np.column_stack((charge, point))
        want = np.einsum("dapqo,p,q->dao", charge.reshape(*distance.shape, 4), 0.5 * x_weight, 0.5 * x_weight)
        ratio = want[..., 1:3] / mean - 1
        point_ratio = want[..., 3] / mean[..., 0] - 1
        print(name)
        for i, j in np.ndindex(len(distances_m), len(rings_rad)):
            ring = f"{MC_RINGS_DEG[j][0]:4.0f}-{MC_RINGS_DEG[j][1]:3.0f}"
            print(f"  {distances_m[i]:4.0f} {ring}  {ratio[i, j, 0]:+.4f} {error[i, j, 0]:.4f}"
                  f"      {ratio[i, j, 1]:+.4f} {error[i, j, 1]:.4f}      {want[i, j, 2] / want[i, j, :3].sum():.2f}"
                  f"      {point_ratio[i, j]:+.4f}")


#: Distances of the comparison with whole spheres, m.
NEAR_M = (3.05, 5.0, 10.0)

#: Bins in the angle between the first direction of a photon and the direction to the OM.
START_BINS = 180


@njit(parallel=True)
def photons_into_spheres(photons, medium, polynomial, centres_m, distance_m, glass_m):
    """Accepted light of the orders >= 2 per photon and m^2, (batch, look, angle of the start).

    The photons start isotropically. The angle between the first direction and
    the direction to the OM is kept, so one run serves every law and axis. An
    OM is alone in the water, and only the first entry of a photon counts.
    """
    scattering, absorption, g = medium
    result = np.zeros((BATCHES, 2, START_BINS))
    for batch in prange(BATCHES):
        np.random.seed(77 + batch)
        entered = np.zeros(len(centres_m), np.int64)
        for photon in range(1, photons + 1):
            x = y = z = path_m = 0.0
            ux, uy, uz = isotropic()
            start = ux, uy, uz
            order = 0
            while path_m * absorption < NEAR_CUT:
                flight_m = -math.log(1.0 - np.random.random()) / scattering
                for j in range(len(centres_m)):
                    dx, dy, dz = centres_m[j, 0] - x, centres_m[j, 1] - y, centres_m[j, 2] - z
                    along = dx * ux + dy * uy + dz * uz
                    if along <= 0 or entered[j] == photon:
                        continue
                    chord2 = glass_m**2 - (dx * dx + dy * dy + dz * dz - along * along)
                    if chord2 <= 0:
                        continue
                    entry_m = along - math.sqrt(chord2)
                    if entry_m <= 0 or entry_m > flight_m:
                        continue
                    entered[j] = photon
                    if order < 2:
                        continue
                    nx, ny, nz = centres_m[j] / distance_m
                    arrival = nx * ux + ny * uy + nz * uz
                    angle = math.acos(min(1.0, max(-1.0, nx * start[0] + ny * start[1] + nz * start[2])))
                    node = min(START_BINS - 1, int(angle / math.pi * START_BINS))
                    for look in range(2):
                        accepted = 0.0
                        for k in range(len(polynomial) - 1, -1, -1):
                            accepted = accepted * (1 - 2 * look) * arrival + polynomial[k]
                        result[batch, look, node] += math.exp(-absorption * (path_m + entry_m)) * accepted
                path_m += flight_m
                x, y, z = x + flight_m * ux, y + flight_m * uy, z + flight_m * uz
                order += 1
                ux, uy, uz = scattered(ux, uy, uz, g)
    return result / photons / len(centres_m) / (math.pi * glass_m**2)


def section_near(kernel, medium, wavelength_nm, photons):
    """Orders >= 2 at the glass of near OMs against the Monte Carlo of whole spheres."""
    from lighthit._directional_numba import ORDER_GE2, PreparedDirectionalKernel
    prepared = PreparedDirectionalKernel.from_cache(kernel.directional_cache_for(wavelength_nm), frequency_indices=[0])
    alpha, glass_m = kernel.acceptance()["alpha"], float(kernel.receiver_contract()["radius_m"])
    start = (np.arange(START_BINS) + 0.5) * np.pi / START_BINS
    azimuth = (np.arange(64) + 0.5) * np.pi / 64
    print("LightHit/MC - 1 of the orders >= 2 and the error of the MC, %")
    print("law         r, m   angle to the axis   the OM faces the laser   looks away")
    for distance_m in NEAR_M:
        light = photons_into_spheres(photons, (medium.scattering_per_m, medium.absorption_per_m, medium.g),
                                     acceptance_polynomial(alpha), sphere_centres(distance_m), distance_m, glass_m)
        for name, angle_deg in ((name, angle) for name in ("isotropic", "matte", "gauss 15")
                                for angle in ((0.0,) if name == "isotropic" else (0.0, 45.0, 90.0))):
            law, angle = emission_laws()[name], np.radians(angle_deg)
            # the law at the start of the photon, averaged over the azimuth about the direction to the OM
            cosine = (np.cos(angle) * np.cos(start)[:, None]
                      + np.sin(angle) * np.sin(start)[:, None] * np.cos(azimuth))
            weight = 4 * np.pi * law.density(np.arccos(np.clip(cosine, -1, 1))).mean(axis=1)
            mean, error = mean_and_error((light * weight).sum(axis=-1))
            line = np.array([[np.sin(angle), 0.0, np.cos(angle)]])
            laser = lh.DirectedFlash([0.0, 0.0, 0.0], 1.0, wavelength_nm, axis=[0.0, 0.0, 1.0], emission=law)
            source = one_cell_source(laser, degree=prepared.degree, frequencies=1)
            table = np.array([prepared.apply(source, distance_m * line, look * line, alpha, source_omega_per_ns=[0.0],
                                             ge2_only=True)[0, 0, ORDER_GE2].real for look in (1.0, -1.0)])
            print(f"{name:10s} {distance_m:5.2f}  {angle_deg:3.0f}   " + "   ".join(
                f"{100 * (value / m - 1):+6.2f} +- {100 * e / m:.2f}" for value, m, e in zip(table, mean, error)),
                flush=True)


def section_time(kernel, medium, wavelength_nm):
    """Seconds of a flash on the whole detector: the first one and the best of five."""
    position_m = kernel.detector.positions_m.mean(axis=0) + np.array([20.0, 0.0, 0.0])
    print(len(kernel.detector), "OMs")
    for name, law in emission_laws().items():
        laser = lh.DirectedFlash(position_m, 1e8, wavelength_nm, axis=[0.3, 0.0, 1.0], emission=law)
        began = perf_counter()
        transport_directed_flash(kernel, laser)
        first_s = perf_counter() - began
        receivers = flash_receivers(kernel, laser)
        flight_ns = receivers.distance_m / medium.speed_m_per_ns
        steps = {"all": lambda: transport_directed_flash(kernel, laser),
                 "order 0": lambda: direct_light(kernel, laser, receivers),
                 "order 1": lambda: order1_light(receivers, law, medium, edges_ns=kernel.config.relative_time_edges_ns,
                                                 origins_ns=flight_ns),
                 "orders >= 2": lambda: multiple_light(kernel, laser, receivers)}
        times = {}
        for step, call in steps.items():
            runs = []
            for _ in range(5):
                began = perf_counter()
                call()
                runs.append(perf_counter() - began)
            times[step] = min(runs)
        print(f"{name:10s} first {first_s:.2f} s  " + "  ".join(f"{step} {1e3 * value:.1f} ms"
                                                              for step, value in times.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("section", choices=("nodes", "direct", "isotropic", "harmonics", "orders", "mc", "near",
                                            "time"))
    parser.add_argument("--laser", help="table of the isotropic flash")
    parser.add_argument("--directed", help="table with source harmonics")
    parser.add_argument("--wavelength", type=float, default=450.0, help="nm, for nodes and direct")
    parser.add_argument("--photons", type=int, default=20000, help="Monte Carlo photons per batch")
    args = parser.parse_args()

    model = lh.Detector.open().model
    if args.section in ("nodes", "direct"):
        kernel = laser_kernel(model.medium, model.detector, cache_directory=None, cache_policy="build")
        medium = model.medium.band(args.wavelength)
        {"nodes": section_nodes, "direct": section_direct}[args.section](kernel, medium)
    elif args.section == "isotropic":
        section_isotropic(model, model.medium.band(table_wavelength_nm(args.laser)), args.laser)
    elif args.section == "orders":
        section_orders(model, args.laser, args.directed)
    else:
        wavelength_nm = table_wavelength_nm(args.directed)
        kernel = open_kernel(model, args.directed)
        medium = model.medium.band(wavelength_nm)
        if args.section == "harmonics":
            section_harmonics(kernel, wavelength_nm)
        elif args.section == "mc":
            section_mc(kernel, medium, wavelength_nm, args.photons)
        elif args.section == "near":
            section_near(kernel, medium, wavelength_nm, args.photons)
        else:
            section_time(kernel, medium, wavelength_nm)


if __name__ == "__main__":
    main()
