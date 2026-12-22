"""What the phase function changes in the light of a point source, and how many Legendre terms it needs.

Writes the tables of ``docs/phase-functions.md`` ("The light at a point" and
"Legendre terms"). Usage, about one minute::

    python scripts/phase_function_light.py
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from scipy.special import eval_legendre

import lighthit as lh
from lighthit.green import exact_low_orders, multiple_scattering_spectrum, spatial_weights

#: Processes at once.
WORKERS = 5

ABSORPTION_PER_M = 0.02
SCATTERING_PER_M = 0.022
GROUP_INDEX = 1.37

PARTICLES = lh.FournierForand(particle_index=1.10, size_slope=3.5835)

#: The functions of the tables. The third one has the mean cosine of the particles.
FUNCTIONS = {
    "HG, g = 0.9": lh.HenyeyGreenstein(0.9),
    "FF, n = 1.10, slope 3.58": PARTICLES,
    "HG with the mean cosine of FF": lh.HenyeyGreenstein(PARTICLES.mean_cosine),
    "0.1 Rayleigh + 0.9 FF": lh.Mixture([lh.Rayleigh(), PARTICLES], shares=[0.1, 0.9]),
}
#: The functions of the second table.
DEGREE_FUNCTIONS = ("HG, g = 0.9", "FF, n = 1.10, slope 3.58")

#: Distance of the points from the source, m.
DISTANCE_M = 20.0
#: Angles of the points to a beam, degrees.
BEAM_ANGLES_DEG = (5.0, 60.0, 150.0)
#: Angles of the points to the axis of a Cherenkov cone, degrees, and the angle of the cone.
CONE_ANGLES_DEG = (90.0, 140.0)
CONE_DEG = 41.0
#: Midpoints on half of the cone for order 1 (the other half is its mirror image).
CONE_NODES = 200
#: Frequency of the flash row of the second table, rad/ns.
OMEGA_PER_NS = 0.3

#: Legendre degrees of the second table; the last one is the reference and serves the first table.
DEGREES = (96, 192, 384, 768)
#: Grid in k. The degree l is seen at the distance r only if k reaches l / r, here 768 / 20 m = 38.4 /m.
GRID = dict(spatial_degree=900, k_max_per_m=40.0, k_panel_per_m=0.1, k_order=10)

#: Track of the third table: its length and the step of the emission points, m.
TRACK_M = 120.0
TRACK_STEP_M = 0.5
#: Pairs of ``source_degree`` and ``scattering_degree``: the default of the tables first, the reference last.
TRACK_DEGREES = ((32, 96), (32, 384), (64, 96), (300, 384))

SOURCES = ("flash", *(f"beam, {angle:g} deg" for angle in BEAM_ANGLES_DEG),
           *(f"cone, {angle:g} deg" for angle in CONE_ANGLES_DEG))
FLASH_SPECTRUM = f"flash, {OMEGA_PER_NS} rad/ns"


def cone_cosines(angle_deg: float) -> np.ndarray:
    """Cosines between the direction to a point and the rays of the cone."""
    azimuth = (np.arange(CONE_NODES) + 0.5) * np.pi / CONE_NODES
    cone, angle = np.radians([CONE_DEG, angle_deg])
    return np.cos(cone) * np.cos(angle) + np.sin(cone) * np.sin(angle) * np.cos(azimuth)


def source_harmonics() -> np.ndarray:
    r"""Factor of every directed source at the degree l, shape (sources, spatial_degree + 1).

    :math:`P_\ell(\cos\theta)` for a beam. The mean over the rays of a cone is
    :math:`P_\ell(\cos\theta)\,P_\ell(\cos\theta_c)` by the addition theorem.
    """
    degrees = np.arange(GRID["spatial_degree"] + 1)
    cone = eval_legendre(degrees, np.cos(np.radians(CONE_DEG)))
    beams = [eval_legendre(degrees, np.cos(np.radians(angle))) for angle in BEAM_ANGLES_DEG]
    cones = [eval_legendre(degrees, np.cos(np.radians(angle))) * cone for angle in CONE_ANGLES_DEG]
    return np.array(beams + cones)


def order_one(medium: lh.Medium, cosines: np.ndarray) -> complex:
    """Charge of order 1, the mean over the rays with these cosines, 1/m2."""
    low = exact_low_orders(omega_per_ns=np.zeros(1), radius_m=np.full(len(cosines), DISTANCE_M),
                           cosine=cosines, medium=medium, photons=1.0)
    return complex(np.mean(low.first))


def light(case: tuple[str, int]) -> dict[str, tuple[complex, complex]]:
    """Orders 1 and >= 2 of every source for one function and one degree, 1/m2."""
    name, degree = case
    medium = lh.Medium(ABSORPTION_PER_M, SCATTERING_PER_M, phase_function=FUNCTIONS[name], group_index=GROUP_INDEX)
    settings = lh.SolverSettings(scattering_degree=degree, **GRID)

    # 1. a flash: the charge and one frequency
    flash = lh.PointGreenSolver(medium, settings).solve([0.0, OMEGA_PER_NS], [0.0, 0.0, DISTANCE_M], direction=None)
    result = {"flash": tuple(flash.components[0, 0, 1:]), FLASH_SPECTRUM: tuple(flash.components[1, 0, 1:])}

    # 2. order >= 2 of the directed sources: one set of spatial weights at the angle 0, times the harmonics
    quadrature = settings.quadrature()
    forward = spatial_weights(quadrature, radius_m=np.array([DISTANCE_M]), cosine=np.ones(1),
                              output_degree=settings.spatial_degree)
    weights = forward * source_harmonics()[:, None, :]
    higher = multiple_scattering_spectrum(omega_per_ns=np.zeros(1), quadrature=quadrature, weights=weights,
                                          medium=medium, settings=settings, output_degree=settings.spatial_degree)

    # 3. order 1 of the directed sources
    rays = [np.cos(np.radians([angle])) for angle in BEAM_ANGLES_DEG]
    rays += [cone_cosines(angle) for angle in CONE_ANGLES_DEG]
    first = [order_one(medium, cosines) for cosines in rays]
    result |= {source: (one, more) for source, one, more in zip(SOURCES[1:], first, higher.spectrum[0])}
    return result


def track_charges(name: str) -> np.ndarray:
    """Orders >= 2 of a straight Cherenkov track beside a point, 1/m2 per photon/m, for every pair of degrees.

    The track is :data:`TRACK_M` long, the point lies at :data:`DISTANCE_M`
    from its middle. The charge is linear in the spatial weights, so the
    weights of the emission points are summed first.
    """
    spatial_degree = TRACK_DEGREES[-1][0]
    grid = GRID | dict(spatial_degree=spatial_degree, k_max_per_m=spatial_degree / DISTANCE_M)
    quadrature = lh.SolverSettings(**grid).quadrature()
    cone = eval_legendre(np.arange(spatial_degree + 1), np.cos(np.radians(CONE_DEG)))
    along = np.arange(-TRACK_M / 2, TRACK_M / 2, TRACK_STEP_M) + TRACK_STEP_M / 2
    weights = 0.0
    for z_m in along:
        radius = np.hypot(DISTANCE_M, z_m)
        weights = weights + TRACK_STEP_M * cone * spatial_weights(
            quadrature, radius_m=np.array([radius]), cosine=np.array([-z_m / radius]), output_degree=spatial_degree)
    medium = lh.Medium(ABSORPTION_PER_M, SCATTERING_PER_M, phase_function=FUNCTIONS[name], group_index=GROUP_INDEX)
    charges = []
    for source_degree, scattering_degree in TRACK_DEGREES:
        settings = lh.SolverSettings(scattering_degree=scattering_degree, **grid)
        higher = multiple_scattering_spectrum(
            omega_per_ns=np.zeros(1), quadrature=quadrature, weights=weights[..., :source_degree + 1],
            medium=medium, settings=settings, output_degree=source_degree)
        charges.append(higher.spectrum[0, 0].real)
    return np.array(charges)


def track_table(charges: dict[str, np.ndarray]) -> None:
    """Change of the track charge from every pair of degrees to the last one."""
    print("track, source degree, L".ljust(48),
          "".join(f"{source}, {scattering}".rjust(12) for source, scattering in TRACK_DEGREES[:-1]))
    for name, values in charges.items():
        errors = np.abs(values[:-1] / values[-1] - 1)
        print(name.ljust(48), "".join(f"{100 * error:.2g} %".rjust(12) for error in errors))


def light_table(results: dict) -> None:
    """Charge of the orders 1 and >= 2; the rows after the first are ratios to it."""
    print("function".ljust(32), "".join(source.rjust(21) for source in SOURCES))
    first = results[DEGREE_FUNCTIONS[0], DEGREES[-1]]
    for name in FUNCTIONS:
        row = results[name, DEGREES[-1]]
        cells = []
        for source in SOURCES:
            order1, higher = np.real(row[source])
            if row is not first:
                order1, higher = np.real(row[source]) / np.real(first[source])
            cells.append(f"{order1:.3g} + {higher:.3g}" if row is first else f"{order1:.3f}, {higher:.3f}")
        print(name.ljust(32), "".join(cell.rjust(21) for cell in cells))


def degree_table(results: dict) -> None:
    """Change of order >= 2 from every degree to the last one."""
    print("function, source".ljust(48), "".join(f"L = {degree}".rjust(12) for degree in DEGREES[:-1]))
    for name in DEGREE_FUNCTIONS:
        for source in (FLASH_SPECTRUM, *SOURCES):
            values = np.array([results[name, degree][source][1] for degree in DEGREES])
            errors = np.abs(values[:-1] / values[-1] - 1)
            print(f"{name}, {source}".ljust(48), "".join(f"{100 * error:.2g} %".rjust(12) for error in errors))


if __name__ == "__main__":
    cases = [(name, degree) for name in DEGREE_FUNCTIONS for degree in DEGREES]
    cases += [(name, DEGREES[-1]) for name in FUNCTIONS if name not in DEGREE_FUNCTIONS]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        tracks = {name: pool.submit(track_charges, name) for name in DEGREE_FUNCTIONS}
        solution = dict(zip(cases, pool.map(light, cases)))
        tracks = {name: charge.result() for name, charge in tracks.items()}
    light_table(solution)
    print()
    degree_table(solution)
    print()
    track_table(tracks)
