#!/usr/bin/env python
r"""Order 1 and order >=2 of the RTE tables against a photon Monte Carlo.

    python scripts/flash_tables_mc.py BUNDLE [--wavelength NM] [--blind]
        [--near-photons N] [--far-photons N]

Why
---
The order >=2 of every route is read from ``tables/rte-cache``. This script
checks these tables with a calculation that shares no code with the solver:
photons of an isotropic flash are followed one by one in the same water.
It shows errors of the wave-number grid (far OMs), of the glass vertex (near
OMs that look away) and of the frequency grid (late light).

Notation
--------
===================================  ====================  =====  =====================================
symbol                               code                  unit   meaning
===================================  ====================  =====  =====================================
:math:`r`                            ``radius_m``          m      flash to the centre of the OM
:math:`R`                            ``glass_m``           m      radius of the glass sphere
:math:`c`                            ``look``              1      cosine between OM axis and the flash
:math:`a(x)`                         ``polynomial``        1      angular acceptance :math:`\sum_k a_k x^k`
:math:`\alpha_\ell`                  ``alpha``             1      its Legendre coefficients
:math:`s`                            ``path_m``            m      path of the photon
:math:`t`                            ``time_ns``           ns     :math:`(s - r)/v`, after the front
===================================  ====================  =====  =====================================

Method
------
1. A photon starts at the flash in a random direction, flies free paths of mean
   :math:`1/\mu_s` and turns by the Henyey-Greenstein law. Absorption is a
   weight :math:`e^{-\mu_a s}`.
2. Near OMs (:func:`near_spheres`): ``SPHERES`` spheres cover the directions at one
   :math:`r`. Each is alone in the water and counts the first entry of a photon.
3. Far OMs (:func:`far_shells`): on every flight an entry point is drawn on the
   sphere with the cosine law about the ray. The centre of the entered sphere
   then moves along the flight, and the path of the centre inside the shell
   :math:`r(1 \pm 0.02)` is the estimate. Entries after the first are not removed:
   far from the flash their share is :math:`O(R^2)` of a scattering length.
4. The angular acceptance is that of the OMs of the bundle, a polynomial of any
   degree (:meth:`lighthit.TransportKernel.acceptance`); ``--blind`` takes
   :math:`((1 + x)/2)^2`, which sees nothing from behind.
5. The tables give the same quantity per photon and :math:`\pi R^2`
   (:func:`lighthit._flash_receiver.first_entry_contraction`). Printed are the
   ratios of the charge and the shares of order >=2 later than 50 to 300 ns, up to
   the end of the readout at 750 ns.

The cut of the spectrum at 1.2 rad/ns leaves ringing in the table readout: the
shares of late light move by up to 0.2 % of the charge at 30 m and by less than
0.1 % from 100 m on (example water, 452 nm, 2026-12-25). With the default numbers of
photons one wavelength took 56 s on 12 threads (Linux, 2026-12-23).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numba as nb
import numpy as np

from lighthit import KernelConfig, TransportKernel, load_model
from lighthit._flash_receiver import first_entry_contraction
from lighthit.directional import DirectionalCache
from lighthit.prompt import acceptance_polynomial
from lighthit.readout import READOUT_PER_NS, readout_bins

#: Distances of the two estimates, m.
NEAR_M = (3.05, 5.0, 10.0, 20.0)
FAR_M = (30.0, 100.0, 200.0, 250.0, 280.0, 293.0)
#: Spheres at one near distance.
SPHERES = 200
#: Relative half width of a far shell.
SHELL = 0.02
#: Independent batches; their spread is the error of the mean.
BATCHES = 56
#: Absorption lengths after which a photon is dropped: near, far (the far shells lie at up to 13).
NEAR_CUT, FAR_CUT = 12.0, 32.0
#: Start, width (ns) and number of the time bins of the far estimate.
TIME_START_NS, TIME_STEP_NS, TIME_BINS = -5.0, 5.0, 151
#: Late light is compared after these times, ns.
LATE_NS = (50.0, 100.0, 150.0, 300.0)
#: Bins of the table readout, ns after the front.
EDGES_NS = np.arange(-60.0, 750.1, 5.0)
#: Legendre coefficients :math:`\alpha_\ell` of :math:`((1 + x)/2)^2 = P_0/3 + P_1/2 + P_2/6`.
BLIND_ALPHA = 4 * np.pi * np.array([1 / 3, 1 / 2 / 3, 1 / 6 / 5])


@nb.njit
def tilted(ux, uy, uz, cosine, sine_x, sine_y):
    """The direction at ``cosine`` to (ux, uy, uz), with the transverse components given."""
    if abs(uz) < 0.9:
        k = np.sqrt(ux * ux + uy * uy)
        e0, e1, e2 = -uy / k, ux / k, 0.0
    else:
        k = np.sqrt(uy * uy + uz * uz)
        e0, e1, e2 = 0.0, -uz / k, uy / k
    f0, f1, f2 = uy * e2 - uz * e1, uz * e0 - ux * e2, ux * e1 - uy * e0
    x = cosine * ux + sine_x * e0 + sine_y * f0
    y = cosine * uy + sine_x * e1 + sine_y * f1
    z = cosine * uz + sine_x * e2 + sine_y * f2
    k = np.sqrt(x * x + y * y + z * z)
    return x / k, y / k, z / k


@nb.njit
def scattered(ux, uy, uz, g):
    """The direction after one Henyey-Greenstein scattering."""
    z = (1 - g * g) / (1 - g + 2 * g * np.random.random())
    cosine = (1 + g * g - z * z) / (2 * g)
    sine = np.sqrt(max(0.0, 1 - cosine * cosine))
    azimuth = 2 * np.pi * np.random.random()
    return tilted(ux, uy, uz, cosine, sine * np.cos(azimuth), sine * np.sin(azimuth))


@nb.njit
def isotropic():
    """A random direction."""
    z = 2 * np.random.random() - 1
    azimuth = 2 * np.pi * np.random.random()
    s = np.sqrt(1 - z * z)
    return s * np.cos(azimuth), s * np.sin(azimuth), z


@nb.njit
def acceptance(x, polynomial):
    """:math:`a(x)` by the scheme of Horner."""
    value = 0.0
    for k in range(len(polynomial) - 1, -1, -1):
        value = value * x + polynomial[k]
    return value


@nb.njit(parallel=True)
def near_spheres(photons, mus, mua, g, polynomial, centres_m, radius_m, glass_m):
    """First entries into separate spheres, (batch, order, look) per photon and m²."""
    out = np.zeros((BATCHES, 2, 2))
    spheres = len(centres_m)
    for batch in nb.prange(BATCHES):
        np.random.seed(77 + batch)
        entered = np.zeros(spheres, np.int64)
        for photon in range(1, photons + 1):
            px = py = pz = path_m = 0.0
            ux, uy, uz = isotropic()
            order = 0
            while path_m * mua < NEAR_CUT:
                flight_m = -np.log(1 - np.random.random()) / mus
                for j in range(spheres):
                    dx, dy, dz = centres_m[j, 0] - px, centres_m[j, 1] - py, centres_m[j, 2] - pz
                    along = dx * ux + dy * uy + dz * uz
                    if along <= 0 or entered[j] == photon:
                        continue
                    chord2 = glass_m**2 - (dx * dx + dy * dy + dz * dz - along * along)
                    if chord2 <= 0:
                        continue
                    entry_m = along - np.sqrt(chord2)
                    if entry_m <= 0 or entry_m > flight_m:
                        continue
                    entered[j] = photon
                    if order:
                        x = (centres_m[j, 0] * ux + centres_m[j, 1] * uy + centres_m[j, 2] * uz) / radius_m
                        weight = np.exp(-mua * (path_m + entry_m))
                        out[batch, min(order, 2) - 1, 0] += weight * acceptance(x, polynomial)
                        out[batch, min(order, 2) - 1, 1] += weight * acceptance(-x, polynomial)
                path_m += flight_m
                px += flight_m * ux
                py += flight_m * uy
                pz += flight_m * uz
                order += 1
                ux, uy, uz = scattered(ux, uy, uz, g)
    return out / photons / spheres / (np.pi * glass_m**2)


@nb.njit(parallel=True)
def far_shells(photons, mus, mua, g, speed, polynomial, radii_m, glass_m):
    """Entries into spheres centred in thin shells, (batch, radius, order, look, time bin) per photon and m²."""
    out = np.zeros((BATCHES, len(radii_m), 2, 2, TIME_BINS + 1))
    points = 4
    for batch in nb.prange(BATCHES):
        np.random.seed(1000 + batch)
        for _ in range(photons):
            px = py = pz = path_m = 0.0
            ux, uy, uz = isotropic()
            order = 0
            while path_m * mua < FAR_CUT:
                flight_m = -np.log(1 - np.random.random()) / mus
                if order:
                    cosine2 = np.random.random()
                    azimuth = 2 * np.pi * np.random.random()
                    sine = np.sqrt(1 - cosine2)
                    nx, ny, nz = tilted(ux, uy, uz, np.sqrt(cosine2), sine * np.cos(azimuth), sine * np.sin(azimuth))
                    cx, cy, cz = px + glass_m * nx, py + glass_m * ny, pz + glass_m * nz
                    b = cx * ux + cy * uy + cz * uz
                    c2 = cx * cx + cy * cy + cz * cz
                    for i in range(len(radii_m)):
                        r = radii_m[i]
                        outer = b * b - c2 + (r * (1 + SHELL))**2
                        if outer <= 0:
                            continue
                        outer = np.sqrt(outer)
                        first, last = max(0.0, -b - outer), min(flight_m, -b + outer)
                        inner = np.sqrt(max(0.0, b * b - c2 + (r * (1 - SHELL))**2))
                        for part in range(2):          # before and behind the inner sphere
                            low = first if part == 0 else max(first, -b + inner)
                            high = min(last, -b - inner) if part == 0 else last
                            if high <= low:
                                continue
                            for k in range(points):
                                s = low + (high - low) * (k + np.random.random()) / points
                                rr = np.sqrt(c2 + 2 * b * s + s * s)
                                x = (b + s) / rr
                                # attenuation and 1/r^2 are taken to the middle of the shell
                                weight = ((high - low) / points * np.exp(-mua * (path_m + s - (rr - r)))
                                          / (4 * np.pi * rr * rr * 2 * SHELL * r))
                                late = int(np.floor(((path_m + s - rr) / speed - TIME_START_NS) / TIME_STEP_NS))
                                late = min(max(late, 0), TIME_BINS)
                                out[batch, i, min(order, 2) - 1, 0, late] += weight * acceptance(x, polynomial)
                                out[batch, i, min(order, 2) - 1, 1, late] += weight * acceptance(-x, polynomial)
                path_m += flight_m
                px += flight_m * ux
                py += flight_m * uy
                pz += flight_m * uz
                order += 1
                ux, uy, uz = scattered(ux, uy, uz, g)
    return out / photons


def nearest_table(bundle: Path, wavelength_nm: float) -> DirectionalCache:
    """The RTE table of the wavelength node closest to ``wavelength_nm``, the only one that is read whole."""
    paths = sorted((bundle / "tables/rte-cache").glob("directional-*.npz"))
    if not paths:
        raise FileNotFoundError(f"no directional-*.npz in {bundle / 'tables/rte-cache'}: give the bundle directory")
    return DirectionalCache.load(min(paths, key=lambda path: abs(table_wavelength_nm(path) - wavelength_nm)))


def table_wavelength_nm(path: Path) -> float:
    """Wavelength in the metadata of a table."""
    with np.load(path, allow_pickle=False) as table:
        return float(json.loads(str(table["metadata"]))["medium"]["wavelength_nm"])


def om_alpha(bundle: Path, table_degree: int, *, blind: bool = False) -> np.ndarray:
    r"""Legendre coefficients :math:`\alpha_\ell` of the OM up to at least the degree of the table (step 4)."""
    if blind:
        alpha = BLIND_ALPHA
        if table_degree < len(alpha) - 1:
            raise ValueError(f"--blind needs tables of acceptance degree 2, these have {table_degree}")
    else:
        model = load_model(bundle / "model/bgvd-model.npz")
        config = KernelConfig(cache_directory=None)
        alpha = TransportKernel(model.medium, model.detector, config=config).acceptance().alpha
    return np.pad(alpha, (0, max(0, table_degree + 1 - len(alpha))))


def sphere_centres(radius_m: float) -> np.ndarray:
    """``SPHERES`` points spread evenly over the sphere of ``radius_m``."""
    k = np.arange(SPHERES) + 0.5
    polar, azimuth = np.arccos(1 - 2 * k / SPHERES), np.pi * (1 + 5**0.5) * k
    return radius_m * np.c_[np.cos(azimuth) * np.sin(polar), np.sin(azimuth) * np.sin(polar), np.cos(polar)]


def mean_and_error(batches: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over the batches and its standard error."""
    return batches.mean(0), batches.std(0, ddof=1) / np.sqrt(len(batches))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--wavelength", type=float, default=450.0, help="nearest node is taken, nm")
    parser.add_argument("--blind", action="store_true", help="OM that sees nothing from behind")
    parser.add_argument("--near-photons", type=int, default=400_000, help="per batch and distance")
    parser.add_argument("--far-photons", type=int, default=60_000, help="per batch")
    args = parser.parse_args()
    table = nearest_table(args.bundle, args.wavelength)
    medium, omega = table.medium, table.grid.omega_per_ns
    glass_m = table.receiver_contract["radius_m"]
    if medium.g is None:
        raise SystemExit("the Monte Carlo turns photons by the Henyey-Greenstein law only; "
                         f"this table has {medium.phase_function}")
    alpha = om_alpha(args.bundle, table.table.acceptance_degree, blind=args.blind)
    polynomial = acceptance_polynomial(alpha)
    optics = medium.scattering_per_m, medium.absorption_per_m, medium.g
    print(f"{medium.wavelength_nm:.1f} nm, mu_s, mu_a, g = {optics}, {len(omega)} frequencies", flush=True)

    for radius_m in NEAR_M:
        mean, error = mean_and_error(near_spheres(args.near_photons, *optics, polynomial,
                                                  sphere_centres(radius_m), radius_m, glass_m))
        for f, look in enumerate((1.0, -1.0)):
            charge = first_entry_contraction(table, [radius_m], [look], alpha)[0, 0].real
            for k, order in enumerate(("1", ">=2")):
                print(f"r {radius_m:6.2f} m, look {look:+.0f}, order {order:3s}: table/MC "
                      f"{charge[k] / mean[k, f]:.4f} +- {error[k, f] / mean[k, f]:.4f}", flush=True)

    batches = far_shells(args.far_photons, *optics, medium.speed_m_per_ns, polynomial, np.array(FAR_M), glass_m)
    mean, error = mean_and_error(batches.sum(-1))
    middle_ns = TIME_START_NS + TIME_STEP_NS * (np.arange(TIME_BINS) + 0.5)
    for i, radius_m in enumerate(FAR_M):
        for f, look in enumerate((1.0, -1.0)):
            spectrum = first_entry_contraction(table, [radius_m], [look], alpha)[:, 0]
            for k, order in enumerate(("1", ">=2")):
                print(f"r {radius_m:6.2f} m, look {look:+.0f}, order {order:3s}: table/MC "
                      f"{spectrum[0, k].real / mean[i, k, f]:.4f} +- {error[i, k, f] / mean[i, k, f]:.4f}")
            relative = spectrum[:, 1] * np.exp(-1j * omega * radius_m / medium.speed_m_per_ns)
            bins = readout_bins(omega, relative[:, None], EDGES_NS, readout_omega_per_ns=READOUT_PER_NS)[0]
            for late_ns in LATE_NS:
                # the last bin of the Monte Carlo holds the light after the end of the table readout
                in_window = batches[:, i, 1, f, :TIME_BINS]
                share, spread = mean_and_error(in_window[:, middle_ns > late_ns].sum(1) / mean[i, 1, f])
                read = bins[EDGES_NS[:-1] >= late_ns].sum() / spectrum[0, 1].real
                print(f"    later than {late_ns:3.0f} ns: MC {share:.3e} +- {spread:.0e}, table {read:.3e}", flush=True)


if __name__ == "__main__":
    main()
