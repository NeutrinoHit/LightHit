#!/usr/bin/env python
r"""Order >=2 of a muon track, the atlas of the tables against a photon Monte Carlo.

    python scripts/track_tables_mc.py BUNDLE [--photons N] [--distances M ...]

Why
---
Light of the primary muon scattered two and more times is read from
``tables/muon/ge2-atlas``. Its builder checks it against the same directional
tables from which it is made. This script follows photons of a straight track one
by one: it shares no code with the solver, the integral along the track and the
interpolation in the distance, and there is no free factor between the two.

Notation
--------
==================================  ====================  =========  ======================================
symbol                              code                  unit       meaning
==================================  ====================  =========  ======================================
:math:`\rho`                        ``rho_m``             m          track to the centre of the OM
:math:`u`                           ``z``                 m          centre of the OM minus emitter along the track
:math:`R`                           ``glass_m``           m          radius of the glass sphere
:math:`\hat n`                      ``look``              1          minus the axis of the OM; x: from the
                                                                     track to the OM, z: along the track
:math:`a(x)`                        ``polynomial``        1          angular acceptance, :math:`x = \hat n\cdot\hat s`
:math:`\hat s`                      ``ux, uy, uz``        1          direction of the photon
:math:`W_b`                         ``node_weight``       m²/nm      :math:`w_b\eta_b A(1 - 1/n_b^2)/\lambda_b^2`
:math:`S`                           ``path_m``            m          path of the photon
:math:`\kappa`                      ``clock``             ns/m       :math:`1/c`
:math:`\phi`                        ``front``             ns/m       front of the light at the distance ρ is :math:`\phi\rho`
==================================  ====================  =========  ======================================

Method
------
1. The atlas gives for :math:`c_0' = 1` the charge

   .. math:: Q = \int du \sum_b W_b\, G_b(\rho, u, \hat n),

   with :math:`G_b` the entries of one photon of the node b per :math:`\pi R^2`,
   each counted with the acceptance.
2. A photon starts at the origin on the cone :math:`\cos\theta = 1/n_b` about the
   track, flies free paths of mean :math:`1/\mu_s` and turns by the
   Henyey-Greenstein law. Absorption is a weight. The node b is drawn with the
   probability :math:`p_b`, the photon carries :math:`W_b/p_b`.
3. The track is the same along itself and about itself, so an OM at any azimuth and any
   :math:`u` counts: on every flight an entry point is drawn on the sphere with the cosine
   law, and the path of the centre inside the tube :math:`\rho(1 \pm 0.01)`, divided by the
   area of the tube, is the estimate of :math:`\int du\, G_b`. Entries after the first are
   not removed; their share is of the order :math:`(R\mu_s)^2`.
4. Pieces of the track are cuts in :math:`u/\rho`. Emitters farther than the radial window of
   the tables are left out, as in the atlas.
5. Time is :math:`S/v_b - \kappa u - \phi\rho`, after the front.

Measured
--------
Tables ``baikal-2021``, 56 million photons for 3.4 to 12 m and 34 million for the
other distances, 2026-12-26:

* The charge of the whole track agrees within 0.4 % from 5 m to 150 m for six looks, and
  within twice the error of the Monte Carlo, 0.03 to 0.08 %, for an OM that faces the cone at
  8.8 to 150 m. At 3.4 m the table is 0.4 to 1.5 % high (error 0.2 to 0.5 %).
* A track that ends near the OM is off by up to 1.1 % of the whole track from 5 m to 150 m and
  by up to 1.6 % at 3.4 m. The tables hold 32 harmonics of the source; the rest of the sharp cone is
  missing, and the light of one point of the track oscillates with the angle, by
  5 to 10 % near the cone in steps of 4 degrees. Along a long track it cancels.
* 1.4 to 6.5 % of the light of these orders is in a wrong bin of 5 ns.
* At 200 m the table is 2 to 6 % high: the whole track gives 3e-7 pe there, and
  the builder accepts an error of 1e-7 pe on such weak light. Between the last nodes, 220 and
  299 m, the interpolation is off by up to a factor of 2 at 6e-9 pe (255 m).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numba as nb
import numpy as np
from flash_tables_mc import BATCHES, mean_and_error, scattered, tilted

from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas
from lighthit.prompt import acceptance_polynomial
from lighthit.readout import READOUT_PER_NS, readout_bins

#: Nodes of the atlas and distances between them, m.
DISTANCES_M = (3.4, 5.0, 8.8, 12.0, 25.0, 30.8, 50.0, 61.7, 100.0, 116.4, 150.0, 200.0)
#: Relative half width of a tube.
TUBE = 0.01
#: Points along the path inside a tube.
POINTS = 2
#: Absorption lengths after which a photon is dropped.
CUT = 45.0
#: Bins of the time, ns after the front; the front lies inside a bin.
EDGES_NS = np.arange(-62.0, 750.0, 5.0)
TIME_STEP_NS = 5.0
TIME_BINS = len(EDGES_NS) - 1
#: Pieces of the track, limits of u/rho. A track that ends where the OM is seen at 40, 44 and 90 degrees
#: from the direction of the muon; the cone of light is at 41.5 degrees.
PIECES = {"whole": (-np.inf, np.inf), "ends at 40": (1.1918, np.inf), "at 44": (1.0355, np.inf),
          "at 90": (0.0, np.inf)}
#: Looks of the OM, minus its axis.
LOOKS = {"facing the cone": (0.66, 0.0, 0.75), "facing the track": (1.0, 0.0, 0.0), "along the muon": (0.0, 0.0, 1.0),
         "against the muon": (0.0, 0.0, -1.0), "from the track": (-1.0, 0.0, 0.0), "aside": (0.36, 0.8, -0.48)}
#: Late light is compared after these times, ns.
LATE_NS = (18.0, 48.0, 98.0, 198.0)


@nb.njit(parallel=True)
def tubes(photons, optics, node_share, polynomial, looks, pieces, rho_m, glass_m, window_m, clock, front):
    """Order >=2 by (batch, distance, look, piece) and, of the whole track, by (batch, distance, look, time bin)."""
    charge = np.zeros((BATCHES, len(rho_m), len(looks), len(pieces)))
    time = np.zeros((BATCHES, len(rho_m), len(looks), TIME_BINS))
    for batch in nb.prange(BATCHES):
        np.random.seed(4200 + batch)
        for _ in range(photons):
            node = np.searchsorted(node_share, np.random.random(), side="right")
            mus, mua, g, cosine, speed, start = optics[node]
            azimuth = 2 * np.pi * np.random.random()
            sine = np.sqrt(1 - cosine * cosine)
            ux, uy, uz = sine * np.cos(azimuth), sine * np.sin(azimuth), cosine
            px = py = pz = path_m = 0.0
            order = 0
            while path_m * mua < CUT:
                flight_m = -np.log(1 - np.random.random()) / mus
                if order > 1:
                    entry2 = np.random.random()
                    azimuth = 2 * np.pi * np.random.random()
                    side = np.sqrt(1 - entry2)
                    nx, ny, nz = tilted(ux, uy, uz, np.sqrt(entry2), side * np.cos(azimuth), side * np.sin(azimuth))
                    cx, cy, cz = px + glass_m * nx, py + glass_m * ny, pz + glass_m * nz
                    # distance to the axis: across*s^2 + 2*b*s + c2
                    across, b, c2 = ux * ux + uy * uy, cx * ux + cy * uy, cx * cx + cy * cy
                    for i in range(len(rho_m)):
                        rho = rho_m[i]
                        outer = b * b - across * (c2 - (rho * (1 + TUBE))**2)
                        if outer <= 0 or across < 1e-14:
                            continue
                        outer = np.sqrt(outer)
                        inner = np.sqrt(max(0.0, b * b - across * (c2 - (rho * (1 - TUBE))**2)))
                        first, last = max(0.0, (-b - outer) / across), min(flight_m, (-b + outer) / across)
                        for part in range(2):          # before and behind the inner cylinder
                            low = first if part == 0 else max(first, (-b + inner) / across)
                            high = min(last, (-b - inner) / across) if part == 0 else last
                            if high <= low:
                                continue
                            for k in range(POINTS):
                                s = low + (high - low) * (k + np.random.random()) / POINTS
                                x, y, z = cx + s * ux, cy + s * uy, cz + s * uz
                                r = np.sqrt(x * x + y * y)
                                scale = rho / r
                                if (z * z + r * r) * scale * scale > window_m * window_m:
                                    continue
                                # attenuation of the direct ray is taken to the middle of the tube
                                weight = (start * (high - low) / POINTS / (4 * np.pi * r * TUBE * rho)
                                          * np.exp(-mua * (path_m + s + (rho - r) / sine)))
                                radial, around = (ux * x + uy * y) / r, (uy * x - ux * y) / r
                                bin_ = int(np.floor(((path_m + s) / speed - clock * z - front * r - EDGES_NS[0])
                                                    / TIME_STEP_NS))
                                for f in range(len(looks)):
                                    c = looks[f, 0] * radial + looks[f, 1] * around + looks[f, 2] * uz
                                    a = 0.0
                                    for j in range(len(polynomial) - 1, -1, -1):
                                        a = a * c + polynomial[j]
                                    for j in range(len(pieces)):
                                        if pieces[j, 0] <= z / r < pieces[j, 1]:
                                            charge[batch, i, f, j] += weight * a
                                    if 0 <= bin_ < TIME_BINS:
                                        time[batch, i, f, bin_] += weight * a
                path_m += flight_m
                px += flight_m * ux
                py += flight_m * uy
                pz += flight_m * uz
                order += 1
                ux, uy, uz = scattered(ux, uy, uz, g)
    return charge / photons, time / photons


def photon_optics(metadata: dict, rho_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The optics and the starting weight of every wavelength node, and the running sum of the shares p_b."""
    wavelength, width, index, efficiency, mua, mus, group = (
        np.asarray(metadata[key], float)
        for key in ("wavelength_nm", "wavelength_weight_nm", "phase_index", "efficiency", "absorption_per_m",
                    "scattering_per_m", "group_index"))
    node_weight = width * efficiency * metadata["effective_area_m2"] * (1 - 1 / index**2) / wavelength**2
    sine = np.sqrt(1 - 1 / index**2)
    # shares: the direct light of the nodes at every distance, all distances alike
    direct = node_weight * np.exp(-mua * rho_m[:, None] / sine)
    share = (direct / direct.sum(1, keepdims=True)).mean(0)
    share = 0.9 * share + 0.1 * node_weight / node_weight.sum()
    share /= share.sum()
    speed = 1 / (metadata["clock_ns_per_m"] * group)
    optics = np.c_[mus, mua, np.broadcast_to(metadata["g"], mus.shape), 1 / index, speed, node_weight / share]
    running = np.cumsum(share)
    running[-1] = 1.0
    return optics, running


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--photons", type=int, default=100_000, help="per batch")
    parser.add_argument("--distances", type=float, nargs="+", default=DISTANCES_M, help="m")
    parser.add_argument("--save", type=Path, help="npz with both results")
    args = parser.parse_args()
    atlas = DiskTrackGe2Atlas(args.bundle / "tables/muon/ge2-atlas")
    metadata, omega = atlas.metadata, atlas.omega_per_ns
    rho_m = np.array(args.distances, float)
    looks = np.array([np.array(look) / np.linalg.norm(look) for look in LOOKS.values()])
    pieces = np.array(list(PIECES.values()))
    window_m = metadata["radius_window_m"][1]
    optics, running = photon_optics(metadata, rho_m)
    charges, times = tubes(args.photons, optics, running, acceptance_polynomial(metadata["alpha"]), looks, pieces,
                           rho_m, metadata["receiver_contract"]["radius_m"], window_m, metadata["clock_ns_per_m"],
                           atlas.front_ns_per_m)
    mean, error = mean_and_error(charges)
    table = np.empty_like(mean)
    bins = np.full((len(rho_m), len(looks), TIME_BINS), np.nan)
    for i, rho in enumerate(rho_m):
        reach = np.sqrt(window_m**2 - rho**2)
        for f, look in enumerate(looks):
            for j, (low, high) in enumerate(np.clip(pieces * rho, -reach, reach)):
                table[i, f, j] = atlas.segment_charge(rho, look, high, low)
            if atlas.query_supported(rho, reach, -reach):
                spectrum = atlas.segment(rho, look, reach, -reach, closest_time_ns=-atlas.front_ns_per_m * rho)
                bins[i, f] = readout_bins(omega, spectrum[:, None], EDGES_NS, readout_omega_per_ns=READOUT_PER_NS)[0]
    print("table/MC of the whole track; table - MC of a track that ends near the OM, % of the whole track")
    for i, rho in enumerate(rho_m):
        for f, name in enumerate(LOOKS):
            whole = mean[i, f, 0]
            off, noise = 100 * (table[i, f] - mean[i, f]) / whole, 100 * error[i, f] / whole
            ends = "  ".join(f"{label} {off[j]:+.2f}({noise[j]:.2f})" for j, label in enumerate(PIECES) if j)
            print(f"rho {rho:6.1f} m, {name:17s} {table[i, f, 0] / whole:.4f}({error[i, f, 0] / whole:.4f})  {ends}")
    print("whole track: light in a wrong bin of 5 ns, %; share later than ... ns, table and MC")
    for i, rho in enumerate(rho_m):
        for f, name in enumerate(LOOKS):
            if np.isnan(bins[i, f, 0]):
                continue
            binned, noise = mean_and_error(times[:, i, f])
            moved, scatter = 50 * np.abs(bins[i, f] - binned).sum(), 40 * noise.sum()
            texts = [f"{moved / mean[i, f, 0]:.1f} (noise {scatter / mean[i, f, 0]:.1f})"]
            for late_ns in LATE_NS:
                late = EDGES_NS[:-1] >= late_ns
                share, spread = mean_and_error(times[:, i, f][:, late].sum(1) / mean[i, f, 0])
                texts.append(f"{late_ns:.0f}: {bins[i, f, late].sum() / table[i, f, 0]:.4f} {share:.4f}({spread:.4f})")
            print(f"rho {rho:6.1f} m, {name:17s} " + "  ".join(texts))
    if args.save:
        np.savez(args.save, rho_m=rho_m, charges=charges, times=times, table=table, bins=bins)


if __name__ == "__main__":
    main()
