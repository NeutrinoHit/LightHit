"""Run time of the direct ring (order 0) on a Geant4 shower.

An electron of 10 or 100 GeV simulated by Geant4 (``lighthit-g4``) 25 m from
the central string of the first Baikal-GVD cluster, as in
``notebooks/direct_ring.ipynb``; the OMs of that cluster at their positions in
the data bundle, the synthetic water and OMs of
:func:`lighthit.direct_ring.example_kernel`, bins of 1 ns. The steps keep the
spread of their direction (``direction_kappa``); the same steps without it are
the sharp case. Printed: steps, pairs, and the best of five warm runs of
:func:`lighthit.direct_ring.direct_ring` for each case.

    NUMBA_NUM_THREADS=1 LIGHTHIT_DATA=.../lighthit-glass-data \\
        python scripts/direct_ring_timing.py 100

Needs ``lighthit_g4`` on the path.
"""
from __future__ import annotations

import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

import lighthit as lh
from lighthit import direct_ring as dr
from lighthit.geometry import identifier
from lighthit.constants import C_VACUUM_M_PER_NS

VERTEX_M = (5.0, -269.5, 330.0)
DIRECTION = (0.35, -0.20, 0.915)
REPEATS = 5


def cluster_kernel():
    """The OMs of the first cluster with the synthetic water and OMs; their positions."""
    data = Path(os.environ["LIGHTHIT_DATA"]).expanduser()
    detector = lh.load_model(data / "model" / "bgvd-model.npz").detector
    cluster = identifier(detector, "cluster_id", default=np.zeros(len(detector), int))
    in_cluster = cluster == min(cluster)
    positions_m = detector.positions_m[in_cluster]
    string_id = identifier(detector, "string_id", default=np.arange(len(detector)))[in_cluster]
    kernel = dr.example_kernel(positions_m, edges_ns=np.arange(0.0, 400.0, 1.0),
                               identifiers={"cluster_id": np.zeros(len(positions_m), int), "string_id": string_id})
    return kernel, positions_m


def shower_steps(energy_GeV):
    """Spectral-cone steps of one Geant4 electron."""
    from lighthit_g4 import Config, Primary, Simulation
    direction = np.asarray(DIRECTION, float) / np.linalg.norm(DIRECTION)
    simulation = Simulation(Config(center_m=VERTEX_M, water_radius_m=700.0, water_height_m=1400.0, seed=1))
    rows = simulation.run([Primary(11, energy_GeV, VERTEX_M, tuple(direction))], seed=1).tracks
    return replace(lh.G4Shower.from_rows(rows).elements, cone_model="spectral")


def best_time(kernel, steps, origins_ns):
    """The ring after one warm-up run, and the best of ``REPEATS`` runs, s."""
    edges = kernel.config.relative_time_edges_ns
    light = dr.direct_ring(kernel=kernel, source=steps, time_origin_ns=origins_ns, relative_edges_ns=edges)
    times = []
    for _ in range(REPEATS):
        began = time.perf_counter()
        light = dr.direct_ring(kernel=kernel, source=steps, time_origin_ns=origins_ns, relative_edges_ns=edges)
        times.append(time.perf_counter() - began)
    return light, min(times)


def main(energy_GeV):
    kernel, positions_m = cluster_kernel()
    spread = shower_steps(energy_GeV)
    sharp = replace(spread, direction_kappa=None)
    origins_ns = (np.linalg.norm(positions_m - np.asarray(VERTEX_M), axis=1) * max(dr.EXAMPLE_WATER["group_index"])
                  / C_VACUUM_M_PER_NS - 20.0)
    print(f"e- {energy_GeV:g} GeV: {len(spread)} steps, {len(positions_m)} OMs, "
          f"NUMBA_NUM_THREADS={os.environ.get('NUMBA_NUM_THREADS', 'all')}")
    for label, steps in (("spread", spread), ("sharp", sharp)):
        light, seconds = best_time(kernel, steps, origins_ns)
        print(f"{label:>7}: {seconds:.3f} s, {light.metadata['pairs']} pairs, {light.charge_pe.sum():.4g} pe")


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 100.0)
