"""The shower route with order 0 on shower nodes against the route on the steps.

    LIGHTHIT_DATA=<glass bundle> LIGHTHIT_G4_DATA=<Geant4 data> NUMBA_NUM_THREADS=1 \
    PYTHONPATH=src:<lighthit-g4>/src \
        python scripts/shower_nodes/compare_route.py ENERGY_GeV SEED [SEED ...]

An electron of ENERGY_GeV starts 10 m beside the centre of cluster 0 of the
kit and points along (0.3, -0.2, 0.93). Both routes (`ShowerTransport` with
default settings and with `ShowerConfig(nodes=NodeConfig())`) run on the same
Geant4 steps after one warm-up shower. Printed per seed: CPU time and the
stage times, the order-0 charge of the OMs above 1 pe (total and the largest
difference in Poisson sigma), and how orders 1 and >=2 differ.
"""
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments")]
from harness.context import Context                  # noqa: E402
from lighthit.shower import ShowerTransport          # noqa: E402
from lighthit.shower.api import ShowerConfig         # noqa: E402
from lighthit.shower_nodes import NodeConfig         # noqa: E402
from lighthit.sources import G4Shower                # noqa: E402
from lighthit_g4 import Config, Primary, Simulation  # noqa: E402

DIRECTION = np.array([0.3, -0.2, 0.93])
OFFSET_M = 10.0
ACTIVE_PE = 1.0

energy = float(sys.argv[1])
seeds = [int(s) for s in sys.argv[2:]]
kernel = Context().kernel()
centre = kernel.detector.positions_m[np.asarray(kernel.detector.identifiers["cluster_id"]) == 0].mean(axis=0)
direction = DIRECTION / np.linalg.norm(DIRECTION)
side = np.cross(direction, [0.0, 0.0, 1.0])
vertex = centre + OFFSET_M * side / np.linalg.norm(side)
sim = Simulation(Config(center_m=tuple(centre), water_radius_m=700.0, water_height_m=1400.0, seed=1))


def shower(e_GeV, seed):
    rows = sim.run([Primary(11, e_GeV, tuple(vertex), tuple(direction))], seed=seed).tracks
    return replace(G4Shower.from_rows(rows).elements, cone_model="spectral")


routes = {"steps": ShowerTransport(kernel),
          "nodes": ShowerTransport(kernel, config=ShowerConfig(nodes=NodeConfig()))}
warm = shower(10.0, 999)
for route in routes.values():
    route(warm)
for seed in seeds:
    steps = shower(energy, seed)
    charge = {}
    for name, route in routes.items():
        start = time.process_time()
        result = route(steps)
        cpu = time.process_time() - start
        tm = result.metadata["timings"]
        charge[name] = np.asarray(result.charge_components_pe)
        print(f"E {energy:g} seed {seed} {name}: CPU {cpu:.1f} s, direct ring "
              f"{tm.get('direct_ring_seconds', 0):.2f} s, nodes {tm.get('nodes_seconds', 0):.2f} s, "
              f"prompt {tm.get('prompt_seconds', 0):.1f} s; orders {charge[name].sum(0).round(1).tolist()}",
              flush=True)
    q_steps, q_nodes = charge["steps"][:, 0], charge["nodes"][:, 0]
    active = q_steps > ACTIVE_PE
    scattered = np.abs(charge["steps"][:, 1:] - charge["nodes"][:, 1:])
    print(f"   order 0 on {active.sum()} OMs above {ACTIVE_PE:g} pe: total "
          f"{q_nodes[active].sum() / q_steps[active].sum() - 1:+.4f}, largest "
          f"{np.max(np.abs(q_nodes - q_steps)[active] / np.sqrt(q_steps[active])):.2f} sigma; "
          f"orders 1, >=2: {int(np.any(scattered > 0, axis=1).sum())} OMs differ, "
          f"largest {scattered.max():.3g} pe", flush=True)
