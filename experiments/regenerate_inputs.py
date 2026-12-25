#!/usr/bin/env python
"""Regenerate the Geant4 events of the experiments into experiments/inputs/.

Each event runs in its own process (Geant4 is started once per process):

    python experiments/regenerate_inputs.py            # all events
    python experiments/regenerate_inputs.py nue-cc     # one event

Needs lighthit-g4. Writes ``<name>-steps.npz`` and ``<name>-parts.npz``
(``geant4_event.py``). The stored results were measured on the events of
NTSim with the same primaries and seeds; an event regenerated here is another
random history of the same particles.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

ELECTRON_VERTEX = [5.0, -269.5, 330.0]          # inside cluster 1, as the bundle electron
ELECTRON_DIRECTION = [0.35, -0.20, 0.915]
NEAR_OM = [-19.98255, -269.661, 328.555]         # OM 267 (cluster 1, string 7)
MUON_START = [-100.0, -950.0, 350.0]


def _unit(v):
    v = np.asarray(v, float)
    return (v / np.linalg.norm(v)).tolist()


def _aimed_start(distance_m):
    """Start ``distance_m`` before OM 267 on a line passing 1.5 m from it."""
    d = np.asarray(_unit(ELECTRON_DIRECTION))
    u = np.cross(d, [0.0, 0.0, 1.0])
    u /= np.linalg.norm(u)
    return (np.asarray(NEAR_OM) - distance_m * d + 1.5 * u).tolist()


#: name -> (vertex, [(pdg, energy GeV, direction), ...][, seed])
EVENTS = {
    "electron-100GeV": (ELECTRON_VERTEX, [(11, 100.0, ELECTRON_DIRECTION)]),
    "electron-1TeV": (ELECTRON_VERTEX, [(11, 1000.0, ELECTRON_DIRECTION)]),
    "pion-100GeV": (ELECTRON_VERTEX, [(211, 100.0, ELECTRON_DIRECTION)]),
    "nue-cc": (ELECTRON_VERTEX, [(11, 70.0, ELECTRON_DIRECTION),
                                 (211, 25.0, [0.55, -0.10, 0.83]),
                                 (2212, 5.0, [0.20, -0.40, 0.89])]),
    "numu-cc": ([5.0, -269.5, 200.0], [(13, 800.0, [0.30, -0.15, 0.94]),
                                        (211, 150.0, [0.50, -0.30, 0.81]),
                                        (2212, 50.0, [0.10, 0.20, 0.97])]),
    "muon-100GeV": ([-100.0, -950.0, 350.0], [(13, 100.0, [0.0, 1.0, 0.0])]),
    # the muon of ntsim run/check_lighthit.sh (pdg 13): the electron's vertex and direction
    "muon-100GeV-cluster1": (ELECTRON_VERTEX, [(13, 100.0, ELECTRON_DIRECTION)]),
    # 6 GeV muon (about 25-30 m of track) aimed 1.5 m past OM 267:
    # muon-near-om starts 20 m before the OM and passes it at 1.5 m;
    # muon-stopping starts 40 m before it and stops short of it.
    "muon-near-om": (_aimed_start(20.0), [(13, 6.0, ELECTRON_DIRECTION)]),
    "muon-stopping": (_aimed_start(40.0), [(13, 6.0, ELECTRON_DIRECTION)]),
    # The research muons of the muon-route scripts (benchmark_long_muon.py generate:
    # ToyGen mu-, seed 42, start (-100, -950, 350) m, direction +y). muon-1TeV-check
    # regenerates the bundle event to test that Geant4 reproduces it bit for bit.
    "muon-300GeV": (MUON_START, [(13, 300.0, [0.0, 1.0, 0.0])]),
    "muon-3000GeV": (MUON_START, [(13, 3000.0, [0.0, 1.0, 0.0])]),
    "muon-1TeV-check": (MUON_START, [(13, 1000.0, [0.0, 1.0, 0.0])]),
    # independent holdout of the primary atlases (generate_primary_holdout.py defaults)
    "muon-1TeV-seed43": ([-120.0, -900.0, 330.0], [(13, 1000.0, [0.02, 1.0, 0.01])], 43),
    # photon-mc-matrix: energies, particles and geometries against the photon Monte Carlo
    "electron-10GeV": (ELECTRON_VERTEX, [(11, 10.0, ELECTRON_DIRECTION)]),
    "electron-10TeV": (ELECTRON_VERTEX, [(11, 10000.0, ELECTRON_DIRECTION)]),
    "pion-10GeV": (ELECTRON_VERTEX, [(211, 10.0, ELECTRON_DIRECTION)]),
    "pion-1TeV": (ELECTRON_VERTEX, [(211, 1000.0, ELECTRON_DIRECTION)]),
    "muon-10TeV": (MUON_START, [(13, 10000.0, [0.0, 1.0, 0.0])]),
    # 80 m east of cluster 1 (x from -80 to 45 m), pointing into it
    "electron-100GeV-outside": ([125.0, -269.7, 330.0], [(11, 100.0, [-0.95, 0.0, 0.3])]),
    # the bundle electron's vertex, going down
    "electron-100GeV-down": (ELECTRON_VERTEX, [(11, 100.0, [-0.35, 0.20, -0.915])]),
}
SEED = 42
CLUSTERS = (1, 2, 3, 4, 5)


def generate(name: str, out: Path, *, stem: str | None = None):
    """Run one event, save it and return its :class:`geant4_event.StepEvent`."""
    import geant4_event
    vertex, particles, *rest = EVENTS[name]
    seed = rest[0] if rest else SEED
    event = geant4_event.run([(pdg, energy, _unit(direction)) for pdg, energy, direction in particles],
                             vertex_m=vertex, seed=seed)
    metadata = geant4_event.save(event, out, stem or name, name=name, vertex_m=vertex, seed=seed,
                                 clusters=list(CLUSTERS),
                                 particles=[dict(pdg=pdg, energy_GeV=energy, direction=_unit(direction))
                                            for pdg, energy, direction in particles])
    print(json.dumps({k: metadata[k] for k in ("name", "elements", "generated_seconds")}
                     | {"parts": [(r["kind"], r["label"], r["elements"]) for r in metadata["parts"]]}))
    return event


def main():
    from harness.inputs import inputs_dir
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help=f"events among {sorted(EVENTS)}")
    parser.add_argument("--one", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    out = inputs_dir()
    names = args.names or list(EVENTS)
    unknown = sorted(set(names) - set(EVENTS))
    if unknown:
        parser.error(f"unknown events {unknown}")
    if args.one:
        generate(names[0], out)
        return
    for name in names:
        subprocess.run([sys.executable, __file__, "--one", name], check=True)


if __name__ == "__main__":
    main()
