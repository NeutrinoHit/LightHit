r"""Geant4 events of the viewer pages: a muon, an electron and three neutrinos.

Why
---
The viewer pages of the book need events whose every particle has a stated
origin. The neutrino interactions come from Pythia 8, the tracks in water from
lighthit-g4.

Method
------
1. One line through two neighbouring clusters. Cluster A is the first of the
   model, B its nearest neighbour. In each cluster the line passes half-way
   between the central string and the first string; in A at one quarter of the
   height of the array, in B at three quarters. All events travel along it.
2. The vertex of the electron and of the neutrinos is the point of the line in
   A. The single muon starts where the line crosses the lowest OM level.
3. Charged-current scattering of a neutrino of ``ENERGY_GEV`` on a proton at
   rest, Pythia 8 process ``WeakBosonExchange:ff2ff(t:W)``. Of ``SAMPLE``
   interactions the one shown has the inelasticity
   :math:`y = 1 - E_\ell/E_\nu` closest to the sample mean. A tau is left to
   the transport code, which decays it with Pythia at helicity -1.
4. Every final particle except neutrinos goes to one ``Simulation.run``.
5. Save track rows, particle table and event header of each event (``.npz``).

Example (repository root, lighthit-g4 installed)::

    PYTHONPATH=src python scripts/viewer_gallery/events.py \
        --model synthetic-gvd-model.npz --output events
"""
from pathlib import Path
import argparse
import json

import numpy as np

import lighthit as lh

#: Energy of the primary of every event, GeV.
ENERGY_GEV = 1000.0
#: Interactions from which the one with the mean inelasticity is taken.
SAMPLE = 2000
#: Water beyond the array on every side, m.
WATER_MARGIN_M = 100.0
NEUTRINOS = {"nue": 12, "numu": 14, "nutau": 16}


def event_line(detector: lh.DetectorArray) -> tuple[np.ndarray, np.ndarray]:
    """Point in cluster A and unit direction of the line through A and B (step 1)."""
    positions = detector.positions_m
    cluster, string = detector.identifiers["cluster_id"], detector.identifiers["string_id"]
    z_low, z_high = positions[:, 2].min(), positions[:, 2].max()

    def axis(c):
        """Horizontal point half-way between the central string (the last) and the first one."""
        strings = np.unique(string[cluster == c])
        ends = [positions[(cluster == c) & (string == s), :2].mean(axis=0) for s in (strings[0], strings[-1])]
        return np.mean(ends, axis=0)

    centres = {c: positions[cluster == c, :2].mean(axis=0) for c in np.unique(cluster)}
    first = min(centres)
    second = min((c for c in centres if c != first), key=lambda c: np.linalg.norm(centres[c] - centres[first]))
    start = np.append(axis(first), z_low + 0.25 * (z_high - z_low))
    end = np.append(axis(second), z_low + 0.75 * (z_high - z_low))
    return start, (end - start) / np.linalg.norm(end - start)


def rotation_to(direction: np.ndarray) -> np.ndarray:
    """Rotation matrix that takes the z axis to ``direction``."""
    side = np.cross([0.0, 0.0, 1.0], direction)
    side /= np.linalg.norm(side)
    return np.column_stack((side, np.cross(direction, side), direction))


def neutrino_interaction(code: int, seed: int) -> dict:
    """The final state of step 3, along z: ``particles`` of (code, kinetic energy, direction)."""
    import pythia8mc
    pythia = pythia8mc.Pythia("", False)
    for line in ("Print:quiet = on", "Beams:frameType = 3", f"Beams:idA = {code}", "Beams:idB = 2212",
                 "Beams:pxA = 0", "Beams:pyA = 0", f"Beams:pzA = {ENERGY_GEV}",
                 "Beams:pxB = 0", "Beams:pyB = 0", "Beams:pzB = 0",
                 # W exchange between the neutrino and a quark; recoil settings of
                 # the Pythia example for deep inelastic scattering
                 "WeakBosonExchange:ff2ff(t:W) = on", "PhaseSpace:Q2Min = 4", "PDF:lepton = off",
                 "SpaceShower:dipoleRecoil = on", "TimeShower:QEDshowerByL = off",
                 # particles with c tau above 10 mm, and the tau, are left to Geant4
                 "ParticleDecays:limitTau0 = on", "ParticleDecays:tau0Max = 10", "15:mayDecay = off",
                 "Random:setSeed = on", f"Random:seed = {seed}"):
        if not pythia.readString(line):
            raise ValueError(f"Pythia refused {line!r}")
    if not pythia.init():
        raise RuntimeError("Pythia initialization failed")
    interactions = []
    while len(interactions) < SAMPLE:
        if not pythia.next():
            continue
        final = [(p.id(), p.e() - p.m(), (p.px(), p.py(), p.pz())) for p in pythia.event if p.isFinal()]
        lepton = max(p.e() for p in pythia.event if p.isFinal() and p.id() == code - 1)
        interactions.append((1.0 - lepton / ENERGY_GEV, final))
    y = np.array([item[0] for item in interactions])
    chosen = int(np.argmin(np.abs(y - y.mean())))
    return dict(inelasticity=float(y[chosen]), mean_inelasticity=float(y.mean()), particles=interactions[chosen][1],
                generator=f"Pythia {pythia.parm('Pythia:versionNumber'):.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="archive of synthetic_gvd_model.py")
    parser.add_argument("--output", type=Path, required=True, help="directory of the events")
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()
    from lighthit_g4 import Config, Primary, Simulation

    detector = lh.load_model(args.model).detector
    vertex, direction = event_line(detector)
    low, high = detector.positions_m.min(axis=0), detector.positions_m.max(axis=0)
    centre = 0.5 * (low + high)
    simulation = Simulation(Config(
        center_m=tuple(centre), water_height_m=float(high[2] - low[2] + 2 * WATER_MARGIN_M),
        water_radius_m=float(np.linalg.norm(detector.positions_m[:, :2] - centre[:2], axis=1).max() + WATER_MARGIN_M),
        tau_decayer="pythia", seed=args.seed))

    muon_start = vertex + (low[2] - vertex[2]) / direction[2] * direction
    cases = {"muon": (muon_start, [Primary(13, ENERGY_GEV, tuple(muon_start), tuple(direction))], {}),
             "electron": (vertex, [Primary(11, ENERGY_GEV, tuple(vertex), tuple(direction))], {})}
    turn = rotation_to(direction)
    for name, code in NEUTRINOS.items():
        interaction = neutrino_interaction(code, args.seed)
        particles = interaction.pop("particles")
        primaries = [Primary(pdg, energy, tuple(vertex), tuple(turn @ np.array(momentum)),
                             polarization=-1.0 if pdg == 15 else 0.0)
                     for pdg, energy, momentum in particles if abs(pdg) not in NEUTRINOS.values()]
        cases[name] = (vertex, primaries, interaction)

    args.output.mkdir(parents=True, exist_ok=True)
    for name, (start, primaries, interaction) in cases.items():
        event = simulation.run(primaries, seed=args.seed, particles="all")
        header = dict(name=name, vertex_m=list(map(float, start)), direction=direction.tolist(),
                      energy_GeV=ENERGY_GEV, **interaction,
                      particles=[dict(pdgid=p.pdgid, energy_GeV=p.energy_GeV, direction=list(p.direction))
                                 for p in primaries])
        np.savez_compressed(args.output / f"{name}.npz", tracks=event.tracks, particles=event.particles,
                            header=json.dumps(header))
        print(name, len(primaries), "primaries", len(event.tracks), "track rows",
              {k: round(v, 3) for k, v in interaction.items() if isinstance(v, float)}, f"{event.cpu_s:.1f} s", flush=True)


if __name__ == "__main__":
    main()
