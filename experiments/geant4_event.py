"""One Geant4 event of lighthit-g4 as the charged steps and the sources of LightHit.

Why
---
The experiments and the scripts of ``scripts/shower_basis`` read events from
files, so that every method gets the same steps. The files of 2026 were made
with NTSim and stay as they are; this module writes new ones in the same layout.

Method
------
1. Run the primaries in a cylinder of water around the vertex
   (``lighthit_g4.Simulation``) and keep every particle.
2. Split the light into sources as ``lighthit.Detector`` does: every fast muon
   with its descendants, and one shower for the rest.
3. Number the particles from zero, as the files do: the first primary is 0.
4. Write ``<stem>-steps.npz`` (fields of ``SpectralLightElements``) and
   ``<stem>-parts.npz`` (elements of every source and the ancestry of a muon).
"""
from __future__ import annotations

from dataclasses import dataclass, fields
import json
from pathlib import Path
from time import perf_counter

import lighthit as lh
import numpy as np

#: Half size of the water around the vertex, m: a 3 TeV muon radiates over 2 km of the stored events.
WATER_M = 2100.0
#: Columns of an ancestry that hold particle numbers.
NUMBERS = ("uid", "family_uid", "element_family")


@dataclass(frozen=True)
class StepEvent:
    """Steps and sources of one event; particle numbers start at 0."""
    elements: lh.SpectralLightElements
    parts: list[dict]               # kind, label, primary_uid, ancestry, elements (indices of the steps)
    tracks: np.ndarray              # rows of lighthit-g4, particle numbers start at 1
    particles: np.ndarray           # all particles, numbers start at 1
    seconds: float                  # wall time of Geant4 and of the split


def run(particles, *, vertex_m, seed: int) -> StepEvent:
    """Steps 1 to 3 for ``particles`` = [(PDG code, kinetic energy in GeV, direction), ...]."""
    from lighthit_g4 import Config, Primary, Simulation
    began = perf_counter()
    vertex = tuple(float(x) for x in vertex_m)
    simulation = Simulation(Config(center_m=vertex, water_radius_m=WATER_M, water_height_m=2 * WATER_M))
    event = simulation.run([Primary(pdg, energy, vertex, tuple(direction)) for pdg, energy, direction in particles],
                           seed=seed, particles="all")
    components = lh.Detector().components(event)
    columns = {name: np.concatenate([getattr(c.source, name) for c in components])
               for name in step_fields(components[0].source)}
    columns["uid"] = columns["uid"] - 1
    elements = lh.SpectralLightElements(**columns, cone_model="spectral",
                                        provenance=dict(source="lighthit-g4", seed=seed))
    parts, first = [], 0
    for component in components:
        count = len(component.source)
        ancestry = component.ancestry and {
            name: np.where(values >= 0, values - 1, -1) if name in NUMBERS else values
            for name, values in ((name, np.asarray(column)) for name, column in component.ancestry.items())}
        muon = None if component.primary_uid is None else int(component.primary_uid) - 1
        parts.append(dict(kind=component.kind, label="shower" if muon is None else f"muon {muon}",
                          ancestry=ancestry, primary_uid=muon,
                          elements=np.arange(first, first + count)))
        first += count
    return StepEvent(elements, parts, event.tracks, event.particles, perf_counter() - began)


def step_fields(elements: lh.SpectralLightElements) -> list[str]:
    """Names of the array fields of a step list."""
    return [field.name for field in fields(elements) if isinstance(getattr(elements, field.name), np.ndarray)]


def particle_table(event: StepEvent) -> dict:
    """Every particle with its first ancestor after the muon 0, numbers from 0; one primary muon only."""
    from lighthit.streamed import particle_ancestry
    rows = event.particles[np.argsort(event.particles["uid"])]
    family = particle_ancestry(rows, rows["uid"], 1)["element_family"]
    of_element = np.searchsorted(rows["uid"], event.elements.uid + 1)
    return dict(uid=rows["uid"] - 1, parent_uid=rows["parent_uid"] - 1, family_uid=family - 1,
                pdgid=rows["pdgid"], start_m=np.column_stack([rows[axis] for axis in ("x_m", "y_m", "z_m")]),
                start_ns=rows["t_ns"], energy_GeV=rows["e_kin_GeV"] + rows["mass_GeV"],
                creator=rows["creator"].astype(str), element_family=(family - 1)[of_element],
                element_pdgid=rows["pdgid"][of_element])


def save(event: StepEvent, folder: Path, stem: str, **metadata) -> dict:
    """Write both files (step 4) and return the metadata of the steps."""
    arrays, records = {}, []
    for index, part in enumerate(event.parts):
        arrays[f"mask_{index}"] = part["elements"]
        for name, column in (part["ancestry"] or {}).items():
            arrays[f"ancestry_{index}_{name}"] = column
        records.append(dict(kind=part["kind"], label=part["label"], primary_uid=part["primary_uid"],
                            elements=len(part["elements"])))
    import lighthit_g4
    metadata |= dict(vertex_ns=0.0, lighthit_version=lh.__version__, lighthit_g4_version=lighthit_g4.__version__,
                     elements=len(event.elements), parts=records, generated_seconds=event.seconds,
                     provenance=event.elements.provenance)
    folder.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(folder / f"{stem}-steps.npz", metadata=json.dumps(metadata),
                        **{name: getattr(event.elements, name) for name in step_fields(event.elements)})
    np.savez_compressed(folder / f"{stem}-parts.npz", **arrays)
    return metadata
