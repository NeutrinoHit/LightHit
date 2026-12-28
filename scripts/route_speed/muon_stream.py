"""Streamed muon (light sink with families) against the muon route on stored steps.

    LIGHTHIT_DATA=<glass bundle> LIGHTHIT_G4_DATA=<Geant4 data> \
    PYTHONPATH=src:<lighthit-g4>/src \
        python scripts/route_speed/muon_stream.py CASE OUTDIR [THREADS]

CASE: mu1, mu7, mu10 (a muon of 1, 7 or 10 TeV), pi3 (a pi+ of 3 TeV, the
shower route only) or numu (the muon of 7 TeV and the pi+ of 3 TeV from one
vertex). The muon flies upwards, starts 400 m before the first cluster
of the glass kit and passes 15 m from its centre. The same Geant4 event (same
seed) is made twice: through the light sink with families and no steps
(streamed), and with steps and the full particle table (reference:
EventTransport on the steps, ancestry from the particle table). Both routes
run on the clock of the streamed event; numba compiles on 20 GeV particles of
the same kinds first.
Writes OUTDIR/CASE.json.
"""
import json
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

case, outdir = sys.argv[1], Path(sys.argv[2])
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 16
ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments")]
from harness.context import Context                                    # noqa: E402

from lighthit.geometry import identifier
from lighthit.event import EventTransport, SourceComponent              # noqa: E402
from lighthit.sources import G4Shower                                   # noqa: E402
from lighthit.streamed import SOFT_FAMILY, StreamPlan, particle_ancestry, streamed_sources  # noqa: E402
from lighthit_g4 import Config, LightSink, Primary, Simulation          # noqa: E402

PRIMARIES = {"mu1": [(13, 1000.0)], "mu7": [(13, 7000.0)], "mu10": [(13, 10000.0)],
             "pi3": [(211, 3000.0)], "numu": [(13, 7000.0), (211, 3000.0)]}
DIRECTION = np.array([0.3, -0.2, 0.93]) / np.linalg.norm([0.3, -0.2, 0.93])
SEED = 41
outdir.mkdir(parents=True, exist_ok=True)

kernel = Context().kernel()
transport = EventTransport(kernel, threads=threads)
route_kernel = transport.muon_route().kernel
cluster = identifier(kernel.detector, "cluster_id", default=np.zeros(len(kernel.detector), int))
centre = kernel.detector.positions_m[cluster == min(cluster)].mean(axis=0)
side = np.cross(DIRECTION, [0.0, 0.0, 1.0])
side /= np.linalg.norm(side)
vertex = centre + 15.0 * side - 400.0 * DIRECTION
primaries = [Primary(pdg, e, tuple(vertex), tuple(DIRECTION)) for pdg, e in PRIMARIES[case]]
MUON = PRIMARIES[case][0][0] == 13          # the first primary is the muon of the muon route
k = len(primaries)
sim = Simulation(Config(center_m=tuple(centre), water_radius_m=700.0, water_height_m=1400.0, seed=1))
record = dict(case=case, primaries=PRIMARIES[case], vertex_m=vertex.tolist(),
              direction=DIRECTION.tolist(), seed=SEED, threads=threads)


def streamed_run(primaries, seed):
    k = len(primaries)
    plan = StreamPlan.of(route_kernel, vertex, axis=tuple(DIRECTION), components=max(k, 1))
    sink = LightSink(plan, threads=threads)
    lean = sim.run(primaries, seed=seed, light=sink, components=list(range(k)),
                   families=[True] + [False] * (k - 1) if MUON else None, tracks=False,
                   particles="primaries")
    return plan, lean


def stored_parts(full):
    steps = replace(G4Shower.from_rows(full.tracks).elements, cone_model="spectral")
    if not MUON:
        return [SourceComponent("shower", steps, label="hadron")], np.zeros(len(steps), bool)
    ancestry = particle_ancestry(full.particles, steps.uid, 1)
    muon = ancestry["element_family"] >= 0
    parts = [SourceComponent("muon", steps.subset(muon) if not np.all(muon) else steps,
                             ancestry=dict(ancestry, element_family=ancestry["element_family"][muon]),
                             primary_uid=1, label="muon")]
    if not np.all(muon):
        parts.append(SourceComponent("shower", steps.subset(~muon), label="hadron"))
    return parts, muon


def components(sources):
    kinds = ["muon" if MUON and k == 0 else "shower" for k in range(len(sources))]
    return [SourceComponent(kind, s, label="muon" if kind == "muon" else "hadron")
            for kind, s in zip(kinds, sources)]


# warm-up (numba compiles once per process): 20 GeV of the same kinds both ways
warm = [Primary(pdg, 20.0, tuple(vertex), tuple(DIRECTION)) for pdg, _ in PRIMARIES[case]]
plan, lean = streamed_run(warm, 7)
sources = streamed_sources(plan, lean.light, muons={0: (lean.particles, 1)} if MUON else None)
transport(components(sources))
transport(stored_parts(sim.run(warm, seed=7))[0], time_origin_ns=sources[0].time_origin_ns)

# streamed: light sink with families, no steps
began = time.perf_counter()
plan, lean = streamed_run(primaries, SEED)
record["geant4_streamed_s"] = time.perf_counter() - began
light = lean.light
record["steps"] = np.asarray(light["steps"]).tolist()
record["kept_steps"] = [len(x) for x in light["kept_steps"]]
record["finest_cells"] = [len(x) for x in light["cell_key"]]
fam = light["cell_key"][0][:, 7]
record["families"] = int(len(np.unique(fam)))
record["soft_finest_cells"] = int(np.count_nonzero(fam == SOFT_FAMILY))
began = time.perf_counter()
sources = streamed_sources(plan, light, muons={0: (lean.particles, 1)} if MUON else None, release_cells=True)
record["cells_s"] = time.perf_counter() - began
record["elements"] = [len(s) for s in sources]
streamed_components = components(sources)
clock = sources[0].time_origin_ns
began = time.perf_counter()
streamed = transport(streamed_components)
record["lighthit_streamed_s"] = time.perf_counter() - began
record["peak_after_streamed_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2
del lean, light

# reference: the same event with steps and every particle
began = time.perf_counter()
full = sim.run(primaries, seed=SEED)
record["geant4_stored_s"] = time.perf_counter() - began
record["rows"] = int(len(full.tracks))
parts, muon = stored_parts(full)
record["stored_elements"] = [int(muon.sum()), int((~muon).sum())]
del full
began = time.perf_counter()
stored = transport(parts, time_origin_ns=clock)
record["lighthit_stored_s"] = time.perf_counter() - began
record["peak_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2

# comparison on the OMs active in both
a, b = np.asarray(streamed.charge_components_pe, float), np.asarray(stored.charge_components_pe, float)
both = np.asarray(streamed.active, bool) & np.asarray(stored.active, bool)
record["active"] = [int(np.sum(streamed.active)), int(np.sum(stored.active)), int(both.sum())]
cmp = {}
for order, name in enumerate(("0", "1", ">=2")):
    qa, qb = a[both, order], b[both, order]
    ba = np.asarray(streamed.components_pe)[both, :, order]
    bb = np.asarray(stored.components_pe)[both, :, order]
    cmp[name] = dict(stored_pe=float(qb.sum()), streamed_pe=float(qa.sum()),
                     bias=float(qa.sum() / qb.sum() - 1) if qb.sum() else None,
                     om_l1=float(np.abs(qa - qb).sum() / np.abs(qb).sum()) if qb.sum() else None,
                     bin_l1=float(np.abs(ba - bb).sum() / np.abs(bb).sum()) if np.abs(bb).sum() else None)
qa, qb = a[both].sum(1), b[both].sum(1)
cmp["total"] = dict(stored_pe=float(qb.sum()), streamed_pe=float(qa.sum()),
                    bias=float(qa.sum() / qb.sum() - 1), om_l1=float(np.abs(qa - qb).sum() / qb.sum()),
                    om_max_rel=float(np.max(np.abs(qa - qb) / qb)))
record["compare"] = cmp
(outdir / f"{case}.json").write_text(json.dumps(record, indent=1))
print(json.dumps(record), flush=True)
