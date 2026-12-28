"""Pseudo nu_tau CC event through Geant4 with the light sink, and through its stored steps.

    LIGHTHIT_DATA=<glass bundle> LIGHTHIT_G4_DATA=<Geant4 data> \
    PYTHONPATH=src:<lighthit-g4>/src:<pythia8mc target> \
        python scripts/route_speed/nutau_stream.py stream WORK [THREADS ...]
        python scripts/route_speed/nutau_stream.py steps WORK [THREADS]

The event of 2026-11-25: E_nu = 200 TeV, y = 0.25, hadrons 50 TeV (five
hadrons), tau 150 TeV along the neutrino, Pythia 8 tau decay, seed 589, here
placed in the first cluster of the glass kit (its centre plus (-15, 10, -60) m).
Light components: 0 the hadronic vertex, 1 the tau and its own secondaries,
2 the tau decay products.

``stream``: Geant4 once keeping only the light (sink), once more with the
steps written to WORK/nutau.h5 (the same light is checked; both skipped when
WORK/light.npz exists), then :class:`lighthit.event.EventTransport` on the
streamed showers for every THREADS. ``steps``: the same event from WORK/nutau.h5 through the stored-step
shower route on the streamed clock, in its own process (its own peak memory),
and the comparison. Results: WORK/*.json, WORK/*.npz.
"""
import json
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments")]
from harness.context import Context                      # noqa: E402

from lighthit.geometry import identifier
from lighthit.event import EventTransport, SourceComponent   # noqa: E402

mode, work = sys.argv[1], Path(sys.argv[2])
threads = [int(t) for t in sys.argv[3:]] or [64]
work.mkdir(parents=True, exist_ok=True)

E_NU_TEV, Y, SEED = 200.0, 0.25, 589
DIRECTION = tuple(np.array([0.45, -0.25, 0.86]) / np.linalg.norm([0.45, -0.25, 0.86]))
HADRONS_TEV = [(211, 18.0), (-211, 14.0), (111, 10.0), (2212, 5.0), (2112, 3.0)]
TAU_UID = len(HADRONS_TEV) + 1
LABELS = ["hadronic cascade", "tau track", "tau decay cascade"]


def peak_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2   # Linux: kB


def save(name, response):
    np.savez(work / f"{name}.npz", charge=np.asarray(response.charge_components_pe),
             bins=np.asarray(response.components_pe), active=np.asarray(response.active),
             origin=np.asarray(response.time_origin_ns))
    meta = response.metadata
    keep = dict(elapsed_seconds=meta.get("elapsed_seconds"), cpu_seconds=meta.get("cpu_seconds"),
                completion_rounds=meta.get("completion_rounds"),
                components=[dict(label=c.get("label"), elements=c.get("elements"),
                                 runs=[dict(r, receivers=(r["receivers"] if r["receivers"] == "all"
                                                          else len(r["receivers"])))
                                       for r in c.get("runs", [])])
                            for c in meta.get("event_components", [])])
    (work / f"{name}-meta.json").write_text(json.dumps(keep, indent=1, default=str))


kernel = Context().kernel()
transport = EventTransport(kernel)
route_kernel = transport.shower_route().kernel
cluster = identifier(kernel.detector, "cluster_id", default=np.zeros(len(kernel.detector), int))
VERTEX = tuple(kernel.detector.positions_m[cluster == min(cluster)].mean(axis=0) + np.array([-15.0, 10.0, -60.0]))

if mode == "stream":
    from lighthit.streamed import StreamPlan, streamed_showers

    plan = StreamPlan.of(route_kernel, VERTEX, axis=DIRECTION, components=3)
    stored = work / "light.npz"
    if not stored.exists():
        from lighthit_g4 import Config, LightSink, Primary, Simulation, Writer, decay_vertex
        primaries = ([Primary(pdg, e * 1e3, VERTEX, DIRECTION) for pdg, e in HADRONS_TEV]
                     + [Primary(15, E_NU_TEV * (1 - Y) * 1e3, VERTEX, DIRECTION, polarization=-1.0)])
        options = dict(components=[0] * len(HADRONS_TEV) + [1],
                       decay_components=[None] * len(HADRONS_TEV) + [2])
        sim = Simulation(Config(tau_decayer="pythia", seed=1, center_m=VERTEX))
        sink = LightSink(plan, threads=max(threads))
        record = dict(vertex_m=list(VERTEX), sink_threads=sink.threads, margin_bins=plan.margin_bins)
        began = time.perf_counter()
        lean = sim.run(primaries, seed=SEED, light=sink, tracks=False, particles="primaries", **options)
        record["geant4_light_only_s"] = time.perf_counter() - began
        record["peak_after_light_only_GB"] = peak_gb()
        record["particles_kept"] = int(len(lean.particles))
        light = lean.light
        record["steps"] = light["steps"].tolist()
        record["finest_cells"] = [int(len(k)) for k in light["cell_key"]]
        decay_m, decay_ns = decay_vertex(lean, TAU_UID)
        record["tau_length_m"] = float(np.linalg.norm(np.asarray(decay_m) - np.asarray(VERTEX)))
        print("light only", json.dumps(record), flush=True)
        began = time.perf_counter()
        full = sim.run(primaries, seed=SEED, light=sink, **options)
        record["geant4_steps_and_light_s"] = time.perf_counter() - began
        record["track_rows"] = int(len(full.tracks))
        record["same_light"] = bool(all(np.array_equal(full.light[k], light[k])
                                        for k in ("charge", "bins", "earliest_ns", "steps")))
        with Writer(work / "nutau.h5", sim) as out:
            out.write(full)
        del full
        np.savez(stored, **{k: v for k, v in light.items() if not k.startswith("cell_")},
                 **{f"cell_key_{k}": v for k, v in enumerate(light["cell_key"])},
                 **{f"cell_sums_{k}": v for k, v in enumerate(light["cell_sums"])})
        (work / "geant4.json").write_text(json.dumps(record, indent=1))
        print("geant4", json.dumps(record), flush=True)
    saved = np.load(stored)
    light = {k: saved[k] for k in saved.files if not k.startswith("cell_")}
    light["cell_key"] = [saved[f"cell_key_{k}"] for k in range(3)]
    light["cell_sums"] = [saved[f"cell_sums_{k}"] for k in range(3)]
    record = json.loads((work / "geant4.json").read_text())
    began = time.perf_counter()
    showers = streamed_showers(plan, light, labels=LABELS, release_cells=True)
    record["cells_s"] = time.perf_counter() - began
    record["cell_elements"] = [len(s) for s in showers]
    record["cells_per_level"] = [s.info["per_level"] for s in showers]
    print("cells", record["cells_s"], record["cell_elements"], record["cells_per_level"], flush=True)
    np.save(work / "streamed_origin.npy", showers[0].time_origin_ns)
    components = [SourceComponent("shower", s, label=l) for s, l in zip(showers, LABELS)]
    for count in threads:
        route = EventTransport(kernel, threads=count)
        began = time.perf_counter()
        response = route(components)     # numba kernels are cached; no warm-up
        record[f"transport_streamed_{count}_threads_s"] = time.perf_counter() - began
        save(f"streamed-{count}", response)
        print("transport", count, record[f"transport_streamed_{count}_threads_s"], flush=True)
    record["charge_pe_by_order"] = np.asarray(response.charge_components_pe).sum(axis=0).tolist()
    record["active_oms"] = int(np.asarray(response.active).sum())
    record["peak_GB"] = peak_gb()
    (work / "stream.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record))

elif mode == "steps":
    from lighthit.sources import G4Shower
    from lighthit_g4 import read_event

    record = {}
    began = time.perf_counter()
    event = read_event(work / "nutau.h5", 0)
    parts = event.particles
    uid, parent = parts["uid"], parts["parent_uid"]
    group = np.full(len(parts), -1)
    group[(parent == 0) & (uid != TAU_UID)] = 0
    group[uid == TAU_UID] = 1
    group[(parent == TAU_UID) & (parts["creator"] == b"Decay")] = 2
    index = np.searchsorted(uid, parent)
    while np.any(group < 0):
        unknown = np.flatnonzero(group < 0)
        group[unknown] = group[index[unknown]]
    del event, parts, parent, index
    elements = replace(G4Shower.from_hdf5(work / "nutau.h5", 0).elements, cone_model="spectral")
    element_group = group[np.searchsorted(uid, elements.uid)]
    sources = [elements.subset(element_group == g) for g in range(3)]
    del elements, element_group
    record["read_s"] = time.perf_counter() - began
    record["elements"] = [len(s.length_m) for s in sources]
    components = [SourceComponent("shower", s, label=l) for s, l in zip(sources, LABELS)]
    origin = np.load(work / "streamed_origin.npy")
    route = EventTransport(kernel, threads=threads[0])
    began = time.perf_counter()
    response = route(components, time_origin_ns=origin)
    record[f"transport_steps_{threads[0]}_threads_s"] = time.perf_counter() - began
    record["peak_GB"] = peak_gb()
    save("steps", response)
    streamed = np.load(sorted(work.glob("streamed-*.npz"))[0])
    q, q0 = streamed["charge"], np.asarray(response.charge_components_pe)
    b, b0 = streamed["bins"], np.asarray(response.components_pe)
    both = streamed["active"] & np.asarray(response.active)
    record["active"] = [int(streamed["active"].sum()), int(np.asarray(response.active).sum()), int(both.sum())]
    record["charge_pe_by_order_steps"] = q0.sum(axis=0).tolist()
    record["charge_pe_by_order_streamed"] = q.sum(axis=0).tolist()
    for o in range(3):
        record[f"order{o}"] = dict(
            bias=float(q[:, o].sum() / q0[:, o].sum() - 1),
            om_l1=float(np.abs(q[:, o] - q0[:, o]).sum() / np.abs(q0[:, o]).sum()),
            bin_l1=float(np.abs(b[both, :, o] - b0[both, :, o]).sum() / np.abs(b0[both, :, o]).sum()))
    (work / "steps.json").write_text(json.dumps(record, indent=1))
    print(json.dumps(record))
