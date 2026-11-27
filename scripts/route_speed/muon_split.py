"""Light of the muon secondaries: per packet, in axial pieces, or as a shower component.

    LIGHTHIT_DATA=<glass bundle> PYTHONPATH=src \
        python scripts/route_speed/muon_split.py EVENT WORK THREADS [route ...]

EVENT is a muon input of the harness (muon-100GeV, muon-1TeV, ...),
``file:<stem>`` for the muon part of ``experiments/inputs/<stem>-steps.npz``
and ``-parts.npz``, or ``mc:<stem>`` for a photon Monte-Carlo event of
``experiments/inputs/mc`` (its muon part). Routes:

* ``muon``: ``MuonTransport`` with ``route_config()`` and
  ``first_source='packets'`` (one grouped call per packet, the setting
  before 2026-11-27), the reference;
* ``axial``: ``route_config()`` (secondary order 1: the shower and hadronic
  families from ``first_axial_family_GeV`` per packet, all other secondary
  steps in one grouped call per ``first_axial_m`` piece along the muon;
  AXIAL_M and FAMILY_GEV in the environment override them);
* ``split``: ``EventTransport`` of two components, the muon's own steps on
  the muon route and all other steps as one shower component (shower route)
  on the event clock.

Every route runs once to compile (not timed; NO_WARMUP=1 skips it once the
numba kernels are cached) and once timed, in this process;
results go to WORK/EVENT-ROUTE.npz and .json. Every other route present in
WORK is compared with ``muon`` (bias, OM L1, bin L1 per order on the OMs
active in both): WORK/EVENT-compare.json. For an MC event the photon Monte
Carlo metrics of experiments/harness/cases_mc.py are added per route.
"""
import json
import os
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments")]
from harness.context import Context                     # noqa: E402

from lighthit.event import EventTransport, SourceComponent   # noqa: E402
from lighthit.muon import MuonTransport                  # noqa: E402
from lighthit.muon.api import route_config               # noqa: E402

name, work, threads = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3])
routes = sys.argv[4:] or ["muon", "axial"]
work.mkdir(parents=True, exist_ok=True)
stem = name.replace(":", "-")
context = Context()
kernel = context.kernel()


def peak_gb():
    scale = 1024 ** 3 if sys.platform == "darwin" else 1024 ** 2     # bytes / kB
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / scale


def file_source(base, stem_name):
    """(steps, ancestry, uid) of the muon part of a stored event (steps and parts files)."""
    from harness.inputs import load_steps
    steps, meta = load_steps(base / f"{stem_name}-steps.npz")
    muons = [i for i, p in enumerate(meta["parts"]) if p["kind"] == "muon"]
    if len(muons) != 1:
        raise ValueError(f"{stem_name} has {len(muons)} muon parts")
    index = muons[0]
    with np.load(base / f"{stem_name}-parts.npz", allow_pickle=False) as data:
        mask = np.zeros(len(steps.length_m), bool)
        mask[data[f"mask_{index}"]] = True
        prefix = f"ancestry_{index}_"
        ancestry = {k[len(prefix):]: data[k] for k in data.files if k.startswith(prefix)}
    return (steps if mask.all() else steps.subset(mask)), ancestry, meta["parts"][index]["primary_uid"]


def split(source, ancestry, uid):
    """The muon's own steps (muon component) and all other steps (shower component)."""
    primary = np.asarray(source.uid) == uid
    family = np.asarray(ancestry["element_family"])
    own = dict(ancestry, element_family=family[primary])
    if "element_pdgid" in ancestry:
        own["element_pdgid"] = np.asarray(ancestry["element_pdgid"])[primary]
    return [SourceComponent("muon", source.subset(primary), own, primary_uid=uid, label="muon"),
            SourceComponent("shower", source.subset(~primary), label="secondaries")]


if name.startswith(("mc:", "file:")):
    from harness.inputs import inputs_dir
    base = inputs_dir() / "mc" if name.startswith("mc:") else inputs_dir()
    steps, ancestry, uid = file_source(base, name.split(":", 1)[1])
else:
    steps, ancestry, uid = context.muon_source(name)


def run(route):
    if route in ("muon", "axial"):
        config = replace(route_config(), first_source="packets") if route == "muon" else replace(
            route_config(), first_source="axial",
            first_axial_m=float(os.environ.get("AXIAL_M", route_config().first_axial_m)),
            first_axial_family_GeV=float(os.environ.get("FAMILY_GEV",
                                                         route_config().first_axial_family_GeV)))
        transport = MuonTransport(kernel, config=config, threads=threads)
        call = lambda: transport(steps, ancestry, primary_uid=uid)        # noqa: E731
    elif route == "split":
        transport = EventTransport(kernel, threads=threads)
        components = split(steps, ancestry, uid)
        call = lambda: transport(components)                              # noqa: E731
    else:
        raise ValueError(route)
    if not os.environ.get("NO_WARMUP"):
        call()                                         # compilation (numba caches on disk)
    began, cpu = time.perf_counter(), time.process_time()
    response = call()
    record = dict(event=name, route=route, threads=threads,
                  wall_s=time.perf_counter() - began, cpu_s=time.process_time() - cpu,
                  peak_GB=peak_gb(), active=int(np.asarray(response.active).sum()),
                  charge_pe_by_order=np.asarray(response.charge_components_pe).sum(0).tolist())
    meta = response.metadata
    if route == "split":
        record["components"] = [dict(label=c["label"], kind=c["kind"], elements=c["elements"],
                                     charge_pe=c["charge_pe"],
                                     cpu_s=[r["cpu_seconds"] for r in c["runs"]],
                                     receivers=[r["receivers"] if r["receivers"] == "all"
                                                else len(r["receivers"]) for r in c["runs"]])
                                for c in meta["event_components"]]
    else:
        record["evaluated"] = int(np.sum(meta["fine_charge_mask"]))
        record["batches"] = []
        for batch in meta["batches"]:
            secondary = batch["secondary"]
            first = secondary.get("first_metadata") or {}
            record["batches"].append(dict(
                receivers=batch["receivers"], primary_cpu_s=batch["primary"].get("cpu_seconds"),
                secondary_cpu_s=secondary["cpu_s"], secondary_q1_cpu_s=first.get("cpu_s"),
                secondary_ge2_apply_cpu_s=secondary["ge2_batched_apply_cpu_s"]))
    if route == "axial":
        record["axial_m"] = config.first_axial_m
        record["family_GeV"] = config.first_axial_family_GeV
    np.savez(work / f"{stem}-{route}.npz", charge=np.asarray(response.charge_components_pe),
             bins=np.asarray(response.components_pe), active=np.asarray(response.active),
             origin=np.asarray(response.time_origin_ns))
    (work / f"{stem}-{route}.json").write_text(json.dumps(record, indent=1, default=str))
    print(json.dumps(record, default=str), flush=True)


def mc_metrics(saved):
    """Photon MC metrics of cases_mc.py for one saved response."""
    from harness.inputs import inputs_dir
    with np.load(inputs_dir() / "mc" / f"{name[3:]}-hits.npz", allow_pickle=False) as data:
        hit_uid, t, phe = data["uid"], data["t_ns"], data["phe"]
    uids = np.asarray(kernel.detector.identifiers["uid"]).astype(np.int64)
    row = {int(u): i for i, u in enumerate(uids)}
    index = np.array([row[int(u)] for u in hit_uid], int)
    n = len(uids)
    mc, mc_var = np.bincount(index, phe, n), np.bincount(index, phe ** 2, n)
    q = saved["charge"].sum(1)
    sel = (q >= 0.1) | (mc >= 0.1)
    sigma = np.sqrt(np.where(mc_var > 0, mc_var, np.maximum(q, 1e-12)))
    pulls = (q[sel] - mc[sel]) / sigma[sel]
    edges = np.asarray(kernel.config.relative_time_edges_ns)
    l1 = []
    bins = saved["bins"].sum(2)
    for om in np.flatnonzero((q >= 1.0) & (mc >= 1.0) & saved["active"]):
        mine = index == om
        hist, _ = np.histogram(t[mine] - saved["origin"][om], bins=edges, weights=phe[mine])
        if hist.sum() > 0 and bins[om].sum() > 0:
            l1.append(float(np.abs(hist / hist.sum() - bins[om] / bins[om].sum()).sum()))
    return dict(lighthit_pe=float(q.sum()), mc_pe=float(mc.sum()),
                mc_total_sigma_pe=float(np.sqrt(mc_var.sum())), total_ratio=float(q.sum() / mc.sum()),
                pull_rms=float(np.sqrt(np.mean(pulls ** 2))), pull_mean=float(np.mean(pulls)),
                oms_compared=int(sel.sum()),
                bright_profile_l1_median=float(np.median(l1)) if l1 else None, bright_oms=len(l1))


for route in routes:
    run(route)

present = [r for r in ("muon", "axial", "split") if (work / f"{stem}-{r}.npz").exists()]
out = dict(event=name)
if "muon" in present:
    ref = np.load(work / f"{stem}-muon.npz")
    for route in present[1:]:
        new = np.load(work / f"{stem}-{route}.npz")
        both = ref["active"] & new["active"]
        q0, q, b0, b = ref["charge"], new["charge"], ref["bins"], new["bins"]
        row = dict(active=[int(ref["active"].sum()), int(new["active"].sum()), int(both.sum())],
                   same_clock=bool(np.allclose(ref["origin"], new["origin"], rtol=0, atol=1e-9)))
        for k in range(3):
            row[f"order{k}"] = dict(
                bias=float(q[both, k].sum() / q0[both, k].sum() - 1),
                om_l1=float(np.abs(q[both, k] - q0[both, k]).sum() / np.abs(q0[both, k]).sum()),
                bin_l1=float(np.abs(b[both, :, k] - b0[both, :, k]).sum()
                             / np.abs(b0[both, :, k]).sum()))
        out[route] = row
if name.startswith("mc:"):
    out["photon_mc"] = {r: mc_metrics(np.load(work / f"{stem}-{r}.npz")) for r in present}
(work / f"{stem}-compare.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out), flush=True)
