#!/usr/bin/env python
"""Who emits the Cherenkov light of an event, by the origin of the emitting particle.

    python experiments/light_origin.py NAME [--run N] [--out FILE]

Regenerates the Geant4 event NAME of experiments/regenerate_inputs.py (same
generator and seed as photon_mc.py NAME --run N) to read the parent and the
creator process of every particle, then sums

* the emitted light: per charged step coefficient0 times the Cherenkov
  integral over the NTSim water window, sum over 200 wavelengths of
  max(0, 1 - 1/(beta n)^2) lambda^-2 dlambda (n the phase index of bgvd.Water);
* the detected charge: the phe of the photon-MC hits of run N, by the
  emitting track_uid, with the sum of squared weights for its error;

by the emitting particle (emitter), the process that created it
(creator), the first secondary of the primary (family; muon knock-on
electrons split at 0.1 GeV kinetic energy) and the origin: for e+- the
first non-electromagnetic ancestor of its electromagnetic chain (the primary
cascade, pi0 decay, other meson decays, a neutron capture or interaction, a
muon process, delta electrons of hadrons, nuclear gamma of hadron
interactions), otherwise the particle type. Needs the NTSim environment and
inputs/mc/NAME-run<N>-{steps,hits}.npz written on the same machine.
"""
import argparse
import collections
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("name")
parser.add_argument("--run", type=int, default=900)
parser.add_argument("--out", default=None)
args = parser.parse_args()
name, run = args.name, args.run
out = args.out or str(HERE / "results" / "light-origin" / f"{name}-run{run}.json")
Path(out).parent.mkdir(parents=True, exist_ok=True)
H = str(HERE)
from regenerate_inputs import generate
from ntsim import bgvd

EM = {11, -11, 22}
def kind(pdg):
    a = abs(pdg)
    return {11: "e", 22: "gamma", 13: "mu", 211: "pi", 321: "K", 2212: "p", 2112: "n", 111: "pi0"}.get(a, "other")

ev = generate(name, Path(tempfile.mkdtemp()))
node = {}                                     # uid -> (pdg, parent, creator, E_GeV)
for g in ev.tracks.values():
    uid = np.asarray(g.uid, np.int64); md = g.metadata
    par = np.asarray(md["parent_uid"]); proc = np.asarray(md["process_name"]); pdg = np.asarray(g.pdgid)
    E = np.asarray(g.Etot_GeV)
    u, first = np.unique(uid, return_index=True)
    for k, i in zip(u, first):
        p = proc[i]; p = p.decode() if isinstance(p, bytes) else str(p)
        if int(k) not in node:
            node[int(k)] = (int(pdg[i]), int(par[i]), p, float(E[i]))
for g in ev.particles.values():               # primaries and particles without tracks
    for k, p, e in zip(np.asarray(g.uid), np.asarray(g.pdgid), np.asarray(g.Etot_GeV)):
        node.setdefault(int(k), (int(p), -1, "Primary", float(e)))
pdgs = collections.Counter(kind(v[0]) for v in node.values())
missing = sum(1 for v in node.values() if v[1] >= 0 and v[1] not in node)

primary_set = set(k for k, v in node.items() if v[1] < 0 or v[1] not in node)
_top, _neu, _fam = {}, {}, {}

def walk(uid, memo, step):
    """Iterative memoised walk up the parents: step(uid) -> ('done', value) or ('up', None)."""
    path = []
    while uid not in memo:
        state, value = step(uid)
        if state == "done":
            memo[uid] = value; break
        path.append(uid); uid = node[uid][1]
    value = memo[uid]
    for u in path:
        memo[u] = value
    return value

def em_top(uid):          # the first particle of the EM chain that contains uid
    def step(u):
        par = node[u][1]
        if u in primary_set or node[par][0] not in EM or par in primary_set and kind(node[par][0]) == "e":
            return "done", u
        return "up", None
    return walk(uid, _top, step)

def has_neutron(uid):
    def step(u):
        if u in primary_set: return "done", False
        if kind(node[node[u][1]][0]) == "n": return "done", True
        return "up", None
    return walk(node[uid][1], _neu, step) if uid not in primary_set else False

def family(uid):          # first secondary of the primary
    def step(u):
        if u in primary_set: return "done", None
        if node[u][1] in primary_set: return "done", u
        return "up", None
    return walk(uid, _fam, step)

def classify(uid):
    pdg, par, creator, E = node[uid]
    emitter = kind(pdg)
    fam = family(uid)
    famproc = node[fam][2] if fam is not None else None
    famE = node[fam][3] if fam is not None else None
    if uid in primary_set:
        return dict(emitter=emitter, creator="primary", origin="primary itself", neutron=False, family="primary itself")
    neutron = has_neutron(uid)
    if emitter == "e":
        top = em_top(uid); topproc = node[top][2]
        anc = node[top][1]
        ak = kind(node[anc][0]) if anc in node else None
        if top in primary_set or anc in primary_set and ak == "e":
            origin = "EM cascade of the primary"
        elif ak == "pi0":
            origin = "pi0 -> gamma gamma"
        elif ak == "n":
            origin = "neutron capture gamma" if topproc.startswith("nCapture") else "neutron interactions"
        elif ak == "mu":
            origin = {"muIoni": "muon: delta electrons", "muPairProd": "muon: pair production",
                      "muBrems": "muon: bremsstrahlung", "Decay": "muon decay electrons"}.get(topproc, "muon: other EM")
        elif topproc.endswith("Ioni"):
            origin = "delta electrons of hadrons"
        elif topproc == "Decay":
            origin = "eta and other meson decays"
        else:
            origin = "nuclear gamma of hadron interactions"
    else:
        origin = {"pi": "charged pions", "p": "protons", "K": "kaons", "mu": "muons"}.get(emitter, "other charged")
    label = famproc
    if famproc == "muIoni":
        label = "muIoni, delta < 0.1 GeV" if famE is not None and famE < 0.1 + 0.000511 else "muIoni, delta >= 0.1 GeV"
    return dict(emitter=emitter, creator=creator, origin=origin, neutron=neutron, family=label)

# emitted light per step: photons in the MC window, sum over lambda of max(0, 1 - 1/(beta n)^2) lambda^-2
water = bgvd.Water()
lam = np.asarray(water.wavelength_nm, float); n = np.asarray(water.phase_refraction_index, float)
grid = np.linspace(lam.min(), lam.max(), 200); ng = np.interp(grid, lam, n); dl = np.gradient(grid)
steps = np.load(f"{H}/inputs/mc/{name}-run{run}-steps.npz")
c0, beta, suid = steps["coefficient0"], steps["beta"], steps["uid"]
light = np.zeros(len(c0))
for a in range(0, len(c0), 200000):
    b = beta[a:a + 200000, None]
    light[a:a + 200000] = c0[a:a + 200000] * (np.clip(1 - 1 / (b * ng) ** 2, 0, None) * grid ** -2 * dl).sum(1)
hits = np.load(f"{H}/inputs/mc/{name}-run{run}-hits.npz")
huid, phe = hits["track_uid"], hits["phe"]

cache = {}
def cat(u):
    u = int(u)
    if u not in cache:
        cache[u] = classify(u) if u in node else dict(emitter="unknown", creator="unknown", origin="unknown", neutron=False, family=None)
    return cache[u]

def tally(uids, weights):
    out = collections.defaultdict(lambda: collections.Counter())
    order = np.argsort(uids); us, start = np.unique(uids[order], return_index=True)
    sums = np.add.reduceat(weights[order], start) if len(us) else []
    sq = np.add.reduceat(weights[order] ** 2, start) if len(us) else []
    for u, s, q in zip(us, sums, sq):
        c = cat(u)
        for key in ("emitter", "creator", "origin", "family"):
            out[key][str(c[key])] += s
            out[key + "_w2"][str(c[key])] += q
        out["neutron"][str(c["neutron"])] += s
    return {k: dict(v) for k, v in out.items()}

meta = json.loads(str(steps["metadata"])) if "metadata" in steps.files else {}
res = dict(event=name, run=run, nodes=len(node), node_kinds=dict(pdgs), missing_parents=missing,
           steps=len(c0), step_uids_known=float(np.isin(suid, list(node)).mean()),
           hit_uids_known=float(np.isin(huid, list(node)).mean()) if len(huid) else None,
           emitted=tally(suid, light), detected=tally(huid, phe), total_phe=float(phe.sum()),
           primaries=[(k, node[k][0], node[k][3]) for k in sorted(primary_set)][:20])
json.dump(res, open(out, "w"), indent=1)
print(name, "nodes", len(node), "missing", missing, "steps known", res["step_uids_known"], "hits known", res["hit_uids_known"])
