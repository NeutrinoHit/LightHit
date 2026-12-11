"""NTSim's former check script of the LightHit prompt, recomputed with LightHit.

* ``ntsim-compare-expected-pe`` (ntsim ``run/compare_expected_pe.py``): the
  script compared the charge of orders 0 and 0+1 of the photon Monte Carlo
  (the stored Geant4 tracks replayed with one and two photon-flight segments)
  with LightHit's prompt orders 0 and 1 on the same event. The cases take the
  Monte-Carlo hits with their scattering order (``photon_mc.py --orders``,
  ``inputs/mc``) and the prompt route on the Monte Carlo's own steps.
"""
from __future__ import annotations

import json

import numpy as np

from .cases import case
from .inputs import inputs_dir, load_steps

def _compare_expected(name, run_index=0):
    def run(ctx):
        base = inputs_dir() / "mc"
        stem = f"{name}-run{run_index}"
        ctx._note(base / f"{stem}-steps.npz", base / f"{stem}-hits.npz")
        steps, _ = load_steps(base / f"{stem}-steps.npz")
        with np.load(base / f"{stem}-hits.npz", allow_pickle=False) as data:
            phe, order = data["phe"], data["order"]
            mc_meta = json.loads(str(data["metadata"]))
        mc = {}
        for label, mask in (("order0", order == 0), ("order0+1", order <= 1), ("all", order >= 0)):
            mc[label] = dict(pe=float(phe[mask].sum()), sigma_pe=float(np.sqrt(np.square(phe[mask]).sum())),
                             hits=int(mask.sum()))
        response = ctx.kernel().transport_prompt(steps)
        q = np.asarray(response.charge_orders_pe, float).sum(axis=0)
        lighthit = {"order0": float(q[0]), "order0+1": float(q[0] + q[1])}
        ratios = {k: lighthit[k] / mc[k]["pe"] for k in lighthit}
        sigmas = {k: ratios[k] * mc[k]["sigma_pe"] / mc[k]["pe"] for k in lighthit}
        return dict(headline=dict(order0_ratio=ratios["order0"], order0_sigma=sigmas["order0"],
                                  order01_ratio=ratios["order0+1"], order01_sigma=sigmas["order0+1"],
                                  lighthit_order0_pe=lighthit["order0"],
                                  lighthit_order01_pe=lighthit["order0+1"],
                                  mc_order0_pe=mc["order0"]["pe"], mc_order01_pe=mc["order0+1"]["pe"]),
                    mc=mc, lighthit_prompt_pe=lighthit, mc_run=mc_meta)
    return run


for _name in ("electron-100GeV", "muon-100GeV"):
    case("ntsim-compare-expected-pe", f"{_name}-run0", kind="metrics", warmup=False,
         notes="compare_expected_pe.py: photon-MC orders 0 and 0+1 against the default prompt "
               "route on the Monte Carlo's own steps")(_compare_expected(_name))
