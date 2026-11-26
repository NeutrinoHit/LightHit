"""MuonTransport settings on one regenerated muon: time and difference from JointMuonConfig().

    LIGHTHIT_DATA=<glass bundle> NUMBA_NUM_THREADS=1 PYTHONPATH=src \
        python scripts/route_speed/muon_settings.py muon-1TeV-check

Variants: the former settings (JointMuonConfig(), also the reference), the
direct ring alone, the folded secondary >=2 alone, the order-1 settings
alone, and route_config() (all of them). The
first call compiles and is not timed. Printed per variant: wall time, order-0,
secondary-Q1 and secondary->=2 times, and bias, OM L1 and bin L1 per order on
the OMs evaluated in both.
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments")]
from harness.context import Context                     # noqa: E402

from lighthit.muon import MuonTransport                  # noqa: E402
from lighthit.muon.api import route_config               # noqa: E402
from lighthit.muon.joint_muon import JointMuonConfig     # noqa: E402

name = sys.argv[1]
context = Context()
steps, ancestry, uid = context.muon_source(name)
current = route_config()
variants = {"former": JointMuonConfig(), "ring": JointMuonConfig(ballistic_method="ring"),
            "fold": JointMuonConfig(ge2_fold=True),
            "order1": JointMuonConfig(first_prompt=current.first_prompt),
            "current": current}
reference = None
for number, (label, config) in enumerate(variants.items()):
    route = MuonTransport(context.kernel(), config=config)
    if number == 0:
        route(steps, ancestry, primary_uid=uid)            # compilation
    began = time.perf_counter()
    response = route(steps, ancestry, primary_uid=uid)
    wall = time.perf_counter() - began
    q, b = np.asarray(response.charge_components_pe), np.asarray(response.components_pe)
    fine = np.asarray(response.metadata["fine_charge_mask"])
    secondary = response.metadata["batches"][0]["secondary"] if response.metadata["batches"] else {}
    row = dict(event=name, variant=label, wall_s=round(wall, 1),
               order0_s=round(response.metadata["ballistic_seconds"], 2),
               secondary_q1_s=round((secondary.get("first_metadata") or {}).get("cpu_s", 0.0), 1),
               secondary_ge2_s=round(secondary.get("ge2_batched_apply_cpu_s", 0.0), 1))
    if reference is None:
        reference = (q, b, fine)
    else:
        q0, b0, f0 = reference
        both = fine & f0
        for k in range(3):
            row[f"order{k}"] = dict(bias=q[both, k].sum() / q0[both, k].sum() - 1,
                                    om_l1=np.abs(q[both, k] - q0[both, k]).sum() / q0[both, k].sum(),
                                    bin_l1=np.abs(b[both, :, k] - b0[both, :, k]).sum()
                                    / np.abs(b0[both, :, k]).sum())
    print(json.dumps(row), flush=True)
