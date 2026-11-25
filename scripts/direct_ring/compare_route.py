"""The shower route (direct ring, emission cells) against the first-entry route on the steps.

    LIGHTHIT_DATA=<glass bundle> NUMBA_NUM_THREADS=1 PYTHONPATH=src \
        python scripts/direct_ring/compare_route.py electron-1TeV [--variants ring ring+cells]
        [--calls 2] [--references DIR] [--out DIR]
Events: experiments/inputs/<event>-steps.npz (experiments/regenerate_inputs.py).
The first-entry route on the original steps (the route before 2026-11-25) is
computed first and stored in --references (an existing file is reused).
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT / "experiments")]
from harness.context import Context                 # noqa: E402
from harness.inputs import load_steps, inputs_dir   # noqa: E402
from harness.metrics import compare                 # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("event")
p.add_argument("--variants", nargs="+", default=["ring", "ring+cells"])
p.add_argument("--calls", type=int, default=2)
p.add_argument("--references", type=Path, default=ROOT / ".work" / "direct-ring-references")
p.add_argument("--out", type=Path, default=ROOT / ".work" / "direct-ring-results")
a = p.parse_args()

from lighthit.shower import ShowerTransport, ShowerConfig   # noqa: E402
from lighthit.emission_cells import EmissionCells            # noqa: E402

configs = {"first-entry": ShowerConfig(direct="first-entry", cells=None),
           "ring": ShowerConfig(direct="ring", cells=None),
           "ring+cells": ShowerConfig(direct="ring", cells=EmissionCells())}
kernel = Context().kernel()
steps, _ = load_steps(inputs_dir() / f"{a.event}-steps.npz")
a.references.mkdir(parents=True, exist_ok=True)
a.out.mkdir(parents=True, exist_ok=True)
ref_path = a.references / f"{a.event}-steps.npz"
rows = []
if not ref_path.is_file():
    route = ShowerTransport(kernel, config=configs["first-entry"])
    route.tables()
    t = time.perf_counter()
    r = route(replace(steps))
    wall = time.perf_counter() - t
    np.savez(ref_path, charge_components_pe=np.asarray(r.charge_components_pe),
             components_pe=np.asarray(r.components_pe), active=np.asarray(r.active),
             time_origin_ns=np.asarray(r.time_origin_ns),
             meta=json.dumps(dict(event=a.event, steps=len(steps), wall_s=wall,
                                  prompt_timings=(r.metadata or {}).get("prompt_timings"))))
    print(f"{a.event} first-entry (reference, first call with compilation): {wall:.1f} s", flush=True)
ref = dict(np.load(ref_path))
for name in a.variants:
    route = ShowerTransport(kernel, config=configs[name])
    route.tables()
    walls = []
    for _ in range(a.calls):          # the first call includes compilation
        t = time.perf_counter()
        r = route(replace(steps), time_origin_ns=ref["time_origin_ns"])
        walls.append(time.perf_counter() - t)
    m = compare(r, ref)
    meta = r.metadata or {}
    tim = meta.get("timings", {})
    pt = meta.get("prompt_timings") or {}
    row = dict(event=a.event, variant=name, wall_s=walls[-1], first_call_s=walls[0],
               direct_s=tim.get("direct_ring_seconds"), cells_s=tim.get("cells_seconds"),
               prompt_s=tim.get("prompt_seconds"), order1_s=pt.get("order1_seconds"),
               cells=meta.get("emission_cells"), metrics=m)
    rows.append(row)
    o = m["orders"]
    print(f"{a.event} {name}: {walls[-1]:.1f} s (first {walls[0]:.1f} s) direct {row['direct_s'] or 0:.2f} "
          f"cells {row['cells_s'] or 0:.2f} prompt {row['prompt_s']:.1f} order1 {row['order1_s'] or 0:.1f}"
          f" | cells {meta.get('emission_cells', {}) and {k: meta['emission_cells'][k] for k in ('elements', 'used')}}")
    for k, v in o.items():
        print(f"    {k:>5}: bias {v['charge_bias']*100:+.3f}%  OM L1 {v['om_charge_relative_l1']*100:.3f}%"
              f"  bin L1 {v['bin_l1']*100:.3f}%")
    print(f"    active: {m['active']}", flush=True)
(a.out / f"{a.event}-{time.strftime('%Y%m%d-%H%M%S')}.json").write_text(json.dumps(rows, indent=1, default=float))
