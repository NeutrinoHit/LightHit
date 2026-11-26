"""Order 1 of the shower route: former and current first-entry settings against a converged one.

    LIGHTHIT_DATA=<glass bundle> NUMBA_NUM_THREADS=1 PYTHONPATH=src \
        python scripts/route_speed/order1_settings.py electron-1TeV

Events: experiments/inputs/<event>-steps.npz (experiments/regenerate_inputs.py).
Reference: no parent pixels, width cubature tolerance 1e-4. Former: the
settings before 2026-11-26 (tolerance 1/36, no parents). Current:
ShowerConfig(). Same steps and clock; printed per setting: order-1 bias, OM
L1 and bin L1 on the OMs active in both, and the prompt (orders 0-1) time.
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "experiments")]
from harness.context import Context                  # noqa: E402
from harness.inputs import load_steps, inputs_dir    # noqa: E402

from lighthit.shower import ShowerTransport, ShowerConfig   # noqa: E402

name = sys.argv[1]
kernel = Context().kernel()
steps, _ = load_steps(inputs_dir() / f"{name}-steps.npz")
base = ShowerConfig()
former = replace(base.prompt, fine_covariance_tolerance=None, fine_parent_pixel_face=0)
configs = {"reference": replace(base, prompt=replace(former, fine_covariance_tolerance=1e-4)),
           "former": replace(base, prompt=former), "current": base}
results, origin = {}, None
for label, config in configs.items():
    route = ShowerTransport(kernel, config=config)
    if label == "reference":
        route(replace(steps))                      # compilation
    began = time.perf_counter()
    response = route(replace(steps), time_origin_ns=origin)
    wall = time.perf_counter() - began
    origin = np.asarray(response.time_origin_ns) if origin is None else origin
    results[label] = (response, wall)
reference = results["reference"][0]
q0, b0 = np.asarray(reference.charge_components_pe), np.asarray(reference.components_pe)
active = np.asarray(reference.active)
row = dict(event=name, steps=len(steps.length_m))
for label in ("former", "current"):
    response, wall = results[label]
    q, b = np.asarray(response.charge_components_pe), np.asarray(response.components_pe)
    both = active & np.asarray(response.active)
    row[label] = dict(wall_s=round(wall, 1), prompt_s=round(response.metadata["timings"]["prompt_seconds"], 1),
                      bias=q[:, 1].sum() / q0[:, 1].sum() - 1,
                      om_l1=np.abs(q[:, 1] - q0[:, 1]).sum() / q0[:, 1].sum(),
                      bin_l1=np.abs(b[both, :, 1] - b0[both, :, 1]).sum() / np.abs(b0[both, :, 1]).sum(),
                      active_same=bool(np.array_equal(active, response.active)))
print(json.dumps(row))
