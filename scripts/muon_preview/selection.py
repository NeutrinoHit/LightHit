r"""The OM selection of the muon route against the full solve of every OM, on the golden muons.

The route (:class:`lighthit.muon.MuonTransport` with its screen,
``AdaptiveScreenConfig(scatter_margin=2)``) runs with
``audit_all_rejected=True``: after the selection rounds every OM left out is
solved too. The selection rounds are those of the route without the audit,
so the measurement shows which OMs the route solves and which it would miss.

Inputs: the golden muons, ``muon-1TeV`` (the 1 TeV muon of the data
bundle) and ``muon-300GeV`` (Geant4 300 GeV mu-, the muon's families), as
stored by ``.work/rewrite/golden/golden.py`` in ``data/inputs``; kernel and
tables of ``$LIGHTHIT_DATA`` (the glass bundle), the kernel configuration of
``experiments/harness/inputs.py``.

Printed per case: OMs, groups of the preview, OMs solved by the selection
(forced by the preview, sentinels), OMs at or above the threshold in the full
solve, and those of them that the selection missed (must be none); the
range of full over preview scattered charge on the OMs the selection
compares (:data:`lighthit.muon.adaptive_screen.INFORMATIVE_FRACTION` of the
threshold and above), the margin after the rounds, and the times. Written:
``<output>/selection-<case>.npz`` with one row per OM (preview, spread,
real-acceptance preview, forced, sentinel, selected, full charge by order),
read by the figures of ``notebooks/muon_preview.ipynb``.

Usage::

    LIGHTHIT_DATA=... PYTHONPATH=src:experiments python scripts/muon_preview/selection.py \
        [--inputs FOLDER] [--output .work/muon_preview] [--case muon-300GeV]
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import pickle
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
CASES = ("muon-1TeV", "muon-300GeV")
#: Where the golden inputs are looked for: ``$GOLDEN_INPUTS``, else the golden
#: folder of the main checkout or of the checkout that holds this worktree.
GOLDEN_INPUTS = [Path(os.environ["GOLDEN_INPUTS"])] if "GOLDEN_INPUTS" in os.environ else [
    ROOT / ".work" / "rewrite" / "golden" / "data" / "inputs",
    ROOT.parent / "rewrite" / "golden" / "data" / "inputs"]


def load_case(name: str, inputs: Path):
    """(source, ancestry, primary uid) of a golden muon, as ``golden.py`` builds them."""
    import lighthit as lh
    if name == "muon-1TeV":
        with open(inputs / "bundle-muon-1TeV.pkl", "rb") as stream:
            stored = pickle.load(stream)
        return lh.SpectralLightElements(**stored["steps"]), stored["ancestry"], 0
    from lighthit.sources import G4Shower
    from lighthit.streamed import particle_ancestry
    with open(inputs / "g4-muon-300GeV.pkl", "rb") as stream:
        stored = pickle.load(stream)
    steps = dataclasses.replace(G4Shower.from_rows(stored["rows"]).elements, cone_model="spectral",
                                direction_kappa=None)
    ancestry = particle_ancestry(stored["particles"], steps.uid, 1)
    muon = ancestry["element_family"] >= 0
    source = steps if np.all(muon) else steps.subset(muon)
    return source, dict(ancestry, element_family=ancestry["element_family"][muon]), 1


def measure(name: str, inputs: Path) -> dict:
    """Run the route with the audit on one golden muon; one array per OM."""
    import lighthit.muon.api as api
    from harness import inputs as harness
    from lighthit.muon import MuonTransport
    from lighthit.muon.adaptive_screen import AdaptiveScreenConfig

    kernel = harness.route_kernel()
    route = MuonTransport(kernel, screen=AdaptiveScreenConfig(scatter_margin=2., audit_all_rejected=True))
    source, ancestry, primary_uid = load_case(name, inputs)

    # keep the preview that the route makes
    previews = []
    make_preview = api.independent_preview

    def keep_preview(*args, **options):
        previews.append(make_preview(*args, **options))
        return previews[-1]

    api.independent_preview = keep_preview
    began = perf_counter()
    try:
        response = route(source, ancestry, primary_uid=primary_uid)
    finally:
        api.independent_preview = make_preview
    seconds = perf_counter() - began
    preview = previews[-1]
    audit = response.metadata["smart_screen"]
    count = len(kernel.detector.positions_m)
    selected = np.zeros(count, bool)
    audited = np.zeros(count, bool)
    for entry in audit["rounds"]:
        (audited if entry["round"] == "complete rejected audit" else selected)[entry["indices"]] = True
    sentinel = np.zeros(count, bool)
    sentinel[audit["sentinel_oms"]] = True
    return dict(case=name, threshold_pe=float(kernel.config.threshold_pe),
                positions_m=np.asarray(kernel.detector.positions_m),
                preview_pe=np.asarray(preview.charge_components_pe[:, 1:]),
                preview_sigma_pe=np.asarray(preview.sigma_pe),
                angular_preview_pe=np.asarray(preview.angular_scattered_pe),
                forced=np.asarray(preview.unsafe_mask), sentinel=sentinel, selected=selected,
                audited=audited, full_pe=np.asarray(response.charge_components_pe),
                margin=float(audit["margin"]), groups=int(preview.metadata["groups"]),
                elements=len(source), seconds=seconds,
                fine_seconds=np.array([entry["fine_seconds"] for entry in audit["rounds"]]))


def summary(record: dict) -> str:
    """The printed lines of one case."""
    threshold = record["threshold_pe"]
    full, preview = record["full_pe"], record["preview_pe"]
    active = full.sum(1) >= threshold
    missed = np.flatnonzero(active & ~record["selected"])
    preview_scattered = preview.sum(1)
    full_scattered = np.maximum(full[:, 1:].sum(1), 0.)
    from lighthit.muon.adaptive_screen import INFORMATIVE_FRACTION
    compared = (full.sum(1) >= INFORMATIVE_FRACTION * threshold) & (preview_scattered > 0)
    ratio = full_scattered[compared] / preview_scattered[compared]
    rounds = record["fine_seconds"]
    return "\n".join([
        f"[{record['case']}] {len(full)} OMs, {record['elements']} elements in {record['groups']} groups",
        f"  selected {int(record['selected'].sum())} OMs (forced by the preview "
        f"{int(record['forced'].sum())}, sentinels {int(record['sentinel'].sum())}); "
        f"margin after the rounds {record['margin']:g}",
        f"  active in the full solve (>= {threshold:g} pe): {int(active.sum())}; "
        f"missed by the selection: {missed.tolist()}",
        f"  full / preview scattered charge on {int(compared.sum())} OMs above "
        f"{INFORMATIVE_FRACTION:g} T: {ratio.min():.3g} .. {ratio.max():.3g} (median {np.median(ratio):.3g})",
        f"  route with audit {record['seconds']:.0f} s; rounds {np.round(rounds[:-1], 1).tolist()} s, "
        f"audit {rounds[-1]:.0f} s"])


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path,
                        default=next((path for path in GOLDEN_INPUTS if path.is_dir()), GOLDEN_INPUTS[0]))
    parser.add_argument("--output", type=Path, default=ROOT / ".work" / "muon_preview")
    parser.add_argument("--case", action="append", choices=CASES)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.case or CASES:
        record = measure(name, args.inputs)
        np.savez_compressed(args.output / f"selection-{name}.npz", **record)
        print(summary(record), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
