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

Printed first: the time of
:func:`lighthit.muon.positive_fluence.photon_endpoints` for
``ENDPOINT_PHOTONS`` paths of order :math:`\ge 2` (the atlas builder).
Printed per case: OMs, groups of the preview, OMs solved by the selection
(forced by the preview, sentinels), OMs at or above the threshold in the full
solve, and those of them that the selection missed (must be none); the
range of full over preview scattered charge on the OMs the selection
compares (:data:`lighthit.muon.preview.REACH_FRACTION` of the threshold and
above), the margin after the rounds, the times, and the time of the numba
kernels inside the route (:func:`lighthit.muon.preview.screen_points`,
:func:`lighthit.muon.angular_preview.angular_points`,
:func:`lighthit.muon.point_ge2_blas.angular_weights`,
:func:`lighthit.muon.point_ge2_blas.accumulate_pairs`) per unit of work.
The output of the run on the rewrite is stored in
``scripts/muon_preview/selection.txt``. Written:
``<output>/selection-<case>.npz`` with one row per OM (preview, spread,
real-acceptance preview, forced, sentinel, selected, full charge by order),
read by the figures of ``notebooks/muon_preview.ipynb``.

Usage::

    LIGHTHIT_DATA=... PYTHONPATH=src:experiments python scripts/muon_preview/selection.py \
        [--inputs FOLDER] [--output .work/muon_preview] [--case muon-300GeV] \
        | tee scripts/muon_preview/selection.txt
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
#: Paths of the timing of ``photon_endpoints``: the count of one order of the
#: bundle's proposal atlas (``metadata['count_per_order']`` of
#: ``tables/muon/preview-proposal.npz``).
ENDPOINT_PHOTONS = 6_000_000
#: Kernels timed inside the route: (module, function, unit of work, its size
#: from the keyword arguments of a call).
KERNELS = (
    ("lighthit.muon.preview", "screen_points", "group-OM pairs",
     lambda call: len(call["points"]) * len(call["receivers"])),
    ("lighthit.muon.angular_preview", "angular_points", "group-OM pairs",
     lambda call: len(call["points"]) * len(call["receivers"])),
    ("lighthit.muon.point_ge2_blas", "angular_weights", "point-OM pairs",
     lambda call: len(call["point_ids"])),
    ("lighthit.muon.point_ge2_blas", "accumulate_pairs", "point-OM pairs x bands",
     lambda call: len(call["point_ids"])),
)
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


class KernelClock:
    """Seconds, calls and work of the numba kernels of ``KERNELS`` while the route runs.

    Each kernel is replaced in its module by a wrapper that times the call;
    the callers look the kernel up in the module at every call, so the route
    runs the wrappers. ``restore`` puts the kernels back.
    """

    def __init__(self):
        import importlib
        self.totals = {name: [0.0, 0, 0] for _, name, _, _ in KERNELS}
        self.saved = []
        for module_name, name, _, size in KERNELS:
            module = importlib.import_module(module_name)
            kernel = getattr(module, name)
            self.saved.append((module, name, kernel))
            setattr(module, name, self.wrapped(kernel, name, size))

    def wrapped(self, kernel, name, size):
        """``kernel`` timed into ``self.totals[name]``."""
        def timed(**call):
            began = perf_counter()
            value = kernel(**call)
            entry = self.totals[name]
            entry[0] += perf_counter() - began
            entry[1] += 1
            entry[2] += size(call)
            return value
        return timed

    def restore(self):
        """Put the kernels back into their modules."""
        for module, name, kernel in self.saved:
            setattr(module, name, kernel)


def endpoint_seconds(count: int = ENDPOINT_PHOTONS) -> float:
    """Seconds of ``photon_endpoints`` for ``count`` paths of order >= 2 (compiled before)."""
    from lighthit.muon.positive_fluence import photon_endpoints
    photon_endpoints(count=10, order=2, seed=1, g=.9)
    began = perf_counter()
    photon_endpoints(count=count, order=2, seed=1, g=.9)
    return perf_counter() - began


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
    clock = KernelClock()
    began = perf_counter()
    try:
        response = route(source, ancestry, primary_uid=primary_uid)
    finally:
        api.independent_preview = make_preview
        clock.restore()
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
                forced=np.asarray(preview.forced), sentinel=sentinel, selected=selected,
                audited=audited, full_pe=np.asarray(response.charge_components_pe),
                margin=float(audit["margin"]), groups=int(preview.metadata["groups"]),
                elements=len(source), seconds=seconds,
                kernel_names=np.array([name for _, name, _, _ in KERNELS]),
                kernel_units=np.array([unit for _, _, unit, _ in KERNELS]),
                kernel_totals=np.array([clock.totals[name] for _, name, _, _ in KERNELS]),
                fine_seconds=np.array([entry["solve_seconds"] for entry in audit["rounds"]]))


def summary(record: dict) -> str:
    """The printed lines of one case."""
    threshold = record["threshold_pe"]
    full, preview = record["full_pe"], record["preview_pe"]
    active = full.sum(1) >= threshold
    missed = np.flatnonzero(active & ~record["selected"])
    preview_scattered = preview.sum(1)
    full_scattered = np.maximum(full[:, 1:].sum(1), 0.)
    from lighthit.muon.preview import REACH_FRACTION
    compared = (full.sum(1) >= REACH_FRACTION * threshold) & (preview_scattered > 0)
    ratio = full_scattered[compared] / preview_scattered[compared]
    comparison = f"  full / preview scattered charge on {ratio.size} OMs above {REACH_FRACTION:g} T"
    if ratio.size:
        comparison += f": {ratio.min():.3g} .. {ratio.max():.3g} (median {np.median(ratio):.3g})"
    rounds = record["fine_seconds"]
    audited = int(record["audited"].sum())
    timing = f"  route {record['seconds']:.0f} s, rounds "
    timing += f"{np.round(rounds[:-1] if audited else rounds, 1).tolist()} s"
    if audited:
        timing += f", audit {rounds[-1]:.0f} s on {audited} OMs ({rounds[-1] / audited:.2f} s per OM)"
    return "\n".join([
        f"[{record['case']}] {len(full)} OMs, {record['elements']} elements in {record['groups']} groups",
        f"  selected {int(record['selected'].sum())} OMs (forced by the preview "
        f"{int(record['forced'].sum())}, sentinels {int(record['sentinel'].sum())}); "
        f"margin after the rounds {record['margin']:g}",
        f"  active in the full solve (>= {threshold:g} pe): {int(active.sum())}; "
        f"missed by the selection: {missed.tolist()}",
        comparison, timing]
        + [f"  {name}: {seconds:.3g} s in {int(calls)} calls, {int(work)} {unit}, "
           f"{1e9 * seconds / max(work, 1):.3g} ns per unit"
           for name, unit, (seconds, calls, work) in zip(record["kernel_names"], record["kernel_units"],
                                                         record["kernel_totals"])])


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path,
                        default=next((path for path in GOLDEN_INPUTS if path.is_dir()), GOLDEN_INPUTS[0]))
    parser.add_argument("--output", type=Path, default=ROOT / ".work" / "muon_preview")
    parser.add_argument("--case", action="append", choices=CASES)
    args = parser.parse_args(argv)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"photon_endpoints: {endpoint_seconds():.3g} s for {ENDPOINT_PHOTONS} paths of order >= 2", flush=True)
    for name in args.case or CASES:
        record = measure(name, args.inputs)
        np.savez_compressed(args.output / f"selection-{name}.npz", **record)
        print(summary(record), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
