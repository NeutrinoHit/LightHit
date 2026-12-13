r"""Time of the preview lookups of the muon route on one thread and on all threads, on the golden muons.

The preview of :class:`lighthit.muon.MuonTransport` makes three atlas
lookups of the same source groups at every OM: the scalar lookup
(:func:`lighthit.muon.preview.screen_points`) in the route's atlas and in
its selection-only proposal atlas, and the lookup with the OM orientation
(:func:`lighthit.muon.angular_preview.angular_points`). Both kernels run
over the OMs in parallel. This script times the three lookups with
``numba.set_num_threads(1)`` and with all threads of ``NUMBA_NUM_THREADS``,
three times each in alternating order after one compiling call, prints the
median, and checks that the results of the two thread counts are equal byte
for byte.

Inputs: the golden muons as :mod:`scripts.muon_preview.selection` reads them
(``$GOLDEN_INPUTS`` or the golden folder), the kernel of
``experiments/harness/inputs.py`` and the tables of ``$LIGHTHIT_DATA``.

Usage::

    NUMBA_NUM_THREADS=4 LIGHTHIT_DATA=... PYTHONPATH=src:experiments \
        python scripts/muon_preview/preview_threads.py [--case muon-1TeV] \
        | tee scripts/muon_preview/preview_threads.txt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from selection import CASES, GOLDEN_INPUTS, load_case  # noqa: E402

#: Timed calls per thread count; the median is printed.
REPEATS = 3


def lookups(route, kernel, source, primary_uid: int):
    """The three lookups of the preview as one call: ``() -> list of arrays``."""
    from lighthit.muon.angular_preview import query_angular_groups
    from lighthit.muon.positive_fluence import PositiveFluenceAtlas
    from lighthit.muon.preview import group_elements, query_groups
    tables = route.tables()
    atlas, proposal = tables["preview"], tables.get("preview_proposal")
    if not isinstance(atlas, PositiveFluenceAtlas):
        atlas = PositiveFluenceAtlas.load(atlas)
    if proposal is not None and not isinstance(proposal, PositiveFluenceAtlas):
        proposal = PositiveFluenceAtlas.load(proposal, include_angular=False)
    groups = group_elements(source, primary_uid=primary_uid)
    receivers = np.ascontiguousarray(kernel.detector.positions_m)
    alpha = kernel.acceptance()["alpha"]

    def call():
        arrays = list(vars(query_groups(atlas, groups, receivers)).values())
        if proposal is not None:
            arrays += list(vars(query_groups(proposal, groups, receivers)).values())
        arrays.append(query_angular_groups(atlas=atlas, groups=groups, detector=kernel.detector, alpha=alpha))
        return arrays

    return call, len(groups.points) * len(receivers)


def measure(name: str, inputs: Path) -> str:
    """The printed line of one case."""
    import numba
    from harness import inputs as harness
    from lighthit.muon import MuonTransport
    kernel = harness.route_kernel()
    route = MuonTransport(kernel)
    source, _, primary_uid = load_case(name, inputs)
    call, pairs = lookups(route, kernel, source, primary_uid)
    threads = int(numba.config.NUMBA_NUM_THREADS)
    seconds = {1: [], threads: []}
    results = {}
    call()
    for repeat in range(REPEATS):
        for count in ((1, threads) if repeat % 2 == 0 else (threads, 1)):
            numba.set_num_threads(count)
            began = perf_counter()
            results[count] = call()
            seconds[count].append(perf_counter() - began)
    numba.set_num_threads(threads)
    equal = all(a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
                for a, b in zip(results[1], results[threads]))
    one, many = np.median(seconds[1]), np.median(seconds[threads])
    return (f"[{name}] {pairs} group-OM pairs per lookup; three lookups: 1 thread {one:.3f} s, "
            f"{threads} threads {many:.3f} s (x{one / many:.2f}); "
            f"{len(results[1])} arrays byte-equal: {equal}")


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--inputs", type=Path, default=None, help="folder of the golden inputs")
    parser.add_argument("--case", action="append", choices=CASES)
    args = parser.parse_args(argv)
    inputs = args.inputs or next((path for path in GOLDEN_INPUTS if path.exists()), None)
    if inputs is None:
        raise SystemExit("golden inputs not found; pass --inputs or set GOLDEN_INPUTS")
    for name in args.case or CASES:
        print(measure(name, inputs), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
