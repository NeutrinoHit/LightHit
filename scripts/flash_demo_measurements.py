"""Measure the public demo cache, installation check and compact CDF encoding."""

import argparse
import json
import logging
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from lighthit.compact import encode
from lighthit import baikal_model
from lighthit.examples.flash import prepare_demo_cache
from lighthit.selftest import run


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, help="fresh directory for the full cache measurement")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    timings = []
    for _ in range(2):
        start = perf_counter()
        run()
        timings.append(perf_counter() - start)

    # Same analytic CDF family as the compact tables notebook.
    rates = np.linspace(0.5, 3.0, 15)
    time = np.linspace(0., 1., 64)
    rows = 1. - np.exp(-rates[:, None] * time)
    encoded = encode([rows], 1, codec="pod", kind="cdf", tolerance=1e-6)
    report = dict(selftest_seconds=timings, compact=encoded.metadata)

    if args.cache is not None:
        if args.cache.exists():
            parser.error("--cache must be a fresh directory")
        start = perf_counter()
        prepare_demo_cache(args.cache, baikal_model().detector)
        report["demo_seconds"] = perf_counter() - start
        report["demo_bytes"] = sum(path.stat().st_size for path in args.cache.rglob("*") if path.is_file())
    sys.stdout.write(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
