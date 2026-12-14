"""Student experiment: one directed photon, exact low orders, RTE and MC.

    python -m lighthit.examples.pencil_validation --profile quick --output results/pencil
    python -m lighthit.examples.pencil_validation --profile full --output results/pencil-full

Why
---
Compare the directed point-pencil solution against independent Monte Carlo.
The synthetic calculation needs only the installed package.

Notation
--------
Order 0 is unscattered, order 1 is single scattering, and order ≥2 is the
sum of higher collision orders. The pull is the residual divided by its
Monte Carlo standard error.

Method
------
1. Resolve one water band, synthetic by default or read from a model.
2. Run the exact low orders, RTE and Monte Carlo calculation.
3. Write the report and optional plots. With ``--strict``, return a distinct
   status for physical discrepancies and unresolved precision.
"""
from collections.abc import Sequence
from pathlib import Path
import argparse
import hashlib
import json
import logging

from ..validation.pencil_experiment import run_experiment


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', choices=('quick', 'full'), default='quick')
    parser.add_argument('--output', type=Path, default=Path('results/pencil-validation'))
    parser.add_argument('--photons-per-batch', type=int)
    parser.add_argument('--batches', type=int)
    parser.add_argument('--seed', type=int, default=78123)
    parser.add_argument('--target-relative-error', type=float, default=.03)
    parser.add_argument('--resume', action='store_true', help='reuse only data with matching inputs and code hashes')
    parser.add_argument('--time', action=argparse.BooleanOptionalAction, default=None,
                        help='one-cell time/Fourier control; enabled by the full profile')
    parser.add_argument('--model', type=Path, help='optional BGVD model: use only its water at --wavelength')
    parser.add_argument('--wavelength', type=float, default=450.)
    parser.add_argument('--no-plots', action='store_true')
    parser.add_argument('--strict', action='store_true', help='nonzero exit on discrepancy or unresolved precision')
    return parser


def _strict_status(report: dict) -> int:
    if (report['no_scattering_maximum_absolute_error'] > 1e-10
                or report['global_check']['maximum_pull'] > 6
                or report['global_check']['rte_zero_k_relative_error'] > 1e-10
                or max(abs(x['relative_difference']) for x in report['first_order_independent_quadrature']) > 1e-7
                or report['status_counts']['discrepancy']):
        return 1
    if any(report['status_counts'][key] for key in
               ('insufficient_histories', 'statistics_limited', 'resolution_limited')):
        return 2
    return 0


def _record_model(report, args):
    report["input_model"] = dict(filename=args.model.name,
        sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), wavelength_nm=args.wavelength)
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _plot_report(report, output):
    try:
        from ..validation.pencil_plots import plot_report
    except ImportError as error:
        raise ImportError("plots require the lighthit[validation] extra. Numerical files were saved.") from error
    plot_report(report, output)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pencil validation experiment.

    Returns
    -------
    int
        Zero on success. Strict mode returns 1 for discrepancies and 2
        for insufficient histories or unresolved precision.

    Example
    -------
    >>> _parser().parse_args(["--profile", "full", "--strict"]).strict
    True
    """
    args = _parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # 1. Select the water at the requested wavelength.
    medium = None
    if args.model is not None:
        from ..bgvd import load_model
        medium = load_model(args.model).medium.band(args.wavelength)
    # 2. Compare the independent solutions for one pencil.
    report = run_experiment(
        args.output, profile=args.profile, medium=medium, photons_per_batch=args.photons_per_batch,
        batches=args.batches, seed=args.seed, target_relative_error=args.target_relative_error,
        resume=args.resume, time_check=args.time, progress=logging.info)
    # 3. Record outputs and interpret the precision checks.
    if args.model is not None:
        _record_model(report, args)
    if not args.no_plots:
        _plot_report(report, args.output)
    logging.info("Report: %s", (args.output / "REPORT.md").resolve())
    return _strict_status(report) if args.strict else 0


if __name__ == '__main__':
    raise SystemExit(main())
