r"""Student experiment: one directed photon, exact low orders, RTE and MC.

    python -m lighthit.examples.pencil_validation --profile quick --output results/pencil
    python -m lighthit.examples.pencil_validation --profile full --output results/pencil-full

Why
---
Compare the directed point-pencil solution against independent Monte Carlo.
The synthetic calculation needs only the installed package.

Notation
--------
=========================  =======================================  ==========
symbol                     code                                     unit
=========================  =======================================  ==========
order :math:`n`            0 unscattered, 1 single scattering,      1
                           :math:`\ge 2` higher collision orders
:math:`\Phi_n`             fluence of order :math:`n`, from the     1
                           RTE, exact or Monte Carlo (MC)
:math:`\sigma_{MC}`        MC standard error of a cell              as :math:`\Phi`
pull                       :math:`(\Phi_{RTE} - \Phi_{MC}) /        1
                           \sigma_{MC}`; ``maximum_pull``
:math:`\lambda`            ``--wavelength``, water band             nm
=========================  =======================================  ==========

Method
------
1. Resolve one water band, synthetic by default or read from a model.
2. Run :func:`lighthit.validation.pencil_experiment.run_experiment`, which
   compares

   - order 0, closed form, against the RTE;
   - order 1, independent quadrature, against the RTE;
   - the sum of the orders, RTE against MC, through the pull of each cell;
   - the RTE at :math:`k = 0` against the conserved photon number.

3. Write the report and optional plots. With ``--strict``, return a distinct
   status for physical discrepancies and unresolved precision
   (:func:`strict_status`).

See ``docs/pencil-validation.md`` for the experiment and its profiles.
"""
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
import argparse
import hashlib
import json
import logging

from ..validation.pencil_experiment import run_experiment


#: Seed of the random numbers of the Monte Carlo; an arbitrary fixed value, so
#: that runs repeat.
DEFAULT_SEED = 78123

#: Relative error asked of a comparison cell (3 %).
DEFAULT_TARGET_RELATIVE_ERROR = 0.03

#: Wavelength of the water band taken from a ``--model``, nm. The synthetic
#: water of the experiment is defined at the same wavelength
#: (``docs/pencil-validation.md``).
DEFAULT_WAVELENGTH_NM = 450.0


@dataclass(frozen=True)
class StrictTolerances:
    """Limits of ``--strict``: a larger value of a check is a discrepancy.

    The values are chosen limits; no measurement of their margins is recorded.

    Attributes
    ----------
    order0_absolute_error : float
        Largest absolute difference of order 0, closed form against RTE.
        Both are closed forms, so only rounding is expected.
    maximum_pull : float
        Largest pull of the sum of orders, RTE against MC, in standard errors.
    rte_zero_k_relative_error : float
        Relative error of the RTE at :math:`k = 0` against the conserved
        photon number; exact algebra, so only rounding is expected.
    first_order_relative_error : float
        Largest relative difference of order 1, RTE against independent
        quadrature; the quadrature has a finite tolerance.
    """
    order0_absolute_error: float = 1e-10
    maximum_pull: float = 6.0
    rte_zero_k_relative_error: float = 1e-10
    first_order_relative_error: float = 1e-7


STATUSES_UNRESOLVED = ("insufficient_histories", "statistics_limited", "resolution_limited")


def _parser() -> argparse.ArgumentParser:
    """Command line of the experiment; every option has its meaning and unit in ``help``."""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--profile', choices=('quick', 'full'), default='quick',
                        help='size of the calculation: quick or full')
    parser.add_argument('--output', type=Path, default=Path('results/pencil-validation'),
                        help='folder of the report and plots')
    parser.add_argument('--photons-per-batch', type=int,
                        help='photon histories in one Monte Carlo batch; the profile sets it if omitted')
    parser.add_argument('--batches', type=int,
                        help='number of Monte Carlo batches; the profile sets it if omitted')
    parser.add_argument('--seed', type=int, default=DEFAULT_SEED,
                        help='seed of the Monte Carlo random numbers')
    parser.add_argument('--target-relative-error', type=float, default=DEFAULT_TARGET_RELATIVE_ERROR,
                        help='relative error asked of a comparison cell, 1 = 100 %%')
    parser.add_argument('--resume', action='store_true', help='reuse only data with matching inputs and code hashes')
    parser.add_argument('--time', action=argparse.BooleanOptionalAction, default=None,
                        help='one-cell time/Fourier control; enabled by the full profile')
    parser.add_argument('--model', type=Path, help='optional BGVD model: use only its water at --wavelength')
    parser.add_argument('--wavelength', type=float, default=DEFAULT_WAVELENGTH_NM,
                        help='wavelength of the water band taken from --model, nm')
    parser.add_argument('--no-plots', action='store_true', help='write the numerical files only')
    parser.add_argument('--strict', action='store_true', help='nonzero exit on discrepancy or unresolved precision')
    return parser


def strict_status(report: dict, tolerances: StrictTolerances = StrictTolerances()) -> int:
    """Exit status of ``--strict`` for the ``report`` of :func:`run_experiment`.

    Parameters
    ----------
    report : dict
        Keys ``no_scattering_maximum_absolute_error``, ``global_check``,
        ``first_order_independent_quadrature`` and ``status_counts``.
    tolerances : StrictTolerances
        Limits of the checks.

    Returns
    -------
    int
        0 when every check is within its limit; 1 for a physical
        discrepancy (a check above its limit, or a cell with status
        ``discrepancy``); 2 when no discrepancy was found but a cell has
        insufficient histories, limited statistics or limited resolution.

    Example
    -------
    A pull of 7 standard errors exceeds the limit 6:

    >>> report = dict(no_scattering_maximum_absolute_error=0.0,
    ...               global_check=dict(maximum_pull=7.0, rte_zero_k_relative_error=0.0),
    ...               first_order_independent_quadrature=[dict(relative_difference=0.0)],
    ...               status_counts=dict(discrepancy=0, insufficient_histories=0,
    ...                                  statistics_limited=0, resolution_limited=0))
    >>> strict_status(report)
    1
    >>> report["global_check"]["maximum_pull"] = 5.0
    >>> strict_status(report)
    0
    """
    # A check fails when its value exceeds the limit; a NaN does not exceed it.
    order0_fails = report['no_scattering_maximum_absolute_error'] > tolerances.order0_absolute_error
    pull_fails = report['global_check']['maximum_pull'] > tolerances.maximum_pull
    rte_normalisation_fails = (report['global_check']['rte_zero_k_relative_error']
                               > tolerances.rte_zero_k_relative_error)
    first_order_difference = max(abs(comparison['relative_difference'])
                                 for comparison in report['first_order_independent_quadrature'])
    first_order_fails = first_order_difference > tolerances.first_order_relative_error
    discrepant_cells = report['status_counts']['discrepancy']
    if (order0_fails or pull_fails or rte_normalisation_fails
            or first_order_fails or discrepant_cells):
        return 1
    if any(report['status_counts'][status] for status in STATUSES_UNRESOLVED):
        return 2
    return 0


def _record_model(report: dict, args: argparse.Namespace) -> None:
    """Add the file name, SHA-256 and wavelength of the input model to the report and rewrite ``report.json``."""
    report["input_model"] = dict(filename=args.model.name,
        sha256=hashlib.sha256(args.model.read_bytes()).hexdigest(), wavelength_nm=args.wavelength)
    (args.output / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def _plot_report(report: dict, output: Path) -> None:
    """Draw the plots of the report into ``output``; they need the ``lighthit[validation]`` extra."""
    try:
        from ..validation.pencil_plots import plot_report
    except ImportError as error:
        raise ImportError("plots require the lighthit[validation] extra. Numerical files were saved.") from error
    plot_report(report, output)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the pencil validation experiment.

    Parameters
    ----------
    argv : sequence of str, optional
        Command-line arguments without the program name; ``sys.argv`` is read
        if omitted.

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
    return strict_status(report) if args.strict else 0


if __name__ == '__main__':
    raise SystemExit(main())
