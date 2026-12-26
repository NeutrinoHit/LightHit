r"""Student experiment: one directed photon; order 0 closed, order 1 by quadrature, RTE against MC.

    python -m lighthit.examples.pencil_validation --profile quick --output results/pencil
    python -m lighthit.examples.pencil_validation --profile full --output results/pencil-full

Why
---
A photon emitted in one direction in absorbing, scattering water is the
*pencil*. Its fluence is the Green function of the radiative transfer
equation (RTE) that every route of the package builds on. The experiment
checks that Green function in four independent ways: a closed form for the
unscattered light, a second numerical quadrature for single scattering, the
conserved photon number at :math:`k = 0`, and a Monte Carlo (MC) of photon
histories that shares no code with the RTE solver. Agreement within the
statistical error of the MC is what the experiment establishes; a pull far
beyond the limit of :class:`StrictTolerances` is a discrepancy.

The default water is :func:`lighthit.medium.synthetic_medium` (absorption
0.07 /m, scattering 0.022 /m, :math:`g = 0.9`, 450 nm), which needs only the
installed package. ``--model`` takes the water of a model file at
``--wavelength`` instead. The numbers of the two profiles are in
``docs/pencil-validation.md``.

Notation
--------
=========================  ==================================  =====================================  =========
symbol                     code                                meaning                                unit
=========================  ==================================  =====================================  =========
:math:`n`                  ``scattering_degree``               collision order: 0 unscattered,        1
                                                               1 single scattering, :math:`\ge 2`
                                                               higher orders
:math:`\Phi_n`             ``components`` of a solution        fluence of order :math:`n` per         1/m^2
                                                               emitted photon, from the RTE, closed
                                                               form or Monte Carlo
:math:`\sigma_{MC}`        ``standard_error``                  MC standard error of a cell            as :math:`\Phi`
pull                       ``maximum_pull``                    :math:`(\Phi_{RTE} - \Phi_{MC}) /      1
                                                               \sigma_{MC}`
:math:`k`                  --                                  Fourier wavenumber conjugate to        1/m
                                                               position
:math:`\lambda`            ``--wavelength``                    wavelength of the water band           nm
=========================  ==================================  =====================================  =========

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

import numpy as np

from ..validation.pencil_experiment import run_experiment


#: Seed of the random numbers of the Monte Carlo; an arbitrary fixed value, so
#: that runs repeat.
DEFAULT_SEED = 78123

#: Relative error asked of a comparison cell (3 %). It sets the Monte Carlo
#: budget: a cell is resolved when its standard error is below this fraction of
#: its value. The value is a choice of the experiment; its consequences for the
#: profiles are in ``docs/pencil-validation.md``.
DEFAULT_TARGET_RELATIVE_ERROR = 0.03

#: Wavelength of the water band taken from a ``--model``, nm. The synthetic
#: water of the experiment is defined at the same wavelength
#: (``docs/pencil-validation.md``).
DEFAULT_WAVELENGTH_NM = 450.0

#: Cell statuses where the comparison is limited by histories, statistics or
#: resolution and not by the physics; they give exit status 2 under ``--strict``.
UNRESOLVED_CELL_STATUSES = ("insufficient_histories", "statistics_limited", "resolution_limited")


@dataclass(frozen=True)
class StrictTolerances:
    r"""Limits of ``--strict``: a larger value of a check is a discrepancy.

    The ``quick`` profile gives :math:`8\times10^{-18}` /m^2 for the order 0,
    :math:`5\times10^{-16}` at :math:`k = 0` and :math:`1.4\times10^{-14}` for
    the order 1. The limits lie at least five orders above these roundings and
    three below the statistical error of the MC (:math:`10^{-3}` of a cell at
    best), so only an error of a formula or of a quadrature trips them.

    Attributes
    ----------
    order0_absolute_error : float
        Largest absolute difference of order 0, closed form against RTE,
        1/m^2 per emitted photon. Both are closed forms, so only rounding is
        expected.
    maximum_pull : float
        Largest pull of the sum of orders, RTE against MC, in standard errors.
        For a Gaussian cell the probability of :math:`|z| > 6` is
        :math:`2\times10^{-9}`, so the false alarm over :math:`N` independent
        cells is about :math:`2\times10^{-9} N`; it stays below
        :math:`10^{-3}` up to :math:`N = 5\times10^5` cells.
    rte_zero_k_relative_error : float
        Relative error of the RTE at :math:`k = 0` against the conserved
        photon number; exact algebra, so only rounding is expected.
    first_order_relative_error : float
        Largest relative difference of order 1, RTE against independent
        quadrature; the quadrature has a finite tolerance, and this limit sits
        above it.
    """
    order0_absolute_error: float = 1e-10
    maximum_pull: float = 6.0
    rte_zero_k_relative_error: float = 1e-10
    first_order_relative_error: float = 1e-7


@dataclass(frozen=True)
class StrictChecks:
    """The values of the report that ``--strict`` compares with its tolerances.

    Attributes
    ----------
    order0_absolute_error : float
        Largest absolute difference of order 0, closed form against RTE, 1/m^2.
    maximum_pull : float
        Largest pull of the sum of orders, RTE against MC.
    rte_zero_k_relative_error : float
        Relative error of the RTE at :math:`k = 0`.
    first_order_relative_error : float
        Largest absolute relative difference of order 1 over the cells.
    discrepant_cells : int
        Number of cells with status ``discrepancy``.
    unresolved_cells : int
        Number of cells with a status of :data:`UNRESOLVED_CELL_STATUSES`.
    """
    order0_absolute_error: float
    maximum_pull: float
    rte_zero_k_relative_error: float
    first_order_relative_error: float
    discrepant_cells: int
    unresolved_cells: int

    @classmethod
    def from_report(cls, report: dict) -> "StrictChecks":
        """Read the checks from the ``report`` of :func:`run_experiment`.

        Example
        -------
        >>> report = dict(no_scattering_maximum_absolute_error=0.0,
        ...               global_check=dict(maximum_pull=2.5, rte_zero_k_relative_error=0.0),
        ...               first_order_independent_quadrature=[dict(relative_difference=-3e-9)],
        ...               status_counts=dict(discrepancy=0, insufficient_histories=1,
        ...                                  statistics_limited=2, resolution_limited=0))
        >>> checks = StrictChecks.from_report(report)
        >>> checks.maximum_pull, checks.first_order_relative_error, checks.unresolved_cells
        (2.5, 3e-09, 3)
        """
        counts = report['status_counts']
        return cls(
            order0_absolute_error=report['no_scattering_maximum_absolute_error'],
            maximum_pull=report['global_check']['maximum_pull'],
            rte_zero_k_relative_error=report['global_check']['rte_zero_k_relative_error'],
            first_order_relative_error=float(np.max(  # numpy keeps a NaN, ``max`` drops it
                [abs(comparison['relative_difference'])
                 for comparison in report['first_order_independent_quadrature']])),
            discrepant_cells=counts['discrepancy'],
            unresolved_cells=sum(counts[status] for status in UNRESOLVED_CELL_STATUSES))


def _exceeds(value: float, limit: float) -> bool:
    """Whether a check fails: its value is above the limit or is not a number."""
    return not value <= limit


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
        discrepancy (a check above its limit or not a number, or a cell with
        status ``discrepancy``); 2 when no discrepancy was found but a cell has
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

    A check that is not a number fails:

    >>> report["global_check"]["maximum_pull"] = float("nan")
    >>> strict_status(report)
    1
    """
    checks = StrictChecks.from_report(report)
    # A check fails when its value exceeds the limit or is not a number: a
    # broken computation must not give exit status 0.
    check_fails = (_exceeds(checks.order0_absolute_error, tolerances.order0_absolute_error),
                   _exceeds(checks.maximum_pull, tolerances.maximum_pull),
                   _exceeds(checks.rte_zero_k_relative_error, tolerances.rte_zero_k_relative_error),
                   _exceeds(checks.first_order_relative_error, tolerances.first_order_relative_error))
    if any(check_fails) or checks.discrepant_cells:
        return 1
    if checks.unresolved_cells:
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
    The quick profile with the strict exit status, from a shell; the exit
    status is the return value, and ``REPORT.md`` in the output folder holds
    the maximum pull and the order-1 difference:

    .. code-block:: sh

        python -m lighthit.examples.pencil_validation --strict --output results/pencil
        echo $?

    The options are read by the parser of the command line:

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
