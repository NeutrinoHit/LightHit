#!/usr/bin/env python3
r"""Check a positive wavelength rule on the light that enters the glass of an OM, and publish it.

Why
---
``build_response_cubature.py`` fits a wavelength rule with few nodes. The muon
route replaces its full rule by the fitted one, so every charge and every time
bin of order 1 carries the error of the fit. This program compares the two
rules on pieces of track that the fit did not use. It writes the rule for the
route only if every error is within 1 %. The nodes and the weights are not
changed, and no event enters the check.

Notation
--------
============================  =============================  ======================================  ====
symbol                        code                           meaning                                 unit
============================  =============================  ======================================  ====
:math:`\rho`                  ``rho_m``                      impact radius                           m
:math:`\beta`                 ``beta``                       speed of the source                     1
cut                           ``cut``                        piece of the track,
                                                             ``build_response_cubature.
                                                             SEGMENT_CUTS``
:math:`Q_{\rm ref}`           ``native.charge_pe``           charge of a unit source with the full   pe
                                                             rule
:math:`Q_{\rm rule}`          ``reduced.charge_pe``          the same with the fitted rule           pe
:math:`q_m`                   ``bins_pe``                    charge in time bin :math:`m`            pe
:math:`\epsilon`              ``relative_error``             error of the charge                     1
:math:`\epsilon_{\rm bins}`   ``bins_relative_l1``           L1 error of the time bins               1
============================  =============================  ======================================  ====

Method
------
1. Set up the kernel of one OM of the model, read the fitted rule and check
   that its nodes belong to the full rule of this model
   (:func:`check_nodes`).
2. For every radius, speed and cut (:func:`check_state`) compute order 1 of a
   uniform piece at three looks of the OM with both rules
   (:func:`rule_response`) and compare them:

   .. math::
       \epsilon = \frac{|Q_{\rm rule} - Q_{\rm ref}|}{|Q_{\rm ref}|}, \qquad
       \epsilon_{\rm bins} = \frac{\sum_m |q_{{\rm rule},m} - q_{{\rm ref},m}|}
                                  {\sum_m |q_{{\rm ref},m}|} .

   The formulas are ``build_response_cubature.relative_error`` and
   ``bins_relative_l1``. The bins are compared only with ``--waveform``.
3. Write the report next to the rule (:func:`summary`). The check passes if
   the largest error is within ``RELATIVE_TOLERANCE``.
4. If it passes, write the rule with the record of the check in its metadata
   (:func:`publish_rule`).

With ``--resume`` a rule that was already published is kept if its report
answers the same question (:func:`check_published`).

Usage
-----
::

    PYTHONPATH=src python tools/tables/validate_receiver_cubature.py --model MODEL.npz \
        --first-entry-tables tables/first-entry --rule cubature/basis-rank24.npz \
        --output tables/muon/surface-rule.npz --waveform --radii 10 80 --betas .95 .995

The program returns 0 if the rule passes and 2 if it does not.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse
import json

import numpy as np

from lighthit import SpectralLightElements, TransportKernel
from lighthit._atomic import report_line, savez, write_json
from lighthit.compact import digest
from lighthit.model import WavelengthQuadrature
from lighthit.muon.first_charge_only import first_scattering_charge_only
from lighthit.muon.optics_contract import primary_spectral_quadrature, track_first_optical_contract
from lighthit.muon.response_cubature import ResponseCubature
from build_response_cubature import (
    SEGMENT_CUTS, SPECTRAL_ORDER, TEST_LOOKS, ResponseGrid, SegmentState, bins_relative_l1, relative_error,
    scenario_kernel, source_for, timed_order1)
from build_track_first_atlas import optical_kernel

#: Largest error of the charge and of the time bins accepted for the rule,
#: 1 %, as for the other tables of order 1. On the data bundle the 25 nodes of
#: rank 24 give 5.6e-7 in charge and 0.79 % in the bins; a rule of 17 nodes
#: gave 1.20 % in the bins and was refused
#: (``experiments/ideas/first-entry-receiver.toml``).
RELATIVE_TOLERANCE = .01

#: Relative difference allowed between a node of the fitted rule and the node
#: of the full rule it was taken from: the same number, stored and read back.
NODE_RTOL = 1e-12

#: States of the check without ``--radii``, ``--betas`` and ``--cuts``. The
#: recipe of a bundle passes its own
#: (``build_receiver_bundle.CUBATURE_CHECK_RADII_M`` and the next two).
DEFAULT_GRID = ResponseGrid(radii_m=(3.8, 30., 150.), betas=(1., .999), cuts=('root', 'edge'))


@dataclass(frozen=True)
class RuleResponse:
    """Order 1 of one piece of track with one wavelength rule.

    Attributes
    ----------
    charge_pe : (N,) array
        Charge of a unit source per look, pe.
    bins_pe : (N, M) array or None
        Charge in the time bins, pe; None if the check has no waveform.
    wall_s : float
        Time of the calculation, s.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray | None
    wall_s: float


def main(argv: list[str] | None = None) -> int:
    """Check the rule given on the command line and publish it (steps 1-4)."""
    args = _parse_arguments(argv)
    grid = ResponseGrid(radii_m=args.radii, betas=args.betas, cuts=args.cuts)
    # 1. the kernel and the two rules
    kernel = optical_kernel(args.model, args.first_entry_tables, args.settings)
    rule = ResponseCubature.load(args.rule)
    if args.output.exists():
        check_published(args, kernel, grid)
        report_line('REUSED', args.output)
        return 0
    native = primary_spectral_quadrature(kernel.medium, kernel.detector, order=SPECTRAL_ORDER)
    check_nodes(rule, native)
    # 2. both rules on every state
    checks = []
    for state in grid.states():
        checks.append(check_state(kernel, state, native=native, reduced=rule.quadrature, waveform=args.waveform))
        report_line(json.dumps(checks[-1]))
    # 3. the report
    report = summary(checks, args)
    write_json(args.output.with_suffix('.json'), report)
    if not report['passed']:
        return 2
    # 4. the rule for the route
    publish_rule(args.output, rule=rule, kernel=kernel, grid=grid, report=report)
    return 0


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line; an existing output needs ``--resume``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True, help='serialized model with the glass geometry')
    parser.add_argument('--first-entry-tables', type=Path, required=True,
                        help='prepared geometry for first glass entry')
    parser.add_argument('--rule', type=Path, required=True, help='basis-rank*.npz of build_response_cubature.py')
    parser.add_argument('--output', type=Path, required=True,
                        help='the published rule, .npz; the report has the same name with .json')
    parser.add_argument('--radii', nargs='+', type=float, default=list(DEFAULT_GRID.radii_m),
                        help='impact radii of the check, m')
    parser.add_argument('--betas', nargs='+', type=float, default=list(DEFAULT_GRID.betas),
                        help='source speeds of the check, in units of c')
    parser.add_argument('--cuts', nargs='+', choices=list(SEGMENT_CUTS), default=list(DEFAULT_GRID.cuts),
                        help='pieces of the track, relative to the cone point')
    parser.add_argument('--waveform', action='store_true',
                        help='also validate the time-bin L1 error on the same physical segments')
    parser.add_argument('--resume', action='store_true',
                        help='reuse a complete rule with matching validation inputs')
    parser.add_argument('--settings', type=Path, help='shower manifest with the bank settings')
    args = parser.parse_args(argv)
    if args.output.exists() and not args.resume:
        parser.error('output already exists; choose a new path')
    return args


def check_published(args: argparse.Namespace, kernel: TransportKernel, grid: ResponseGrid) -> None:
    """Refuse a published rule whose check had other inputs or other states.

    Parameters
    ----------
    args : argparse.Namespace
        The command line: ``output``, ``rule``, ``model`` and ``waveform``.
    kernel : lighthit.TransportKernel
        One-OM kernel of the model; the rule must hold for its optics.
    grid : ResponseGrid
        The states asked for.

    Raises
    ------
    ValueError
        If the optics, the states, the model or the fitted rule differ, if the
        check did not pass, or if ``--waveform`` is asked for and the bins were
        not checked.
    """
    published = ResponseCubature.load(args.output)
    published.validate_optics(kernel)
    report = json.loads(args.output.with_suffix('.json').read_text())
    checked = {SegmentState(check['radius_m'], check['beta'], check['cut']) for check in report['checks']}
    same_inputs = (report['source_rule_sha256'] == digest(args.rule)
                   and report['model_sha256'] == digest(args.model))
    waveform = published.metadata.get('first_entry_waveform_validation', {})
    waveform_ok = not args.waveform or waveform.get('passed')
    if not (report['passed'] and checked == set(grid.states()) and same_inputs and waveform_ok):
        raise ValueError('completed cubature has different validation inputs')


def check_nodes(rule: ResponseCubature, native: WavelengthQuadrature) -> None:
    """Refuse a rule whose nodes are not nodes of the full rule of this model (step 1)."""
    if not np.allclose(native.wavelength_nm[rule.selected_indices], rule.quadrature.wavelength_nm,
                       rtol=NODE_RTOL, atol=0):
        raise ValueError('original rule nodes differ from the current native quadrature')


def rule_response(local: TransportKernel, source: SpectralLightElements, quadrature: WavelengthQuadrature, *,
                  waveform: bool) -> RuleResponse:
    """Order 1 of a piece with the given wavelength rule (step 2).

    Parameters
    ----------
    local : lighthit.TransportKernel
        Kernel of ``build_response_cubature.scenario_kernel``; its wavelength
        rule is replaced.
    source : lighthit.SpectralLightElements
        The piece of track.
    quadrature : WavelengthQuadrature
        The wavelength rule to use.
    waveform : bool
        Compute the time bins too; without them the calculation over all
        arrival times is faster.
    """
    if waveform:
        timed = timed_order1(local, source, quadrature)
        return RuleResponse(charge_pe=timed.charge, bins_pe=timed.bins, wall_s=timed.wall_s)
    local.wavelength = quadrature
    charge_pe, metadata = first_scattering_charge_only(local, source)
    return RuleResponse(charge_pe=charge_pe, bins_pe=None, wall_s=metadata['wall_seconds'])


def check_state(kernel: TransportKernel, state: SegmentState, *, native: WavelengthQuadrature,
                reduced: WavelengthQuadrature, waveform: bool) -> dict:
    r"""Compare the two wavelength rules on one piece of track (step 2).

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        One-OM kernel of the model.
    state : SegmentState
        Radius in m, speed and cut.
    native, reduced : WavelengthQuadrature
        The full rule and the fitted one.
    waveform : bool
        Compare the time bins too.

    Returns
    -------
    dict
        The entry of ``checks`` in the report: the state, both charges in pe,
        :math:`\epsilon` per look, the time of each calculation in s and, with
        ``waveform``, :math:`\epsilon_{\rm bins}` per look.
    """
    source = source_for(kernel, rho_m=state.rho_m, beta=state.beta, cut=state.cut)
    local = scenario_kernel(kernel, state.rho_m, TEST_LOOKS)
    full = rule_response(local, source, native, waveform=waveform)
    fitted = rule_response(local, source, reduced, waveform=waveform)
    record = dict(
        radius_m=state.rho_m, beta=state.beta, cut=state.cut,
        reference=full.charge_pe.tolist(), prediction=fitted.charge_pe.tolist(),
        relative_error=relative_error(fitted.charge_pe, full.charge_pe).tolist(),
        native_seconds=full.wall_s, reduced_seconds=fitted.wall_s)
    if waveform:
        record['bins_relative_l1'] = bins_relative_l1(fitted.bins_pe, full.bins_pe).tolist()
    return record


def summary(checks: list[dict], args: argparse.Namespace) -> dict:
    """The report of the check (step 3): the verdict, the largest errors and every state.

    Parameters
    ----------
    checks : list of dict
        Records of :func:`check_state`.
    args : argparse.Namespace
        The command line: ``waveform`` and the files ``rule`` and ``model``,
        whose SHA256 the report records.
    """
    charge_error = max(max(check['relative_error']) for check in checks)
    bins_error = max(max(check['bins_relative_l1']) for check in checks) if args.waveform else None
    passed = charge_error <= RELATIVE_TOLERANCE and (bins_error is None or bins_error <= RELATIVE_TOLERANCE)
    return dict(
        criterion_relative=RELATIVE_TOLERANCE, passed=passed, max_relative_error=charge_error, checks=checks,
        max_bins_relative_l1=bins_error, source_rule_sha256=digest(args.rule), model_sha256=digest(args.model))


def publish_rule(path: Path, *, rule: ResponseCubature, kernel: TransportKernel, grid: ResponseGrid,
                 report: dict) -> None:
    """Write the nodes and weights of the fitted rule with the record of the check (step 4).

    The metadata of the fit are kept. The rule is bound to the optics of the
    model with first glass entry; the fingerprint it was fitted with stays as
    ``original_optics_fingerprint``.

    Parameters
    ----------
    path : Path
        Destination ``.npz`` file.
    rule : ResponseCubature
        The fitted rule.
    kernel : lighthit.TransportKernel
        One-OM kernel of the model.
    grid : ResponseGrid
        The states of the check.
    report : dict
        Result of :func:`summary`; it has passed.
    """
    optical_contract, fingerprint = track_first_optical_contract(kernel)
    states = dict(radii_m=grid.radii_m, betas=grid.betas, cuts=grid.cuts)
    metadata = dict(
        rule.metadata, original_optics_fingerprint=rule.metadata['optics_fingerprint'],
        optics_fingerprint=fingerprint, optical_contract=optical_contract,
        source_rule_sha256=report['source_rule_sha256'],
        receiver_transfer='unchanged positive rule checked on first-entry responses',
        first_entry_validation=dict(max_relative_error=report['max_relative_error'], **states,
                                    criterion_relative=RELATIVE_TOLERANCE),
        error_certified=False)
    if report['max_bins_relative_l1'] is not None:
        metadata['first_entry_waveform_validation'] = dict(
            passed=report['passed'], max_relative_l1=report['max_bins_relative_l1'],
            criterion_relative=RELATIVE_TOLERANCE, **states)
    savez(path, wavelength_nm=rule.quadrature.wavelength_nm, weight_nm=rule.quadrature.weight_nm,
          selected_indices=rule.selected_indices, modes=rule.modes, singular_values=rule.singular_values,
          metadata=json.dumps(metadata))


if __name__ == '__main__':
    raise SystemExit(main())
