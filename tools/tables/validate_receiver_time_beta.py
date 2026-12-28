#!/usr/bin/env python3
r"""Check the time response of order 1 between the two speeds of the time atlases.

Why
---
The route of a muon with :math:`\beta < 1` reads two atlases, at
:math:`\beta = 1` and at an anchor just below, and interpolates between them
(:mod:`lighthit.muon.first_time_beta`). The yield is interpolated exactly; the
cone angle and the emission clock are not. This program compares the
interpolated charge and time bins with direct integrals, at radii between the
rows and at speeds between the anchors. The manifest of the time atlases is
written only if every error is within 1 %.

Notation
--------
========================  ======================  ================================================  ====
symbol                    code                    meaning                                           unit
========================  ======================  ================================================  ====
:math:`\rho`              ``radius_m``            impact radius                                     m
:math:`\beta`             ``beta``                speed of the source                               1
:math:`\beta_a`           ``Anchor.beta``         speed of the anchor atlas                         1
:math:`w`                 ``weight``              weight of the anchor                              1
:math:`u_1,\ u_2`         ``u_edges_m``           ends of the piece of track, distance before the   m
                                                  closest approach
:math:`q,\ b_m`           ``charge``, ``bins``    charge and time bins of a source that emits       pe
                                                  :math:`(1 - 1/(\beta n)^2)/\lambda^2` photons
                                                  per m and nm
:math:`K`                 ``SOURCE_NM_PER_M``     Frank-Tamm factor of one unit charge              nm/m
:math:`q_{\rm floor}`     ``CHARGE_FLOOR_PE``     charge below which the error is absolute          pe
:math:`T_0`               ``time_origin_ns``      glass radius over the largest light speed         ns
========================  ======================  ================================================  ====

Method
------
1. Set up the kernel of one OM, open the atlas at :math:`\beta = 1` and the
   anchor (:class:`Anchor`).
2. At every radius and speed take three pieces of track, placed at the cone
   point of the speed, and three looks. Integrate order 1 directly
   (``lighthit.muon.track_first_primitive.build_track_first_rows``).
3. Read the same pieces from both atlases and interpolate
   (:func:`interpolated`):

   .. math::
       q = (1 - w)\,q_1 + w\,q_a, \qquad
       w = \frac{1/\beta^2 - 1}{1/\beta_a^2 - 1},

   and the bins likewise.
4. Compare (:func:`errors`). The error that decides is relative to the charge,
   or to :math:`q_{\rm floor}` where the charge is smaller:

   .. math::
       \epsilon_q = \frac{K |q - q_{\rm ref}|}{\max(K q_{\rm ref},\ q_{\rm floor})}, \qquad
       \epsilon_b = \frac{K \sum_m |b_m - b_{{\rm ref},m}|}
                         {\max(K \sum_m b_{{\rm ref},m},\ q_{\rm floor})} .

5. Write the report. The check passes if the largest error is within
   ``SCALED_TOLERANCE``.

Usage
-----
::

    PYTHONPATH=src python tools/tables/validate_receiver_time_beta.py --model MODEL.npz \
        --first-entry-tables tables/first-entry --base tables/muon/time-beta1 \
        --anchor tables/muon/time-beta0999 --output time-validation.json --align-glass-front --radii 10 55

The anchor may be unfinished: its rows are then read one by one, and
``--radii`` must be radii of rows. The program returns 0 if the interpolation
passes and 2 if it does not.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple
import argparse
import json

import numpy as np

from lighthit import TransportKernel
from lighthit._atomic import report_line, write_json
from lighthit.compact import digest
from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.muon.first_time_beta import radial_time_origin
from lighthit.muon.track_first_atlas import AtlasQuery, TrackFirstAtlasStore, TrackFirstQueries
from lighthit.muon.track_first_primitive import build_track_first_rows
from build_first_beta_charge import CHARGE_FLOOR_PE, SCALED_TOLERANCE
from build_track_first_atlas import check_intervals, check_time_edges_ns, cone_axial_point, optical_kernel, row_view

#: Frank-Tamm factor :math:`K = 2\pi\alpha\cdot 10^9` nm/m, with
#: :math:`1/\alpha = 137.035999084` (CODATA 2018). It turns the charge of the
#: atlases into pe of a muon. ``lighthit.constants.FRANK_TAMM_PREFACTOR_NM_PER_M``
#: is formed from the published :math:`\alpha` and is larger by 2.2e-12 of
#: itself, the rounding of the two published numbers. The value here is that of
#: the published reports, so a repeated check gives the same digits.
SOURCE_NM_PER_M = 2 * np.pi / 137.035999084 * 1e9

#: Unit looks of the OM in the frame of the track: off every symmetry axis,
#: in the plane of the track and the OM, and against the track.
CHECK_LOOKS = np.array([
    [.23, .61, np.sqrt(1 - .23**2 - .61**2)],
    [.8, 0., .6],
    [0., 0., -1.],
])

#: Radii, m, and speeds of the check without ``--radii`` and ``--betas``. Both
#: speeds are between the anchors 0.999 and 1. The recipe of a bundle passes
#: its own radii (``build_receiver_bundle.TIME_CHECK_RADII``).
DEFAULT_RADII_M = (30.,)
DEFAULT_BETAS = (.9995, .9999)


@dataclass(frozen=True)
class Anchor:
    """The atlas at the lower speed, finished or still being built.

    Attributes
    ----------
    directory : Path
        Folder of the atlas.
    manifest : dict
        Its ``manifest.json``.
    store : TrackFirstAtlasStore or None
        The finished atlas; None while rows are missing.
    """
    directory: Path
    manifest: dict
    store: TrackFirstAtlasStore | None

    @classmethod
    def open(cls, directory: Path) -> 'Anchor':
        """Read the manifest and, if the atlas is complete, the atlas."""
        manifest = json.loads((directory / 'manifest.json').read_text())
        complete = manifest['status'] == 'complete'
        return cls(directory=directory, manifest=manifest,
                   store=TrackFirstAtlasStore(directory) if complete else None)

    @property
    def beta(self) -> float:
        r""":math:`\beta_a`."""
        return self.manifest['physics']['beta']

    def queries(self, radius_m: float) -> TrackFirstQueries:
        """The atlas, or its row at ``radius_m`` if the atlas is unfinished."""
        if self.store is not None:
            return self.store
        entry = next(row for row in self.manifest['rows'] if row['rho_m'] == radius_m)
        with np.load(self.directory / entry['file'], allow_pickle=False) as data:
            # Rows are stored in either memory order. One order fixes the order of the
            # sums, so a repeated check gives the same digits.
            row = {key: np.ascontiguousarray(data[key]) for key in data.files}
        return row_view(row, radius_m, x=np.asarray(self.manifest['x_edges']),
                        t=np.asarray(self.manifest['time_over_rho_edges']),
                        powers=np.asarray(self.manifest['powers']))


class Atlases(NamedTuple):
    """The two atlases at one radius and the weight between them (step 3).

    Attributes
    ----------
    base, anchor : TrackFirstQueries
        Atlases at :math:`\\beta = 1` and at :math:`\\beta_a`.
    weight : float
        :math:`w`, the weight of the anchor.
    time_origin_ns : float
        :math:`T_0` of the alignment to the glass front, ns; 0 without it.
    """
    base: TrackFirstQueries
    anchor: TrackFirstQueries
    weight: float
    time_origin_ns: float


class Piece(NamedTuple):
    """A piece of track seen by an OM.

    Attributes
    ----------
    radius_m : float
        :math:`\\rho`, m.
    look : (3,) array
        Unit look of the OM in the frame of the track.
    u_edges_m : (2,) array
        :math:`u_1, u_2`, m.
    time_edges_ns : (M + 1,) array
        Edges of the time bins, ns.
    """
    radius_m: float
    look: np.ndarray
    u_edges_m: np.ndarray
    time_edges_ns: np.ndarray


def main(argv: list[str] | None = None) -> int:
    """Check the interpolation between the atlases given on the command line (steps 1-5)."""
    args = _parse_arguments(argv)
    # 1. the kernel and the two atlases
    kernel = optical_kernel(args.model, args.first_entry_tables, args.settings)
    base = TrackFirstAtlasStore(args.base)
    anchor = Anchor.open(args.anchor)
    time_origin_ns = radial_time_origin(base) if args.align_glass_front else 0.
    # 2-4. three pieces and three looks at every radius and speed
    records = []
    for radius_m in args.radii:
        anchor_queries = anchor.queries(radius_m)
        for beta in args.betas:
            atlases = Atlases(base=base, anchor=anchor_queries, weight=anchor_weight(beta, anchor.beta),
                              time_origin_ns=time_origin_ns)
            records += check_speed(kernel, atlases, radius_m=radius_m, beta=beta)
    # 5. the report
    largest = float(max(max(record['charge_scaled'], record['bins_l1_scaled']) for record in records))
    report = dict(
        criterion=SCALED_TOLERANCE, passed=largest <= SCALED_TOLERANCE, max_scaled_error=largest, checks=records,
        radial_time_origin_ns=time_origin_ns, model_sha256=digest(args.model),
        base_manifest_sha256=digest(args.base / 'manifest.json'),
        anchor_manifest_sha256=digest(args.anchor / 'manifest.json'))
    write_json(args.output, report)
    return 0 if report['passed'] else 2


def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True, help='serialized model with the glass geometry')
    parser.add_argument('--first-entry-tables', type=Path, required=True,
                        help='prepared geometry for first glass entry')
    parser.add_argument('--base', type=Path, required=True, help='finished time atlas at beta = 1')
    parser.add_argument('--anchor', type=Path, required=True, help='time atlas at the lower speed')
    parser.add_argument('--output', type=Path, required=True, help='report of the check, .json')
    parser.add_argument('--radii', nargs='+', type=float, default=list(DEFAULT_RADII_M),
                        help='impact radii of the check, m')
    parser.add_argument('--betas', nargs='+', type=float, default=list(DEFAULT_BETAS),
                        help='source speeds between the two atlases, in units of c')
    parser.add_argument('--align-glass-front', action='store_true',
                        help='interpolate in time from the arrival at the glass, as the route does')
    parser.add_argument('--settings', type=Path, help='shower manifest with the bank settings')
    return parser.parse_args(argv)


def anchor_weight(beta: float, anchor_beta: float) -> float:
    r"""Weight of the anchor, :math:`w = (1/\beta^2 - 1)/(1/\beta_a^2 - 1)` (step 3).

    Raises
    ------
    ValueError
        If :math:`\beta` is outside :math:`[\beta_a, 1]`.

    Examples
    --------
    >>> anchor_weight(1., .5), anchor_weight(.5, .5)
    (0.0, 1.0)
    >>> anchor_weight(.4, .5)
    Traceback (most recent call last):
        ...
    ValueError: beta outside anchors
    """
    weight = (1 / beta**2 - 1) / (1 / anchor_beta**2 - 1)
    if not 0 <= weight <= 1:
        raise ValueError('beta outside anchors')
    return weight


def check_speed(kernel: TransportKernel, atlases: Atlases, *, radius_m: float, beta: float) -> list[dict]:
    """Compare the atlases with direct integrals at one radius and one speed (steps 2-4).

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        One-OM kernel of the model.
    atlases : Atlases
        The two atlases at this radius and the weight of this speed.
    radius_m : float
        Impact radius, m.
    beta : float
        Speed of the source.

    Returns
    -------
    list of dict
        One record per piece and look, the entries of ``checks`` in the report:
        ``cut`` is the number of the piece, the rest is of :func:`errors`.
    """
    x_cone = cone_axial_point(kernel.medium.phase_index, beta)
    records = []
    for cut, interval_x in enumerate(check_intervals(x_cone)):
        u_edges_m = np.array(interval_x) * radius_m
        time_edges_ns = check_time_edges_ns(cut)
        references = build_track_first_rows(
            kernel, rho_m=radius_m, orientations=CHECK_LOOKS, beta=beta, speed_m_per_ns=beta * C_VACUUM_M_PER_NS,
            u_edges_m=u_edges_m, tau_edges_ns=time_edges_ns)
        for look, reference in zip(CHECK_LOOKS, references):
            piece = Piece(radius_m=radius_m, look=look, u_edges_m=u_edges_m, time_edges_ns=time_edges_ns)
            direct = AtlasQuery(charge_pe=reference.charge_cells[0], bins_pe=reference.bins_cells[0])
            record = dict(radius_m=radius_m, beta=beta, cut=cut, look=look.tolist(),
                          **errors(interpolated(atlases, piece), direct))
            report_line(json.dumps(record, allow_nan=False))
            records.append(record)
    return records


def interpolated(atlases: Atlases, piece: Piece) -> AtlasQuery:
    r"""Charge and bins of a piece between the two atlases, :math:`(1 - w)\,q_1 + w\,q_a` (step 3)."""
    query = (piece.radius_m, piece.look, *piece.u_edges_m, piece.time_edges_ns)
    base = atlases.base.query(*query, radial_time_origin_ns=atlases.time_origin_ns)
    anchor = atlases.anchor.query(*query, radial_time_origin_ns=atlases.time_origin_ns)
    weight = atlases.weight
    return AtlasQuery(charge_pe=(1 - weight) * base.charge_pe + weight * anchor.charge_pe,
                      bins_pe=(1 - weight) * base.bins_pe + weight * anchor.bins_pe)


def errors(answer: AtlasQuery, reference: AtlasQuery) -> dict:
    r"""Errors of the charge and of the time bins (step 4).

    Parameters
    ----------
    answer, reference : AtlasQuery
        The interpolated and the direct charge and bins, for
        :math:`(1 - 1/(\beta n)^2)/\lambda^2` photons per m and nm.

    Returns
    -------
    dict
        ``charge_relative`` and ``bins_l1_relative``, the errors relative to
        the reference (None if only the reference is zero), and
        ``charge_scaled`` and ``bins_l1_scaled``, the errors
        :math:`\epsilon_q` and :math:`\epsilon_b` that decide.

    Examples
    --------
    >>> dark = AtlasQuery(charge_pe=0., bins_pe=np.zeros(2))
    >>> errors(dark, dark)['charge_relative']
    0.0
    >>> bright = AtlasQuery(charge_pe=1.01, bins_pe=np.array([1.01, 0.]))
    >>> found = errors(bright, AtlasQuery(charge_pe=1., bins_pe=np.array([1., 0.])))
    >>> round(found['charge_scaled'], 12), round(float(found['bins_l1_relative']), 12)
    (0.01, 0.01)
    """
    charge_error = abs(answer.charge_pe - reference.charge_pe)
    bins_error = abs(answer.bins_pe - reference.bins_pe).sum()
    bins_total = reference.bins_pe.sum()
    return dict(
        charge_relative=_relative(charge_error, reference.charge_pe),
        bins_l1_relative=_relative(bins_error, bins_total),
        charge_scaled=_scaled(charge_error, reference.charge_pe),
        bins_l1_scaled=_scaled(bins_error, bins_total))


def _relative(error: float, reference: float) -> float | None:
    """``error / reference``; 0 for 0/0 and None if only the reference is zero."""
    if reference:
        return error / reference
    return 0. if error == 0 else None


def _scaled(error: float, reference: float) -> float:
    """The error relative to the larger of the reference and ``CHARGE_FLOOR_PE``, both in pe of a muon."""
    return error * SOURCE_NM_PER_M / max(abs(reference) * SOURCE_NM_PER_M, CHARGE_FLOOR_PE)


if __name__ == '__main__':
    raise SystemExit(main())
