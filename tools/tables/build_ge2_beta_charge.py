#!/usr/bin/env python3
r"""Two signed omega-zero beta modes on an existing universal radial atlas.

The existing directional RTE and optical provider are the only build inputs.
Synthetic held-out beta/interval checks precede event evaluation.

Why
---
Reuse the stationary order >=2 radial atlas at speeds near beta=1. A muon
slower than light has a narrower Cherenkov cone,
:math:`\cos\theta_c = 1/(\beta n)`, and a lower yield,
:math:`1 - 1/(\beta n)^2`. The order :math:`\ge 2` charge is linear in the
harmonics of the cone, and these are smooth in :math:`\beta` above the
threshold. Two more charge rows per radius, the rows of two *modes* of the
cone, then give the charge at every speed between :math:`\beta_{\min}` and
1 as a quadratic in :math:`\delta = 1/\beta - 1`
(``lighthit.muon.ge2_charge_beta_atlas``).

Notation
--------
===============================  ==========================  =========
symbol                           code                        unit
===============================  ==========================  =========
:math:`\beta`                    ``beta``: speed over the    1
                                 speed of light
:math:`\delta`                   ``delta``,                  1
                                 :math:`1/\beta - 1`
:math:`\delta_{\max}`            :math:`1/\beta_{\min} - 1`  1
:math:`h(0), h^{(1)}, h^{(2)}`   ``harmonics[0..2]``: cone   1/nm^2
                                 harmonics at
                                 :math:`\beta = 1` and the
                                 two modes
:math:`\rho`                     ``rho``: impact radius      m
:math:`u`                        axial position of the OM    m
                                 minus that of the emitter
:math:`[u_e, u_s]`               ``u_end_m``,                m
                                 ``u_start_m``: a piece
:math:`N_r`                      ``normalization`` of the    pe
                                 base row
:math:`g(u)`                     point response of a cone    see
                                 at :math:`\omega = 0`       ``track_ge2_primitive``
:math:`K`                        ``FRANK_TAMM_PREFACTOR_     nm/m
                                 NM_PER_M``
:math:`q`                        charge of a piece           pe
===============================  ==========================  =========

The two signed modes multiply powers of the change in inverse
speed, with beta the particle speed divided by the speed of light.

Method
------
1. **Inputs** (:func:`load_inputs`). Read the serialized model, directional
   cache, RTE pack and base atlas. Of the pack only the plane
   :math:`\omega = 0` is kept: its Fourier component is the time-integrated
   charge, and the modes are charge-only.
2. **Modes of the cone.** Integrate the changes in source yield and cone
   angle with ``lighthit.muon.ge2_beta_response.cone_beta_quadratic``: the
   parabola through the exact harmonics at
   :math:`\delta = 0,\ \delta_{\max}/2,\ \delta_{\max}`,

   .. math::
       h(\delta) \approx h(0) + \delta\,h^{(1)} + \delta^2 h^{(2)} .

3. **Rows of the modes** (:func:`build_mode_row`). For :math:`h^{(1)}` and
   :math:`h^{(2)}` in turn, the charge primitive of the point response on
   the looks of the base atlas; use the base atlas panel boundaries and its
   panel order. Each row is divided by the :math:`N_r` of its base row, so
   the atlas adds :math:`\delta^k` times mode :math:`k` to the base
   coefficients. Store the stationary coefficients and prefixes in
   ``beta-charge.npz``.
4. **Validation** (:func:`validation_details`). The report compares segment
   charges with direct source integration at held-out impact radii, speeds
   and cuts. For a piece :math:`[u_e, u_s]`, Gauss-Legendre quadrature of
   the point response gives three charges:

   .. math::
       q = K\int_{u_e}^{u_s} g(u)\,du

   with the exact cone of :math:`\beta` (:math:`q_{\rm ref}`), with the
   parabola of step 2 (:math:`q_{\rm cone}`), and the charge of the atlas
   (:math:`q_{\rm atlas}`). The scaled errors are

   .. math::
       \epsilon_{\rm cone} = \frac{|q_{\rm cone} - q_{\rm ref}|}{\max(|q_{\rm ref}|, q_{\rm floor})},
       \qquad
       \epsilon_{\rm atlas} = \frac{|q_{\rm atlas} - q_{\rm ref}|}{\max(|q_{\rm ref}|, q_{\rm floor})} .

   The modes pass when, for every :math:`\beta \ge \beta_{\min}`,
   :math:`\epsilon_{\rm cone} \le` ``CONE_TOLERANCE`` and
   :math:`\epsilon_{\rm atlas} \le` ``ATLAS_TOLERANCE``. Speeds below
   :math:`\beta_{\min}` are outside the atlas; for them only the error of
   the parabola is reported.

See the table builders README for reference-machine timings.
"""
import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time

import numba
import numpy as np
from numpy.polynomial.legendre import leggauss

from _atomic import report_line, savez
from build_track_ge2_atlas import FRANK_TAMM_PREFACTOR_NM_PER_M, VALIDATION, load_optics, validation_cuts
from lighthit.muon.ge2_beta_response import cone_beta_quadratic
from lighthit.muon.ge2_charge_beta_atlas import Ge2ChargeBetaAtlas, ge2_beta_payload
from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas
from lighthit.muon.track_ge2_primitive import (
    build_track_ge2_orientation_row, cone_point_evaluator, orientation_basis_looks)

#: Powers of :math:`\delta` of the two modes; mode :math:`k` is stored at
#: index :math:`k - 1`.
MODE_POWERS = (1, 2)

#: Default lowest speed of the modes: the value of the data bundle
#: (``lighthit.muon.ge2_charge_beta_atlas``: :math:`\beta_{\min} = 0.99`).
DEFAULT_BETA_MIN = .99

#: Default radii and speeds of the validation. The speeds run from 1 through
#: values between the nodes of the parabola to below ``DEFAULT_BETA_MIN``.
#: Choices of the check, open (README, "Open numerical choices").
DEFAULT_CHECK_RADII_M = (3.5, 14., 40., 80., 200., 290.)
DEFAULT_CHECK_BETAS = (1., .9999, .999, .9975, .995, .9925, .99, .98, .95)

#: Gauss-Legendre nodes per panel and longest panel, m, of the reference
#: quadrature of the validation. Choices of the check, open.
REFERENCE_NODES_PER_PANEL = 14
REFERENCE_PANEL_M = 2

#: :math:`q_{\rm floor}`, pe: a reference charge below it is replaced by it
#: in the denominator of the scaled errors
#: (``lighthit.muon.ge2_charge_beta_atlas``: "max(|q|, 1e-5 pe)").
CHARGE_FLOOR_PE = 1e-5

#: Largest scaled error of the parabola of the cone, 0.2 %, and of the
#: atlas, 1 % (``lighthit.muon.ge2_charge_beta_atlas``, the paragraph on the
#: builder's check). Choices of the check, open.
CONE_TOLERANCE = .002
ATLAS_TOLERANCE = .01

#: Arguments of ``cone_point_evaluator`` taken from the optical contract.
EVALUATOR_OPTICS = ('alpha', 'wavelength_nm', 'wavelength_weight_nm', 'phase_index', 'efficiency',
                    'effective_area_m2')


def stationary_part(bundle: dict) -> dict:
    r"""The bundle of the pack reduced to :math:`\omega = 0`, the time-integrated response.

    Examples
    --------
    >>> bundle = dict(omega=np.array([0.0, 0.5]), coefficients=np.arange(4.0).reshape(2, 2), degree=4)
    >>> part = stationary_part(bundle)
    >>> part['omega'].tolist(), part['coefficients'].tolist(), part['degree']
    ([0.0], [[0.0], [2.0]], 4)
    """
    return dict(bundle, omega=bundle['omega'][:1], coefficients=bundle['coefficients'][..., :1])


def sha256_of_file(path: Path) -> str:
    """SHA256 of the content of a file, as hexadecimal digits."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class BuildInputs:
    """What the modes are built from (steps 1 and 2).

    Attributes
    ----------
    bundle : dict
        Entry of the pack at :math:`\\omega = 0` (:func:`stationary_part`).
    optics : dict
        Optical contract of ``build_track_ge2_atlas.load_optics``.
    base : DiskTrackGe2Atlas
        The :math:`\\beta = 1` atlas.
    harmonics : (3, B, L + 1) array
        :math:`h(0), h^{(1)}, h^{(2)}`, 1/nm^2.
    base_digest : str
        SHA256 of the manifest of the base atlas.
    cone_digest : str
        SHA256 of the bytes of ``harmonics``; a row is resumed only under
        the same modes.
    evaluator_optics : dict
        Arguments of ``cone_point_evaluator`` (``EVALUATOR_OPTICS``).
    """
    bundle: dict
    optics: dict
    base: DiskTrackGe2Atlas
    harmonics: np.ndarray
    base_digest: str
    cone_digest: str
    evaluator_optics: dict


def load_inputs(args: argparse.Namespace, parser: argparse.ArgumentParser) -> BuildInputs:
    r"""Open the optics and the base atlas and form the modes of the cone (steps 1 and 2).

    The lowest speed must be above the Cherenkov threshold at every
    wavelength node, :math:`\beta_{\min}\, n_b > 1`: a threshold inside the
    range would make :math:`h(\delta)` non-smooth.
    """
    prepared = load_optics(args.pack, args.cache, args.model)
    optics = prepared.metadata
    above_threshold = args.beta_min * np.min(optics['phase_index']) > 1
    if not np.isfinite(args.beta_min) or not 0 < args.beta_min <= 1 or not above_threshold:
        parser.error('beta-min must satisfy 1/min(n_phase) < beta-min <= 1 '
                     '(above the Cherenkov threshold at every wavelength node)')
    bundle = stationary_part(prepared.bundle)
    base = DiskTrackGe2Atlas(args.base)
    base.validate_kernel(prepared.kernel)
    harmonics = cone_beta_quadratic(optics['wavelength_nm'], optics['phase_index'], bundle['degree'],
                                    args.beta_min)
    return BuildInputs(
        bundle=bundle, optics=optics, base=base, harmonics=harmonics,
        base_digest=sha256_of_file(args.base / 'manifest.json'),
        cone_digest=hashlib.sha256(np.ascontiguousarray(harmonics).tobytes()).hexdigest(),
        evaluator_optics={key: optics[key] for key in EVALUATOR_OPTICS})


@dataclass(frozen=True)
class ModeRow:
    """The two modes at one radius node.

    Attributes
    ----------
    coefficients : list of two arrays
        ``integrated_coefficients`` of mode 1 and mode 2, real, divided by
        the base :math:`N_r`.
    prefix : list of two arrays
        Their prefixes.
    cpu_seconds : float
        CPU time of the row, s.
    """
    coefficients: list
    prefix: list
    cpu_seconds: float


def load_mode_row(path: Path, inputs: BuildInputs) -> ModeRow:
    """Read a row built earlier; refuse it if the base atlas or the modes of the cone differ."""
    with np.load(path) as data:
        if str(data['base_manifest_sha256']) != inputs.base_digest:
            raise ValueError('resume base differs')
        if 'cone_modes_sha256' not in data or str(data['cone_modes_sha256']) != inputs.cone_digest:
            raise ValueError('resume cone approximation differs; choose a new output directory')
        modes = range(len(MODE_POWERS))
        return ModeRow(coefficients=[data['coefficients'][mode].copy() for mode in modes],
                       prefix=[data['prefix'][mode].copy() for mode in modes],
                       cpu_seconds=float(data['cpu_seconds']))


def build_mode_row(index: int, rho: float, base_row, inputs: BuildInputs) -> ModeRow:
    r"""Charge rows of :math:`h^{(1)}` and :math:`h^{(2)}` at one radius node (step 3).

    Parameters
    ----------
    index : int
        Index of the radius node in the base atlas.
    rho : float
        Its impact radius, m.
    base_row
        Charge row of the base atlas at the node: its panel edges and its
        panel order are reused.
    inputs : BuildInputs
        Optics, base atlas and modes.

    Returns
    -------
    ModeRow
    """
    looks = orientation_basis_looks()
    normalization = inputs.base.manifest['rows'][index]['normalization']
    cpu = process_time()
    coefficients = []
    prefix = []
    for power in MODE_POWERS:
        evaluator = cone_point_evaluator(
            inputs.bundle, impact_m=float(rho), look=looks, source_harmonics=inputs.harmonics[power],
            backend='fused-looks', **inputs.evaluator_optics)
        # one frequency, omega = 0: the charge; no clock enters
        row = build_track_ge2_orientation_row(evaluator, base_row.edges_m, np.array([0.]),
                                              order=base_row.integrated_coefficients.shape[1] - 1)
        coefficients.append(row.integrated_coefficients.real / normalization)
        prefix.append(row.prefix.real / normalization)
    return ModeRow(coefficients=coefficients, prefix=prefix, cpu_seconds=process_time() - cpu)


def gauss_panels(u_end_m: float, u_start_m: float) -> tuple:
    r"""Gauss-Legendre points and weights on :math:`[u_e, u_s]` in panels of at most ``REFERENCE_PANEL_M`` (step 4).

    A panel :math:`[u_k, u_{k+1}]` of half-width :math:`h_k` carries the
    points :math:`u = u_k + h_k(\xi_i + 1)` and the weights :math:`h_k w_i`,
    with :math:`\xi_i, w_i` the rule on :math:`[-1, 1]`.

    Returns
    -------
    u : (P,) array
        Points, m.
    weights : (P,) array
        Weights, m; their sum is :math:`u_s - u_e`.

    Examples
    --------
    Five metres give three panels of 14 points; the rule integrates
    :math:`u^2` from 0 to 5 to :math:`125/3`:

    >>> u, weights = gauss_panels(0.0, 5.0)
    >>> len(u), round(float(weights.sum()), 12), round(float(weights @ u**2), 9)
    (42, 5.0, 41.666666667)
    """
    nodes, node_weights = leggauss(REFERENCE_NODES_PER_PANEL)
    panels = max(1, int(np.ceil((u_start_m - u_end_m) / REFERENCE_PANEL_M)))
    edges = np.linspace(u_end_m, u_start_m, panels + 1)
    half = np.diff(edges) / 2
    u = (edges[:-1, None] + half[:, None] * (nodes + 1)).ravel()
    weights = (half[:, None] * node_weights).ravel()
    return u, weights


def validation_details(model: Ge2ChargeBetaAtlas, *, inputs: BuildInputs, radii_m: list, betas: list,
                       cuts: list, beta_min: float) -> list:
    r"""Charges of the modes against direct quadrature of the exact cone (step 4).

    The radii are not nodes of the base atlas. For every radius, speed and
    selected piece of ``build_track_ge2_atlas.validation_cuts``, clipped to
    the radial window, the three charges of the module docstring are
    computed for the three looks of the base atlas check. A piece that the
    clip leaves empty is skipped. The window ends at :math:`r_{\max}` of the
    pack (``radius_window_m`` of the optics), as in the base atlas: a piece
    at impact radius :math:`\rho` is clipped to
    :math:`|u| \le \sqrt{r_{\max}^2 - \rho^2}`. A fixed 300 m would integrate
    the reference beyond the tables of a pack with a shorter window.

    Returns
    -------
    list of dict
        One record per radius, speed, cut and look: the reference charge
        and the two scaled errors (``atlas_scaled_error`` is None below
        :math:`\beta_{\min}`).
    """
    looks = np.array(VALIDATION.looks)
    count = len(looks)
    harmonics = inputs.harmonics
    scale = FRANK_TAMM_PREFACTOR_NM_PER_M
    radius_max_m = float(inputs.optics['radius_window_m'][1])
    details = []
    for rho in radii_m:
        reach = np.sqrt(radius_max_m**2 - rho * rho)
        clipped_cuts = np.clip(validation_cuts(rho, reach), -reach, reach)
        for beta in betas:
            exact = cone_point_evaluator(inputs.bundle, impact_m=rho, look=looks, beta=beta,
                                         backend='fused-looks', **inputs.evaluator_optics)
            delta = 1 / beta - 1
            parabola = cone_point_evaluator(
                inputs.bundle, impact_m=rho, look=looks,
                source_harmonics=harmonics[0] + delta * harmonics[1] + delta**2 * harmonics[2],
                backend='fused-looks', **inputs.evaluator_optics)
            for cut, (u_start_m, u_end_m) in enumerate(clipped_cuts):
                if cut not in cuts:
                    continue
                if u_start_m <= u_end_m:
                    continue
                u, weights = gauss_panels(u_end_m, u_start_m)
                weights = weights * scale
                # axes of a point response: look, point, frequency (the single omega = 0)
                charge_reference = np.einsum('p,lpf->l', weights, exact(u)).real
                charge_cone = np.einsum('p,lpf->l', weights, parabola(u)).real
                if beta >= beta_min:
                    charge_atlas = model.segment_charge_many(
                        np.full(count, rho), looks, np.full(count, u_start_m), np.full(count, u_end_m),
                        np.full(count, beta), coefficient0_per_m=scale)
                else:
                    charge_atlas = np.full(count, np.nan)
                for look in range(count):
                    floor = max(abs(charge_reference[look]), CHARGE_FLOOR_PE)
                    atlas_scaled_error = (None if beta < beta_min
                                          else float(abs(charge_atlas[look] - charge_reference[look]) / floor))
                    details.append(dict(
                        rho_m=rho, beta=beta, cut=cut, look=look, reference_pe=float(charge_reference[look]),
                        cone_scaled_error=float(abs(charge_cone[look] - charge_reference[look]) / floor),
                        atlas_scaled_error=atlas_scaled_error))
            report_line('VALIDATION', json.dumps(dict(rho_m=rho, beta=beta)))
    return details


def summary_by_beta(details: list, betas: list, beta_min: float) -> list:
    """The largest scaled errors of each speed.

    Examples
    --------
    >>> details = [dict(beta=1.0, cone_scaled_error=0.001, atlas_scaled_error=0.004),
    ...            dict(beta=1.0, cone_scaled_error=0.0015, atlas_scaled_error=0.002)]
    >>> summary_by_beta(details, betas=[1.0], beta_min=0.99)
    [{'beta': 1.0, 'max_cone_scaled_error': 0.0015, 'max_atlas_scaled_error': 0.004}]
    """
    summary = []
    for beta in betas:
        rows = [row for row in details if row['beta'] == beta]
        summary.append(dict(
            beta=beta, max_cone_scaled_error=max(row['cone_scaled_error'] for row in rows),
            max_atlas_scaled_error=(None if beta < beta_min
                                    else max(row['atlas_scaled_error'] for row in rows))))
    return summary


def parse_arguments() -> tuple:
    """Read the command line; returns the arguments and the parser (for later input errors)."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='directory of the beta = 1 order >= 2 atlas')
    parser.add_argument('--pack', type=Path, required=True, help='directory of the order >= 2 RTE pack')
    parser.add_argument('--cache', type=Path, required=True, help='directory of the directional tables')
    parser.add_argument('--beta-min', type=float, default=DEFAULT_BETA_MIN, help='lowest speed of the modes')
    parser.add_argument('--output', type=Path, required=True, help='directory of the modes and their report')
    parser.add_argument('--model', type=Path, help='serialized model; its glass must match the bank')
    parser.add_argument('--check-radii', type=float, nargs='+', default=list(DEFAULT_CHECK_RADII_M),
                        help='radii of the validation, between the nodes of the base atlas, m')
    parser.add_argument('--check-betas', type=float, nargs='+', default=list(DEFAULT_CHECK_BETAS),
                        help='speeds of the validation; beta-min is added')
    parser.add_argument('--check-cuts', type=int, nargs='+', choices=range(5), default=list(range(5)),
                        help='indices of the validation pieces (build_track_ge2_atlas.CUT_NAMES)')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if numba.get_num_threads() != 1:
        parser.error('one Numba thread required')
    return args, parser


def main() -> None:
    """Build and validate the two modes (steps 1 to 4 of the module docstring)."""
    args, parser = parse_arguments()
    # 1-2. optics, base atlas and the modes of the cone
    inputs = load_inputs(args, parser)
    base = inputs.base
    begin, cpu = perf_counter(), process_time()
    # 3. rows of the modes, one resumable file per radius node
    rows = []
    (args.output / 'rows').mkdir(exist_ok=True)
    for index, (rho, base_row) in enumerate(zip(base.impact_nodes_m, base.charge_rows)):
        path = args.output / f'rows/{index:03d}.npz'
        if path.exists():
            rows.append(load_mode_row(path, inputs))
            continue
        row_wall = perf_counter()
        row = build_mode_row(index, rho, base_row, inputs)
        rows.append(row)
        savez(path, coefficients=np.array(row.coefficients), prefix=np.array(row.prefix),
              base_manifest_sha256=inputs.base_digest, cone_modes_sha256=inputs.cone_digest,
              cpu_seconds=row.cpu_seconds)
        report_line('ROW', json.dumps(dict(index=index, rho_m=float(rho), cpu_s=row.cpu_seconds,
                                           wall_s=perf_counter() - row_wall)))
    delta_max = 1 / args.beta_min - 1
    metadata = dict(
        optics_fingerprint=inputs.optics['optics_fingerprint'], base_manifest_sha256=inputs.base_digest,
        beta_min=args.beta_min, parameter='delta=1/beta-1', polynomial_order=2,
        cone_approximation='quadratic exact-cone interpolation',
        cone_delta_nodes=[0., delta_max / 2, delta_max], charge_only=True, scattering_order='>=2',
        event_input=False, cone_modes_sha256=inputs.cone_digest,
        source_degree=int(inputs.bundle['degree']), wavelength_nodes=len(inputs.optics['wavelength_nm']),
        threshold_crossings_supported=False, source_clock_used=False, error_certified=False,
        interpolation='signed modes normalized by frozen base amplitude; same scaled quadratic radial interpolation')
    modes = range(len(MODE_POWERS))
    payload = ge2_beta_payload(
        base, coefficients=[[row.coefficients[mode] for row in rows] for mode in modes],
        prefix=[[row.prefix[mode] for row in rows] for mode in modes], metadata=metadata)
    path = args.output / 'beta-charge.npz'
    savez(path, **payload)
    # 4. independent quadrature at radii not used to build the rows
    model = Ge2ChargeBetaAtlas(path, base, require_validated=False)
    validation_betas = sorted(set(args.check_betas + [args.beta_min]), reverse=True)
    metadata['synthetic_validation_domain'] = dict(radii_m=args.check_radii, betas=validation_betas,
                                                   cuts=args.check_cuts)
    details = validation_details(model, inputs=inputs, radii_m=args.check_radii, betas=validation_betas,
                                 cuts=args.check_cuts, beta_min=args.beta_min)
    summary = summary_by_beta(details, validation_betas, args.beta_min)
    inside = [row for row in summary if row['beta'] >= args.beta_min]
    passed = max(row['max_cone_scaled_error'] for row in inside) <= CONE_TOLERANCE
    passed &= max(row['max_atlas_scaled_error'] for row in inside) <= ATLAS_TOLERANCE
    metadata['synthetic_validation_passed'] = bool(passed)
    payload['metadata'] = json.dumps(metadata)
    savez(path, **payload)
    report = dict(
        metadata=metadata, summary=summary, details=details,
        build_cpu_seconds=sum(row.cpu_seconds for row in rows),
        elapsed_seconds=perf_counter() - begin, process_cpu_seconds=process_time() - cpu,
        disk_bytes=path.stat().st_size, resident_bytes=model.resident_bytes)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    report_line('SUMMARY', json.dumps({key: value for key, value in report.items() if key != 'details'}))


if __name__ == '__main__':
    main()
