#!/usr/bin/env python3
r"""One optics-only Q1 beta-shape mode; no event input or time CDF construction.

Why
---
Reuse the beta=1 Q1 endpoints to estimate charge for nearby speeds. The
order-1 atlas holds :math:`\beta = 1`. A slower piece of track emits less
light, by a factor known exactly from the spectrum, and on a narrower cone.
With the yield taken out, the remaining change of the charge is small and
nearly linear in :math:`s = 1/\beta^2 - 1`; this script tabulates its slope,
the *mode*, on the grid of the base atlas. The charge of every speed between
the anchor and 1 then follows from two tables
(``lighthit.muon.first_charge_beta_atlas``). Only the charge is treated; no
time response is built and no event enters.

Notation
--------
=============================  ==========================  =========
symbol                         code                        unit
=============================  ==========================  =========
:math:`s`                      ``s_of_beta(beta)``,        1
                               :math:`1/\beta^2 - 1`
:math:`\beta_a,\ s_a`          ``anchor``, ``s_anchor``    1
:math:`w_b,\ n_b`              weight and phase index of   nm, 1
                               the primary wavelength
                               rule
:math:`S_0,\ S_2`              ``tables['s0w'].sum()``,    1/nm
                               ``tables['s2w'].sum()``
:math:`Y'`                     ``yield_slope``             1
:math:`r(s)`                   ``yield_ratio``,            1
                               :math:`1 - sY'`
:math:`\rho`                   ``rho``: radius node of     m
                               the base atlas
:math:`x_k`                    ``base.x_edges``: cell      1
                               edges in :math:`u/\rho`
:math:`q_0,\ q_a`              ``q_one``, ``q_anchor``:    pe
                               charge of a cell at
                               :math:`\beta = 1` and at
                               the anchor, per look
:math:`d`                      ``slope``: the mode         pe
:math:`M`                      ``basis.matrix``: looks to  1
                               monomials
:math:`D_L,\ D_R`              ``left``, ``right``         pe
=============================  ==========================  =========

Q1 is the one-scattering contribution. The shape variable is
``s = beta**-2 - 1`` and the anchor is the nonzero value of s used to fit it.

Method
------
1. **Inputs** (:func:`load_inputs`). Read the base Q1 atlas, the validated
   wavelength rule, a serialized model and its first-entry geometry.
2. **Yield** (:func:`cherenkov_yield_slope`). A unit source,
   :math:`C_0 = 1` and :math:`C_2 = -1/\beta^2`, emits at node :math:`b`
   the light :math:`1 - 1/(\beta n_b)^2 = (1 - 1/n_b^2) - s/n_b^2`, linear
   in :math:`s`. Summed over the rule with
   :math:`S_0 = \sum_b s_{0,b}` and :math:`S_2 = \sum_b s_{0,b}/n_b^2`,

   .. math::
       r(s) = \frac{Y(s)}{Y(0)} = \frac{(S_0 - S_2) - sS_2}{S_0 - S_2}
            = 1 - sY', \qquad Y' = \frac{S_2}{S_0 - S_2} .

3. **Cells** (:func:`cell_charges`). For every radius node and source cell
   :math:`[x_k\rho, x_{k+1}\rho]` of the base atlas, evaluate both beta
   values with
   ``lighthit.muon.first_charge_only.first_scattering_charge_only`` for
   the ten looks of the base atlas: :math:`q_0` and :math:`q_a`.
4. **Mode** (:func:`charge_slope_in_s`). Remove the change in total
   Cherenkov yield before differencing by s:

   .. math::
       d = \frac{q_a/r(s_a) - q_0}{s_a} .

   This is the one-sided difference of :math:`q(s)/r(s)` between
   :math:`s = 0` and :math:`s_a`. The line
   :math:`r(s)\,(q_0 + s\,d)` is exact at both ends; between them its error
   is of second order in :math:`s_a`.
5. **Prefixes** (:func:`prefix_sums`). The looks are turned into monomial
   coefficients, :math:`c = d\,(M^{-1})^T`, and summed over the cells from
   each side, as the charge of the base atlas:

   .. math::
       D_L(x_k) = \sum_{k' < k} c_{k'}, \qquad D_R(x_k) = \sum_{k' \ge k} c_{k'} ,

   so the mode of a piece between two edges is a difference of two
   prefixes. Store the endpoint derivatives in ``first-beta-charge.npz``.
6. **Validation** (:func:`validate`). Compare segment charges at held-out
   betas, radii and cuts with full wavelength quadrature:

   .. math::
       \epsilon = \frac{|q - q_{\rm ref}|}{|q_{\rm ref}|}, \qquad
       \epsilon_{\rm scaled} = \frac{K\,|q - q_{\rm ref}|}
                                    {\max(K\,|q_{\rm ref}|,\ q_{\rm floor})},

   where :math:`K` is the Frank-Tamm prefactor, so that :math:`Kq` is the
   charge of a real track in photoelectrons. The atlas passes if
   :math:`\epsilon_{\rm scaled}` is within ``SCALED_TOLERANCE`` on every cut
   but the narrow one at the cone point, which is reported separately.

See the table builders README for reference-machine timings.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time

import numba
import numpy as np

from _atomic import report_line, savez
from build_response_cubature import (
    SEGMENT_CUTS, TEST_LOOKS, cone_root, scenario_kernel, source_for, uniform_segment)
from build_track_first_atlas import optical_kernel
from lighthit import TransportKernel
from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.muon.first_charge_beta_atlas import FirstChargeBetaAtlas
from lighthit.muon.first_charge_only import first_scattering_charge_only
from lighthit.muon.optics_contract import primary_spectral_quadrature
from lighthit.muon.response_cubature import ResponseCubature
from lighthit.muon.track_first_atlas import TrackFirstAtlasStore, orientation_nodes
from lighthit.prompt import spectral_tables

#: Lowest anchor speed accepted. A guard of the linear approximation in
#: :math:`s`; its value is a choice, open (README, "Open numerical choices").
MIN_ANCHOR = .99

#: Default anchor speed :math:`\beta_a`: the value of the data bundle
#: (``lighthit.muon.first_charge_beta_atlas``, "Method").
DEFAULT_ANCHOR = .999

#: Default radii and speeds of the validation. Choices of the check, open
#: (README, "Open numerical choices").
DEFAULT_CHECK_RADII_M = (4., 10., 30., 80., 180., 280.)
DEFAULT_CHECK_BETAS = (1., .99999, .9999, .9995)

#: Order of the primary wavelength rule of the yield and of the reference
#: charges, the same as in the base atlas (``build_track_first_atlas.NUMERICS``).
SPECTRAL_ORDER = 2

#: Shortest piece, in units of :math:`\rho`, that the route reads from the
#: mode; recorded in the metadata. Measured by
#: ``scripts/measure_muon_ge2.py first-span --spans 0.01 0.02 0.05 0.1 0.2``
#: (``docs/muon-ge2.md``, "Numbers to measure").
MINIMUM_SPAN_OVER_RHO = .05

#: Radius of the state computed once before the timed rows, m. It only has
#: to run every compiled kernel.
COMPILE_RHO_M = 10.

#: Frank-Tamm prefactor :math:`K = 2\pi\alpha\cdot 10^9`, nm/m, with
#: :math:`1/\alpha = 137.035999084` as this builder writes it. The charges of
#: the atlas are per unit :math:`C_0`; a track of length :math:`L` has
#: :math:`C_0 = KL` (``lighthit.constants.FRANK_TAMM_PREFACTOR_NM_PER_M``).
#: The value of ``lighthit.constants`` is the product with
#: :math:`\alpha = 7.2973525693\cdot 10^{-3}` and differs from this one in
#: the twelfth digit; this one is kept so that the reports do not change.
FRANK_TAMM_PREFACTOR_NM_PER_M = 2 * np.pi / 137.035999084 * 1e9

#: :math:`q_{\rm floor}`, pe: below this charge the scaled error is taken
#: relative to the floor. A choice of the check, open.
CHARGE_FLOOR_PE = 1e-5

#: Floor of the denominator of the plain relative error: a reference of
#: exactly zero gives a finite ratio in place of 0/0.
ZERO_GUARD = 1e-300

#: Largest scaled error accepted on the regular cuts, 1 %
#: (``lighthit.muon.first_charge_beta_atlas``: "within 1 % of
#: max(|q|, 1e-5 pe)"). A choice of the check, open.
SCALED_TOLERANCE = .01


@dataclass(frozen=True)
class ValidationCut:
    r"""One source interval :math:`[a, b]` of the validation, in :math:`x = u/\rho`.

    Attributes
    ----------
    name : str
        What the cut tests.
    absolute : tuple of float or None
        :math:`(a, b)` for a cut that does not follow the cone point.
    centre_offset, below, above : float
        For a cut at the cone point :math:`x_c`: the centre is
        :math:`x_c` plus ``centre_offset`` and the interval is
        ``[centre - below, centre + above]``.
    """
    name: str
    absolute: tuple | None = None
    centre_offset: float = 0.
    below: float = 0.
    above: float = 0.

    def interval(self, root: float) -> tuple:
        """The bounds :math:`(a, b)` for the cone point ``root``.

        Examples
        --------
        >>> ValidationCut('around the cone point', below=0.4, above=0.5).interval(root=1.0)
        (0.6, 1.5)
        >>> ValidationCut('wide', absolute=(-1.0, 4.0)).interval(root=1.0)
        (-1.0, 4.0)
        """
        if self.absolute is not None:
            return self.absolute
        centre = root + self.centre_offset
        return (centre - self.below, centre + self.above)


#: The seven cuts of the validation; ``--check-cuts`` selects them by index.
#: The first four are the segments of the wavelength rule
#: (``build_response_cubature.SEGMENT_CUTS``: wide, root, edge, back). The
#: last three are short pieces at the cone point, where the charge changes
#: fastest with :math:`\beta`. The widths are choices of the check, open
#: (README, "Open numerical choices").
VALIDATION_CUTS = (
    ValidationCut('wide', absolute=SEGMENT_CUTS['wide']),
    ValidationCut('around the cone point', below=.4, above=.5),
    ValidationCut('ending just after the cone point', below=1., above=.03),
    ValidationCut('behind the OM', absolute=SEGMENT_CUTS['back']),
    ValidationCut('narrow at the cone point', below=.003, above=.003),
    ValidationCut('short at the cone point', below=.025, above=.025),
    ValidationCut('short just after the cone point', centre_offset=.037, below=.025, above=.025),
)

#: Index of the narrow cut at the cone point. Its width, 0.006 rho, is far
#: below ``MINIMUM_SPAN_OVER_RHO``: the piece lies inside one cell of the
#: base atlas, so its error is that of the :math:`\beta = 1` grid and not of
#: the mode. It is reported as ``max_narrow_error`` and does not enter the
#: pass criterion.
NARROW_CUT = 4


def s_of_beta(beta: float) -> float:
    r"""The shape variable :math:`s = 1/\beta^2 - 1`; :math:`s = 0` at :math:`\beta = 1`.

    Examples
    --------
    >>> s_of_beta(1.0), s_of_beta(0.5)
    (0.0, 3.0)
    """
    return 1 / beta**2 - 1


def cherenkov_yield_slope(tables: dict) -> float:
    r"""Slope :math:`Y'` of the Cherenkov yield ratio :math:`r(s) = 1 - sY'` (step 2).

    .. math::
        Y' = \frac{S_2}{S_0 - S_2}, \qquad S_0 = \sum_b s_{0,b}, \qquad
        S_2 = \sum_b \frac{s_{0,b}}{n_b^2},

    with :math:`s_{0,b}` the quadrature weight times the OM efficiency over
    :math:`\lambda_b^2` (``s0w``) and ``s2w`` :math:`= s_{0,b}/n_b^2`
    (``lighthit.prompt.spectral_tables``).

    Parameters
    ----------
    tables : dict of (B,) arrays
        ``s0w`` and ``s2w`` of the primary wavelength rule, 1/nm.

    Returns
    -------
    float
        :math:`Y'`, dimensionless.

    Examples
    --------
    One node with :math:`n = 2`: :math:`S_2 = S_0/4` and
    :math:`Y' = (1/4)/(3/4) = 1/3`:

    >>> round(cherenkov_yield_slope(dict(s0w=np.array([2.0]), s2w=np.array([0.5]))), 12)
    0.333333333333
    """
    s0 = tables['s0w'].sum()
    s2 = tables['s2w'].sum()
    return float(s2 / (s0 - s2))


def charge_slope_in_s(q_one: np.ndarray, q_anchor: np.ndarray, *, s_anchor: float,
                      yield_ratio_anchor: float) -> np.ndarray:
    r"""The mode :math:`d = (q_a/r(s_a) - q_0)/s_a` (step 4).

    Dividing :math:`q_a` by the yield ratio first leaves in :math:`d` only
    the change of the cone; the yield, the larger part, stays exact in
    :math:`r(s)`.

    Parameters
    ----------
    q_one, q_anchor : arrays
        Charges at :math:`\beta = 1` and at the anchor, pe.
    s_anchor : float
        :math:`s_a > 0`.
    yield_ratio_anchor : float
        :math:`r(s_a)`.

    Returns
    -------
    array
        :math:`d`, pe.

    Examples
    --------
    A charge that follows the yield alone, :math:`q_a = r\,q_0`, has no mode:

    >>> charge_slope_in_s(np.array([2.0]), np.array([1.5]), s_anchor=0.5, yield_ratio_anchor=0.75).tolist()
    [0.0]
    """
    return (np.asarray(q_anchor) / yield_ratio_anchor - np.asarray(q_one)) / s_anchor


def prefix_sums(coefficients: np.ndarray) -> tuple:
    r"""Sums of the cells before and from each edge (step 5).

    .. math::
        D_L(x_k) = \sum_{k' < k} c_{k'}, \qquad D_R(x_k) = \sum_{k' \ge k} c_{k'} .

    Parameters
    ----------
    coefficients : (K, m) array
        Monomial coefficients of the K cells.

    Returns
    -------
    left, right : (K + 1, m) arrays
        :math:`D_L` and :math:`D_R` on the K + 1 edges;
        ``left[0] = right[K] = 0``.

    Examples
    --------
    >>> left, right = prefix_sums(np.array([[1.0], [2.0], [4.0]]))
    >>> left[:, 0].tolist(), right[:, 0].tolist()
    ([0.0, 1.0, 3.0, 7.0], [7.0, 6.0, 4.0, 0.0])
    """
    zero = np.zeros((1, coefficients.shape[1]))
    left = np.vstack((zero, np.cumsum(coefficients, axis=0)))
    right = np.vstack((np.cumsum(coefficients[::-1], axis=0)[::-1], zero))
    return left, right


def cell_charges(local, *, u_near_m: float, u_far_m: float, betas: tuple) -> list:
    r"""Order-1 charge of one source cell at each speed, for the looks of ``local`` (step 3).

    The cell is the unit source :math:`u \in [u_{\rm near}, u_{\rm far}]` of
    ``build_response_cubature.uniform_segment``. Only the all-time charge is
    computed, so the emission times do not enter; they are set to 0 and
    :math:`\ell/c`.

    Returns
    -------
    list of (N,) arrays
        One array of charges per speed, pe.
    """
    length = u_far_m - u_near_m
    charges = []
    for beta in betas:
        source = uniform_segment(u_far_m, length, beta, start_ns=0., end_ns=length / C_VACUUM_M_PER_NS)
        charges.append(first_scattering_charge_only(local, source)[0])
    return charges


@dataclass(frozen=True)
class BuildInputs:
    """What the mode is built from (step 1).

    Attributes
    ----------
    kernel : lighthit.TransportKernel
        One-OM kernel of the model optics.
    base : TrackFirstAtlasStore
        The :math:`\\beta = 1` atlas.
    cubature : ResponseCubature
        The fitted wavelength rule, used for the cells.
    full : lighthit.TransportKernel
        Copy of the kernel with the primary wavelength rule, used for the
        yield and for the reference charges.
    base_digest, rule_digest : str
        SHA256 of the manifest of the base atlas and of the rule file; the
        mode is pinned to both.
    """
    kernel: TransportKernel
    base: TrackFirstAtlasStore
    cubature: ResponseCubature
    full: TransportKernel
    base_digest: str
    rule_digest: str


def load_inputs(args: argparse.Namespace) -> BuildInputs:
    """Open the kernel, the base atlas and the wavelength rule, and check that they share the optics."""
    kernel = optical_kernel(args.model, args.first_entry_tables)
    base = TrackFirstAtlasStore(args.base)
    base.validate_kernel(kernel)
    cubature = ResponseCubature.load(args.cubature)
    cubature.validate_optics(kernel)
    full = copy(kernel)
    full.wavelength = primary_spectral_quadrature(kernel.medium, kernel.detector, order=SPECTRAL_ORDER)
    return BuildInputs(
        kernel=kernel, base=base, cubature=cubature, full=full,
        base_digest=hashlib.sha256((args.base / 'manifest.json').read_bytes()).hexdigest(),
        rule_digest=hashlib.sha256(args.cubature.read_bytes()).hexdigest())


@dataclass(frozen=True)
class BetaModeRow:
    """The mode at one radius node.

    Attributes
    ----------
    left, right : (K + 1, 10) arrays
        Prefixes of the monomial coefficients of the mode, pe.
    cpu_s : float
        CPU time of the row, s.
    """
    left: np.ndarray
    right: np.ndarray
    cpu_s: float


def load_row(path: Path, *, inputs: BuildInputs, anchor: float) -> BetaModeRow:
    """Read a row built earlier; refuse it if the base atlas, the rule or the anchor differ."""
    with np.load(path) as data:
        same = (str(data['base_hash']) == inputs.base_digest and str(data['rule_hash']) == inputs.rule_digest
                and float(data['anchor']) == anchor)
        if not same:
            raise ValueError('resume input differs')
        return BetaModeRow(left=data['left'].copy(), right=data['right'].copy(), cpu_s=float(data['cpu_s']))


def build_row(rho: float, *, inputs: BuildInputs, anchor: float, yield_slope: float, basis,
              workers: int) -> BetaModeRow:
    r"""The mode at the radius node :math:`\rho` (steps 3 to 5).

    Parameters
    ----------
    rho : float
        Radius node of the base atlas, m.
    inputs : BuildInputs
        Kernel, base atlas and wavelength rule.
    anchor : float
        :math:`\beta_a`.
    yield_slope : float
        :math:`Y'`.
    basis : OrientationBasis
        The ten looks of the base atlas and their monomial matrix.
    workers : int
        Threads over source cells; the wavelength sum of a cell stays in
        one thread, in its fixed order.

    Returns
    -------
    BetaModeRow
    """
    local = scenario_kernel(inputs.kernel, float(rho), basis.looks)
    local.wavelength = inputs.cubature.quadrature
    s_anchor = s_of_beta(anchor)
    yield_ratio_anchor = 1 - s_anchor * yield_slope
    cpu = process_time()

    # 3. charges of every cell at beta = 1 and at the anchor
    def cell(bounds):
        u_near_m, u_far_m = bounds
        return cell_charges(local, u_near_m=u_near_m, u_far_m=u_far_m, betas=(1., anchor))

    x_edges = inputs.base.x_edges
    bounds = list(zip(x_edges[:-1] * rho, x_edges[1:] * rho))
    if workers == 1:
        charges = list(map(cell, bounds))
    else:
        with ThreadPoolExecutor(max_workers=min(workers, len(bounds))) as pool:
            charges = list(pool.map(cell, bounds))
    q_one, q_anchor = zip(*charges)
    # 4. the mode per cell and look
    slope = charge_slope_in_s(q_one, q_anchor, s_anchor=s_anchor, yield_ratio_anchor=yield_ratio_anchor)
    # 5. monomial coefficients, c = d (M^-1)^T, and their prefixes
    coefficients = slope @ np.linalg.inv(basis.matrix).T
    left, right = prefix_sums(coefficients)
    return BetaModeRow(left=left, right=right, cpu_s=process_time() - cpu)


def compile_kernels(inputs: BuildInputs, looks: np.ndarray) -> None:
    """Run one order-1 charge before the timed rows, so their times exclude compilation."""
    local = scenario_kernel(inputs.kernel, COMPILE_RHO_M, looks)
    local.wavelength = inputs.cubature.quadrature
    first_scattering_charge_only(local, source_for(inputs.kernel, COMPILE_RHO_M, 1., 'root'))


def validation_tests(model: FirstChargeBetaAtlas, *, inputs: BuildInputs, radii_m: list, betas: list,
                     cuts: list) -> list:
    r"""Charges of the atlas against the full wavelength rule on the held-out pieces (step 6).

    For every radius, speed and selected cut the piece
    :math:`u \in [a\rho, b\rho]` is evaluated for the three looks of
    ``build_response_cubature.TEST_LOOKS``: the reference
    :math:`q_{\rm ref}` with the primary rule and the prediction :math:`q`
    of the mode, with the errors :math:`\epsilon` and
    :math:`\epsilon_{\rm scaled}` of the module docstring.

    Returns
    -------
    list of dict
        One record per radius, speed, cut and look.
    """
    kernel = inputs.kernel
    looks = TEST_LOOKS
    count = len(looks)
    scale = FRANK_TAMM_PREFACTOR_NM_PER_M
    tests = []
    for rho in radii_m:
        for beta in betas:
            root = cone_root(kernel, beta)
            for cut, validation_cut in enumerate(VALIDATION_CUTS):
                if cut not in cuts:
                    continue
                a, b = validation_cut.interval(root)
                length = (b - a) * rho
                source = uniform_segment(b * rho, length, beta, start_ns=0.,
                                         end_ns=length / C_VACUUM_M_PER_NS)
                reference_kernel = scenario_kernel(kernel, rho, looks)
                reference_kernel.wavelength = inputs.full.wavelength
                reference = first_scattering_charge_only(reference_kernel, source)[0]
                prediction = model.query_charge_many(
                    np.full(count, rho), looks, np.full(count, a * rho), np.full(count, b * rho),
                    np.full(count, beta), enforce_span=False)
                error = abs(prediction - reference) / np.maximum(abs(reference), ZERO_GUARD)
                scaled = abs(prediction - reference) * scale / np.maximum(abs(reference) * scale, CHARGE_FLOOR_PE)
                for look in range(count):
                    tests.append(dict(
                        rho_m=rho, beta=beta, cut=cut, look=look, reference=float(reference[look]),
                        prediction=float(prediction[look]), relative_error=float(error[look]),
                        scaled_error=float(scaled[look])))
        report_line('CHECK', rho)
    return tests


def parse_arguments() -> argparse.Namespace:
    """Read and check the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='directory of the beta = 1 order-1 atlas')
    parser.add_argument('--cubature', type=Path, required=True, help='fitted wavelength rule (.npz)')
    parser.add_argument('--anchor', type=float, default=DEFAULT_ANCHOR,
                        help='speed at which the mode is fitted, in [0.99, 1)')
    parser.add_argument('--output', type=Path, required=True, help='directory of the mode and its report')
    parser.add_argument('--model', type=Path, required=True, help='serialized model with the actual glass geometry')
    parser.add_argument('--first-entry-tables', type=Path, required=True,
                        help='prepared geometry for first glass entry')
    parser.add_argument('--workers', type=int, default=1,
                        help='independent source cells; wavelength sums remain ordered')
    parser.add_argument('--check-radii', type=float, nargs='+', default=list(DEFAULT_CHECK_RADII_M),
                        help='radii of the validation, m')
    parser.add_argument('--check-betas', type=float, nargs='+', default=list(DEFAULT_CHECK_BETAS),
                        help='speeds of the validation; the anchor is added')
    parser.add_argument('--check-cuts', type=int, nargs='+', choices=range(len(VALIDATION_CUTS)),
                        default=list(range(len(VALIDATION_CUTS))), help='indices of the validation cuts')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.workers < 1:
        parser.error('positive worker count required')
    if numba.get_num_threads() != 1:
        parser.error('one thread required')
    if not MIN_ANCHOR <= args.anchor < 1:
        parser.error('anchor must lie in [0.99, 1)')
    if not any(cut != NARROW_CUT for cut in args.check_cuts):
        parser.error('include at least one regular validation interval')
    return args


def main() -> None:
    """Build and validate the mode (steps 1 to 6 of the module docstring)."""
    args = parse_arguments()
    # 1. inputs
    inputs = load_inputs(args)
    base = inputs.base
    # 2. yield slope from the primary rule
    yield_slope = cherenkov_yield_slope(spectral_tables(inputs.full))
    basis = orientation_nodes()
    compile_kernels(inputs, basis.looks)
    # 3-5. the mode, one resumable row per radius node
    (args.output / 'rows').mkdir(exist_ok=True)
    begin = perf_counter()
    rows = []
    for i, rho in enumerate(base.radii_m):
        path = args.output / f'rows/{i:03d}.npz'
        if path.exists():
            rows.append(load_row(path, inputs=inputs, anchor=args.anchor))
            continue
        wall = perf_counter()
        row = build_row(rho, inputs=inputs, anchor=args.anchor, yield_slope=yield_slope, basis=basis,
                        workers=args.workers)
        rows.append(row)
        savez(path, left=row.left, right=row.right, cpu_s=row.cpu_s, anchor=args.anchor,
              base_hash=inputs.base_digest, rule_hash=inputs.rule_digest)
        report_line('ROW', json.dumps(dict(rho_m=float(rho), cpu_s=row.cpu_s, wall_s=perf_counter() - wall)))
    metadata = dict(
        beta_min=args.anchor, anchor=args.anchor, parameter='s=beta^-2-1', yield_slope=yield_slope,
        base_manifest_sha256=inputs.base_digest, cubature_sha256=inputs.rule_digest,
        optics_fingerprint=base.metadata['optical_fingerprint'],
        spectral_nodes=len(inputs.cubature.quadrature.weight_nm),
        yield_nodes=len(inputs.full.wavelength.weight_nm), event_input=False,
        charge_only=True, time_response_approximated=False, error_certified=False,
        minimum_span_over_rho=MINIMUM_SPAN_OVER_RHO,
        radial_interpolation='three-node quadratic log of positive segment charge',
        longitudinal_interpolation='componentwise PCHIP of angular charge prefixes')
    payload = dict(schema='lighthit/first-charge-beta/1', metadata=json.dumps(metadata),
                   left=np.array([row.left for row in rows]), right=np.array([row.right for row in rows]))
    path = args.output / 'first-beta-charge.npz'
    savez(path, **payload)
    # 6. validation against the full wavelength rule
    model = FirstChargeBetaAtlas(path, base, require_validated=False)
    check_betas = sorted(set(args.check_betas + [args.anchor]), reverse=True)
    metadata['synthetic_validation_domain'] = dict(radii_m=args.check_radii, betas=check_betas,
                                                   cuts=args.check_cuts)
    tests = validation_tests(model, inputs=inputs, radii_m=args.check_radii, betas=check_betas,
                             cuts=args.check_cuts)
    # The narrow cut at the cone point is limited by the axial grid of the
    # beta = 1 atlas. Its error is reported and takes no part in the verdict.
    regular = [test for test in tests if test['cut'] != NARROW_CUT]
    passed = (all(np.isfinite(test['scaled_error']) for test in regular)
              and max(test['scaled_error'] for test in regular) <= SCALED_TOLERANCE)
    metadata['synthetic_validation_passed'] = bool(passed)
    payload['metadata'] = json.dumps(metadata)
    savez(path, **payload)
    report = dict(
        metadata=metadata, build_cpu_s=sum(row.cpu_s for row in rows), elapsed_s=perf_counter() - begin,
        disk_bytes=path.stat().st_size, tests=tests,
        max_regular_error=max(test['relative_error'] for test in regular),
        max_regular_scaled_error=max(test['scaled_error'] for test in regular),
        max_narrow_error=max((test['relative_error'] for test in tests if test['cut'] == NARROW_CUT),
                             default=None))
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    report_line('SUMMARY', json.dumps({key: value for key, value in report.items() if key != 'tests'}))


if __name__ == '__main__':
    main()
