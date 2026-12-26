#!/usr/bin/env python3
r"""Order-1 charge of a track slightly slower than light: its slope in :math:`s = 1/\beta^2 - 1`.

Why
---
The order-1 atlas holds :math:`\beta = 1`. A slower piece of track emits less
light, by a factor known exactly from the spectrum, and on a narrower cone.
With the yield taken out, the remaining change of the charge is small and
nearly linear in :math:`s = 1/\beta^2 - 1`. This script extends the charge of
the :math:`\beta = 1` atlas to the speeds between the anchor and 1: it
tabulates the slope of that remaining change, the *mode*, on the grid of the
base atlas. The charge of every speed between the anchor and 1 then follows
from two tables (``lighthit.muon.first_charge_beta_atlas``). Only the charge
is treated; no time response is built and no event enters.

Notation
--------
The charges are those of the unit source :math:`C_0 = 1`
(``build_response_cubature.uniform_segment``). A real track has the charge
:math:`K q` in photoelectrons, with :math:`K` the Frank-Tamm prefactor.

.. list-table::
   :header-rows: 1

   * - symbol
     - code
     - unit
   * - :math:`s`
     - ``s_of_beta(beta)``: :math:`1/\beta^2 - 1`
     - 1
   * - :math:`\beta_a,\ s_a`
     - ``anchor``, ``s_anchor``
     - 1
   * - :math:`\lambda_b,\ n_b`
     - node and phase index of the primary wavelength rule
     - nm, 1
   * - :math:`a_b`
     - ``tables['s0w']``: weight of node :math:`b` times OM efficiency over :math:`\lambda_b^2`
     - 1/nm
   * - :math:`S_0,\ S_2`
     - ``tables['s0w'].sum()``, ``tables['s2w'].sum()``
     - 1/nm
   * - :math:`Y'`
     - ``yield_slope``
     - 1
   * - :math:`r(s)`
     - ``yield_ratio``: :math:`1 - sY'`
     - 1
   * - :math:`K`
     - ``FRANK_TAMM_PREFACTOR_NM_PER_M``
     - nm/m
   * - :math:`\rho`
     - ``rho``: radius node of the base atlas
     - m
   * - :math:`u`
     - ``u_near_m``, ``u_far_m``: emitter position along the track
     - m
   * - :math:`x_k`
     - ``base.x_edges``: cell edges in :math:`u/\rho`
     - 1
   * - :math:`\ell`
     - ``length_m``: length of a cell
     - m
   * - :math:`q_0,\ q_a`
     - ``q_one``, ``q_anchor``: charge of a cell at :math:`\beta = 1` and at the anchor, per look
     - pe/K
   * - :math:`d`
     - ``slope``: the mode
     - pe/K
   * - :math:`M`
     - ``basis.matrix``: looks to monomials
     - 1
   * - :math:`D_L,\ D_R`
     - ``left``, ``right``
     - pe/K
   * - :math:`q,\ q_{\rm ref}`
     - ``prediction``, ``reference``
     - pe/K
   * - :math:`\epsilon,\ \epsilon_{\rm scaled}`
     - ``relative_error``, ``scaled_error``
     - 1
   * - :math:`q_{\rm floor}`
     - ``CHARGE_FLOOR_PE``
     - pe

Q1 is the one-scattering contribution. The shape variable is
:math:`s = 1/\beta^2 - 1`. The anchor is the speed :math:`\beta_a < 1` at
which the slope is fitted; :math:`s_a = 1/\beta_a^2 - 1` is its value of
:math:`s`.

Method
------
1. **Inputs** (:func:`load_inputs`). Read the base Q1 atlas, the validated
   wavelength rule, a serialized model and its first-entry geometry.
2. **Yield** (:func:`cherenkov_yield_slope`). A unit source,
   :math:`C_0 = 1` and :math:`C_2 = -1/\beta^2`, emits at node :math:`b`
   the light :math:`1 - 1/(\beta n_b)^2 = (1 - 1/n_b^2) - s/n_b^2`, linear
   in :math:`s`. Summed over the rule with
   :math:`S_0 = \sum_b a_b` and :math:`S_2 = \sum_b a_b/n_b^2`,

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
   prefixes. Store :math:`D_L` and :math:`D_R` of every radius node in
   ``first-beta-charge.npz`` (arrays ``left`` and ``right``).
6. **Validation** (:func:`validation_tests`). Compare segment charges at held-out
   betas, radii and cuts with full wavelength quadrature
   (:func:`validation_errors`):

   .. math::
       \epsilon = \frac{|q - q_{\rm ref}|}{|q_{\rm ref}|}, \qquad
       \epsilon_{\rm scaled} = \frac{K\,|q - q_{\rm ref}|}
                                    {\max(K\,|q_{\rm ref}|,\ q_{\rm floor})},

   where :math:`K q` is the charge of a real track in photoelectrons. The
   atlas passes if :math:`\epsilon_{\rm scaled}` is within
   ``SCALED_TOLERANCE`` on every cut that enters the verdict
   (:func:`verdict`); the narrow cut at the cone point is reported
   separately.

See the table builders README for reference-machine timings.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from copy import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, process_time
from typing import Callable, Sequence, TypeVar

import numba
import numpy as np

from lighthit._atomic import report_line, savez
from build_response_cubature import (
    SEGMENT_CUTS, TEST_LOOKS, cone_root, scenario_kernel, source_for, uniform_segment)
from build_track_first_atlas import NUMERICS, optical_kernel
from lighthit import TransportKernel
# K = 2 pi alpha 1e9 nm/m: the charges of the atlas are per unit C_0 = 1, and
# K q is the charge in pe; taken from lighthit.constants so that the builder
# and the runtime scale charges by the same number to the last digit
from lighthit.constants import C_VACUUM_M_PER_NS, FRANK_TAMM_PREFACTOR_NM_PER_M
from lighthit.muon.first_charge_beta_atlas import RADIAL_NODES, FirstChargeBetaAtlas
from lighthit.muon.first_charge_only import first_scattering_charge_only
from lighthit.muon.optics_contract import primary_spectral_quadrature
from lighthit.muon.response_cubature import ResponseCubature
from lighthit.muon.track_first_atlas import OrientationBasis, TrackFirstAtlasStore, orientation_nodes
from lighthit.prompt import spectral_tables

#: Lowest anchor speed accepted. A guard of the linear approximation in
#: :math:`s`: the error of :math:`r(s)(q_0 + sd)` between the ends is of order
#: :math:`s_a^2`: with :math:`s(0.99) = 0.0203` it is 4e-4, below the
#: error of the base atlas (README, "Accuracy of the finished tables").
MIN_ANCHOR = .99

#: Default anchor speed :math:`\beta_a`: the value of the data bundle
#: (``lighthit.muon.first_charge_beta_atlas``, "Method").
DEFAULT_ANCHOR = .999

#: Default radii and speeds of the validation: radii between the
#: nodes of the base atlas over its whole range, speeds from the anchor to 1.
DEFAULT_CHECK_RADII_M = (4., 10., 30., 80., 180., 280.)
DEFAULT_CHECK_BETAS = (1., .99999, .9999, .9995)

#: Order of the primary wavelength rule of the yield and of the reference
#: charges; one number with the base atlas (``build_track_first_atlas.NUMERICS``).
SPECTRAL_ORDER = NUMERICS.spectral_order

#: Shortest piece, in units of :math:`\rho`, that the route reads from the
#: mode. At this width the charge is within 1.2e-3 of the direct integral
#: at 5, 20 and 80 m, at 0.02 :math:`\rho` within 1.3e-2
#: (``python scripts/atlas_settings.py span``; ``docs/muon-ge2.md``).
MINIMUM_SPAN_OVER_RHO = .05

#: Radius of the state computed once before the timed rows, m. It only has
#: to run every compiled kernel.
COMPILE_RHO_M = 10.

#: :math:`q_{\rm floor}`, pe: below this charge the scaled error is taken
#: relative to the floor. A hundred pieces at the floor together stay a
#: factor 10 below the threshold of 0.01 pe.
CHARGE_FLOOR_PE = 1e-5

#: Floor of the denominator of the plain relative error: a reference of
#: exactly zero gives a finite ratio in place of 0/0.
ZERO_GUARD = 1e-300

#: Largest scaled error accepted on the regular cuts, 1 %
#: (``lighthit.muon.first_charge_beta_atlas``: "within 1 % of
#: max(|q|, 1e-5 pe)"): below the Poisson error of an OM up to 10,000 pe.
SCALED_TOLERANCE = .01

T = TypeVar('T')
R = TypeVar('R')


@dataclass(frozen=True)
class Interval:
    r"""A source interval :math:`[a, b]` in :math:`x = u/\rho`."""
    lower: float
    upper: float


@dataclass(frozen=True)
class ValidationCut:
    r"""One source interval :math:`[a, b]` of the validation, in :math:`x = u/\rho`.

    Attributes
    ----------
    name : str
        What the cut tests.
    absolute : Interval or None
        :math:`[a, b]` for a cut that does not follow the cone point.
    centre_offset, below, above : float
        For a cut at the cone point :math:`x_c`: the centre is
        :math:`x_c` plus ``centre_offset`` and the interval is
        ``[centre - below, centre + above]``.
    in_verdict : bool
        Whether the error on this cut enters the pass criterion.
    """
    name: str
    absolute: Interval | None = None
    centre_offset: float = 0.
    below: float = 0.
    above: float = 0.
    in_verdict: bool = True

    def interval(self, root: float) -> Interval:
        """The bounds :math:`[a, b]` for the cone point ``root``.

        Examples
        --------
        >>> ValidationCut('around the cone point', below=0.4, above=0.5).interval(root=1.0)
        Interval(lower=0.6, upper=1.5)
        >>> ValidationCut('wide', absolute=Interval(-1.0, 4.0)).interval(root=1.0)
        Interval(lower=-1.0, upper=4.0)
        """
        if self.absolute is not None:
            return self.absolute
        centre = root + self.centre_offset
        return Interval(lower=centre - self.below, upper=centre + self.above)


#: The seven cuts of the validation; ``--check-cuts`` selects them by index.
#: The first four are the segments of the wavelength rule
#: (``build_response_cubature.SEGMENT_CUTS``: wide, root, edge, back). The
#: last three are short pieces at the cone point, where the charge changes
#: fastest with :math:`\beta`. Two of them have the width
#: ``MINIMUM_SPAN_OVER_RHO``, the shortest the route reads; the offset 0.037
#: of the last cut is above half that width, so the piece lies past the cone
#: point.
#:
#: The narrow cut at the cone point is 0.006 :math:`\rho` wide, far below
#: ``MINIMUM_SPAN_OVER_RHO``: the piece lies inside one cell of the base
#: atlas, so its error is that of the :math:`\beta = 1` grid and not of the
#: mode. It is reported as ``max_narrow_error`` and does not enter the
#: pass criterion.
VALIDATION_CUTS = (
    ValidationCut('wide', absolute=Interval(*SEGMENT_CUTS['wide'])),
    ValidationCut('around the cone point', below=.4, above=.5),
    ValidationCut('ending just after the cone point', below=1., above=.03),
    ValidationCut('behind the OM', absolute=Interval(*SEGMENT_CUTS['back'])),
    ValidationCut('narrow at the cone point', below=.003, above=.003, in_verdict=False),
    ValidationCut('short at the cone point', below=.025, above=.025),
    ValidationCut('short just after the cone point', centre_offset=.037, below=.025, above=.025),
)


def s_of_beta(beta: float) -> float:
    r"""The shape variable :math:`s = 1/\beta^2 - 1`; :math:`s = 0` at :math:`\beta = 1`.

    Examples
    --------
    >>> s_of_beta(1.0), s_of_beta(0.5)
    (0.0, 3.0)
    """
    return 1 / beta**2 - 1


def yield_ratio(s: float, yield_slope: float) -> float:
    r"""The Cherenkov yield ratio :math:`r(s) = Y(s)/Y(0) = 1 - sY'` (step 2).

    Examples
    --------
    At :math:`\beta = 1`, :math:`s = 0` and the ratio is 1; at :math:`s = 0.5`
    with :math:`Y' = 1/3` it is :math:`1 - 1/6`:

    >>> yield_ratio(0.0, 1 / 3), round(yield_ratio(0.5, 1 / 3), 12)
    (1.0, 0.833333333333)
    """
    return 1 - s * yield_slope


def cherenkov_yield_slope(tables: dict) -> float:
    r"""Slope :math:`Y'` of the Cherenkov yield ratio :math:`r(s) = 1 - sY'` (step 2).

    .. math::
        Y' = \frac{S_2}{S_0 - S_2}, \qquad S_0 = \sum_b a_b, \qquad
        S_2 = \sum_b \frac{a_b}{n_b^2},

    with :math:`a_b` the quadrature weight times the OM efficiency over
    :math:`\lambda_b^2` (``s0w``) and ``s2w`` :math:`= a_b/n_b^2`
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
        Charges at :math:`\beta = 1` and at the anchor, per unit :math:`C_0`
        (:math:`K q` in pe).
    s_anchor : float
        :math:`s_a > 0`.
    yield_ratio_anchor : float
        :math:`r(s_a)`.

    Returns
    -------
    array
        :math:`d`, per unit :math:`C_0`.

    Examples
    --------
    A charge that follows the yield alone, :math:`q_a = r\,q_0`, has no mode:

    >>> charge_slope_in_s(np.array([2.0]), np.array([1.5]), s_anchor=0.5, yield_ratio_anchor=0.75).tolist()
    [0.0]
    """
    return (np.asarray(q_anchor) / yield_ratio_anchor - np.asarray(q_one)) / s_anchor


@dataclass(frozen=True)
class Prefixes:
    r""":math:`D_L` and :math:`D_R` on the K + 1 cell edges, each of shape (K + 1, m)."""
    left: np.ndarray
    right: np.ndarray


def prefix_sums(coefficients: np.ndarray) -> Prefixes:
    r"""Sums of the cells before and from each edge (step 5).

    .. math::
        D_L(x_k) = \sum_{k' < k} c_{k'}, \qquad D_R(x_k) = \sum_{k' \ge k} c_{k'} .

    Parameters
    ----------
    coefficients : (K, m) array
        Monomial coefficients of the K cells.

    Returns
    -------
    Prefixes
        :math:`D_L` and :math:`D_R` on the K + 1 edges;
        ``left[0] = right[K] = 0``.

    Examples
    --------
    >>> prefixes = prefix_sums(np.array([[1.0], [2.0], [4.0]]))
    >>> prefixes.left[:, 0].tolist(), prefixes.right[:, 0].tolist()
    ([0.0, 1.0, 3.0, 7.0], [7.0, 6.0, 4.0, 0.0])
    """
    zero = np.zeros((1, coefficients.shape[1]))
    left = np.vstack((zero, np.cumsum(coefficients, axis=0)))
    right = np.vstack((np.cumsum(coefficients[::-1], axis=0)[::-1], zero))
    return Prefixes(left=left, right=right)


@dataclass(frozen=True)
class CellCharges:
    r"""Charges of one source cell, one value per look.

    Attributes
    ----------
    q_one, q_anchor : (N,) arrays
        :math:`q_0` at :math:`\beta = 1` and :math:`q_a` at the anchor, per
        unit :math:`C_0` (:math:`K q` in pe).
    """
    q_one: np.ndarray
    q_anchor: np.ndarray


def cell_charges(local: TransportKernel, *, u_near_m: float, u_far_m: float,
                 anchor: float) -> CellCharges:
    r"""Order-1 charge of one source cell at :math:`\beta = 1` and at the anchor (step 3).

    The cell is the unit source :math:`u \in [u_{\rm near}, u_{\rm far}]` of
    ``build_response_cubature.uniform_segment``. Only the all-time charge is
    computed, so the emission times do not enter; they are set to 0 and
    :math:`\ell/c`.

    Parameters
    ----------
    local : lighthit.TransportKernel
        The OM at one radius, with the ``N`` looks, and the wavelength rule.
    u_near_m, u_far_m : float
        Ends of the cell along the track, m.
    anchor : float
        :math:`\beta_a`.

    Returns
    -------
    CellCharges
    """
    length_m = u_far_m - u_near_m
    charges = []
    for beta in (1., anchor):
        source = uniform_segment(u_far_m, length_m, beta, start_ns=0., end_ns=length_m / C_VACUUM_M_PER_NS)
        charges.append(first_scattering_charge_only(local, source).charge_pe)
    return CellCharges(q_one=charges[0], q_anchor=charges[1])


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
    kernel = optical_kernel(args.model, args.first_entry_tables, args.settings)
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
        :math:`D_L` and :math:`D_R`: prefixes of the monomial coefficients
        of the mode, per unit :math:`C_0`.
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
            raise ValueError(f'{path}: built from another base atlas, wavelength rule or anchor; '
                             'delete it to rebuild')
        return BetaModeRow(left=data['left'].copy(), right=data['right'].copy(), cpu_s=float(data['cpu_s']))


def map_over_cells(function: Callable[[T], R], items: Sequence[T], *, workers: int) -> list[R]:
    """``[function(item) for item in items]`` over ``workers`` threads, in the order of ``items``.

    Examples
    --------
    >>> map_over_cells(lambda x: x * x, [1, 2, 3], workers=1)
    [1, 4, 9]
    >>> map_over_cells(lambda x: x * x, [1, 2, 3], workers=2)
    [1, 4, 9]
    """
    if workers == 1:
        return list(map(function, items))
    with ThreadPoolExecutor(max_workers=min(workers, len(items))) as pool:
        return list(pool.map(function, items))


def mode_prefixes(rho: float, *, inputs: BuildInputs, anchor: float, yield_slope: float,
                  basis: OrientationBasis, workers: int) -> Prefixes:
    r""":math:`D_L` and :math:`D_R` of the mode at the radius node :math:`\rho` (steps 3 to 5).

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
    Prefixes
    """
    local = scenario_kernel(inputs.kernel, float(rho), basis.looks)
    local.wavelength = inputs.cubature.quadrature
    s_anchor = s_of_beta(anchor)
    x_edges = inputs.base.x_edges
    bounds = list(zip(x_edges[:-1] * rho, x_edges[1:] * rho))

    def charges_of(cell_bounds):
        u_near_m, u_far_m = cell_bounds
        return cell_charges(local, u_near_m=u_near_m, u_far_m=u_far_m, anchor=anchor)

    # 3. charges of every cell at beta = 1 and at the anchor
    charges = map_over_cells(charges_of, bounds, workers=workers)
    q_one = np.array([cell.q_one for cell in charges])
    q_anchor = np.array([cell.q_anchor for cell in charges])
    # 4. the mode per cell and look
    slope = charge_slope_in_s(q_one, q_anchor, s_anchor=s_anchor,
                              yield_ratio_anchor=yield_ratio(s_anchor, yield_slope))
    # 5. monomial coefficients, c = d (M^-1)^T, and their prefixes
    return prefix_sums(slope @ np.linalg.inv(basis.matrix).T)


def build_row(rho: float, *, inputs: BuildInputs, anchor: float, yield_slope: float,
              basis: OrientationBasis, workers: int) -> BetaModeRow:
    r"""The mode at the radius node :math:`\rho`, with its CPU time (see :func:`mode_prefixes`)."""
    cpu = process_time()
    prefixes = mode_prefixes(rho, inputs=inputs, anchor=anchor, yield_slope=yield_slope, basis=basis,
                             workers=workers)
    return BetaModeRow(left=prefixes.left, right=prefixes.right, cpu_s=process_time() - cpu)


def compile_kernels(inputs: BuildInputs, looks: np.ndarray) -> None:
    """Run one order-1 charge before the timed rows, so their times exclude compilation."""
    local = scenario_kernel(inputs.kernel, COMPILE_RHO_M, looks)
    local.wavelength = inputs.cubature.quadrature
    source = source_for(inputs.kernel, rho_m=COMPILE_RHO_M, beta=1., cut='root')
    first_scattering_charge_only(local, source)


@dataclass(frozen=True)
class ValidationErrors:
    r""":math:`\epsilon` and :math:`\epsilon_{\rm scaled}` per look."""
    relative: np.ndarray
    scaled: np.ndarray


def validation_errors(prediction: np.ndarray, reference: np.ndarray) -> ValidationErrors:
    r"""The errors of step 6 of a prediction :math:`q` against the reference :math:`q_{\rm ref}`.

    .. math::
        \epsilon = \frac{|q - q_{\rm ref}|}{\max(|q_{\rm ref}|, 10^{-300})}, \qquad
        \epsilon_{\rm scaled} = \frac{K\,|q - q_{\rm ref}|}
                                     {\max(K\,|q_{\rm ref}|,\ q_{\rm floor})} .

    The guard :math:`10^{-300}` keeps :math:`\epsilon` finite for a reference
    of exactly zero. :math:`q_{\rm floor}` does the same for
    :math:`\epsilon_{\rm scaled}` and, in addition, takes a charge far below
    one photoelectron relative to the floor.

    Examples
    --------
    A prediction 1 % above a reference of :math:`10^{-3}` (in :math:`1/K`
    units, so that :math:`K q_{\rm ref}` is far above the floor) has
    :math:`\epsilon = \epsilon_{\rm scaled} = 0.01`:

    >>> errors = validation_errors(np.array([1.01e-3]), np.array([1e-3]))
    >>> round(float(errors.relative[0]), 9), round(float(errors.scaled[0]), 9)
    (0.01, 0.01)

    A zero reference with a zero prediction gives zero, not 0/0:

    >>> validation_errors(np.array([0.0]), np.array([0.0])).relative.tolist()
    [0.0]
    """
    scale = FRANK_TAMM_PREFACTOR_NM_PER_M
    difference = abs(prediction - reference)
    relative = difference / np.maximum(abs(reference), ZERO_GUARD)
    scaled = difference * scale / np.maximum(abs(reference) * scale, CHARGE_FLOOR_PE)
    return ValidationErrors(relative=relative, scaled=scaled)


@dataclass(frozen=True)
class ValidationRecord:
    """One validation charge: a radius, a speed, a cut and a look."""
    rho_m: float
    beta: float
    cut: int
    look: int
    reference: float
    prediction: float
    relative_error: float
    scaled_error: float


def validation_tests(model: FirstChargeBetaAtlas, *, inputs: BuildInputs, radii_m: Sequence[float],
                     betas: Sequence[float], cuts: Sequence[int]) -> list[ValidationRecord]:
    r"""Charges of the atlas against the full wavelength rule on the held-out pieces (step 6).

    For every radius, speed and selected cut the piece
    :math:`u \in [a\rho, b\rho]` is evaluated for the three looks of
    ``build_response_cubature.TEST_LOOKS``: the reference
    :math:`q_{\rm ref}` with the primary rule and the prediction :math:`q`
    of the mode, with the errors :math:`\epsilon` and
    :math:`\epsilon_{\rm scaled}` of :func:`validation_errors`.

    Returns
    -------
    list of ValidationRecord
        One record per radius, speed, cut and look.
    """
    looks = TEST_LOOKS
    count = len(looks)
    tests = []
    for rho in radii_m:
        reference_kernel = scenario_kernel(inputs.kernel, rho, looks)
        reference_kernel.wavelength = inputs.full.wavelength
        for beta in betas:
            root = cone_root(inputs.kernel, beta)
            for cut_index, cut in enumerate(VALIDATION_CUTS):
                if cut_index not in cuts:
                    continue
                piece = cut.interval(root)
                length_m = (piece.upper - piece.lower) * rho
                source = uniform_segment(piece.upper * rho, length_m, beta, start_ns=0.,
                                         end_ns=length_m / C_VACUUM_M_PER_NS)
                reference = first_scattering_charge_only(reference_kernel, source).charge_pe
                prediction = model.query_charge_many(
                    rho=np.full(count, rho), look=looks, lo=np.full(count, piece.lower * rho),
                    hi=np.full(count, piece.upper * rho), beta=np.full(count, beta), enforce_span=False)
                errors = validation_errors(prediction, reference)
                for look in range(count):
                    tests.append(ValidationRecord(
                        rho_m=rho, beta=beta, cut=cut_index, look=look, reference=float(reference[look]),
                        prediction=float(prediction[look]), relative_error=float(errors.relative[look]),
                        scaled_error=float(errors.scaled[look])))
        report_line('CHECK', rho)
    return tests


def regular_records(tests: Sequence[ValidationRecord]) -> list[ValidationRecord]:
    """The records of the cuts that enter the pass criterion."""
    return [test for test in tests if VALIDATION_CUTS[test.cut].in_verdict]


def verdict(tests: Sequence[ValidationRecord]) -> bool:
    r"""Whether :math:`\epsilon_{\rm scaled}` is finite and within ``SCALED_TOLERANCE`` on every regular cut.

    Examples
    --------
    >>> good = ValidationRecord(4., 1., 0, 0, 1., 1., 0., 0.005)
    >>> verdict([good])
    True
    >>> verdict([good, ValidationRecord(4., 1., 0, 1, 1., 1., 0., 0.02)])
    False
    """
    scaled = [test.scaled_error for test in regular_records(tests)]
    return bool(all(np.isfinite(scaled)) and max(scaled) <= SCALED_TOLERANCE)


def build_rows(inputs: BuildInputs, *, args: argparse.Namespace, yield_slope: float,
               basis: OrientationBasis) -> list[BetaModeRow]:
    """Steps 3 to 5 for every radius node; one resumable file per node in ``<output>/rows``."""
    (args.output / 'rows').mkdir(exist_ok=True)
    rows = []
    for i, rho in enumerate(inputs.base.radii_m):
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
    return rows


def atlas_metadata(inputs: BuildInputs, *, anchor: float, yield_slope: float) -> dict:
    """The metadata of ``first-beta-charge.npz``."""
    return dict(
        beta_min=anchor, anchor=anchor, parameter='s=beta^-2-1', yield_slope=yield_slope,
        base_manifest_sha256=inputs.base_digest, cubature_sha256=inputs.rule_digest,
        optics_fingerprint=inputs.base.metadata['optical_fingerprint'],
        spectral_nodes=len(inputs.cubature.quadrature.weight_nm),
        yield_nodes=len(inputs.full.wavelength.weight_nm), event_input=False,
        charge_only=True, time_response_approximated=False, error_certified=False,
        minimum_span_over_rho=MINIMUM_SPAN_OVER_RHO,
        radial_interpolation='three-node quadratic log of positive segment charge',
        longitudinal_interpolation='componentwise PCHIP of angular charge prefixes')


def write_atlas(path: Path, rows: Sequence[BetaModeRow], metadata: dict) -> None:
    """Write the atlas: the prefixes of every radius node and the metadata."""
    savez(path, schema='lighthit/first-charge-beta/1', metadata=json.dumps(metadata),
          left=np.array([row.left for row in rows]), right=np.array([row.right for row in rows]))


def write_report(args: argparse.Namespace, *, path: Path, rows: Sequence[BetaModeRow], metadata: dict,
                 tests: Sequence[ValidationRecord], elapsed_s: float) -> None:
    """Write ``report.json`` and the summary line; the narrow cut is reported apart from the verdict."""
    regular = regular_records(tests)
    narrow = [test.relative_error for test in tests if not VALIDATION_CUTS[test.cut].in_verdict]
    report = dict(
        metadata=metadata, build_cpu_s=sum(row.cpu_s for row in rows), elapsed_s=elapsed_s,
        disk_bytes=path.stat().st_size, tests=[asdict(test) for test in tests],
        max_regular_error=max(test.relative_error for test in regular),
        max_regular_scaled_error=max(test.scaled_error for test in regular),
        max_narrow_error=max(narrow, default=None))
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    report_line('SUMMARY', json.dumps({key: value for key, value in report.items() if key != 'tests'}))


def parse_arguments() -> argparse.Namespace:
    """Read and check the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', type=Path, required=True, help='directory of the beta = 1 order-1 atlas')
    parser.add_argument('--cubature', type=Path, required=True, help='fitted wavelength rule (.npz)')
    parser.add_argument('--anchor', type=float, default=DEFAULT_ANCHOR,
                        help=f'speed at which the mode is fitted, in [{MIN_ANCHOR}, 1)')
    parser.add_argument('--output', type=Path, required=True, help='directory of the mode and its report')
    parser.add_argument('--model', type=Path, required=True, help='serialized model with the actual glass geometry')
    parser.add_argument('--settings', type=Path, help='shower manifest with the bank settings')
    parser.add_argument('--first-entry-tables', type=Path, required=True,
                        help='prepared geometry for first glass entry')
    parser.add_argument('--workers', type=int, default=1,
                        help='independent source cells; wavelength sums remain ordered')
    parser.add_argument('--check-radii', type=float, nargs='+',
                        help='radii of the validation, m')
    parser.add_argument('--check-betas', type=float, nargs='+',
                        help='speeds of the validation; the anchor is added')
    parser.add_argument('--check-cuts', type=int, nargs='+', choices=range(len(VALIDATION_CUTS)),
                        default=list(range(len(VALIDATION_CUTS))), help='indices of the validation cuts')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.workers < 1:
        parser.error('positive worker count required')
    if numba.get_num_threads() != 1:
        parser.error('set NUMBA_NUM_THREADS=1 so that the wavelength sums keep their fixed order')
    if not MIN_ANCHOR <= args.anchor < 1:
        parser.error(f'anchor must lie in [{MIN_ANCHOR}, 1)')
    if args.check_betas is None:
        args.check_betas = [beta for beta in DEFAULT_CHECK_BETAS if beta >= args.anchor]
    if any(not args.anchor <= beta <= 1 for beta in args.check_betas):
        parser.error(f'check speeds must lie in [{args.anchor}, 1]')
    if not any(VALIDATION_CUTS[cut].in_verdict for cut in args.check_cuts):
        parser.error('include at least one regular validation interval')
    return args


def main() -> None:
    """Build and validate the mode (steps 1 to 6 of the module docstring)."""
    args = parse_arguments()
    # 1. inputs
    inputs = load_inputs(args)
    radii = inputs.base.radii_m
    if len(radii) < RADIAL_NODES or not np.all(np.diff(radii) > 0):
        raise ValueError(f'order-1 beta interpolation requires at least {RADIAL_NODES} increasing radii')
    low, high = radii[0], radii[-1]
    if args.check_radii is None:
        args.check_radii = [rho for rho in DEFAULT_CHECK_RADII_M if low <= rho <= high]
        if not any(rho not in radii for rho in args.check_radii):
            raise ValueError('supply --check-radii with a radius between base nodes in metres')
    elif any(not low <= rho <= high for rho in args.check_radii):
        raise ValueError(f'check radii must lie in [{low}, {high}] m')
    # 2. yield slope from the primary rule
    yield_slope = cherenkov_yield_slope(spectral_tables(inputs.full))
    basis = orientation_nodes()
    compile_kernels(inputs, basis.looks)
    # 3-5. the mode, one resumable row per radius node
    begin = perf_counter()
    rows = build_rows(inputs, args=args, yield_slope=yield_slope, basis=basis)
    metadata = atlas_metadata(inputs, anchor=args.anchor, yield_slope=yield_slope)
    # The atlas is written before the validation because FirstChargeBetaAtlas
    # reads it from disk; it is written again with the verdict.
    path = args.output / 'first-beta-charge.npz'
    write_atlas(path, rows, metadata)
    # 6. validation against the full wavelength rule
    model = FirstChargeBetaAtlas(path, inputs.base, require_validated=False)
    check_betas = sorted(set(args.check_betas + [args.anchor]), reverse=True)
    metadata['synthetic_validation_domain'] = dict(radii_m=args.check_radii, betas=check_betas,
                                                   cuts=args.check_cuts)
    tests = validation_tests(model, inputs=inputs, radii_m=args.check_radii, betas=check_betas,
                             cuts=args.check_cuts)
    metadata['synthetic_validation_passed'] = verdict(tests)
    write_atlas(path, rows, metadata)
    write_report(args, path=path, rows=rows, metadata=metadata, tests=tests, elapsed_s=perf_counter() - begin)


if __name__ == '__main__':
    main()
