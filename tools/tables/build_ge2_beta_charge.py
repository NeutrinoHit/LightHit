#!/usr/bin/env python3
r"""Two signed beta modes of the order >=2 charge atlas.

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

The inputs are the directional tables, the order >=2 RTE pack and the
:math:`\beta = 1` atlas; no event enters. The modes are checked against
direct quadrature at radii and speeds that are not nodes of the atlas.

Notation
--------
===============================  ==========================  =========
symbol                           code                        unit
===============================  ==========================  =========
:math:`\beta`                    ``beta``: speed over the    1
                                 speed of light
:math:`\delta`                   ``delta``,                  1
                                 :math:`1/\beta - 1`
:math:`\delta_{\max}`            ``delta_max``,              1
                                 :math:`1/\beta_{\min} - 1`
:math:`h(0)`                     ``harmonics[0]``: cone      1/nm^2
                                 harmonics at
                                 :math:`\beta = 1`
:math:`h^{(1)}, h^{(2)}`         ``harmonics[1]``,           1/nm^2
                                 ``harmonics[2]``: the
                                 modes, the coefficients of
                                 :math:`\delta` and
                                 :math:`\delta^2` in
                                 :math:`h(\delta)`
:math:`\rho`                     ``rho``: impact radius      m
:math:`u`                        axial position of the OM    m
                                 minus that of the emitter
:math:`[u_e, u_s]`               ``u_end_m``,                m
                                 ``u_start_m``: a piece
:math:`N_r`                      ``normalization`` of the    pe
                                 base row
:math:`g(u)`                     point response of a cone    pe/nm
                                 at :math:`\omega = 0`
                                 (``track_ge2_primitive``)
:math:`K`                        ``FRANK_TAMM_PREFACTOR_     nm/m
                                 NM_PER_M``,
                                 :math:`2\pi\alpha\cdot 10^9`
:math:`q`                        charge of a piece           pe
===============================  ==========================  =========

Method
------
1. **Inputs** (:func:`load_inputs`). Read the serialized model, directional
   cache, RTE pack and base atlas. Of the pack only the plane
   :math:`\omega = 0` is kept: its Fourier component is the time-integrated
   charge, and the modes are charge-only.
2. **Modes of the cone** (:func:`cone_modes`). The harmonics :math:`h(\delta)`
   of the cone change with :math:`\beta` through the yield
   :math:`1 - 1/(\beta n)^2` and the angle :math:`\cos\theta_c = 1/(\beta n)`.
   ``lighthit.muon.ge2_beta_response.cone_beta_quadratic`` computes them
   exactly at :math:`\delta = 0,\ \delta_{\max}/2,\ \delta_{\max}` and
   returns the parabola through these three points,

   .. math::
       h(\delta) \approx h(0) + \delta\,h^{(1)} + \delta^2 h^{(2)} .

3. **Rows of the modes** (:func:`build_mode_row`). For :math:`h^{(k)}`,
   :math:`k = 1, 2` (stored at index :math:`k - 1`, ``MODE_POWERS``), the
   charge primitive of the point response :math:`g_k` of that harmonic,
   on the looks of the base atlas, with its panel boundaries and its panel
   order. Each row is divided by the :math:`N_r` of its base row:

   .. math::
       \tilde Q_k(\rho, u) = \frac{1}{N_r}\int^{u} g_k(u')\,du' ,

   without :math:`K`, which the atlas applies at the query
   (``coefficient0_per_m``). A row is stored as the panel polynomials of
   :math:`\tilde Q_k` (``coefficients``, shape ``(T, order + 1)`` for ``T``
   panels) and the *prefix*, the primitive :math:`\tilde Q_k` at the panel
   edges :math:`u_j`, so that :math:`\tilde Q_k(u)` is the prefix of its panel
   plus the panel polynomial from the panel edge to :math:`u`. The atlas adds the modes to the base
   coefficients as

   .. math::
       q(\rho, u; \delta) = K N_r\,[\tilde Q_0 + \delta\,\tilde Q_1
       + \delta^2 \tilde Q_2] ,

   with :math:`\tilde Q_0` the base row (the atlas interpolates
   :math:`\ln N_r` between the radius nodes). Store the stationary coefficients
   and prefixes in ``beta-charge.npz``.
4. **Validation** (:func:`validation_details`). The report compares segment
   charges with direct source integration at held-out impact radii, speeds
   and cuts. For a piece :math:`[u_e, u_s]`, Gauss-Legendre quadrature of
   :math:`q = K\int g\,du` gives two charges,

   .. math::
       q = K\int_{u_e}^{u_s} g(u)\,du ,

   with the exact cone of :math:`\beta` (:math:`q_{\rm ref}`) and with the
   parabola of step 2 (:math:`q_{\rm cone}`). The third,
   :math:`q_{\rm atlas}`, is the charge that the atlas returns for the same
   piece. The scaled errors are

   .. math::
       \epsilon_{\rm cone} = \frac{|q_{\rm cone} - q_{\rm ref}|}{\max(|q_{\rm ref}|, q_{\rm floor})},
       \qquad
       \epsilon_{\rm atlas} = \frac{|q_{\rm atlas} - q_{\rm ref}|}{\max(|q_{\rm ref}|, q_{\rm floor})} .

   The modes pass when, for every :math:`\beta \ge \beta_{\min}`,
   :math:`\epsilon_{\rm cone} \le` ``CONE_TOLERANCE`` and
   :math:`\epsilon_{\rm atlas} \le` ``ATLAS_TOLERANCE``
   (:func:`validation_passed`). Speeds below :math:`\beta_{\min}` are
   outside the atlas; for them only the error of the parabola is reported.
   The same holds at a radius whose interval failed the charge check of the
   base atlas: the muon route integrates directly there. The report lists
   those radii (``radii_outside_base_check_m``).

The build runs on one Numba thread, so that the rows are summed in one fixed
order and a build resumed from its row files gives the same bits.

See the table builders README for reference-machine timings.
"""
import argparse
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, process_time
from typing import Callable

import numba
import numpy as np
from numpy.polynomial.legendre import leggauss

from lighthit._atomic import report_line, savez
from build_track_ge2_atlas import CUT_NAMES, VALIDATION, load_optics, validation_cuts
from lighthit.constants import FRANK_TAMM_PREFACTOR_NM_PER_M
from lighthit.muon.ge2_beta_response import cone_beta_quadratic
from lighthit.muon.ge2_charge_beta_atlas import Ge2ChargeBetaAtlas, ge2_beta_payload
from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas
from lighthit.muon.track_ge2_primitive import (
    SegmentPrimitive, build_track_ge2_orientation_row, cone_point_evaluator, orientation_basis_looks)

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
#: quadrature of the validation. Choices of the check, open: no measurement
#: of the convergence of :math:`q_{\rm ref}` with the nodes and the panel
#: length is recorded; it would have to show a change far below
#: ``CONE_TOLERANCE``.
REFERENCE_NODES_PER_PANEL = 14
REFERENCE_PANEL_M = 2

#: :math:`q_{\rm floor}`, pe: a reference charge below it is replaced by it
#: in the denominator of the scaled errors
#: (``lighthit.muon.ge2_charge_beta_atlas``: "max(|q|, 1e-5 pe)").
CHARGE_FLOOR_PE = 1e-5

#: Largest scaled error of the parabola of the cone, 0.2 %, and of the
#: atlas, 1 % (``lighthit.muon.ge2_charge_beta_atlas``, the paragraph on the
#: builder's check). Choices of the check, open: the charge error that the
#: muon route tolerates at an OM is not derived (README, "Open numerical
#: choices").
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


def check_beta_min(beta_min: float, phase_index: np.ndarray) -> None:
    r"""Refuse a lowest speed outside :math:`1/n_{\min} < \beta_{\min} \le 1`.

    A speed at or below the Cherenkov threshold :math:`\beta n = 1` of some
    wavelength node would put a threshold inside the range and make
    :math:`h(\delta)` non-smooth.

    Examples
    --------
    >>> check_beta_min(0.99, np.array([1.30, 1.35]))
    >>> check_beta_min(0.75, np.array([1.30, 1.35]))
    Traceback (most recent call last):
    ValueError: beta-min must satisfy 1/min(n_phase) < beta-min <= 1 (above the Cherenkov threshold at every wavelength node)
    """
    above_threshold = beta_min * np.min(phase_index) > 1
    if not np.isfinite(beta_min) or not 0 < beta_min <= 1 or not above_threshold:
        raise ValueError('beta-min must satisfy 1/min(n_phase) < beta-min <= 1 '
                         '(above the Cherenkov threshold at every wavelength node)')


def check_radii(radii_m: list, radius_max_m: float) -> None:
    r"""Refuse a check radius outside :math:`0 < \rho < r_{\max}`.

    At :math:`\rho \ge r_{\max}` the radial window of the pack has no axial
    extent, :math:`\sqrt{r_{\max}^2 - \rho^2}` is empty or not real.

    Examples
    --------
    >>> check_radii([3.5, 11.1], radius_max_m=12.)
    >>> check_radii([12.], radius_max_m=12.)
    Traceback (most recent call last):
    ValueError: check radius 12.0 m must be in (0, r_max) with r_max = 12.0 m of the pack
    """
    for rho in radii_m:
        if not 0 < rho < radius_max_m:
            raise ValueError(f'check radius {rho} m must be in (0, r_max) with r_max = {radius_max_m} m of the pack')


@dataclass(frozen=True)
class LoadedInputs:
    """What is read from the files (step 1).

    Attributes
    ----------
    bundle : dict
        Entry of the pack at :math:`\\omega = 0` (:func:`stationary_part`).
    optics : dict
        Optical contract of ``build_track_ge2_atlas.load_optics``.
    base : DiskTrackGe2Atlas
        The :math:`\\beta = 1` atlas.
    base_digest : str
        SHA256 of the manifest of the base atlas.
    evaluator_optics : dict
        Arguments of ``cone_point_evaluator`` (``EVALUATOR_OPTICS``).
    """
    bundle: dict
    optics: dict
    base: DiskTrackGe2Atlas
    base_digest: str
    evaluator_optics: dict


@dataclass(frozen=True)
class BuildInputs:
    """What the modes are built from (steps 1 and 2).

    Attributes
    ----------
    loaded : LoadedInputs
        The files of step 1.
    harmonics : (3, B, L + 1) array
        :math:`h(0), h^{(1)}, h^{(2)}`, 1/nm^2, of step 2.
    cone_digest : str
        SHA256 of the bytes of ``harmonics``; a row is resumed only under
        the same modes.
    """
    loaded: LoadedInputs
    harmonics: np.ndarray
    cone_digest: str

    @property
    def bundle(self) -> dict:
        """Entry of the pack at :math:`\\omega = 0`."""
        return self.loaded.bundle

    @property
    def optics(self) -> dict:
        """Optical contract of the base atlas."""
        return self.loaded.optics

    @property
    def base(self) -> DiskTrackGe2Atlas:
        """The :math:`\\beta = 1` atlas."""
        return self.loaded.base

    @property
    def base_digest(self) -> str:
        """SHA256 of the manifest of the base atlas."""
        return self.loaded.base_digest

    @property
    def evaluator_optics(self) -> dict:
        """Arguments of ``cone_point_evaluator``."""
        return self.loaded.evaluator_optics


def load_inputs(args: argparse.Namespace) -> LoadedInputs:
    r"""Open the optics and the base atlas (step 1).

    The lowest speed must be above the Cherenkov threshold at every
    wavelength node, :math:`\beta_{\min}\, n_b > 1` (:func:`check_beta_min`).

    Parameters
    ----------
    args : argparse.Namespace
        ``pack``, ``cache``, ``model``, ``base`` and ``beta_min`` of the
        command line (:func:`build_parser`).

    Returns
    -------
    LoadedInputs
    """
    prepared = load_optics(args.pack, args.cache, args.model)
    optics = prepared.metadata
    check_beta_min(args.beta_min, optics['phase_index'])
    base = DiskTrackGe2Atlas(args.base)
    base.validate_kernel(prepared.kernel)
    return LoadedInputs(
        bundle=stationary_part(prepared.bundle), optics=optics, base=base,
        base_digest=sha256_of_file(args.base / 'manifest.json'),
        evaluator_optics={key: optics[key] for key in EVALUATOR_OPTICS})


def cone_modes(loaded: LoadedInputs, *, beta_min: float) -> BuildInputs:
    r"""The parabola of the cone in :math:`\delta = 1/\beta - 1` (step 2).

    Calls ``cone_beta_quadratic`` for the harmonics :math:`h(0), h^{(1)},
    h^{(2)}` at the nodes of :func:`cone_delta_nodes`.

    Parameters
    ----------
    loaded : LoadedInputs
        The files of step 1.
    beta_min : float
        Lowest speed of the modes, above the Cherenkov threshold.

    Returns
    -------
    BuildInputs
        ``loaded`` with the harmonics, (3, B, L + 1), 1/nm^2, and their digest.
    """
    harmonics = cone_beta_quadratic(
        wavelength_nm=loaded.optics['wavelength_nm'], phase_index=loaded.optics['phase_index'],
        degree=loaded.bundle['degree'], beta_min=beta_min)
    cone_digest = hashlib.sha256(np.ascontiguousarray(harmonics).tobytes()).hexdigest()
    return BuildInputs(loaded=loaded, harmonics=harmonics, cone_digest=cone_digest)


@dataclass(frozen=True)
class ModeRow:
    """The two modes at one radius node.

    Attributes
    ----------
    coefficients : list of two (T, order + 1) arrays
        ``integrated_coefficients`` of mode 1 and mode 2, real, divided by
        the base :math:`N_r`.
    prefix : list of two arrays
        Their prefixes: the primitive :math:`\\tilde Q_k` at the panel edges
        (step 3), real, divided by the base :math:`N_r`.
    cpu_seconds : float
        CPU time of the row, s.
    """
    coefficients: list[np.ndarray]
    prefix: list[np.ndarray]
    cpu_seconds: float


def load_mode_row(path: Path, inputs: BuildInputs) -> ModeRow:
    """Read a row built earlier; refuse it if the base atlas or the modes of the cone differ.

    Parameters
    ----------
    path : Path
        A row file ``rows/NNN.npz`` of :func:`build_or_resume_rows`.
    inputs : BuildInputs
        Their digests must equal those stored in the file.

    Returns
    -------
    ModeRow
    """
    with np.load(path) as data:
        if str(data['base_manifest_sha256']) != inputs.base_digest:
            raise ValueError(f'row file {path} was built from another beta = 1 atlas '
                             '(manifest SHA256 differs); choose a new output directory')
        if 'cone_modes_sha256' not in data or str(data['cone_modes_sha256']) != inputs.cone_digest:
            raise ValueError('resume cone approximation differs; choose a new output directory')
        modes = range(len(MODE_POWERS))
        return ModeRow(coefficients=[data['coefficients'][mode].copy() for mode in modes],
                       prefix=[data['prefix'][mode].copy() for mode in modes],
                       cpu_seconds=float(data['cpu_seconds']))


def build_mode_row(*, index: int, rho: float, base_row: SegmentPrimitive, inputs: BuildInputs) -> ModeRow:
    r"""Charge rows of :math:`h^{(1)}` and :math:`h^{(2)}` at one radius node (step 3).

    Parameters
    ----------
    index : int
        Index of the radius node in the base atlas.
    rho : float
        Its impact radius, m.
    base_row : SegmentPrimitive
        Charge row of the base atlas at the node (an element of
        ``DiskTrackGe2Atlas.charge_rows``): its panel edges and its panel
        order are reused.
    inputs : BuildInputs
        Optics, base atlas and modes.

    Returns
    -------
    ModeRow
    """
    looks = orientation_basis_looks()
    normalization = inputs.base.manifest['rows'][index]['normalization']
    cpu_begin_s = process_time()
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
    return ModeRow(coefficients=coefficients, prefix=prefix, cpu_seconds=process_time() - cpu_begin_s)


def build_or_resume_rows(inputs: BuildInputs, *, output_dir: Path) -> list[ModeRow]:
    """The rows of the modes at every radius node of the base atlas (step 3).

    One file ``rows/NNN.npz`` per node; a node with a file is read back
    (:func:`load_mode_row`), any other is built and written.
    """
    rows_dir = output_dir / 'rows'
    rows_dir.mkdir(exist_ok=True)
    rows = []
    for index, (rho, base_row) in enumerate(zip(inputs.base.impact_nodes_m, inputs.base.charge_rows)):
        path = rows_dir / f'{index:03d}.npz'
        if path.exists():
            rows.append(load_mode_row(path, inputs))
            continue
        wall_begin_s = perf_counter()
        row = build_mode_row(index=index, rho=rho, base_row=base_row, inputs=inputs)
        rows.append(row)
        savez(path, coefficients=np.array(row.coefficients), prefix=np.array(row.prefix),
              base_manifest_sha256=inputs.base_digest, cone_modes_sha256=inputs.cone_digest,
              cpu_seconds=row.cpu_seconds)
        report_line('ROW', json.dumps(dict(index=index, rho_m=float(rho), cpu_s=row.cpu_seconds,
                                           wall_s=perf_counter() - wall_begin_s)))
    return rows


def cone_delta_nodes(beta_min: float) -> list[float]:
    r"""The nodes :math:`0, \delta_{\max}/2, \delta_{\max}` of the parabola of the cone (step 2).

    These are the nodes that ``cone_beta_quadratic`` fits through the exact
    cone.

    Examples
    --------
    >>> cone_delta_nodes(0.5)
    [0.0, 0.5, 1.0]
    """
    delta_max = 1 / beta_min - 1
    return [0., delta_max / 2, delta_max]


def mode_metadata(inputs: BuildInputs, *, beta_min: float) -> dict:
    """The description stored in ``beta-charge.npz`` next to the modes.

    Parameters
    ----------
    inputs : BuildInputs
        Optics, base atlas and modes.
    beta_min : float
        Lowest speed of the modes.

    Returns
    -------
    dict
        Plain values, to be stored as JSON.
    """
    return dict(
        optics_fingerprint=inputs.optics['optics_fingerprint'], base_manifest_sha256=inputs.base_digest,
        beta_min=beta_min, parameter='delta=1/beta-1', polynomial_order=max(MODE_POWERS),
        cone_approximation='quadratic exact-cone interpolation',
        cone_delta_nodes=cone_delta_nodes(beta_min), charge_only=True, scattering_order='>=2',
        event_input=False, cone_modes_sha256=inputs.cone_digest,
        source_degree=int(inputs.bundle['degree']), wavelength_nodes=len(inputs.optics['wavelength_nm']),
        threshold_crossings_supported=False, source_clock_used=False, error_certified=False,
        interpolation='modes divided by N_r of the base row; the atlas interpolates ln N_r and the divided '
                      'rows between radius nodes as for the beta = 1 rows')


@dataclass(frozen=True)
class QuadratureRule:
    """Points and weights of a quadrature on a piece.

    Attributes
    ----------
    u_m : (P,) array
        Points, m.
    weights_m : (P,) array
        Weights, m; their sum is the length of the piece.
    """
    u_m: np.ndarray
    weights_m: np.ndarray


def gauss_panels(u_end_m: float, u_start_m: float) -> QuadratureRule:
    r"""Gauss-Legendre points and weights on :math:`[u_e, u_s]` in panels of at most ``REFERENCE_PANEL_M`` (step 4).

    A panel :math:`[u_k, u_{k+1}]` of half-width :math:`h_k` carries the
    points :math:`u = u_k + h_k(\xi_i + 1)` and the weights :math:`h_k w_i`,
    with :math:`\xi_i, w_i` the rule on :math:`[-1, 1]`.

    Returns
    -------
    QuadratureRule
        ``u_m``, the points, m; ``weights_m``, the weights, m, with the sum
        :math:`u_s - u_e`.

    Examples
    --------
    Five metres give three panels of 14 points; the rule integrates
    :math:`u^2` from 0 to 5 to :math:`125/3`:

    >>> rule = gauss_panels(0.0, 5.0)
    >>> len(rule.u_m), round(float(rule.weights_m.sum()), 12), round(float(rule.weights_m @ rule.u_m**2), 9)
    (42, 5.0, 41.666666667)
    """
    nodes, node_weights = leggauss(REFERENCE_NODES_PER_PANEL)
    panels = max(1, int(np.ceil((u_start_m - u_end_m) / REFERENCE_PANEL_M)))
    edges = np.linspace(u_end_m, u_start_m, panels + 1)
    half = np.diff(edges) / 2
    u_m = (edges[:-1, None] + half[:, None] * (nodes + 1)).ravel()
    weights_m = (half[:, None] * node_weights).ravel()
    return QuadratureRule(u_m=u_m, weights_m=weights_m)


def scaled_error(charge_pe: float, reference_pe: float) -> float:
    r""":math:`|q - q_{\rm ref}| / \max(|q_{\rm ref}|, q_{\rm floor})`, the error of the validation.

    Examples
    --------
    >>> round(scaled_error(1.01, 1.0), 12)
    0.01
    >>> scaled_error(2e-5, 0.0)  # a dark reference is judged against the floor, 1e-5 pe
    2.0
    """
    denominator_pe = max(abs(reference_pe), CHARGE_FLOOR_PE)
    return float(abs(charge_pe - reference_pe) / denominator_pe)


@dataclass(frozen=True)
class ValidationCharges:
    """The charges of one piece, one value per look, pe (step 4).

    ``q_ref`` : exact cone; ``q_cone`` : parabola of the cone; ``q_atlas`` :
    the atlas, ``None`` below :math:`\\beta_{\\min}` and where the base atlas
    failed its charge check.
    """
    q_ref: np.ndarray
    q_cone: np.ndarray
    q_atlas: np.ndarray | None


@dataclass(frozen=True)
class ValidationRecord:
    """One line of the report of the validation: a radius, speed, cut and look.

    ``reference_pe`` is :math:`q_{\\rm ref}`; the scaled errors are
    :math:`\\epsilon_{\\rm cone}` and :math:`\\epsilon_{\\rm atlas}`, the
    latter ``None`` below :math:`\\beta_{\\min}` and where the base atlas failed
    its charge check.
    """
    rho_m: float
    beta: float
    cut: int
    look: int
    reference_pe: float
    cone_scaled_error: float
    atlas_scaled_error: float | None


@dataclass(frozen=True)
class BetaSummary:
    r"""The largest scaled errors of one speed; ``max_atlas_scaled_error`` is ``None`` when the atlas was not queried."""
    beta: float
    max_cone_scaled_error: float | None
    max_atlas_scaled_error: float | None


@dataclass(frozen=True)
class PointEvaluators:
    """The point responses :math:`g(u)` at one radius and speed (step 4).

    ``exact`` is that of the exact cone of :math:`\\beta`, ``parabola`` that of
    the parabola of step 2. Each maps the points ``u_m``, (P,) m, to an array
    of shape (L, P, 1): look, point, frequency.
    """
    exact: Callable[[np.ndarray], np.ndarray]
    parabola: Callable[[np.ndarray], np.ndarray]


def piece_charges(model: Ge2ChargeBetaAtlas, *, rho: float, beta: float,
                  evaluators: PointEvaluators, piece_m: tuple[float, float],
                  beta_min: float) -> ValidationCharges:
    r"""The three charges of one piece :math:`[u_e, u_s]` for each look (step 4).

    :math:`q_{\rm ref}` and :math:`q_{\rm cone}` are
    :math:`\sum_i K w_i\, g(u_i)` over the rule of :func:`gauss_panels`;
    :math:`q_{\rm atlas}` is the query of the atlas.

    Parameters
    ----------
    model : Ge2ChargeBetaAtlas
        The atlas with the modes just built.
    rho : float
        Impact radius, m.
    beta : float
        Speed of the muon over the speed of light.
    evaluators : PointEvaluators
        Point responses of the exact cone and of the parabola at ``beta``.
    piece_m : (u_start_m, u_end_m)
        The piece, :math:`u_s > u_e`, m.
    beta_min : float
        Lowest speed of the atlas; below it ``q_atlas`` is ``None``. So it
        is at a radius whose interval failed the charge check of the base
        atlas: the muon route does not query the atlas there.

    Returns
    -------
    ValidationCharges
        Arrays of shape ``(L,)``, pe, with ``L = len(VALIDATION.looks)``.
    """
    u_start_m, u_end_m = piece_m
    looks = np.array(VALIDATION.looks)
    look_count = len(looks)
    rule = gauss_panels(u_end_m, u_start_m)
    k_weights_nm = rule.weights_m * FRANK_TAMM_PREFACTOR_NM_PER_M  # K w_i, so that q = sum_i K w_i g(u_i)
    # axes of a point response: look, point, frequency (the single omega = 0)
    q_ref = np.einsum('p,lpf->l', k_weights_nm, evaluators.exact(rule.u_m)).real
    q_cone = np.einsum('p,lpf->l', k_weights_nm, evaluators.parabola(rule.u_m)).real
    q_atlas = None
    if beta >= beta_min and model.supports_many(rho, beta, u_start_m, u_end_m):
        q_atlas = model.segment_charge_many(
            rho=np.full(look_count, rho), looks=looks, a=np.full(look_count, u_start_m),
            b=np.full(look_count, u_end_m), beta=np.full(look_count, beta),
            coefficient0_per_m=FRANK_TAMM_PREFACTOR_NM_PER_M)
    return ValidationCharges(q_ref=q_ref, q_cone=q_cone, q_atlas=q_atlas)


def point_evaluators(inputs: BuildInputs, *, rho: float, beta: float) -> PointEvaluators:
    r"""Point responses of the exact cone and of the parabola of step 2 at one radius and speed.

    The parabola is :math:`h(0) + \delta h^{(1)} + \delta^2 h^{(2)}`
    with :math:`\delta = 1/\beta - 1`.

    Parameters
    ----------
    inputs : BuildInputs
        Optics and modes.
    rho : float
        Impact radius, m.
    beta : float
        Speed of the muon over the speed of light.

    Returns
    -------
    PointEvaluators
    """
    looks = np.array(VALIDATION.looks)
    harmonics = inputs.harmonics
    exact = cone_point_evaluator(inputs.bundle, impact_m=rho, look=looks, beta=beta,
                                 backend='fused-looks', **inputs.evaluator_optics)
    delta = 1 / beta - 1
    parabola = cone_point_evaluator(
        inputs.bundle, impact_m=rho, look=looks,
        source_harmonics=harmonics[0] + delta * harmonics[1] + delta**2 * harmonics[2],
        backend='fused-looks', **inputs.evaluator_optics)
    return PointEvaluators(exact=exact, parabola=parabola)


def validation_records(charges: ValidationCharges, *, rho: float, beta: float, cut: int) -> list[ValidationRecord]:
    """One record per look of the charges of one piece.

    Parameters
    ----------
    charges : ValidationCharges
        The charges of the piece, (L,) arrays, pe.
    rho : float
        Impact radius, m.
    beta : float
        Speed of the muon over the speed of light.
    cut : int
        Index of the piece (``build_track_ge2_atlas.CUT_NAMES``).

    Returns
    -------
    list of ValidationRecord
        ``L`` records, one per look.
    """
    records = []
    for look, q_ref in enumerate(charges.q_ref):
        atlas_error = None
        if charges.q_atlas is not None:
            atlas_error = scaled_error(charges.q_atlas[look], q_ref)
        records.append(ValidationRecord(
            rho_m=rho, beta=beta, cut=cut, look=look, reference_pe=float(q_ref),
            cone_scaled_error=scaled_error(charges.q_cone[look], q_ref), atlas_scaled_error=atlas_error))
    return records


def validation_details(model: Ge2ChargeBetaAtlas, *, inputs: BuildInputs, radii_m: list, betas: list,
                       cuts: list, beta_min: float) -> list[ValidationRecord]:
    r"""Charges of the modes against direct quadrature of the exact cone (step 4).

    Parameters
    ----------
    model : Ge2ChargeBetaAtlas
        The atlas with the modes just built.
    inputs : BuildInputs
        Optics and modes.
    radii_m : list of float
        Impact radii of the check, m.
    betas : list of float
        Speeds of the check.
    cuts : list of int
        Indices of the pieces (``build_track_ge2_atlas.CUT_NAMES``).
    beta_min : float
        Lowest speed of the atlas.

    The radii should not be nodes of the base atlas, or the check is not held
    out (not enforced). For every radius, speed and
    selected piece of ``build_track_ge2_atlas.validation_cuts``, clipped to
    the radial window, the three charges of the module docstring are
    computed for the three looks of the base atlas check. A piece that the
    clip leaves empty is skipped. The window ends at :math:`r_{\max}` of the
    pack (``radius_window_m`` of the optics), as in the base atlas: a piece
    at impact radius :math:`\rho` is clipped to
    :math:`|u| \le u_{\max} = \sqrt{r_{\max}^2 - \rho^2}`. The reference is
    integrated only where the pack has tables, so :math:`q_{\rm ref}` and
    :math:`q_{\rm atlas}` see the same source. Every radius must satisfy
    :math:`\rho < r_{\max}` (:func:`check_radii`).

    Returns
    -------
    list of ValidationRecord
        One record per radius, speed, cut and look: the reference charge
        and the two scaled errors (``atlas_scaled_error`` is None where
        :func:`piece_charges` does not query the atlas).
    """
    radius_max_m = float(inputs.optics['radius_window_m'][1])
    check_radii(radii_m, radius_max_m)
    records = []
    for rho in radii_m:
        u_max_m = np.sqrt(radius_max_m**2 - rho * rho)
        clipped_cuts = np.clip(validation_cuts(rho, u_max_m), -u_max_m, u_max_m)
        for beta in betas:
            evaluators = point_evaluators(inputs, rho=rho, beta=beta)
            for cut, (u_start_m, u_end_m) in enumerate(clipped_cuts):
                if cut not in cuts or u_start_m <= u_end_m:
                    continue
                charges = piece_charges(model, rho=rho, beta=beta, evaluators=evaluators,
                                        piece_m=(u_start_m, u_end_m), beta_min=beta_min)
                records.extend(validation_records(charges, rho=rho, beta=beta, cut=cut))
            report_line('VALIDATION', json.dumps(dict(rho_m=rho, beta=beta)))
    return records


def summary_by_beta(details: list[ValidationRecord], betas: list) -> list[BetaSummary]:
    """The largest scaled errors of each speed.

    Examples
    --------
    >>> details = [
    ...     ValidationRecord(rho_m=3.5, beta=1.0, cut=0, look=0, reference_pe=2.0,
    ...                      cone_scaled_error=0.001, atlas_scaled_error=0.004),
    ...     ValidationRecord(rho_m=3.5, beta=1.0, cut=0, look=1, reference_pe=2.0,
    ...                      cone_scaled_error=0.0015, atlas_scaled_error=0.002)]
    >>> summary_by_beta(details, betas=[1.0])
    [BetaSummary(beta=1.0, max_cone_scaled_error=0.0015, max_atlas_scaled_error=0.004)]
    """
    summary = []
    for beta in betas:
        records = [record for record in details if record.beta == beta]
        atlas_errors = [record.atlas_scaled_error for record in records if record.atlas_scaled_error is not None]
        summary.append(BetaSummary(
            beta=beta, max_cone_scaled_error=max((record.cone_scaled_error for record in records), default=None),
            max_atlas_scaled_error=max(atlas_errors, default=None)))
    return summary


def validation_passed(summary: list[BetaSummary], *, beta_min: float) -> bool:
    """Whether both errors stay within their tolerances at every speed from ``beta_min`` to 1.

    A speed at which no radius of the check lies in a validated interval of
    the base atlas leaves the modes unchecked, so it does not pass.

    Examples
    --------
    >>> good = BetaSummary(1.0, max_cone_scaled_error=0.001, max_atlas_scaled_error=0.004)
    >>> bad = BetaSummary(0.99, max_cone_scaled_error=0.001, max_atlas_scaled_error=0.02)
    >>> slow = BetaSummary(0.95, max_cone_scaled_error=0.5, max_atlas_scaled_error=None)
    >>> validation_passed([good, slow], beta_min=0.99), validation_passed([good, bad, slow], beta_min=0.99)
    (True, False)
    >>> validation_passed([BetaSummary(1.0, max_cone_scaled_error=0.001, max_atlas_scaled_error=None)], beta_min=0.99)
    False
    """
    inside = [row for row in summary if row.beta >= beta_min]
    cone_ok = all(row.max_cone_scaled_error is not None and row.max_cone_scaled_error <= CONE_TOLERANCE
                  for row in inside)
    atlas_ok = all(row.max_atlas_scaled_error is not None and row.max_atlas_scaled_error <= ATLAS_TOLERANCE
                   for row in inside)
    return bool(cone_ok and atlas_ok)


def write_mode_atlas(inputs: BuildInputs, rows: list[ModeRow], *, metadata: dict, path: Path) -> dict:
    """Write the modes as ``beta-charge.npz`` (step 3).

    Parameters
    ----------
    inputs : BuildInputs
        Its base atlas gives the panel structure of the file.
    rows : list of ModeRow
        One per radius node of the base atlas.
    metadata : dict
        The description of :func:`mode_metadata`.
    path : Path
        The file.

    Returns
    -------
    dict
        The payload of the file, to be written again with the validation.
    """
    modes = range(len(MODE_POWERS))
    payload = ge2_beta_payload(
        inputs.base, coefficients=[[row.coefficients[mode] for row in rows] for mode in modes],
        prefix=[[row.prefix[mode] for row in rows] for mode in modes], metadata=metadata)
    savez(path, **payload)
    return payload


def build_parser() -> argparse.ArgumentParser:
    """The command line of the builder."""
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
    parser.add_argument('--check-cuts', type=int, nargs='+', choices=range(len(CUT_NAMES)),
                        default=list(range(len(CUT_NAMES))),
                        help='indices of the validation pieces (build_track_ge2_atlas.CUT_NAMES)')
    return parser


def parse_arguments(parser: argparse.ArgumentParser) -> argparse.Namespace:
    """Read the command line, create the output directory and require one Numba thread."""
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if numba.get_num_threads() != 1:
        parser.error('one Numba thread required: the rows are then summed in a fixed order and reproduce bit for bit')
    return args


@dataclass(frozen=True)
class ValidationResult:
    """The outcome of step 4.

    Attributes
    ----------
    betas : list of float
        Speeds of the check, descending, with ``beta_min`` among them.
    details : list of ValidationRecord
        One per radius, speed, cut and look.
    summary : list of BetaSummary
        The largest errors of each speed.
    passed : bool
        Whether both tolerances hold from ``beta_min`` to 1 (:func:`validation_passed`).
    """
    betas: list[float]
    details: list[ValidationRecord]
    summary: list[BetaSummary]
    passed: bool


def validate_modes(model: Ge2ChargeBetaAtlas, *, inputs: BuildInputs, args: argparse.Namespace) -> ValidationResult:
    """Check the modes against independent quadrature (step 4).

    Parameters
    ----------
    model : Ge2ChargeBetaAtlas
        The atlas with the modes just built.
    inputs : BuildInputs
        Optics and modes.
    args : argparse.Namespace
        ``check_radii``, ``check_betas``, ``check_cuts`` and ``beta_min``.

    Returns
    -------
    ValidationResult
    """
    betas = sorted(set(args.check_betas + [args.beta_min]), reverse=True)
    details = validation_details(model, inputs=inputs, radii_m=args.check_radii, betas=betas,
                                 cuts=args.check_cuts, beta_min=args.beta_min)
    summary = summary_by_beta(details, betas)
    passed = validation_passed(summary, beta_min=args.beta_min)
    return ValidationResult(betas=betas, details=details, summary=summary, passed=passed)


def write_validated_atlas(path: Path, *, payload: dict, metadata: dict, args: argparse.Namespace,
                          validation: ValidationResult) -> None:
    """Add the validation domain and verdict to the metadata and write ``beta-charge.npz`` again."""
    metadata['synthetic_validation_domain'] = dict(radii_m=args.check_radii, betas=validation.betas,
                                                   cuts=args.check_cuts)
    metadata['radii_outside_base_check_m'] = sorted({
        record.rho_m for record in validation.details
        if record.beta >= args.beta_min and record.atlas_scaled_error is None})
    metadata['synthetic_validation_passed'] = validation.passed
    payload['metadata'] = json.dumps(metadata)
    savez(path, **payload)


def write_report(output_dir: Path, *, metadata: dict, validation: ValidationResult, rows: list[ModeRow],
                 model: Ge2ChargeBetaAtlas, wall_begin_s: float, cpu_begin_s: float) -> None:
    """Write ``report.json`` (all records) and log the report without the records."""
    report = dict(
        metadata=metadata, summary=[asdict(row) for row in validation.summary],
        details=[asdict(row) for row in validation.details],
        build_cpu_seconds=sum(row.cpu_seconds for row in rows),
        elapsed_seconds=perf_counter() - wall_begin_s, process_cpu_seconds=process_time() - cpu_begin_s,
        disk_bytes=(output_dir / 'beta-charge.npz').stat().st_size, resident_bytes=model.resident_bytes)
    (output_dir / 'report.json').write_text(json.dumps(report, indent=2))
    report_line('SUMMARY', json.dumps({key: value for key, value in report.items() if key != 'details'}))


def main() -> None:
    """Build and validate the two modes (steps 1 to 4 of the module docstring)."""
    parser = build_parser()
    args = parse_arguments(parser)
    # 1. optics and base atlas; 2. modes of the cone
    try:
        loaded = load_inputs(args)
        check_radii(args.check_radii, float(loaded.optics['radius_window_m'][1]))
        inputs = cone_modes(loaded, beta_min=args.beta_min)
    except ValueError as error:
        parser.error(str(error))
    wall_begin_s, cpu_begin_s = perf_counter(), process_time()
    # 3. rows of the modes, one resumable file per radius node
    rows = build_or_resume_rows(inputs, output_dir=args.output)
    metadata = mode_metadata(inputs, beta_min=args.beta_min)
    path = args.output / 'beta-charge.npz'
    payload = write_mode_atlas(inputs, rows, metadata=metadata, path=path)
    # 4. independent quadrature at radii not used to build the rows
    model = Ge2ChargeBetaAtlas(path, inputs.base, require_validated=False)
    validation = validate_modes(model, inputs=inputs, args=args)
    write_validated_atlas(path, payload=payload, metadata=metadata, args=args, validation=validation)
    write_report(args.output, metadata=metadata, validation=validation, rows=rows, model=model,
                 wall_begin_s=wall_begin_s, cpu_begin_s=cpu_begin_s)


if __name__ == '__main__':
    main()
