#!/usr/bin/env python3
r"""First-entry arrival moments on the existing coarse muon preview grid.

Arrival-direction moments at the glass of an OM from a stationary Cherenkov
cone, averaged over the cells of the coarse :math:`(\rho, z, \beta)` grid of
the muon preview, separately for exactly one scattering (Q1) and for two or
more (GE2). The moments are deterministic; only the cells that need a
positive reference carry a Monte Carlo error. No event enters preparation.
The grid, the source groups and the interpolation layout are those of the
Monte Carlo preview of ``build_positive_fluence.py``: that preview proposes
the OMs, and this table gives the charge of each for every look.

Why
---
Tabulate the angular charge response used after coarse receiver selection.
The muon route first selects the OMs a piece of track can light, and then
needs the charge each of them counts for its own look direction. For a
stationary Cherenkov cone of speed :math:`\beta` the light arriving at an OM
at cylindrical position :math:`(\rho, z)` is described by ten moments of its
arrival direction; the charge for any look is a contraction of these with
the cubic angular acceptance (``lighthit.muon.angular_preview``).

A moment is the light that arrives at the glass weighted by a monomial of
the arrival direction :math:`\hat d` (components :math:`d_\rho, d_\varphi,
d_z` in the meridian frame of the track), integrated over the arrival
directions,

.. math::
    M_k = \int m_k(\hat d)\, dQ(\hat d) ,

with :math:`dQ` the charge arriving from :math:`d\Omega` and :math:`m_k` the
monomials of the Notation table; :math:`M_0` is the total charge. A look
:math:`\hat n` counts the charge

.. math::
    Q(\hat n) = \sum_k C_k(\hat n;\, a_0..a_3)\, M_k ,

where :math:`C_k` is the response of ``cubic_response`` to a unit
:math:`M_k`. In step 4 this is the matrix :math:`D_{ik} = C_k(\hat n_i)`.

Notation
--------
=============================  ============================  ==========
symbol                         code                          unit
=============================  ============================  ==========
:math:`\rho, z`                ``rho``, ``z``: cylindrical   m
                               position of the OM centre
                               relative to the emitter
:math:`\beta`                  ``beta``                      1
:math:`R`                      ``radius_m``: glass radius    m
:math:`\alpha_\ell`            ``alpha``: Legendre           as stored
                               coefficients of the angular
                               acceptance
:math:`a_0..a_3`               ``polynomial``: its power     as
                               coefficients                  :math:`\alpha`
:math:`M_k,\ k = 0..9`         last axis of ``moments``:     see
                               moments of the arrival        ``angular_preview``
                               direction :math:`1, d_\rho,
                               d_z, d_\rho^2, d_\rho d_z,
                               d_z^2, d_\rho^3, d_\rho^2
                               d_z, d_\rho d_z^2, d_z^3`
order index                    axis 1 of ``moments``: 0 is
                               exactly one scattering (Q1),
                               1 is two and more (GE2)
:math:`\mu_t, \mu_s`           ``mut``, ``mus`` of a band    1/m
:math:`\varpi`                 ``albedo``,                   1
                               :math:`\mu_s/\mu_t`
:math:`S_0, S_2`               ``s0w``, ``s2w``: band sums   see
                               of the Frank-Tamm light       ``lighthit.prompt``
:math:`n`                      ``phase_index`` of a band     1
=============================  ============================  ==========

Each (rho, z, beta) cell stores the meridian moments of arrivals through
cubic order, separately for Q1 and GE2.

Method
------
1. **Inputs** (:func:`load_inputs`). Read the model, stationary
   point-reference bank, first-entry spectral Q1 tables and fluence grid,
   and check that the Q1 tables were built for the glass and the water of
   the model.
2. **Cell average** (:func:`cell_average_rule`, :func:`radial_nodes`,
   :func:`cell_z_nodes`). A
   cell is averaged over its area in the meridian half-plane,

   .. math::
       \langle f\rangle = \frac{1}{(\rho_1^2 - \rho_0^2)(z_1 - z_0)}
           \int_{z_0}^{z_1}\!\!\int_{\rho_0^2}^{\rho_1^2} f\; d(\rho^2)\, dz ,

   by Gauss-Legendre rules in :math:`\rho^2` and in :math:`z`.
3. **Q1** (:meth:`PreviewPhysics.q1_moments`). Integrate Q1 with
   ``lighthit.muon._surface_preview.cone_first_moments``, which gives the
   ten moments at a point directly.
4. **GE2** (:func:`ge2_orientation_design`, :meth:`PreviewPhysics.ge2_moments`).
   Recover GE2 moments from
   orientation samples: the point response of the bank is evaluated for ten
   looks :math:`\hat n_i`; the response for a look is linear in the moments,
   :math:`q_i = \sum_k D_{ik} M_k`, with :math:`D_{ik}` the cubic response
   of a unit moment vector, so :math:`M = D^{-1} q`. Beyond the radial
   window of the bank the GE2 moments are left zero.
5. **Positivity** (:meth:`PreviewPhysics.replace_cells`). Check the cubic over the
   full unit disk of looks (``lighthit.muon._preview_positivity``). Where
   the cell needs a positive reference (negative total charge or a failed
   certificate), use ``positive_multiple_cell`` from
   ``lighthit.muon._surface_preview_mc``, a positive Monte Carlo estimate
   with the band light of :func:`cherenkov_band_weights`. Its standard
   error of the charge :math:`M_0` is stored in ``sigma``; elsewhere
   ``sigma`` is zero. The reference seed controls its sampling error.
6. **Join** (:meth:`PreviewBuild.join`). Join the row checkpoints into
   ``surface-preview.npz``.

The numerical settings (azimuth order, panel width, cell order, number of
reference samples, proposal floor) have no convergence study yet; they are
marked open at their definitions.

See the table builders README for reference-machine timings.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np

from lighthit._atomic import publish, report_line, savez
from build_track_ge2_atlas import load_optics
from lighthit import TransportKernel, _receiver_acceptance_moments, _receiver_first_lookup
from lighthit.band_fold import zero_frequency
from lighthit.muon import _preview_positivity, _surface_preview, _surface_preview_mc
from lighthit.muon.preview import check_atlas_optics
from lighthit.muon._preview_positivity import certified_moments, observer_bernstein_map
from lighthit.muon._surface_preview import cone_first_moments
from lighthit.muon._surface_preview_mc import MomentEstimate, first_tail, positive_multiple_cell
from lighthit.muon.angular_preview import MOMENT_COUNT, cubic_response
from lighthit.muon.positive_fluence import PositiveFluenceAtlas
from lighthit.muon.track_ge2_primitive import cone_point_evaluator, orientation_basis_looks
from lighthit._phase_function_numba import PhaseTable
from lighthit.phase_functions import HenyeyGreenstein, phase_from_options, phase_record, same_phase_function
from lighthit.prompt import spectral_tables
from lighthit.receiver_first_spectral import SpectralFirstEntry

#: Highest degree of the acceptance a cubic contraction represents.
ACCEPTANCE_DEGREE = 3

#: Gauss-Legendre nodes per azimuthal panel of ``cone_first_moments``.
#: Like the settings below it acts on the selection of OMs only
#: (README, "Accuracy of the finished tables").
AZIMUTH_GAUSS_ORDER = 4

#: Defaults of the command line: largest transformed azimuthal panel,
#: Gauss-Legendre order of the cell average, samples and seed of the
#: positive reference. The sampling spread is stored with every cell and
#: enters the certificate, so fewer samples certify fewer cells.
DEFAULT_PHI_PANEL = .5
DEFAULT_SPATIAL_ORDER = 4
DEFAULT_REFERENCE_SAMPLES = 32768
DEFAULT_REFERENCE_SEED = 41

#: Lowest continuation probability of the proposal of the positive
#: reference, the default ``proposal`` of ``positive_multiple_cell``. The
#: proposal is raised to the largest albedo when that is larger; any
#: value gives the same mean and changes the sampling spread only.
MIN_REFERENCE_PROPOSAL = .5

#: Radii at which the compiled kernels are called once before the worker
#: threads start. A radius must lie outside the glass, :math:`\rho > R`, for
#: Q1, and also inside the radial window of the bank, :math:`\rho <` its
#: end, for GE2; both radii satisfy this on the grid of the muon preview.
COMPILE_Q1_RHO_M = 3.2
COMPILE_GE2_RHO_M = 10.

#: Inputs that a refined table must share with its parent.
PARENT_PHYSICS_KEYS = ('model', 'template', 'q1_manifest', 'q1_charge_files', 'ge2_optics', 'phi_panel',
                       'spatial_gauss_order')

#: Keys of the optical contract that ``cone_point_evaluator`` takes by name.
EVALUATOR_OPTICS_KEYS = ('alpha', 'wavelength_nm', 'wavelength_weight_nm', 'phase_index', 'efficiency')

#: Relative tolerance of the match of the Q1 optics with the model. Both
#: arrays come from the same ``spectral_tables`` computation, so they agree
#: up to the float64 round-off of the stored values, 2e-16 per operation.
Q1_OPTICS_RTOL = 1e-12


def acceptance_power_polynomial(alpha: np.ndarray) -> np.ndarray:
    r"""Power coefficients :math:`a_0..a_3` of the angular acceptance.

    .. math::
        A(c) = \sum_\ell \frac{2\ell + 1}{4\pi}\,\alpha_\ell\, P_\ell(c)
             = a_0 + a_1 c + a_2 c^2 + a_3 c^3 .

    The ten moments are of degree three in the arrival direction, so the
    acceptance may have at most four Legendre coefficients.

    Examples
    --------
    :math:`A(c) = 1 + c/2`: :math:`\alpha_0 = 4\pi`, :math:`\alpha_1 = 4\pi/6`:

    >>> acceptance_power_polynomial(4 * np.pi * np.array([1.0, 0.5 / 3])).round(12).tolist()
    [1.0, 0.5, 0.0, 0.0]
    """
    if len(alpha) > ACCEPTANCE_DEGREE + 1:
        raise ValueError('the cubic moments support an acceptance of degree <= 3')
    polynomial = np.polynomial.legendre.leg2poly((2 * np.arange(len(alpha)) + 1) * alpha / (4 * np.pi))
    return np.pad(polynomial, (0, ACCEPTANCE_DEGREE + 1 - len(polynomial)))


def orientation_design(looks: np.ndarray, polynomial: np.ndarray) -> np.ndarray:
    r"""The matrix :math:`D_{ik}`: response of look :math:`i` to a unit moment :math:`k` (step 4).

    A look enters ``cubic_response`` through its meridian components
    :math:`n_\rho` = ``look[0]``, :math:`n_z` = ``look[2]`` and through
    :math:`n_\varphi^2` = ``look[1]**2``.

    Returns
    -------
    (len(looks), 10) array
        Invertible for the ten looks of ``orientation_basis_looks`` when
        the acceptance has a cubic term; the caller checks the rank.

    Examples
    --------
    An isotropic acceptance :math:`A = 1` responds to :math:`M_0` alone:

    >>> orientation_design(np.array([[0.0, 0.0, 1.0]]), np.array([1.0, 0.0, 0.0, 0.0])).tolist()
    [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]
    """
    unit = np.eye(MOMENT_COUNT)
    design = np.empty((len(looks), MOMENT_COUNT))
    for i, (n_rho, n_phi, n_z) in enumerate(looks):
        for k in range(MOMENT_COUNT):
            design[i, k] = cubic_response(unit[k], n_rho, n_z, n_phi**2, polynomial)
    return design


@dataclass(frozen=True)
class OrientationDesign:
    r"""The ten looks of the GE2 samples and the response :math:`D` of their charges to the moments.

    Attributes
    ----------
    polynomial : (4,) array
        Power coefficients :math:`a_0..a_3` of the acceptance.
    looks : (10, 3) array
        Looks :math:`\hat n_i` in the meridian frame
        :math:`(n_\rho, n_\varphi, n_z)`.
    design, inverse : (10, 10) arrays
        :math:`D` and :math:`D^{-1}`, :math:`M = D^{-1} q`.
    """
    polynomial: np.ndarray
    looks: np.ndarray
    design: np.ndarray
    inverse: np.ndarray


def ge2_orientation_design(alpha: np.ndarray) -> OrientationDesign:
    r"""Looks, :math:`D` and :math:`D^{-1}` of the ten GE2 samples for an acceptance (step 4).

    Parameters
    ----------
    alpha : (L,) array, L <= 4
        Legendre coefficients :math:`\alpha_\ell` of the acceptance.

    Returns
    -------
    OrientationDesign
        With :math:`D^{-1}`, or the pseudo-inverse :math:`D^+` for an
        acceptance of lower degree, whose response does not depend on the
        moments it cannot see.

    Raises
    ------
    ValueError
        If the ten looks reach a lower rank than all directions do.

    Examples
    --------
    An isotropic acceptance :math:`A = 1` sees the moment :math:`M_0` alone (rank 1):

    >>> design = ge2_orientation_design(np.array([4 * np.pi]))
    >>> np.allclose(design.design @ design.inverse @ design.design, design.design)
    True
    """
    polynomial = acceptance_power_polynomial(np.asarray(alpha))
    looks = orientation_basis_looks()
    design = orientation_design(looks, polynomial)
    rank = np.linalg.matrix_rank(design)
    if rank == MOMENT_COUNT:
        return OrientationDesign(polynomial=polynomial, looks=looks, design=design,
                                 inverse=np.linalg.inv(design))
    # An acceptance of degree below three does not see every moment: D has
    # rank r < 10 for every look. M = D^+ q then gives the response
    # D(n) M = D(n) M_true of every look n whenever the rows of D(n) lie in
    # the row space of D, that is when the ten looks reach the rank of all
    # directions; checked on a Fibonacci lattice (rank_check_looks).
    if rank != np.linalg.matrix_rank(orientation_design(rank_check_looks(), polynomial)):
        raise ValueError('raw moments require a nondegenerate cubic acceptance')
    return OrientationDesign(polynomial=polynomial, looks=looks, design=design,
                             inverse=np.linalg.pinv(design))


def rank_check_looks() -> np.ndarray:
    r"""Looks of a Fibonacci lattice on the sphere for the rank check of :func:`ge2_orientation_design`.

    A response of the cubic contraction is a polynomial of degree three in the
    look; such polynomials on the sphere span :math:`(3 + 1)^2 = 16`
    dimensions. The lattice has twice as many points, so that the check is
    not decided by one special set.

    Examples
    --------
    >>> rank_check_looks().shape
    (32, 3)
    """
    count = 2 * (ACCEPTANCE_DEGREE + 1) ** 2
    k = np.arange(count) + 0.5
    z = 1.0 - 2.0 * k / count
    phi = np.pi * (1.0 + 5.0 ** 0.5) * k
    rho = np.sqrt(1.0 - z * z)
    return np.column_stack([rho * np.cos(phi), rho * np.sin(phi), z])


class AverageRule(NamedTuple):
    """Gauss-Legendre rule of an average: nodes on [-1, 1] and weights summing to 1."""
    nodes: np.ndarray
    weights: np.ndarray


def cell_average_rule(order: int) -> AverageRule:
    r"""Gauss-Legendre nodes on :math:`[-1, 1]` and weights of an average (step 2).

    The weights are :math:`w_i/2` and sum to 1:
    :math:`\frac{1}{b - a}\int_a^b f\,dx \approx \sum_i \frac{w_i}{2}
    f\!\left(\frac{a + b}{2} + \frac{b - a}{2}\xi_i\right)`.

    Examples
    --------
    >>> nodes, weights = cell_average_rule(2)
    >>> nodes.round(6).tolist(), weights.tolist()
    ([-0.57735, 0.57735], [0.5, 0.5])
    """
    nodes, weights = np.polynomial.legendre.leggauss(order)
    return AverageRule(nodes, weights / 2)


def radial_nodes(rho_edges_m: np.ndarray, nodes: np.ndarray) -> np.ndarray:
    r"""Radii of the nodes of a rule in :math:`\rho^2` between two edges (step 2).

    .. math::
        \rho_i = \sqrt{\frac{\rho_0^2 + \rho_1^2}{2} + \frac{\rho_1^2 - \rho_0^2}{2}\,\xi_i} .

    Uniform weight in :math:`\rho^2` is uniform weight in the area of the
    ring.

    Examples
    --------
    The midpoint in :math:`\rho^2` of [1, 7] m is :math:`\sqrt{25} = 5` m:

    >>> radial_nodes(np.array([1.0, 7.0]), np.array([0.0])).tolist()
    [5.0]
    """
    low, high = rho_edges_m**2
    return np.sqrt((low + high) / 2 + (high - low) / 2 * nodes)


def cell_z_nodes(z_edges_m: np.ndarray, rule: AverageRule) -> np.ndarray:
    r"""Heights of the nodes of a rule in every :math:`z` cell, cell after cell (step 2).

    .. math::
        z_{c,i} = z_c + h_c\,\xi_i ,\qquad
        z_c = \frac{e_c + e_{c+1}}{2},\quad
        h_c = \frac{e_{c+1} - e_c}{2} ,

    with :math:`e_c` the edges of the cells in :math:`z`.

    Returns
    -------
    (cells * len(rule.nodes),) array
        Metres; the nodes of cell :math:`c` are the entries
        ``c * order .. (c + 1) * order - 1``.

    Examples
    --------
    One node at the centre of each of the cells [0, 2] and [2, 6] m:

    >>> cell_z_nodes(np.array([0.0, 2.0, 6.0]), cell_average_rule(1)).tolist()
    [1.0, 4.0]
    """
    z_centre_m = (z_edges_m[:-1] + z_edges_m[1:]) / 2
    z_half_width_m = np.diff(z_edges_m) / 2
    return (z_centre_m[:, None] + z_half_width_m[:, None] * rule.nodes).ravel()


class BandLight(NamedTuple):
    """Cherenkov light :math:`L_b` and cone cosine :math:`\\cos\\theta_b` of every band."""
    light: np.ndarray
    cosines: np.ndarray


def cherenkov_band_weights(beta: float, tables: dict) -> BandLight:
    r"""Light and cone cosine of every band at speed :math:`\beta` (step 5).

    A band :math:`b` is one wavelength node with the Frank-Tamm light per
    path :math:`\propto w_b\,\eta_b\,\lambda_b^{-2}\,(1 - 1/(\beta n_b)^2)`
    (quadrature weight :math:`w_b`, efficiency :math:`\eta_b`). The band
    sums :math:`S_{0,b} = w_b\eta_b/\lambda_b^2` and
    :math:`S_{2,b} = S_{0,b}/n_b^2` (``lighthit.prompt.spectral_tables``)
    split it, :math:`S_0 (1 - 1/(\beta n)^2) = S_0 - S_2/\beta^2`. The
    returned light of the band is :math:`L_b`:

    .. math::
        L_b = \max\!\left(0,\ S_{0,b} - \frac{S_{2,b}}{\beta^2}\right)
            = S_{0,b}\left(1 - \frac{1}{(\beta n_b)^2}\right),\qquad
        \cos\theta_b = \frac{1}{\beta n_b} .

    A band below the threshold, :math:`\beta n_b \le 1`, gives no light;
    its light is 0 and its cosine is set to 1. Above the threshold the
    difference is positive; the ``max`` only guards against a negative
    rounding residue at :math:`\beta n_b \approx 1`.

    Parameters
    ----------
    beta : float
        Speed in units of :math:`c`, :math:`0 < \beta \le 1`.
    tables : dict
        Band tables of ``lighthit.prompt.spectral_tables``: (B,) arrays
        ``phase_index`` (:math:`n_b`, 1), ``s0w`` and ``s2w``
        (:math:`S_{0,b}`, :math:`S_{2,b}`, the units of ``spectral_tables``).

    Returns
    -------
    light, cosines : (B,) arrays
        Named fields of :class:`BandLight`.

    Examples
    --------
    >>> tables = dict(phase_index=np.array([1.25, 1.0]), s0w=np.array([1.0, 1.0]), s2w=np.array([0.64, 0.64]))
    >>> light, cosines = cherenkov_band_weights(1.0, tables)
    >>> light.round(12).tolist(), cosines.tolist()
    ([0.36, 0.0], [0.8, 1.0])
    """
    active = beta * tables['phase_index'] > 1
    light = np.where(active, np.maximum(0., tables['s0w'] - tables['s2w'] / beta**2), 0.)
    cosines = np.where(active, 1 / (beta * tables['phase_index']), 1.)
    return BandLight(light, cosines)


def cell_seed(reference_seed: int, i_rho: int, i_beta: int, i_z: int) -> int:
    """Seed of the positive reference of one cell: its own reproducible stream.

    The first 32 bits of the SHA256 of ``"seed/i_rho/i_beta/i_z"``.

    Examples
    --------
    The same cell always gets the same seed; neighbouring cells differ:

    >>> cell_seed(41, 1, 2, 3) == cell_seed(41, 1, 2, 3)
    True
    >>> cell_seed(41, 0, 0, 0) != cell_seed(41, 0, 0, 1)
    True
    >>> 0 <= cell_seed(41, 0, 0, 0) < 2**32
    True
    """
    return int(hashlib.sha256(f'{reference_seed}/{i_rho}/{i_beta}/{i_z}'.encode()).hexdigest()[:8], 16)


def sha256_of_file(path) -> str:
    """SHA256 of the content of a file, as hexadecimal digits."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def reference_proposal_of(tables: dict) -> float:
    r"""Continuation probability of the positive reference: :math:`\max(1/2, \varpi_{max})`.

    The albedo is :math:`\varpi = \mu_s/\mu_t` (0 where :math:`\mu_t = 0`).
    The Neumann series of the reference converges only if every band
    absorbs, :math:`\varpi < 1`.

    Parameters
    ----------
    tables : dict
        Band tables of ``lighthit.prompt.spectral_tables``: (B,) arrays
        ``mus`` and ``mut``, :math:`\mu_s` and :math:`\mu_t`, 1/m.

    Examples
    --------
    >>> reference_proposal_of(dict(mus=np.array([0.5, 0.75]), mut=np.array([1.0, 1.0])))
    0.75
    >>> reference_proposal_of(dict(mus=np.array([0.0]), mut=np.array([0.0])))
    0.5
    """
    albedo = np.divide(tables['mus'], tables['mut'], out=np.zeros_like(tables['mus']), where=tables['mut'] > 0)
    if np.any(albedo >= 1):
        raise ValueError('the positive Neumann reference requires absorbing bands')
    return max(MIN_REFERENCE_PROPOSAL, float(albedo.max()))


def bank_optics(metadata: dict) -> dict:
    """Arguments of ``cone_point_evaluator`` from the optical contract; the effective area is 1 m^2.

    Examples
    --------
    >>> contract = dict(alpha=1, wavelength_nm=2, wavelength_weight_nm=3, phase_index=4, efficiency=5, other=6)
    >>> optics = bank_optics(contract)
    >>> sorted(optics), optics['effective_area_m2']
    (['alpha', 'effective_area_m2', 'efficiency', 'phase_index', 'wavelength_nm', 'wavelength_weight_nm'], 1.0)
    """
    optics = {key: metadata[key] for key in EVALUATOR_OPTICS_KEYS}
    optics['effective_area_m2'] = 1.
    return optics


@dataclass(frozen=True)
class PreviewRow:
    """One radial row of the table.

    Attributes
    ----------
    i_rho : int
        Index of the row.
    moments : (betas, 2, z cells, 10) array
        Cell-averaged moments of Q1 and GE2.
    sigma : (betas, 2, z cells) array
        Standard error of :math:`M_0` of GE2 in the cells of the positive
        reference, zero elsewhere.
    reference_cells : (cells, 3) integer array
        ``i_beta``, ``i_z`` and the number of samples of each cell replaced
        by the positive reference.
    """
    i_rho: int
    moments: np.ndarray
    sigma: np.ndarray
    reference_cells: np.ndarray


@dataclass
class RowDraft:
    """A row before the positivity check of step 5; ``moments``, ``sigma`` and ``references`` are changed in place.

    Attributes
    ----------
    moments : (betas, 2, z cells, 10) array
        Cell-averaged moments of Q1 and GE2.
    sigma : (betas, 2, z cells) array
        Standard error of :math:`M_0`, zero before the references.
    references : list of (i_beta, i_z, samples)
        Cells replaced by the positive reference so far.
    """
    moments: np.ndarray
    sigma: np.ndarray
    references: list


@dataclass(frozen=True)
class ConeFirstOptics:
    r"""Optics and quadrature of ``cone_first_moments``, by name.

    Attributes
    ----------
    radius_m : float
        Glass radius :math:`R`.
    g : float
        Mean cosine of the scattering, a length scale of the paths.
    phase_table : PhaseTable or None
        Arrays of a phase function other than Henyey-Greenstein.
    log_radii : (n,) array
        :math:`\ln(r / 1\,\mathrm{m})` of the radii of the first-entry tables.
    hit_charge, miss_charge : (B, I, J, 10) arrays
        The two branches of the Q1 charge tables of
        :class:`~lighthit.receiver_first_spectral.SpectralFirstEntry`: band,
        radial row, angular row and moment :math:`k`.
    mu_t, mu_s : (B,) arrays
        Attenuation and scattering coefficients of the bands, 1/m.
    group_speed : (B,) array
        Group speed of the bands, m/ns.
    s0, s2 : (B,) arrays
        Band sums :math:`S_0, S_2` of the Frank-Tamm light.
    phase_index : (B,) array
        Phase index :math:`n` of the bands.
    azimuth_nodes, azimuth_weights : arrays
        Gauss-Legendre rule of the azimuth.
    phi_panel : float
        Largest transformed azimuthal panel.
    """
    radius_m: float
    g: float
    log_radii: np.ndarray
    hit_charge: np.ndarray
    miss_charge: np.ndarray
    mu_t: np.ndarray
    mu_s: np.ndarray
    group_speed: np.ndarray
    s0: np.ndarray
    s2: np.ndarray
    phase_index: np.ndarray
    azimuth_nodes: np.ndarray
    azimuth_weights: np.ndarray
    phi_panel: float
    phase_table: PhaseTable | None = None

    def tail_arguments(self) -> tuple:
        """The first eight fields, in the order that ``first_tail`` reads its ``arguments`` tuple."""
        return (self.radius_m, self.g, self.log_radii, self.hit_charge, self.miss_charge, self.mu_t, self.mu_s,
                self.group_speed)


def cone_first_optics(spectral: SpectralFirstEntry, tables: dict, *, radius_m: float,
                      phi_panel: float) -> ConeFirstOptics:
    """Optics of ``cone_first_moments`` from the Q1 tables, the band tables and the azimuth panel (step 3)."""
    azimuth_nodes, azimuth_weights = np.polynomial.legendre.leggauss(AZIMUTH_GAUSS_ORDER)
    return ConeFirstOptics(
        radius_m=radius_m, g=spectral.g, log_radii=np.log(spectral.radii_m), hit_charge=spectral.hit_charge,
        miss_charge=spectral.miss_charge, mu_t=tables['mut'], mu_s=tables['mus'], group_speed=tables['speed'],
        s0=tables['s0w'], s2=tables['s2w'], phase_index=tables['phase_index'], azimuth_nodes=azimuth_nodes,
        azimuth_weights=azimuth_weights, phi_panel=phi_panel,
        phase_table=(spectral.phase_function or HenyeyGreenstein(spectral.g)).kernel().table)


@dataclass(frozen=True, eq=False)
class PreviewPhysics:
    r"""Everything the moments of a cell depend on, and the steps 2 to 5 that compute them.

    Attributes
    ----------
    template : PositiveFluenceAtlas
        The grid: edges in :math:`\rho` and :math:`z`, nodes in :math:`\beta`.
    tables : dict
        Band tables of ``lighthit.prompt.spectral_tables``.
    optics : ConeFirstOptics
        Arguments of ``cone_first_moments`` and ``first_tail``.
    bank : dict
        Stationary entry of the point-reference bank, :math:`\omega = 0`.
    bank_optics : dict
        Arguments of ``cone_point_evaluator``.
    orientation : OrientationDesign
        Looks of the GE2 samples, :math:`D`, :math:`D^{-1}`.
    positivity : array
        Map from the moments to the Bernstein coefficients of the
        certificate.
    cell_rule : AverageRule
        Rule of the cell average, in :math:`\rho^2` and in :math:`z`.
    z_m : array
        :math:`z` of the nodes of all cells, m.
    spatial_order : int
        Nodes of ``cell_rule``.
    reference_samples, reference_seed : int
        Samples per cell of the positive reference and its base seed.
    reference_proposal : float
        Continuation probability of the positive reference.
    radius_window_m : (2,) sequence
        Radial window of the bank, m; beyond its end GE2 is zero.
    """
    template: PositiveFluenceAtlas
    tables: dict
    optics: ConeFirstOptics
    bank: dict
    bank_optics: dict
    orientation: OrientationDesign
    positivity: np.ndarray
    cell_rule: AverageRule
    z_m: np.ndarray
    spatial_order: int
    reference_samples: int
    reference_seed: int
    reference_proposal: float
    radius_window_m: tuple

    @property
    def z_cells(self) -> int:
        """Number of cells in :math:`z`."""
        return len(self.template.z_edges_m) - 1

    @property
    def radial_window_end_m(self) -> float:
        """Radius beyond which the bank has no GE2 response."""
        return self.radius_window_m[1]

    def q1_moments(self, rho_m: float, z_m: np.ndarray, beta: float) -> np.ndarray:
        """Q1 moments, shape (len(z_m), 10), at the radius ``rho_m`` (step 3)."""
        optics = self.optics
        return cone_first_moments(
            float(rho_m), z_m, float(beta), R=optics.radius_m, g=optics.g, log_r=optics.log_radii,
            hit=optics.hit_charge, miss=optics.miss_charge, mu=optics.mu_t, ms=optics.mu_s,
            speed=optics.group_speed, s0=optics.s0, s2=optics.s2, phase=optics.phase_index,
            gx=optics.azimuth_nodes, gw=optics.azimuth_weights, panel_width=optics.phi_panel)

    def _ge2_evaluator(self, rho_m: float, beta: float):
        """Point response of the bank at ``rho_m`` for the ten looks, with the near field."""
        return cone_point_evaluator(self.bank, impact_m=float(rho_m), look=self.orientation.looks, beta=float(beta),
                                    backend='fused-looks', near_field=True, **self.bank_optics)

    def ge2_moments(self, rho_m: float, beta: float) -> np.ndarray:
        r"""GE2 moments, shape (len(z_m), 10), at the radius ``rho_m`` (step 4).

        The point response of the ten looks is :math:`q = D M` at every
        point (:math:`\omega = 0`), so :math:`M = D^{-1} q`.
        """
        # the evaluator returns (10 looks, points, frequencies); the only frequency is omega = 0, which is real
        q_by_look_and_point = self._ge2_evaluator(rho_m, beta)(self.z_m)[..., 0].real
        return (self.orientation.inverse @ q_by_look_and_point).T

    def compile_kernels(self) -> None:
        """Call the shared read-only kernels once before worker threads enter them."""
        self.q1_moments(COMPILE_Q1_RHO_M, np.array([0.]), 1.)
        self._ge2_evaluator(COMPILE_GE2_RHO_M, 1.)(np.array([0.]))

    def average_over_z(self, point_moments: np.ndarray) -> np.ndarray:
        """Average (points, 10) moments over the nodes of each cell in :math:`z`."""
        by_cell = point_moments.reshape(self.z_cells, self.spatial_order, MOMENT_COUNT)
        return np.einsum('zsm,s->zm', by_cell, self.cell_rule.weights)

    def integrate(self, i_rho: int) -> np.ndarray:
        """Cell averages of the Q1 and GE2 moments of one radial row, shape (betas, 2, z cells, 10) (steps 2 to 4)."""
        template = self.template
        result = np.zeros((len(template.beta_nodes), 2, self.z_cells, MOMENT_COUNT))
        # 2. radii of the nodes of the cell rule in rho^2
        rho_m = radial_nodes(template.rho_edges_m[i_rho:i_rho + 2], self.cell_rule.nodes)
        for i_beta, beta in enumerate(template.beta_nodes):
            for radial_m, radial_weight in zip(rho_m, self.cell_rule.weights):
                # 3. Q1 at this radius, averaged over z, added to the radial average
                q1 = self.q1_moments(radial_m, self.z_m, beta)
                result[i_beta, 0] += radial_weight * self.average_over_z(q1)
                # 4. GE2 from the orientation samples, inside the radial window of the bank only
                if radial_m < self.radial_window_end_m:
                    ge2 = self.ge2_moments(radial_m, beta)
                    result[i_beta, 1] += radial_weight * self.average_over_z(ge2)
        return result

    def certified(self, moments: np.ndarray) -> np.ndarray:
        """Which (beta, z) cells of the GE2 moments pass the positivity certificate, flattened."""
        flat = np.ascontiguousarray(moments[:, 1]).reshape(-1, MOMENT_COUNT)
        return certified_moments(flat, self.positivity)

    def failed_cells(self, moments: np.ndarray) -> np.ndarray:
        """Mask (betas, z cells) of the GE2 cells with a negative charge or no certificate (step 5)."""
        certified = self.certified(moments).reshape(len(self.template.beta_nodes), self.z_cells)
        return (moments[:, 1, :, 0] < 0) | ~certified

    def _positive_reference(self, i_rho: int, i_beta: int, i_z: int) -> MomentEstimate:
        """Positive Monte Carlo moments of one cell and their standard errors (step 5)."""
        template = self.template
        light = cherenkov_band_weights(float(template.beta_nodes[i_beta]), self.tables)
        return positive_multiple_cell(
            samples=self.reference_samples, seed=cell_seed(self.reference_seed, i_rho, i_beta, i_z),
            rho_bounds=template.rho_edges_m[i_rho:i_rho + 2], z_bounds=template.z_edges_m[i_z:i_z + 2],
            R=self.optics.radius_m, g=self.optics.g, mu=self.tables['mut'], ms=self.tables['mus'],
            source_weights=light.light, cones=light.cosines,
            evaluate=first_tail, arguments=self.optics.tail_arguments(),
            proposal=self.reference_proposal, radial_high=self.radial_window_end_m,
            table=self.optics.phase_table)

    def replace_cells(self, i_rho: int, draft: RowDraft, failed: np.ndarray) -> None:
        """Replace the ``failed`` GE2 cells of the draft by the positive reference (step 5)."""
        for i_beta, i_z in np.argwhere(failed):
            estimate = self._positive_reference(i_rho, i_beta, i_z)
            draft.moments[i_beta, 1, i_z] = estimate.mean
            draft.sigma[i_beta, 1, i_z] = estimate.standard_error[0]
            draft.references.append((int(i_beta), int(i_z), self.reference_samples))


@dataclass(frozen=True)
class PreviewFiles:
    """Where the rows and the table live, and the identity under which they may be reused.

    Attributes
    ----------
    identity : dict
        Digests of every input and implementation.
    fingerprint : str
        SHA256 of ``identity``.
    rows_dir, final_path : Path
        Row checkpoints and the joined table.
    parent : PositiveFluenceAtlas or None
        Table whose moments are reused (``--refine-from``).
    parent_rows_dir : Path or None
        Row checkpoints of the parent.
    """
    identity: dict
    fingerprint: str
    rows_dir: Path
    final_path: Path
    parent: PositiveFluenceAtlas | None
    parent_rows_dir: Path | None


@dataclass(frozen=True)
class PreviewBuild:
    """The physics of the preview and its files.

    Attributes
    ----------
    physics : PreviewPhysics
        Steps 2 to 5.
    files : PreviewFiles
        Checkpoints, identity and parent.
    kernel : lighthit.TransportKernel
        Kernel on the contract of the bank.
    """
    physics: PreviewPhysics
    files: PreviewFiles
    kernel: TransportKernel

    def _read_checkpoint(self, path: Path) -> PreviewRow:
        """Read a finished row, which must come from the same inputs."""
        i_rho = int(path.stem)
        with np.load(path, allow_pickle=False) as data:
            if str(data['fingerprint']) != self.files.fingerprint:
                raise ValueError('preview resume inputs differ')
            return PreviewRow(i_rho, data['moments'].copy(), data['sigma'].copy(), data['reference_cells'].copy())

    def _initial_row(self, i_rho: int) -> RowDraft:
        """Moments, sigma and replaced cells of a row before step 5: integrated, or taken from the parent."""
        parent = self.files.parent
        if parent is None:
            moments = self.physics.integrate(i_rho)
            return RowDraft(moments, np.zeros(moments.shape[:-1]), [])
        with np.load(self.files.parent_rows_dir / f'{i_rho:03d}.npz', allow_pickle=False) as data:
            references = data['reference_cells'].tolist()
        return RowDraft(parent.angular_moments[:, :, i_rho].copy(), parent.sigma[:, :, i_rho].copy(), references)

    def _replace_failed_cells(self, i_rho: int, draft: RowDraft) -> None:
        """Replace the failed GE2 cells by the positive reference, after saving the rejected moments (step 5)."""
        failed = self.physics.failed_cells(draft.moments)
        if not np.any(failed):
            return
        # keep the rejected deterministic moments for inspection
        savez(self.files.rows_dir / f'invalid-{i_rho:03d}.npz', moments=draft.moments,
              fingerprint=self.files.fingerprint)
        self.physics.replace_cells(i_rho, draft, failed)

    def _check_row(self, i_rho: int, moments: np.ndarray) -> None:
        """Raise unless the Q1 and GE2 charges :math:`M_0` are non-negative and every GE2 cell is certified."""
        if np.any(moments[:, 0, :, 0] < 0):
            raise ValueError(f'negative Q1 charge in row {i_rho}')
        if np.any(moments[:, 1, :, 0] < 0):
            raise ValueError(f'negative GE2 charge in row {i_rho} after the positive reference')
        if not self.physics.certified(moments).all():
            raise ValueError(f'positive reference failed the all-orientation certificate in row {i_rho}')

    def row(self, i_rho: int) -> PreviewRow:
        """Build, certify and checkpoint one radial row, or read its checkpoint (steps 2 to 5)."""
        path = self.files.rows_dir / f'{i_rho:03d}.npz'
        if path.exists():
            return self._read_checkpoint(path)
        # 2-4. cell averages of Q1 and GE2 (or the rows of the parent table)
        draft = self._initial_row(i_rho)
        if not np.isfinite(draft.moments).all():
            raise ValueError('nonfinite preview kernel')
        # 5. positive reference where the deterministic GE2 moments fail
        self._replace_failed_cells(i_rho, draft)
        self._check_row(i_rho, draft.moments)
        references = np.asarray(draft.references, dtype=np.int64).reshape(-1, 3)
        savez(path, moments=draft.moments, sigma=draft.sigma, reference_cells=references,
              fingerprint=self.files.fingerprint)
        return PreviewRow(i_rho, draft.moments, draft.sigma, references)

    def table_metadata(self, reference_count: int) -> dict:
        """The record stored with the joined table."""
        template = self.physics.template
        kernel = self.kernel
        files = self.files
        condition = float(np.linalg.cond(self.physics.orientation.design))
        return {
            # grid and units, from the template
            **phase_record(phase_from_options(template.metadata)),
            **{key: template.metadata[key] for key in ('tables', 'units', 'coefficient_contract')},
            'kind': 'first-entry angular preview with independent positive local references',
            'angular_moments': True,
            # angular kernel
            'angular_receiver_contract': kernel.receiver_contract(),
            'angular_kernel_keys': self.physics.bank['kernel_keys'],
            'preparation': files.identity,
            'preparation_fingerprint': files.fingerprint,
            'source_input': 'synthetic stationary cones; no event',
            'error_scope': ('quadrature and coarse source/interpolation errors require controls; '
                            'sigma covers positive-reference sampling only'),
            # read by the consumers of PositiveFluenceAtlas: no photon counts per order are stored,
            # and no cell is certified dark
            'count_per_order': 0,
            'inactivity_certified': False,
            'proposal_atlas_sha256': files.identity['template'],
            'model_fingerprint': template.metadata.get('model_fingerprint', ''),
            'angular_design_condition': condition if np.isfinite(condition) else None,
            'radial_window_m': self.physics.radius_window_m,
            'angular_source_degree': int(kernel.config.source_degree),
            'angular_scattering_degree': int(kernel.config.scattering_degree),
            # positive reference and certificate
            'positive_reference_cells': reference_count,
            'positive_reference_method':
                'unbounded collision-prefix Neumann series with analytic first-entry Q1 tail',
            'observer_positivity': 'Bernstein subdivision certificate over the complete propagation-look unit disk',
        }

    def join(self, moments: np.ndarray, sigma: np.ndarray, reference_count: int) -> None:
        """Write ``surface-preview.npz`` from the rows, in one rename (step 6)."""
        template = self.physics.template
        atlas = PositiveFluenceAtlas(
            rho_edges_m=template.rho_edges_m, z_edges_m=template.z_edges_m, beta_nodes=template.beta_nodes,
            density=moments[..., 0].copy(), sigma=sigma, metadata=self.table_metadata(reference_count),
            angular_moments=moments)
        publish(self.files.final_path, write=atlas.save, suffix='.npz')


def preparation_identity(args: argparse.Namespace, *, ge2_optics: str, reference_proposal: float) -> dict:
    """Digests of every file, setting and implementation the moments depend on.

    A checkpoint or a finished table is reused only under the same
    identity.
    """
    q1 = args.first_entry_tables / 'q1-bands'
    return dict(
        model=sha256_of_file(args.model), template=sha256_of_file(args.template),
        q1_manifest=sha256_of_file(q1 / 'manifest.json'),
        q1_charge_files={name: sha256_of_file(q1 / (name + '.npy')) for name in ('hit_charge', 'miss_charge')},
        ge2_optics=ge2_optics, phi_panel=args.phi_panel, spatial_gauss_order=args.spatial_order,
        implementation=sha256_of_file(Path(__file__)),
        cone_implementation=sha256_of_file(_surface_preview.__file__),
        moment_implementation=sha256_of_file(_receiver_acceptance_moments.__file__),
        lookup_implementation=sha256_of_file(_receiver_first_lookup.__file__),
        positive_reference_samples=args.positive_reference_samples,
        positive_reference_seed=args.reference_seed, positive_reference_proposal=reference_proposal,
        positive_reference_implementation=sha256_of_file(_surface_preview_mc.__file__),
        observer_certificate_implementation=sha256_of_file(_preview_positivity.__file__))


def check_q1_matches_model(kernel: TransportKernel, spectral: SpectralFirstEntry, tables: dict) -> None:
    """Raise unless the Q1 tables were built for the glass and the water of the model."""
    same_scattering = same_phase_function(kernel.medium.phase_function,
                                          spectral.phase_function or HenyeyGreenstein(spectral.g))
    if kernel.receiver_contract()['radius_m'] != spectral.radius_m or not same_scattering:
        raise ValueError('Q1 geometry differs from model')
    for key in ('mut', 'mus', 'speed', 's0w', 's2w'):
        if not np.allclose(tables[key], spectral.tables[key], rtol=Q1_OPTICS_RTOL, atol=0):
            raise ValueError('Q1 optics differ: ' + key)


def load_parent(args: argparse.Namespace, identity: dict) -> PositiveFluenceAtlas | None:
    """The table to refine (``--refine-from``), if any, after checking that its physics is the same.

    Adds the digest of the parent to ``identity``.
    """
    if args.refine_from is None:
        return None
    parent = PositiveFluenceAtlas.load(args.refine_from)
    for key in PARENT_PHYSICS_KEYS:
        if parent.metadata['preparation'][key] != identity[key]:
            raise ValueError('parent preview physics differs: ' + key)
    identity['parent_preview_sha256'] = sha256_of_file(args.refine_from)
    return parent


def load_inputs(args: argparse.Namespace) -> PreviewBuild:
    """Open the optics, the Q1 tables and the grid, and set up the quadrature (step 1)."""
    optics = load_optics(args.pack, args.cache, args.model, frequency_nodes=1)
    kernel, metadata = optics.kernel, optics.metadata
    template = PositiveFluenceAtlas.load(args.template)
    check_atlas_optics(template, kernel, selection_only=True)
    spectral = SpectralFirstEntry.load(args.first_entry_tables / 'q1-bands')
    tables = spectral_tables(kernel)
    check_q1_matches_model(kernel, spectral, tables)
    orientation = ge2_orientation_design(np.asarray(metadata['alpha']))
    cell_rule = cell_average_rule(args.spatial_order)
    reference_proposal = reference_proposal_of(tables)
    physics = PreviewPhysics(
        template=template, tables=tables,
        optics=cone_first_optics(spectral, tables, radius_m=kernel.receiver_contract()['radius_m'],
                                 phi_panel=args.phi_panel),
        bank=zero_frequency(optics.bundle), bank_optics=bank_optics(metadata), orientation=orientation,
        positivity=observer_bernstein_map(orientation.polynomial).moments, cell_rule=cell_rule,
        z_m=cell_z_nodes(template.z_edges_m, cell_rule), spatial_order=args.spatial_order,
        reference_samples=args.positive_reference_samples, reference_seed=args.reference_seed,
        reference_proposal=reference_proposal, radius_window_m=metadata['radius_window_m'])
    identity = preparation_identity(args, ge2_optics=metadata['optics_fingerprint'],
                                    reference_proposal=reference_proposal)
    parent = load_parent(args, identity)
    files = PreviewFiles(
        identity=identity, fingerprint=hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        rows_dir=args.output / 'rows', final_path=args.output / 'surface-preview.npz', parent=parent,
        parent_rows_dir=None if args.refine_from is None else args.refine_from.parent / 'rows')
    return PreviewBuild(physics=physics, files=files, kernel=kernel)


class CommandLine(NamedTuple):
    """The parsed arguments and their parser (for input errors found later)."""
    args: argparse.Namespace
    parser: argparse.ArgumentParser


def parse_arguments() -> CommandLine:
    """Read the command line; settings that are not positive are refused."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'pack', 'cache', 'first-entry-tables', 'template', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1, help='threads; one radial row each')
    parser.add_argument('--phi-panel', type=float, default=DEFAULT_PHI_PANEL,
                        help='largest transformed azimuthal panel of the Q1 integral')
    parser.add_argument('--spatial-order', type=int, default=DEFAULT_SPATIAL_ORDER,
                        help='Gauss-Legendre order of the cell average in rho^2 and in z')
    parser.add_argument('--positive-reference-samples', type=int, default=DEFAULT_REFERENCE_SAMPLES,
                        help='Monte Carlo samples of the positive reference in GE2 cells with a negative '
                             'charge or a failed positivity certificate')
    parser.add_argument('--reference-seed', type=int, default=DEFAULT_REFERENCE_SEED)
    parser.add_argument('--refine-from', type=Path,
                        help='reuse completed moments and refine their all-orientation certificate')
    parser.add_argument('--rows', type=int, nargs='+', help='prepare this subset as resumable checkpoints')
    args = parser.parse_args()
    if (args.workers < 1 or args.phi_panel <= 0 or args.spatial_order < 1
            or args.positive_reference_samples < 2):
        parser.error('positive workers and quadrature settings required')
    return CommandLine(args, parser)


def finished_table_exists(files: PreviewFiles) -> bool:
    """Whether the joined table is already there; it must come from the same inputs."""
    if not files.final_path.exists():
        return False
    with np.load(files.final_path, allow_pickle=False) as data:
        finished = json.loads(str(data['metadata']))
    if finished.get('preparation_fingerprint') != files.fingerprint:
        raise FileExistsError('completed preview has different inputs')
    return True


def selected_rows(requested: list | None, row_count: int, parser: argparse.ArgumentParser) -> list:
    """Sorted, distinct radial rows to prepare; all rows if none are requested."""
    selected = list(range(row_count)) if requested is None else sorted(set(requested))
    if any(i_rho < 0 or i_rho >= row_count for i_rho in selected):
        parser.error('row index outside template')
    return selected


@dataclass
class RowsResult:
    """Moments and sigma of the prepared rows, and the number of cells with a positive reference."""
    moments: np.ndarray
    sigma: np.ndarray
    reference_count: int = 0


def build_rows(build: PreviewBuild, selected: list, *, workers: int) -> RowsResult:
    """Prepare the selected rows, one per worker thread (steps 2 to 5), and report each."""
    template = build.physics.template
    row_count = len(template.rho_nodes)
    result = RowsResult(moments=np.empty_like(template.angular_moments), sigma=np.zeros_like(template.sigma))
    with ThreadPoolExecutor(max_workers=min(workers, len(selected))) as pool:
        futures = [pool.submit(build.row, i_rho) for i_rho in selected]
        for future in as_completed(futures):
            row = future.result()
            result.moments[:, :, row.i_rho] = row.moments
            result.sigma[:, :, row.i_rho] = row.sigma
            result.reference_count += len(row.reference_cells)
            report_line(json.dumps(dict(row=row.i_rho, rows=row_count,
                                        positive_reference_cells=len(row.reference_cells))))
    return result


def main() -> None:
    """Build the surface-preview table (steps 1 to 6 of the module docstring)."""
    args, parser = parse_arguments()
    # 1. optics, Q1 tables, grid, quadrature and the identity of the inputs
    build = load_inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    build.files.rows_dir.mkdir(exist_ok=True)
    if finished_table_exists(build.files):
        report_line(json.dumps(dict(complete=True, reused=True, fingerprint=build.files.fingerprint)))
        return
    build.physics.compile_kernels()
    selected = selected_rows(args.rows, len(build.physics.template.rho_nodes), parser)
    # 2-5. one radial row per task: integrate, certify, replace failed cells
    rows = build_rows(build, selected, workers=args.workers)
    if len(selected) != len(build.physics.template.rho_nodes):
        return
    # 6. join the rows
    build.join(rows.moments, rows.sigma, rows.reference_count)
    report_line(json.dumps(dict(complete=True, fingerprint=build.files.fingerprint)))


if __name__ == '__main__':
    main()
