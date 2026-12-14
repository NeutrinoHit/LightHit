#!/usr/bin/env python3
r"""First-entry arrival moments on the existing coarse muon preview grid.

This table contains deterministic finite-kernel moments for output charges,
with the same source groups and interpolation layout as the Monte Carlo
preview of ``build_positive_fluence.py``, which is retained separately as
an OM-selection proposal. No event enters preparation.

Why
---
Tabulate the angular charge response used after coarse receiver selection.
The muon route first selects the OMs a piece of track can light, and then
needs the charge each of them counts for its own look direction. For a
stationary Cherenkov cone of speed :math:`\beta` the light arriving at an OM
at cylindrical position :math:`(\rho, z)` is described by ten moments of its
arrival direction; the charge for any look is a contraction of these with
the cubic angular acceptance (``lighthit.muon.angular_preview``).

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
2. **Cell average** (:func:`cell_average_rule`, :func:`radial_nodes`). A
   cell is averaged over its area in the meridian half-plane,

   .. math::
       \langle f\rangle = \frac{1}{(\rho_1^2 - \rho_0^2)(z_1 - z_0)}
           \int_{z_0}^{z_1}\!\!\int_{\rho_0^2}^{\rho_1^2} f\; d(\rho^2)\, dz ,

   by Gauss-Legendre rules in :math:`\rho^2` and in :math:`z`.
3. **Q1.** Integrate Q1 with
   ``lighthit.muon._surface_preview.cone_first_moments``, which gives the
   ten moments at a point directly.
4. **GE2** (:func:`orientation_design`). Recover GE2 moments from
   orientation samples: the point response of the bank is evaluated for ten
   looks :math:`\hat n_i`; the response for a look is linear in the moments,
   :math:`q_i = \sum_k D_{ik} M_k`, with :math:`D_{ik}` the cubic response
   of a unit moment vector, so :math:`M = D^{-1} q`. Beyond the radial
   window of the bank the GE2 moments are left zero.
5. **Positivity** (:meth:`_PreviewBuild.row`). Check the cubic over the
   full unit disk of looks (``lighthit.muon._preview_positivity``). Where
   the cell needs a positive reference (negative total charge or a failed
   certificate), use ``positive_multiple_cell`` from
   ``lighthit.muon._surface_preview_mc``, a positive Monte Carlo estimate
   with the band light of :func:`cherenkov_band_weights`. Its standard
   error of the charge :math:`M_0` is stored in ``sigma``; elsewhere
   ``sigma`` is zero. The reference seed controls its sampling error.
6. **Join** (:meth:`_PreviewBuild.join`). Join the row checkpoints into
   ``surface-preview.npz``.

See the table builders README for reference-machine timings.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from _atomic import publish, report_line, savez
from build_track_ge2_atlas import load_optics
from lighthit import _receiver_acceptance_moments, _receiver_first_lookup
from lighthit.band_fold import zero_frequency
from lighthit.muon import _preview_positivity, _surface_preview, _surface_preview_mc
from lighthit.muon._preview_positivity import certified_moments, observer_bernstein_map
from lighthit.muon._surface_preview import cone_first_moments
from lighthit.muon._surface_preview_mc import first_tail, positive_multiple_cell
from lighthit.muon.angular_preview import cubic_response
from lighthit.muon.positive_fluence import PositiveFluenceAtlas
from lighthit.muon.track_ge2_primitive import cone_point_evaluator, orientation_basis_looks
from lighthit.prompt import spectral_tables
from lighthit.receiver_first_spectral import SpectralFirstEntry

#: Number of moments :math:`d_\rho^i d_z^j`, :math:`i + j \le 3`:
#: 1 + 2 + 3 + 4 = 10 (``lighthit.muon.angular_preview.MOMENT_COUNT``).
MOMENTS = 10

#: Highest degree of the acceptance a cubic contraction represents.
ACCEPTANCE_DEGREE = 3

#: Gauss-Legendre nodes per azimuthal panel of ``cone_first_moments``.
#: Origin open (README, "Open numerical choices").
AZIMUTH_GAUSS_ORDER = 4

#: Defaults of the command line: largest transformed azimuthal panel,
#: Gauss-Legendre order of the cell average, samples and seed of the
#: positive reference. Origins open (README, "Open numerical choices").
DEFAULT_PHI_PANEL = .5
DEFAULT_SPATIAL_ORDER = 4
DEFAULT_REFERENCE_SAMPLES = 32768
DEFAULT_REFERENCE_SEED = 41

#: Lowest continuation probability of the proposal of the positive
#: reference, the default ``proposal`` of ``positive_multiple_cell``. The
#: proposal is raised to the largest albedo when that is larger. Open.
MIN_REFERENCE_PROPOSAL = .5

#: Points at which the compiled kernels are called once before the worker
#: threads start; any point of the grid outside the glass serves.
COMPILE_Q1_RHO_M = 3.2
COMPILE_GE2_RHO_M = 10.

#: Inputs that a refined table must share with its parent.
PARENT_PHYSICS_KEYS = ('model', 'template', 'q1_manifest', 'q1_charge_files', 'ge2_optics', 'phi_panel',
                       'spatial_gauss_order')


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
    unit = np.eye(MOMENTS)
    return np.array([[cubic_response(unit[k], look[0], look[2], look[1]**2, polynomial)
                      for k in range(MOMENTS)] for look in looks])


def cell_average_rule(order: int) -> tuple:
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
    return nodes, weights / 2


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


def cherenkov_band_weights(beta: float, tables: dict) -> tuple:
    r"""Light and cone cosine of every band at speed :math:`\beta` (step 5).

    With the band sums :math:`S_0, S_2` of the Frank-Tamm light
    :math:`\propto 1 - 1/(\beta n)^2`:

    .. math::
        w_b = \max\!\left(0,\ S_{0,b} - \frac{S_{2,b}}{\beta^2}\right),\qquad
        \cos\theta_b = \frac{1}{\beta n_b} .

    A band below the threshold, :math:`\beta n_b \le 1`, gives no light;
    its weight is 0 and its cosine is set to 1.

    Returns
    -------
    weights, cosines : (B,) arrays

    Examples
    --------
    >>> tables = dict(phase_index=np.array([1.25, 1.0]), s0w=np.array([1.0, 1.0]), s2w=np.array([0.64, 0.64]))
    >>> weights, cosines = cherenkov_band_weights(1.0, tables)
    >>> weights.round(12).tolist(), cosines.tolist()
    ([0.36, 0.0], [0.8, 1.0])
    """
    active = beta * tables['phase_index'] > 1
    weights = np.where(active, np.maximum(0., tables['s0w'] - tables['s2w'] / beta**2), 0.)
    cosines = np.where(active, 1 / (beta * tables['phase_index']), 1.)
    return weights, cosines


def cell_seed(reference_seed: int, i_rho: int, i_beta: int, i_z: int) -> int:
    """Seed of the positive reference of one cell: its own reproducible stream.

    The first 32 bits of the SHA256 of ``"seed/i_rho/i_beta/i_z"``.

    Examples
    --------
    >>> cell_seed(41, 0, 0, 0) == int(hashlib.sha256(b'41/0/0/0').hexdigest()[:8], 16)
    True
    """
    return int(hashlib.sha256(f'{reference_seed}/{i_rho}/{i_beta}/{i_z}'.encode()).hexdigest()[:8], 16)


def sha256_of_file(path) -> str:
    """SHA256 of the content of a file, as hexadecimal digits."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
class _PreviewBuild:
    r"""Inputs and quadrature of a build.

    Attributes
    ----------
    args : argparse.Namespace
        Command line.
    kernel : lighthit.TransportKernel
        Kernel on the contract of the bank.
    bundle : dict
        Stationary entry of the bank, :math:`\omega = 0`.
    metadata : dict
        Optical contract of ``build_track_ge2_atlas.load_optics``.
    template : PositiveFluenceAtlas
        The grid: edges in :math:`\rho` and :math:`z`, nodes in :math:`\beta`.
    spectral : SpectralFirstEntry
        Q1 tables.
    tables : dict
        Band tables of ``lighthit.prompt.spectral_tables``.
    radius_m : float
        :math:`R`.
    looks : (10, 3) array
        Looks of the GE2 samples.
    design, inverse : (10, 10) arrays
        :math:`D` and :math:`D^{-1}`.
    positivity : array
        Map from the moments to the Bernstein coefficients of the
        certificate.
    cell_nodes, cell_weights : arrays
        Rule of the cell average.
    z_m : array
        :math:`z` of the nodes of all cells, m.
    q1_arguments : tuple
        Arguments of ``cone_first_moments`` after ``(rho, z, beta)``:
        :math:`R`, :math:`g`, log radii, the two charge tables,
        :math:`\mu_t`, :math:`\mu_s`, group speed, :math:`S_0`, :math:`S_2`,
        :math:`n`, azimuth nodes and weights, panel width.
    tail_arguments : tuple
        The first eight of them, for ``first_tail``.
    evaluator_optics : dict
        Arguments of ``cone_point_evaluator``; the point response is
        evaluated with an effective area of 1 m^2.
    reference_proposal : float
        Continuation probability of the positive reference.
    identity : dict
        Digests of every input and implementation.
    fingerprint : str
        SHA256 of ``identity``.
    parent : PositiveFluenceAtlas or None
        Table whose moments are reused (``--refine-from``).
    rows_dir, final_path : Path
        Row checkpoints and the joined table.
    """
    args: argparse.Namespace
    kernel: object
    bundle: dict
    metadata: dict
    template: PositiveFluenceAtlas
    spectral: SpectralFirstEntry
    tables: dict
    radius_m: float
    looks: np.ndarray
    design: np.ndarray
    inverse: np.ndarray
    positivity: np.ndarray
    cell_nodes: np.ndarray
    cell_weights: np.ndarray
    z_m: np.ndarray
    q1_arguments: tuple
    tail_arguments: tuple
    evaluator_optics: dict
    reference_proposal: float
    identity: dict
    fingerprint: str
    parent: PositiveFluenceAtlas | None
    rows_dir: Path
    final_path: Path

    @property
    def z_cells(self) -> int:
        """Number of cells in :math:`z`."""
        return len(self.template.z_edges_m) - 1

    def _ge2_evaluator(self, rho: float, beta: float):
        """Point response of the bank at ``rho`` for the ten looks, with the near field."""
        return cone_point_evaluator(self.bundle, impact_m=float(rho), look=self.looks, beta=float(beta),
                                    backend='fused-looks', near_field=True, **self.evaluator_optics)

    def compile_kernels(self) -> None:
        """Call the shared read-only kernels once before worker threads enter them."""
        cone_first_moments(COMPILE_Q1_RHO_M, np.array([0.]), 1., *self.q1_arguments)
        self._ge2_evaluator(COMPILE_GE2_RHO_M, 1.)(np.array([0.]))

    def _average_over_z(self, point_moments: np.ndarray) -> np.ndarray:
        """Average (points, 10) moments over the nodes of each cell in :math:`z`."""
        order = self.args.spatial_order
        return np.einsum('zsm,s->zm', point_moments.reshape(self.z_cells, order, MOMENTS), self.cell_weights)

    def _integrate(self, i_rho: int) -> np.ndarray:
        """Cell averages of the Q1 and GE2 moments of one radial row (steps 2 to 4)."""
        template = self.template
        result = np.zeros((len(template.beta_nodes), 2, self.z_cells, MOMENTS))
        rho = radial_nodes(template.rho_edges_m[i_rho:i_rho + 2], self.cell_nodes)
        radial_window_end_m = self.metadata['radius_window_m'][1]
        for i_beta, beta in enumerate(template.beta_nodes):
            for radial, radial_weight in zip(rho, self.cell_weights):
                first = cone_first_moments(float(radial), self.z_m, float(beta), *self.q1_arguments)
                result[i_beta, 0] += radial_weight * self._average_over_z(first)
                if radial < radial_window_end_m:
                    # q = D M at every point, omega = 0: M = D^-1 q
                    values = self._ge2_evaluator(radial, beta)(self.z_m)[..., 0].real
                    raw = (self.inverse @ values).T
                    result[i_beta, 1] += radial_weight * self._average_over_z(raw)
        return result

    def _certified(self, moments: np.ndarray) -> np.ndarray:
        """Which (beta, z) cells of the GE2 moments pass the positivity certificate."""
        flat = np.ascontiguousarray(moments[:, 1]).reshape(-1, MOMENTS)
        return certified_moments(flat, self.positivity)

    def _positive_reference(self, i_rho: int, i_beta: int, i_z: int) -> tuple:
        """Positive Monte Carlo moments of one cell and their standard errors (step 5)."""
        template = self.template
        tables = self.tables
        weights, cosines = cherenkov_band_weights(float(template.beta_nodes[i_beta]), tables)
        seed = cell_seed(self.args.reference_seed, i_rho, i_beta, i_z)
        return positive_multiple_cell(
            self.args.positive_reference_samples, seed, template.rho_edges_m[i_rho:i_rho + 2],
            template.z_edges_m[i_z:i_z + 2], self.radius_m, self.spectral.g, tables['mut'], tables['mus'],
            weights, cosines, first_tail, self.tail_arguments, proposal=self.reference_proposal,
            radial_high=self.metadata['radius_window_m'][1])

    def row(self, i_rho: int) -> PreviewRow:
        """Build, certify and checkpoint one radial row, or read its checkpoint (steps 2 to 5)."""
        path = self.rows_dir / f'{i_rho:03d}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as data:
                if str(data['fingerprint']) != self.fingerprint:
                    raise ValueError('preview resume inputs differ')
                return PreviewRow(i_rho, data['moments'].copy(), data['sigma'].copy(),
                                  data['reference_cells'].copy())
        if self.parent is None:
            result = self._integrate(i_rho)
            sigma = np.zeros(result.shape[:-1])
            references = []
        else:
            result = self.parent.angular_moments[:, :, i_rho].copy()
            sigma = self.parent.sigma[:, :, i_rho].copy()
            parent_row = self.args.refine_from.parent / 'rows' / f'{i_rho:03d}.npz'
            with np.load(parent_row, allow_pickle=False) as data:
                references = data['reference_cells'].tolist()
        if not np.isfinite(result).all():
            raise ValueError('nonfinite preview kernel')
        certified = self._certified(result).reshape(len(self.template.beta_nodes), self.z_cells)
        failed = (result[:, 1, :, 0] < 0) | ~certified
        if np.any(failed):
            # keep the rejected deterministic moments for inspection
            savez(self.rows_dir / f'invalid-{i_rho:03d}.npz', moments=result, fingerprint=self.fingerprint)
            for i_beta, i_z in np.argwhere(failed):
                mean, standard_error = self._positive_reference(i_rho, i_beta, i_z)
                result[i_beta, 1, i_z] = mean
                sigma[i_beta, 1, i_z] = standard_error[0]
                references.append((int(i_beta), int(i_z), self.args.positive_reference_samples))
        if np.any(result[..., 0] < 0):
            raise ValueError('positive reference failed')
        if not self._certified(result).all():
            raise ValueError('positive reference failed the all-orientation certificate')
        references = np.asarray(references, dtype=np.int64).reshape(-1, 3)
        savez(path, moments=result, sigma=sigma, reference_cells=references, fingerprint=self.fingerprint)
        return PreviewRow(i_rho, result, sigma, references)

    def table_metadata(self, reference_count: int) -> dict:
        """The record stored with the joined table."""
        template = self.template
        kernel = self.kernel
        meta = dict(
            {key: template.metadata[key] for key in ('g', 'tables', 'units', 'coefficient_contract')},
            kind='first-entry angular preview with independent positive local references',
            angular_moments=True, angular_receiver_contract=kernel.receiver_contract(),
            angular_kernel_keys=self.bundle['kernel_keys'], preparation=self.identity,
            preparation_fingerprint=self.fingerprint, source_input='synthetic stationary cones; no event',
            error_scope='quadrature and coarse source/interpolation errors require controls; sigma covers positive-reference sampling only',
            count_per_order=0, inactivity_certified=False, proposal_atlas_sha256=self.identity['template'],
            angular_design_condition=float(np.linalg.cond(self.design)),
            radial_window_m=self.metadata['radius_window_m'])
        meta.update(angular_source_degree=int(kernel.config.source_degree),
                    angular_scattering_degree=int(kernel.config.scattering_degree))
        meta.update(positive_reference_cells=reference_count,
                    positive_reference_method='unbounded collision-prefix Neumann series with analytic first-entry Q1 tail')
        meta['observer_positivity'] = 'Bernstein subdivision certificate over the complete propagation-look unit disk'
        return meta

    def join(self, moments: np.ndarray, uncertainty: np.ndarray, reference_count: int) -> None:
        """Write ``surface-preview.npz`` from the rows, in one rename (step 6)."""
        template = self.template
        atlas = PositiveFluenceAtlas(
            template.rho_edges_m, template.z_edges_m, template.beta_nodes, moments[..., 0].copy(), uncertainty,
            self.table_metadata(reference_count), moments)
        publish(self.final_path, write=atlas.save, suffix='.npz')


def preparation_identity(args: argparse.Namespace, *, ge2_optics: str, reference_proposal: float) -> dict:
    """Digests of every file, setting and implementation the moments depend on.

    A checkpoint or a finished table is reused only under the same
    identity.
    """
    q1 = args.first_entry_tables / 'q1-bands'
    identity = dict(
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
        positive_reference_implementation=sha256_of_file(_surface_preview_mc.__file__))
    identity['observer_certificate_implementation'] = sha256_of_file(_preview_positivity.__file__)
    return identity


def load_inputs(args: argparse.Namespace) -> _PreviewBuild:
    """Open the optics, the Q1 tables and the grid, and set up the quadrature (step 1)."""
    optics = load_optics(args.pack, args.cache, args.model, frequency_nodes=1)
    kernel, metadata = optics.kernel, optics.metadata
    bundle = zero_frequency(optics.bundle)
    template = PositiveFluenceAtlas.load(args.template)
    spectral = SpectralFirstEntry.load(args.first_entry_tables / 'q1-bands')
    radius_m = kernel.receiver_contract()['radius_m']
    tables = spectral_tables(kernel)
    if radius_m != spectral.radius_m or kernel.medium.g != spectral.g:
        raise ValueError('Q1 geometry differs from model')
    for key in ('mut', 'mus', 'speed', 's0w', 's2w'):
        if not np.allclose(tables[key], spectral.tables[key], rtol=1e-12, atol=0):
            raise ValueError('Q1 optics differ: ' + key)
    polynomial = acceptance_power_polynomial(np.asarray(metadata['alpha']))
    looks = orientation_basis_looks()
    design = orientation_design(looks, polynomial)
    if np.linalg.matrix_rank(design) != MOMENTS:
        raise ValueError('raw moments require a nondegenerate cubic acceptance')
    azimuth_nodes, azimuth_weights = np.polynomial.legendre.leggauss(AZIMUTH_GAUSS_ORDER)
    cell_nodes, cell_weights = cell_average_rule(args.spatial_order)
    z_centre_m = (template.z_edges_m[:-1] + template.z_edges_m[1:]) / 2
    z_half_width_m = np.diff(template.z_edges_m) / 2
    evaluator_optics = {key: metadata[key] for key in ('alpha', 'wavelength_nm', 'wavelength_weight_nm',
                                                       'phase_index', 'efficiency')}
    evaluator_optics['effective_area_m2'] = 1.
    tail_arguments = (radius_m, spectral.g, np.log(spectral.radii_m), spectral.hit_charge, spectral.miss_charge,
                      tables['mut'], tables['mus'], tables['speed'])
    q1_arguments = tail_arguments + (tables['s0w'], tables['s2w'], tables['phase_index'], azimuth_nodes,
                                     azimuth_weights, args.phi_panel)
    albedo = np.divide(tables['mus'], tables['mut'], out=np.zeros_like(tables['mus']), where=tables['mut'] > 0)
    if np.any(albedo >= 1):
        raise ValueError('the positive Neumann reference requires absorbing bands')
    reference_proposal = max(MIN_REFERENCE_PROPOSAL, float(albedo.max()))
    identity = preparation_identity(args, ge2_optics=metadata['optics_fingerprint'],
                                    reference_proposal=reference_proposal)
    parent = None
    if args.refine_from is not None:
        parent = PositiveFluenceAtlas.load(args.refine_from)
        for key in PARENT_PHYSICS_KEYS:
            if parent.metadata['preparation'][key] != identity[key]:
                raise ValueError('parent preview physics differs: ' + key)
        identity['parent_preview_sha256'] = sha256_of_file(args.refine_from)
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return _PreviewBuild(
        args=args, kernel=kernel, bundle=bundle, metadata=metadata, template=template, spectral=spectral,
        tables=tables, radius_m=radius_m, looks=looks, design=design, inverse=np.linalg.inv(design),
        positivity=observer_bernstein_map(polynomial).moments, cell_nodes=cell_nodes, cell_weights=cell_weights,
        z_m=(z_centre_m[:, None] + z_half_width_m[:, None] * cell_nodes).ravel(), q1_arguments=q1_arguments,
        tail_arguments=tail_arguments, evaluator_optics=evaluator_optics, reference_proposal=reference_proposal,
        identity=identity, fingerprint=fingerprint, parent=parent, rows_dir=args.output / 'rows',
        final_path=args.output / 'surface-preview.npz')


def parse_arguments() -> tuple:
    """Read the command line; returns the arguments and the parser (for later input errors)."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('model', 'pack', 'cache', 'first-entry-tables', 'template', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--workers', type=int, default=1, help='threads; one radial row each')
    parser.add_argument('--phi-panel', type=float, default=DEFAULT_PHI_PANEL,
                        help='largest transformed azimuthal panel of the Q1 integral')
    parser.add_argument('--spatial-order', type=int, default=DEFAULT_SPATIAL_ORDER,
                        help='Gauss-Legendre order of the cell average in rho^2 and in z')
    parser.add_argument('--positive-reference-samples', type=int, default=DEFAULT_REFERENCE_SAMPLES,
                        help='independent positive Neumann samples for nonphysical spectral cells')
    parser.add_argument('--reference-seed', type=int, default=DEFAULT_REFERENCE_SEED)
    parser.add_argument('--refine-from', type=Path,
                        help='reuse completed moments and refine their all-orientation certificate')
    parser.add_argument('--rows', type=int, nargs='+', help='prepare this subset as resumable checkpoints')
    args = parser.parse_args()
    if (args.workers < 1 or args.phi_panel <= 0 or args.spatial_order < 1
            or args.positive_reference_samples < 2):
        parser.error('positive workers and quadrature settings required')
    return args, parser


def main() -> None:
    """Build the surface-preview table (steps 1 to 6 of the module docstring)."""
    args, parser = parse_arguments()
    # 1. optics, Q1 tables, grid, quadrature and the identity of the inputs
    build = load_inputs(args)
    args.output.mkdir(parents=True, exist_ok=True)
    build.rows_dir.mkdir(exist_ok=True)
    if build.final_path.exists():
        with np.load(build.final_path, allow_pickle=False) as data:
            finished = json.loads(str(data['metadata']))
        if finished.get('preparation_fingerprint') != build.fingerprint:
            raise FileExistsError('completed preview has different inputs')
        report_line(json.dumps(dict(complete=True, reused=True, fingerprint=build.fingerprint)))
        return
    build.compile_kernels()
    template = build.template
    row_count = len(template.rho_nodes)
    selected = list(range(row_count)) if args.rows is None else sorted(set(args.rows))
    if any(i_rho < 0 or i_rho >= row_count for i_rho in selected):
        parser.error('row index outside template')
    # 2-5. one radial row per task: integrate, certify, replace failed cells
    moments = np.empty_like(template.angular_moments)
    uncertainty = np.zeros_like(template.sigma)
    reference_count = 0
    with ThreadPoolExecutor(max_workers=min(args.workers, len(selected))) as pool:
        futures = [pool.submit(build.row, i_rho) for i_rho in selected]
        for future in as_completed(futures):
            row = future.result()
            moments[:, :, row.i_rho] = row.moments
            uncertainty[:, :, row.i_rho] = row.sigma
            reference_count += len(row.reference_cells)
            report_line(json.dumps(dict(row=row.i_rho, rows=row_count,
                                        positive_reference_cells=len(row.reference_cells))))
    if len(set(selected)) != row_count:
        return
    # 6. join the rows
    build.join(moments, uncertainty, reference_count)
    report_line(json.dumps(dict(complete=True, fingerprint=build.fingerprint)))


if __name__ == '__main__':
    main()
