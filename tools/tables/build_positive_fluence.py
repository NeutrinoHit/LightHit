#!/usr/bin/env python3
r"""Build spectral cone fluence and arrival-direction moments; preserve RTE caches.

Why
---
Estimate the coarse spatial fluence used to propose muon receivers: before the
full solve of a muon event the route has to know which optical modules can see
light at all (``docs/muon-preview.md``). This script samples the scattered
fluence around a point Cherenkov emitter once per water and OM spectrum and
saves it as the atlas ``preview-proposal.npz``. It reads the model and writes
one new file; the RTE caches of the bundle are not touched.

Notation
--------
===========================  ==========================  =====================
symbol                       code                        unit
===========================  ==========================  =====================
:math:`\rho,\ z`             ``rho_edges_m``,            m
                             ``z_edges_m``: cylindrical
                             source coordinates
:math:`V_{ab}`               ``volumes_m3``: cell volume  m\ :sup:`3`
                             :math:`\pi(\rho_{a+1}^2 -
                             \rho_a^2)(z_{b+1} - z_b)`
:math:`\beta`                ``beta``, ``beta_nodes``    1
:math:`n_\lambda`            ``n_phase``                 1
                             (``tables['phase_index']``)
:math:`\cos\theta_c`         ``cos_theta_c``             1
:math:`\mu_t,\mu_s,\mu_a`    ``mu_t_per_m``,             1/m
                             ``mu_s_per_m``,
                             ``mu_a_per_m``
:math:`p`                    ``albedo``,                 1
                             :math:`\mu_s/\mu_t`
:math:`n`                    ``scatterings``             1
:math:`w`                    ``weights``                 m
:math:`s_\lambda`            ``tables['s0w']``:          1/nm
                             quadrature weight times OM
                             efficiency over
                             :math:`\lambda^2`
:math:`\ell_\lambda`         ``light``                   1/nm
:math:`N`                    ``count``: photons per      1
                             order
:math:`D`                    ``density``                 m\ :sup:`-2` nm\ :sup:`-1`
===========================  ==========================  =====================

Method
------
The physics of every step is in :mod:`lighthit.muon.positive_fluence`; this
script chooses the grid, loops over orders, wavelengths and speeds, and saves
the result.

1. **Inputs**: read a serialized model or an existing proposal template. They
   give the optical tables of the wavelength nodes, the asymmetry :math:`g`
   and the grid :math:`(\rho, z, \beta)`.
2. **Resume**: a complete output with the same inputs is reused.
3. **Paths**: draw :math:`N` paths with
   ``lighthit.muon.positive_fluence.photon_endpoints``, once for order 1 and
   once for order :math:`\ge 2` (written ``order = 2`` in the code). Lengths
   are in mean free paths :math:`1/\mu_t`, so one set of paths serves every
   wavelength.
4. **Weights**: reweight each band by its scattering albedo
   (``path_weights``), :math:`w = p^n/(\mu_t P(n))`.
5. **Cone**: for each speed, the Cherenkov cosine

   .. math::
       \cos\theta_c = \frac{1}{\beta\, n_\lambda} ;

   a node with :math:`\beta n_\lambda \le 1` is below threshold, has no cone
   and is skipped. The light of the node per unit source coefficient
   :math:`C_0` is the Frank-Tamm factor

   .. math::
       \ell_\lambda = s_\lambda \sin^2\theta_c = s_\lambda\,(1 - \cos^2\theta_c) .

6. **Cells**: bin the cone-rotated endpoints using
   ``lighthit.muon.angular_preview.angular_histogram`` (or
   ``endpoint_histogram`` for the scalar atlas). Normalize by the sample count
   and cell volume (``cell_fluence``) and sum over wavelengths:

   .. math::
       D_{ab} = \sum_\lambda \ell_\lambda\,\frac{\sum_{i\in ab} w_i}{N\,V_{ab}} .

   The ten angular moments are normalised in the same way.
7. **Checks**: report weighted path mass against its analytic integral, the
   fraction in the map and the sampling uncertainty. The mean weight
   estimates the volume integral of the fluence. A photon survives :math:`n`
   scatterings with :math:`p^n` and each collision contributes
   :math:`1/\mu_t`, so with :math:`\mu_t(1 - p) = \mu_a`

   .. math::
       \langle w\rangle_1 = \frac{p}{\mu_t}, \qquad
       \langle w\rangle_{\ge 2} = \sum_{n\ge 2}\frac{p^n}{\mu_t}
           = \frac{p^2}{\mu_t(1 - p)} = \frac{p^2}{\mu_a} .

8. **Save** ``preview-proposal.npz`` in one rename, and its metadata as JSON.

Changing the seed changes the finite-sample histograms and their estimated
uncertainties.

Notes
-----
One Numba thread is required: the histograms are then summed in one fixed
order and a repeated build gives the same bytes.

See the table builders README for reference-machine timings.
"""
import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time

import numba
import numpy as np

from _atomic import publish, report_line
from lighthit.muon.angular_preview import angular_histogram
from lighthit.muon.positive_fluence import (
    MOMENT_COUNT, PositiveFluenceAtlas, cell_fluence, cell_volumes_m3, endpoint_histogram, path_weights,
    photon_endpoints)

#: The two orders of scattering of the atlas: exactly one, and two and more.
ORDERS = (1, 2)

#: Speed nodes of the default grid, denser towards the Cherenkov threshold
#: :math:`\beta = 1/n_\lambda` of water and ending at 1. The spacing is a choice of the
#: build; its justification is open (README, "Open numerical choices").
DEFAULT_BETA_NODES = (.735, .745, .76, .8, .9, .97, 1.)

#: Inner positive edge of the geometric :math:`\rho` grid, m. A choice of the
#: build; its justification is open (README, "Open numerical choices").
RHO_FIRST_EDGE_M = .1

#: Ratio :math:`q` of the proposal of the number of scatterings,
#: :math:`P(n) = q^{n-2}(1 - q)`: the default of
#: ``lighthit.muon.positive_fluence.photon_endpoints``, recorded in the
#: metadata of the atlas.
PROPOSAL_P = .5

#: Smallest inputs accepted from the command line: fewer samples, cells or a
#: shorter map are not a usable atlas. Guards against typing errors only.
MIN_COUNT = 100
MIN_BINS = 8
MIN_EXTENT_M = 10

#: Monomials of the stored arrival-direction moments, in the order of
#: ``lighthit.muon.angular_preview`` (``MOMENT_COUNT`` of them).
ANGULAR_MONOMIALS = '1 x z xx xz zz xxx xxz xzz zzz'


@dataclass(frozen=True)
class Optics:
    """Optical inputs of the atlas.

    Attributes
    ----------
    tables : dict of (L,) arrays
        Wavelength nodes: ``wavelength_nm``, ``mut``, ``mus``, ``mua`` (1/m),
        ``phase_index``, ``s0w`` (1/nm)
        (``lighthit.prompt.spectral_tables``).
    g : float
        Henyey-Greenstein asymmetry of the water.
    fingerprint : str
        Fingerprint of the model the tables come from.
    """
    tables: dict
    g: float
    fingerprint: str


@dataclass(frozen=True)
class Grid:
    r"""Cells and speed nodes of the atlas.

    Attributes
    ----------
    rho_edges_m : (A + 1,) array
        Edges of the distance from the source axis, m.
    z_edges_m : (B + 1,) array
        Edges of the position along the axis, m.
    beta_nodes : (K,) array
        Speeds :math:`\beta`.
    """
    rho_edges_m: np.ndarray
    z_edges_m: np.ndarray
    beta_nodes: np.ndarray


@dataclass
class Accumulated:
    r"""Sums over wavelengths of the atlas, filled order by order.

    Attributes
    ----------
    density : (K, 2, A, B) array
        :math:`D`, by speed node and order, m\ :sup:`-2` nm\ :sup:`-1`.
    sigma : (K, 2, A, B) array
        Sum over wavelengths of the sampling standard deviations.
    angular : (K, 2, A, B, 10) array or None
        Arrival-direction moments, normalised as ``density``; None for the
        scalar atlas.
    checks : list of dict
        One record per (order, wavelength, speed): path mass and map
        fraction (step 7).
    """
    density: np.ndarray
    sigma: np.ndarray
    angular: np.ndarray | None
    checks: list


def default_grid(extent_m: float, rho_bins: int, z_bins: int) -> Grid:
    r"""The grid of a build from a model (step 1).

    :math:`\rho` edges: 0, then ``rho_bins`` geometric edges from
    ``RHO_FIRST_EDGE_M`` to the extent. :math:`z` edges: uniform in
    :math:`\operatorname{arcsinh} z`, that is

    .. math::
        z_b = \sinh u_b, \qquad u_b \text{ uniform on }
        [-\operatorname{arcsinh} Z,\ \operatorname{arcsinh} Z],

    fine near the source (:math:`z \approx u` for :math:`|u| \ll 1`) and
    geometric far from it (:math:`z \approx \pm e^{|u|}/2`).

    Parameters
    ----------
    extent_m : float
        :math:`Z`, the largest :math:`\rho` and :math:`|z|`, m.
    rho_bins : int
        Number of geometric :math:`\rho` edges; there are as many cells.
    z_bins : int
        Number of :math:`z` cells.

    Returns
    -------
    Grid

    Examples
    --------
    >>> grid = default_grid(extent_m=100.0, rho_bins=8, z_bins=8)
    >>> grid.rho_edges_m[[0, 1, -1]].round(9).tolist()
    [0.0, 0.1, 100.0]
    >>> grid.z_edges_m[[0, 4, -1]].round(9).tolist()
    [-100.0, 0.0, 100.0]
    """
    rho_edges_m = np.r_[0., np.geomspace(RHO_FIRST_EDGE_M, extent_m, rho_bins)]
    u_max = np.arcsinh(extent_m)
    z_edges_m = np.sinh(np.linspace(-u_max, u_max, z_bins + 1))
    return Grid(rho_edges_m=rho_edges_m, z_edges_m=z_edges_m, beta_nodes=np.array(DEFAULT_BETA_NODES))


def inputs_from_template(path: Path) -> tuple[Optics, Grid]:
    """Optics and grid of an existing atlas (step 1)."""
    template = PositiveFluenceAtlas.load(path)
    optics = Optics(
        tables={key: np.asarray(value) for key, value in template.metadata['tables'].items()},
        g=float(template.metadata['g']),
        fingerprint=template.metadata['model_fingerprint'],
    )
    grid = Grid(rho_edges_m=template.rho_edges_m, z_edges_m=template.z_edges_m,
                beta_nodes=template.beta_nodes)
    return optics, grid


def model_from_ntsim():
    """The Baikal-GVD model of an installed ntsim, used when no model file is given.

    Only the water and the OM spectrum of the model enter the atlas; the
    telescope is needed to build the model, and the clusters named here do
    not change the optical tables.
    """
    import ntsim
    from ntsim.LightTransport import bgvd_model_from_ntsim
    return bgvd_model_from_ntsim(ntsim.bgvd.Telescope(n_clusters=(1, 2, 3, 4, 5)), ntsim.bgvd.Water())


def inputs_from_model(args: argparse.Namespace) -> tuple[Optics, Grid]:
    """Optics of a serialized model and the default grid (step 1)."""
    import lighthit as lh
    from lighthit.prompt import spectral_tables
    model = lh.load_model(args.model) if args.model is not None else model_from_ntsim()
    optics = Optics(tables=spectral_tables(model.kernel(lh.KernelConfig())),
                    g=float(model.medium.g), fingerprint=model.fingerprint)
    return optics, default_grid(extent_m=args.extent_m, rho_bins=args.rho_bins, z_bins=args.z_bins)


def inputs_match(old: PositiveFluenceAtlas, *, args: argparse.Namespace, optics: Optics, grid: Grid) -> bool:
    """Whether a complete atlas was built from the inputs of this run (step 2).

    Compared: the sample count, the seed, the model fingerprint, :math:`g`,
    the presence of angular moments, the three axes and every optical table.
    """
    same_sampling = (old.metadata['count_per_order'] == args.count
                     and old.metadata['seed'] == args.seed)
    same_model = (old.metadata['model_fingerprint'] == optics.fingerprint
                  and old.metadata['g'] == optics.g)
    same_kind = (old.angular_moments is not None) == (not args.scalar_only)
    same_axes = (np.array_equal(old.rho_edges_m, grid.rho_edges_m)
                 and np.array_equal(old.z_edges_m, grid.z_edges_m)
                 and np.array_equal(old.beta_nodes, grid.beta_nodes))
    same_tables = all(np.array_equal(np.asarray(old.metadata['tables'][key]), value)
                      for key, value in optics.tables.items())
    return same_sampling and same_model and same_kind and same_axes and same_tables


def cherenkov_cosine(beta: float, n_phase: float) -> float:
    r"""Cosine of the Cherenkov angle, :math:`\cos\theta_c = 1/(\beta n)` (step 5).

    At :math:`\beta n \le 1` the value is :math:`\ge 1`: the particle is
    below threshold and emits no cone.

    Examples
    --------
    >>> cherenkov_cosine(beta=1.0, n_phase=1.25)
    0.8
    >>> cherenkov_cosine(beta=0.5, n_phase=1.25) >= 1
    True
    """
    return 1 / (beta * n_phase)


def analytic_path_mass(order: int, *, albedo: float, mu_t_per_m: float, mu_a_per_m: float) -> float:
    r"""Volume integral of the fluence of one order per emitted photon, m (step 7).

    .. math::
        \langle w\rangle_1 = \frac{p}{\mu_t}, \qquad
        \langle w\rangle_{\ge 2} = \sum_{n\ge 2}\frac{p^n}{\mu_t} = \frac{p^2}{\mu_a} ,

    with :math:`\mu_t(1 - p) = \mu_a`.

    Parameters
    ----------
    order : int
        1 for one scattering, 2 for two and more.
    albedo : float
        :math:`p = \mu_s/\mu_t`.
    mu_t_per_m, mu_a_per_m : float
        Extinction and absorption, 1/m.

    Examples
    --------
    With :math:`\mu_s = \mu_a = 0.1` per m: :math:`p = 1/2`,
    :math:`\mu_t = 0.2` per m, so 2.5 m and 2.5 m:

    >>> analytic_path_mass(1, albedo=0.5, mu_t_per_m=0.2, mu_a_per_m=0.1)
    2.5
    >>> analytic_path_mass(2, albedo=0.5, mu_t_per_m=0.2, mu_a_per_m=0.1)
    2.5
    """
    if order == 1:
        return albedo / mu_t_per_m
    return albedo * albedo / mu_a_per_m


def accumulate_order(result: Accumulated, *, order: int, i_order: int, count: int, seed: int,
                     optics: Optics, grid: Grid, volumes_m3: np.ndarray, began: float) -> None:
    """Add one order of scattering to the sums of the atlas (steps 3 to 7).

    Parameters
    ----------
    result : Accumulated
        Sums updated in place.
    order, i_order : int
        Order (1 or 2 for two and more) and its index on the order axis.
    count : int
        Photons per order.
    seed : int
        Seed of the build. Order ``i_order`` uses ``seed + i_order``, so the
        two orders are sampled from different streams.
    optics, grid : Optics, Grid
        Inputs of the atlas.
    volumes_m3 : (A, B) array
        Cell volumes.
    began : float
        ``perf_counter`` at the start of sampling, for the progress line.
    """
    tables = optics.tables
    rho_edges_m, z_edges_m = grid.rho_edges_m, grid.z_edges_m
    # 3. paths, in mean free paths: the same for every wavelength
    xyz, scatterings, directions = photon_endpoints(count=count, order=order, seed=seed + i_order, g=optics.g)
    for i_wavelength in range(len(tables['wavelength_nm'])):
        mu_t_per_m = tables['mut'][i_wavelength]
        albedo = tables['mus'][i_wavelength] / mu_t_per_m
        # 4. weights of this band
        weights = path_weights(scatterings, order=order, albedo=albedo, extinction_per_m=mu_t_per_m)
        mass_exact = analytic_path_mass(order, albedo=albedo, mu_t_per_m=mu_t_per_m,
                                        mu_a_per_m=tables['mua'][i_wavelength])
        for i_beta, beta in enumerate(grid.beta_nodes):
            # 5. the cone; beta n_phase <= 1 is below threshold
            cos_theta_c = cherenkov_cosine(beta, tables['phase_index'][i_wavelength])
            if cos_theta_c >= 1:
                continue
            light = tables['s0w'][i_wavelength] * (1 - cos_theta_c * cos_theta_c)
            # 6. cells
            if result.angular is None:
                weight_sum, weight_squared_sum = endpoint_histogram(
                    xyz=xyz, weights=weights, cone_cos=cos_theta_c, scale=1 / mu_t_per_m,
                    rho_edges=rho_edges_m, z_edges=z_edges_m)
            else:
                moments, weight_squared_sum = angular_histogram(
                    xyz=xyz, directions=directions, weights=weights, cone_cos=cos_theta_c,
                    scale=1 / mu_t_per_m, rho_edges=rho_edges_m, z_edges=z_edges_m)
                weight_sum = moments[..., 0]
                result.angular[i_beta, i_order] += light * moments / (count * volumes_m3[..., None])
            fluence, spread = cell_fluence(weight_sum, weight_squared_sum, count=count,
                                           volumes_m3=volumes_m3, light=light)
            result.density[i_beta, i_order] += fluence
            # The same paths serve every band, so the band errors are
            # correlated; the sum of the standard deviations is an upper
            # bound of the sampling spread of the sum.
            result.sigma[i_beta, i_order] += spread
            # 7. checks
            result.checks.append(dict(
                order=order, wavelength_nm=float(tables['wavelength_nm'][i_wavelength]),
                beta=float(beta), mass_mc=float(weights.mean()), mass_exact=float(mass_exact),
                in_map_fraction=float(weight_sum.sum() / weights.sum())))
        report_line('ORDER', order, 'LAMBDA', tables['wavelength_nm'][i_wavelength],
                    'elapsed', perf_counter() - began)


def compile_kernels(optics: Optics, grid: Grid) -> None:
    """Compile the sampling and binning kernels on four photons, before the timed build."""
    sample, _, _ = photon_endpoints(count=4, order=1, seed=0, g=optics.g)
    endpoint_histogram(xyz=sample, weights=np.ones(4), cone_cos=.75, scale=1.,
                       rho_edges=grid.rho_edges_m, z_edges=grid.z_edges_m)


def atlas_metadata(result: Accumulated, *, args: argparse.Namespace, optics: Optics,
                   wall_seconds: float, cpu_seconds: float) -> dict:
    r"""The metadata saved with the atlas.

    ``coefficient_contract``: the atlas is per unit source coefficient
    :math:`C_0`, with :math:`C_2 = -C_0/\beta^2`, so the light of an element
    is :math:`C_0 + C_2/n^2 = C_0(1 - 1/(\beta n)^2) = C_0\sin^2\theta_c`
    (step 5). ``proposal_p`` is ``PROPOSAL_P``.
    """
    has_angular = result.angular is not None
    return dict(
        kind='positive-spectral-cone-histogram-v2' if has_angular else 'positive-spectral-cone-histogram-v1',
        count_per_order=args.count, seed=args.seed, g=optics.g, proposal_p=PROPOSAL_P,
        model_fingerprint=optics.fingerprint,
        tables={key: value.tolist() for key, value in optics.tables.items()},
        units='m^-2 per source coefficient0; multiply receiver area and acceptance',
        coefficient_contract='coefficient2=-coefficient0/beta^2',
        error_scope='sampling SD envelope only; no interpolation, beta or grouping error bound',
        zero_cells_are_not_certified=True, inactivity_certified=False,
        wall_seconds=wall_seconds, cpu_seconds=cpu_seconds,
        checks=result.checks,
        angular_moments=ANGULAR_MONOMIALS + '; meridian frame; mirror-symmetric' if has_angular else None,
    )


def parse_arguments() -> argparse.Namespace:
    """Read and check the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--count', type=int, default=3000000, help='photon paths per order of scattering')
    parser.add_argument('--seed', type=int, default=71, help='seed of the random generator')
    parser.add_argument('--rho-bins', type=int, default=64, help='radial cells of the default grid')
    parser.add_argument('--z-bins', type=int, default=256, help='axial cells of the default grid')
    parser.add_argument('--extent-m', type=float, default=500., help='largest rho and |z| of the default grid, m')
    parser.add_argument('--output', type=Path, required=True, help='atlas file to write (.npz)')
    parser.add_argument('--template', type=Path, help='reuse axes and optical tables of this atlas')
    parser.add_argument('--model', type=Path, help='serialized model; no NTSim import is needed')
    parser.add_argument('--resume', action='store_true', help='reuse a complete output only when its inputs match')
    parser.add_argument('--scalar-only', action='store_true', help='omit arrival-direction moments')
    args = parser.parse_args()
    if args.output.exists() and not args.resume:
        parser.error('choose a new output path')
    if args.count < MIN_COUNT or min(args.rho_bins, args.z_bins) < MIN_BINS or args.extent_m < MIN_EXTENT_M:
        parser.error('invalid sampling/grid size')
    if numba.get_num_threads() != 1:
        parser.error('NUMBA_NUM_THREADS=1 required: the histograms are then reproducible bit for bit')
    return args


def main() -> None:
    """Build the atlas named on the command line (steps 1 to 8 of the module docstring)."""
    args = parse_arguments()
    # 1. inputs
    if args.template is not None:
        optics, grid = inputs_from_template(args.template)
    else:
        optics, grid = inputs_from_model(args)
    # 2. resume
    if args.output.exists():
        if not inputs_match(PositiveFluenceAtlas.load(args.output), args=args, optics=optics, grid=grid):
            raise ValueError('completed preview has different inputs')
        report_line('REUSED', args.output)
        return
    volumes_m3 = cell_volumes_m3(grid.rho_edges_m, grid.z_edges_m)
    density = np.zeros((len(grid.beta_nodes), len(ORDERS), len(grid.rho_edges_m) - 1, len(grid.z_edges_m) - 1))
    result = Accumulated(
        density=density, sigma=np.zeros_like(density),
        angular=None if args.scalar_only else np.zeros(density.shape + (MOMENT_COUNT,)), checks=[])
    compile_kernels(optics, grid)
    began, cpu = perf_counter(), process_time()
    # 3-7. paths, weights, cone, cells and checks, order by order
    for i_order, order in enumerate(ORDERS):
        accumulate_order(result, order=order, i_order=i_order, count=args.count, seed=args.seed,
                         optics=optics, grid=grid, volumes_m3=volumes_m3, began=began)
    # 8. save
    metadata = atlas_metadata(result, args=args, optics=optics,
                              wall_seconds=perf_counter() - began, cpu_seconds=process_time() - cpu)
    atlas = PositiveFluenceAtlas(
        rho_edges_m=grid.rho_edges_m, z_edges_m=grid.z_edges_m, beta_nodes=grid.beta_nodes,
        density=result.density, sigma=result.sigma, metadata=metadata, angular_moments=result.angular)
    publish(args.output, write=atlas.save, suffix='.npz')
    args.output.with_suffix('.json').write_text(json.dumps(metadata, indent=2))
    report_line(json.dumps({key: metadata[key] for key in ['wall_seconds', 'cpu_seconds', 'count_per_order']},
                           indent=2))


if __name__ == '__main__':
    main()
