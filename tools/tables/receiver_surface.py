#!/usr/bin/env python3
r"""Build one kind of first-entry table of a glass OM from a detector model.

Why
---
A photon is counted when it first enters the glass sphere of the OM. The
light that arrives scattered once (order 1, Q1) and more than once (order
:math:`\ge 2`) is read from tables, and each table depends only on the water,
the spectral response of the OM and the radius of its glass. This program
builds one table, or completes one, and writes next to it a record of the
inputs. ``build_receiver_bundle.py`` calls it for every stage of steps 2 and
3; the tables are not enabled in an event manifest here.

Notation
--------
=====================  =============================  ===============================================  ======
symbol                 code                           meaning                                          unit
=====================  =============================  ===============================================  ======
:math:`R`              ``radius_m``                   radius of the glass sphere of the OM             m
:math:`r_i`            ``radii_m``                    distances from the source to the OM centre       m
:math:`\omega`         ``omega_per_ns``               angular frequency of the transport tables        1/ns
:math:`\lambda_b`      ``wavelength_nm``              Gauss-Legendre nodes of the spectrum             nm
:math:`S`              (paths of the geometry)        path of a pencil up to its entry into the glass  m
:math:`S_{max}(r)`     ``miss_path_extent``           end of the tabulated paths of a missing pencil   m
:math:`e`              ``excess_unit``                largest :math:`(S_{max}(r) - r)/R` of the grid   1
=====================  =============================  ===============================================  ======

=================  ==========================================================================  ==============
kind               table                                                                       record
=================  ==========================================================================  ==============
``q1``             order 1 summed over the spectrum, on the fine time grid                     ``run.json``
``q1-time``        a coarse time grid taken from ``q1``, with the bounds of its error          ``run.json``
``geometry``       first entry into a unit sphere: no absorption, no spectrum                  ``run.json``
``q1-bands``       order 1 of every wavelength node, folded from ``geometry``                  ``run.json``
``q1-band-time``   bounds of the quadratic time panels, added to ``q1-bands``                  ``deposition-run.json``
``bank``           orders 1 and :math:`\ge 2` in :math:`\omega`, every wavelength node         ``run.json``
``vertex``         the table of ``bank`` at one wavelength, in one file                        ``<table>.json``
``rte``            the same table from the exterior solve, an independent method               ``<table>.json``
=================  ==========================================================================  ==============

Method
------
1. Read the model and choose the glass radius and the distances
   (:func:`read_task`): :math:`r_i` is a geometric grid between ``--r-min``
   and ``--r-max``, or the array of ``--radial-grid``.
2. Describe the inputs (:func:`input_record`): arguments, SHA256 of the
   model and of the modules that compute the tables, versions.
3. Build the table of the kind (``BUILDERS``). The physics is in the modules
   the functions call:

   * :func:`build_q1`: :mod:`lighthit.receiver_first_atlas`;
   * :func:`build_q1_time`: :mod:`lighthit.receiver_first_adaptive`;
   * :func:`build_geometry`: :mod:`lighthit.receiver_geometry`, on paths up
     to :math:`r + eR` with (:func:`largest_excess_unit`)

     .. math::
         e = \frac{1}{R}\,\max_i\,\big(S_{max}(r_i) - r_i\big) ;

   * :func:`build_q1_bands`, :func:`build_q1_band_time`:
     :mod:`lighthit.receiver_first_spectral`;
   * :func:`build_bank`: :mod:`lighthit.receiver_bank`;
   * :func:`build_vertex`: :mod:`lighthit.receiver_vertex`;
   * :func:`build_rte`: :mod:`lighthit.receiver_adjoint`.
4. Write the record next to the table, with the time of the build.

Usage
-----
::

    PYTHONPATH=src python tools/tables/receiver_surface.py q1 --model MODEL.npz \
        --output first-entry-q1 --r-min 3 --r-max 300 --radii 97
    PYTHONPATH=src python tools/tables/receiver_surface.py rte --model MODEL.npz \
        --output surface-450.npz --wavelength 450 --frequencies 0 .03 .1 .6 1.2
"""
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable
import argparse
import json
import platform
import sys

import numpy as np

from lighthit import (KernelConfig, load_model, receiver_adjoint, receiver_first, receiver_first_atlas,
                      receiver_first_fold, receiver_vertex)
from lighthit._atomic import publish, report_line, write_json
from lighthit.bgvd import BGVDModel
from lighthit.cache import CacheGrid
from lighthit.compact import digest
from lighthit.directional import DirectionalCache, acceptance_bandwidth
from lighthit.green import SolverSettings, panel_width_per_m
from lighthit.model import WavelengthQuadrature
from lighthit.prompt import spectral_tables
from lighthit.readout import FREQUENCIES_PER_NS
from lighthit.receiver import SphereSurface
from lighthit.receiver_adjoint import SphereTransportConfig, first_entry_cache
from lighthit.receiver_bank import prepare_receiver_bank
from lighthit.receiver_first_adaptive import AdaptiveFirstEntry
from lighthit.receiver_first_atlas import FirstEntryAtlas, FirstEntryAtlasConfig
from lighthit.receiver_first_rows import miss_path_extent
from lighthit.receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
from lighthit.receiver_geometry import ReceiverGeometry, ReceiverGeometryConfig
from lighthit.receiver_vertex import ReceiverVertexConfig

#: Modules whose SHA256 the record of every table holds.
RECORDED_MODULES = (receiver_adjoint, receiver_first, receiver_first_fold, receiver_first_atlas, receiver_vertex)

#: Every fourth node of the fine time grid of ``q1`` makes the coarse grid of
#: ``q1-time``: 257 nodes become 65. What this costs is measured by
#: ``scripts/order1_tables.py``, section 4 (``docs/order1-tables.md``).
COARSE_TIME_STRIDE = 4

#: Light beyond the tabulated paths of ``geometry``, relative to the charge of
#: the pencil. The value of the order-1 atlas, so both tables end at one path.
TAIL_RELATIVE_BOUND = FirstEntryAtlasConfig.tail_relative_bound

#: ``q1-band-time`` reports one row of this many, which keeps the log of the
#: stage short.
BAND_TIME_REPORT_ROWS = 16


@dataclass(frozen=True)
class SurfaceTask:
    """One table to build: the command line and the physical inputs read from it.

    Attributes
    ----------
    args : argparse.Namespace
        The command line (:func:`_argument_parser`).
    model : lighthit.bgvd.BGVDModel
        Water, OM acceptance and spectral response.
    radius_m : float
        :math:`R` of the chosen OM.
    radii_m : (N,) array
        :math:`r_i`.
    began_s : float
        ``perf_counter`` at the start of the build.
    """
    args: argparse.Namespace
    model: BGVDModel
    radius_m: float
    radii_m: np.ndarray
    began_s: float

    @property
    def surface(self) -> SphereSurface:
        """The glass sphere of the chosen OM."""
        return SphereSurface(self.radius_m)

    def seconds(self) -> float:
        """Time since the start of the build, s."""
        return perf_counter() - self.began_s

    def progress(self, unit: str, every: int = 1) -> Callable[[int, int], None]:
        """A callback that reports ``unit`` done, their total and the time, once in ``every`` calls."""
        def report(done: int, total: int) -> None:
            if done % every == 0:
                report_line(json.dumps({unit: done, 'total': total, 'seconds': self.seconds()}))
        return report


@dataclass(frozen=True)
class BuiltTable:
    """What a build adds to the record, and where the record goes.

    Attributes
    ----------
    record_path : Path
        File of the record.
    fields : dict
        Resolution (``numerics``) and description (``metadata``) of the table.
    """
    record_path: Path
    fields: dict


def main(argv: list[str] | None = None) -> int:
    """Build the table named on the command line (steps 1-4)."""
    args = _argument_parser().parse_args(argv)
    # 1. the model, the glass and the distances
    task = read_task(args)
    # 2. the inputs of the build
    record = input_record(task)
    # 3. the table
    table = BUILDERS[args.kind](task)
    # 4. the record next to the table
    seconds = task.seconds()
    write_json(table.record_path, {**record, **table.fields, 'seconds': seconds})
    report_line(json.dumps(dict(finished=True, output=str(args.output), seconds=seconds)))
    return 0


# ------------------------------------------------------------------ steps 1 and 2: inputs

def read_task(args: argparse.Namespace) -> SurfaceTask:
    """Step 1: the model, the glass radius of the chosen OM and the distances.

    Raises
    ------
    ValueError
        The glass is not a sphere, the OM is not in the model, or the
        distances do not lie outside the glass in increasing order.
    FileExistsError
        The output exists and ``--force`` is not given.
    """
    model = load_model(args.model)
    surface = model.detector.receiver_surface
    if not isinstance(surface, SphereSurface):
        raise ValueError('model must supply spherical glass geometry')
    if not 0 <= args.receiver_index < len(model.detector):
        raise ValueError('receiver index outside model')
    radius_m = float(surface.radii(len(model.detector))[args.receiver_index])
    if not radius_m < args.r_min < args.r_max or args.radii < 2:
        raise ValueError('require glass radius < r-min < r-max and >=2 radii')
    if args.output.exists() and not args.force:
        raise FileExistsError(f'{args.output} exists; choose a separate output or --force')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.radial_grid is None:
        radii_m = np.geomspace(args.r_min, args.r_max, args.radii)
    else:
        radii_m = np.load(args.radial_grid, allow_pickle=False)
    return SurfaceTask(args=args, model=model, radius_m=radius_m, radii_m=radii_m, began_s=perf_counter())


def input_record(task: SurfaceTask) -> dict:
    """Step 2: arguments, SHA256 of the inputs and of the code, versions and the glass radius."""
    arguments = {name: str(value) if isinstance(value, Path) else value for name, value in vars(task.args).items()}
    record = dict(arguments=arguments, model_sha256=digest(task.args.model),
                  source_sha256={Path(module.__file__).name: digest(module.__file__) for module in RECORDED_MODULES},
                  platform=platform.platform(), python=sys.version.split()[0], numpy=np.__version__,
                  radius_m=task.radius_m)
    if task.args.radial_grid is not None:
        record['radial_grid_sha256'] = digest(task.args.radial_grid)
    return record


def spectrum(task: SurfaceTask) -> dict:
    """Optics and Cherenkov weights of the wavelength nodes (:func:`lighthit.prompt.spectral_tables`)."""
    return spectral_tables(task.model.kernel(KernelConfig(wavelength_nodes=task.args.wavelength_nodes)))


# ------------------------------------------------------------------ step 3: order 1

def build_q1(task: SurfaceTask) -> BuiltTable:
    """Order 1 summed over the spectrum, for a pencil at every distance and angle.

    With one job the atlas is built in this process and saved once. Otherwise
    radial blocks are built on ``--jobs`` processes and joined; the arrays
    are the same.
    """
    args = task.args
    config = FirstEntryAtlasConfig(hit_nodes=args.hit_nodes, miss_nodes=args.miss_nodes,
                                   time_nodes=args.time_nodes, path_nodes=args.path_nodes)
    pencils = dict(radii_m=task.radii_m, surface=task.surface, g=task.model.medium.g, tables=spectrum(task),
                   config=config)
    if args.jobs > 1 or args.discard_blocks:
        atlas = FirstEntryAtlas.build_parallel(**pencils, output=args.output, jobs=args.jobs, overwrite=args.force,
                                               keep_blocks=not args.discard_blocks, progress=task.progress('radii'))
    else:
        rows_per_radius = args.hit_nodes + args.miss_nodes
        atlas = FirstEntryAtlas.build(**pencils, progress=task.progress('row', every=rows_per_radius))
        atlas.save(args.output)
    return BuiltTable(args.output / 'run.json', dict(numerics=asdict(config), metadata=atlas.metadata))


def build_q1_time(task: SurfaceTask) -> BuiltTable:
    """The coarse time grid of the ``q1`` table in ``--fine-atlas``, with the bounds of its error."""
    if task.args.fine_atlas is None:
        raise ValueError('--fine-atlas is required for q1-time')
    fine = FirstEntryAtlas.load(task.args.fine_atlas)
    atlas = AdaptiveFirstEntry.of(fine, stride=COARSE_TIME_STRIDE)
    atlas.save(task.args.output)
    return BuiltTable(task.args.output / 'run.json', dict(metadata=atlas.coarse.metadata))


def build_geometry(task: SurfaceTask) -> BuiltTable:
    r"""First entry into a unit sphere, on paths up to :math:`r + eR` (module docstring, step 3).

    The table holds no absorption and no spectrum. The model enters through
    :math:`g` and through :math:`e`: the clearest wavelength node decides how
    far the paths go.
    """
    args = task.args
    g = task.model.medium.g
    config = ReceiverGeometryConfig(hit_nodes=args.hit_nodes, miss_nodes=args.miss_nodes,
                                    path_grid_nodes=args.path_grid_nodes, path_nodes=args.path_nodes)
    excess_unit = largest_excess_unit(task.radii_m, radius_m=task.radius_m, g=g, tables=spectrum(task))
    ReceiverGeometry.build_parallel(radii_unit=task.radii_m / task.radius_m, g=g,
                                    max_excess_unit=excess_unit, config=config, output=args.output,
                                    jobs=args.jobs, overwrite=args.force, keep_blocks=not args.discard_blocks,
                                    progress=task.progress('radii'))
    return BuiltTable(args.output / 'run.json', dict(numerics=asdict(config)))


def largest_excess_unit(radii_m: np.ndarray, *, radius_m: float, g: float, tables: dict) -> float:
    r"""How far the tabulated paths go beyond the OM centre, in glass radii.

    .. math:: e = \frac{1}{R}\,\max_i\,\big(S_{max}(r_i) - r_i\big)

    Parameters
    ----------
    radii_m : (N,) array
        :math:`r_i`, m.
    radius_m : float
        :math:`R`, m.
    g : float
        Asymmetry of the Henyey-Greenstein scattering.
    tables : dict
        Optics of the wavelength nodes (:func:`spectrum`).

    Example
    -------
    In water without scattering :math:`S_{max} = r + R`:

    >>> from lighthit.receiver_first_rows import optical_tables
    >>> tables = optical_tables(dict(mut=[0.05], mus=[0.0], speed=[0.22], s0w=[1.0], s2w=[0.0]))
    >>> round(float(largest_excess_unit(np.array([3.0, 10.0]), radius_m=0.25, g=0.9, tables=tables)), 12)
    1.0
    """
    return max(miss_path_extent(r=r, R=radius_m, g=g, tables=tables, relative=TAIL_RELATIVE_BOUND) - r
               for r in radii_m) / radius_m


def build_q1_bands(task: SurfaceTask) -> BuiltTable:
    """Order 1 of every wavelength node, folded from the unit-sphere geometry of ``--geometry``."""
    args = task.args
    _require_geometry(args)
    config = SpectralFirstEntryConfig(time_nodes=args.time_nodes)
    atlas = SpectralFirstEntry.build_parallel(geometry_directory=args.geometry, radius_m=task.radius_m,
                                              tables=spectrum(task), config=config, output=args.output,
                                              jobs=args.jobs, overwrite=args.force,
                                              keep_blocks=not args.discard_blocks, progress=task.progress('radii'))
    return BuiltTable(args.output / 'run.json', dict(numerics=asdict(config), metadata=atlas.metadata))


def build_q1_band_time(task: SurfaceTask) -> BuiltTable:
    """Bounds of the quadratic time panels, added to the ``q1-bands`` tables in ``--output``."""
    args = task.args
    _require_geometry(args)
    atlas = SpectralFirstEntry.load(args.output)
    atlas.prepare_quadratic(ReceiverGeometry.load(args.geometry), args.output,
                            progress=task.progress('radii', every=BAND_TIME_REPORT_ROWS))
    return BuiltTable(args.output / 'deposition-run.json', dict(metadata=atlas.metadata))


def _require_geometry(args: argparse.Namespace) -> None:
    """The band tables are folded from a geometry table: refuse a command without one."""
    if args.geometry is None:
        raise ValueError(f'--geometry is required for {args.kind}')


# ------------------------------------------------------------------ step 3: directional transport

@dataclass(frozen=True)
class TransportInputs:
    """What the three directional kinds share.

    Attributes
    ----------
    settings : lighthit.green.SolverSettings
        Truncations of the transport solve and its quadrature in :math:`k`.
    grid : lighthit.cache.CacheGrid
        :math:`r_i` and :math:`\\omega`.
    acceptance_degree : int
        Highest Legendre degree of the OM acceptance in the table.
    """
    settings: SolverSettings
    grid: CacheGrid
    acceptance_degree: int


def transport_inputs(task: SurfaceTask) -> TransportInputs:
    """Solver settings, distances, frequencies and acceptance degree of a directional table."""
    args = task.args
    # The nodes per panel are those of the event kernel, which refuses a table with others.
    settings = SolverSettings(scattering_degree=args.scattering_degree, spatial_degree=args.source_degree,
                              k_max_per_m=args.k_max, k_panel_per_m=panel_width_per_m(task.radii_m[-1]),
                              k_order=KernelConfig.k_order)
    omega_per_ns = FREQUENCIES_PER_NS if args.frequencies is None else np.asarray(args.frequencies)
    degree = args.acceptance_degree
    if degree is None:
        degree = acceptance_bandwidth(task.model.detector.angular_acceptance).degree
    return TransportInputs(settings=settings, grid=CacheGrid(task.radii_m, omega_per_ns), acceptance_degree=degree)


def wavelength_nodes_nm(task: SurfaceTask) -> np.ndarray:
    r""":math:`\lambda_b`: Gauss-Legendre nodes over the wavelength range of the water, nm."""
    low_nm, high_nm = task.model.medium.wavelength_range_nm
    return WavelengthQuadrature.gauss_legendre(low_nm, high_nm, task.args.wavelength_nodes).wavelength_nm


def chosen_wavelength_nm(task: SurfaceTask) -> float:
    r"""Wavelength of a one-wavelength table: the node ``--band-index``, else ``--wavelength``, nm."""
    index = task.args.band_index
    if index is None:
        return task.args.wavelength
    nodes_nm = wavelength_nodes_nm(task)
    if not 0 <= index < len(nodes_nm):
        raise ValueError('band index outside quadrature')
    return float(nodes_nm[index])


def vertex_config(args: argparse.Namespace) -> ReceiverVertexConfig:
    """Resolution of the glass vertex from the command line."""
    return ReceiverVertexConfig(angular_pairs=args.angular_pairs, radial_nodes=args.radial_nodes,
                                angular_extrapolation=args.angular_extrapolation)


def build_bank(task: SurfaceTask) -> BuiltTable:
    """One directional table per wavelength node, solved in blocks of frequencies."""
    args = task.args
    transport = transport_inputs(task)
    config = vertex_config(args)
    media = [task.model.medium.band(float(wavelength_nm)) for wavelength_nm in wavelength_nodes_nm(task)]
    manifest = prepare_receiver_bank(media=media, settings=transport.settings, grid=transport.grid,
                                     surface=task.surface, acceptance_degree=transport.acceptance_degree,
                                     output=args.output, config=config, jobs=args.jobs,
                                     frequency_block=args.frequency_block, progress=task.progress('frequency'),
                                     reuse_directory=args.reuse_bank)
    return BuiltTable(args.output / 'run.json', dict(metadata=manifest, numerics=asdict(config)))


def build_vertex(task: SurfaceTask) -> BuiltTable:
    """The table of the bank at one wavelength."""
    transport = transport_inputs(task)
    config = vertex_config(task.args)
    wavelength_nm = chosen_wavelength_nm(task)
    cache = DirectionalCache.build(task.model.medium.band(wavelength_nm), transport.settings, transport.grid,
                                   transport.acceptance_degree, receiver_surface=task.surface,
                                   receiver_config=config, angular_backend='numba', radial_phase='flight',
                                   progress=task.progress('frequency'))
    return _save_one_wavelength(task, cache, wavelength_nm=wavelength_nm, numerics=asdict(config))


def build_rte(task: SurfaceTask) -> BuiltTable:
    """The same table from the exterior solve of the sphere, for comparison with ``vertex``."""
    args = task.args
    transport = transport_inputs(task)
    config = SphereTransportConfig(angular_pairs=args.angular_pairs, radial_nodes=args.radial_nodes)
    wavelength_nm = chosen_wavelength_nm(task)
    cache = first_entry_cache(task.model.medium.band(wavelength_nm), transport.settings, transport.grid,
                              task.surface, transport.acceptance_degree, config=config,
                              progress=task.progress('frequency'))
    return _save_one_wavelength(task, cache, wavelength_nm=wavelength_nm, numerics=asdict(config))


def _save_one_wavelength(task: SurfaceTask, cache: DirectionalCache, *, wavelength_nm: float,
                         numerics: dict) -> BuiltTable:
    """Publish a table of one wavelength as the file ``--output``, its record beside it."""
    publish(task.args.output, write=cache.save, suffix='.npz')
    return BuiltTable(task.args.output.with_suffix('.json'),
                      dict(wavelength_nm=wavelength_nm, acceptance_degree=cache.acceptance_degree,
                           numerics=numerics, timings=cache.timings_s))


#: Step 3: the function that builds each kind.
BUILDERS: dict[str, Callable[[SurfaceTask], BuiltTable]] = {
    'rte': build_rte,
    'vertex': build_vertex,
    'bank': build_bank,
    'q1': build_q1,
    'geometry': build_geometry,
    'q1-time': build_q1_time,
    'q1-bands': build_q1_bands,
    'q1-band-time': build_q1_band_time,
}


# ------------------------------------------------------------------ command line

def _argument_parser() -> argparse.ArgumentParser:
    """The command line, grouped by what the options set. A kind reads only the groups it needs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('kind', choices=tuple(BUILDERS), help='the table to build')
    parser.add_argument('--model', required=True, type=Path, help='serialized detector model (.npz)')
    parser.add_argument('--output', required=True, type=Path, help='folder of the table; a file for rte and vertex')

    physics = parser.add_argument_group('OM and light')
    physics.add_argument('--receiver-index', type=int, default=0, help='OM whose glass radius is used')
    physics.add_argument('--wavelength', type=float, default=450., help='wavelength of rte and vertex, nm')
    physics.add_argument('--band-index', type=int, help='take a node of the spectrum instead of --wavelength')
    physics.add_argument('--wavelength-nodes', type=int, default=32, help='nodes of the spectrum')

    distances = parser.add_argument_group('distances from the source to the OM centre')
    distances.add_argument('--r-min', type=float, default=3., help='nearest distance, m')
    distances.add_argument('--r-max', type=float, default=300., help='farthest distance, m')
    distances.add_argument('--radii', type=int, default=220, help='nodes of the geometric grid')
    distances.add_argument('--radial-grid', type=Path, help='explicit increasing radii in an NPY file')

    transport = parser.add_argument_group('directional transport (bank, vertex, rte)')
    transport.add_argument('--source-degree', type=int, default=32, help='Legendre degree of the source direction')
    transport.add_argument('--scattering-degree', type=int, default=96, help='Legendre degree of the scattering')
    transport.add_argument('--k-max', type=float, default=12., help='end of the spatial-frequency quadrature, 1/m')
    transport.add_argument('--acceptance-degree', type=int, help='Legendre degree of the OM acceptance; '
                                                                 'found from the model if omitted')
    transport.add_argument('--frequencies', nargs='+', type=float, help='angular frequencies, 1/ns; '
                                                                        'the event grid if omitted')
    transport.add_argument('--angular-pairs', type=int, default=96, help='pairs of Legendre degrees at the glass')
    transport.add_argument('--angular-extrapolation', action='store_true',
                           help='combine angular-pairs and twice as many in the glass vertex')
    transport.add_argument('--radial-nodes', type=int, default=800, help='radial nodes of the solve at the glass')
    transport.add_argument('--frequency-block', type=int, default=8, help='frequencies in one job of the bank')
    transport.add_argument('--reuse-bank', type=Path, help='recorded partial bank at lower receiver degree')

    order1 = parser.add_argument_group('order 1 (q1, geometry, q1-bands)')
    order1.add_argument('--hit-nodes', type=int, default=33, help='angles of the pencils that hit the glass')
    order1.add_argument('--miss-nodes', type=int, default=97, help='angles of the pencils that miss it')
    order1.add_argument('--time-nodes', type=int, default=257, help='nodes of the time grid')
    order1.add_argument('--path-nodes', type=int, default=128, help='path intervals of one arrival profile')
    order1.add_argument('--path-grid-nodes', type=int, default=513, help='nodes of the path grid of geometry')
    order1.add_argument('--fine-atlas', type=Path, help='fine Q1 table for a controlled coarse time level')
    order1.add_argument('--geometry', type=Path, help='unit-sphere geometry atlas for one-band CDF preparation')

    run = parser.add_argument_group('run')
    run.add_argument('--jobs', type=int, default=1, help='worker processes')
    run.add_argument('--force', action='store_true', help='write into an existing output')
    run.add_argument('--discard-blocks', action='store_true',
                     help='discard merged radial job files after joined-array checkpoints are saved')
    return parser


if __name__ == '__main__':
    raise SystemExit(main())
