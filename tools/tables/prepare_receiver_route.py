#!/usr/bin/env python3
r"""Pack a finished directional bank into the order-2-and-more tables that an event route reads.

Why
---
A bank (``receiver_surface.py bank``) holds the light scattered once and more
at the glass of an OM, one file per wavelength node. The shower and muon
routes read it in three other forms: the same files under the names of the
kernel cache, a pack of all wavelength nodes in one memory-mapped array, and
a pack folded to a few wavelength nodes. This program checks that the bank
belongs to the model, forms the packs and writes the manifest that points to
them. The input bank is not changed.

Notation
--------
====================  =====================  ==============================================  =====
symbol                code                   meaning                                         unit
====================  =====================  ==============================================  =====
:math:`\omega_j`      ``omega_per_ns``       angular frequencies of the bank                 1/ns
:math:`\lambda_b`     ``wavelength_nm``      wavelength nodes of the bank                    nm
:math:`R`             ``receiver_contract``  radius of the glass and numerics of its solve   m
:math:`J`             ``nodes``              wavelength nodes kept by the fold
GE2                   ``ge2-*``              order :math:`\ge 2`: light scattered two and
                                             more times
====================  =====================  ==============================================  =====

Method
------
1. Read the settings of the bank from its first table (:func:`read_bank`).
2. Set up the kernel of the model with those settings and check that its
   glass and its :math:`\lambda_b` are the bank's (:func:`bank_kernel`).
3. Link every table of the bank into ``rte-cache`` under its cache name,
   after a check of its SHA256, water and settings (:func:`link_tables`).
4. Form ``ge2-pack`` (:class:`lighthit.ge2_kernel_store.Ge2KernelStore`), and
   then one of two routes:

   * an event route (:func:`write_event_route`): all :math:`\omega_j`, a copy
     of the plane :math:`\omega = 0`, and ``ge2-band-fold``, the pack folded
     to the nodes :math:`J` of the template (:mod:`lighthit.band_fold`);
   * ``--stationary-only`` (:func:`write_stationary_route`):
     :math:`\omega = 0` alone, in complex128, the reference of the preview.
5. Write the manifest of the route and ``preparation.json``, the record of
   its inputs.

Usage
-----
::

    PYTHONPATH=src python tools/tables/prepare_receiver_route.py --model MODEL.npz --bank bank \
        --first-entry-tables tables/first-entry --fold-template fold-template.json --output tables

The manifest is a candidate: the events of a route are validated separately.
"""
from dataclasses import asdict, dataclass
from pathlib import Path
import argparse
import json
import os

import numpy as np

from lighthit import KernelConfig, load_model
from lighthit._atomic import report_line, write_json
from lighthit._portable import same_values
from lighthit.band_fold import BandFold, fold_bundle, save_folded
from lighthit.cache import CacheGrid
from lighthit.compact import digest
from lighthit.directional import DirectionalCache
from lighthit.ge2_kernel_store import Ge2KernelStore
from lighthit.green import SolverSettings
from lighthit.readout import FREQUENCIES_PER_NS, READOUT_PER_NS
from lighthit.receiver_data import encode_settings
from lighthit.receiver_vertex import ReceiverVertexConfig
from lighthit.shower import ShowerConfig
from lighthit.transport import TransportKernel

#: Relative difference allowed between a wavelength node of the bank and of
#: the model: both come from one Gauss-Legendre rule, so only rounding.
WAVELENGTH_RTOL = 1e-12

#: Relative difference allowed between the worst residual of the fold and the
#: value in the template: the same fit on the same water, so only the rounding
#: of its linear algebra.
FOLD_RESIDUAL_RTOL = 1e-9

#: The frequency grid of a stationary bank, 1/ns.
STATIONARY_PER_NS = np.array([0.])


@dataclass(frozen=True)
class Bank:
    """A finished directional bank and the settings its tables share.

    Attributes
    ----------
    directory : Path
        Folder of the bank.
    bands : list of dict
        ``wavelength_nm``, ``file`` and ``sha256`` of every table.
    settings : lighthit.green.SolverSettings
        Truncations and quadrature of the transport solve.
    grid : lighthit.cache.CacheGrid
        Distances, m, and frequencies, 1/ns.
    radial_range_m : tuple of float
        First and last distance, m.
    acceptance_degree : int
        Highest Legendre degree of the OM acceptance.
    receiver_contract : dict
        Glass radius and numerics of the glass vertex.
    """
    directory: Path
    bands: list
    settings: SolverSettings
    grid: CacheGrid
    radial_range_m: tuple
    acceptance_degree: int
    receiver_contract: dict


def main(argv: list[str] | None = None) -> int:
    """Pack the bank given on the command line (steps 1-5)."""
    args = _parse_arguments(argv)
    # 1. the settings of the bank
    bank = read_bank(args.bank, stationary=args.stationary_only)
    # 2. the kernel of the model with these settings
    settings = kernel_settings(bank, args.first_entry_tables)
    kernel = bank_kernel(args, bank, settings)
    # 3. the tables under their names in the kernel cache
    link_tables(kernel, bank)
    # 4. and 5. the packs, the manifest and the record
    write_route = write_stationary_route if args.stationary_only else write_event_route
    report = write_route(args, kernel, bank, settings)
    write_json(args.output / 'preparation.json', report)
    report_line(json.dumps(report))
    return 0


# ------------------------------------------------------------------ steps 1-3: the bank

def read_bank(directory: Path, *, stationary: bool) -> Bank:
    """Step 1: the list of tables and the settings of the first one.

    Raises
    ------
    ValueError
        The frequencies are not the event grid, or not zero alone for a
        stationary route.
    """
    bands = json.loads((directory / 'manifest.json').read_text())['bands']
    first = DirectionalCache.load(directory / bands[0]['file'])
    wanted_per_ns = STATIONARY_PER_NS if stationary else FREQUENCIES_PER_NS
    if not np.array_equal(first.grid.omega_per_ns, wanted_per_ns):
        raise ValueError('bank frequency grid differs from the requested pack')
    return Bank(directory=directory, bands=bands, settings=first.settings, grid=first.grid,
                radial_range_m=first.radius_range_m, acceptance_degree=first.acceptance_degree,
                receiver_contract=first.receiver_contract)


def kernel_settings(bank: Bank, first_entry_tables: Path) -> dict:
    """Fields of :class:`lighthit.KernelConfig` that find the tables of the bank; the manifest repeats them."""
    solver = bank.settings
    return dict(scattering_degree=solver.scattering_degree, source_degree=solver.spatial_degree,
                k_max_per_m=solver.k_max_per_m, k_panel_per_m=solver.k_panel_per_m, k_order=solver.k_order,
                radial_range_m=bank.radial_range_m, radial_nodes=len(bank.grid.radii_m),
                acceptance_degree=bank.acceptance_degree, wavelength_nodes=len(bank.bands),
                receiver_vertex=ReceiverVertexConfig.from_record(bank.receiver_contract['numerics']),
                first_entry_tables=first_entry_tables.resolve())


def bank_kernel(args: argparse.Namespace, bank: Bank, settings: dict) -> TransportKernel:
    """Step 2: the kernel of the model with the settings of the bank.

    Raises
    ------
    ValueError
        The glass or the wavelength nodes of the model are not the bank's.
    """
    config = KernelConfig(omega_per_ns=bank.grid.omega_per_ns,
                          readout_omega_per_ns=None if args.stationary_only else READOUT_PER_NS,
                          cache_directory=args.output / 'rte-cache', cache_policy='require', **settings)
    kernel = load_model(args.model).kernel(config)
    if not kernel.receiver_matches(bank.receiver_contract):
        raise ValueError('bank glass differs from model')
    bank_nm = [band['wavelength_nm'] for band in bank.bands]
    if not np.allclose(kernel.wavelength.wavelength_nm, bank_nm, rtol=WAVELENGTH_RTOL, atol=0):
        raise ValueError('bank wavelengths differ from model quadrature')
    return kernel


def link_tables(kernel: TransportKernel, bank: Bank) -> None:
    """Step 3: a hard link in ``rte-cache`` for every table of the bank, after its checks.

    A link takes no space and the bank stays complete. A repeated run accepts
    the files it finds if their SHA256 is that of the bank.
    """
    Path(kernel.config.cache_directory).mkdir(parents=True, exist_ok=True)
    for wavelength_nm, band in zip(kernel.wavelength.wavelength_nm, bank.bands):
        source = bank.directory / band['file']
        if digest(source) != band['sha256']:
            raise ValueError('bank checksum mismatch: ' + band['file'])
        _check_table_contract(kernel, source, float(wavelength_nm))
        target = kernel.table_path('directional', kernel.directional_cache_key(float(wavelength_nm)))
        if not target.exists():
            os.link(source, target)
        elif digest(target) != band['sha256']:
            raise FileExistsError('different cache at ' + str(target))


def _check_table_contract(kernel: TransportKernel, path: Path, wavelength_nm: float) -> None:
    """The glass, the water and the solver settings recorded in a table are those of the kernel."""
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata']))
    water = dict(metadata['medium'])
    water.pop('provenance', None)
    if not (kernel.receiver_matches(metadata.get('receiver_contract') or {})
            and same_values(water, kernel.band_key(wavelength_nm))
            and metadata['settings'] == asdict(kernel.solver_settings())):
        raise ValueError('bank optical or numerical contract differs')


# ------------------------------------------------------------------ steps 4 and 5: the routes

def write_stationary_route(args: argparse.Namespace, kernel: TransportKernel, bank: Bank, settings: dict) -> dict:
    r"""``ge2-pack`` at :math:`\omega = 0` in complex128 and ``kernel-data.json``; returns the record."""
    store = Ge2KernelStore(dtype=np.complex128)
    store.bundle(kernel, _all_frequencies(kernel))
    store.save(args.output / 'ge2-pack')
    write_json(args.output / 'kernel-data.json',
               dict(rte_cache='rte-cache', ge2_pack='ge2-pack', kernel_settings=encode_settings(settings, args.output)))
    return dict(**_input_record(args, kernel, store), source_degree=bank.settings.spatial_degree,
                frequency_nodes=len(STATIONARY_PER_NS), shower_route=False)


def write_event_route(args: argparse.Namespace, kernel: TransportKernel, bank: Bank, settings: dict) -> dict:
    """``ge2-pack`` with its stationary plane, ``ge2-band-fold`` and the shower manifest; returns the record."""
    # the pack of all frequencies and the plane of the charge
    store = kernel.ge2_kernel_store()
    bundle = store.bundle(kernel, _all_frequencies(kernel))
    _add_stationary_plane(store, kernel)
    store.save(args.output / 'ge2-pack')
    # the pack folded to the wavelength nodes of the template
    fold = template_fold(kernel, args.fold_template)
    folded = fold_bundle(bundle, fold, subdivide=ShowerConfig().fold_subdivide)
    save_folded(folded, args.output / 'ge2-band-fold')
    # the manifest, which also names the frequencies
    manifest_settings = encode_settings(dict(settings, omega_per_ns=bank.grid.omega_per_ns), args.output)
    write_json(args.output / args.manifest_name,
               dict(rte_cache='rte-cache', ge2_pack='ge2-pack', ge2_band_fold='ge2-band-fold',
                    kernel_settings=manifest_settings))
    return dict(**_input_record(args, kernel, store), folded_bytes=folded['coefficients'].nbytes,
                band_nodes=list(fold.bands), event_validation_complete=False)


def _all_frequencies(kernel: TransportKernel) -> np.ndarray:
    """Indices of every frequency of the kernel."""
    return np.arange(len(kernel.config.omega_per_ns))


def _add_stationary_plane(store: Ge2KernelStore, kernel: TransportKernel) -> None:
    r"""Keep a contiguous copy of the plane :math:`\omega = 0` in the pack.

    The store would give a view into the tensor of all frequencies. Its
    coefficients are the same, but the charge-only screening of packets would
    then read strided cache lines.
    """
    stationary = store.bundle(kernel, _all_frequencies(kernel)[:1])
    stationary['coefficients'] = np.ascontiguousarray(stationary['coefficients'])
    stationary['coefficients'].setflags(write=False)


def template_fold(kernel: TransportKernel, template: Path) -> BandFold:
    """The fold of the kernel to the wavelength nodes of a template (a file or the folder of a folded pack).

    Raises
    ------
    ValueError
        The worst residual of the fold is not the recorded one: the template
        was made for other water or another OM.
    """
    path = template / 'folded.json' if template.is_dir() else template
    recorded = json.loads(path.read_text())['band_fold']
    nodes = tuple(recorded['bands'])
    fold = BandFold.of(kernel, rank=len(nodes), bands=nodes)
    residual = fold.metadata()['worst_residual_design']
    if not np.isclose(residual, recorded['worst_residual_design'], rtol=FOLD_RESIDUAL_RTOL, atol=0):
        raise ValueError('source band design differs from template')
    return fold


def _input_record(args: argparse.Namespace, kernel: TransportKernel, store: Ge2KernelStore) -> dict:
    """The first fields of ``preparation.json``: the inputs, the glass and the size of the pack."""
    return dict(model_sha256=digest(args.model), bank_manifest_sha256=digest(args.bank / 'manifest.json'),
                receiver_contract=kernel.receiver_contract(), ge2_pack_bytes=store.nbytes)


# ------------------------------------------------------------------ command line

def _parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line; the manifest name must be a plain file name."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, required=True, help='serialized detector model (.npz)')
    parser.add_argument('--bank', type=Path, required=True, help='finished bank of receiver_surface.py')
    parser.add_argument('--first-entry-tables', type=Path, required=True,
                        help='folder of the order-1 tables, named in the manifest')
    parser.add_argument('--output', type=Path, required=True, help='folder of the route')
    parser.add_argument('--fold-template', type=Path, required=True,
                        help='JSON with the wavelength nodes of the fold, or the folder of a folded pack')
    parser.add_argument('--stationary-only', action='store_true',
                        help='prepare a zero-frequency reference pack without a shower manifest')
    parser.add_argument('--manifest-name', default='shower-data.json',
                        help='candidate manifest name for an outer bundle builder')
    args = parser.parse_args(argv)
    if Path(args.manifest_name).name != args.manifest_name or args.manifest_name in ('', '.', '..'):
        parser.error('--manifest-name must be a filename in the output directory')
    return args


if __name__ == '__main__':
    raise SystemExit(main())
