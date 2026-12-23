#!/usr/bin/env python3
r"""Build the first-entry (glass) table of a monochromatic calibration flash.

Why
---
Prepare the scattered response of one laser line to a spherical receiver. A
calibration flash is compared with the same optical modules as showers and
muons, so its scattered light has to be counted at the same glass sphere. The
flash is isotropic and has one wavelength: of the directional table of the
shower routes it needs only source degree 0 at one wavelength, which is a
small table that this script builds on its own.

The isotropic flash is a pure l = 0 source, so the glass table is the
directional first-entry table of the shower routes restricted to source
degree 0: ``t_(0 lambda 0)(r, omega)`` for lambda up to the acceptance degree,
orders 1 and >=2 kept apart. The receiver numerics (vertex settings and
scattering degree) are taken from a glass data bundle's ``shower-data.json``,
so the flash sees the same glass as the shower and muon routes. Order 0 is
evaluated at run time and needs no table.

A laser with a diffuser (:class:`lighthit.DirectedFlash`) needs the harmonics
of its angular law: ``--source-degree 64``. One such table serves every law
and every axis. It is read for the orders >= 2 only, because order 1 of a
directed flash is an integral in time (:mod:`lighthit.directed_flash`). The
light scattered many times has a smooth spectrum, so 65 frequencies crowded
at zero replace the 321 of the isotropic table.

The frequency blocks are built in worker processes and checkpointed: repeat
the same command to resume. The output directory receives

* ``directional-<key>.npz``  the table under the key the laser kernel asks for;
* ``laser-data.json``        the kernel settings that select it (read by
  ``lighthit.event.laser_config``);
* ``cache-manifest.json``    the list of the tables of the directory with
  their keys, written by the cache layer of the kernel (``lighthit.cache``);
* ``build.json``             wall time, workers and the receiver contract.

Example (repository root)::

    PYTHONPATH=src python tools/tables/build_glass_laser.py \\
        --model MODEL.npz --settings DATA/tables/shower-data.json \\
        --output OUT/laser-glass-532 --wavelength 532 --jobs 3

Notation
--------
===============================  ======================  =========
symbol                           code                    unit
===============================  ======================  =========
:math:`l`                        ``source_degree``;      1
                                 0 for the isotropic
                                 flash, 64 for a laser
                                 with a diffuser
:math:`\lambda`                  acceptance degree,      1
                                 0 to
                                 ``acceptance_degree``
:math:`t_{l\lambda m}(r,\omega)`  the directional table:  see
                                 source degree           ``lighthit.directional``
                                 :math:`l`, acceptance
                                 degree :math:`\lambda`,
                                 azimuthal order
                                 :math:`m`
:math:`r`                        radial grid on          m
                                 ``radial_range_m``:
                                 separation between
                                 source and glass centre
:math:`\omega`                   ``omega_per_ns``:       1/ns
                                 angular frequency
wavelength of the line           ``wavelength_nm``       nm
===============================  ======================  =========

The radius r is the separation
between source and glass centre and omega is the angular frequency. The
letter lambda is the acceptance degree here; the wavelength of the line is
always written ``wavelength_nm``.

Method
------
1. Read the serialized model and the receiver settings from the shower
   manifest (:func:`receiver_settings`).
2. Make the kernel of the flash on the frequency grid
   :math:`\omega_j` on :math:`[0, \omega_{\max}]`, uniform for the isotropic
   flash (:func:`frequency_grid`) and dense at zero for a directed one
   (:func:`lighthit.readout.table_frequencies`,
   :func:`flash_kernel`); it names the table ``directional-<key>.npz``.
3. If the table is missing, use
   ``lighthit.receiver_bank.prepare_receiver_bank`` to build the frequency
   blocks (:func:`build_table`) and publish ``directional-<key>.npz`` and
   ``build.json``.
4. Publish ``laser-data.json`` (:func:`write_laser_manifest`).
5. Reload with the declared laser configuration and check the source degree
   and the receiver contract (:func:`check_written_table`). Building the
   kernel on that directory with ``cache_policy="require"`` also writes
   ``cache-manifest.json``.

See the table builders README for reference-machine timings.
"""
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import argparse
import json
import os
import shutil

import numpy as np

import lighthit as lh
from _atomic import report_line, write_json
from lighthit.cache import CacheGrid
from lighthit.event import LASER_DATA, LASER_DATA_SCHEMA, laser_config
from lighthit.readout import READOUT_PER_NS, table_frequencies
from lighthit.receiver import SphereSurface
from lighthit.receiver_bank import prepare_receiver_bank
from lighthit.receiver_vertex import ReceiverVertexConfig

#: Largest table frequency :math:`\omega_{\max}`, 1/ns: the end of the default
#: grid of ``lighthit.transport.KernelConfig.omega_per_ns``,
#: ``linspace(0, 1.2, 321)``.
OMEGA_MAX_PER_NS = 1.2

#: Default number of frequencies: the length of the same default grid.
DEFAULT_FREQUENCIES = 321

#: Default number of frequencies of a directed table. Its bins of the orders
#: >= 2 agree with those of the 321 uniform frequencies to the difference
#: quoted in ``docs/directed-flash.md``, section "Errors".
DIRECTED_FREQUENCIES = 65

#: Default wavelength, nm: the 532 nm flash of ``docs/event-and-laser.md``.
DEFAULT_WAVELENGTH_NM = 532.0

#: Default frequencies per block: the default ``frequency_block`` of
#: ``lighthit.receiver_bank.prepare_receiver_bank``.
DEFAULT_FREQUENCY_BLOCK = 8

#: Name under which ``prepare_receiver_bank`` leaves the table of the first
#: (here the only) band in the bank directory.
BANK_FIRST_BAND = "directional-band-000.npz"


def receiver_settings(path: str | Path) -> dict:
    """Scattering degree and vertex numerics of a glass bundle manifest (step 1).

    Parameters
    ----------
    path : str or Path
        ``shower-data.json`` of a glass bundle.

    Returns
    -------
    dict
        ``scattering_degree`` and ``receiver_vertex`` of the manifest and
        ``source_degree = 0``: the isotropic flash has only :math:`l = 0`.
        The dict is passed to ``laser_config`` as ``kernel_settings`` and
        written into ``laser-data.json``.

    Raises
    ------
    SystemExit
        If the manifest does not declare the first-entry receiver.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> manifest = dict(kernel_settings=dict(scattered_receiver="first-entry", scattering_degree=4,
    ...                                      receiver_vertex=dict(angular_pairs=8)))
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "shower-data.json"
    ...     _ = path.write_text(json.dumps(manifest))
    ...     receiver_settings(path)
    {'scattering_degree': 4, 'source_degree': 0, 'receiver_vertex': {'angular_pairs': 8}}
    """
    from lighthit.event import flash_receiver_settings
    try:
        return flash_receiver_settings(path)
    except ValueError as error:
        raise SystemExit(str(error)) from None


def frequency_grid(frequencies: int) -> np.ndarray:
    r"""Table frequencies :math:`\omega_j = j\,\omega_{\max}/(J - 1)`, 1/ns (step 2).

    Parameters
    ----------
    frequencies : int
        :math:`J`, the number of frequencies.

    Returns
    -------
    (J,) array
        Uniform grid on :math:`[0, \omega_{\max}]`, ``OMEGA_MAX_PER_NS``. One
        frequency gives :math:`\omega = 0`, the time-integrated table.

    Examples
    --------
    >>> frequency_grid(4).round(12).tolist()
    [0.0, 0.4, 0.8, 1.2]
    >>> frequency_grid(1).tolist()
    [0.0]
    """
    return np.linspace(0.0, OMEGA_MAX_PER_NS, frequencies)


def flash_kernel(model, *, output: Path, omega_per_ns: np.ndarray, settings: dict | None,
                 max_radius_m: float | None = None) -> "lh.TransportKernel":
    """The transport kernel of the flash on the tables of ``output`` (steps 2 and 5).

    Parameters
    ----------
    model : lighthit model
        Water and detector.
    output : Path
        Directory of the table.
    omega_per_ns : (J,) array
        Table frequencies, 1/ns.
    settings : dict or None
        Kernel settings of :func:`receiver_settings`. None: the settings are
        read from ``laser-data.json`` in ``output``, as a user of the table
        reads them.
    max_radius_m : float, optional
        Largest distance from a flash to an OM, m. Without it the range
        reaches the farthest OM from the centroid of the detector.

    Returns
    -------
    lighthit.TransportKernel
    """
    declared = {} if settings is None else dict(cache_policy="require", kernel_settings=settings)
    config = laser_config(model.detector, cache_directory=output, omega_per_ns=omega_per_ns,
                          max_radius_m=max_radius_m, **declared)
    return lh.TransportKernel(model.medium, model.detector, config)


def build_table(kernel, *, wavelength_nm: float, target: Path, bank: Path, jobs: int,
                frequency_block: int, began: float) -> None:
    """Build the frequency blocks of one wavelength and move the table to its place (step 3).

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Kernel of the flash (:func:`flash_kernel`).
    wavelength_nm : float
        Wavelength of the line, nm.
    target : Path
        ``directional-<key>.npz``.
    bank : Path
        Directory of the checkpointed frequency blocks.
    jobs : int
        Worker processes.
    frequency_block : int
        Frequencies per block.
    began : float
        ``perf_counter`` at the start of the run, for the progress lines.
    """
    config = kernel.config
    r_min_m, r_max_m = config.radial_range_m
    grid = CacheGrid.geometric(r_min_m, r_max_m, config.radial_nodes, config.omega_per_ns)

    def progress(done, total):
        report_line(json.dumps(dict(blocks=done, total=total,
                                    seconds=round(perf_counter() - began, 1))))

    # A worker imports numpy anew and reads these: without them every worker
    # starts as many threads as the machine has cores.
    threads = str(max(1, (os.cpu_count() or 1) // jobs))
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
                 "NUMBA_NUM_THREADS"):
        os.environ.setdefault(name, threads)
    prepare_receiver_bank(
        media=[kernel.medium.band(wavelength_nm)], settings=kernel.solver_settings(),
        grid=grid, surface=SphereSurface(kernel.receiver_contract()["radius_m"]),
        acceptance_degree=kernel.acceptance()["degree"], output=bank,
        config=config.receiver_vertex, jobs=jobs,
        frequency_block=frequency_block, progress=progress,
    )
    (bank / BANK_FIRST_BAND).replace(target)


def write_build_record(kernel, *, output: Path, wavelength_nm: float, target: Path,
                       args: argparse.Namespace, wall_seconds: float) -> None:
    """Write ``build.json``: wall time, workers, grids and the receiver contract (step 3)."""
    config = kernel.config
    write_json(output / "build.json", dict(
        schema="lighthit/laser-glass-build/1", wavelength_nm=wavelength_nm,
        table=target.name, wall_seconds=wall_seconds, jobs=args.jobs,
        frequency_block=args.frequency_block, frequencies=len(config.omega_per_ns),
        radial_range_m=list(config.radial_range_m), radial_nodes=config.radial_nodes,
        solver_settings=asdict(kernel.solver_settings()),
        acceptance_degree=kernel.acceptance()["degree"], receiver_contract=kernel.receiver_contract(),
        package_version=lh.__version__))


def write_laser_manifest(output: Path, *, wavelength_nm: float, settings: dict) -> None:
    """Write ``laser-data.json``, the settings that select the table (step 4)."""
    law = "directed" if settings["source_degree"] else "isotropic"
    write_json(output / LASER_DATA, dict(
        schema=LASER_DATA_SCHEMA, wavelength_nm=[wavelength_nm],
        kernel_settings=settings,
        note=f"{law} flash: scattered light at the first entry into the glass sphere"))


def check_written_table(model, *, output: Path, wavelength_nm: float, omega_per_ns: np.ndarray,
                        source_degree: int = 0) -> None:
    """Find the table as a user would and check what it declares (step 5).

    The kernel is made from ``laser-data.json`` alone. The table found under
    its key must have the source degree asked for and the receiver contract of that
    kernel. The kernel is then built for the wavelength with the table
    required: this proves that the declared settings load it, and writes
    ``cache-manifest.json``. ``ge2=False``: the order >= 2 pack that
    ``TransportKernel.build`` can prepare from the tables is a separate
    product and is not part of this output.

    Raises
    ------
    SystemExit
        If the degree or the contract differ.
    """
    check = flash_kernel(model, output=output, omega_per_ns=omega_per_ns, settings=None)
    cache = check.directional_cache_for(wavelength_nm)
    if cache.degree != source_degree or not check.receiver_matches(cache.receiver_contract):
        raise SystemExit("the written table does not match the declared laser settings")
    check.build(wavelengths_nm=[wavelength_nm], ge2=False)


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    """Read the command line."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", type=Path, required=True, help="serialized model (.npz)")
    parser.add_argument("--settings", type=Path, required=True,
                        help="shower-data.json of a glass bundle (receiver numerics)")
    parser.add_argument("--output", type=Path, required=True, help="directory of the table")
    parser.add_argument("--wavelength", type=float, default=DEFAULT_WAVELENGTH_NM,
                        help="wavelength of the line, nm")
    parser.add_argument("--source-degree", type=int, default=0, metavar="L",
                        help="last harmonic of the angular law of the source: 0 for an isotropic flash, "
                             "64 for a laser with a diffuser (lighthit.DirectedFlash)")
    parser.add_argument("--angular-extrapolation", action="store_true",
                        help="glass vertex from two numbers of angular pairs, also if the bundle was built without: "
                             "smaller error of the orders >= 2 for a near OM that looks away from the flash; "
                             "2.6 times the time, up to 6.5 GB per process")
    parser.add_argument("--frequencies", type=int,
                        help=f"table frequencies on [0, 1.2] /ns (default {DEFAULT_FREQUENCIES}, uniform; "
                             f"{DIRECTED_FREQUENCIES}, dense at zero, with --source-degree)")
    parser.add_argument("--max-radius", type=float, metavar="M",
                        help="largest distance from a flash to an OM, m (default: from the centre of the array "
                             "to its farthest OM); needed for a flash away from the centre")
    parser.add_argument("--jobs", type=int, default=1, help="worker processes")
    parser.add_argument("--frequency-block", type=int, default=DEFAULT_FREQUENCY_BLOCK,
                        help="frequencies per checkpointed block")
    parser.add_argument("--keep-blocks", action="store_true", help="keep the frequency blocks after the build")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Build the table named on the command line (steps 1 to 5 of the module docstring)."""
    args = parse_arguments(argv)
    began = perf_counter()
    # 1. model and receiver settings
    model = lh.load_model(args.model)
    settings = dict(receiver_settings(args.settings), source_degree=args.source_degree)
    if args.angular_extrapolation:
        settings["receiver_vertex"] = replace(ReceiverVertexConfig(**settings["receiver_vertex"]),
                                              angular_extrapolation=True).record()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # 2. the kernel of the flash and the name of its table
    directed = args.source_degree > 0
    frequencies = args.frequencies or (DIRECTED_FREQUENCIES if directed else DEFAULT_FREQUENCIES)
    dense_at_zero = directed and frequencies > 1
    omega_per_ns = table_frequencies(frequencies) if dense_at_zero else frequency_grid(frequencies)
    kernel = flash_kernel(model, output=output, omega_per_ns=omega_per_ns, settings=settings,
                          max_radius_m=args.max_radius)
    wavelength_nm = float(args.wavelength)
    target = kernel.table_path("directional", kernel.directional_cache_key(wavelength_nm))
    # 3. the table, if it is not there yet
    bank = output / ".bank"
    if not target.is_file():
        build_table(kernel, wavelength_nm=wavelength_nm, target=target, bank=bank, jobs=args.jobs,
                    frequency_block=args.frequency_block, began=began)
        write_build_record(kernel, output=output, wavelength_nm=wavelength_nm, target=target,
                           args=args, wall_seconds=perf_counter() - began)
        if not args.keep_blocks:
            shutil.rmtree(bank)
    # 4. the manifest that selects the table. It declares the range of
    # distances, so that the table also serves a subset of the OMs, and a
    # frequency grid other than the default.
    settings = dict(settings, radial_range_m=list(kernel.config.radial_range_m),
                    k_panel_per_m=kernel.config.k_panel_per_m)
    if directed or frequencies != DEFAULT_FREQUENCIES:
        settings = dict(settings, omega_per_ns=omega_per_ns.tolist())
    if dense_at_zero:
        settings = dict(settings, readout_omega_per_ns=READOUT_PER_NS.tolist())
    write_laser_manifest(output, wavelength_nm=wavelength_nm, settings=settings)
    # 5. the table must now be found under the settings the manifest declares
    check_written_table(model, output=output, wavelength_nm=wavelength_nm, omega_per_ns=omega_per_ns,
                        source_degree=args.source_degree)
    report_line(json.dumps(dict(finished=True, table=str(target),
                                seconds=round(perf_counter() - began, 1))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
