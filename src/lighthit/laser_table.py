r"""Glass table of a monochromatic calibration flash (``lighthit-laser-table``).

Why
---
Prepare the scattered response of one laser line to a spherical receiver. A
calibration flash is compared with the same optical modules as showers and
muons, so its scattered light has to be counted at the same glass sphere. The
flash is isotropic and has one wavelength: of the directional table of the
shower routes it needs only source degree 0 at one wavelength, which is a
small table that this command builds on its own.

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
harmonics reach an OM at 3 m only through large wavenumbers, so this table is
integrated up to 24 1/m instead of 8.

The spectrum relative to the first possible arrival is smooth, so 65
frequencies crowded at zero (:func:`lighthit.readout.table_frequencies`) carry
the time bins. The cost of a table grows with their number.

The frequency blocks are built in worker processes and checkpointed: repeat
the same command to resume. The output directory receives

* ``directional-<key>.npz``  the table under the key the laser kernel asks for;
* ``laser-data.json``        the kernel settings that select it (read by
  ``lighthit.event.laser_config``);
* ``cache-manifest.json``    the list of the tables of the directory with
  their keys, written by the cache layer of the kernel (``lighthit.cache``);
* ``build.json``             wall time, workers and the receiver contract.

Example::

    lighthit-laser-table \
        --model MODEL.npz --settings DATA/tables/shower-data.json \
        --output OUT/laser-glass-532 --wavelength 532 --jobs 3

Notation
--------
================================  =====================  ==============================================================
symbol                            code                   unit and meaning
================================  =====================  ==============================================================
:math:`l`                         ``source_degree``      1; 0 for the isotropic flash, 64 for a laser with a diffuser
:math:`\lambda`                   ``acceptance_degree``  1; acceptance degree, 0 to ``acceptance_degree``
:math:`t_{l\lambda m}(r,\omega)`  the directional table  see ``lighthit.directional``; :math:`m` is the azimuthal order
:math:`r`                         ``radial_range_m``     m; separation between source and glass centre
:math:`\omega`                    ``omega_per_ns``       1/ns; angular frequency
wavelength of the line            ``wavelength_nm``      nm
================================  =====================  ==============================================================

The radius r is the separation
between source and glass centre and omega is the angular frequency. The
letter lambda is the acceptance degree here; the wavelength of the line is
always written ``wavelength_nm``.

Method
------
1. Read the serialized model and the receiver settings from the shower
   manifest (:func:`receiver_settings`).
2. Make the kernel of the flash (:func:`flash_kernel`) on the frequencies
   :math:`\omega_j` of :func:`frequency_grid`; it names the table
   ``directional-<key>.npz``.
3. If the table is missing, use
   ``lighthit.receiver_bank.prepare_receiver_bank`` to build the frequency
   blocks (:func:`build_table`) and publish ``directional-<key>.npz`` and
   ``build.json``.
4. Publish ``laser-data.json`` (:func:`write_laser_manifest`).
5. Reload with the declared laser configuration and check the source degree
   and the receiver contract (:func:`check_written_table`). Building the
   kernel on that directory with ``cache_policy="require"`` also writes
   ``cache-manifest.json``.

``docs/use/04-laser.md`` gives the measured times.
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
from lighthit._atomic import report_line, write_json
from lighthit.cache import CacheGrid
from lighthit.event import LASER_DATA, LASER_DATA_SCHEMA, laser_config
from lighthit.readout import READOUT_PER_NS, table_frequencies
from lighthit.receiver import SphereSurface
from lighthit.receiver_bank import prepare_receiver_bank
from lighthit.receiver_vertex import ReceiverVertexConfig

#: Default number of frequencies. Cut from a table of 321 equal steps to these 65,
#: the 5 ns bins of an isotropic flash move by at most 1.4e-4 of the charge of an
#: OM at 3 m that looks away, by less than 2e-5 from 10 m on (half the sum of the
#: absolute differences; orders 1 and >= 2, synthetic water, 450 nm).
DEFAULT_FREQUENCIES = 65

#: Default wavelength, nm: the 532 nm flash of ``docs/event-and-laser.md``.
DEFAULT_WAVELENGTH_NM = 532.0

#: Default frequencies per block: the default ``frequency_block`` of
#: ``lighthit.receiver_bank.prepare_receiver_bank``.
DEFAULT_FREQUENCY_BLOCK = 8

#: Name under which ``prepare_receiver_bank`` leaves the table of the first
#: (here the only) band in the bank directory.
BANK_FIRST_BAND = "directional-band-000.npz"


def receiver_settings(path: str | Path, *, source_degree: int = 0) -> dict:
    """Scattering degree and vertex numerics of a glass bundle manifest (step 1).

    Parameters
    ----------
    path : str or Path
        ``shower-data.json`` of a glass bundle.
    source_degree : int
        Last harmonic of the angular law of the source; the isotropic flash has
        only :math:`l = 0`.

    Returns
    -------
    dict
        ``scattering_degree`` and ``receiver_vertex`` of the manifest and
        ``source_degree``; a source with harmonics also takes
        ``k_max_per_m`` (:data:`lighthit.event.DIRECTED_K_MAX_PER_M`).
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
        return flash_receiver_settings(path, source_degree=source_degree)
    except ValueError as error:
        raise SystemExit(str(error)) from None


def frequency_grid(frequencies: int) -> np.ndarray:
    r"""Table frequencies :math:`\omega_j` (step 2).

    Parameters
    ----------
    frequencies : int
        The number of frequencies.

    Returns
    -------
    (J,) array
        1/ns, dense at zero (:func:`lighthit.readout.table_frequencies`). One
        frequency gives :math:`\omega = 0`, the time-integrated table.

    Examples
    --------
    >>> grid = frequency_grid(65)
    >>> float(grid[0]), float(grid[-1])
    (0.0, 1.2)
    >>> frequency_grid(1).tolist()
    [0.0]
    """
    return table_frequencies(frequencies) if frequencies > 1 else np.zeros(1)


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


def declared_settings(config: "lh.KernelConfig", settings: dict) -> dict:
    """The settings of ``laser-data.json``: those of the receiver and the grids of the table (step 4).

    With the range of distances declared, the table also serves a subset of the
    OMs. The readout needs equal steps in frequency, finer than those of the
    table; a table of one frequency has no time bins and no readout.

    Example
    -------
    >>> config = lh.KernelConfig(omega_per_ns=frequency_grid(1), radial_range_m=(3., 300.))
    >>> declared = declared_settings(config, dict(source_degree=0))
    >>> declared["source_degree"], declared["radial_range_m"], "readout_omega_per_ns" in declared
    (0, [3.0, 300.0], False)
    """
    declared = dict(settings, radial_range_m=list(config.radial_range_m), k_panel_per_m=config.k_panel_per_m,
                    omega_per_ns=config.omega_per_ns.tolist())
    if len(config.omega_per_ns) > 1:
        declared["readout_omega_per_ns"] = READOUT_PER_NS.tolist()
    return declared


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
    parser = argparse.ArgumentParser(
        prog="lighthit-laser-table", description="Build the table of the scattered light of one laser line.")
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
                        help="only for a bundle built before 0.4.0a5, whose glass vertex has the exterior solve: "
                             "the vertex from two numbers of angular pairs; 2.6 times the time, "
                             "up to 6.5 GB per process")
    parser.add_argument("--frequencies", type=int, default=DEFAULT_FREQUENCIES,
                        help=f"table frequencies on [0, 1.2] /ns, dense at zero (default {DEFAULT_FREQUENCIES}); "
                             "1 gives the charge without the time bins")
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
    settings = receiver_settings(args.settings, source_degree=args.source_degree)
    if args.angular_extrapolation:
        vertex = ReceiverVertexConfig.from_record(settings["receiver_vertex"])
        if not vertex.later_return:
            raise ValueError("--angular-extrapolation: the bundle leaves out the exterior solve, "
                             "there is nothing to extrapolate")
        settings["receiver_vertex"] = replace(vertex, angular_extrapolation=True).record()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # 2. the kernel of the flash and the name of its table
    omega_per_ns = frequency_grid(args.frequencies)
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
    # 4. the manifest that selects the table
    write_laser_manifest(output, wavelength_nm=wavelength_nm, settings=declared_settings(kernel.config, settings))
    # 5. the table must now be found under the settings the manifest declares
    check_written_table(model, output=output, wavelength_nm=wavelength_nm, omega_per_ns=omega_per_ns,
                        source_degree=args.source_degree)
    report_line(json.dumps(dict(finished=True, table=str(target),
                                seconds=round(perf_counter() - began, 1))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
