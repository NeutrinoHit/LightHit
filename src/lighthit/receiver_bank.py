r"""Receiver bank: the first-entry tables of a glass sphere for every wavelength band.

Why
---
The light counted by an optical module with a glass sphere of radius
:math:`R` is the light at its *first entry* into the sphere. Its transport is
tabulated once per wavelength band :math:`\lambda_b` as a
:class:`lighthit.directional.DirectionalCache` on the shared grid of radii
:math:`r_i` and frequencies :math:`\omega_j`. A *receiver bank* is the set of
these tables, one file per band, with a manifest that names them.

The frequencies of one table are independent of each other, so the table is
built in blocks of consecutive :math:`\omega_j`. Each finished block is a
file with a signature; a build that was interrupted is started again with the
same arguments and solves only the blocks that are missing. A bank without a
manifest is incomplete, and a complete bank is never overwritten.

Notation
--------
======================  =========================  ============================================
symbol                  code                       meaning
======================  =========================  ============================================
:math:`\lambda_b`       ``medium.wavelength_nm``   wavelength of band :math:`b`, nm
:math:`r_i`             ``grid.radii_m``           source-receiver distances, m
:math:`\omega_j`        ``grid.omega_per_ns``      frequencies of the time transform, 1/ns
:math:`R`               ``surface.radius_m``       radius of the glass sphere, m
:math:`L_A`             ``acceptance_degree``      highest angular moment of the receiver
:math:`B`               ``frequency_block``        frequencies in one block
:math:`C_b(\omega_j)`   ``coefficients``           table of band :math:`b`; axis 0 is :math:`j`
======================  =========================  ============================================

Method
------
1. Blocks. The frequency axis is cut into consecutive blocks
   :math:`j \in [j_0, j_0 + B)`, :math:`j_0 = 0, B, 2B, \dots`, the same for
   every band. A block is described by its options (medium of the band,
   solver settings, :math:`r_i`, its :math:`\omega_j`, :math:`L_A`, :math:`R`,
   the numerics of the glass vertex and the digest of the builder sources);
   the SHA256 of these options is the signature of the block.

2. Solve. Each block whose file is absent, or carries another signature, is
   solved by :meth:`lighthit.directional.DirectionalCache.build`, in this
   process or in separate processes. With a bank of a lower :math:`L_A` at hand
   the block copies the lower angular moments from the matching block of that
   bank and computes only the higher ones.

3. Join. For each band the blocks are concatenated along the frequency axis in
   the order of step 1, which is the order of the grid:

   .. math::
       C_b = \big[\,C_b(\omega_0 \dots \omega_{B-1}),\;
                    C_b(\omega_B \dots \omega_{2B-1}),\; \dots\big] .

   The joined table has the layout of a table built in one piece. The
   manifest with the file and SHA256 of every band is written last.

The construction and its figures are described in
``docs/build-receiver-bundle.md``; the physics of the first entry in
``docs/receiver-first-entry.md``.
"""
from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json

import numpy as np

from .cache import CacheGrid
from .directional import DirectionalCache
from .green import SolverSettings
from .medium import Medium
from .receiver import SphereSurface
from .receiver_vertex import ReceiverVertexConfig

#: Schema of the completion manifest ``manifest.json`` of a bank.
BANK_SCHEMA = "lighthit/first-entry-receiver-bank/1"

#: Schema of ``preparation.json``, the record of a bank whose lower angular
#: moments may be reused (written by ``tools/tables/build_glass_laser.py``).
PREPARATION_SCHEMA = "lighthit/receiver-bank-preparation/1"

#: Angular solver of every block: the compiled one. The joined table records
#: the same name, so it equals a table built in one piece with this backend.
ANGULAR_BACKEND = "numba"

#: Radial phase of every block: the flight phase :math:`e^{i\omega r n_g/c}`
#: is removed from the coefficients, as the spectral folds of the runtime
#: expect (see :meth:`lighthit.directional.DirectionalCache.coefficients_at`).
RADIAL_PHASE = "flight"

#: Modules whose source defines a first-entry table, besides this one. Their
#: SHA256 enters the signature of every block (:func:`_builder_digest`).
BUILDER_MODULES = ("receiver_adjoint", "receiver_vertex", "directional",
                   "receiver_first", "_receiver_first_numba")


@dataclass(frozen=True)
class _FrequencyBlock:
    """One block of consecutive frequencies of one band (method, step 1).

    Attributes
    ----------
    band : int
        Index :math:`b` of the wavelength band, in the order of ``media``.
    options : dict
        What the block is built from. It contains only numbers, strings and
        lists, so it goes to another process and into the signature as it is:

        =================================  ==================================================
        key                                meaning
        =================================  ==================================================
        ``medium``                         fields of the :class:`Medium` of the band
        ``settings``                       fields of the :class:`SolverSettings`
        ``radii``                          :math:`r_i`, m
        ``omega``                          the :math:`\\omega_j` of this block, 1/ns
        ``acceptance_degree`` :math:`L_A`
        ``radius``                         :math:`R`, m
        ``vertex``                         fields of the :class:`ReceiverVertexConfig`
        ``builder_sha256``                 digest of the builder sources
        ``signature``                      SHA256 of the keys above
        ``output``                         file of the block
        ``reuse``                          optional: ``signature`` and ``file`` of the same
                                           block in a bank of lower :math:`L_A`
        =================================  ==================================================
    """
    band: int
    options: dict


def prepare_receiver_bank(
    media: Iterable[Medium], settings: SolverSettings, grid: CacheGrid,
    surface: SphereSurface, acceptance_degree: int, output: str | Path, *,
    config: ReceiverVertexConfig | None = None, jobs: int = 1,
    frequency_block: int = 8, progress: Callable[[int, int], None] | None = None,
    reuse_directory: str | Path | None = None,
) -> dict:
    """First-entry tables of a glass sphere for every wavelength band, built block by block over the frequencies.

    The three steps of the module docstring. A block is solved unless its file
    exists with the same signature. The signature hashes the medium of the
    band, the solver settings, the radii, the frequencies of the block, the
    glass radius, the acceptance degree, the numerics of the glass vertex and
    the source of the builder modules. Blocks may be solved in separate
    processes; this process alone joins them and writes the manifest.

    Parameters
    ----------
    media : iterable of Medium
        Wavelength bands in the order in which they are published. Their
        wavelengths are distinct.
    settings : SolverSettings
        Settings of the transport solver, shared by all bands.
    grid : CacheGrid
        Radii :math:`r_i` (m) and frequencies :math:`\\omega_j` (1/ns), shared
        by all bands.
    surface : SphereSurface
        Glass sphere with one radius :math:`R` (m), shared by all bands.
    acceptance_degree : int
        Highest angular moment :math:`L_A` of the receiver.
    output : path
        Directory of the bank: new, or left incomplete by an earlier call.
    config : ReceiverVertexConfig, optional
        Numerics of the first-entry boundary integrals; the defaults if
        omitted.
    jobs : int
        Number of processes that solve blocks, at least 1.
    frequency_block : int
        Frequencies :math:`B` in one block, at least 1. A smaller block loses
        less work on an interruption.
    progress : callable, optional
        ``progress(done, total)`` after each block.
    reuse_directory : path, optional
        A bank prepared with a lower acceptance degree and otherwise the same
        arguments. Its matching blocks supply the lower angular moments.

    Returns
    -------
    dict
        The manifest, also written to ``output/manifest.json``:

        ``schema``
            :data:`BANK_SCHEMA`.
        ``bands``
            One entry per band, in the order of ``media``: ``wavelength_nm``,
            ``file`` (name inside ``output``) and ``sha256`` of the file.
        ``builder_sha256``
            Digest of the builder sources.
        ``receiver_contract``
            The glass boundary of the tables (radius, vertex numerics,
            scattering degree), as recorded by the blocks.
        ``settings``
            Fields of ``settings``.
        ``convergence_verified``
            Always ``False`` here: this function does not compare the tables
            with a finer resolution.

    Raises
    ------
    ValueError
        No band, a repeated wavelength, a non-scalar glass radius, ``jobs``
        or ``frequency_block`` below 1, or a ``reuse_directory`` whose
        recorded degree is not lower than ``acceptance_degree``.
    FileExistsError
        ``output`` already holds a manifest.

    Notes
    -----
    The joined table stores its number of blocks and the builder digest in
    ``timings_s`` of the :class:`DirectionalCache`, next to the times.

    Examples
    --------
    A repeated band would make the manifest ambiguous.

    >>> from lighthit.medium import synthetic_medium
    >>> medium = synthetic_medium()
    >>> grid = CacheGrid(np.array([2., 4.]), np.array([0.]))
    >>> prepare_receiver_bank(
    ...     media=[medium, medium], settings=SolverSettings(), grid=grid,
    ...     surface=SphereSurface(1.), acceptance_degree=0, output="bank",
    ... )
    Traceback (most recent call last):
        ...
    ValueError: bank wavelengths must be distinct

    Five frequencies in blocks of two are cut after the second and the fourth
    (method, step 1):

    >>> [list(block) for block in _block_ranges(frequencies=5, frequency_block=2)]
    [[0, 1], [2, 3], [4]]
    """
    config = config or ReceiverVertexConfig()
    output = Path(output)
    bands = _validate_inputs(media, surface, jobs=jobs, frequency_block=frequency_block)
    reuse_path = Path(reuse_directory) if reuse_directory is not None else None
    reusable = _reuse_manifest(reuse_path, acceptance_degree)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'manifest.json').exists():
        raise FileExistsError('completed receiver bank already exists')

    # 1. Divide the same frequency axis into contiguous blocks for each band.
    builder = _builder_digest()
    blocks = list(_frequency_blocks(
        media=bands, settings=settings, grid=grid, surface=surface,
        acceptance_degree=acceptance_degree, output=output, config=config,
        frequency_block=frequency_block, builder=builder,
        reuse_directory=reuse_path, reusable=reusable,
    ))

    # 2. Solve transport to first entry for the missing blocks.
    _solve_blocks(blocks, jobs=jobs, progress=progress)

    # 3. Join frequencies in grid order and publish a band manifest.
    return _join_bands(blocks=blocks, media=bands, grid=grid, settings=settings,
                       output=output, builder=builder)


# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

def _validate_inputs(media: Iterable[Medium], surface: SphereSurface, *,
                     jobs: int, frequency_block: int) -> tuple[Medium, ...]:
    """The bands as a tuple, after the checks listed under Raises of :func:`prepare_receiver_bank`."""
    if not isinstance(surface, SphereSurface) or surface.radius_m.ndim != 0:
        raise ValueError('one explicit sphere radius required')
    for name, value in [('jobs', jobs), ('frequency_block', frequency_block)]:
        is_integer = (isinstance(value, (int, np.integer))
                      and not isinstance(value, (bool, np.bool_)))
        if not is_integer or value < 1:
            raise ValueError(f'{name} must be a positive integer')
    media = tuple(media)
    if not media:
        raise ValueError('at least one wavelength required')
    if len({medium.wavelength_nm for medium in media}) != len(media):
        raise ValueError('bank wavelengths must be distinct')
    return media


def _reuse_manifest(reuse_directory: Path | None, acceptance_degree: int) -> dict | None:
    """The ``preparation.json`` of a bank of lower :math:`L_A`, or ``None`` without such a bank.

    The record must carry :data:`PREPARATION_SCHEMA` and an acceptance degree
    in :math:`[0, L_A)`: only lower angular moments can be copied.
    """
    if reuse_directory is None:
        return None
    reusable = json.loads((reuse_directory / 'preparation.json').read_text())
    if (reusable.get('schema') != PREPARATION_SCHEMA
            or not 0 <= reusable['acceptance_degree'] < acceptance_degree):
        raise ValueError('reuse requires a recorded lower receiver degree')
    return reusable


# ---------------------------------------------------------------------------
# Step 1: blocks and their signatures
# ---------------------------------------------------------------------------

def _builder_digest() -> str:
    """SHA256 of the source of this module and of :data:`BUILDER_MODULES`.

    These modules define the first-entry tables; a change in any of them
    changes the signature of every block, so no stored block is taken for a
    current one.
    """
    from importlib import import_module

    digest = hashlib.sha256(Path(__file__).read_bytes())
    for name in BUILDER_MODULES:
        module = import_module(f'.{name}', package=__package__)
        digest.update(Path(module.__file__).read_bytes())
    return digest.hexdigest()


def _signature(options: dict) -> str:
    """SHA256 of the options of a block, written as JSON with sorted keys."""
    return hashlib.sha256(json.dumps(options, sort_keys=True).encode()).hexdigest()


def _block_ranges(*, frequencies: int, frequency_block: int) -> Iterator[range]:
    """Indices :math:`j` of each block: :math:`[0, B), [B, 2B), \\dots` up to the number of frequencies."""
    for first_omega_index in range(0, frequencies, frequency_block):
        yield range(first_omega_index, min(first_omega_index + frequency_block, frequencies))


def _block_file(directory: Path, *, band: int, first_omega_index: int) -> Path:
    """File of a block inside a bank: ``blocks/band-BBB/omega-JJJJ.npz``, :math:`J = j_0`."""
    return directory / 'blocks' / f'band-{band:03d}' / f'omega-{first_omega_index:04d}.npz'


def _frequency_blocks(*, media: tuple[Medium, ...], settings: SolverSettings, grid: CacheGrid,
                      surface: SphereSurface, acceptance_degree: int, output: Path,
                      config: ReceiverVertexConfig, frequency_block: int, builder: str,
                      reuse_directory: Path | None, reusable: dict | None,
                      ) -> Iterator[_FrequencyBlock]:
    """The blocks of every band, in increasing frequency (method, step 1).

    For each range of frequencies one block per band is given. Within a band
    the blocks therefore come in the order of the grid, which step 3 relies
    on. With a bank of lower :math:`L_A` the block also records the signature
    which the same block has in that bank: the same options with the lower
    degree and the builder digest of that bank.
    """
    for indices in _block_ranges(frequencies=len(grid.omega_per_ns),
                                 frequency_block=frequency_block):
        first_omega_index = indices.start
        for band, medium in enumerate(media):
            options = dict(
                medium=medium.record(), settings=asdict(settings),
                radii=grid.radii_m.tolist(),
                omega=grid.omega_per_ns[indices.start:indices.stop].tolist(),
                acceptance_degree=int(acceptance_degree),
                radius=float(surface.radius_m), vertex=config.record(),
                builder_sha256=builder,
            )
            signature = _signature(options)
            if reusable is not None:
                lower_degree_options = dict(
                    options, acceptance_degree=reusable['acceptance_degree'],
                    builder_sha256=reusable['builder_sha256'],
                )
                options['reuse'] = dict(
                    signature=_signature(lower_degree_options),
                    file=str(_block_file(reuse_directory, band=band,
                                         first_omega_index=first_omega_index)),
                )
            options.update(
                signature=signature,
                output=str(_block_file(output, band=band,
                                       first_omega_index=first_omega_index)),
            )
            yield _FrequencyBlock(band=band, options=options)


# ---------------------------------------------------------------------------
# Step 2: solve the missing blocks
# ---------------------------------------------------------------------------

def _has_signature(path: Path, signature: str) -> bool:
    """Whether the table ``path`` exists and its sidecar ``.json`` records this signature."""
    sidecar = path.with_suffix('.json')
    if not (path.is_file() and sidecar.is_file()):
        return False
    return json.loads(sidecar.read_text()).get('signature') == signature


def _is_complete(options: dict) -> bool:
    """Whether the file of the block exists with its signature and its frequencies."""
    output = Path(options['output'])
    if not _has_signature(output, options['signature']):
        return False
    stored = DirectionalCache.load(output)
    return np.array_equal(stored.grid.omega_per_ns, options['omega'])


def _lower_degree_block(options: dict) -> DirectionalCache | None:
    """The same block from the bank of lower :math:`L_A`, if it is recorded and its signature matches."""
    record = options.get('reuse')
    if not record:
        return None
    path = Path(record['file'])
    if not _has_signature(path, record['signature']):
        return None
    return DirectionalCache.load(path)


def _save_atomically(cache: DirectionalCache, path: Path) -> None:
    """Write the table to ``path`` through a temporary file, so a partial file never has the final name."""
    temporary = path.with_suffix('.tmp.npz')
    cache.save(temporary)
    temporary.replace(path)


def _solve_frequency_block(options: dict) -> str:
    """Solve the transport to the first entry for one block and store it (method, step 2).

    Parameters
    ----------
    options : dict
        Options of the block, see :class:`_FrequencyBlock`.

    Returns
    -------
    str
        File of the block. A complete block is returned as it is.
    """
    output = Path(options['output'])
    if _is_complete(options):
        return str(output)

    lower_degree = _lower_degree_block(options)
    cache = DirectionalCache.build(
        medium=Medium.from_record(options['medium']), settings=SolverSettings(**options['settings']),
        grid=CacheGrid(np.asarray(options['radii']), np.asarray(options['omega'])),
        acceptance_degree=options['acceptance_degree'],
        receiver_surface=SphereSurface(options['radius']),
        receiver_config=ReceiverVertexConfig(**options['vertex']),
        angular_backend=ANGULAR_BACKEND, radial_phase=RADIAL_PHASE,
        reuse_receiver_cache=lower_degree,
    )
    if lower_degree is not None:
        reused_file = Path(options['reuse']['file'])
        cache.timings_s['reused_cache_sha256'] = hashlib.sha256(reused_file.read_bytes()).hexdigest()

    output.parent.mkdir(parents=True, exist_ok=True)
    _save_atomically(cache, output)
    sidecar = output.with_suffix('.json')
    sidecar.write_text(json.dumps(dict(signature=options['signature'])) + '\n')
    return str(output)


def _solve_blocks(blocks: list[_FrequencyBlock], *, jobs: int,
                  progress: Callable[[int, int], None] | None) -> None:
    """Solve every block, in this process or in ``jobs`` separate processes (method, step 2).

    ``progress(done, total)`` is called after each block. An error in another process
    is raised here.
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    complete = 0

    def finished():
        nonlocal complete
        complete += 1
        if progress is not None:
            progress(complete, len(blocks))

    if jobs == 1:
        for block in blocks:
            _solve_frequency_block(block.options)
            finished()
        return
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context('spawn')) as pool:
        futures = [pool.submit(_solve_frequency_block, block.options) for block in blocks]
        for future in as_completed(futures):
            future.result()
            finished()


# ---------------------------------------------------------------------------
# Step 3: join the blocks of each band
# ---------------------------------------------------------------------------

def _join_bands(*, blocks: list[_FrequencyBlock], media: tuple[Medium, ...], grid: CacheGrid,
                settings: SolverSettings, output: Path, builder: str) -> dict:
    """One table per band from its blocks, and the manifest (method, step 3).

    The blocks of a band were generated in increasing frequency, so the
    concatenation along axis 0 restores the order of ``grid.omega_per_ns``.
    The coupling table of a band is that of its first block. All blocks of
    all bands are built with the same glass radius, vertex numerics and
    solver settings, and the receiver contract depends on nothing else; it
    is therefore required to be the same in every block, so that a stored
    block written for another glass boundary is refused instead of being
    joined under the contract of its neighbours. The contracts of all
    blocks are compared before the first band table is written, so that a
    refused late band leaves no band tables of a bank without a manifest.

    Raises
    ------
    ValueError
        A block whose receiver contract differs from that of the first block.
    """
    # every block carries the receiver contract of the first one
    contracts = [DirectionalCache.load(block.options['output']).receiver_contract for block in blocks]
    receiver_contract = contracts[0]
    if any(contract != receiver_contract for contract in contracts):
        raise ValueError('blocks of the bank differ in their receiver contract')
    entries = []
    for band, medium in enumerate(media):
        parts = [DirectionalCache.load(block.options['output']) for block in blocks
                 if block.band == band]
        first = parts[0]
        joined = DirectionalCache(
            grid=grid, medium=medium, settings=settings, table=first.table,
            coefficients=np.concatenate([part.coefficients for part in parts], axis=0),
            timings_s=dict(blocks=len(parts), builder_sha256=builder),
            angular_backend=ANGULAR_BACKEND, radial_phase=RADIAL_PHASE,
            receiver_contract=first.receiver_contract,
        )
        path = output / f'directional-band-{band:03d}.npz'
        _save_atomically(joined, path)
        entries.append(dict(wavelength_nm=medium.wavelength_nm, file=path.name,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))

    metadata = dict(
        schema=BANK_SCHEMA, bands=entries, builder_sha256=builder,
        receiver_contract=receiver_contract, settings=asdict(settings),
        convergence_verified=False,
    )
    (output / 'manifest.json').write_text(json.dumps(metadata, indent=2) + '\n')
    return metadata
