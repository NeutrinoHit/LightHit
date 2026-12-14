"""Checkpointed wavelength/frequency preparation of finite receiver kernels.

Only table construction runs in workers. Joined tables retain the ordinary
directional layout used by prepared kernels and spectral folds at runtime.
An incomplete bank has no completion manifest and never replaces input data.
"""
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
import hashlib
import json
import numpy as np
from .directional import DirectionalCache
from .cache import CacheGrid
from .receiver import SphereSurface
from .receiver_vertex import ReceiverVertexConfig
from .green import SolverSettings
from .medium import Medium


def _block(options):
    output=Path(options['output'])
    sidecar=output.with_suffix('.json')
    signature=options['signature']
    if output.exists() and sidecar.exists():
        if json.loads(sidecar.read_text()).get('signature')==signature:
            cache=DirectionalCache.load(output)
            if np.array_equal(cache.grid.omega_per_ns,options['omega']):
                return str(output)
    reuse=None
    if options.get('reuse'):
        record=options['reuse']
        path=Path(record['file'])
        meta=path.with_suffix('.json')
        if path.is_file() and meta.is_file() and json.loads(meta.read_text()).get('signature')==record['signature']:
            reuse=DirectionalCache.load(path)
    cache = DirectionalCache.build(
        medium=Medium(**options['medium']), settings=SolverSettings(**options['settings']),
        grid=CacheGrid(np.asarray(options['radii']), np.asarray(options['omega'])),
        acceptance_degree=options['acceptance_degree'],
        receiver_surface=SphereSurface(options['radius']),
        receiver_config=ReceiverVertexConfig(**options['vertex']),
        angular_backend='numba', radial_phase='flight', reuse_receiver_cache=reuse,
    )
    if reuse is not None:
        cache.timings_s['reused_cache_sha256']=hashlib.sha256(Path(options['reuse']['file']).read_bytes()).hexdigest()
    output.parent.mkdir(parents=True,exist_ok=True)
    temporary=output.with_suffix('.tmp.npz')
    cache.save(temporary)
    temporary.replace(output)
    sidecar.write_text(json.dumps(dict(signature=signature))+'\n')
    return str(output)


def prepare_receiver_bank(
    media: Iterable[Medium], settings: SolverSettings, grid: CacheGrid,
    surface: SphereSurface, acceptance_degree: int, output: str | Path, *,
    config: ReceiverVertexConfig | None = None, jobs: int = 1,
    frequency_block: int = 8, progress: Callable[[int, int], None] | None = None,
    reuse_directory: str | Path | None = None,
) -> dict:
    """Build bands in bounded frequency blocks; safely resume matching blocks.

    Resume keys include coefficients, radius, all resolutions and the physical
    builder sources. The calling process alone joins bands and publishes
    the manifest.

    Parameters
    ----------
    media : iterable of Medium
        Discrete bands in the order in which they should be published.
    settings, grid, surface : SolverSettings, CacheGrid, SphereSurface
        Transport solver settings, radial and frequency grid, and a scalar
        glass radius shared by all bands.
    acceptance_degree : int
        Highest receiver angular moment to compute.
    output : path
        New or incomplete bank directory.
    config : ReceiverVertexConfig, optional
        Resolutions of the first-entry boundary integrals.
    jobs, frequency_block : int
        Positive process count and maximum frequencies per block.
    progress : callable, optional
        Receives the completed and total block counts.
    reuse_directory : path, optional
        Preparation with a lower acceptance degree and otherwise matching
        contracts. Its compatible blocks supply the lower angular moments.

    Returns
    -------
    dict
        Completion manifest with each wavelength's file and SHA256.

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


@dataclass(frozen=True)
class _FrequencyBlock:
    band: int
    options: dict


def _validate_inputs(media, surface, *, jobs, frequency_block):
    if not isinstance(surface,SphereSurface) or surface.radius_m.ndim!=0:
        raise ValueError('one explicit sphere radius required')
    for name,value in [('jobs',jobs),('frequency_block',frequency_block)]:
        if isinstance(value,(bool,np.bool_)) or not isinstance(value,(int,np.integer)) or value<1:
            raise ValueError(f'{name} must be a positive integer')
    media=tuple(media)
    if not media:
        raise ValueError('at least one wavelength required')
    if len({m.wavelength_nm for m in media})!=len(media):
        raise ValueError('bank wavelengths must be distinct')
    return media


def _reuse_manifest(reuse_directory, acceptance_degree):
    if reuse_directory is None:
        return None
    reusable=json.loads((reuse_directory/'preparation.json').read_text())
    if (reusable.get('schema')!='lighthit/receiver-bank-preparation/1'
                or not 0<=reusable['acceptance_degree']<acceptance_degree):
        raise ValueError('reuse requires a recorded lower receiver degree')
    return reusable


def _builder_digest() -> str:
    from . import receiver_adjoint, receiver_vertex, directional, receiver_first, _receiver_first_numba
    digest=hashlib.sha256(Path(__file__).read_bytes())
    for m in (receiver_adjoint,receiver_vertex,directional,receiver_first,_receiver_first_numba):
        digest.update(Path(m.__file__).read_bytes())
    return digest.hexdigest()


def _frequency_blocks(*, media, settings, grid, surface, acceptance_degree,
                      output, config, frequency_block, builder,
                      reuse_directory, reusable):
    for lo in range(0,len(grid.omega_per_ns),frequency_block):
        for band,medium in enumerate(media):
            options=dict(medium=asdict(medium),settings=asdict(settings),radii=grid.radii_m.tolist(),
                omega=grid.omega_per_ns[lo:lo+frequency_block].tolist(),acceptance_degree=int(acceptance_degree),
                radius=float(surface.radius_m),vertex=asdict(config),builder_sha256=builder)
            signature=hashlib.sha256(json.dumps(options,sort_keys=True).encode()).hexdigest()
            if reusable is not None:
                old=dict(options,acceptance_degree=reusable['acceptance_degree'],builder_sha256=reusable['builder_sha256'])
                options['reuse']=dict(signature=hashlib.sha256(json.dumps(old,sort_keys=True).encode()).hexdigest(),
                    file=str(reuse_directory/'blocks'/f'band-{band:03d}'/f'omega-{lo:04d}.npz'))
            options.update(signature=signature,output=str(output/'blocks'/f'band-{band:03d}'/f'omega-{lo:04d}.npz'))
            yield _FrequencyBlock(band=band, options=options)


def _solve_blocks(blocks, *, jobs, progress):
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context

    complete=0
    def finished():
        nonlocal complete
        complete+=1
        if progress is not None:
            progress(complete,len(blocks))
    if jobs==1:
        for block in blocks:
            _block(block.options)
            finished()
    else:
        with ProcessPoolExecutor(max_workers=jobs,mp_context=get_context('spawn')) as pool:
            futures=[pool.submit(_block, block.options) for block in blocks]
            for f in as_completed(futures):
                f.result()
                finished()


def _join_bands(*, blocks, media, grid, settings, output, builder):
    entries=[]
    for band,medium in enumerate(media):
        parts=[DirectionalCache.load(block.options['output']) for block in blocks
               if block.band == band]
        first=parts[0]
        joined = DirectionalCache(
            grid=grid, medium=medium, settings=settings, table=first.table,
            coefficients=np.concatenate([part.coefficients for part in parts], axis=0),
            timings_s=dict(blocks=len(parts), builder_sha256=builder),
            angular_backend='numba', radial_phase='flight',
            receiver_contract=first.receiver_contract,
        )
        path=output/f'directional-band-{band:03d}.npz'
        temporary=path.with_suffix('.tmp.npz')
        joined.save(temporary)
        temporary.replace(path)
        entries.append(dict(wavelength_nm=medium.wavelength_nm,file=path.name,
                            sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    metadata=dict(schema='lighthit/first-entry-receiver-bank/1',bands=entries,builder_sha256=builder,
        receiver_contract=first.receiver_contract,settings=asdict(settings),convergence_verified=False)
    (output/'manifest.json').write_text(json.dumps(metadata,indent=2)+'\n')
    return metadata
