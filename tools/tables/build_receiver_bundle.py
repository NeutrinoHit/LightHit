#!/usr/bin/env python3
r"""Build a portable first-entry shower/muon cache from one serialized model.

Why
---
Prepare the complete optical input of the first-entry event routes. The
shower and muon routes read tables: the geometry of the first entry of light
into the glass, the order-1 arrival distributions, the directional transport
of the scattered light and the muon atlases built on them. Each table
depends only on the water and the OM of the model, so all of them are built
once, in a fixed order, into one directory that can be moved and checked.

Notation
--------
=====================  =========================================  ===================================  ======
symbol                 code                                       meaning                              unit
=====================  =========================================  ===================================  ======
Q1                     ``q1-*`` stages                            order 1: light scattered once
GE2                    ``ge2-*`` stages                           order :math:`\ge 2`: light
                                                                  scattered two and more times
:math:`\beta`          ``beta``                                   source speed in units of the         1
                                                                  vacuum speed of light
:math:`R`              ``glass_radius_m``                         radius of the glass sphere of        m
                                                                  the OM
:math:`r`              nodes of :func:`_grids`                    distance from the source to the      m
                                                                  OM centre
:math:`\rho`           ``PRIMARY_RADII``, ``TIME_RADII``          impact radii of the atlas rows       m
:math:`u`              (axial cells of the atlases)               axial coordinate of an atlas row     m
stage                  :class:`Stage`                             commands, their products and
                                                                  their check
bundle                 ``model/``, ``tables/``, ``bundle.json``   the output directory
=====================  =========================================  ===================================  ======

A stage name of the build record is the name of its directory (``q1-*``,
``ge2-*``). The speed :math:`\beta` of a time atlas is one of two anchors,
:math:`\beta = 1` and ``TIME_BETA_ANCHOR``.

Method
------
:func:`preparation` lists the stages; :class:`Builder` runs them in order
and records each completed stage, so that the same command resumes.

1. **Inputs** (:func:`_input_stage`). Copy the model; write the radial
   grids (:func:`_grids`) and the template of the wavelength fold.
2. **First entry** (:func:`_first_entry_stages`). Prepare first-entry
   geometry and Q1 CDFs from the model, in five stages:

   * ``q1-reference``: the order-1 tables on the radial grid;
   * ``q1-adaptive``: the adaptive order-1 atlas, a coarse subset of
     ``q1-reference`` (``AdaptiveFirstEntry``, stride 4);
   * ``geometry``: the geometry of the first entry on the radial grid;
   * ``geometry-primary``: the same geometry on the grid extended to
     :math:`\rho_{\max}\sqrt{1 + a^2}`, the farthest point of the primary
     atlas (:func:`_write_radial_grids`);
   * ``q1-bands``: the order-1 tables of each wavelength band
     (``SpectralFirstEntry``), then their time-resolved (quadratic) part.
3. **Directional transport** (:func:`_transport_stages`). Build directional
   transport with ``lighthit.receiver_bank.prepare_receiver_bank``, pack the
   stationary and time-dependent coefficients; a second bank of higher
   source degree at :math:`\omega = 0` serves the point reference.
4. **Preview** (:func:`_preview_stages`): the Monte Carlo proposal and the
   surface-preview moments.
5. **Primary atlases** (:func:`_primary_stages`): Q1 and GE2 atlases at
   :math:`\beta = 1`, the positive wavelength rule, and the charge modes in
   :math:`\beta`.
6. **Time anchors** (:func:`_time_stages`): Q1 time atlases at
   :math:`\beta = 1` and at ``TIME_BETA_ANCHOR``, their interpolation check
   and their manifest.
7. **Publication** (:func:`publish`, :func:`_prepare_bundle`). Publish
   ``shower-data.json``, ``muon-data.json`` and ``bundle.json`` only after
   component loading succeeds.

The stages are assembled in the order listed in the table builders README
(``tools/tables/README.md``). The read-only check (:func:`check`) verifies
the declared file inventory.
See the table builders README for reference-machine timings.

Usage
-----
Run once before event calculations. The tables use the full spectral
quadrature, a three-band wavelength fold for order :math:`\ge 2`, two
:math:`\beta` anchors of the time atlases (:math:`\beta = 1` and
``TIME_BETA_ANCHOR``) and the positive wavelength rule of
``build_response_cubature``. No event input is read. ``--plan`` lists the
stages; repeating the same command resumes an interrupted build; a
published bundle is never changed.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterator
import argparse
import fcntl
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time

import numba
import numpy as np
import scipy

import lighthit.muon
import lighthit.receiver_prompt
import lighthit.shower
from lighthit._atomic import report_line
from build_track_first_atlas import GRID as TRACK_GRID, NUMERICS as TRACK_NUMERICS
from lighthit import KernelConfig, load_model
from lighthit.band_fold import BandFold
from lighthit.bgvd import BGVDModel
from lighthit.receiver import SphereSurface

REPOSITORY = Path(__file__).resolve().parents[2]
RECIPE = 'lighthit/first-entry-bundle/1'

#: Impact radii of the rows of the primary atlases, m. The rows resolve the
#: finite-glass radial curvature between the first two far-field rows. The
#: choice of the individual radii is not derived (README, "Open numerical
#: choices").
PRIMARY_RADII = [3, 4, 5, 8, 12, 15, 18, 21.5, 25, 30, 35, 42.5, 50, 60, 70, 85, 100, 150, 220, 300]
#: Impact radii of the rows of the two time atlases, m, their number of
#: axial cells, and the radii between the rows at which the interpolation
#: in beta is checked, m (``--radii`` of ``validate_receiver_time_beta.py``).
#: The time atlas has more rows than the primary one near 6, 9-14, 27 and
#: 55 m; the rows were set by hand and no curvature criterion for them has
#: been recorded. ``TIME_CELLS`` is the number of axial cells of a time atlas;
#: the error it buys is open.
TIME_RADII = [3, 4, 5, 5.75, 6.5, 8, 9, 10, 11, 12, 13.5, 15, 18, 21.5, 25, 27.5, 30, 35, 42.5, 50,
              52.5, 55, 57.5, 60, 70, 85, 100, 150, 220, 300]
TIME_CELLS = 192

#: ``--far-step``: above this radius, m, the rows of the recipe stand 10 to
#: 80 m apart. The interpolation in rho is then off by several per cent, which
#: passes where the light of a far track is below the floor of the check
#: (1e-5 pe, ``validate_receiver_time_beta.py``). In clearer water that light
#: is above the floor, and the rows have to be closer (:func:`far_rows`).
FAR_ROWS_FROM_M = 60.
#: With ``--far-step`` the time atlases take this time step near the front, ns
#: at the reference radius (``--time-step`` of ``build_track_first_atlas.py``,
#: default 0.1). The step grows with rho. In the synthetic water the bins of
#: 5 ns at rho = 182 m were off by 1.02 % with 0.1 ns and by 0.73 % with
#: 0.05 ns, against the limit of 1 %; twice the axial cells changed nothing.
FAR_TIME_STEP_NS = .05
TIME_CHECK_RADII = [3.5, 6., 10., 12.75, 13.5, 14.25, 26.25, 27.5, 28.75, 51.25, 53.75, 55., 56.25,
                    58.75, 80., 180.]

# The numbers below are the recipe of the bundle. Each comment names the
# quantity the number controls and the error it limits. No convergence
# study of them has been recorded, and no script that doubles a setting and
# reports the change of the charge exists: their justification is open
# (README, "Open numerical choices").

#: Lower anchor of the time atlases; the upper one is beta = 1. The time
#: dependence on beta between the anchors is interpolated and checked at
#: ``TIME_CHECK_RADII`` (``validate_receiver_time_beta.py``).
TIME_BETA_ANCHOR = .999

#: Radial grids (:func:`_grids`): largest step of ln(r - R) on the near grid
#: and of ln r on the far grid, the first node above the glass in units of
#: R, the radius where the near grid meets the far grid (m), and the end of
#: the ordinary grid (m). The step limits the interpolation error of the
#: tables in r.
GRID_LOG_STEP = .05
GRID_FIRST_OFFSET = .001
GRID_NEAR_END_M = 3.
GEOMETRY_MAX_M = 1000.

#: The primary geometry reaches the farthest point of the primary Q1 atlas:
#: a row at rho with |u/rho| <= a (the axial half-width a of
#: ``build_track_first_atlas``) ends at rho hypot(1, a). The extension from
#: ``GEOMETRY_MAX_M`` has this many geometric intervals.
PRIMARY_AXIAL_HALF_WIDTH = TRACK_GRID.axial_half_width
PRIMARY_EXTENSION_INTERVALS = 20

#: Axial cells of the primary Q1 atlas (``TIME_CELLS`` for the time atlases);
#: the error they buy is open.
PRIMARY_CELLS = 96

#: Degree of the angular acceptance the recipe supports: the ten moments of
#: the preview and of the atlases represent a cubic acceptance exactly. The
#: ten are the monomials :math:`d_\rho^i d_z^j` of the arrival direction with
#: :math:`i + j \le 3`, :math:`(3+1)(3+2)/2 = 10` of them
#: (:mod:`lighthit.muon.angular_preview`).
ACCEPTANCE_DEGREE = 3

#: Indices of the wavelength bands that are the nodes of the reduced fold
#: (of the ``BANK_BANDS`` bands of the model; the wavelengths belong to the
#: model and are not repeated here). For the reference model these are the
#: nodes that ``BandFold.of(kernel, rank=3)`` chooses by the smallest worst
#: residual; the effect of the rank on the order >= 2 charge is measured in
#: ``experiments/ideas/shower-band-fold-rank.toml`` (``BandFold.of``).
FOLD_BANDS = (10, 16, 21)

#: Path and radial nodes of every ``receiver_surface.py`` stage, and the
#: time nodes of the Q1 band tables. The path and radial nodes set the
#: quadrature error of the order-1 and order >= 2 charge; the time nodes set
#: the resolution of the Q1 band time response.
PATH_NODES = 256
RADIAL_NODES = 400
Q1_TIME_NODES = 65

#: Wavelength bands of a directional bank, and the source degrees of the
#: route bank and of the stationary point-reference bank. The source degree
#: is the highest Legendre order of the angular transport; it limits the
#: angular resolution of the order >= 2 light.
BANK_BANDS = 32
BANK_DEGREE = 32
POINT_BANK_DEGREE = 128

# Empty tuples retain the numerical defaults of the individual builders.
#: Angular rows of the miss branch of the first-entry tables. Order 1 is read
#: linearly between the rows and is convex there, so it comes out high: halfway
#: between 97 rows by 0.15 % at 3 m, 1.1 % at 100 m and 1.4 % at 200 m. The
#: error falls as the square of the step.
FIRST_ENTRY_OPTIONS = ('--miss-nodes', 193)
#: Order >= 2 of the glass vertex extrapolated from 96 and 192 angular pairs
#: (``ReceiverVertexConfig.angular_extrapolation``).
BANK_OPTIONS = ('--angular-extrapolation',)
GE2_ATLAS_OPTIONS = ()
FIRST_BETA_OPTIONS = ()
GE2_BETA_OPTIONS = ()

#: Monte Carlo proposal of the preview: photons, seed, bins in rho and z,
#: and extent, m. Any fixed seed serves; it makes the build reproducible. The
#: count sets the statistical error of the proposal and the bins its
#: resolution in rho and z.
PREVIEW_COUNT = 6000000
PREVIEW_SEED = 81
PREVIEW_RHO_BINS = 96
PREVIEW_Z_BINS = 384
PREVIEW_EXTENT_M = 500

#: Surface preview: largest azimuthal panel and Gauss order of a cell; they
#: limit the quadrature error of the preview moments.
PREVIEW_PHI_PANEL = .5
PREVIEW_SPATIAL_ORDER = 4

#: Positive wavelength rule: the rank kept from ``build_response_cubature``
#: and the radii (m), speeds and cuts of its check on the glass. The rank
#: limits the error of the wavelength fold of the response.
CUBATURE_RULE = 'basis-rank24.npz'
CUBATURE_CHECK_RADII_M = (10, 80)
CUBATURE_CHECK_BETAS = (.95, .995)
CUBATURE_CHECK_CUTS = ('root', 'edge')

#: Options after which a worker count follows. The count does not enter the
#: signature of a stage: it changes the speed of a build and not its result.
WORKER_OPTIONS = ('--workers', '--jobs', '--radius-workers')

#: Files and directories that builders write while they work; they are not
#: runtime data and stay out of the inventory. ``.tmp`` and ``.tmp.npz``
#: are files being written; ``table-`` (``_atomic.publish``), ``preview-``
#: and ``fluence-`` are temporary directories of the table builders;
#: ``blocks`` holds the construction blocks of a directional bank.
TEMPORARY_SUFFIXES = ('.tmp', '.tmp.npz')
TEMPORARY_DIRECTORY_PREFIXES = ('table-', 'preview-', 'fluence-')
EXCLUDED_DIRECTORIES = ('blocks', '__pycache__')


def digest(path: str | Path) -> str:
    """SHA256 of a file, read in blocks of 1 MiB, as hexadecimal digits.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / 'empty'
    ...     _ = path.write_bytes(b'')
    ...     digest(path) == hashlib.sha256(b'').hexdigest()
    True
    """
    hasher = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            hasher.update(block)
    return hasher.hexdigest()


def atomic_json(path: str | Path, value: dict) -> None:
    """Replace ``path`` with a JSON document of finite values, in one rename.

    The document is written to ``<name>.tmp`` beside the destination, which
    the inventory ignores, and renamed.

    Examples
    --------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     atomic_json(Path(directory) / 'state.json', dict(complete=True))
    ...     print([item.name for item in Path(directory).iterdir()])
    ['state.json']
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def _is_runtime_file(path: Path, parts: tuple) -> bool:
    """Whether a path below the bundle is a file the event routes may read."""
    if not path.is_file() or path.name.endswith(TEMPORARY_SUFFIXES):
        return False
    if any(part.startswith(TEMPORARY_DIRECTORY_PREFIXES) for part in parts[:-1]):
        return False
    return not any(part in EXCLUDED_DIRECTORIES for part in parts)


def inventory(root: str | Path, paths: list) -> dict:
    """Size and SHA256 of every runtime file of the given products.

    Per-row construction checkpoints are not runtime data and are left out.

    Parameters
    ----------
    root : path
        The bundle.
    paths : sequence of paths
        Files and directories below ``root``; directories are walked.

    Returns
    -------
    dict
        Path relative to ``root`` -> ``dict(size=..., sha256=...)``. Hard
        links to one file are hashed once.

    Raises
    ------
    FileNotFoundError
        A product is missing.
    ValueError
        A file resolves outside the bundle, or nothing was produced.
    """
    root = Path(root).resolve()
    result = {}
    seen = {}
    for product in paths:
        product = Path(product)
        if not product.exists():
            raise FileNotFoundError(f'missing build product: {product}')
        files = sorted(product.rglob('*')) if product.is_dir() else [product]
        for path in files:
            if not _is_runtime_file(path, path.relative_to(root).parts):
                continue
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise ValueError(f'product escapes bundle: {path}')
            status = path.stat()
            key = (status.st_dev, status.st_ino, status.st_size, status.st_mtime_ns)
            if key not in seen:
                seen[key] = digest(path)
            result[str(path.relative_to(root))] = dict(size=status.st_size, sha256=seen[key])
    if not result:
        raise ValueError('build stage produced no files')
    return result


def verify_inventory(root: str | Path, record: dict, *, quick: bool = False) -> None:
    """Check that every file of an inventory is present and unchanged.

    Parameters
    ----------
    root : path
        The bundle, possibly moved since the inventory was taken.
    record : dict
        Result of :func:`inventory`.
    quick : bool
        Compare sizes only; otherwise also the SHA256 of every file.
    """
    root = Path(root).resolve()
    if not record:
        raise ValueError('empty product inventory')
    for name, info in record.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError('inventory path escapes bundle')
        if not path.is_file() or path.stat().st_size != info['size']:
            raise ValueError(f'missing or truncated build product: {name}')
        if not quick and digest(path) != info['sha256']:
            raise ValueError(f'changed build product: {name}; use a new output directory')


@contextmanager
def build_lock(directory: str | Path) -> Iterator[None]:
    """Hold an exclusive lock on the output while a build runs.

    The lock is an exclusive ``flock`` on ``builder.lock`` in ``directory``.
    It is released after interruption or failure; a second builder of the
    same output is refused with ``RuntimeError``.
    """
    path = Path(directory) / 'builder.lock'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+') as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('another builder owns this output') from None
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


@dataclass
class Stage:
    """One step of the build.

    Attributes
    ----------
    name : str
        Name in the build record and of the log file.
    products : tuple of Path
        Files and directories the stage leaves in the bundle.
    commands : list of list of str
        Command lines run in order, each as a list of arguments.
    action : callable, optional
        Called without arguments after the commands.
    validate : callable, optional
        Called after the stage and again when a completed stage is reused;
        raises if the products fail their check. It may also discard build
        blocks that it has verified (:func:`_finish_bank`), so that it must
        run after the commands and may run again on a completed stage.
    recover : callable, optional
        Returns True if the products of an interrupted run are complete;
        the commands and the action are then skipped.
    """
    name: str
    products: tuple[Path, ...]
    commands: list[list[str]] = field(default_factory=list)
    action: Callable[[], None] | None = None
    validate: Callable[[], None] | None = None
    recover: Callable[[], bool] | None = None


def stage_signature(stage: Stage, root: Path) -> str:
    """SHA256 of the commands of a stage, free of worker counts and of the bundle path.

    A completed stage is reused only under the same signature. The value
    after each of ``WORKER_OPTIONS`` is replaced by ``{workers}`` and the
    path of the bundle by ``{bundle}``, so a build resumed with another
    ``--jobs`` or in a moved directory keeps its record.

    Examples
    --------
    >>> one = Stage('s', (), [['program', '--jobs', '1', '/data/bundle/out']])
    >>> two = Stage('s', (), [['program', '--jobs', '8', '/moved/out']])
    >>> stage_signature(one, Path('/data/bundle')) == stage_signature(two, Path('/moved'))
    True
    """
    normalized = []
    for command in stage.commands:
        command = list(command)
        for i, value in enumerate(command[:-1]):
            if value in WORKER_OPTIONS:
                command[i + 1] = '{workers}'
        normalized.append(command)
    text = json.dumps(normalized, sort_keys=True).replace(str(root), '{bundle}')
    return hashlib.sha256(text.encode()).hexdigest()


class Builder:
    """Runs stages in order under a lock and records the completed ones.

    Parameters
    ----------
    root : path
        The bundle. The build record, the logs and temporary files are in
        ``root/.prepare``.
    identity : dict
        What the tables depend on (:func:`identity`); a record with another
        identity is refused.
    runner : callable, optional
        ``runner(command, log)`` runs one command; :meth:`execute` by default.
    """

    def __init__(self, root: str | Path, identity: dict, *, runner: Callable | None = None) -> None:
        self.root = Path(root).resolve()
        self.work = self.root / '.prepare'
        self.identity = identity
        self.runner = runner or self.execute

    def execute(self, command: list, log: Path) -> None:
        """Run one command from the repository with one numerical thread, its output appended to ``log``."""
        env = dict(os.environ, NUMBA_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
                   PYTHONPATH=str(REPOSITORY / 'src') + os.pathsep + os.environ.get('PYTHONPATH', ''))
        # Large temporary Bessel blocks belong on the chosen output volume.
        env['TMPDIR'] = str(self.work / 'tmp')
        Path(env['TMPDIR']).mkdir(exist_ok=True)
        env['NUMBA_CACHE_DIR'] = str(self.work / 'numba')
        with Path(log).open('a') as stream:
            subprocess.run(command, cwd=REPOSITORY, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)

    def _open_state(self, state_path: Path) -> dict:
        """Read the build record, or start one in an empty output directory."""
        if state_path.exists():
            state = json.loads(state_path.read_text())
            if state['identity'] != self.identity:
                raise ValueError('model, recipe, code or numerical environment changed; choose a new output directory')
            return state
        if any(item.name != '.prepare' for item in self.root.iterdir()):
            raise FileExistsError('output is not empty and has no matching build record')
        state = dict(identity=self.identity, completed={})
        atomic_json(state_path, state)
        return state

    def _reuse(self, stage: Stage, record: dict, signature: str) -> None:
        """Check that a completed stage has the same commands and unchanged, valid products."""
        if record['signature'] != signature:
            raise ValueError('completed stage command changed: ' + stage.name)
        verify_inventory(self.root, record['files'])
        if stage.validate:
            stage.validate()

    def _build(self, stage: Stage, log: Path) -> dict:
        """Run one stage and return the inventory of its products."""
        recovered = stage.recover is not None and stage.recover()
        if not recovered:
            for command in stage.commands:
                self.runner(command, log)
            if stage.action:
                stage.action()
        if stage.validate:
            stage.validate()
        return inventory(self.root, stage.products)

    def run(self, stages: list[Stage], *, finalize: Callable[[], None] | None = None) -> None:
        """Run the stages that are not recorded as completed, then ``finalize``.

        The lock is held until ``finalize`` returns. The record is written
        after every stage; a failed stage leaves no record and ``finalize``
        is not called.
        """
        self.work.mkdir(parents=True, exist_ok=True)
        with build_lock(self.work):
            state_path = self.work / 'build.json'
            state = self._open_state(state_path)
            logs = self.work / 'logs'
            logs.mkdir(exist_ok=True)
            for stage in stages:
                signature = stage_signature(stage, self.root)
                if stage.name in state['completed']:
                    self._reuse(stage, state['completed'][stage.name], signature)
                    report_line('REUSED', stage.name)
                    continue
                log = logs / (stage.name + '.log')
                report_line('BUILD', stage.name, 'log:', log)
                started = time.perf_counter()
                files = self._build(stage, log)
                state['completed'][stage.name] = dict(signature=signature, files=files,
                                                      seconds=time.perf_counter() - started)
                atomic_json(state_path, state)
                report_line('DONE', stage.name)
            if finalize:
                finalize()


def _grids(radius: float, maximum: float) -> np.ndarray:
    r"""Radial nodes from just above the glass to ``maximum``, m (step 1).

    Two geometric grids with steps of :math:`\ln` at most ``GRID_LOG_STEP``:

    * near the glass the distance from the surface is geometric,
      :math:`r - R` from ``GRID_FIRST_OFFSET`` :math:`\cdot R` to
      ``GRID_NEAR_END_M`` :math:`- R`;
    * beyond, :math:`r` is geometric from ``GRID_NEAR_END_M`` to ``maximum``.

    The number of nodes of a grid from :math:`a` to :math:`b` is
    :math:`\lceil \ln(b/a)/\text{step}\rceil + 1`.

    Parameters
    ----------
    radius : float
        :math:`R`, m, below ``GRID_NEAR_END_M``.
    maximum : float
        Last node, m.

    Returns
    -------
    array
        Increasing radii without repetition.

    Examples
    --------
    For :math:`R = 0.2` m the grid starts :math:`0.001 R` above the glass:

    >>> nodes = _grids(0.2, 1000.0)
    >>> round(float(nodes[0]), 12), float(nodes[-1])
    (0.2002, 1000.0)
    >>> bool(np.max(np.diff(np.log(nodes[nodes >= 3.0]))) <= 0.05)
    True
    """
    step = GRID_LOG_STEP
    near_start = radius * GRID_FIRST_OFFSET
    near_end = GRID_NEAR_END_M - radius
    near = radius + np.geomspace(near_start, near_end, int(np.ceil(np.log(near_end / near_start) / step)) + 1)
    far = np.geomspace(GRID_NEAR_END_M, maximum, int(np.ceil(np.log(maximum / GRID_NEAR_END_M) / step)) + 1)
    return np.unique(np.r_[near, far])


def _check_beta(path: str | Path) -> None:
    """Refuse a table of beta modes whose builder did not pass its synthetic validation."""
    with np.load(path, allow_pickle=False) as data:
        metadata = json.loads(str(data['metadata']))
    if not metadata.get('synthetic_validation_passed'):
        raise ValueError('beta correction failed synthetic checks: ' + str(path))


def _recover_bank(directory: str | Path, degree: int) -> bool:
    """Whether a directional bank left by an earlier run is complete.

    Returns False without a manifest, and after setting an unreadable
    manifest aside. A complete bank must have the recipe of this build
    (schema, source degree, ``BANK_BANDS`` bands) and unchanged band files.
    """
    path = Path(directory) / 'manifest.json'
    if not path.exists():
        return False
    try:
        record = json.loads(path.read_text())
    except json.JSONDecodeError:
        path.replace(path.with_suffix('.interrupted.json'))
        return False
    if (record.get('schema') != 'lighthit/first-entry-receiver-bank/1'
            or record['settings']['spatial_degree'] != degree or len(record['bands']) != BANK_BANDS):
        raise ValueError('completed directional bank has another recipe')
    for band in record['bands']:
        if digest(Path(directory) / band['file']) != band['sha256']:
            raise ValueError('directional bank checksum differs')
    # The owning build record has already matched the model, code and recipe.
    return True


def _finish_bank(directory: str | Path, degree: int) -> None:
    """Keep completed directional tables, discard only verified build blocks."""
    if not _recover_bank(directory, degree):
        raise ValueError('directional bank is incomplete')
    blocks = Path(directory) / 'blocks'
    if blocks.exists():
        shutil.rmtree(blocks)


def _time_manifest(*, root: Path, base: Path, anchor: Path, report: Path) -> None:
    """Write ``first-time-beta.json``: the two time atlases and their interpolation check (step 6).

    Parameters
    ----------
    root : Path
        Directory of the manifest; the atlases are recorded relative to it.
    base, anchor : Path
        Atlases at beta = 1 and at ``TIME_BETA_ANCHOR``.
    report : Path
        Result of ``validate_receiver_time_beta.py``; it must have passed.
    """
    validation = json.loads(Path(report).read_text())
    if not validation['passed']:
        raise ValueError('physical beta-time interpolation failed validation')
    nodes = []
    for beta, path in [(TIME_BETA_ANCHOR, anchor), (1., base)]:
        manifest = Path(path) / 'manifest.json'
        atlas = json.loads(manifest.read_text())
        if atlas['status'] != 'complete' or atlas['physics']['beta'] != beta:
            raise ValueError('incomplete physical beta-time anchor')
        nodes.append(dict(beta=beta, directory=os.path.relpath(path, root), manifest_sha256=digest(manifest)))
    atomic_json(root / 'first-time-beta.json', dict(schema='lighthit/first-time-beta/1', validation_passed=True,
                                                    nodes=nodes, validation=validation))


# ---------------------------------------------------------------------------
# The recipe
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Recipe:
    """Where the stages read and write, and how their commands are formed.

    Attributes
    ----------
    source_model : Path
        The model given on the command line.
    model : lighthit.bgvd.BGVDModel
        The model loaded from ``source_model``: water, OM acceptance and glass.
    glass_radius_m : float
        :math:`R`.
    jobs : int
        Workers of the stages that take a count.
    root, work, tables, first, muon : Path
        The bundle, its ``.prepare``, ``tables``, ``tables/first-entry``
        and ``tables/muon``.
    model_out : Path
        The copy of the model in the bundle.
    far_step_m : float or None
        Largest distance between the rows of the Q1 atlases above
        ``FAR_ROWS_FROM_M``; ``None``: the rows of the recipe.
    """
    source_model: Path
    model: BGVDModel
    glass_radius_m: float
    jobs: int
    root: Path
    work: Path
    tables: Path
    first: Path
    muon: Path
    model_out: Path
    far_step_m: float | None = None

    scripts = REPOSITORY / 'tools/tables'
    experiments = REPOSITORY / 'experiments'

    @property
    def point_route(self) -> Path:
        """Directory of the stationary point-reference route, packed from the point bank."""
        return self.work / 'point-route'

    @staticmethod
    def command(script: Path, *args: object) -> list:
        """A command line of this interpreter: the script and its arguments as strings."""
        return [sys.executable, str(script), *map(str, args)]

    @property
    def wavelength_options(self) -> tuple:
        """Use the same wavelength quadrature for the banks, first entry and preview."""
        return () if BANK_BANDS == KernelConfig.wavelength_nodes else ('--wavelength-nodes', BANK_BANDS)

    @property
    def optical_options(self) -> tuple:
        """Read the actual glass settings when the bank differs from the track defaults."""
        if BANK_OPTIONS or RADIAL_NODES != TRACK_NUMERICS.radial_nodes or self.wavelength_options:
            return ('--settings', self.tables / 'shower-data.pending.json')
        return ()

    def receiver(self, kind: str, output: Path, *args: object) -> list:
        """A ``receiver_surface.py`` command of the given kind on the model of the bundle."""
        options = BANK_OPTIONS if kind == 'bank' else FIRST_ENTRY_OPTIONS
        return self.command(self.experiments / 'receiver_surface.py', kind, '--model', self.model_out,
                            '--output', output, '--jobs', self.jobs, '--path-nodes', PATH_NODES,
                            '--radial-nodes', RADIAL_NODES, *self.wavelength_options, *options, *args,
                            '--force', '--discard-blocks')

    def track(self, output: Path, beta: float, rho_m: list[float], *args: object, cells: int,
              row_storage: str = 'compressed') -> list:
        """A ``build_track_first_atlas.py`` command: rows at the impact radii ``rho_m``, m, each checked."""
        return self.command(
            self.scripts / 'build_track_first_atlas.py', '--model', self.model_out,
            '--first-entry-tables', self.first, '--output', output, '--workers', 1,
            '--radius-workers', self.jobs, '--beta', beta, '--cells', cells,
            '--row-storage', row_storage, '--radii', *rho_m, '--check-rows', *self.optical_options, *args)

    def route(self, bank: Path, output: Path, *args: object) -> list:
        """A ``prepare_receiver_route.py`` command packing a directional bank."""
        return self.command(
            self.experiments / 'prepare_receiver_route.py', '--model', self.model_out, '--bank', bank,
            '--first-entry-tables', self.first, '--output', output,
            '--fold-template', self.work / 'fold-template.json', *args)


@dataclass(frozen=True)
class CheckedModel:
    """A loaded model that satisfies the assumptions of the recipe.

    Attributes
    ----------
    model : lighthit.bgvd.BGVDModel
        The loaded model.
    glass_radius_m : float
        :math:`R`, the common radius of the glass spheres, m.
    """
    model: BGVDModel
    glass_radius_m: float


def _check_model(model: str | Path) -> CheckedModel:
    """Load the model and check what the recipe assumes.

    * The glass is a sphere of one radius :math:`R` for all OMs, with
      :math:`R > 0` and the first point of the near radial grid before its
      end, ``GRID_NEAR_END_M``.
    * All OMs have exactly the same effective area in square metres.
    * The angular acceptance has degree at most ``ACCEPTANCE_DEGREE``: the
      ten moments of the preview and of the atlases represent a cubic
      acceptance exactly, and a lower degree with zero higher coefficients.
    """
    loaded = load_model(model)
    surface = loaded.detector.receiver_surface
    if not isinstance(surface, SphereSurface):
        raise ValueError('model must supply spherical glass')
    radii = surface.radii(len(loaded.detector))
    radius = float(radii[0])
    if not np.allclose(radii, radius, rtol=1e-12, atol=0) or not 0 < radius * (1 + GRID_FIRST_OFFSET) < GRID_NEAR_END_M:
        raise ValueError(f'one common positive glass radius with the first grid point below {GRID_NEAR_END_M:g} m required')
    area_m2 = np.broadcast_to(loaded.detector.effective_area_m2, len(loaded.detector))
    if not np.all(area_m2 == area_m2[0]):
        raise ValueError('the recipe requires one effective area for all OMs')
    if loaded.kernel().acceptance()['degree'] > ACCEPTANCE_DEGREE:
        raise ValueError('the recipe requires OM acceptance of degree at most 3')
    return CheckedModel(model=loaded, glass_radius_m=radius)


def _copy_model(recipe: _Recipe) -> None:
    """Copy the model into the bundle, unless it is already there."""
    recipe.model_out.parent.mkdir(parents=True, exist_ok=True)
    if Path(recipe.source_model).resolve() != recipe.model_out:
        shutil.copyfile(recipe.source_model, recipe.model_out)


def _write_radial_grids(recipe: _Recipe) -> None:
    r"""Write ``radii.npy`` and ``primary-radii.npy``.

    The primary grid is the ordinary grid extended geometrically from
    ``GEOMETRY_MAX_M`` to :math:`\rho_{\max}\sqrt{1 + a^2}`, the farthest
    point of the primary Q1 atlas, :math:`a` being ``PRIMARY_AXIAL_HALF_WIDTH``.
    Every ordinary node is kept.
    """
    ordinary = _grids(recipe.glass_radius_m, GEOMETRY_MAX_M)
    np.save(recipe.work / 'radii.npy', ordinary, allow_pickle=False)
    largest_rho_m = float(PRIMARY_RADII[-1])
    maximum = float(np.hypot(largest_rho_m, largest_rho_m * PRIMARY_AXIAL_HALF_WIDTH))
    extension = np.geomspace(GEOMETRY_MAX_M, maximum, PRIMARY_EXTENSION_INTERVALS + 1)[1:]
    np.save(recipe.work / 'primary-radii.npy', np.r_[ordinary, extension], allow_pickle=False)


def _write_fold_template(recipe: _Recipe) -> None:
    """Write ``fold-template.json``: the reduced wavelength fold of the model."""
    config = KernelConfig(wavelength_nodes=BANK_BANDS, source_degree=BANK_DEGREE)
    fold = BandFold.of(recipe.model.kernel(config), bands=FOLD_BANDS)
    atomic_json(recipe.work / 'fold-template.json', dict(band_fold=fold.metadata()))


def _input_stage(recipe: _Recipe) -> Stage:
    """Stage ``inputs``: the model, the two radial grids and the fold template (step 1)."""
    work = recipe.work

    def bootstrap() -> None:
        work.mkdir(parents=True, exist_ok=True)
        _copy_model(recipe)
        _write_radial_grids(recipe)
        _write_fold_template(recipe)

    products = (recipe.model_out, work / 'radii.npy', work / 'primary-radii.npy', work / 'fold-template.json')
    return Stage('inputs', products, action=bootstrap)


def _first_entry_stages(recipe: _Recipe) -> list[Stage]:
    """Geometry of the first entry and the order-1 tables (step 2)."""
    first, work, receiver = recipe.first, recipe.work, recipe.receiver
    return [
        Stage('q1-reference', (first / 'q1-reference',),
              [receiver('q1', first / 'q1-reference', '--radial-grid', work / 'radii.npy')]),
        Stage('q1-adaptive', (first / 'q1-adaptive',),
              [receiver('q1-time', first / 'q1-adaptive', '--fine-atlas', first / 'q1-reference')]),
        Stage('geometry', (first / 'geometry',),
              [receiver('geometry', first / 'geometry', '--radial-grid', work / 'radii.npy')]),
        Stage('geometry-primary', (first / 'geometry-primary',),
              [receiver('geometry', first / 'geometry-primary', '--radial-grid', work / 'primary-radii.npy')]),
        Stage('q1-bands', (first / 'q1-bands',), [
            receiver('q1-bands', first / 'q1-bands', '--geometry', first / 'geometry',
                     '--time-nodes', Q1_TIME_NODES),
            receiver('q1-band-time', first / 'q1-bands', '--geometry', first / 'geometry')]),
    ]


def _transport_stages(recipe: _Recipe) -> list[Stage]:
    """Directional banks and their packs: the route bank and the stationary point reference (step 3)."""
    work, tables = recipe.work, recipe.tables
    degree = () if BANK_DEGREE == KernelConfig.source_degree else ('--source-degree', BANK_DEGREE)
    bank, point_bank, point_route = work / 'bank', work / 'point-bank', recipe.point_route
    return [
        Stage('rte-bank', (bank,), [recipe.receiver('bank', bank, *degree)],
              validate=lambda: _finish_bank(bank, BANK_DEGREE),
              recover=lambda: _recover_bank(bank, BANK_DEGREE)),
        Stage('fast-packs',
              (tables / 'rte-cache', tables / 'ge2-pack', tables / 'ge2-band-fold',
               tables / 'shower-data.pending.json'),
              [recipe.route(bank, tables, '--manifest-name', 'shower-data.pending.json')]),
        Stage('point-reference-bank', (point_bank,),
              [recipe.receiver('bank', point_bank, '--source-degree', POINT_BANK_DEGREE, '--frequencies', 0)],
              validate=lambda: _finish_bank(point_bank, POINT_BANK_DEGREE),
              recover=lambda: _recover_bank(point_bank, POINT_BANK_DEGREE)),
        Stage('point-reference-pack',
              (point_route / 'kernel-data.json', point_route / 'ge2-pack', point_route / 'rte-cache'),
              [recipe.route(point_bank, point_route, '--stationary-only')]),
    ]


def _preview_stages(recipe: _Recipe) -> list[Stage]:
    """The Monte Carlo proposal and the surface-preview moments on its grid (step 4)."""
    muon, scripts = recipe.muon, recipe.scripts
    return [
        Stage('preview-proposal', (muon / 'preview-proposal.npz',), [
            recipe.command(scripts / 'build_positive_fluence.py', '--model', recipe.model_out,
                           '--output', muon / 'preview-proposal.npz', '--count', PREVIEW_COUNT,
                           '--seed', PREVIEW_SEED, '--rho-bins', PREVIEW_RHO_BINS, '--z-bins', PREVIEW_Z_BINS,
                           '--extent-m', PREVIEW_EXTENT_M, *recipe.wavelength_options, '--resume')]),
        Stage('surface-preview', (muon / 'surface-preview',), [
            recipe.command(scripts / 'build_surface_preview.py', '--model', recipe.model_out,
                           '--pack', recipe.point_route / 'ge2-pack', '--cache', recipe.point_route / 'rte-cache',
                           '--first-entry-tables', recipe.first, '--template', muon / 'preview-proposal.npz',
                           '--output', muon / 'surface-preview', '--workers', recipe.jobs,
                           '--phi-panel', PREVIEW_PHI_PANEL, '--spatial-order', PREVIEW_SPATIAL_ORDER)]),
    ]


def _primary_stages(recipe: _Recipe) -> list[Stage]:
    """Atlases at beta = 1, the positive wavelength rule and the charge modes in beta (step 5)."""
    muon, work, tables, first = recipe.muon, recipe.work, recipe.tables, recipe.first
    scripts, experiments, model_out = recipe.scripts, recipe.experiments, recipe.model_out
    return [
        Stage('primary-q1', (muon / 'q1-atlas',), [recipe.track(muon / 'q1-atlas', beta=1., rho_m=far_rows(PRIMARY_RADII, recipe.far_step_m), cells=PRIMARY_CELLS)]),
        Stage('primary-ge2', (muon / 'ge2-atlas',), [
            recipe.command(scripts / 'build_track_ge2_atlas.py', '--model', model_out,
                           '--pack', tables / 'ge2-pack', '--cache', tables / 'rte-cache',
                           '--output', muon / 'ge2-atlas', '--workers', recipe.jobs, *GE2_ATLAS_OPTIONS)]),
        Stage('charge-cubature', (work / 'cubature',), [
            recipe.command(scripts / 'build_response_cubature.py', '--model', model_out,
                           '--first-entry-tables', first, '--output', work / 'cubature', *recipe.optical_options)]),
        Stage('glass-cubature', (muon / 'surface-rule.npz', muon / 'surface-rule.json'), [
            recipe.command(experiments / 'validate_receiver_cubature.py', '--model', model_out,
                           '--first-entry-tables', first, '--rule', work / 'cubature' / CUBATURE_RULE,
                           '--output', muon / 'surface-rule.npz', '--waveform',
                           '--radii', *CUBATURE_CHECK_RADII_M, '--betas', *CUBATURE_CHECK_BETAS,
                           '--cuts', *CUBATURE_CHECK_CUTS, '--resume',
                           *recipe.optical_options)]),
        Stage('first-beta', (muon / 'first-beta',), [
            recipe.command(scripts / 'build_first_beta_charge.py', '--model', model_out,
                           '--first-entry-tables', first, '--base', muon / 'q1-atlas',
                           '--cubature', muon / 'surface-rule.npz', '--output', muon / 'first-beta',
                           '--workers', recipe.jobs, *recipe.optical_options, *FIRST_BETA_OPTIONS)],
              validate=lambda: _check_beta(muon / 'first-beta/first-beta-charge.npz')),
        Stage('ge2-beta', (muon / 'ge2-beta',), [
            recipe.command(scripts / 'build_ge2_beta_charge.py', '--model', model_out,
                           '--base', muon / 'ge2-atlas', '--pack', tables / 'ge2-pack',
                           '--cache', tables / 'rte-cache', '--output', muon / 'ge2-beta', *GE2_BETA_OPTIONS)],
              validate=lambda: _check_beta(muon / 'ge2-beta/beta-charge.npz')),
    ]


def _time_atlas_name(beta: float) -> str:
    """Directory and stage name of the time atlas at the speed ``beta``.

    The name is ``time-beta`` and the digits of ``beta`` without the point.

    Examples
    --------
    >>> _time_atlas_name(1.), _time_atlas_name(.999)
    ('time-beta1', 'time-beta0999')
    """
    return 'time-beta' + f'{beta:g}'.replace('.', '')


def far_rows(radii_m: list[float], step_m: float | None) -> list[float]:
    """The impact radii with rows at most ``step_m`` apart above ``FAR_ROWS_FROM_M``; ``None`` keeps them.

    Every given radius stays; an interval is divided into equal parts.

    Examples
    --------
    >>> far_rows([50, 60, 70, 85], 5.)
    [50, 60, 65.0, 70, 75.0, 80.0, 85]
    >>> far_rows([50, 60, 70, 85], None)
    [50, 60, 70, 85]
    """
    if step_m is None:
        return list(radii_m)
    rows = [radii_m[0]]
    for low, high in zip(radii_m[:-1], radii_m[1:]):
        parts = math.ceil((high - low) / step_m) if low >= FAR_ROWS_FROM_M else 1
        rows += [low + (high - low) * part / parts for part in range(1, parts)] + [high]
    return rows


def held_out_radii(check_m: list[float], rows_m: list[float], step_m: float | None) -> list[float]:
    """The radii of the time check: with a far step, those above ``FAR_ROWS_FROM_M`` move to the middle of their interval.

    The interpolation error is largest there, and no check falls on a row.

    Examples
    --------
    >>> held_out_radii([55., 80.], far_rows([50, 60, 70, 85], 5.), 5.)
    [55.0, 77.5]
    """
    if step_m is None:
        return list(check_m)
    moved = []
    for rho in check_m:
        above = next(i for i, row in enumerate(rows_m) if row >= rho)
        moved.append(rho if rho < FAR_ROWS_FROM_M else (rows_m[above - 1] + rows_m[above]) / 2)
    return moved


def _time_stages(recipe: _Recipe) -> list[Stage]:
    """Time atlases at beta = 1 and at the anchor, their check and their manifest (step 6)."""
    muon = recipe.muon
    base_name, anchor_name = _time_atlas_name(1.), _time_atlas_name(TIME_BETA_ANCHOR)
    base, anchor, report = muon / base_name, muon / anchor_name, muon / 'time-validation.json'
    rows = far_rows(TIME_RADII, recipe.far_step_m)
    fine = () if recipe.far_step_m is None else ('--time-step', FAR_TIME_STEP_NS)
    check_radii = held_out_radii(TIME_CHECK_RADII, rows, recipe.far_step_m)
    return [
        Stage(base_name, (base,),
              [recipe.track(base, 1., rows, *fine, cells=TIME_CELLS, row_storage='stored')]),
        Stage(anchor_name, (anchor,),
              [recipe.track(anchor, TIME_BETA_ANCHOR, rows, *fine, cells=TIME_CELLS, row_storage='stored')]),
        Stage('time-validation', (report,), [
            recipe.command(recipe.experiments / 'validate_receiver_time_beta.py', '--model', recipe.model_out,
                           '--first-entry-tables', recipe.first, '--base', base, '--anchor', anchor,
                           '--output', report, '--align-glass-front', '--radii', *check_radii, *recipe.optical_options)]),
        Stage('time-manifest', (muon / 'first-time-beta.json',),
              action=lambda: _time_manifest(root=muon, base=base, anchor=anchor, report=report)),
    ]


def preparation(model: str | Path, root: str | Path, jobs: int, far_step_m: float | None = None) -> list[Stage]:
    """The stages of the bundle in the order they run (steps 1-6); ``jobs`` changes only the speed.

    Parameters
    ----------
    model : path
        Serialized model.
    root : path
        The bundle to build.
    jobs : int
        Workers of the stages that take a count.
    far_step_m : float, optional
        Closer rows of the Q1 atlases at large impact radii (:func:`far_rows`).

    Returns
    -------
    list of Stage
        Steps 1 to 6 of the module docstring, in the order they run.
    """
    checked = _check_model(model)
    root = Path(root).resolve()
    tables = root / 'tables'
    recipe = _Recipe(
        source_model=model, model=checked.model, glass_radius_m=checked.glass_radius_m, jobs=jobs, root=root,
        work=root / '.prepare', tables=tables, first=tables / 'first-entry', muon=tables / 'muon',
        model_out=root / 'model/bgvd-model.npz', far_step_m=far_step_m)
    stages = [_input_stage(recipe)]          # 1. inputs
    stages += _first_entry_stages(recipe)    # 2. first entry
    stages += _transport_stages(recipe)      # 3. directional transport
    stages += _preview_stages(recipe)        # 4. preview
    stages += _primary_stages(recipe)        # 5. primary atlases
    stages += _time_stages(recipe)           # 6. time anchors
    return stages


def _muon_entries(root: Path, shower: lighthit.shower.ShowerData) -> dict:
    """The tables of the muon manifest: the shower tables and the muon atlases of the bundle."""
    muon = root / 'tables/muon'
    return dict(
        rte_cache=shower.rte_cache, ge2_pack=shower.ge2_pack, ge2_band_fold=shower.ge2_band_fold,
        kernel_settings=shower.kernel_settings, primary_first_atlas=muon / 'q1-atlas',
        primary_ge2_atlas=muon / 'ge2-atlas',
        primary_first_beta=muon / 'first-beta/first-beta-charge.npz',
        primary_ge2_beta=muon / 'ge2-beta/beta-charge.npz',
        preview_atlas=muon / 'surface-preview/surface-preview.npz',
        preview_proposal_atlas=muon / 'preview-proposal.npz',
        primary_first_time_beta=muon / 'first-time-beta.json', primary_first_cubature=muon / 'surface-rule.npz')


def _check_inside_bundle(root: Path, shower: lighthit.shower.ShowerData, entries: dict) -> None:
    """Refuse a first-entry table directory or a runtime input outside the bundle."""
    inside = root.resolve()
    if not Path(shower.kernel_settings['first_entry_tables']).resolve().is_relative_to(inside):
        raise ValueError('first-entry tables escape bundle')
    for key, path in entries.items():
        if key != 'kernel_settings' and not Path(path).resolve().is_relative_to(inside):
            raise ValueError('runtime input escapes bundle')


def _load_routes(root: Path, shower: lighthit.shower.ShowerData) -> None:
    """Open every table of the shower and muon routes on the model of the bundle.

    Constructing :class:`lighthit.receiver_prompt.FirstEntryPrompt` is
    the check of the first-entry tables against the kernel; the object is
    not used afterwards.
    """
    tables = root / 'tables'
    model = load_model(root / 'model/bgvd-model.npz')
    engine = lighthit.shower.ShowerTransport(model.kernel(), shower)
    engine.tables()
    lighthit.receiver_prompt.FirstEntryPrompt(engine.kernel)
    muon_data = lighthit.muon.MuonData.load(tables / 'muon-data.pending.json')
    lighthit.muon.MuonTransport(model.kernel(), muon_data).tables()


def _promote_pending(tables: Path) -> None:
    """Rename the pending shower and muon manifests to their final names."""
    for name in ('shower', 'muon'):
        pending = json.loads((tables / (name + '-data.pending.json')).read_text())
        atomic_json(tables / (name + '-data.json'), pending)


def publish(root: str | Path) -> None:
    """Open every table of the shower and muon routes, then publish the two manifests (step 7).

    Writes the pending muon manifest, then constructs the shower transport,
    the first-entry prompt and the muon transport on the model of the
    bundle and loads their tables: every table an event route reads is
    opened and checked against the model. Only then the two pending
    manifests become ``shower-data.json`` and ``muon-data.json``.

    Parameters
    ----------
    root : path
        The bundle, with ``tables/shower-data.pending.json`` written by the
        ``fast-packs`` stage.

    Raises
    ------
    ValueError
        A table lies outside the bundle, or a table does not match the model.
    """
    root = Path(root)
    tables = root / 'tables'
    shower = lighthit.shower.ShowerData.load(tables / 'shower-data.pending.json')
    entries = _muon_entries(root, shower)
    _check_inside_bundle(root, shower, entries)
    lighthit.muon.write_manifest(tables / 'muon-data.pending.json', **entries)
    _load_routes(root, shower)
    _promote_pending(tables)


def identity(model: str | Path, far_step_m: float | None = None) -> dict:
    """What the tables of a bundle depend on.

    The recipe, the SHA256 of the model and of every source file of
    ``src/lighthit``, ``tools/tables`` and the receiver scripts of
    ``experiments``, and the versions of Python, numpy, scipy and numba.
    ``far_step_m`` is recorded when it is given, since it changes the rows.
    """
    paths = sorted((REPOSITORY / 'src/lighthit').rglob('*.py')) + sorted((REPOSITORY / 'tools/tables').glob('*.py'))
    paths += sorted((REPOSITORY / 'experiments').glob('*receiver*.py'))
    code = {str(path.relative_to(REPOSITORY)): digest(path) for path in paths}
    far = {} if far_step_m is None else dict(far_step_m=float(far_step_m))
    return dict(schema=RECIPE, model_sha256=digest(model), code=code, python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__, **far)


def check(root: str | Path, *, quick: bool = False) -> dict:
    """Verify a published bundle without writing; returns its ``bundle.json``.

    The inventory is compared with the files (sizes only when ``quick``)
    and the two route manifests are loaded.
    """
    root = Path(root).resolve()
    path = root / 'bundle.json'
    if not path.is_file():
        raise ValueError('bundle is incomplete: bundle.json has not been published')
    record = json.loads(path.read_text())
    if record.get('schema') != RECIPE or not record.get('complete'):
        raise ValueError('incomplete or unsupported bundle')
    verify_inventory(root, record['files'], quick=quick)
    lighthit.shower.ShowerData.load(root / 'tables/shower-data.json')
    lighthit.muon.MuonData.load(root / 'tables/muon-data.json')
    report_line('READY', root, '(sizes and manifests)' if quick else '(SHA256 verified)')
    return record


def main(argv: list[str] | None = None) -> int:
    """Verify an existing bundle or prepare a complete first-entry bundle."""
    parser = _argument_parser()
    args = parser.parse_args(argv)
    _check_arguments(parser, args)
    try:
        # Inspect the completed inventory, or resolve the optical inputs.
        if args.check:
            check(args.output, quick=args.quick)
            return 0
        root = args.output.resolve()
        stages = preparation(args.model, root, args.jobs, args.far_step)
        if args.plan:
            _print_plan(stages)
            return 0

        # Steps 1-7 of the module docstring: run the stages listed by
        # `preparation`, then publish.
        _prepare_bundle(root, args.model, stages, args.far_step)
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
        report_line('Build stopped:', error, stream=sys.stderr)
        return 1


def _argument_parser() -> argparse.ArgumentParser:
    """The command line of the builder."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--model', type=Path, help='serialized water, OM response and glass geometry')
    parser.add_argument('--output', type=Path, required=True, help='new standalone bundle directory')
    parser.add_argument('--jobs', type=int, default=1, help='independent preparation workers; not event threads')
    parser.add_argument('--far-step', type=float, metavar='M',
                        help='for water clearer than that of Baikal: muon rows at most M metres apart above '
                             f'{FAR_ROWS_FROM_M:g} m')
    parser.add_argument('--plan', action='store_true', help='print stages without writing files or building tables')
    parser.add_argument('--check', action='store_true', help='verify a completed, possibly relocated bundle')
    parser.add_argument('--quick', action='store_true',
                        help='with --check, verify existence and sizes instead of reading every array')
    return parser


def _check_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse combinations of options that name no task."""
    if args.jobs < 1:
        parser.error('--jobs must be positive')
    if args.far_step is not None and not args.far_step > 0:
        parser.error('--far-step must be positive')
    if args.quick and not args.check:
        parser.error('--quick requires --check')
    if args.plan and args.check:
        parser.error('--plan and --check are mutually exclusive')
    if not args.check and args.model is None:
        parser.error('--model is required for preparation')


def _print_plan(stages: list[Stage]) -> None:
    """Write the stages, their commands and their products as one JSON document."""
    records = [dict(name=stage.name, commands=stage.commands,
                    products=list(map(str, stage.products))) for stage in stages]
    report_line(json.dumps(dict(schema=RECIPE, stages=records), indent=2))


def _prepare_bundle(root: Path, model: Path, stages: list[Stage], far_step_m: float | None = None) -> None:
    """Run the stages and publish the bundle; a published bundle of the same identity is only checked."""
    signature = identity(model, far_step_m)
    if (root / 'bundle.json').exists():
        old = check(root)
        if old['identity'] != signature:
            raise ValueError('completed bundle has another model, recipe or environment')
        return

    def finalize() -> None:
        publish(root)
        atomic_json(root / 'bundle.json', dict(
            schema=RECIPE, complete=True, identity=signature,
            validation_scope='component and synthetic interpolation checks; full-event benchmark is separate',
            files=inventory(root, [root / 'model', root / 'tables']),
        ))

    Builder(root, signature).run(stages, finalize=finalize)
    check(root, quick=True)
    # The three lines tell the user which variables point the routes at the bundle.
    report_line('Set LIGHTHIT_DATA=' + str(root))
    report_line('Set LIGHTHIT_SHOWER_DATA=' + str(root / 'tables/shower-data.json'))
    report_line('Set LIGHTHIT_MUON_DATA=' + str(root / 'tables/muon-data.json'))


if __name__ == '__main__':
    raise SystemExit(main())
