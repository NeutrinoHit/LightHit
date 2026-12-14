r"""Checkpoints of the table builders: radial jobs joined into memory-mapped arrays.

Why
---
The order-1 glass tables (:class:`lighthit.receiver_geometry.ReceiverGeometry`,
:class:`lighthit.receiver_first_atlas.FirstEntryAtlas`,
:class:`lighthit.receiver_first_spectral.SpectralFirstEntry`) take hours.
Their builders split the radii into small jobs, run them in worker
processes and write each finished job into the joined arrays at once. An
interrupted build resumes with the jobs that are not yet in the arrays; the
values of a resumed build are bit for bit those of an uninterrupted one
(``tests/test_radial_checkpoints.py``). Only the preparation of tables uses
this module.

Format
------
A checkpoint is a folder:

* ``<name>.npy``: one float64 array per joined result, of its final shape,
  written in place through a memory map; job :math:`i` fills its radial
  indices along ``axis``;
* ``build-progress.json``: ``signature``, the SHA-256 of the canonical JSON
  of the build inputs (``contract``), the shapes, the axis and the dtype;
  and ``completed``, per job number its ``indices``, the SHA-256 of its
  slices of all arrays (in the order of the names) and its ``metadata``
  (:class:`Progress`, :class:`JobRecord`);
* ``blocks/<job>/``: the temporary folder of a job, written by the builder
  before the values are merged; :meth:`JoinedArrays.discard` removes it
  after the merge.

The JSON is replaced atomically (written beside and renamed). On opening,
a different signature refuses the folder, and every completed job is
checked against its SHA-256, so neither changed inputs nor damaged arrays
can enter a table.

Method
------
1. **Jobs** (:func:`radial_blocks`): two or three radii per job (one job
   when there is a single radius), the same for any number of workers.
2. **Open** (:class:`JoinedArrays`): the build signature, then either the
   existing arrays (signature, shapes) or new arrays (after checking the free
   disk space), then the checksum of every completed job.
3. **Merge** (:meth:`JoinedArrays.merge`): write a job's values, flush,
   record its checksum and metadata.
4. **Run** (:func:`run_blocks`): the pending jobs in this process or in
   spawned worker processes, each merged as it finishes.
5. **Fingerprint** (:func:`source_fingerprint`): the SHA-256 of the code
   that builds a job. The builder puts it into the ``contract`` of
   :class:`JoinedArrays`, so a checkpoint made by other code is refused at
   step 2 and a finished job is reused only by the same code.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Callable

import numpy as np

#: Name of the progress file in the checkpoint folder.
PROGRESS_FILE = 'build-progress.json'
#: Type of the joined arrays (float64: bit-for-bit resume).
DTYPE = np.dtype(float)


def radial_blocks(count: int) -> list[np.ndarray]:
    r"""Step 1: the radial indices ``0 .. count - 1`` split into jobs of two or three.

    ``count // 2`` jobs of nearly equal size (one job when ``count`` is 1):
    small jobs lose little work when a build stops, and the partition does
    not depend on the number of workers, so a build can resume with another
    one.

    Parameters
    ----------
    count : int
        Number of radii, at least 1.

    Returns
    -------
    list of int arrays

    Raises
    ------
    ValueError
        ``count`` is below 1: no radius, no job.

    Example
    -------
    >>> [block.tolist() for block in radial_blocks(5)]
    [[0, 1, 2], [3, 4]]
    >>> [block.tolist() for block in radial_blocks(2)]
    [[0, 1]]
    """
    if count < 1:
        raise ValueError(f'radial_blocks needs at least 1 radius, got {count}')
    n_jobs = max(1, count // 2)
    return np.array_split(np.arange(count), n_jobs)


def run_blocks(build: Callable[[dict], object], *, arguments: list[dict], pending: list[int], workers: int,
               merge: Callable[[int, object], None]) -> None:
    """Step 4: build the ``pending`` jobs and merge each as it finishes.

    One worker builds them here in order; more build them in processes
    started by ``spawn`` (no state of this process is inherited).

    Parameters
    ----------
    build : callable
        Builds the job of one ``arguments`` entry; a module-level function,
        so that a worker process can import it.
    arguments : list of dict
        Arguments of every job.
    pending : list of int
        Job numbers to build.
    workers : int
        Processes; 1 builds here.
    merge : callable
        Called with the job number and the result of ``build``.

    Returns
    -------
    None

    Example
    -------
    >>> done = []
    >>> run_blocks(build=len, arguments=[{'a': 1}, {'a': 1, 'b': 2}], pending=[1], workers=1,
    ...     merge=lambda number, result: done.append((number, result)))
    >>> done
    [(1, 2)]
    """
    if workers == 1:
        for number in pending:
            merge(number, build(arguments[number]))
        return
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        futures = {pool.submit(build, arguments[number]): number for number in pending}
        for future in as_completed(futures):
            merge(futures[future], future.result())


def source_fingerprint(files: list[str | Path], functions: tuple[Callable, ...] = (), *, numpy_version: bool = False) -> str:
    """Step 5: SHA-256 of the given source files, then the source of the given functions, then the numpy version.

    Parameters
    ----------
    files : list of str or Path
        Source files, read as bytes in this order.
    functions : tuple of functions
        Their source (:func:`inspect.getsource`) is added after the files.
    numpy_version : bool
        Add ``numpy.__version__`` at the end.

    Returns
    -------
    str
        Hexadecimal digest.

    Example
    -------
    >>> len(source_fingerprint([__file__], (radial_blocks,), numpy_version=True))
    64
    """
    digest = hashlib.sha256()
    for path in files:
        digest.update(Path(path).read_bytes())
    for function in functions:
        digest.update(inspect.getsource(function).encode())
    if numpy_version:
        digest.update(np.__version__.encode())
    return digest.hexdigest()


def signature(value: object) -> str:
    r"""SHA-256 of the canonical JSON (sorted keys, no NaN) of ``value``.

    Parameters
    ----------
    value : JSON-compatible object

    Returns
    -------
    str
        Hexadecimal digest.

    Example
    -------
    >>> signature({'b': 1, 'a': 2}) == signature({'a': 2, 'b': 1})
    True
    """
    text = json.dumps(value, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def atomic_json(path: str | Path, value: object) -> None:
    r"""Write ``value`` as JSON to ``path`` by writing a temporary file beside it and renaming it.

    A reader sees the old file or the new one, never a part.

    Parameters
    ----------
    path : str or Path
    value : JSON-compatible object

    Returns
    -------
    None

    Example
    -------
    >>> import tempfile
    >>> folder = Path(tempfile.mkdtemp())
    >>> atomic_json(folder / 'state.json', {'done': [1, 2]})
    >>> json.loads((folder / 'state.json').read_text())
    {'done': [1, 2]}
    >>> shutil.rmtree(folder)
    """
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)




@dataclass
class JobRecord:
    r"""A merged job: where it lies, the checksum of its slices and what the builder noted.

    Attributes
    ----------
    indices : list of int
        Radial indices of the job along the axis.
    sha256 : str
        :meth:`JoinedArrays.digest` of its slices, taken at the merge.
    metadata : object
        JSON-compatible note of the builder (times, bounds), or ``None``.

    Example
    -------
    >>> JobRecord.from_json(JobRecord(indices=[0, 1], sha256='ab', metadata=None).to_json())
    JobRecord(indices=[0, 1], sha256='ab', metadata=None)
    """
    indices: list[int]
    sha256: str
    metadata: object = None

    def to_json(self) -> dict:
        """The record as it is written to the progress file."""
        return dict(indices=self.indices, sha256=self.sha256, metadata=self.metadata)

    @classmethod
    def from_json(cls, value: dict) -> JobRecord:
        """The record from its entry of the progress file."""
        return cls(indices=value['indices'], sha256=value['sha256'], metadata=value['metadata'])


@dataclass
class Progress:
    r"""The content of the progress file: the build signature and the merged jobs.

    Attributes
    ----------
    signature : str
        :func:`build_signature` of the inputs, the shapes, the axis and the dtype.
    completed : dict
        Job number (as text, the key of a JSON object) to :class:`JobRecord`.

    Example
    -------
    >>> progress = Progress(signature='s', completed={'0': JobRecord([0, 1], 'ab')})
    >>> Progress.from_json(progress.to_json()) == progress
    True
    """
    signature: str
    completed: dict[str, JobRecord] = field(default_factory=dict)

    def to_json(self) -> dict:
        """The progress as it is written to the progress file."""
        return dict(signature=self.signature,
                    completed={number: record.to_json() for number, record in self.completed.items()})

    @classmethod
    def from_json(cls, value: dict) -> Progress:
        """The progress from the content of the progress file."""
        return cls(signature=value['signature'],
                   completed={number: JobRecord.from_json(record) for number, record in value['completed'].items()})


def build_signature(contract: object, shapes: dict[str, tuple[int, ...]], axis: int) -> str:
    r"""Signature of a build: its inputs, the shapes of the arrays, the radial axis and the dtype.

    A checkpoint folder is reused only when this signature is the same.

    Parameters
    ----------
    contract : JSON-compatible object
        The inputs of the build.
    shapes : dict
        ``name -> shape`` of every joined array.
    axis : int
        Radial axis of the arrays.

    Returns
    -------
    str
        :func:`signature` of the four.

    Example
    -------
    The shape changes the signature:

    >>> build_signature({'g': 0.9}, {'a': (4, 2)}, axis=0) == build_signature({'g': 0.9}, {'a': (5, 2)}, axis=0)
    False
    """
    return signature(dict(contract=contract, shapes=shapes, axis=axis, dtype='float64'))


def npy_file_bytes(shape: tuple[int, ...]) -> int:
    r"""Size of the ``.npy`` file of a float64 array: its header (format 1.0) plus 8 bytes per element.

    Parameters
    ----------
    shape : tuple of int

    Returns
    -------
    int
        Bytes.

    Example
    -------
    The size of the file that :func:`numpy.lib.format.open_memmap` writes for a
    4 x 2 array; the 8 x 8 bytes of data are the rest after the header:

    >>> import tempfile
    >>> folder = Path(tempfile.mkdtemp())
    >>> array = np.lib.format.open_memmap(folder / 'a.npy', mode='w+', dtype=float, shape=(4, 2))
    >>> array.flush()
    >>> npy_file_bytes((4, 2)) == (folder / 'a.npy').stat().st_size
    True
    >>> npy_file_bytes((8, 2)) - npy_file_bytes((4, 2))
    64
    >>> del array
    >>> shutil.rmtree(folder)
    """
    header = io.BytesIO()
    np.lib.format.write_array_header_1_0(header, dict(descr=DTYPE.str, fortran_order=False, shape=tuple(shape)))
    n_elements = int(np.prod(shape, dtype=object))
    return n_elements * DTYPE.itemsize + header.tell()


def check_free_space(output: Path, shapes: dict[str, tuple[int, ...]]) -> None:
    r"""Refuse the build when the joined arrays do not fit on the disk of ``output``.

    Parameters
    ----------
    output : Path
        An existing folder on the disk to be used.
    shapes : dict
        ``name -> shape`` of every joined array.

    Returns
    -------
    None

    Raises
    ------
    OSError
        The files of :func:`npy_file_bytes` together exceed the free space.

    Example
    -------
    >>> import tempfile
    >>> folder = Path(tempfile.mkdtemp())
    >>> check_free_space(folder, {'charge': (4, 2)})
    >>> try:
    ...     check_free_space(folder, {'charge': (10 ** 15, 10 ** 6)})
    ... except OSError as error:
    ...     print(str(error).startswith('joined arrays need'))
    True
    >>> shutil.rmtree(folder)
    """
    required = sum(npy_file_bytes(shape) for shape in shapes.values())
    free = shutil.disk_usage(output).free
    if required > free:
        raise OSError(f'joined arrays need {required} bytes; only {free} bytes available')


class JoinedArrays:
    r"""Step 2: the joined float64 arrays of a build and its progress (module docstring).

    Parameters
    ----------
    output : str or Path
        Checkpoint folder, created if needed.
    shapes : dict
        ``name -> shape`` of every joined array.
    contract : JSON-compatible object
        The inputs of the build; a folder with other inputs is refused. The
        builder puts the :func:`source_fingerprint` of its code here.
    axis : int
        Radial axis of the arrays.

    Attributes
    ----------
    output : Path
    path : Path
        ``output / build-progress.json``.
    axis : int
    arrays : dict
        ``name -> numpy.memmap``.
    progress : Progress
        The content of the progress file.

    Raises
    ------
    ValueError
        The folder holds a build with other inputs or shapes, or the slices of
        a completed job do not match their checksum.
    OSError
        A new build does not fit on the disk.

    Example
    -------
    >>> import tempfile
    >>> folder = Path(tempfile.mkdtemp())
    >>> joined = JoinedArrays(folder, {'charge': (4, 2)}, {'g': 0.9})
    >>> joined.merge(0, [0, 1], {'charge': np.ones((2, 2))}, metadata={'seconds': 1.0})
    >>> again = JoinedArrays(folder, {'charge': (4, 2)}, {'g': 0.9})
    >>> again.contains(0, [0, 1]), again.contains(1, [2, 3]), again.metadata(0)
    (True, False, {'seconds': 1.0})
    >>> shutil.rmtree(folder)
    """

    def __init__(self, output: str | Path, shapes: dict[str, tuple[int, ...]], contract: object, *,
                 axis: int = 0) -> None:
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=True)
        self.path = self.output / PROGRESS_FILE
        self.axis = axis
        signature_of_build = build_signature(contract, shapes, axis)
        if self.path.exists():
            self.progress, self.arrays = self._open_existing(shapes, signature_of_build)
        else:
            self.progress, self.arrays = self._create_new(shapes, signature_of_build)
        self._verify_checksums()

    def _open_existing(self, shapes: dict[str, tuple[int, ...]],
                       signature_of_build: str) -> tuple[Progress, dict[str, np.memmap]]:
        """An existing build: the same inputs and shapes (module docstring, step 2)."""
        progress = Progress.from_json(json.loads(self.path.read_text()))
        if progress.signature != signature_of_build:
            raise ValueError(f'radial checkpoint inputs changed in {self.output}; choose a new directory')
        arrays = {}
        for name, shape in shapes.items():
            array = np.load(self.output / (name + '.npy'), mmap_mode='r+', allow_pickle=False)
            if array.shape != tuple(shape) or array.dtype != DTYPE:
                raise ValueError(f'radial checkpoint array {name!r} in {self.output} has shape {array.shape}, '
                                 f'dtype {array.dtype}; expected {tuple(shape)}, {DTYPE}')
            arrays[name] = array
        return progress, arrays

    def _create_new(self, shapes: dict[str, tuple[int, ...]],
                    signature_of_build: str) -> tuple[Progress, dict[str, np.memmap]]:
        """A new build: the arrays and their headers must fit on the disk (module docstring, step 2)."""
        check_free_space(self.output, shapes)
        progress = Progress(signature=signature_of_build)
        arrays = {name: np.lib.format.open_memmap(self.output / (name + '.npy'), mode='w+', dtype=DTYPE, shape=shape)
                  for name, shape in shapes.items()}
        atomic_json(self.path, progress.to_json())
        return progress, arrays

    def _verify_checksums(self) -> None:
        """Every completed job must still have the checksum recorded at its merge."""
        for number, record in self.progress.completed.items():
            if self.digest(record.indices) != record.sha256:
                raise ValueError(f'joined radial checkpoint checksum differs for job {number} '
                                 f'(indices {record.indices}) in {self.output}')

    def digest(self, indices: list[int]) -> str:
        r"""SHA-256 of the slices ``indices`` along the axis of all arrays, in the order of their names.

        Parameters
        ----------
        indices : list of int
            Radial indices of the job along the axis.

        Returns
        -------
        str
            Hexadecimal digest.

        Example
        -------
        >>> import tempfile
        >>> folder = Path(tempfile.mkdtemp())
        >>> joined = JoinedArrays(folder, {'charge': (4, 2)}, {'g': 0.9})
        >>> joined.digest([0, 1]) == joined.digest([0, 1]), len(joined.digest([0, 1]))
        (True, 64)
        >>> shutil.rmtree(folder)
        """
        digest = hashlib.sha256()
        for name, array in sorted(self.arrays.items()):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(np.take(array, indices, axis=self.axis)).tobytes())
        return digest.hexdigest()

    def contains(self, number: int, indices: list[int]) -> bool:
        r"""Whether job ``number`` is merged; its indices must be those recorded.

        Parameters
        ----------
        number : int
            Job number, the index into :func:`radial_blocks`.
        indices : list of int
            Radial indices of the job along the axis.

        Returns
        -------
        bool

        Raises
        ------
        ValueError
            The job is recorded with other indices (the radial partition changed).

        Example
        -------
        >>> import tempfile
        >>> folder = Path(tempfile.mkdtemp())
        >>> joined = JoinedArrays(folder, {'charge': (4, 2)}, {'g': 0.9})
        >>> joined.contains(0, [0, 1])
        False
        >>> joined.merge(0, [0, 1], {'charge': np.ones((2, 2))})
        >>> joined.contains(0, [0, 1])
        True
        >>> shutil.rmtree(folder)
        """
        record = self.progress.completed.get(str(number))
        if record is None:
            return False
        requested = np.asarray(indices).tolist()
        if record.indices != requested:
            raise ValueError(f'radial checkpoint partition changed: job {number} is recorded with indices '
                             f'{record.indices}, requested {requested}')
        return True

    def merge(self, number: int, indices: list[int], values: dict[str, np.ndarray], *,
              metadata: object = None) -> None:
        r"""Step 3: write job ``number`` into the arrays and record it.

        Parameters
        ----------
        number : int
            Job number.
        indices : list of int
            Its radial indices.
        values : dict
            ``name -> array`` with the length of ``indices`` along the axis.
        metadata : JSON-compatible object, optional
            Kept with the job (times, bounds).

        Returns
        -------
        None

        Example
        -------
        >>> import tempfile
        >>> folder = Path(tempfile.mkdtemp())
        >>> joined = JoinedArrays(folder, {'charge': (4, 2)}, {'g': 0.9})
        >>> joined.merge(1, [2, 3], {'charge': np.full((2, 2), 2.0)}, metadata={'seconds': 3.0})
        >>> np.asarray(joined.arrays['charge'])[:, 0].tolist()
        [0.0, 0.0, 2.0, 2.0]
        >>> shutil.rmtree(folder)
        """
        indices = np.asarray(indices)
        for name, array in self.arrays.items():
            selection = [slice(None)] * array.ndim
            selection[self.axis] = indices
            array[tuple(selection)] = values[name]
            array.flush()
        record = JobRecord(indices=indices.tolist(), sha256=self.digest(indices), metadata=metadata)
        self.progress.completed[str(number)] = record
        atomic_json(self.path, self.progress.to_json())

    def metadata(self, number: int) -> object:
        r"""The metadata recorded with job ``number``.

        Parameters
        ----------
        number : int
            Job number.

        Returns
        -------
        object
            What was given to :meth:`merge`.

        Example
        -------
        >>> import tempfile
        >>> folder = Path(tempfile.mkdtemp())
        >>> joined = JoinedArrays(folder, {'charge': (4, 2)}, {'g': 0.9})
        >>> joined.merge(0, [0, 1], {'charge': np.ones((2, 2))}, metadata={'seconds': 1.0})
        >>> joined.metadata(0)
        {'seconds': 1.0}
        >>> shutil.rmtree(folder)
        """
        return self.progress.completed[str(number)].metadata

    def discard(self, path: str | Path) -> None:
        r"""Remove the folder of a merged job, which must lie in ``output / blocks``.

        Parameters
        ----------
        path : str or Path
            The folder of the job (``blocks/<job>``).

        Returns
        -------
        None

        Raises
        ------
        ValueError
            ``path`` lies outside ``output / blocks``.

        Example
        -------
        >>> import tempfile
        >>> folder = Path(tempfile.mkdtemp())
        >>> joined = JoinedArrays(folder, {'charge': (4, 2)}, {'g': 0.9})
        >>> (folder / 'blocks' / 'job-0').mkdir(parents=True)
        >>> joined.discard(folder / 'blocks' / 'job-0')
        >>> (folder / 'blocks' / 'job-0').exists()
        False
        >>> shutil.rmtree(folder)
        """
        path = Path(path).resolve()
        parent = (self.output / 'blocks').resolve()
        if not path.is_relative_to(parent):
            raise ValueError(f'checkpoint cleanup escapes block directory: {path} is not in {parent}')
        shutil.rmtree(path)
