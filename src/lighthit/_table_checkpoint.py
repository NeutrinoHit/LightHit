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
  slices of all arrays (in the order of the names) and its ``metadata``.

The JSON is replaced atomically (written beside and renamed). On opening,
a different signature refuses the folder, and every completed job is
checked against its SHA-256, so neither changed inputs nor damaged arrays
can enter a table.

Method
------
1. **Jobs** (:func:`radial_blocks`): two or three radii per job, the same
   for any number of workers.
2. **Open** (:class:`JoinedArrays`): new arrays after checking the free
   disk space, or the existing ones after checking the signature, the
   shapes and every checksum.
3. **Merge** (:meth:`JoinedArrays.merge`): write a job's values, flush,
   record its checksum and metadata.
4. **Run** (:func:`run_blocks`): the pending jobs in this process or in
   spawned worker processes, each merged as it finishes.
5. **Fingerprint** (:func:`source_fingerprint`): the SHA-256 of the code
   that builds a job; a finished job is reused only by the same one.
"""
from __future__ import annotations

import hashlib
import inspect
import io
import json
import shutil
from pathlib import Path
from typing import Callable

import numpy as np

#: Name of the progress file in the checkpoint folder.
PROGRESS_FILE = 'build-progress.json'


def radial_blocks(count: int) -> list[np.ndarray]:
    r"""Step 1: the radial indices ``0 .. count - 1`` split into jobs of two or three.

    ``count // 2`` jobs of nearly equal size: small jobs lose little work
    when a build stops, and the partition does not depend on the number of
    workers, so a build can resume with another one.

    Parameters
    ----------
    count : int
        Number of radii, at least 2.

    Returns
    -------
    list of int arrays

    Example
    -------
    >>> [block.tolist() for block in radial_blocks(5)]
    [[0, 1, 2], [3, 4]]
    """
    return np.array_split(np.arange(count),max(1,count//2))


def run_blocks(build: Callable[[dict], object], arguments: list[dict], pending: list[int], workers: int,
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
    from concurrent.futures import ProcessPoolExecutor, as_completed
    from multiprocessing import get_context
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context('spawn')) as pool:
        futures = {pool.submit(build, arguments[number]): number for number in pending}
        for future in as_completed(futures):
            merge(futures[future], future.result())


def source_fingerprint(files: list[str | Path], functions: tuple = (), *, numpy_version: bool = False) -> str:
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
    return hashlib.sha256(json.dumps(value,sort_keys=True,allow_nan=False).encode()).hexdigest()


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
    path=Path(path)
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


class JoinedArrays:
    r"""Step 2: the joined float64 arrays of a build and its progress (module docstring).

    Parameters
    ----------
    output : str or Path
        Checkpoint folder, created if needed.
    shapes : dict
        ``name -> shape`` of every joined array.
    contract : JSON-compatible object
        The inputs of the build; a folder with other inputs is refused.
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
    state : dict
        The content of the progress file.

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

    def __init__(self, output: str | Path, shapes: dict, contract: object, *, axis: int = 0) -> None:
        self.output=Path(output)
        self.output.mkdir(parents=True,exist_ok=True)
        self.path=self.output/PROGRESS_FILE
        self.axis=axis
        self.arrays={}
        key=signature(dict(contract=contract,shapes=shapes,axis=axis,dtype='float64'))
        if self.path.exists():
            # an existing build: the same inputs and shapes
            self.state=json.loads(self.path.read_text())
            if self.state['signature']!=key:
                raise ValueError('radial checkpoint inputs changed; choose a new directory')
            for name,shape in shapes.items():
                array=np.load(self.output/(name+'.npy'),mmap_mode='r+',allow_pickle=False)
                if array.shape!=tuple(shape) or array.dtype!=np.dtype(float):
                    raise ValueError('radial checkpoint array differs')
                self.arrays[name]=array
        else:
            # a new build: the arrays and their headers must fit on the disk
            required=0
            for shape in shapes.values():
                header=io.BytesIO()
                np.lib.format.write_array_header_1_0(header,dict(descr=np.dtype(float).str,fortran_order=False,shape=tuple(shape)))
                required+=int(np.prod(shape,dtype=object))*np.dtype(float).itemsize+header.tell()
            free=shutil.disk_usage(self.output).free
            if required>free:
                raise OSError(f'joined arrays need {required} bytes; only {free} bytes available')
            self.state=dict(signature=key,completed={})
            for name,shape in shapes.items():
                self.arrays[name]=np.lib.format.open_memmap(self.output/(name+'.npy'),mode='w+',dtype=float,shape=shape)
            atomic_json(self.path,self.state)
        for item in self.state['completed'].values():
            if self.digest(item['indices'])!=item['sha256']:
                raise ValueError('joined radial checkpoint checksum differs')

    def digest(self, indices: list[int]) -> str:
        r"""SHA-256 of the slices ``indices`` along the axis of all arrays, in the order of their names.

        Parameters
        ----------
        indices : list of int

        Returns
        -------
        str

        Example
        -------
        >>> import tempfile
        >>> folder = Path(tempfile.mkdtemp())
        >>> joined = JoinedArrays(folder, {'charge': (4, 2)}, {'g': 0.9})
        >>> joined.digest([0, 1]) == joined.digest([0, 1]), len(joined.digest([0, 1]))
        (True, 64)
        >>> shutil.rmtree(folder)
        """
        digest=hashlib.sha256()
        for name,array in sorted(self.arrays.items()):
            digest.update(name.encode())
            digest.update(np.ascontiguousarray(np.take(array,indices,axis=self.axis)).tobytes())
        return digest.hexdigest()

    def contains(self, number: int, indices: list[int]) -> bool:
        r"""Whether job ``number`` is merged; its indices must be those recorded.

        Parameters
        ----------
        number : int
        indices : list of int

        Returns
        -------
        bool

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
        old=self.state['completed'].get(str(number))
        if old is not None and old['indices']!=np.asarray(indices).tolist():
            raise ValueError('radial checkpoint partition changed')
        return old is not None

    def merge(self, number: int, indices: list[int], values: dict, *, metadata: object = None) -> None:
        r"""Step 3: write job ``number`` into the arrays and record it.

        Parameters
        ----------
        number : int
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
        indices=np.asarray(indices)
        for name,array in self.arrays.items():
            selection=[slice(None)]*array.ndim
            selection[self.axis]=indices
            array[tuple(selection)]=values[name]
            array.flush()
        self.state['completed'][str(number)]=dict(indices=indices.tolist(),sha256=self.digest(indices),metadata=metadata)
        atomic_json(self.path,self.state)

    def metadata(self, number: int) -> object:
        r"""The metadata recorded with job ``number``.

        Parameters
        ----------
        number : int

        Returns
        -------
        object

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
        return self.state['completed'][str(number)]['metadata']

    def discard(self, path: str | Path) -> None:
        r"""Remove the folder of a merged job, which must lie in ``output / blocks``.

        Parameters
        ----------
        path : str or Path

        Returns
        -------
        None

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
        path=Path(path).resolve()
        parent=(self.output/'blocks').resolve()
        if not path.is_relative_to(parent):
            raise ValueError('checkpoint cleanup escapes block directory')
        shutil.rmtree(path)
