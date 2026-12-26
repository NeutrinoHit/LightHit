r"""Prepared runtime tables: file check and compact transport (``lighthit-tables``).

Why
---
A runtime bundle (``bundle.json`` with the SHA256 of every file) can be
distributed in three forms, all read by the same loaders once installed:

* full: the bundle itself;
* exact (``pack``): primary arrays only, the derived arrays are rebuilt at
  installation by LightHit's own builders; event answers change only by
  floating-point round-off;
* reduced (``pack --tolerance 1e-7 --drop-rte-order1``): primary arrays also
  in reduced form, with a recorded maximum row error.

``verify`` checks the files of a runtime against ``bundle.json``; after
``unpack`` it checks the exact files and lists the rebuilt and reduced ones.

Notation
--------
A row runs along the encoded axis: typically time for a CDF and frequency
for an RTE field.

=====================================  ====================  ========================================
symbol                                 code                  meaning
=====================================  ====================  ========================================
:math:`x`                              ``rows``              samples of one row
:math:`n`                              ``row_length``        samples per row
:math:`s`                              ``scale``             :math:`\max|x|`, or 1 for a zero row
:math:`\hat x`                         ``restored``          row after encoding and decoding
:math:`\varepsilon` ``max_row_error``                        :math:`\max|\hat x - x| / s`, over rows
:math:`r`                              ``rank``              number of POD vectors kept
itemsize                               ``np.dtype(dtype)``   bytes per stored coefficient
                                       ``.itemsize``
:math:`\tau`                           ``tolerance``         largest accepted :math:`\varepsilon`
=====================================  ====================  ========================================

Q1 is the light scattered exactly once; its tables are read from the
first-entry directory (``tables/first-entry``). POD is the proper orthogonal
decomposition: each normalised row :math:`x/s` is projected on the leading
right singular vectors of all rows of the group. A CDF is a cumulative
distribution of arrival time; a field is a complex RTE coefficient table.

The coefficients of the RTE cache have the layout ``coefficients[..., order]``:
``order = 0`` (``RTE_ORDER1``) is exactly one scattering, ``order = 1``
(``RTE_ORDER_GE2``) is two or more scatterings.

Method
------
1. Catalogue and copy the primary tables:

   1.1. with ``--deflate``, write the large exact ``.npy`` files
        byte-shuffled and deflated;

2. In reduced form, encode normalized rows and measure their reconstruction.
3. Seal the transport with file hashes.
4. On unpack:

   4.1. check the transport against its hashes;
   4.2. copy the exactly transported files;
   4.3. decode the reduced rows;
   4.4. rebuild the derived arrays;
   4.5. mark the omitted order-1 moments, then verify the exact files against
   the original hashes.

``pack`` keeps the primary arrays and drops every array that LightHit
rebuilds from them with its own builders: the Q1 time integrals, the coarse
Q1 time atlas, the spectral Q1 bands, the order >=2 spline pack and its band
fold. This step is exact up to the platform's floating-point libraries.

With ``--tolerance`` the large primary arrays are also stored in reduced
form. Smooth CDF tables (the geometry hit branches and the Q1 reference) are
POD factors along their time axis; the remaining CDFs and the complex RTE
coefficients are row-scaled single precision. Each row keeps its float64
scale and, for CDFs, its exact first and last values; rows that were
monotone or nonnegative are projected back onto that set, which cannot
increase the maximum error (the argument is in ``_rescale_and_project``). The muon atlases pin each row file by SHA256
and are always kept exact. The recorded error is the maximum over rows of
the absolute error divided by the row's largest magnitude.

The codec of a group (``_encoding``): POD is tried with the smallest rank
that meets :math:`\tau`, first in single and then in double precision. POD
is kept only if it stores fewer bytes per row than row-scaled single
precision does, :math:`r \cdot \mathrm{itemsize} < n \cdot
\mathrm{itemsize}_{\mathrm{single}}` (:math:`n` is the row length);
otherwise the row-scaled single-precision form is used, if it meets
:math:`\tau`.

For the analytic CDF family in ``notebooks/compact.ipynb``, a tolerance of
``1e-6`` gives a rank-five single-precision POD with maximum normalized
error ``1.64e-7``. ``scripts/flash_demo_measurements.py`` reproduces this test.

``--drop-rte-order1`` omits the order-1 moments of the RTE tables. The
shower and muon routes take Q1 from the first-entry pencil tables and read
the RTE metadata at event time. The order >=2 moments rebuild the spline
pack. The unpacked order-1 coefficients are NaN, so a flash that reads them
fails visibly.

``--deflate`` stores the remaining .npy arrays and all factors byte-shuffled
and deflated with the standard library; decoding is bit-exact.

``unpack`` writes a complete runtime directory; loaders and event code are
unchanged. It refuses to finish if an exactly transported file differs from
its recorded SHA256. ``compare`` reports array differences between two
runtimes. Pack and unpack record time, peak memory and file SHA256 against
the source.

Block sizes
-----------
The block sizes below only bound the peak memory of a pass over large
arrays; they do not change any result. A pass holds one block and its result:
4 MiB when hashing (``DIGEST_BLOCK_BYTES``), 64 MiB and its deflated copy
(``SHZ_BLOCK_BYTES``), and for the blocks of rows the length of a row in bytes
times ``ERROR_BLOCK_ROWS``, ``POD_BLOCK_ROWS`` or ``DIFFERENCE_BLOCK_ROWS``: 128,
256 and 0.06 MiB for a row of 512 ``float64``. ``pack`` and ``unpack`` record the
time and the peak memory in their manifests.

Manifest entries
----------------
``compact.json`` lists one entry per file of the source bundle. Every entry
has ``path``, ``size``, ``sha256`` and ``kind``; the other keys depend on the
kind.

=======  =============================================================================
kind     further keys
=======  =============================================================================
file     ``stored``: ``"shz"`` when the file is shuffled and deflated
derived  ``recipe``: the key of :data:`RECIPES` that rebuilds the file
coded    ``group``, ``shape``, ``axis``: an ``.npy`` file coded as rows
npz      ``group``, ``axis``, ``members`` (name and compression method of each
         archive member, in archive order), ``coded`` (the coded members),
         ``shapes`` (shape of each coded member), ``order1`` (``"nan"`` when
         the order-1 moments were omitted, else ``None``)
=======  =============================================================================

Shuffled-deflate file
---------------------
``MAGIC``, the deflated blocks, the JSON metadata, and the length of the
metadata as ``TRAILER_LENGTH_BYTES`` bytes, little-endian.
"""
from __future__ import annotations

import argparse
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
import functools
import hashlib
import io
import json
import os
from pathlib import Path
import resource
import shutil
import sys
import time
from typing import Any, NamedTuple
import zipfile
import zlib

import numpy as np
from numpy.linalg import qr, svd

SCHEMA = 'lighthit/compact-bundle/1'
FIRST = 'tables/first-entry/'
DERIVED = {
    'q1-integral': [FIRST + 'q1-reference/' + b + '_integral.npy' for b in ('hit', 'miss')],
    'q1-adaptive': [FIRST + 'q1-adaptive/' + b + '_' + n + '.npy' for b in ('hit', 'miss')
                    for n in ('cdf', 'integral', 'charge', 'time_error', 'quad_coarse', 'quad_fine')],
    'q1-bands': [FIRST + 'q1-bands/' + b + '_' + n + '.npy' for b in ('hit', 'miss')
                 for n in ('cdf', 'charge', 'error', 'quad_coarse', 'quad_fine')],
    'ge2': ['tables/ge2-band-fold/folded.npy']}
#: Index of the order >= 2 pack. It names the arrays of the pack, which the
#: recipe ``'ge2'`` rebuilds too (:func:`_derived_products`).
GE2_PACK_INDEX = 'tables/ge2-pack/pack.json'
ORDER = ('q1-integral', 'q1-adaptive', 'q1-bands', 'ge2')

RTE_GROUP = 'rte-cache'
RTE_ORDER1 = 0
RTE_ORDER_GE2 = 1

#: Bytes read per block when hashing a file.
DIGEST_BLOCK_BYTES = 1 << 22
#: Bytes of one shuffled-deflate block (``shz_write``).
SHZ_BLOCK_BYTES = 1 << 26
#: Level of zlib's default compression (``Z_DEFAULT_COMPRESSION`` is level 6).
ZLIB_DEFAULT_LEVEL = 6
#: Rows per block of the error check.
ERROR_BLOCK_ROWS = 1 << 15
#: Rows per block of the QR reduction of the POD basis.
POD_BLOCK_ROWS = 1 << 16
#: Rows per block of ``compare``, so that memory-mapped tables stay on disk.
DIFFERENCE_BLOCK_ROWS = 16
#: Leading singular values written to the report of a POD group.
SINGULAR_VALUES_REPORTED = 128
#: Files listed in the error of a failed transport check.
FILES_LISTED = 10
#: An ``.npy`` file smaller than this is copied instead of deflated.
DEFLATE_MIN_BYTES = 1 << 20


@dataclass(frozen=True)
class CodedGroup:
    """A set of tables that share one row codec."""

    name: str
    """Group name; also the name of its factor directory."""
    glob: str
    """Files of the group, as a glob relative to the bundle root."""
    npz_members: tuple[str, ...] | None
    """Members to code when the files are ``.npz`` archives; ``None`` for ``.npy``."""
    row_axis: int
    """Axis along which a row runs."""
    codec: str
    """``'pod'`` or ``'scaled32'``."""
    kind: str
    """``'cdf'`` keeps the endpoints and the monotone and nonnegative flags;
    ``'field'`` keeps only the row scale."""


# The muon atlases are absent on purpose: their manifests pin every row
# file by SHA256 and the loaders verify it, so they travel exactly.
GROUPS = [
    CodedGroup(name='geometry-hit', glob=FIRST + 'geometry/hit_cdf.npy',
               npz_members=None, row_axis=2, codec='pod', kind='cdf'),
    CodedGroup(name='geometry-primary-hit', glob=FIRST + 'geometry-primary/hit_cdf.npy',
               npz_members=None, row_axis=2, codec='pod', kind='cdf'),
    CodedGroup(name='q1-reference-hit', glob=FIRST + 'q1-reference/hit_cdf.npy',
               npz_members=None, row_axis=2, codec='pod', kind='cdf'),
    CodedGroup(name='geometry-miss', glob=FIRST + 'geometry/miss_cdf.npy',
               npz_members=None, row_axis=2, codec='scaled32', kind='cdf'),
    CodedGroup(name='geometry-primary-miss', glob=FIRST + 'geometry-primary/miss_cdf.npy',
               npz_members=None, row_axis=2, codec='scaled32', kind='cdf'),
    CodedGroup(name='q1-reference-miss', glob=FIRST + 'q1-reference/miss_cdf.npy',
               npz_members=None, row_axis=2, codec='pod', kind='cdf'),
    CodedGroup(name=RTE_GROUP, glob='tables/rte-cache/directional-*.npz',
               npz_members=('coefficients',), row_axis=0, codec='scaled32', kind='field')]

#: Name of the coefficients among the factors stored for each array (a file name).
FACTOR_COEFFICIENTS = 'coef'
MONOTONE = 1 << 0
NONNEGATIVE = 1 << 1
#: Earliest date of the ZIP format (DOS date). A fixed stamp makes a rewritten
#: archive byte-reproducible.
ZIP_EPOCH = (1980, 1, 1, 0, 0, 0)


# ---------------------------------------------------------------- files and memory

def digest(path: str | Path) -> str:
    """Return the SHA256 hex digest, streaming the file in blocks.

    Parameters
    ----------
    path : str or Path
        File to hash.

    Returns
    -------
    str
        File digest, with the spelling used by the manifest.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "empty"
    ...     path.touch()
    ...     digest(path) == hashlib.sha256(b"").hexdigest()
    True
    """
    checksum = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(DIGEST_BLOCK_BYTES), b''):
            checksum.update(block)
    return checksum.hexdigest()


def peak_bytes() -> dict[str, int]:
    """Read resident memory high-water marks in bytes.

    Returns
    -------
    dict of str to int
        High-water mark of this process and of its largest child.
        Darwin reports bytes and Linux reports KiB.

    Example
    -------
    >>> sorted(peak_bytes())
    ['largest_child', 'self']
    """
    scale = 1 if sys.platform == 'darwin' else 1024
    own = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale
    children = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * scale
    return dict(self=int(own), largest_child=int(children))


@contextmanager
def _timed(timings: dict[str, float], name: str) -> Iterator[None]:
    """Record in ``timings[name]`` the seconds spent in the ``with`` body.

    Example
    -------
    >>> timings = {}
    >>> with _timed(timings, "step"):
    ...     pass
    >>> timings["step"] >= 0.0
    True
    """
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = time.perf_counter() - start


def _parallel(function: Callable, pairs: Sequence[tuple], jobs: int) -> None:
    """Call ``function(*pair)`` for every pair in worker processes.

    The results are discarded; an exception raised in a worker is raised here.
    """
    if not pairs:
        return
    with ProcessPoolExecutor(max_workers=max(1, min(jobs, len(pairs)))) as pool:
        for _ in pool.map(function, *zip(*pairs)):
            pass


def _write_json_line(value: Any, *, indent: int | None = None) -> None:
    """Write ``value`` as JSON to standard output, the output of the command."""
    sys.stdout.write(json.dumps(value, indent=indent) + "\n")
    sys.stdout.flush()


# ---------------------------------------------------------------- shuffled deflate store

MAGIC = b'LHSHZ1\n'
#: Bytes of the little-endian length of the JSON metadata that ends a ``.shz`` file.
TRAILER_LENGTH_BYTES = 8


class NpyHeader(NamedTuple):
    """Header of an NPY file."""

    shape: tuple[int, ...]
    size_bytes: int
    """Offset of the first data byte: the length of magic and header."""


def _npy_header(stream) -> NpyHeader:
    """Read the NPY header at the start of an open binary ``stream``.

    Example
    -------
    >>> buffer = io.BytesIO()
    >>> np.save(buffer, np.zeros((2, 3)))
    >>> _ = buffer.seek(0)
    >>> header = _npy_header(buffer)
    >>> header.shape, header.size_bytes == len(buffer.getvalue()) - 48
    ((2, 3), True)
    """
    version = np.lib.format.read_magic(stream)
    read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                   else np.lib.format.read_array_header_2_0)
    shape = read_header(stream)[0]
    return NpyHeader(shape=shape, size_bytes=stream.tell())


def shz_write(path: str | Path, array: np.ndarray, prefix: bytes = b'',
              level: int = ZLIB_DEFAULT_LEVEL) -> None:
    """Shuffle bytes of C-order array elements and deflate each block.

    A block groups the first byte of each element, then the second, and
    so on. The trailer records the lengths of the compressed blocks and
    the input shape and type.

    Parameters
    ----------
    path : str or Path
        Output file; its directory is created. The file appears only when
        complete.
    array : ndarray
        Array to store.
    prefix : bytes
        Set to retain an original NPY header verbatim.
    level : int
        zlib compression level; the default is the default level of zlib.

    Returns
    -------
    None
        The compressed array is written to ``path``.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "rows.shz"
    ...     shz_write(path, np.arange(3))
    ...     shz_read(path).tolist()
    [0, 1, 2]
    """
    array = np.asarray(array)
    flat = array.reshape(-1)
    item_bytes = array.dtype.itemsize
    step = max(1, SHZ_BLOCK_BYTES // item_bytes)
    sizes = []
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('wb') as stream:
        stream.write(MAGIC)
        for start in range(0, len(flat), step):
            part = np.ascontiguousarray(flat[start:start + step])
            shuffled = part.view(np.uint8).reshape(-1, item_bytes).T.tobytes()
            compressed = zlib.compress(shuffled, level)
            stream.write(compressed)
            sizes.append(len(compressed))
        metadata = json.dumps(dict(dtype=array.dtype.str, shape=list(array.shape), step=step,
                                   sizes=sizes, prefix=prefix.hex())).encode()
        stream.write(metadata)
        stream.write(len(metadata).to_bytes(TRAILER_LENGTH_BYTES, 'little'))
    temporary.replace(path)


def shz_meta(path: str | Path) -> dict:
    """Read the JSON trailer of a shuffled array.

    Parameters
    ----------
    path : str or Path
        File written by :func:`shz_write`.

    Returns
    -------
    dict
        Shape, dtype, block sizes, block length in elements and header.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "rows.shz"
    ...     shz_write(path, np.zeros((2, 3)))
    ...     shz_meta(path)["shape"]
    [2, 3]
    """
    with open(path, 'rb') as stream:
        stream.seek(-TRAILER_LENGTH_BYTES, os.SEEK_END)
        length = int.from_bytes(stream.read(TRAILER_LENGTH_BYTES), 'little')
        stream.seek(-TRAILER_LENGTH_BYTES - length, os.SEEK_END)
        return json.loads(stream.read(length))


def shz_read(path: str | Path, out: np.ndarray | None = None) -> np.ndarray:
    """Inflate each block and restore the original element byte order.

    Parameters
    ----------
    path : str or Path
        File written by :func:`shz_write`.
    out : ndarray, optional
        C-order array of the stored shape and type to fill, for example a
        memory map; a new array is made if omitted.

    Returns
    -------
    ndarray
        Decoded array, written into the supplied C-order ``out`` if given.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "rows.shz"
    ...     shz_write(path, np.array([1.0, 2.0]))
    ...     shz_read(path).tolist()
    [1.0, 2.0]
    """
    metadata = shz_meta(path)
    dtype = np.dtype(metadata['dtype'])
    array = np.empty(metadata['shape'], dtype) if out is None else out
    flat = array.reshape(-1)
    with open(path, 'rb') as stream:
        if stream.read(len(MAGIC)) != MAGIC:
            raise ValueError('not a shuffled array file: ' + str(path))
        for block, size in enumerate(metadata['sizes']):
            raw = np.frombuffer(zlib.decompress(stream.read(size)), np.uint8).reshape(dtype.itemsize, -1)
            start = block * metadata['step']
            flat[start:start + raw.shape[1]] = np.ascontiguousarray(raw.T).view(dtype).reshape(-1)
    return array


def npy_to_shz(source: str | Path, target: str | Path) -> str:
    """Compress an NPY array while retaining its header.

    Parameters
    ----------
    source : str or Path
        NPY file.
    target : str or Path
        Shuffled compressed file to write.

    Returns
    -------
    str
        Path of the shuffled compressed array.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     source = Path(directory) / "input.npy"
    ...     np.save(source, np.arange(3))
    ...     path = npy_to_shz(source, source.with_suffix(".shz"))
    ...     shz_read(path).tolist()
    [0, 1, 2]
    """
    with open(source, 'rb') as stream:
        header = _npy_header(stream)
        stream.seek(0)
        prefix = stream.read(header.size_bytes)
    shz_write(target, np.load(source, mmap_mode='r'), prefix=prefix)
    return str(target)


def shz_to_npy(source: str | Path, target: str | Path) -> str:
    """Restore a compressed NPY file with its original header.

    Parameters
    ----------
    source : str or Path
        File written by :func:`npy_to_shz`.
    target : str or Path
        NPY file to write.

    Returns
    -------
    str
        Path of the restored NPY file.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     source = Path(directory) / "input.npy"
    ...     np.save(source, np.arange(3))
    ...     path = npy_to_shz(source, source.with_suffix(".shz"))
    ...     restored = Path(shz_to_npy(path, source.with_name("restored.npy")))
    ...     restored.read_bytes() == source.read_bytes()
    True
    """
    metadata = shz_meta(source)
    prefix = bytes.fromhex(metadata['prefix'])
    dtype = np.dtype(metadata['dtype'])
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + '.tmp')
    with temporary.open('wb') as stream:
        stream.write(prefix)
        stream.truncate(len(prefix) + int(np.prod(metadata['shape'])) * dtype.itemsize)
    array = np.memmap(temporary, dtype=dtype, mode='r+', offset=len(prefix),
                      shape=tuple(metadata['shape']))
    shz_read(source, array)
    array.flush()
    del array
    temporary.replace(target)
    return str(target)


def save_factors(directory: Path, payload: dict[str, np.ndarray], deflate: bool) -> None:
    """Store NumPy factors as NPY or shuffled deflate files.

    Parameters
    ----------
    directory : Path
        Directory to create; it must not exist.
    payload : dict of str to ndarray
        Factors by name; ``/`` in a name becomes ``-`` in the file name.
    deflate : bool
        Write ``.shz`` files instead of ``.npy`` files.

    Returns
    -------
    None
        Each factor has its own file in the newly created directory.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     factors = Path(directory) / "group"
    ...     save_factors(factors, {"row/scale": np.array([2.0])}, deflate=True)
    ...     sorted(path.name for path in factors.iterdir())
    ['row-scale.shz']
    """
    directory.mkdir(parents=True)
    for key, value in payload.items():
        name = key.replace('/', '-')
        if deflate:
            shz_write(directory / (name + '.shz'), np.ascontiguousarray(value))
        else:
            np.save(directory / (name + '.npy'), value, allow_pickle=False)


def load_factors(directory: Path) -> dict[str, np.ndarray]:
    """Read the factors from a coded table group.

    Parameters
    ----------
    directory : Path
        Directory written by :func:`save_factors`.

    Returns
    -------
    dict of str to ndarray
        Arrays keyed by factor name.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     factors = Path(directory) / "group"
    ...     save_factors(factors, {"row/scale": np.array([2.0])}, deflate=False)
    ...     load_factors(factors)["row/scale"].tolist()
    [2.0]
    """
    factors = {}
    for path in directory.iterdir():
        key = path.stem.replace('-', '/', 1)
        factors[key] = shz_read(path) if path.suffix == '.shz' else np.load(path, allow_pickle=False)
    return factors


# ---------------------------------------------------------------- row codecs

@dataclass(frozen=True)
class RowConstraints:
    """What a decoded row keeps exactly: its scale and, for a CDF, its shape.

    The arrays have one entry per row. ``first``, ``last`` and ``flags`` are
    ``None`` for a ``'field'``.
    """

    scale: np.ndarray
    """Scale :math:`s = \\max|x|` of each row; 1 for a zero row."""
    first: np.ndarray | None = None
    """First sample of each row."""
    last: np.ndarray | None = None
    """Last sample of each row."""
    flags: np.ndarray | None = None
    """Bits ``MONOTONE`` and ``NONNEGATIVE`` of each row (``uint8``)."""

    def block(self, rows: slice) -> RowConstraints:
        """The constraints of the rows in ``rows``."""
        return RowConstraints(**{name: None if value is None else value[rows]
                                 for name, value in self._by_name().items()})

    def _by_name(self) -> dict[str, np.ndarray | None]:
        """All four constraint arrays by name, ``None`` where a field has none."""
        return dict(scale=self.scale, first=self.first, last=self.last, flags=self.flags)

    def factors(self) -> dict[str, np.ndarray]:
        """The stored constraint arrays by name; these are the names of the factors."""
        return {name: value for name, value in self._by_name().items() if value is not None}

    @classmethod
    def from_factors(cls, factors: Mapping[str, np.ndarray]) -> RowConstraints:
        """Inverse of :meth:`factors`; other keys of ``factors`` are ignored."""
        return cls(**{name: factors.get(name) for name in ('scale', 'first', 'last', 'flags')})


@dataclass(frozen=True)
class RowPart:
    """The rows of one array and their constraints."""

    constraints: RowConstraints
    """Output of :func:`_row_constraints`."""
    rows: np.ndarray
    """Samples, shape ``(rows, row_length)``."""


@dataclass(frozen=True)
class PodBasis:
    """Right singular vectors of the normalised rows of a group."""

    basis: np.ndarray
    """Shape ``(row_length, k)`` with ``k = min(rows, row_length)``; columns
    ordered by singular value."""
    singular_values: np.ndarray


@dataclass(frozen=True)
class CodecReport:
    """The codec of a group and its measured error."""

    codec: str
    """``'pod'`` or ``'scaled32'``."""
    rank: int | None
    """Number of POD vectors; ``None`` for ``scaled32``."""
    dtype: str
    """Name of the storage type of the coefficients; ``'single'`` for ``scaled32``."""
    max_row_error: float
    """:math:`\\varepsilon` measured after decoding."""
    singular_values: list[float] | None = None
    """Leading singular values of a POD group."""

    def to_dict(self) -> dict[str, Any]:
        """The report as written to the manifest; ``singular_values`` only for POD."""
        report = dict(codec=self.codec, rank=self.rank, dtype=self.dtype)
        if self.singular_values is not None:
            report['singular_values'] = self.singular_values
        report['max_row_error'] = self.max_row_error
        return report


@dataclass(frozen=True)
class CodecChoice:
    """The codec chosen for a group."""

    report: CodecReport
    basis: np.ndarray | None
    """Leading ``rank`` POD vectors, or ``None`` for ``scaled32``."""
    dtype: type | None
    """Storage type of the coefficients; ``None`` for the single precision of the rows."""


@dataclass(frozen=True)
class EncodedRows:
    """One codec report and basis, with a factor array for each input."""

    metadata: dict[str, Any]
    """:meth:`CodecReport.to_dict` of the chosen codec."""
    basis: np.ndarray | None
    parts: list[dict[str, np.ndarray]]
    """For each input array: the constraint factors and ``FACTOR_COEFFICIENTS``."""


def _rows(array: np.ndarray, axis: int) -> np.ndarray:
    """Rows of ``array`` along ``axis``, shape ``(rows, array.shape[axis])``.

    Example
    -------
    >>> _rows(np.arange(6).reshape(2, 3), 0).tolist()
    [[0, 3], [1, 4], [2, 5]]
    """
    return np.moveaxis(np.asarray(array), axis, -1).reshape(-1, array.shape[axis])


def _unrows(rows: np.ndarray, shape: Sequence[int], axis: int) -> np.ndarray:
    """Inverse of :func:`_rows`: an array of ``shape`` whose rows run along ``axis``.

    Example
    -------
    >>> array = np.arange(6).reshape(2, 3)
    >>> np.array_equal(_unrows(_rows(array, 0), array.shape, 0), array)
    True
    """
    moved = list(shape)
    moved.append(moved.pop(axis))
    return np.ascontiguousarray(np.moveaxis(rows.reshape(moved), -1, axis))


def _row_constraints(rows: np.ndarray, kind: str) -> RowConstraints:
    """The scale :math:`s = \\max|x|` of each row and, for a CDF, its constraints.

    A zero row has scale 1. For ``kind == 'cdf'`` the result also holds the
    exact first and last values and ``flags``, the bits ``MONOTONE``
    (nondecreasing row) and ``NONNEGATIVE`` (no negative sample).

    Example
    -------
    >>> constraints = _row_constraints(np.array([[0., 2., 4.], [0., 0., 0.]]), "cdf")
    >>> constraints.scale.tolist(), constraints.last.tolist(), constraints.flags.tolist()
    ([4.0, 1.0], [4.0, 0.0], [3, 3])
    """
    scale = np.abs(rows).max(axis=1)
    scale = np.where(scale > 0, scale, 1.)
    if kind != 'cdf':
        return RowConstraints(scale=scale)
    monotone = np.all(np.diff(rows, axis=1) >= 0, axis=1)
    nonnegative = np.all(rows >= 0, axis=1)
    flags = (MONOTONE * monotone).astype(np.uint8) | (NONNEGATIVE * nonnegative).astype(np.uint8)
    return RowConstraints(scale=scale, first=rows[:, 0].copy(), last=rows[:, -1].copy(), flags=flags)


def _rescale_and_project(normalized_rows: np.ndarray, constraints: RowConstraints) -> np.ndarray:
    """Rows :math:`s\\,(\\hat x/s)` with the exact CDF endpoints and shape restored.

    The first and last samples are set to their stored values. A row that
    was monotone is made nondecreasing (running maximum) and clipped to
    ``[first, last]``; a row that was nonnegative is clipped at zero. Each
    projection is onto a set that contains the original row, so it cannot
    increase the maximum error.

    Argument for the running maximum. Let :math:`x` be nondecreasing and
    :math:`|y_j - x_j| \\le e` for all :math:`j`, and :math:`z_i = \\max_{j \\le i} y_j`.
    Then :math:`z_i = y_j` for some :math:`j \\le i`, so
    :math:`z_i - x_i \\le y_j - x_j \\le e`, and :math:`z_i \\ge y_i \\ge x_i - e`.
    Clipping to ``[first, last]`` and at zero moves :math:`z_i` toward an
    interval that holds :math:`x_i`, so the error does not grow.
    """
    rows = normalized_rows * constraints.scale[:, None]
    if constraints.flags is None:
        return rows
    first, last, flags = constraints.first, constraints.last, constraints.flags
    rows[:, 0] = first
    rows[:, -1] = last
    monotone = (flags & MONOTONE).astype(bool)
    if monotone.any():
        increasing = np.maximum.accumulate(rows[monotone], axis=1)
        rows[monotone] = np.minimum(np.maximum(increasing, first[monotone, None]), last[monotone, None])
    nonnegative = (flags & NONNEGATIVE).astype(bool)
    if nonnegative.any():
        rows[nonnegative] = np.maximum(rows[nonnegative], 0.)
    return rows


def _decode(factors: Mapping[str, np.ndarray], basis: np.ndarray | None) -> np.ndarray:
    """Rows from the factors of one array: coefficients, constraints and the shared basis."""
    coefficients = factors[FACTOR_COEFFICIENTS]
    normalized_rows = coefficients.astype(np.complex128 if coefficients.dtype.kind == 'c' else float)
    if basis is not None:
        normalized_rows = normalized_rows @ basis.T
    return _rescale_and_project(normalized_rows, RowConstraints.from_factors(factors))


def _single_precision_dtype(rows: np.ndarray) -> type:
    """``complex64`` for complex rows, ``float32`` for real rows."""
    return np.complex64 if np.iscomplexobj(rows) else np.float32


def _coefficients(normalized_rows: np.ndarray, basis: np.ndarray | None,
                  dtype: type) -> np.ndarray:
    r"""Stored coefficients :math:`c = x\,\overline{B} = x V`, as ``dtype``.

    ``basis`` is the stored :math:`B = (V^H)^T`; decoding is :math:`c B^T = x V V^H`,
    which projects the row. For complex rows :math:`V^H` is not :math:`V^T`, so
    the conjugate is needed. Without a basis the row itself is stored.
    """
    coefficients = normalized_rows if basis is None else normalized_rows @ basis.conj()
    return coefficients.astype(dtype)


def _error(parts: Sequence[RowPart], *, basis: np.ndarray | None, rank: int | None,
           dtype: type | None) -> float:
    r"""Maximum normalised error :math:`\varepsilon` after restoring the constraints.

    Each row is normalised, projected on the first ``rank`` columns of
    ``basis`` (if any), stored as ``dtype`` (single precision if ``None``),
    decoded and compared with the original, divided by its scale.
    """
    worst = 0.
    projection = None if basis is None else basis[:, :rank]
    for part in parts:
        rows = part.rows
        storage_dtype = dtype or _single_precision_dtype(rows)
        for start in range(0, len(rows), ERROR_BLOCK_ROWS):
            block = slice(start, start + ERROR_BLOCK_ROWS)
            block_constraints = part.constraints.block(block)
            scale = block_constraints.scale[:, None]
            normalized_rows = rows[block] / scale
            coefficients = _coefficients(normalized_rows, projection, storage_dtype)
            restored = _decode({**block_constraints.factors(), FACTOR_COEFFICIENTS: coefficients}, projection)
            worst = max(worst, float(np.max(np.abs(restored - rows[block]) / scale)))
    return worst


def _pod_basis(parts: Sequence[RowPart]) -> PodBasis:
    r"""Shared POD basis of the normalised rows of all ``parts``.

    The right singular vectors of the stacked matrix :math:`X = [x/s]`
    follow from its triangular factor, :math:`X = QR`, :math:`R = U \Sigma V^H` (:math:`V^H = V^T` for real rows).
    Blocks of rows are reduced to their :math:`R` first, so the stack never
    exceeds a few blocks of memory. The basis is stored as :math:`(V^H)^T`:
    a row is coded as :math:`c = x\,\overline{B} = x V` and decoded as
    :math:`c\,B^T = x V V^H`, which for complex rows needs the conjugate.
    """
    factors = []
    for part in parts:
        rows = part.rows
        for start in range(0, len(rows), POD_BLOCK_ROWS):
            block = slice(start, start + POD_BLOCK_ROWS)
            chunk = rows[block] / part.constraints.scale[block, None]
            factors.append(qr(chunk, mode="r") if len(chunk) > chunk.shape[1] else chunk)
    stacked = np.vstack(factors)
    triangular = qr(stacked, mode="r") if len(stacked) > stacked.shape[1] else stacked
    singular_values, v_hermitian = svd(triangular, full_matrices=False)[1:]
    basis = np.ascontiguousarray(v_hermitian.T)  # (V^H)^T
    return PodBasis(basis=basis, singular_values=singular_values)


def _pod_rank(parts: Sequence[RowPart], basis: np.ndarray, tolerance: float, dtype: type) -> int | None:
    r"""A rank :math:`r` with :math:`\varepsilon(r) \le \tau` found by bisection; ``None`` if full rank fails.

    The L2 error of the projection decreases with the rank. The measured
    :math:`\varepsilon` is a max-norm error after rounding to the storage type
    and after the CDF projection; it usually decreases too, and then the rank
    is the smallest one. If it is not monotone, the rank still meets
    :math:`\tau`, but a smaller one may exist.
    """
    vector_count = basis.shape[1]
    if _error(parts, basis=basis, rank=vector_count, dtype=dtype) > tolerance:
        return None
    lower, upper = 1, vector_count
    while lower < upper:
        rank = (lower + upper) // 2
        if _error(parts, basis=basis, rank=rank, dtype=dtype) <= tolerance:
            upper = rank
        else:
            lower = rank + 1
    return lower


def _pod_choice(parts: Sequence[RowPart], tolerance: float,
                scaled32_error: Callable[[], float]) -> CodecChoice | None:
    """POD at the smallest rank, in single or else in double precision.

    Returns ``None`` when POD would not store fewer bytes per row than the
    row-scaled single precision form, and that form meets the tolerance.
    Raises ``ValueError`` if no precision reaches the tolerance. The double
    precision of complex rows is ``complex128``: ``float64`` would drop the
    imaginary part of the coefficients.
    """
    single = _single_precision_dtype(parts[0].rows)
    double = np.complex128 if np.iscomplexobj(parts[0].rows) else np.float64
    pod = _pod_basis(parts)
    row_length = pod.basis.shape[0]
    for dtype in (single, double):
        rank = _pod_rank(parts, pod.basis, tolerance, dtype=dtype)
        if rank is None:
            continue
        pod_bytes = rank * np.dtype(dtype).itemsize
        scaled32_bytes = row_length * np.dtype(single).itemsize
        if pod_bytes >= scaled32_bytes and scaled32_error() <= tolerance:
            return None
        projection = np.ascontiguousarray(pod.basis[:, :rank])
        report = CodecReport(codec="pod", rank=int(rank), dtype=np.dtype(dtype).name,
                             singular_values=pod.singular_values[:SINGULAR_VALUES_REPORTED].tolist(),
                             max_row_error=_error(parts, basis=projection, rank=rank, dtype=dtype))
        return CodecChoice(report=report, basis=projection, dtype=dtype)
    raise ValueError("tolerance is below the representable row error")


def _encoding(parts: Sequence[RowPart], *, codec: str, tolerance: float) -> CodecChoice:
    r"""Choose the codec of a group and measure its error.

    ``codec == "pod"`` tries POD first (:func:`_pod_choice`) and falls back to
    the row-scaled single precision form (``scaled32``) when POD is not
    smaller. ``scaled32`` must meet :math:`\varepsilon \le \tau`, otherwise
    the group cannot be reduced and ``ValueError`` is raised.
    """
    scaled32_error = functools.lru_cache(maxsize=None)(lambda: _error(parts, basis=None, rank=None, dtype=None))
    if codec == "pod":
        choice = _pod_choice(parts, tolerance, scaled32_error)
        if choice is not None:
            return choice
    if scaled32_error() > tolerance:
        raise ValueError("tolerance is below the representable scaled32 row error; use exact packing")
    report = CodecReport(codec="scaled32", rank=None, dtype="single", max_row_error=scaled32_error())
    return CodecChoice(report=report, basis=None, dtype=None)


def encode(arrays: Sequence[np.ndarray], axis: int, codec: str,
           kind: str, tolerance: float) -> EncodedRows:
    """Factors of a group of arrays sharing the row axis.

    Each normalized row is projected onto the shared POD basis if selected.
    The stored coefficients are single precision where that meets the
    tolerance, and double precision where the POD requires it. A CDF
    retains its exact endpoints and its monotonicity or nonnegativity.

    Parameters
    ----------
    arrays : sequence of ndarray
        Tables with the same row length along ``axis``.
    axis : int
        Axis along which a row runs.
    codec : {'pod', 'scaled32'}
        Preferred codec; ``'pod'`` falls back to ``'scaled32'`` when POD is
        not smaller.
    kind : {'cdf', 'field'}
        ``'cdf'`` keeps the endpoints and the monotone and nonnegative flags
        of each row; ``'field'`` keeps only its scale.
    tolerance : float
        Largest accepted normalised row error :math:`\\varepsilon`.

    Returns
    -------
    EncodedRows
        Measured metadata, optional basis and the per-array factors.

    Example
    -------
    >>> encoded = encode([np.array([[0., 0.5, 1.]])], 1, codec="scaled32",
    ...                  kind="cdf", tolerance=1e-6)
    >>> encoded.metadata["max_row_error"]
    0.0
    """
    parts = []
    for array in arrays:
        rows = _rows(array, axis)
        parts.append(RowPart(constraints=_row_constraints(rows, kind), rows=rows))
    choice = _encoding(parts, codec=codec, tolerance=tolerance)
    factors = []
    for part in parts:
        normalized_rows = part.rows / part.constraints.scale[:, None]
        storage_dtype = choice.dtype or _single_precision_dtype(part.rows)
        coefficients = _coefficients(normalized_rows, choice.basis, storage_dtype)
        factors.append({**part.constraints.factors(), FACTOR_COEFFICIENTS: coefficients})
    return EncodedRows(metadata=choice.report.to_dict(), basis=choice.basis, parts=factors)


def decode_rows(encoded: EncodedRows, index: int, *, shape: Sequence[int], axis: int) -> np.ndarray:
    """Reconstruct one encoded array with its original axis order.

    Parameters
    ----------
    encoded : EncodedRows
        Result of :func:`encode`.
    index : int
        Position of the array among those passed to :func:`encode`.
    shape : sequence of int
        Shape of that array.
    axis : int
        The row axis given to :func:`encode`.

    Returns
    -------
    numpy.ndarray
        Reconstructed samples in the supplied shape.

    Example
    -------
    >>> rows = np.array([[0., 0.5, 1.]])
    >>> encoded = encode([rows], 1, codec="scaled32", kind="cdf", tolerance=1e-6)
    >>> np.array_equal(decode_rows(encoded, 0, shape=rows.shape, axis=1), rows)
    True
    """
    return _unrows(_decode(encoded.parts[index], encoded.basis), shape, axis)


# ---------------------------------------------------------------- pack (steps 1-3)

def _member(path: Path, name: str, group: str, drop_order1: bool) -> np.ndarray:
    """Array ``name`` of an ``.npz`` file; for the RTE cache without order 1 if ``drop_order1``."""
    with np.load(path, allow_pickle=False) as archive:
        array = archive[name]
    if drop_order1 and group == RTE_GROUP:
        array = array[..., RTE_ORDER_GE2]
    return array


@dataclass
class PackCatalogue:
    """The ordered manifest entries and the two queues of primary data."""

    entries: list[dict] = field(default_factory=list)
    groups: dict[str, list[tuple[str, str | None]]] = field(default_factory=dict)
    deflate_paths: list[tuple[Path, Path]] = field(default_factory=list)


@dataclass(frozen=True)
class SourceRecord:
    """The files of the source bundle and the ones that are rebuilt."""

    files: dict[str, dict[str, Any]]
    """``bundle.json`` entries by relative path: ``size`` and ``sha256``."""
    derived: dict[str, str]
    """Name of the recipe that rebuilds each derived file, by relative path."""


def _derived_products(source: Path) -> dict[str, str]:
    """Recipe by relative path: :data:`DERIVED` and the arrays that the order >= 2 pack of ``source`` names."""
    derived = {path: recipe for recipe, paths in DERIVED.items() for path in paths}
    index = source / GE2_PACK_INDEX
    if 'ge2' in DERIVED and index.is_file():
        for bundle in json.loads(index.read_text())['bundles']:
            member = Path(bundle['file'])
            if member.is_absolute():
                raise ValueError('GE2 array paths must be relative')
            relative = (index.parent / member).resolve().relative_to(source.resolve())
            derived[str(relative)] = 'ge2'
    return derived


def _source_record(source: Path, args: argparse.Namespace) -> SourceRecord:
    """Check the arguments and the source bundle; return its files and the derived paths."""
    if args.output.exists():
        raise FileExistsError("fresh output directory required")
    record = json.loads((source / "bundle.json").read_text())
    if not record.get("complete"):
        raise ValueError("incomplete source bundle")
    files = record["files"]
    derived = _derived_products(source)
    missing = [path for path in derived if path not in files]
    if missing:
        raise ValueError("source lacks derived products: " + ", ".join(missing))
    if args.drop_rte_order1 and args.tolerance is None:
        raise ValueError("--drop-rte-order1 needs the reduced form")
    return SourceRecord(files=files, derived=derived)


def _coded_paths(source: Path, args: argparse.Namespace) -> dict[str, CodedGroup]:
    """Files to code (reduced form only), each with its group."""
    if args.tolerance is None:
        return {}
    return {
        str(path.relative_to(source)): group
        for group in GROUPS if not args.groups or group.name in args.groups
        for path in sorted(source.glob(group.glob))
    }


def _copy_npz_metadata(path: Path, target: Path, members: Sequence[str]) -> list[tuple[str, int]]:
    """Keep archive order, compression method and the bytes of uncoded members."""
    with zipfile.ZipFile(path) as original, zipfile.ZipFile(target, "w") as copy:
        order = [(info.filename, info.compress_type) for info in original.infolist()]
        for name, method in order:
            if name.removesuffix('.npy') not in members:
                copy.writestr(original.getinfo(name), original.read(name), compress_type=method)
    return order


def _catalogue_coded(path: Path, target: Path, info: dict, group: CodedGroup, *,
                     drop_order1: bool, groups: dict[str, list]) -> dict:
    """Manifest entry of a coded file; queue its arrays for encoding in ``groups``."""
    items = groups.setdefault(group.name, [])
    if group.npz_members is None:
        shape = list(_npy_header_of(path).shape)
        items.append((info["path"], None))
        return dict(info, kind="coded", group=group.name, shape=shape,
                    axis=group.row_axis % len(shape))

    target.parent.mkdir(parents=True, exist_ok=True)
    order = _copy_npz_metadata(path, target, group.npz_members)
    with np.load(path, allow_pickle=False) as archive:
        shapes = {member: list(archive[member].shape) for member in group.npz_members}
    items.extend((info["path"], member) for member in group.npz_members)
    return dict(info, kind="npz", members=order, coded=list(group.npz_members), shapes=shapes,
                group=group.name, axis=group.row_axis,
                order1="nan" if drop_order1 and group.name == RTE_GROUP else None)


def _npy_header_of(path: Path) -> NpyHeader:
    """Header of the NPY file at ``path``."""
    with open(path, 'rb') as stream:
        return _npy_header(stream)


def _catalogue(source: Path, args: argparse.Namespace) -> PackCatalogue:
    """Step 1: list every file of the bundle, copy the primary ones, queue the rest."""
    record = _source_record(source, args)
    coded = _coded_paths(source, args)
    catalogue = PackCatalogue()
    (args.output / "files").mkdir(parents=True)
    (args.output / "factors").mkdir()
    paths = sorted(str(path.relative_to(source)) for path in source.rglob("*")
                   if path.is_file() and not path.relative_to(source).as_posix().startswith(".prepare/"))
    for relative_path in paths:
        path = source / relative_path
        target = args.output / "files" / relative_path
        info = dict(path=relative_path, size=path.stat().st_size,
                    sha256=record.files.get(relative_path, {}).get("sha256") or digest(path))
        if relative_path in record.derived:
            entry = dict(info, kind="derived", recipe=record.derived[relative_path])
        elif relative_path in coded:
            entry = _catalogue_coded(path, target, info, group=coded[relative_path],
                                     drop_order1=args.drop_rte_order1, groups=catalogue.groups)
        elif args.deflate and relative_path.endswith(".npy") and info["size"] > DEFLATE_MIN_BYTES:
            catalogue.deflate_paths.append((path, Path(str(target) + ".shz")))
            entry = dict(info, kind="file", stored="shz")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            entry = dict(info, kind="file")
        catalogue.entries.append(entry)
    return catalogue


def _encode_group(source: Path, args: argparse.Namespace, group: CodedGroup, items: list) -> dict:
    """Step 2 for one group: load its arrays, encode them, store the factors, return the report."""
    start = time.perf_counter()
    arrays = [
        np.load(source / rel, allow_pickle=False) if member is None
        else _member(source / rel, member, group.name, args.drop_rte_order1)
        for rel, member in items
    ]
    encoded = encode(arrays, group.row_axis % arrays[0].ndim, codec=group.codec,
                     kind=group.kind, tolerance=args.tolerance)
    payload = {} if encoded.basis is None else {"basis": encoded.basis}
    payload.update({f"{i}/{key}": value
                    for i, part in enumerate(encoded.parts) for key, value in part.items()})
    folder = args.output / "factors" / group.name
    save_factors(folder, payload, args.deflate)
    return _group_report(group, encoded, arrays=arrays, items=items, folder=folder,
                         seconds=time.perf_counter() - start)


def _group_report(group: CodedGroup, encoded: EncodedRows, *, arrays: Sequence[np.ndarray],
                  items: list, folder: Path, seconds: float) -> dict:
    """The manifest report of a stored group; its summary line goes to standard output."""
    codec_report = encoded.metadata
    report = dict(codec_report, items=items, row_length=int(arrays[0].shape[group.row_axis]),
                  source_bytes=int(sum(array.nbytes for array in arrays)),
                  stored_bytes=sum(path.stat().st_size for path in folder.iterdir()),
                  seconds=seconds)
    _write_json_line(dict(group=group.name, codec=codec_report["codec"], rank=codec_report["rank"],
                          dtype=codec_report["dtype"], max_row_error=codec_report["max_row_error"],
                          ratio=report["stored_bytes"] / report["source_bytes"],
                          seconds=report["seconds"]))
    return report


def _seal_pack(source: Path, args: argparse.Namespace, *, catalogue: PackCatalogue,
               groups: dict[str, dict], deflate_seconds: float, start: float) -> None:
    """Step 3: write ``compact.json`` with the hashes of every transport file."""
    output = args.output
    entries = catalogue.entries
    stored = sum(path.stat().st_size for path in output.rglob("*") if path.is_file())
    manifest = dict(schema=SCHEMA, form="exact" if args.tolerance is None else "reduced",
                    source_bundle_sha256=digest(source / "bundle.json"), tolerance=args.tolerance,
                    drop_rte_order1=bool(args.drop_rte_order1), entries=entries, groups=groups,
                    source_bytes=int(sum(entry["size"] for entry in entries)), transport_bytes=stored,
                    deflate=bool(args.deflate), deflate_seconds=deflate_seconds,
                    pack_seconds=time.perf_counter() - start, pack_peak=peak_bytes())
    manifest["transport_files"] = seal(output)
    (output / "compact.json").write_text(json.dumps(manifest, indent=1) + "\n")
    _write_json_line(dict(source_bytes=manifest["source_bytes"], transport_bytes=stored,
                          ratio=stored / manifest["source_bytes"], seconds=manifest["pack_seconds"],
                          peak=manifest["pack_peak"]))


def pack(args: argparse.Namespace) -> int:
    """Write the primary tables and a manifest of their reconstruction.

    Parameters
    ----------
    args : argparse.Namespace
        ``bundle``, ``output``, ``tolerance``, ``drop_rte_order1``,
        ``groups``, ``deflate`` and ``jobs`` of the ``pack`` command.

    Returns
    -------
    int
        Zero after sealing the transport.

    Example
    -------
    A bundle whose derived tables are empty files, packed in the exact form;
    the manifest holds one entry per file, ``bundle.json`` as a ``file`` and
    the derived tables as ``derived``:

    >>> from contextlib import redirect_stdout
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     bundle = Path(directory) / "full"
    ...     files = {path: dict(size=0, sha256=hashlib.sha256(b"").hexdigest())
    ...              for paths in DERIVED.values() for path in paths}
    ...     for path in files:
    ...         (bundle / path).parent.mkdir(parents=True, exist_ok=True)
    ...         (bundle / path).touch()
    ...     _ = (bundle / "bundle.json").write_text(json.dumps(dict(complete=True, files=files)))
    ...     output = Path(directory) / "packed"
    ...     arguments = _parser().parse_args(
    ...         ["pack", "--bundle", str(bundle), "--output", str(output)])
    ...     with redirect_stdout(io.StringIO()):
    ...         status = pack(arguments)
    ...     manifest = json.loads((output / "compact.json").read_text())
    ...     status, manifest["form"], sorted({entry["kind"] for entry in manifest["entries"]})
    (0, 'exact', ['derived', 'file'])
    """
    start = time.perf_counter()
    source = args.bundle.resolve()
    timings = {}
    # 1. Catalogue and copy the primary tables.
    catalogue = _catalogue(source, args)
    # 1.1. Deflate the large exact files.
    with _timed(timings, "deflate"):
        _parallel(npy_to_shz, catalogue.deflate_paths, args.jobs)
    # 2. Encode and check each group of shared rows.
    groups = {
        group.name: _encode_group(source, args, group, items=catalogue.groups[group.name])
        for group in GROUPS if group.name in catalogue.groups
    }
    # 3. Record the file hashes and the measured encoding errors.
    _seal_pack(source, args, catalogue=catalogue, groups=groups,
               deflate_seconds=timings["deflate"], start=start)
    return 0


def seal(out: Path) -> dict[str, str]:
    """SHA256 of every stored transport file, checked before unpack.

    Parameters
    ----------
    out : Path
        Transport directory; ``compact.json`` itself is not hashed.

    Returns
    -------
    dict of str to str
        Relative paths and digests. The manifest holds these digests.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     root = Path(directory)
    ...     (root / "rows.npy").touch()
    ...     sorted(seal(root))
    ['rows.npy']
    """
    return {str(path.relative_to(out)): digest(path) for path in sorted(out.rglob('*'))
            if path.is_file() and path.name != 'compact.json'}


def check_transport(source: Path, manifest: Mapping[str, Any]) -> None:
    """Verify that the stored transport files match their manifest digests (step 4.1).

    Parameters
    ----------
    source : Path
        Transport directory.
    manifest : mapping
        Content of ``compact.json``.

    Returns
    -------
    None
        Raise ``ValueError`` if any recorded file is missing or changed, or
        if the manifest has no file digests.

    Example
    -------
    >>> check_transport(Path.cwd(), {"transport_files": {"missing.npy": ""}})
    Traceback (most recent call last):
    ...
    ValueError: transport files missing or changed: missing.npy
    """
    stored = manifest.get('transport_files')
    if stored is None:
        raise ValueError('transport without file checksums; pack it again')
    changed_paths = [relative_path for relative_path, sha256 in stored.items()
                     if not (source / relative_path).is_file()
                     or digest(source / relative_path) != sha256]
    if changed_paths:
        raise ValueError('transport files missing or changed: '
                         + ', '.join(changed_paths[:FILES_LISTED]))


# ---------------------------------------------------------------- derived recipes (step 4.4)

def _save(path: Path, array: np.ndarray) -> None:
    """Write ``array`` to ``path`` as NPY; the file appears only when complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp.npy')
    np.save(temporary, np.ascontiguousarray(array), allow_pickle=False)
    temporary.replace(path)


def rebuild_q1_integral(root: Path, jobs: int) -> None:
    """Restore the panel integrals of the first-entry reference atlas.

    The primitive integrates each piecewise-linear time CDF in transformed
    time. See :func:`lighthit.receiver_first_rows.time_primitive`.

    Parameters
    ----------
    root : Path
        Runtime directory being unpacked.
    jobs : int
        Unused; every recipe takes it so that :data:`RECIPES` has one signature.

    Returns
    -------
    None
        The hit and miss integral files are written in the runtime.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> from lighthit.examples.glass_tables import example_tables
    >>> with TemporaryDirectory() as directory:
    ...     root = Path(directory)
    ...     tables = root / FIRST
    ...     _ = shutil.copytree(example_tables().name, tables)
    ...     integral = tables / 'q1-reference/hit_integral.npy'
    ...     original = np.load(integral)
    ...     integral.unlink()
    ...     rebuild_q1_integral(root, jobs=1)
    ...     np.array_equal(np.load(integral), original)
    True
    """
    from lighthit.receiver_first_rows import time_primitive

    directory = root / FIRST / 'q1-reference'
    metadata = json.loads((directory / 'manifest.json').read_text())
    for branch in ('hit', 'miss'):
        cdf = np.load(directory / f'{branch}_cdf.npy', mmap_mode='r')
        target = directory / f'{branch}_integral.npy'
        temporary = target.with_suffix('.tmp.npy')
        integral = np.lib.format.open_memmap(temporary, mode='w+', dtype=cdf.dtype, shape=cdf.shape)
        for row in range(len(cdf)):
            integral[row:row + 1] = time_primitive(np.asarray(cdf[row:row + 1]), metadata['time_u_max'])
        integral.flush()
        del integral
        temporary.replace(target)


def rebuild_q1_adaptive(root: Path, jobs: int) -> None:
    """Restore the adaptive CDF and its error bounds from the fine atlas.

    Parameters
    ----------
    root : Path
        Runtime directory being unpacked.
    jobs : int
        Unused; every recipe takes it so that :data:`RECIPES` has one signature.

    Returns
    -------
    None
        The derived arrays are written alongside the original manifest.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> from lighthit.examples.glass_tables import example_tables
    >>> with TemporaryDirectory() as directory:
    ...     root = Path(directory)
    ...     tables = root / FIRST
    ...     _ = shutil.copytree(example_tables().name, tables)
    ...     bounds = tables / 'q1-adaptive/hit_time_error.npy'
    ...     original = np.load(bounds)
    ...     bounds.unlink()
    ...     rebuild_q1_adaptive(root, jobs=1)
    ...     np.array_equal(np.load(bounds), original)
    True
    """
    from lighthit.receiver_first_atlas import FirstEntryAtlas
    from lighthit.receiver_first_adaptive import AdaptiveFirstEntry

    directory = root / FIRST
    fine = FirstEntryAtlas.load(directory / 'q1-reference')
    target = directory / 'q1-adaptive'
    metadata = json.loads((target / 'manifest.json').read_text())
    atlas = AdaptiveFirstEntry.of(fine, stride=metadata['time_stride'])
    for branch in ('hit', 'miss'):
        for name in ('cdf', 'integral', 'charge'):
            _save(target / f'{branch}_{name}.npy', getattr(atlas.coarse, f'{branch}_{name}'))
        _save(target / f'{branch}_time_error.npy', getattr(atlas, f'{branch}_error'))
        if metadata.get('quadratic_time'):
            for grid in ('coarse', 'fine'):
                _save(target / f'{branch}_quad_{grid}.npy', getattr(atlas, f'{branch}_deposition_{grid}'))


def rebuild_q1_bands(root: Path, jobs: int) -> None:
    """Fold the straight-path CDFs with the optics of each wavelength band.

    The manifest selects the geometry rows, optical tables, spectral grid
    and whether to prepare the optional quadratic time profiles.

    Parameters
    ----------
    root : Path
        Runtime directory being unpacked.
    jobs : int
        Worker processes of the spectral build.

    Returns
    -------
    None
        The folded arrays are written alongside the original manifest.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> from lighthit.examples.glass_tables import example_tables
    >>> with TemporaryDirectory() as directory:
    ...     root = Path(directory)
    ...     tables = root / FIRST
    ...     _ = shutil.copytree(example_tables().name, tables)
    ...     bands = tables / 'q1-bands/hit_charge.npy'
    ...     original = np.load(bands)
    ...     bands.unlink()
    ...     rebuild_q1_bands(root, jobs=1)
    ...     np.array_equal(np.load(bands), original)
    True
    """
    from lighthit.receiver_first_spectral import SpectralFirstEntry, SpectralFirstEntryConfig
    from lighthit.receiver_geometry import ReceiverGeometry
    from lighthit.receiver_first_rows import optical_tables

    directory = root / FIRST
    bands = directory / 'q1-bands'
    geometry = directory / 'geometry'
    metadata = json.loads((bands / 'manifest.json').read_text())
    work = root / '.unpack/q1-bands'
    shutil.rmtree(work, ignore_errors=True)
    atlas = SpectralFirstEntry.build_parallel(
        geometry_directory=geometry, radius_m=metadata['radius_m'],
        tables=optical_tables(metadata['tables']), output=work, jobs=jobs,
        config=SpectralFirstEntryConfig(**metadata['config']),
        geometry_indices=np.load(bands / 'geometry_indices.npy'), keep_blocks=False)
    quadratic = metadata.get('quadratic_time')
    if quadratic:
        atlas.prepare_quadratic(ReceiverGeometry.load(geometry), work)
    for name in DERIVED['q1-bands']:
        if quadratic or '_quad_' not in name:
            (work / Path(name).name).replace(root / name)
    shutil.rmtree(work)


def _ge2_kernel(root: Path, tables: Path, manifest: Mapping[str, Any]):
    """Transport kernel of the runtime's order >=2 model; the RTE cache must be present."""
    from lighthit import load_model
    from lighthit.transport import KernelConfig
    from lighthit.receiver_data import decode_settings
    from lighthit.readout import READOUT_PER_NS, UNIFORM_FREQUENCIES_PER_NS

    settings = decode_settings(manifest['kernel_settings'], tables)
    settings.setdefault('omega_per_ns', UNIFORM_FREQUENCIES_PER_NS)
    config = KernelConfig(readout_omega_per_ns=READOUT_PER_NS,
                          cache_directory=tables / manifest['rte_cache'], cache_policy='require',
                          **settings)
    return load_model(root / 'model/bgvd-model.npz').kernel(config)


def _matching_bundle(shipped: Mapping[str, Any], written: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    """The rebuilt bundle that corresponds to a shipped one.

    A bundle key is ``(fingerprints, *settings)``: ``fingerprints`` names the
    wavelengths by their optical tables. The last bit of a table can differ
    between platforms and rename one fingerprint (the loader adopts such
    aliases), so bundles match on the settings and on the number of
    wavelengths. Exactly one must match.
    """
    shipped_fingerprints, *shipped_settings = shipped['key']
    candidates = [bundle for bundle in written
                  if bundle['key'][1:] == shipped_settings and len(bundle['key'][0]) == len(shipped_fingerprints)]
    if len(candidates) != 1:
        raise ValueError('rebuilt order >=2 pack does not match the shipped pack')
    return candidates[0]


def _install_ge2_pack(work: Path, tables: Path, manifest: Mapping[str, Any]) -> None:
    """Move each rebuilt spline bundle onto the file name the shipped pack uses."""
    pack_directory = tables / manifest['ge2_pack']
    shipped = json.loads((pack_directory / 'pack.json').read_text())
    written = json.loads((work / 'pack/pack.json').read_text())
    for item in shipped['bundles']:
        match = _matching_bundle(item, written['bundles'])
        renamed = [[shipped_name, rebuilt_name]
                   for shipped_name, rebuilt_name in zip(item['key'][0], match['key'][0])
                   if shipped_name != rebuilt_name]
        if renamed:
            _write_json_line(dict(ge2_fingerprint_aliases=renamed))
        member = Path(item['file'])
        target = (pack_directory / member).resolve()
        if member.is_absolute() or not target.is_relative_to(tables.parent.resolve()):
            raise ValueError('GE2 array path must be relative and stay inside the bundle')
        target.parent.mkdir(parents=True, exist_ok=True)
        (work / 'pack' / match['file']).replace(target)


def _add_stationary_bundle(store, kernel) -> None:
    """Make the store hold the stationary bundle, the first frequency only.

    Index 0 of ``omega_per_ns`` is :math:`\\omega = 0` (``FREQUENCIES_PER_NS``
    starts at 0). ``store.bundle`` keeps the dict it returns, so making its
    coefficients contiguous here changes what ``store.save`` writes.
    """
    stationary = store.bundle(kernel, np.arange(1))
    stationary['coefficients'] = np.ascontiguousarray(stationary['coefficients'])


def rebuild_ge2(root: Path, jobs: int) -> None:
    """Regenerate the order ≥2 spline packs and spectral fold from RTE moments.

    The runtime's shower manifest selects the model settings and the RTE
    cache. Both the frequency-dependent and stationary packs are restored,
    then the same band weights and quadrature fold the spectrum.

    Parameters
    ----------
    root : Path
        Runtime directory being unpacked.
    jobs : int
        Unused; every recipe takes it so that :data:`RECIPES` has one signature.

    Returns
    -------
    None
        The order ≥2 pack and folded arrays are written in the runtime.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     rebuild_ge2(Path(directory), jobs=1)  # doctest: +ELLIPSIS
    Traceback (most recent call last):
    ...
    FileNotFoundError: ...shower-data.json'
    """
    from lighthit.band_fold import BandFold, fold_bundle, save_folded

    tables = root / 'tables'
    manifest = json.loads((tables / 'shower-data.json').read_text())
    # 1. The kernel of the runtime's model.
    kernel = _ge2_kernel(root, tables, manifest)
    # 2. The frequency-dependent bundle and the stationary one (omega = 0 only);
    #    the store keeps both, and saves them in step 3.
    store = kernel.ge2_kernel_store()
    indices = np.arange(len(kernel.config.omega_per_ns))
    bundle = store.bundle(kernel, indices)
    _add_stationary_bundle(store, kernel)
    # 3. Write the packs and put them where the shipped pack has its files.
    work = root / '.unpack/ge2'
    shutil.rmtree(work, ignore_errors=True)
    store.save(work / 'pack')
    _install_ge2_pack(work, tables, manifest)
    # 4. Fold the spectrum with the shipped band rank and bands.
    fold_directory = tables / manifest['ge2_band_fold']
    fold_metadata = json.loads((fold_directory / 'folded.json').read_text())
    fold = BandFold.of(kernel, rank=fold_metadata['band_fold']['rank'],
                       bands=tuple(fold_metadata['band_fold']['bands']))
    folded = fold_bundle(bundle, fold, subdivide=fold_metadata['subdivide'])
    save_folded(folded, work / 'fold')
    (work / 'fold/folded.npy').replace(fold_directory / 'folded.npy')
    shutil.rmtree(work)


RECIPES = dict(zip(ORDER, (rebuild_q1_integral, rebuild_q1_adaptive, rebuild_q1_bands, rebuild_ge2)))


# ---------------------------------------------------------------- unpack (step 4)

def _write_npz(*, target: Path, packed: Path, entry: Mapping[str, Any],
               arrays: Mapping[str, np.ndarray]) -> None:
    """Write an ``.npz`` with the members in ``arrays`` replaced by the given arrays.

    The other members keep their bytes, order and compression method, taken
    from the archive ``packed``; a replaced member is stored as NPY with a
    fixed time stamp.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix('.tmp.npz')
    with zipfile.ZipFile(packed) as packed_archive, zipfile.ZipFile(temporary, 'w') as restored_archive:
        for name, method in entry['members']:
            member = name.removesuffix('.npy')
            if member in arrays:
                buffer = io.BytesIO()
                np.save(buffer, arrays[member], allow_pickle=False)
                info = zipfile.ZipInfo(name, date_time=ZIP_EPOCH)
                info.compress_type = method
                restored_archive.writestr(info, buffer.getvalue())
            else:
                restored_archive.writestr(packed_archive.getinfo(name), packed_archive.read(name),
                                          compress_type=method)
    temporary.replace(target)


def _restore_files(source: Path, root: Path, entries: Sequence[Mapping[str, Any]], jobs: int) -> None:
    """Step 4.2: copy the exactly transported files, inflating the deflated ones."""
    expand = [(source / "files" / (entry["path"] + ".shz"), root / entry["path"])
              for entry in entries if entry.get("stored") == "shz"]
    _parallel(shz_to_npy, expand, jobs)
    for entry in entries:
        if entry["kind"] != "file" or entry.get("stored") == "shz":
            continue
        target = root / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / "files" / entry["path"], target)


@dataclass
class RowDecoder:
    """Decode one factor group at a time to limit peak memory.

    Attributes
    ----------
    source : Path
        Transport directory; the factors of a group are in ``factors/<group>``.
    index : dict
        ``(path, member)`` to ``(group name, position in the group)``.
    group : str or None
        Group whose factors are loaded in ``factors``.
    factors : dict
        Factors of ``group``, as read by :func:`load_factors`.
    """

    source: Path
    index: dict[tuple[str, str | None], tuple[str, int]]
    group: str | None = None
    factors: dict[str, np.ndarray] = field(default_factory=dict)

    def decoded(self, rel: str, member: str | None, shape: list[int], axis: int) -> np.ndarray:
        """Restore the normalized rows, then return the original axis order.

        Parameters
        ----------
        rel : str
            Path of the table in the runtime.
        member : str or None
            Member of an ``.npz`` file, or ``None`` for an ``.npy`` file.
        shape : list of int
            Shape of the decoded array.
        axis : int
            Row axis.

        Returns
        -------
        numpy.ndarray
            Decoded samples in the shape and axis order in the manifest.

        Example
        -------
        >>> rows = RowDecoder(Path("."), {("a.npy", None): ("geometry-hit", 0)}, "geometry-hit",
        ...                   {"0/coef": np.array([[1.0, 0.5]]), "0/scale": np.array([2.0])})
        >>> rows.decoded("a.npy", None, shape=[1, 2], axis=1).tolist()
        [[2.0, 1.0]]
        """
        group, index = self.index[(rel, member)]
        if group != self.group:
            self.factors = load_factors(self.source / "factors" / group)
            self.group = group
        basis = self.factors.get("basis")
        prefix = f"{index}/"
        entry = {key.removeprefix(prefix): value for key, value in self.factors.items()
                 if key.startswith(prefix)}
        return _unrows(_decode(entry, basis), shape, axis)


def _decode_members(decoder: RowDecoder, entry: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Decode the coded members of an ``.npz`` entry.

    With the order-1 moments omitted, the stored array holds order >=2 only;
    it is put back at ``[..., RTE_ORDER_GE2]`` of a zero array.
    """
    arrays = {}
    for member in entry["coded"]:
        shape = entry["shapes"][member]
        if entry.get("order1"):
            full = np.zeros(shape, np.complex128)
            full[..., RTE_ORDER_GE2] = decoder.decoded(entry["path"], member, shape=shape[:-1],
                                                      axis=entry["axis"] % (len(shape) - 1))
            arrays[member] = full
        else:
            arrays[member] = decoder.decoded(entry["path"], member, shape=shape,
                                             axis=entry["axis"] % len(shape))
    return arrays


def _restore_coded(source: Path, root: Path, manifest: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """Step 4.3: decode the reduced rows; return the entries whose order 1 was omitted."""
    index = {(rel, member): (group, position)
             for group, info in manifest["groups"].items()
             for position, (rel, member) in enumerate(info["items"])}
    decoder = RowDecoder(source, index)
    omitted = []
    for entry in manifest["entries"]:
        rel = entry["path"]
        if entry["kind"] == "coded":
            _save(root / rel, decoder.decoded(rel, None, shape=entry["shape"], axis=entry["axis"]))
        elif entry["kind"] == "npz":
            arrays = _decode_members(decoder, entry)
            _write_npz(target=root / rel, packed=source / "files" / rel, entry=entry, arrays=arrays)
            if entry.get("order1"):
                omitted.append(entry)
    return omitted


def _rebuild_products(root: Path, entries: Sequence[Mapping[str, Any]], jobs: int,
                      timings: dict[str, float]) -> None:
    """Step 4.4: run the recipe of every derived product that the manifest lists."""
    for name in ORDER:
        if not any(entry.get("recipe") == name for entry in entries):
            continue
        with _timed(timings, name):
            RECIPES[name](root, jobs)
        _write_json_line(dict(recipe=name, seconds=timings[name], peak=peak_bytes()))


def _mark_missing_order1(root: Path, omitted: Sequence[Mapping[str, Any]]) -> None:
    """Step 4.5: set the omitted order-1 coefficients to NaN.

    This is done only after the order >=2 pack has been rebuilt: the rebuild
    (step 4.4) takes the RTE moments from the unpacked cache, so NaN written
    earlier in order 1 could enter the rebuilt arrays.
    """
    for entry in omitted:
        path = root / entry["path"]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {member: archive[member] for member in entry["coded"]}
        for array in arrays.values():
            array[..., RTE_ORDER1] = np.nan
        _write_npz(target=path, packed=path, entry=entry, arrays=arrays)


@dataclass
class FileCheck:
    """Whether an unpacked file has the hash recorded in the manifest."""

    path: str
    kind: str
    identical: bool


def _check_unpacked_files(root: Path, entries: Sequence[Mapping[str, Any]]) -> list[FileCheck]:
    """Hash every unpacked file and compare it with the manifest."""
    return [FileCheck(path=entry['path'], kind=entry['kind'],
                      identical=digest(root / entry['path']) == entry['sha256'])
            for entry in entries]


def _count_identical(checks: Sequence[FileCheck]) -> dict[str, list[int]]:
    """For each kind of entry, ``[identical files, files]``.

    Example
    -------
    >>> _count_identical([FileCheck("a", "file", True), FileCheck("b", "file", False)])["file"]
    [1, 2]
    """
    return {kind: [sum(check.identical for check in checks if check.kind == kind),
                   sum(check.kind == kind for check in checks)]
            for kind in ('file', 'coded', 'npz', 'derived')}


def _unpack_report(root: Path, manifest: Mapping[str, Any], *, timings: dict[str, float],
                   began: float, jobs: int) -> None:
    """Check the unpacked files, write ``unpack-report.json`` and raise if an exact file differs."""
    with _timed(timings, 'sha256'):
        checks = _check_unpacked_files(root, manifest['entries'])
    corrupt = [check.path for check in checks if check.kind == 'file' and not check.identical]
    form = manifest.get('form', 'reduced' if manifest['tolerance'] is not None else 'exact')
    report = dict(
        schema=SCHEMA, form=form, source_bundle_sha256=manifest['source_bundle_sha256'],
        tolerance=manifest['tolerance'], drop_rte_order1=manifest['drop_rte_order1'],
        seconds=time.perf_counter() - began, timings=timings, peak=peak_bytes(), jobs=jobs,
        files=[asdict(check) for check in checks], identical=_count_identical(checks),
        differing=[check.path for check in checks if not check.identical], corrupt=corrupt,
        runtime_bytes=int(sum((root / entry['path']).stat().st_size for entry in manifest['entries'])))
    (root / 'unpack-report.json').write_text(json.dumps(report, indent=1) + '\n')
    _write_json_line({key: report[key] for key in ("form", "seconds", "timings", "peak",
                                                   "identical", "runtime_bytes")})
    if corrupt:
        raise ValueError('exactly transported files differ from their SHA256: ' + ', '.join(corrupt))


def unpack(args: argparse.Namespace) -> int:
    """Restore runtime tables from a sealed compact bundle.

    Parameters
    ----------
    args : argparse.Namespace
        ``input``, ``output`` and ``jobs`` of the ``unpack`` command.

    Returns
    -------
    int
        Zero after verifying the exactly transported files.

    Example
    -------
    A transport with one exactly stored file; the unpacked file is the stored one:

    >>> from contextlib import redirect_stdout
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     transport = Path(directory) / "packed"
    ...     (transport / "files").mkdir(parents=True)
    ...     _ = (transport / "files" / "a.txt").write_text("rows")
    ...     entry = dict(path="a.txt", size=4, kind="file",
    ...                  sha256=hashlib.sha256(b"rows").hexdigest())
    ...     manifest = dict(schema=SCHEMA, tolerance=None, drop_rte_order1=False, entries=[entry],
    ...                     groups={}, source_bundle_sha256="", transport_files=seal(transport))
    ...     _ = (transport / "compact.json").write_text(json.dumps(manifest))
    ...     runtime = Path(directory) / "runtime"
    ...     arguments = _parser().parse_args(
    ...         ["unpack", "--input", str(transport), "--output", str(runtime)])
    ...     with redirect_stdout(io.StringIO()):
    ...         status = unpack(arguments)
    ...     status, (runtime / "a.txt").read_text()
    (0, 'rows')
    """
    began = time.perf_counter()
    source, root = args.input.resolve(), args.output
    manifest = json.loads((source / "compact.json").read_text())
    if manifest["schema"] != SCHEMA:
        raise ValueError("unknown compact bundle schema")
    if root.exists():
        raise FileExistsError("fresh output directory required")

    # 4.1. Check the transport against its hashes.
    check_transport(source, manifest)
    timings = {"transport_sha256": time.perf_counter() - began}
    root.mkdir(parents=True)
    # 4.2. Copy the exactly transported files.
    with _timed(timings, "copy"):
        _restore_files(source, root, manifest["entries"], jobs=args.jobs)
    # 4.3. Decode the reduced rows.
    with _timed(timings, "decode"):
        omitted = _restore_coded(source, root, manifest)
    # 4.4. Rebuild the derived arrays.
    _rebuild_products(root, manifest["entries"], args.jobs, timings=timings)
    # 4.5. Mark the omitted order-1 moments, then verify the exact files.
    with _timed(timings, "order1"):
        _mark_missing_order1(root, omitted)
    shutil.rmtree(root / ".unpack", ignore_errors=True)
    _unpack_report(root, manifest, timings=timings, began=began, jobs=args.jobs)
    return 0


# ---------------------------------------------------------------- verify, compare, command line

def verify(args: argparse.Namespace) -> int:
    """Check runtime files against the bundle and unpack manifests.

    Parameters
    ----------
    args : argparse.Namespace
        ``bundle``: the runtime directory with ``bundle.json``.

    Returns
    -------
    int
        Zero for a complete runtime, or 2 for a missing or changed file.
        Files recorded as rebuilt or reduced may differ from the source.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     root = Path(directory)
    ...     manifest = {"complete": True, "files": {}}
    ...     _ = (root / "bundle.json").write_text(json.dumps(manifest))
    ...     verify(argparse.Namespace(bundle=root))  # doctest: +ELLIPSIS
    {
     "bundle": ...,
     "form": "full",
     "files": 0,
     "missing": [],
     "changed": [],
     "rebuilt_or_reduced": [],
     "passed": true
    }
    0
    """
    root = args.bundle.resolve()
    record = json.loads((root / 'bundle.json').read_text())
    if not record.get('complete'):
        raise ValueError('bundle.json does not describe a complete bundle')

    report_path = root / 'unpack-report.json'
    form = 'full'
    rebuilt_paths = set()
    if report_path.exists():
        unpacked = json.loads(report_path.read_text())
        if unpacked.get('source_bundle_sha256') != digest(root / 'bundle.json'):
            raise ValueError('unpack-report.json belongs to another bundle')
        form = unpacked.get('form')
        rebuilt_paths = {entry['path'] for entry in unpacked['files'] if entry['kind'] != 'file'}

    missing, changed, rebuilt = [], [], []
    for rel, info in sorted(record['files'].items()):
        path = root / rel
        if not path.is_file():
            missing.append(rel)
            continue
        if path.stat().st_size == info['size'] and digest(path) == info['sha256']:
            continue
        (rebuilt if rel in rebuilt_paths else changed).append(rel)
    passed = not missing and not changed
    result = dict(bundle=str(root), form=form, files=len(record['files']), missing=missing,
                  changed=changed, rebuilt_or_reduced=rebuilt, passed=passed)
    _write_json_line(result, indent=1)
    return 0 if passed else 2


def _array_members(path: Path) -> dict[str, np.ndarray]:
    """Arrays of an ``.npy`` file (member name ``''``) or of an ``.npz`` file."""
    if path.suffix == '.npy':
        return {'': np.load(path, mmap_mode='r')}
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _array_difference(reference: np.ndarray, candidate: np.ndarray) -> dict:
    r"""Largest absolute difference, and relative to the largest magnitude of ``reference``.

    Arrays that are not floating or complex are compared for equality.

    Example
    -------
    >>> _array_difference(np.array([1., 4.]), np.array([1., 3.]))
    {'max_abs': 1.0, 'max_abs_over_max': 0.25, 'nan': 0}
    """
    if reference.dtype.kind not in 'fc' or reference.ndim == 0:
        return dict(equal=bool(np.array_equal(reference, candidate)))

    # Work in small slices so memory-mapped tables stay on disk.
    error, scale, nan = 0., 0., 0
    for start in range(0, max(len(reference), 1), DIFFERENCE_BLOCK_ROWS):
        block = slice(start, start + DIFFERENCE_BLOCK_ROWS)
        delta = np.abs(reference[block] - candidate[block])
        nan += int(np.isnan(delta).sum())
        error = max(error, float(np.nanmax(delta, initial=0.)))
        scale = max(scale, float(np.max(np.abs(reference[block]), initial=0.)))
    return dict(max_abs=error, max_abs_over_max=error / scale if scale else error, nan=nan)


def compare(args: argparse.Namespace) -> int:
    """Report the largest absolute and relative differences of each table array.

    The relative error is the absolute error divided by the largest
    magnitude of the reference. Non-floating arrays are checked for equality.

    Parameters
    ----------
    args : argparse.Namespace
        ``reference`` and ``candidate`` runtime directories and the ``report`` file.

    Returns
    -------
    int
        Zero after writing a JSON report of the comparison.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     root = Path(directory)
    ...     report = root / "comparison.json"
    ...     status = compare(argparse.Namespace(reference=root, candidate=root, report=report))
    ...     status, json.loads(report.read_text())
    (0, [])
    """
    reference = args.reference.resolve()
    candidate = args.candidate.resolve()
    rows = []
    for path in sorted((reference / 'tables').rglob('*')):
        if not path.is_file() or path.suffix not in ('.npy', '.npz'):
            continue
        rel = path.relative_to(reference)
        original = _array_members(path)
        rebuilt = _array_members(candidate / rel)
        for member, array in original.items():
            stats = _array_difference(np.asarray(array), np.asarray(rebuilt[member]))
            rows.append(dict(path=str(rel), member=member, **stats))
    args.report.write_text(json.dumps(rows, indent=1) + '\n')
    for row in rows:
        if row.get('max_abs', 0) > 0 or row.get('equal') is False or row.get('nan'):
            _write_json_line(row)
    return 0


def _parser() -> argparse.ArgumentParser:
    """Argument parser of ``lighthit-tables`` with the commands verify, pack, unpack and compare."""
    parser = argparse.ArgumentParser(prog='lighthit-tables', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    verify_parser = commands.add_parser('verify', help='check runtime files against bundle.json')
    verify_parser.add_argument('--bundle', type=Path, required=True)

    pack_parser = commands.add_parser('pack', help='write the exact or reduced transport of a complete runtime')
    pack_parser.add_argument('--bundle', type=Path, required=True)
    pack_parser.add_argument('--output', type=Path, required=True)
    pack_parser.add_argument('--tolerance', type=float,
                             help='maximum relative row error of the reduced primaries; omit for the exact form')
    pack_parser.add_argument('--drop-rte-order1', action='store_true',
                             help='omit the order-1 RTE moments (unused by the glass route)')
    pack_parser.add_argument('--groups', nargs='+', help='reduce only these groups (default: all)')
    pack_parser.add_argument('--deflate', action='store_true',
                             help='byte-shuffled deflate of stored arrays (standard library only)')
    pack_parser.add_argument('--jobs', type=int, default=os.cpu_count() or 1)

    unpack_parser = commands.add_parser('unpack', help='rebuild a complete runtime from its transport')
    unpack_parser.add_argument('--input', type=Path, required=True)
    unpack_parser.add_argument('--output', type=Path, required=True)
    unpack_parser.add_argument('--jobs', type=int, default=os.cpu_count() or 1)

    compare_parser = commands.add_parser('compare', help='largest array differences between two runtimes')
    compare_parser.add_argument('--reference', type=Path, required=True)
    compare_parser.add_argument('--candidate', type=Path, required=True)
    compare_parser.add_argument('--report', type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run one bundle operation.

    Parameters
    ----------
    argv : sequence of str, optional
        Command line without the program name; ``sys.argv[1:]`` if omitted.

    Returns
    -------
    int
        The command status. Verification returns 2 for missing or changed files.

    Example
    -------
    >>> _parser().parse_args(["verify", "--bundle", "full"]).command
    'verify'
    """
    parser = _parser()
    args = parser.parse_args(argv)
    if args.command == 'pack' and args.tolerance is not None and not 0 < args.tolerance < 1:
        parser.error('tolerance in (0,1) required')
    commands = dict(verify=verify, pack=pack, unpack=unpack, compare=compare)
    return commands[args.command](args)


if __name__ == '__main__':
    raise SystemExit(main())
