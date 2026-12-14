"""Prepared runtime tables: file check and compact transport (``lighthit-tables``).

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
for an RTE field. With row samples ``x``, the scale is ``s = max(abs(x))``
(or 1 for a zero row), and the error is ``max(abs(x_decoded - x)) / s``.

Method
------
1. Catalogue and copy the primary tables.
2. In reduced form, encode normalized rows and measure their reconstruction.
3. Seal the transport with file hashes.
4. On unpack, restore the copied and reduced arrays, rebuild derived arrays,
   and verify the exact files against the original hashes.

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
increase the maximum error. The muon atlases pin each row file by SHA256
and are always kept exact. The recorded error is the maximum over rows of
the absolute error divided by the row's largest magnitude.

For the analytic CDF family in ``notebooks/compact.ipynb``, a tolerance of
``1e-6`` gives a rank-five single-precision POD with maximum normalized
error ``1.64e-7``. ``scripts/synthetic_measurements.py`` reproduces this test.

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
"""
from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import hashlib
import io
import json
import os
import resource
import shutil
import sys
import time
import zipfile
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

SCHEMA='lighthit/compact-bundle/1'
FIRST='tables/first-entry/'
DERIVED={
    'q1-integral':[FIRST+'q1-reference/'+b+'_integral.npy' for b in ('hit','miss')],
    'q1-adaptive':[FIRST+'q1-adaptive/'+b+'_'+n+'.npy' for b in ('hit','miss')
                   for n in ('cdf','integral','charge','time_error','quad_coarse','quad_fine')],
    'q1-bands':[FIRST+'q1-bands/'+b+'_'+n+'.npy' for b in ('hit','miss')
                for n in ('cdf','charge','error','quad_coarse','quad_fine')],
    'ge2':['tables/ge2-pack/array-000.npy','tables/ge2-pack/array-001.npy','tables/ge2-band-fold/folded.npy']}
ORDER=('q1-integral','q1-adaptive','q1-bands','ge2')
# (group, glob, npz members or None, row axis, codec, kind); kind 'cdf' keeps endpoints.
GROUPS=[
    ('geometry-hit',FIRST+'geometry/hit_cdf.npy',None,2,'pod','cdf'),
    ('geometry-primary-hit',FIRST+'geometry-primary/hit_cdf.npy',None,2,'pod','cdf'),
    ('q1-reference-hit',FIRST+'q1-reference/hit_cdf.npy',None,2,'pod','cdf'),
    ('geometry-miss',FIRST+'geometry/miss_cdf.npy',None,2,'scaled32','cdf'),
    ('geometry-primary-miss',FIRST+'geometry-primary/miss_cdf.npy',None,2,'scaled32','cdf'),
    ('q1-reference-miss',FIRST+'q1-reference/miss_cdf.npy',None,2,'pod','cdf'),
    # The muon atlases are absent on purpose: their manifests pin every row
    # file by SHA256 and the loaders verify it, so they travel exactly.
    ('rte-cache','tables/rte-cache/directional-*.npz',('coefficients',),0,'scaled32','field')]
SIDE = ('scale', 'first', 'last', 'flags')
MONOTONE = 1 << 0
NONNEGATIVE = 1 << 1


def digest(path: str | Path) -> str:
    """Return the SHA256 hex digest, streaming the file in blocks.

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
        for block in iter(lambda: stream.read(1 << 22), b''):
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


# Shuffled deflate store.
MAGIC = b'LHSHZ1\n'
CHUNK = 1 << 26


def shz_write(path: str | Path, array: np.ndarray, prefix: bytes = b'', level: int = 6) -> None:
    """Shuffle bytes of C-order array elements and deflate each block.

    A block groups the first byte of each element, then the second, and
    so on. The trailer records the lengths of the compressed blocks and
    the input shape and type. Set ``prefix`` to retain an original NPY
    header verbatim. ``level`` is the default compression level of zlib.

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
    step = max(1, CHUNK // item_bytes)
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
        stream.write(len(metadata).to_bytes(8, 'little'))
    temporary.replace(path)


def shz_meta(path: str | Path) -> dict:
    """Read the JSON trailer of a shuffled array.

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
        stream.seek(-8, os.SEEK_END)
        length = int.from_bytes(stream.read(8), 'little')
        stream.seek(-8 - length, os.SEEK_END)
        return json.loads(stream.read(length))


def shz_read(path: str | Path, out: np.ndarray | None = None) -> np.ndarray:
    """Inflate each block and restore the original element byte order.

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
        for i, size in enumerate(metadata['sizes']):
            raw = np.frombuffer(zlib.decompress(stream.read(size)), np.uint8).reshape(dtype.itemsize, -1)
            start = i * metadata['step']
            flat[start:start + raw.shape[1]] = np.ascontiguousarray(raw.T).view(dtype).reshape(-1)
    return array


def npy_to_shz(source: str | Path, target: str | Path) -> str:
    """Compress an NPY array while retaining its header.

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
        version = np.lib.format.read_magic(stream)
        read_header = (np.lib.format.read_array_header_1_0 if version == (1, 0)
                       else np.lib.format.read_array_header_2_0)
        read_header(stream)
        offset = stream.tell()
        stream.seek(0)
        prefix = stream.read(offset)
    shz_write(target, np.load(source, mmap_mode='r'), prefix=prefix)
    return str(target)


def shz_to_npy(source: str | Path, target: str | Path) -> str:
    """Restore a compressed NPY file with its original header.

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


def _parallel(function,pairs,jobs):
    if not pairs:
        return
    with ProcessPoolExecutor(max_workers=max(1,min(jobs,len(pairs)))) as pool:
        for result in pool.map(function,*zip(*pairs)):
            pass


# ---------------------------------------------------------------- row codecs

def _rows(array, axis):
    return np.moveaxis(np.asarray(array), axis, -1).reshape(-1, array.shape[axis])


def _unrows(rows, shape, axis):
    moved = list(shape)
    moved.append(moved.pop(axis))
    return np.ascontiguousarray(np.moveaxis(rows.reshape(moved), -1, axis))


def _side(rows, kind):
    scale = np.abs(rows).max(axis=1)
    scale = np.where(scale > 0, scale, 1.)
    if kind != 'cdf':
        return dict(scale=scale)
    monotone = np.all(np.diff(rows, axis=1) >= 0, axis=1)
    nonnegative = np.all(rows >= 0, axis=1)
    flags = (MONOTONE * monotone).astype(np.uint8) | (NONNEGATIVE * nonnegative).astype(np.uint8)
    return dict(scale=scale, first=rows[:, 0].copy(), last=rows[:, -1].copy(), flags=flags)


def _finish(normal, side):
    """Scaled rows with exact CDF endpoints and monotone/nonnegative projection."""
    rows = normal * side['scale'][:, None]
    if 'flags' not in side:
        return rows
    first, last, flags = side['first'], side['last'], side['flags']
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


def _decode(entry, basis):
    coefficients = entry['coef']
    normal = coefficients.astype(np.complex128 if coefficients.dtype.kind == 'c' else float)
    if basis is not None:
        normal = normal @ basis.T
    return _finish(normal, {name: entry[name] for name in SIDE if name in entry})


def _slice(side, block):
    return {name: value[block] for name, value in side.items()}


def _single(rows):
    return np.complex64 if np.iscomplexobj(rows) else np.float32


def _error(parts, basis, rank, dtype):
    """Maximum normalized error after restoring endpoint and shape constraints."""
    worst = 0.
    projection = None if basis is None else basis[:, :rank]
    for side, rows in parts:
        storage_dtype = dtype or _single(rows)
        for start in range(0, len(rows), 1 << 15):
            block = slice(start, start + (1 << 15))
            row_data = _slice(side, block)
            normal = rows[block] / row_data["scale"][:, None]
            coefficients = normal if projection is None else normal @ projection
            restored = _decode(dict(row_data, coef=coefficients.astype(storage_dtype)), projection)
            worst = max(worst, float(np.max(np.abs(restored - rows[block]) / row_data["scale"][:, None])))
    return worst


class EncodedRows(NamedTuple):
    """One codec report and basis, with a factor array for each input."""

    metadata: dict
    basis: np.ndarray | None
    parts: list[dict[str, np.ndarray]]


def _pod_basis(parts):
    """Accumulate QR factors in bounded blocks before taking the shared SVD."""
    from numpy.linalg import qr, svd

    factors = []
    for side, rows in parts:
        for start in range(0, len(rows), 1 << 16):
            block = slice(start, start + (1 << 16))
            chunk = rows[block] / side["scale"][block, None]
            factors.append(qr(chunk, mode="r") if len(chunk) > chunk.shape[1] else chunk)
    stacked = np.vstack(factors)
    triangular = qr(stacked, mode="r") if len(stacked) > stacked.shape[1] else stacked
    singular_values, right_vectors = svd(triangular, full_matrices=False)[1:]
    return np.ascontiguousarray(right_vectors.T), singular_values


def _pod_rank(parts, basis, tolerance, dtype):
    columns = basis.shape[0]
    if _error(parts, basis, columns, dtype=dtype) > tolerance:
        return None
    lower, upper = 1, columns
    while lower < upper:
        rank = (lower + upper) // 2
        if _error(parts, basis, rank, dtype=dtype) <= tolerance:
            upper = rank
        else:
            lower = rank + 1
    return lower


def _encoding(parts, *, codec, tolerance):
    single = _single(parts[0][1])
    scaled_error = None
    if codec == "pod":
        basis, singular_values = _pod_basis(parts)
        for dtype in (single, np.float64):
            rank = _pod_rank(parts, basis, tolerance, dtype=dtype)
            if rank is None:
                continue
            if rank * np.dtype(dtype).itemsize >= basis.shape[0] * np.dtype(single).itemsize:
                if scaled_error is None:
                    scaled_error = _error(parts, None, None, dtype=None)
                if scaled_error <= tolerance:
                    break
            projection = np.ascontiguousarray(basis[:, :rank])
            report = dict(codec="pod", rank=int(rank), dtype=np.dtype(dtype).name,
                          singular_values=singular_values[:128].tolist(),
                          max_row_error=_error(parts, projection, rank, dtype=dtype))
            return report, projection, dtype
        else:
            raise ValueError("tolerance is below the representable row error")
    if scaled_error is None:
        scaled_error = _error(parts, None, None, dtype=None)
    if scaled_error > tolerance:
        raise ValueError("tolerance is below the representable scaled32 row error; use exact packing")
    return dict(codec="scaled32", rank=None, dtype="single", max_row_error=scaled_error), None, None


def encode(arrays: Sequence[np.ndarray], axis: int, codec: str,
           kind: str, tolerance: float) -> EncodedRows:
    """Factors of a group of arrays sharing the row axis.

    Each normalized row is projected onto the shared POD basis if selected.
    The stored coefficients are single precision where that meets the
    tolerance, and double precision where the POD requires it. A CDF
    retains its exact endpoints and its monotonicity or nonnegativity.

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
        parts.append((_side(rows, kind), rows))
    metadata, basis, dtype = _encoding(parts, codec=codec, tolerance=tolerance)
    factors = []
    for side, rows in parts:
        normal = rows / side["scale"][:, None]
        coefficients = normal if basis is None else normal @ basis
        factors.append(dict(side, coef=coefficients.astype(dtype or _single(rows))))
    return EncodedRows(metadata, basis, factors)


def decode_rows(encoded: EncodedRows, index: int, *, shape: Sequence[int], axis: int) -> np.ndarray:
    """Reconstruct one encoded array with its original axis order.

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


# ---------------------------------------------------------------- pack

def _npy_shape(path):
    with open(path,'rb') as f:
        version=np.lib.format.read_magic(f)
        reader=np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
        return reader(f)[0]


def _member(path,name,drop_order1):
    with np.load(path,allow_pickle=False) as d:
        a=d[name]
    if drop_order1 and 'rte-cache' in str(path):
        a=a[...,1]
    return a


@dataclass
class PackCatalogue:
    """The ordered manifest entries and the two queues of primary data."""

    entries: list[dict] = field(default_factory=list)
    groups: dict[str, list[tuple[str, str | None]]] = field(default_factory=dict)
    deflate_paths: list[tuple[Path, Path]] = field(default_factory=list)


def _source_record(source, args):
    if args.output.exists():
        raise FileExistsError("fresh output directory required")
    record = json.loads((source / "bundle.json").read_text())
    if not record.get("complete"):
        raise ValueError("incomplete source bundle")
    files = record["files"]
    derived = {path: recipe for recipe, paths in DERIVED.items() for path in paths}
    missing = [path for path in derived if path not in files]
    if missing:
        raise ValueError("source lacks derived products: " + ", ".join(missing))
    if args.drop_rte_order1 and args.tolerance is None:
        raise ValueError("--drop-rte-order1 needs the reduced form")
    return files, derived


def _coded_paths(source, args):
    if args.tolerance is None:
        return {}
    return {
        str(path.relative_to(source)): spec
        for spec in GROUPS if not args.groups or spec[0] in args.groups
        for path in sorted(source.glob(spec[1]))
    }


def _copy_npz_metadata(path, target, members):
    """Keep archive order, compression method and the bytes of uncoded members."""
    with zipfile.ZipFile(path) as original, zipfile.ZipFile(target, "w") as copy:
        order = [(info.filename, info.compress_type) for info in original.infolist()]
        for name, method in order:
            if name[:-4] not in members:
                copy.writestr(original.getinfo(name), original.read(name), compress_type=method)
    return order


def _catalogue_coded(path, target, info, spec, *, drop_order1, groups):
    group, _, members, axis, _, _ = spec
    items = groups.setdefault(group, [])
    if members is None:
        shape = list(_npy_shape(path))
        items.append((info["path"], None))
        return dict(info, kind="coded", group=group, shape=shape, axis=axis % len(shape))

    target.parent.mkdir(parents=True, exist_ok=True)
    order = _copy_npz_metadata(path, target, members)
    with np.load(path, allow_pickle=False) as archive:
        shapes = {member: list(archive[member].shape) for member in members}
    items.extend((info["path"], member) for member in members)
    return dict(info, kind="npz", members=order, coded=list(members), shapes=shapes,
                group=group, axis=axis, order1="nan" if drop_order1 and group == "rte-cache" else None)


def _catalogue(source, args) -> PackCatalogue:
    files, derived = _source_record(source, args)
    coded = _coded_paths(source, args)
    catalogue = PackCatalogue()
    (args.output / "files").mkdir(parents=True)
    (args.output / "factors").mkdir()
    paths = sorted(str(path.relative_to(source)) for path in source.rglob("*") if path.is_file())
    for rel in paths:
        path = source / rel
        target = args.output / "files" / rel
        info = dict(path=rel, size=path.stat().st_size,
                    sha256=files.get(rel, {}).get("sha256") or digest(path))
        if rel in derived:
            entry = dict(info, kind="derived", recipe=derived[rel])
        elif rel in coded:
            entry = _catalogue_coded(path, target, info, spec=coded[rel],
                                     drop_order1=args.drop_rte_order1, groups=catalogue.groups)
        elif args.deflate and rel.endswith(".npy") and info["size"] > (1 << 20):
            catalogue.deflate_paths.append((path, Path(str(target) + ".shz")))
            entry = dict(info, kind="file", stored="shz")
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            entry = dict(info, kind="file")
        catalogue.entries.append(entry)
    return catalogue


def _encode_group(source, args, spec, items):
    start = time.perf_counter()
    group, _, _, axis, codec, kind = spec
    arrays = [
        np.load(source / rel, allow_pickle=False) if member is None
        else _member(source / rel, member, args.drop_rte_order1)
        for rel, member in items
    ]
    meta, basis, parts = encode(arrays, axis % arrays[0].ndim, codec=codec,
                                kind=kind, tolerance=args.tolerance)
    payload = {} if basis is None else {"basis": basis}
    payload.update({f"{i}/{key}": value for i, part in enumerate(parts) for key, value in part.items()})
    folder = args.output / "factors" / group
    save_factors(folder, payload, args.deflate)
    report = dict(meta, items=items, row_length=int(arrays[0].shape[axis]),
                  source_bytes=int(sum(array.nbytes for array in arrays)),
                  stored_bytes=sum(path.stat().st_size for path in folder.iterdir()),
                  seconds=time.perf_counter() - start)
    _write_json_line(dict(group=group, codec=meta["codec"], rank=meta["rank"], dtype=meta["dtype"],
                          max_row_error=meta["max_row_error"],
                          ratio=report["stored_bytes"] / report["source_bytes"],
                          seconds=report["seconds"]))
    return report


def _write_json_line(value, *, indent=None):
    sys.stdout.write(json.dumps(value, indent=indent) + "\n")
    sys.stdout.flush()


def _seal_pack(source, args, *, catalogue, groups, deflate_seconds, start):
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

    Returns
    -------
    int
        Zero after sealing the transport.

    Example
    -------
    >>> _parser().parse_args(["pack", "--bundle", "full", "--output", "packed"]).tolerance is None
    True
    """
    start = time.perf_counter()
    source = args.bundle.resolve()
    # 1. Catalogue and copy the primary tables.
    catalogue = _catalogue(source, args)
    began_deflate = time.perf_counter()
    _parallel(npy_to_shz, catalogue.deflate_paths, args.jobs)
    deflate_seconds = time.perf_counter() - began_deflate
    # 2. Encode and check each group of shared rows.
    groups = {
        spec[0]: _encode_group(source, args, spec, items=catalogue.groups[spec[0]])
        for spec in GROUPS if spec[0] in catalogue.groups
    }
    # 3. Record the file hashes and the measured encoding errors.
    _seal_pack(source, args, catalogue=catalogue, groups=groups,
               deflate_seconds=deflate_seconds, start=start)
    return 0


def seal(out: Path) -> dict[str, str]:
    """SHA256 of every stored transport file, checked before unpack.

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
    """Verify that the stored transport files match their manifest digests.

    Returns
    -------
    None
        Raise ``ValueError`` if any recorded file is missing or changed.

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
    bad = [rel for rel, sha in stored.items()
           if not (source / rel).is_file() or digest(source / rel) != sha]
    if bad:
        raise ValueError('transport files missing or changed: '+', '.join(bad[:10]))


# ---------------------------------------------------------------- derived recipes

def _save(path,array):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npy')
    np.save(tmp,np.ascontiguousarray(array),allow_pickle=False)
    tmp.replace(path)


def rebuild_q1_integral(root: Path, jobs: int) -> None:
    """Restore the panel integrals of the first-entry reference atlas.

    The primitive integrates each piecewise-linear time CDF in transformed
    time. See :func:`lighthit.receiver_first_rows.time_primitive`.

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
    for branch in ('hit','miss'):
        cdf = np.load(directory / f'{branch}_cdf.npy', mmap_mode='r')
        target = directory / f'{branch}_integral.npy'
        temporary = target.with_suffix('.tmp.npy')
        out = np.lib.format.open_memmap(temporary, mode='w+', dtype=cdf.dtype, shape=cdf.shape)
        for i in range(len(cdf)):
            out[i:i + 1] = time_primitive(np.asarray(cdf[i:i + 1]), metadata['time_u_max'])
        out.flush()
        del out
        temporary.replace(target)


def rebuild_q1_adaptive(root: Path, jobs: int) -> None:
    """Restore the adaptive CDF and its error bounds from the fine atlas.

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
        geometry_directory=geometry, radius_m=metadata['radius_m'], tables=optical_tables(metadata['tables']),
        output=work, jobs=jobs, config=SpectralFirstEntryConfig(**metadata['config']),
        geometry_indices=np.load(bands / 'geometry_indices.npy'), keep_blocks=False)
    quadratic = metadata.get('quadratic_time')
    if quadratic:
        atlas.prepare_quadratic(ReceiverGeometry.load(geometry), work)
    for name in DERIVED['q1-bands']:
        if quadratic or '_quad_' not in name:
            (work / Path(name).name).replace(root / name)
    shutil.rmtree(work)


def rebuild_ge2(root: Path, jobs: int) -> None:
    """Regenerate the order ≥2 spline packs and spectral fold from RTE moments.

    The runtime's shower manifest selects the model settings and the RTE
    cache. Both the frequency-dependent and stationary packs are restored,
    then the same band weights and quadrature fold the spectrum.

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
    from lighthit import load_model
    from lighthit.transport import KernelConfig
    from lighthit.receiver_data import decode_settings
    from lighthit.band_fold import BandFold,fold_bundle,save_folded
    from lighthit.shower.api import FREQUENCIES_PER_NS,READOUT_PER_NS
    tables=root/'tables'
    manifest=json.loads((tables/'shower-data.json').read_text())
    settings=decode_settings(manifest['kernel_settings'],tables)
    config=KernelConfig(omega_per_ns=FREQUENCIES_PER_NS,readout_omega_per_ns=READOUT_PER_NS,
        cache_directory=tables/manifest['rte_cache'],cache_policy='require',**settings)
    kernel=load_model(root/'model/bgvd-model.npz').kernel(config)
    store=kernel.ge2_kernel_store()
    indices=np.arange(len(kernel.config.omega_per_ns))
    bundle=store.bundle(kernel,indices)
    stationary=store.bundle(kernel,indices[:1])
    stationary['coefficients']=np.ascontiguousarray(stationary['coefficients'])
    work=root/'.unpack/ge2'
    shutil.rmtree(work,ignore_errors=True)
    store.save(work/'pack')
    shipped=json.loads((tables/manifest['ge2_pack']/'pack.json').read_text())
    written=json.loads((work/'pack/pack.json').read_text())
    for item in shipped['bundles']:
        # Wavelength names are optical fingerprints; last-bit platform differences
        # may rename one, and the loader adopts such aliases. Match by basis.
        match=[w for w in written['bundles'] if w['key'][1:]==item['key'][1:] and len(w['key'][0])==len(item['key'][0])]
        if len(match)!=1:
            raise ValueError('rebuilt order >=2 pack does not match the shipped pack')
        renamed=[[a,b] for a,b in zip(item['key'][0],match[0]['key'][0]) if a!=b]
        if renamed:
            _write_json_line(dict(ge2_fingerprint_aliases=renamed))
        (work/'pack'/match[0]['file']).replace(tables/manifest['ge2_pack']/item['file'])
    meta=json.loads((tables/manifest['ge2_band_fold']/'folded.json').read_text())
    fold=BandFold.of(kernel,rank=meta['band_fold']['rank'],bands=tuple(meta['band_fold']['bands']))
    folded=fold_bundle(bundle,fold,subdivide=meta['subdivide'])
    save_folded(folded,work/'fold')
    (work/'fold/folded.npy').replace(tables/manifest['ge2_band_fold']/'folded.npy')
    shutil.rmtree(work)


RECIPES=dict(zip(ORDER,(rebuild_q1_integral,rebuild_q1_adaptive,rebuild_q1_bands,rebuild_ge2)))


# ---------------------------------------------------------------- unpack

def _write_npz(target,packed,entry,arrays):
    target.parent.mkdir(parents=True,exist_ok=True)
    tmp=target.with_suffix('.tmp.npz')
    with zipfile.ZipFile(packed) as z,zipfile.ZipFile(tmp,'w') as w:
        for name,method in entry['members']:
            if name[:-4] in arrays:
                buffer=io.BytesIO()
                np.save(buffer,arrays[name[:-4]],allow_pickle=False)
                info=zipfile.ZipInfo(name,date_time=(1980,1,1,0,0,0))
                info.compress_type=method
                w.writestr(info,buffer.getvalue())
            else:w.writestr(z.getinfo(name),z.read(name),compress_type=method)
    tmp.replace(target)


def _restore_files(source, root, entries, jobs):
    expand = [(source / "files" / (e["path"] + ".shz"), root / e["path"])
              for e in entries if e.get("stored") == "shz"]
    _parallel(shz_to_npy, expand, jobs)
    for entry in entries:
        if entry["kind"] != "file" or entry.get("stored") == "shz":
            continue
        target = root / entry["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / "files" / entry["path"], target)


@dataclass
class RowDecoder:
    """Decode one factor group at a time to limit peak memory."""

    source: Path
    index: dict
    group: str | None = None
    factors: dict = field(default_factory=dict)

    def decoded(self, rel: str, member: str | None, shape: list[int], axis: int) -> np.ndarray:
        """Restore the normalized rows, then return the original axis order.

        Returns
        -------
        numpy.ndarray
            Decoded samples in the shape and axis order in the manifest.

        Example
        -------
        >>> rows = RowDecoder(Path("."), {("a.npy", None): ("cdf", 0)}, "cdf",
        ...                   {"0/coef": np.array([[1.0, 0.5]]), "0/scale": np.array([2.0])})
        >>> rows.decoded("a.npy", None, shape=[1, 2], axis=1).tolist()
        [[2.0, 1.0]]
        """
        group, index = self.index[(rel, member)]
        if group != self.group:
            self.factors.clear()
            self.factors = load_factors(self.source / "factors" / group)
            self.group = group
        basis = self.factors.get("basis")
        entry = {key: self.factors[f"{index}/{key}"] for key in SIDE + ("coef",)
                 if f"{index}/{key}" in self.factors}
        return _unrows(_decode(entry, basis), shape, axis)


def _decode_members(decoder, entry):
    arrays = {}
    for member in entry["coded"]:
        shape = entry["shapes"][member]
        if entry.get("order1"):
            full = np.zeros(shape, np.complex128)
            full[..., 1] = decoder.decoded(entry["path"], member, shape=shape[:-1],
                                            axis=entry["axis"] % (len(shape) - 1))
            arrays[member] = full
        else:
            arrays[member] = decoder.decoded(entry["path"], member, shape=shape,
                                              axis=entry["axis"] % len(shape))
    return arrays


def _restore_coded(source, root, manifest):
    index = {(rel, member): (group, i)
             for group, info in manifest["groups"].items()
             for i, (rel, member) in enumerate(info["items"])}
    decoder = RowDecoder(source, index)
    omitted = []
    for entry in manifest["entries"]:
        rel = entry["path"]
        if entry["kind"] == "coded":
            _save(root / rel, decoder.decoded(rel, None, shape=entry["shape"], axis=entry["axis"]))
        elif entry["kind"] == "npz":
            arrays = _decode_members(decoder, entry)
            _write_npz(root / rel, source / "files" / rel, entry, arrays=arrays)
            if entry.get("order1"):
                omitted.append(entry)
    return omitted


def _rebuild_products(root, entries, jobs, timings):
    for name in ORDER:
        if not any(entry.get("recipe") == name for entry in entries):
            continue
        start = time.perf_counter()
        RECIPES[name](root, jobs)
        timings[name] = time.perf_counter() - start
        _write_json_line(dict(recipe=name, seconds=timings[name], peak=peak_bytes()))


def _mark_missing_order1(root, omitted):
    # Mark omitted order-1 moments only after the ≥2 pack has been rebuilt.
    for entry in omitted:
        path = root / entry["path"]
        with np.load(path, allow_pickle=False) as archive:
            arrays = {member: archive[member] for member in entry["coded"]}
        for array in arrays.values():
            array[..., 0] = np.nan
        _write_npz(path, path, entry, arrays=arrays)


def _unpack_report(root, m, *, timings, began, jobs):
    t = time.perf_counter()
    check=[]
    for e in m['entries']:
        check.append(dict(path=e['path'],kind=e['kind'],identical=digest(root/e['path'])==e['sha256']))
    timings['sha256']=time.perf_counter()-t
    corrupt=[c['path'] for c in check if c['kind']=='file' and not c['identical']]
    report=dict(schema=SCHEMA,form=m.get('form','reduced' if m['tolerance'] is not None else 'exact'),
        source_bundle_sha256=m['source_bundle_sha256'],tolerance=m['tolerance'],
        drop_rte_order1=m['drop_rte_order1'],seconds=time.perf_counter()-began,
        timings=timings,peak=peak_bytes(),jobs=jobs,files=check,
        identical={k:[sum(c['identical'] for c in check if c['kind']==k),sum(c['kind']==k for c in check)]
                   for k in ('file','coded','npz','derived')},
        differing=[c['path'] for c in check if not c['identical']],corrupt=corrupt,
        runtime_bytes=int(sum((root/e['path']).stat().st_size for e in m['entries'])))
    (root/'unpack-report.json').write_text(json.dumps(report,indent=1)+'\n')
    _write_json_line({key: report[key] for key in ("form", "seconds", "timings", "peak",
                                                   "identical", "runtime_bytes")})
    if corrupt:
        raise ValueError('exactly transported files differ from their SHA256: '+', '.join(corrupt))



def unpack(args: argparse.Namespace) -> int:
    """Restore runtime tables from a sealed compact bundle.

    Returns
    -------
    int
        Zero after verifying the exactly transported files.

    Example
    -------
    >>> _parser().parse_args(["unpack", "--input", "packed", "--output", "runtime"]).output
    PosixPath('runtime')
    """
    began = time.perf_counter()
    source, root = args.input.resolve(), args.output
    manifest = json.loads((source / "compact.json").read_text())
    if manifest["schema"] != SCHEMA:
        raise ValueError("unknown compact bundle schema")
    if root.exists():
        raise FileExistsError("fresh output directory required")

    # 4. Verify the transport, restore its primary tables, then rebuild.
    check_transport(source, manifest)
    timings = {"transport_sha256": time.perf_counter() - began}
    root.mkdir(parents=True)
    start = time.perf_counter()
    _restore_files(source, root, manifest["entries"], jobs=args.jobs)
    timings["copy"] = time.perf_counter() - start
    start = time.perf_counter()
    omitted = _restore_coded(source, root, manifest)
    timings["decode"] = time.perf_counter() - start
    _rebuild_products(root, manifest["entries"], args.jobs, timings=timings)
    start = time.perf_counter()
    _mark_missing_order1(root, omitted)
    timings["order1"] = time.perf_counter() - start
    shutil.rmtree(root / ".unpack", ignore_errors=True)
    _unpack_report(root, manifest, timings=timings, began=began, jobs=args.jobs)
    return 0


def verify(args: argparse.Namespace) -> int:
    """Check runtime files against the bundle and unpack manifests.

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
    if path.suffix == '.npy':
        return {'': np.load(path, mmap_mode='r')}
    with np.load(path, allow_pickle=False) as archive:
        return {name: archive[name] for name in archive.files}


def _array_difference(reference, candidate):
    if reference.dtype.kind not in 'fc' or reference.ndim == 0:
        return dict(equal=bool(np.array_equal(reference, candidate)))

    # Work in small slices so memory-mapped tables stay on disk.
    error, scale, nan = 0., 0., 0
    for start in range(0, max(len(reference), 1), 16):
        block = slice(start, start + 16)
        delta = np.abs(reference[block] - candidate[block])
        nan += int(np.isnan(delta).sum())
        error = max(error, float(np.nanmax(delta, initial=0.)))
        scale = max(scale, float(np.max(np.abs(reference[block]), initial=0.)))
    return dict(max_abs=error, max_abs_over_max=error / scale if scale else error, nan=nan)


def compare(args: argparse.Namespace) -> int:
    """Report the largest absolute and relative differences of each table array.

    The relative error is the absolute error divided by the largest
    magnitude of the reference. Non-floating arrays are checked for equality.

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
