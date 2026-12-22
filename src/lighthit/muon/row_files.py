r"""Row files of the order-1 atlases: checked once per process, their rows shared and kept within a limit.

Why
---
The time CDFs of one radius of an order-1 atlas are one file
(:class:`lighthit.muon.track_first_atlas.TrackFirstAtlasStore`), 41 MB in
the time anchors of the synthetic detector. The muon route asks for them OM
by OM, and neighbouring OMs lie at different distances from the track, so the
same rows come back again and again: one muon of 100 GeV asks 3176 times for
the rows of 72 files. With two rows kept per atlas 982 of these requests read
and check a file, 40 GB per event and half of its time. Here a file is checked
against its SHA-256 once per process, and a row that is stored without
compression is mapped into memory instead of copied.

Notation
--------
========================  ==============================================  =====
symbol                    name in the code                                unit
========================  ==============================================  =====
:math:`s`                 stamp of a file: device, inode, size and time   --
                          of the last change (:class:`FileStamp`)
:math:`B`                 ``limit_bytes``, limit of the kept rows         bytes
:math:`b_k`               ``nbytes`` of the tables of row :math:`k`       bytes
========================  ==============================================  =====

Method
------
:meth:`RowFiles.row` reads as these steps.

1. **Stamp** (:func:`file_stamp`): :math:`s` is read from the file system on
   every request. A kept row with the same :math:`s` is returned.
2. **Check** (:meth:`RowFiles.verify`): a file whose :math:`s` is new to this
   process is read once and compared with its SHA-256; a file that was
   changed or replaced has a new :math:`s` and is checked again.
3. **Read** (:func:`npz_tables`): a table stored in the ``.npz`` without
   compression is a contiguous block of the file and is mapped read-only: its
   pages are those of the file cache of the system, shared by all processes of
   the machine, and the system takes them back when memory is short. A
   compressed table is read into the memory of the process.
4. **Limit**: the rows used last are kept while

   .. math::
       \sum_k b_k \le B ,

   mapped rows included; the last row is kept in any case. A row that was
   dropped is mapped again without a new check.

One lock guards steps 1-4, so threads share the rows; a row in use survives
its removal from the cache. All stores of a process share one cache
(:func:`shared_rows`), so :math:`B` holds for the process and not for each
atlas. Docs: ``docs/muon-primary.md``, "Reading the rows".
"""
from __future__ import annotations

import hashlib
import os
import struct
import threading
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import BinaryIO, Callable, NamedTuple

import numpy as np

__all__ = ["ROW_LIMIT_VARIABLE", "DEFAULT_ROW_LIMIT_BYTES", "FileStamp", "RowFiles", "file_stamp", "npz_tables",
           "row_limit_bytes", "shared_rows"]

#: Environment variable with the limit :math:`B` of a process, in units of
#: :data:`BYTES_PER_GB`.
ROW_LIMIT_VARIABLE = "LIGHTHIT_MUON_ROWS_GB"

BYTES_PER_GB = 10**9

#: Default limit :math:`B`, bytes. It holds all compressed rows of an atlas of the
#: synthetic detector (57 rows, 0.69 GB). For mapped rows the limit does not set the
#: speed: a muon of 100 GeV takes 29-34 s for every limit from 0.05 to 4 GB (14
#: cores, 2026-12-22; the table is in ``docs/muon-primary.md``, "Reading the rows").
DEFAULT_ROW_LIMIT_BYTES = 1 * BYTES_PER_GB

#: Length of the fixed part of a local file header of a ZIP archive
#: (APPNOTE.TXT 4.3.7): the name and the extra field follow it, then the data.
LOCAL_HEADER_BYTES = 30

#: Place of the lengths of the name and of the extra field in that header.
LOCAL_HEADER_LENGTHS = slice(26, 30)


class FileStamp(NamedTuple):
    """What the file system says about a file; another content comes with another stamp (step 1)."""

    device: int          #: device that holds the file
    inode: int           #: number of the file on the device
    size_bytes: int      #: size, bytes
    modified_ns: int     #: time of the last change, ns


class _Checked(NamedTuple):
    """A file that passed the check of step 2."""

    stamp: FileStamp
    sha256: str


class _KeptRow(NamedTuple):
    """A row in the cache (step 4)."""

    stamp: FileStamp
    row: NamedTuple
    size_bytes: int


def file_stamp(path: str | Path) -> FileStamp:
    """Stamp of a file (step 1).

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    FileStamp

    Example
    -------
    Replacing a file by one of the same size changes the stamp:

    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path, other = Path(directory) / "row", Path(directory) / "other"
    ...     _ = path.write_bytes(b"one"), other.write_bytes(b"two")
    ...     before = file_stamp(path)
    ...     same = file_stamp(path) == before
    ...     _ = other.replace(path)
    ...     same, before.size_bytes, file_stamp(path) == before
    (True, 3, False)
    """
    status = os.stat(path)
    return FileStamp(device=status.st_dev, inode=status.st_ino, size_bytes=status.st_size,
                     modified_ns=status.st_mtime_ns)


def npz_tables(path: str | Path, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Tables of an ``.npz`` file, read-only; the ones stored without compression are mapped (step 3).

    Parameters
    ----------
    path : str or Path
    names : tuple of str
        Tables to return.

    Returns
    -------
    dict
        ``name -> array``.

    Example
    -------
    >>> from tempfile import TemporaryDirectory
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "row.npz"
    ...     np.savez(path, a=np.arange(3.0))
    ...     stored = npz_tables(path, ("a",))["a"].tolist()
    ...     np.savez_compressed(path, a=np.arange(3.0))
    ...     stored, npz_tables(path, ("a",))["a"].tolist()
    ([0.0, 1.0, 2.0], [0.0, 1.0, 2.0])
    """
    tables = {}
    with open(path, "rb") as stream, zipfile.ZipFile(stream) as archive:
        for name in names:
            member = archive.getinfo(name + ".npy")
            if member.compress_type == zipfile.ZIP_STORED:
                tables[name] = _mapped_table(stream, member)
                continue
            with archive.open(member) as packed:
                table = np.lib.format.read_array(packed, allow_pickle=False)
            table.flags.writeable = False
            tables[name] = table
    return tables


def _mapped_table(stream: BinaryIO, member: zipfile.ZipInfo) -> np.ndarray:
    """Map the block of the file that holds an uncompressed ``.npy`` member."""
    # the member: fixed header, name, extra field, then the .npy file as it is
    stream.seek(member.header_offset)
    lengths = stream.read(LOCAL_HEADER_BYTES)[LOCAL_HEADER_LENGTHS]
    name_bytes, extra_bytes = struct.unpack("<HH", lengths)
    stream.seek(member.header_offset + LOCAL_HEADER_BYTES + name_bytes + extra_bytes)

    # the .npy file: its header, then the numbers
    version = np.lib.format.read_magic(stream)
    read_header = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran_order, dtype = read_header(stream)
    mapped = np.memmap(stream, dtype=dtype, mode="r", offset=stream.tell(), shape=shape,
                       order="F" if fortran_order else "C")
    return np.asarray(mapped)


def row_limit_bytes() -> int:
    """The limit :math:`B` of this process: :data:`ROW_LIMIT_VARIABLE`, else :data:`DEFAULT_ROW_LIMIT_BYTES`.

    Returns
    -------
    int
        Bytes.

    Example
    -------
    >>> from unittest.mock import patch
    >>> with patch.dict(os.environ, {ROW_LIMIT_VARIABLE: "2.5"}):
    ...     row_limit_bytes()
    2500000000
    """
    text = os.environ.get(ROW_LIMIT_VARIABLE)
    if not text:
        return DEFAULT_ROW_LIMIT_BYTES
    try:
        limit = float(text) * BYTES_PER_GB
    except ValueError:
        limit = np.nan
    if not np.isfinite(limit) or limit <= 0:
        raise ValueError(f"{ROW_LIMIT_VARIABLE} must be a positive number of GB, got {text!r}")
    return int(limit)


class RowFiles:
    """Checked files and the rows used last, for all stores and threads of a process (steps 1-4).

    Attributes
    ----------
    limit_bytes : int
        :math:`B`; the row used last is kept even when it is larger.

    Example
    -------
    Two requests, one read; the limit holds one row of 24 bytes:

    >>> from tempfile import TemporaryDirectory
    >>> class Row(NamedTuple):
    ...     a: np.ndarray
    >>> rows, reads = RowFiles(limit_bytes=30), []
    >>> def read(path):
    ...     reads.append(path.name)
    ...     return Row(**npz_tables(path, Row._fields))
    >>> with TemporaryDirectory() as directory:
    ...     for name in ("one", "one", "two", "one"):
    ...         path = Path(directory) / name
    ...         if not path.exists():
    ...             with path.open("wb") as stream:
    ...                 np.savez(stream, a=np.arange(3.0))
    ...         digest = hashlib.sha256(path.read_bytes()).hexdigest()
    ...         row = rows.row(path, sha256=digest, read=read, accept=lambda row: None)
    >>> reads, row.a.tolist(), rows.resident_bytes()
    (['one', 'two', 'one'], [0.0, 1.0, 2.0], 24)
    """

    def __init__(self, limit_bytes: int) -> None:
        if limit_bytes <= 0:
            raise ValueError("the limit of the rows must be positive")
        self.limit_bytes = int(limit_bytes)
        self._lock = threading.RLock()
        self._checked: dict[str, _Checked] = {}
        self._accepted: dict[str, FileStamp] = {}
        self._rows: OrderedDict[str, _KeptRow] = OrderedDict()

    def verify(self, path: str | Path, sha256: str) -> FileStamp:
        """Compare a file with its SHA-256, once per process and stamp (step 2).

        Parameters
        ----------
        path : str or Path
        sha256 : str
            Expected digest, hexadecimal.

        Returns
        -------
        FileStamp
            Stamp of the checked file; another digest raises ``ValueError``.

        Example
        -------
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     path = Path(directory) / "empty"
        ...     path.touch()
        ...     RowFiles(limit_bytes=1).verify(path, hashlib.sha256(b"").hexdigest()).size_bytes
        0
        """
        key = os.path.abspath(path)
        with self._lock:
            checked = _Checked(stamp=file_stamp(key), sha256=sha256)
            if self._checked.get(key) != checked:
                if hashlib.sha256(Path(key).read_bytes()).hexdigest() != sha256:
                    raise ValueError(f"checksum mismatch: {path} is not the file of its manifest")
                self._checked[key] = checked
            return checked.stamp

    def row(self, path: str | Path, *, sha256: str, read: Callable[[Path], NamedTuple],
            accept: Callable[[NamedTuple], None]) -> NamedTuple:
        """The row of a file (steps 1-4).

        Parameters
        ----------
        path : str or Path
        sha256 : str
            Expected digest of the file, hexadecimal.
        read : callable
            ``read(path)`` gives the row, a named tuple of arrays.
        accept : callable
            ``accept(row)`` raises for tables of a wrong shape or content;
            called once per check of the file.

        Returns
        -------
        NamedTuple
            The row of ``read``; its arrays are shared and read-only.

        Example
        -------
        See :class:`RowFiles`.
        """
        key = os.path.abspath(path)
        with self._lock:
            # 1-2. the stamp; a new file is checked against its SHA-256
            stamp = self.verify(key, sha256)
            kept = self._rows.get(key)
            if kept is not None and kept.stamp == stamp:
                self._rows.move_to_end(key)
                return kept.row

            # 3. map or read the tables; those of a new file are checked once
            row = read(Path(key))
            if self._accepted.get(key) != stamp:
                accept(row)
                self._accepted[key] = stamp

            # 4. the rows used last, within the limit
            self._rows[key] = _KeptRow(stamp=stamp, row=row, size_bytes=sum(table.nbytes for table in row))
            self._rows.move_to_end(key)
            while len(self._rows) > 1 and self.resident_bytes() > self.limit_bytes:
                self._rows.popitem(last=False)
            return row

    def resident_bytes(self, directory: str | Path | None = None) -> int:
        """Bytes of the kept rows, all of them or those of one directory.

        Parameters
        ----------
        directory : str or Path, optional

        Returns
        -------
        int
            Bytes, mapped rows included.

        Example
        -------
        See :class:`RowFiles`.
        """
        with self._lock:
            if directory is None:
                return sum(kept.size_bytes for kept in self._rows.values())
            parent = os.path.abspath(directory)
            return sum(kept.size_bytes for key, kept in self._rows.items() if os.path.dirname(key) == parent)


_SHARED_LOCK = threading.Lock()
_shared: RowFiles | None = None


def shared_rows() -> RowFiles:
    """The cache of this process, made at the first call with the limit :func:`row_limit_bytes`.

    Returns
    -------
    RowFiles

    Example
    -------
    >>> shared_rows() is shared_rows()
    True
    """
    global _shared
    with _SHARED_LOCK:
        if _shared is None:
            _shared = RowFiles(row_limit_bytes())
        return _shared
