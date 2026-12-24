"""Publish a finished checkpoint so that a reader never opens a half-written file.

Why
---
The table builders run for hours and are interrupted and resumed. A resumed
build, or a process that reads the tables while they are built, must see
either the previous complete checkpoint or the new complete one. A partly
written archive would be read as damaged data.

Notation
--------
===============  =============  ==============================================
quantity         code           meaning
===============  =============  ==============================================
destination      ``path``       the ``.npz`` archive or ``.json`` document
temporary file   ``temporary``  the same content, written next to ``path``
===============  =============  ==============================================

Method
------
1. Create the parent directory of the destination.
2. Create a temporary directory inside that parent. It is then on the same
   filesystem as the destination; a rename is atomic only within one
   filesystem.
3. Write the file into the temporary directory and close it. The time of this
   step grows with the size of the file.
4. Rename it over the destination (``Path.replace``, that is ``os.replace``).
   The rename copies no data: a reader that opens the destination sees the old
   file or the complete new one.
5. Leaving the temporary directory removes it. If step 3 raised, the partial
   file goes with it and the destination keeps its previous content.

The builders that call this module validate each product before they publish
it. :func:`report_line` is the one place where a builder writes a line of
its report to standard output.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, TextIO
import json
import sys

import numpy as np
from numpy.typing import ArrayLike

#: Prefix of the temporary directories. ``build_receiver_bundle.inventory``
#: leaves directories with this prefix out of the list of products.
TEMPORARY_PREFIX = 'table-'


def publish(path: str | Path, write: Callable[[Path], None], suffix: str) -> None:
    """Write a file next to the destination, then rename it over the destination.

    Steps 1 to 5 of the module docstring.

    Parameters
    ----------
    path : str or Path
        Destination file. Its parent directories are created.
    write : callable
        ``write(temporary)`` writes and closes the complete file at the path
        it is given.
    suffix : str
        Extension of the temporary file, with the dot (``'.npz'``). numpy
        appends ``.npz`` to a name without it, so the temporary file must
        carry the extension of the destination.

    Returns
    -------
    None
        The complete file is at ``path``. If ``write`` raises, the exception
        propagates and ``path`` is unchanged.

    Examples
    --------
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "note.txt"
    ...     publish(path, write=lambda temporary: temporary.write_text("done"), suffix=".txt")
    ...     print(path.read_text(), [item.name for item in path.parent.iterdir()])
    done ['note.txt']
    """
    path = Path(path)
    # 1. the parent directory of the destination
    path.parent.mkdir(parents=True, exist_ok=True)
    # 2. a temporary directory on the same filesystem
    with TemporaryDirectory(prefix=TEMPORARY_PREFIX, dir=path.parent) as directory:
        temporary = Path(directory) / ('checkpoint' + suffix)
        # 3. the complete file
        write(temporary)
        # 4. the atomic rename
        temporary.replace(path)
    # 5. the temporary directory is removed on leaving the context


def savez(path: str | Path, **arrays: ArrayLike) -> None:
    """Replace the destination with a compressed archive of the named arrays.

    Unlike ``numpy.savez`` the archive is compressed
    (``numpy.savez_compressed``) and appears at the destination in one rename
    (:func:`publish`).

    Parameters
    ----------
    path : str or Path
        Destination ``.npz`` file. Its parent directories are created.
    **arrays : array_like
        Each array is stored under its keyword name.

    Returns
    -------
    None
        The completed archive is available at path.

    Examples
    --------
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "row.npz"
    ...     savez(path, charge=np.ones(2))
    ...     with np.load(path) as row:
    ...         print(row["charge"].tolist())
    [1.0, 1.0]
    """
    publish(path, write=lambda temporary: np.savez_compressed(temporary, **arrays), suffix='.npz')


def write_json(path: str | Path, value: dict) -> None:
    """Replace the destination with a JSON document of finite values.

    Parameters
    ----------
    path : str or Path
        Destination ``.json`` file. Its parent directories are created.
    value : dict
        JSON-serialisable content. Every float must be finite.

    Returns
    -------
    None
        The completed document is available at path.

    Raises
    ------
    ValueError
        If ``value`` contains NaN or infinity (``json.dumps`` with
        ``allow_nan=False``). The destination is then unchanged.

    Examples
    --------
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "manifest.json"
    ...     write_json(path, {"complete": True})
    ...     print(json.loads(path.read_text()))
    {'complete': True}

    A value that is not finite is refused and nothing is written:

    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "manifest.json"
    ...     try:
    ...         write_json(path, {"charge": float("nan")})
    ...     except ValueError:
    ...         print(path.exists())
    False
    """
    text = json.dumps(value, indent=2, allow_nan=False) + '\n'
    publish(path, write=lambda temporary: temporary.write_text(text), suffix='.json')


def report_line(*fields: object, stream: TextIO | None = None) -> None:
    """Write one line of a builder's report: the fields joined by spaces.

    Standard output is the interface of a builder to the process that started
    it: ``build_receiver_bundle.py`` copies it into the log of the stage, and
    the experiment harness reads the last JSON document from it. Each event is
    one line, an optional label (``ROW``, ``CHECK``, ``SUMMARY``) followed by
    a JSON record. The line is flushed, so the log of a long build is current.

    Parameters
    ----------
    *fields : object
        Label and values; each is converted with ``str``.
    stream : text stream, optional
        Destination; standard output by default. A builder reports the reason
        of a stopped build on ``sys.stderr``.

    Returns
    -------
    None

    Examples
    --------
    >>> report_line("ROW", json.dumps({"rho_m": 3.0}))
    ROW {"rho_m": 3.0}
    """
    stream = sys.stdout if stream is None else stream
    stream.write(' '.join(str(field) for field in fields) + '\n')
    stream.flush()
