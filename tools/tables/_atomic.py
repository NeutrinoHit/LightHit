"""Publish complete construction checkpoints without exposing partial files.

Why
---
A reader should see either the old complete checkpoint or the new one.

Notation
--------
The destination path names an NPZ array archive or a JSON document.

Method
------
Write in an adjacent temporary directory on the same filesystem, then
replace the destination after closing the file. The individual builders
validate each completed product. Replacement time depends on file size.
"""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import numpy as np
from numpy.typing import ArrayLike


def savez(path: str | Path, **arrays: ArrayLike) -> None:
    """Replace the destination with an archive of the named arrays.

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
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='table-', dir=path.parent) as directory:
        temporary = Path(directory) / 'checkpoint.npz'
        np.savez_compressed(temporary, **arrays)
        temporary.replace(path)


def write_json(path: str | Path, value: dict) -> None:
    """Replace the destination with a JSON document of finite values.

    Returns
    -------
    None
        The completed document is available at path.

    Examples
    --------
    >>> with TemporaryDirectory() as directory:
    ...     path = Path(directory) / "manifest.json"
    ...     write_json(path, {"complete": True})
    ...     print(json.loads(path.read_text()))
    {'complete': True}
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix='table-', dir=path.parent) as directory:
        temporary = Path(directory) / 'checkpoint.json'
        temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
        temporary.replace(path)
