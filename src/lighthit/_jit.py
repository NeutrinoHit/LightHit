r"""Numba compilation of the package, with a cache that follows every source it was built from.

Why
---
Numba stores compiled code on disk and takes it back while the time and the
size of the file of the function are unchanged. A function compiled from
several files keeps the old code of a callee, or the old value of an imported
constant, when only the other file has changed. The kernels of this package
call each other across files, so the compiled modules import ``njit`` from
here, and their cache is tied to the content of all the files they use.

Notation
--------
========================  ====================================================
Symbol                    Meaning
========================  ====================================================
:math:`F`                 source file of a compiled function
:math:`D(F)`              :math:`F` and every file of the package that it
                          imports, directly or through others
========================  ====================================================

Method
------
1. **Files** (:func:`imported_files`, :func:`source_files`): the import
   statements of :math:`F` that point into the package, followed until no new
   file appears, give :math:`D(F)`. Statements inside functions are followed
   too: an extra file costs a compilation, a missing one a wrong number. Only
   the blocks ``if TYPE_CHECKING:`` are left out; they never run.
2. **Digest** (:func:`source_digest`): SHA-256 of the names and the contents
   of :math:`D(F)`.
3. **Cache** (:class:`PackageLocator`): Numba asks its locators where the
   code of a function lies and for a stamp of its source, and compiles again
   when the stamp differs. For a file of this package the place is the one
   that Numba chooses (``NUMBA_CACHE_DIR`` or ``__pycache__``) and the stamp
   is that of Numba together with the digest. Other packages are untouched.
"""
from __future__ import annotations

import re
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

from numba import njit, prange
from numba.core.caching import CacheImpl, _CacheLocator

__all__ = ["PACKAGE_DIR", "PackageLocator", "imported_files", "njit", "prange", "source_digest", "source_files"]

#: Directory of the package.
#:
#: :meta hide-value:
PACKAGE_DIR = Path(__file__).resolve().parent

#: An import statement: the dots and the module, then the names, in brackets or up to the end of the line.
IMPORT = re.compile(r"^[ \t]*from[ \t]+(\.*)([\w.]*)[ \t]+import[ \t]+(\([^)]*\)|[^\n]*)", re.MULTILINE)

#: A block that only type checkers read.
TYPE_BLOCK = re.compile(r"^if TYPE_CHECKING:\n(?:[ \t]+[^\n]*\n|[ \t]*\n)*", re.MULTILINE)


@lru_cache(maxsize=None)
def imported_files(path: Path) -> tuple[Path, ...]:
    """Files of the package that the import statements of one file name (step 1).

    Parameters
    ----------
    path : pathlib.Path
        A file of the package.

    Returns
    -------
    tuple of pathlib.Path

    Example
    -------
    >>> [file.name for file in imported_files(PACKAGE_DIR / 'ring_cells.py') if 'vmf' in file.name]
    ['vmf.py']
    """
    files = set()
    for dots, module, names in IMPORT.findall(TYPE_BLOCK.sub("", path.read_text(encoding="utf-8"))):
        parts = module.split(".") if module else []
        if dots:
            base = path.parents[len(dots) - 1]
        elif parts[0] == PACKAGE_DIR.name:
            base, parts = PACKAGE_DIR, parts[1:]
        else:
            continue
        target = base.joinpath(*parts)
        # ``from .a import b``: b is a name of a.py or the module a/b.py
        candidates = [target.with_suffix(".py")] if parts else []
        candidates += [target / f"{name}.py" for name in re.findall(r"\w+", names)]
        if parts:
            candidates.append(target / "__init__.py")
        files.update(file for file in candidates if file.is_file())
    return tuple(sorted(files))


@lru_cache(maxsize=None)
def source_files(path: Path) -> tuple[Path, ...]:
    r""":math:`D(F)`: a file of the package and all that it imports from the package (step 1).

    Parameters
    ----------
    path : pathlib.Path
        :math:`F`.

    Returns
    -------
    tuple of pathlib.Path
        Sorted.

    Example
    -------
    The loop of the direct light uses the strings, the light and the rays near an OM:

    >>> names = {file.name for file in source_files(PACKAGE_DIR / '_direct_ring_numba.py')}
    >>> {'_near_ring_numba.py', '_ring_light_numba.py', '_ring_strings_numba.py', 'constants.py'} <= names
    True
    """
    found, waiting = {path}, [path]
    while waiting:
        for file in imported_files(waiting.pop()):
            if file not in found:
                found.add(file)
                waiting.append(file)
    return tuple(sorted(found))


@lru_cache(maxsize=None)
def source_digest(path: Path) -> str:
    r"""SHA-256 of the names and the contents of :math:`D(F)` (step 2).

    Parameters
    ----------
    path : pathlib.Path
        :math:`F`.

    Returns
    -------
    str
        64 hexadecimal digits.

    Example
    -------
    >>> len(source_digest(PACKAGE_DIR / 'ring_cells.py'))
    64
    """
    digest = sha256()
    for file in source_files(path):
        content = file.read_bytes()
        digest.update(f"{file.relative_to(PACKAGE_DIR)} {len(content)}\n".encode())
        digest.update(content)
    return digest.hexdigest()


class PackageLocator(_CacheLocator):
    """Place of the compiled code of a function of this package, and the stamp of its sources (step 3).

    Parameters
    ----------
    chosen : numba.core.caching._CacheLocator
        The locator that Numba would use.
    digest : str
        :func:`source_digest` of the file of the function.
    """

    def __init__(self, chosen: _CacheLocator, digest: str) -> None:
        self.chosen = chosen
        self.digest = digest

    def get_cache_path(self) -> str:
        """Directory of the compiled code, as Numba chooses it."""
        return self.chosen.get_cache_path()

    def get_source_stamp(self) -> tuple:
        """Numba's stamp of the file and the digest of all the files."""
        return self.chosen.get_source_stamp(), self.digest

    def get_disambiguator(self) -> str:
        """Numba's mark that tells functions of one name apart."""
        return self.chosen.get_disambiguator()

    @classmethod
    def from_function(cls, py_func, py_file: str) -> PackageLocator | None:
        """The locator of a function of this package, ``None`` for any other function.

        Example
        -------
        >>> PackageLocator.from_function(re.compile, re.__file__) is None
        True
        """
        path = Path(py_file).resolve()
        if PACKAGE_DIR not in path.parents or not path.is_file():
            return None
        for locator in CacheImpl._locator_classes:
            if locator is not cls:
                chosen = locator.from_function(py_func, py_file)
                if chosen is not None:
                    return cls(chosen, source_digest(path))
        return None


if PackageLocator not in CacheImpl._locator_classes:
    CacheImpl._locator_classes = [PackageLocator, *CacheImpl._locator_classes]
