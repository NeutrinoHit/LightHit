"""The cache of the compiled code follows every file it was built from (:mod:`lighthit._jit`)."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("numba")

from lighthit import _jit

CALLEE = "from ._jit import njit\n\n@njit(cache=True)\ndef callee():\n    return {value}\n"
CALLER = ("from ._jit import njit\nfrom .callee import callee\n\n"
          "@njit(cache=True)\ndef caller():\n    return callee()\n")


def test_every_compiled_module_uses_the_package_njit():
    """No module of the package takes njit from Numba itself."""
    direct = [str(file.relative_to(_jit.PACKAGE_DIR)) for file in _jit.PACKAGE_DIR.rglob("*.py")
              if file.name != "_jit.py"
              and re.search(r"^[ \t]*from numba import [^\n]*\bnjit\b|^[^#>\n]*\bnumba\.njit\b",
                            file.read_text(encoding="utf-8"), re.MULTILINE)]
    assert direct == []


def test_a_changed_callee_is_compiled_again(tmp_path):
    """A function whose own file is unchanged takes the new code of a callee in another file."""
    package = tmp_path / "small"
    package.mkdir()
    (package / "__init__.py").write_text("")
    shutil.copy(Path(_jit.__file__), package / "_jit.py")
    (package / "caller.py").write_text(CALLER)
    environment = dict(os.environ, PYTHONPATH=str(tmp_path), NUMBA_CACHE_DIR=str(tmp_path / "cache"),
                       PYTHONDONTWRITEBYTECODE="1")
    # hits: how many of the overloads came from the disk
    program = ("from small.caller import caller\n"
               "print(caller(), sum(caller.stats.cache_hits.values()) if hasattr(caller.stats.cache_hits, 'values')"
               " else caller.stats.cache_hits)")
    answers = []
    for value in (1, 1, 2):
        (package / "callee.py").write_text(CALLEE.format(value=value))
        answers.append(subprocess.run([sys.executable, "-c", program], env=environment, check=True,
                                      capture_output=True, text=True).stdout.split())
    # first run compiles, the second reads the disk, the third sees the new callee
    assert answers == [["1", "0"], ["1", "1"], ["2", "0"]]
