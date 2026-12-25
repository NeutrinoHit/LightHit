"""The Python blocks of the chapters in docs/use run in order, as a reader runs them.

Pass --book to run these tests. They need lighthit-g4 and, after the chapter
on tables, LIGHTHIT_DATA with the tables of lighthit.baikal_model and
LIGHTHIT_LASER_DATA with its table at 450 nm.
"""
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
CHAPTERS = sorted((ROOT / "docs/use").glob("[0-9]*.md"))
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)


def blocks(chapter):
    return PYTHON_BLOCK.findall(chapter.read_text(encoding="utf-8"))


@pytest.mark.parametrize("chapter", [c for c in CHAPTERS if blocks(c)], ids=lambda c: c.stem)
def test_chapter_runs_from_top_to_bottom(chapter, tmp_path, pytestconfig):
    if not pytestconfig.getoption("--book"):
        pytest.skip("--book runs the chapters")
    code = "\n".join(blocks(chapter))
    for name, variable in {"baikal-2021": "LIGHTHIT_DATA", "laser-450": "LIGHTHIT_LASER_DATA"}.items():
        if variable in os.environ:
            (tmp_path / name).symlink_to(Path(os.environ[variable]).resolve())
    environment = dict(os.environ, MPLBACKEND="Agg", BROWSER="true",
                       PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    result = subprocess.run([sys.executable, "-c", code], cwd=tmp_path, env=environment,
                            capture_output=True, text=True)
    print(result.stdout)
    assert result.returncode == 0, result.stderr[-3000:]
