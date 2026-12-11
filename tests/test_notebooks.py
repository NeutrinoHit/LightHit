"""Every notebook in notebooks/ runs from top to bottom without an error.

Opt-in: ``pytest --notebooks`` with ``LIGHTHIT_DATA`` set to the data bundle.
"""
import os
from pathlib import Path

import pytest

NOTEBOOKS = sorted((Path(__file__).resolve().parents[1] / "notebooks").glob("*.ipynb"))
#: Longest time of one cell, s.
CELL_TIMEOUT_S = 1200


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_runs(path, request):
    if not request.config.getoption("--notebooks"):
        pytest.skip("pass --notebooks to run the notebooks")
    if not os.environ.get("LIGHTHIT_DATA"):
        pytest.skip("set LIGHTHIT_DATA to the data bundle")
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    notebook = nbformat.read(path, as_version=4)
    nbclient.NotebookClient(notebook, timeout=CELL_TIMEOUT_S,
                            resources={"metadata": {"path": str(path.parent)}}).execute()
