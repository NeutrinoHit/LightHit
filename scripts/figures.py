"""Render the figures of the notebooks into ``docs/figures``.

Every notebook in ``notebooks/`` goes through the steps of one method and draws
them with :mod:`lighthit.figures`. This script runs the notebooks and writes
every figure they show into ``docs/figures/<notebook>/<NN>-<title>.png``, where
``NN`` is the order of the figure in the notebook and ``title`` is the title of
its axes. The figures are the material of the documentation and the dashboard.

Usage::

    LIGHTHIT_DATA=... python scripts/figures.py                  # all notebooks
    LIGHTHIT_DATA=... python scripts/figures.py shower_nodes     # one notebook
"""
from __future__ import annotations

import base64
import re
import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"
OUT = ROOT / "docs" / "figures"
#: Longest time of one cell, s.
CELL_TIMEOUT_S = 1200


def run(path: Path) -> nbformat.NotebookNode:
    """The notebook at ``path`` with its outputs, run in its own folder."""
    notebook = nbformat.read(path, as_version=4)
    NotebookClient(notebook, timeout=CELL_TIMEOUT_S,
                   resources={"metadata": {"path": str(path.parent)}}).execute()
    return notebook


def slug(text: str) -> str:
    """File name made of the words of ``text``."""
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-") or "figure"


def figure_titles(source: str) -> list[str]:
    """Titles that the figure functions of a cell set, in their order (empty if unknown)."""
    return re.findall(r"figures\.(\w+)\(", source)


def write_figures(notebook: nbformat.NotebookNode, folder: Path) -> list[Path]:
    """Write every PNG output of the notebook into ``folder``; return the files."""
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.png"):
        old.unlink()
    written = []
    for cell in notebook.cells:
        if cell.cell_type != "code":
            continue
        names = figure_titles(cell.source)
        pngs = [o["data"]["image/png"] for o in cell.get("outputs", [])
                if "data" in o and "image/png" in o["data"]]
        for k, png in enumerate(pngs):
            name = names[k] if k < len(names) else "figure"
            path = folder / f"{len(written) + 1:02d}-{slug(name)}.png"
            path.write_bytes(base64.b64decode(png))
            written.append(path)
    return written


def main(names: list[str]) -> None:
    paths = [NOTEBOOKS / f"{n}.ipynb" for n in names] or sorted(NOTEBOOKS.glob("*.ipynb"))
    for path in paths:
        written = write_figures(run(path), OUT / path.stem)
        print(f"{path.name}: {len(written)} figures in {OUT.relative_to(ROOT) / path.stem}")


if __name__ == "__main__":
    main(sys.argv[1:])
