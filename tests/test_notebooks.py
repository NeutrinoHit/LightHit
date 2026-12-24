"""Every notebook in notebooks/ runs from top to bottom without an error.

Opt-in: ``pytest --notebooks`` with ``LIGHTHIT_DATA`` set to the data bundle;
``laser.ipynb`` also needs ``LIGHTHIT_LASER_DATA``, the laser table directory.
"""
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.ipynb"))
#: Longest time of one cell, s.
CELL_TIMEOUT_S = 1200


@pytest.fixture(scope="session")
def full_demo_cache(tmp_path_factory):
    """Build the cache once for both synthetic notebooks."""
    from lighthit.examples import synthetic

    prebuilt = os.environ.get("LIGHTHIT_DEMO_CACHE")
    if prebuilt:
        cache = Path(prebuilt).resolve()
        synthetic.load_demo_kernel(cache, synthetic.baikal_like_detector())
        return cache

    cache = tmp_path_factory.mktemp("full-demo-cache")
    args = ["cache", "--cache", str(cache)]
    synthetic.main(args)
    timestamps = {path: path.stat().st_mtime_ns for path in cache.rglob("*") if path.is_file()}
    assert timestamps
    synthetic.main(args)
    assert {path: path.stat().st_mtime_ns for path in timestamps} == timestamps
    return cache


@pytest.mark.parametrize("path", NOTEBOOKS, ids=[p.stem for p in NOTEBOOKS])
def test_notebook_runs(path, request, monkeypatch, tmp_path):
    if not request.config.getoption("--notebooks"):
        pytest.skip("pass --notebooks to run the notebooks")
    public = path.stem in {"lighthit-standalone", "synthetic_glass_tables", "compact"}
    if not public and not os.environ.get("LIGHTHIT_DATA"):
        pytest.skip("set LIGHTHIT_DATA to the data bundle")
    if path.stem == "laser":
        if not os.environ.get("LIGHTHIT_LASER_DATA"):
            pytest.skip("set LIGHTHIT_LASER_DATA to the laser table directory")
        monkeypatch.setenv("LIGHTHIT_LASER_OUTPUT", str(tmp_path / "laser"))
    if path.stem == "laser_workshop" and not any(
            (path.parent / "laser-work" / name).is_dir() for name in ("laser-450", "laser-532")):
        pytest.skip("run notebooks/laser_workshop.ipynb once: the build of its table takes over an hour")
    nbformat = pytest.importorskip("nbformat")
    nbclient = pytest.importorskip("nbclient")
    # the kernel runs in notebooks/ and must import this checkout
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(
        [str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    if path.stem in {"lighthit-standalone", "synthetic_glass_tables"}:
        cache = request.getfixturevalue("full_demo_cache")
        monkeypatch.setenv("LIGHTHIT_DEMO_CACHE", str(cache))
    if path.stem == "lighthit-standalone":
        from lighthit.examples.synthetic import main

        # Also verify the installed command's read-only transport entry point.
        main(["run", "--cache", str(cache), "--output", str(tmp_path / "cli")])
        assert (tmp_path / "cli" / "laser-response.npz").is_file()
        monkeypatch.setenv("LIGHTHIT_DEMO_OUTPUT", str(tmp_path / "notebook"))
    notebook = nbformat.read(path, as_version=4)
    if any("lighthit_g4" in cell.source for cell in notebook.cells if cell.cell_type == "code"):
        pytest.importorskip("lighthit_g4")
    nbclient.NotebookClient(notebook, timeout=CELL_TIMEOUT_S,
                            resources={"metadata": {"path": str(path.parent)}}).execute()
    if path.stem == "lighthit-standalone":
        assert (tmp_path / "notebook" / "viewer.html").is_file()
    if path.stem == "laser":
        assert (tmp_path / "laser" / "laser-charge.csv").is_file()
