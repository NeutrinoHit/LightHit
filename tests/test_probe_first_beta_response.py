"""The probe of the beta response of order 1 builds its kernel as the table builder does."""
import importlib
import runpy
import sys
from pathlib import Path

import numba
import pytest

ROOT = Path(__file__).resolve().parents[1]


class KernelBuilt(Exception):
    """Stops the probe once its kernel is asked for."""


def test_probe_passes_the_model_and_the_first_entry_tables(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "tools/tables"))
    monkeypatch.syspath_prepend(str(ROOT / "scripts/shower_basis"))
    monkeypatch.setenv("LIGHTHIT_DATA", str(tmp_path / "data"))
    builder = importlib.import_module("build_track_first_atlas")
    received = []

    def optical_kernel(model_path, first_entry_tables):
        received.append((Path(model_path), Path(first_entry_tables)))
        raise KernelBuilt

    monkeypatch.setattr(builder, "optical_kernel", optical_kernel)
    script = ROOT / "scripts/shower_basis/probe_first_beta_response.py"
    monkeypatch.setattr(sys, "argv", [str(script), "--rho", "30", "--output", str(tmp_path / "out")])
    threads = numba.get_num_threads()
    try:
        numba.set_num_threads(1)
        with pytest.raises(KernelBuilt):
            runpy.run_path(str(script), run_name="__main__")
    finally:
        numba.set_num_threads(threads)
    assert received == [(tmp_path / "data/model/bgvd-model.npz", tmp_path / "data/tables/first-entry")]
