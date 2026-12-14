"""The research scripts find the muon tables where the data bundle keeps them."""
import importlib
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not os.environ.get("LIGHTHIT_DATA"), reason="needs the data bundle in LIGHTHIT_DATA")
@pytest.mark.parametrize("name", ["Q1_ATLAS", "GE2_ATLAS", "Q1_BETA", "GE2_BETA", "PREVIEW_ATLAS"])
def test_muon_tables_of_the_scripts_exist_in_the_bundle(name, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/shower_basis"))
    paths = importlib.import_module("paths")
    assert getattr(paths, name).path().exists()
