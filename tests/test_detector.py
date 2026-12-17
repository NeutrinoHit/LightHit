"""The single entry ``lighthit.Detector``: bundle lookup, source split, flash and event."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

import lighthit as lh
from lighthit.detector import Detector


def test_open_needs_a_bundle(monkeypatch, tmp_path):
    monkeypatch.delenv("LIGHTHIT_DATA", raising=False)
    with pytest.raises(ValueError, match="LIGHTHIT_DATA"):
        Detector.open()
    with pytest.raises(FileNotFoundError, match="bgvd-model.npz"):
        Detector.open(tmp_path)


def test_unknown_source_is_refused():
    with pytest.raises(TypeError, match="IsotropicFlash"):
        Detector.components([1.0])


def _bundle():
    root = os.environ.get("LIGHTHIT_DATA")
    if not root:
        pytest.skip("set LIGHTHIT_DATA to the prepared route tables")
    return Path(root)


def test_flash_goes_through_the_laser_table():
    laser = os.environ.get("LIGHTHIT_LASER_DATA")
    if not laser:
        pytest.skip("set LIGHTHIT_LASER_DATA to a laser table")
    detector = Detector.open(_bundle(), laser=laser)
    wavelength_nm = json.loads((Path(laser) / "build.json").read_text())["wavelength_nm"]
    centre_m = detector.model.detector.positions_m.mean(axis=0)
    flash = lh.IsotropicFlash.monochromatic(centre_m + [20., 0., 0.], 1e8, wavelength_nm)
    response = detector.response(flash)
    direct = detector.transport().laser_kernel.transport(flash)
    np.testing.assert_allclose(response.charge_pe, direct.charge_pe)


def test_g4_event_is_split_by_primary():
    g4 = pytest.importorskip("lighthit_g4")
    detector = Detector.open(_bundle())
    positions_m = detector.model.detector.positions_m
    centre_m = positions_m.mean(axis=0)
    direction = np.array([0., 0., 1.])
    simulation = g4.Simulation(g4.Config(center_m=tuple(centre_m), seed=1))
    event = simulation.run([g4.Primary(13, 10., tuple(centre_m), tuple(direction)),
                            g4.Primary(11, 1., tuple(centre_m + [5., 0., 0.]), (1., 0., 0.))],
                           seed=1, particles="all")
    components = Detector.components(event)
    assert [part.kind for part in components] == ["shower", "muon"]
    steps = sum(len(part.source.uid) for part in components)
    assert steps == len(lh.G4Shower.from_rows(event.tracks).elements.uid)
