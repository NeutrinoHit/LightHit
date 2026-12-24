"""The single entry ``lighthit.Detector``: bundle lookup, source split, flash and event."""

import json
import os
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import lighthit as lh
from lighthit.detector import MUON_ROUTE_MIN_GEV, Detector


def test_open_needs_a_bundle(monkeypatch, tmp_path):
    monkeypatch.delenv("LIGHTHIT_DATA", raising=False)
    with pytest.raises(ValueError, match="LIGHTHIT_DATA"):
        Detector.open()
    with pytest.raises(FileNotFoundError, match="bgvd-model.npz"):
        Detector.open(tmp_path)


def test_unknown_source_is_refused():
    with pytest.raises(TypeError, match="IsotropicFlash"):
        Detector.components([1.0])


def test_a_flash_is_no_event():
    """Its components and its direct light alone do not exist; the message names the call that works."""
    flash = lh.IsotropicFlash.monochromatic([0., 0., 0.], 1e8, 450.)
    for source in (flash, [flash]):
        with pytest.raises(TypeError, match=r"Detector.response\(flash\)"):
            Detector.components(source)
    with pytest.raises(TypeError, match="a source is an IsotropicFlash"):
        Detector.components(3)


def test_the_clock_of_a_flash_cannot_be_replaced():
    """A clock given with a flash was dropped without a word."""
    from lighthit.event import EventTransport
    flash = lh.IsotropicFlash.monochromatic([0., 0., 0.], 1e8, 450.)
    with pytest.raises(ValueError, match="time_origin_ns is for events"):
        EventTransport(None)(flash, time_origin_ns=np.zeros(1))


def test_an_event_without_light_is_named():
    tracks, particles = scattered_muon()
    tracks["beta"] = 0.5
    for rows in (tracks, tracks[:0]):
        with pytest.raises(ValueError, match="the event has no light"):
            Detector.components(SimpleNamespace(tracks=rows, particles=particles))


def test_the_width_of_the_bins_reaches_every_part():
    """bin_ns goes to the direct light, to the kernel of events and to a subset; the default bins stay 5 ns."""
    from lighthit.examples.synthetic import baikal_like_model
    model = baikal_like_model(strings=2, modules=3)
    tracks, particles = scattered_muon()
    event = SimpleNamespace(tracks=tracks, particles=particles)
    wide = Detector(model).direct(event)
    detector = Detector(model, data="bundle", bin_ns=1.0)
    narrow = detector.direct(event)
    assert wide.bins_pe.shape == (6, 160) and narrow.bins_pe.shape == (6, 800)
    assert narrow.charge_pe.sum() > 0
    np.testing.assert_allclose(narrow.charge_pe, wide.charge_pe, rtol=1e-12)
    np.testing.assert_allclose(narrow.bins_pe.reshape(6, 160, 5).sum(axis=2), wide.bins_pe,
                               atol=1e-9 * wide.charge_pe.max())
    for narrowed in (detector, detector.subset([0, 2])):
        np.testing.assert_array_equal(narrowed.transport().kernel.config.relative_time_edges_ns, detector.edges_ns)


def test_a_subset_is_a_list_or_a_mask():
    from lighthit.examples.synthetic import baikal_like_model
    detector = Detector(baikal_like_model(strings=2, modules=3))
    assert detector.subset([4, 0]).n_oms == 2
    assert detector.subset(np.arange(6) > 1).n_oms == 4
    for wrong in ([], [0.5], [True, False], np.zeros(6, bool)):
        with pytest.raises(ValueError, match="a mask over all 6 OMs"):
            detector.subset(wrong)


def test_bins_too_narrow_for_the_direct_light_name_the_smallest_width():
    from lighthit.examples.synthetic import baikal_like_model
    tracks, particles = scattered_muon()
    detector = Detector(baikal_like_model(strings=2, modules=3), bin_ns=0.5)
    with pytest.raises(ValueError, match=r"bins of 0\.\d+ ns or wider: bin_ns of Detector.open"):
        detector.direct(SimpleNamespace(tracks=tracks, particles=particles))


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


def test_charge_of_a_flash_needs_no_laser_table():
    """An isotropic law through 64 source harmonics gives the charge of the isotropic flash."""
    detector = Detector.open(_bundle())
    positions_m = detector.model.detector.positions_m
    source_m = positions_m[0] + [12., 0., 5.]
    near = np.argsort(np.linalg.norm(positions_m - source_m, axis=1))[:2]
    two = detector.subset(near)
    ball = lh.IsotropicFlash.monochromatic(source_m, 1e8, 450.)
    law = lh.DirectedFlash(source_m, 1e8, 450., axis=[1., 0., 0.], emission=lh.HenyeyGreenstein(0.))
    # order 1 comes from its integral in one case and from the harmonics of the table in the other
    np.testing.assert_allclose(two.flash_charge(law), two.flash_charge(ball), rtol=3e-3)


def test_g4_event_is_split_by_primary():
    g4 = pytest.importorskip("lighthit_g4")
    detector = Detector.open(_bundle())
    positions_m = detector.model.detector.positions_m
    centre_m = positions_m.mean(axis=0)
    direction = np.array([0., 0., 1.])
    simulation = g4.Simulation(g4.Config(center_m=tuple(centre_m), seed=1))
    event = simulation.run([g4.Primary(13, 100., tuple(centre_m), tuple(direction)),
                            g4.Primary(11, 1., tuple(centre_m + [5., 0., 0.]), (1., 0., 0.))],
                           seed=1, particles="all")
    components = Detector.components(event)
    assert [part.kind for part in components] == ["shower", "muon"]
    steps = sum(len(part.source.uid) for part in components)
    assert steps == len(lh.G4Shower.from_rows(event.tracks).elements.uid)


def scattered_muon(steps=60, seed=5):
    """Track and particle rows of a muon along z with a delta electron; the chords are shorter than the paths."""
    rng = np.random.default_rng(seed)
    tracks = np.zeros(2 * (steps + 1), dtype=[(name, float) for name in
                                              ("uid", "x_m", "y_m", "z_m", "t_ns", "beta", "step_length_m")])
    for uid, start_m, beta, chord_m in ((1, (0., 0., -30.), 0.9999, 1.), (2, (0., 0., -5.), 0.95, 2e-3)):
        rows = tracks[(uid - 1) * (steps + 1):uid * (steps + 1)]
        turns = np.cumsum(rng.normal(scale=.02 * uid, size=(steps, 2)), axis=0)
        chords = chord_m * np.column_stack((turns, np.ones(steps)))
        points_m = np.array(start_m) + np.vstack((np.zeros(3), np.cumsum(chords, axis=0)))
        path_m = np.linalg.norm(chords, axis=1) * rng.uniform(1.0001, 1.1, steps)
        rows["uid"], rows["beta"] = uid, beta
        rows["x_m"], rows["y_m"], rows["z_m"] = points_m.T
        rows["step_length_m"] = np.r_[0., path_m]
        rows["t_ns"] = np.cumsum(rows["step_length_m"]) / (beta * .299792458)
    particles = np.zeros(2, dtype=[(name, float) for name in ("mass_GeV", "e_kin_GeV", "x_m", "y_m", "z_m", "t_ns")]
                         + [(name, int) for name in ("uid", "parent_uid", "pdgid")] + [("creator", "U8")])
    particles["uid"], particles["parent_uid"], particles["pdgid"] = (1, 2), (0, 1), (13, 11)
    particles["mass_GeV"], particles["e_kin_GeV"] = (.1057, .000511), (100., .002)
    return tracks, particles


def test_order0_of_a_muon_is_that_of_the_streamed_receiver():
    """A muon component keeps the spread of directions inside its steps, as the light sink does."""
    pytest.importorskip("numba")
    from types import SimpleNamespace

    from lighthit.direct_ring import RingConfig, direct_ring
    from lighthit.streamed import StreamPlan, stream_elements, streamed_showers
    from test_streamed import kernel

    tracks, particles = scattered_muon()
    (muon,) = Detector.components(SimpleNamespace(tracks=tracks, particles=particles))
    assert muon.kind == "muon"
    optics = kernel()
    steps = lh.G4Shower.from_rows(tracks).elements
    plan = StreamPlan.of(optics, steps.start_m[0], times_ns=steps.start_ns.min(), axis=(0., 0., 1.))
    (streamed,) = streamed_showers(plan, stream_elements(plan, steps))
    origins_ns = streamed.time_origin_ns
    single_steps = RingConfig(cells=None)  # the stream takes the steps one by one
    charge_pe, bins_pe = direct_ring(optics, muon.source, origins_ns, plan.relative_edges_ns, config=single_steps)[:2]
    expected_pe, expected_bins_pe = streamed.direct(origins_ns)
    np.testing.assert_allclose(charge_pe, expected_pe, rtol=1e-12, atol=0)
    np.testing.assert_allclose(bins_pe, expected_bins_pe, rtol=1e-11, atol=1e-14 * bins_pe.max())
    # without the spread the answer is another one: the test sees the field
    sharp_pe = direct_ring(optics, replace(muon.source, direction_kappa=None), origins_ns, plan.relative_edges_ns,
                           config=single_steps)[0]
    assert np.abs(sharp_pe - expected_pe).sum() > 1e-3 * expected_pe.sum()


def test_a_primary_too_slow_to_radiate_leaves_the_muon_alone():
    """A muon and a proton of beta 0.5 from one vertex: no light outside the muon, no shower component."""
    g4 = pytest.importorskip("lighthit_g4")
    particles = np.zeros(2, g4.simulation.PARTICLE_DTYPE)
    particles["uid"], particles["pdgid"], particles["e_kin_GeV"] = [1, 2], [13, 2212], [100., .1]
    tracks = np.zeros(4, g4.simulation.TRACK_DTYPE)
    tracks["uid"], tracks["beta"] = [1, 1, 2, 2], [1.0, 1.0, 0.5, 0.5]
    tracks["z_m"] = tracks["step_length_m"] = [0.0, 1.0, 0.0, 1.0]
    muon, = Detector.components(SimpleNamespace(tracks=tracks, particles=particles))
    assert (muon.kind, muon.primary_uid) == ("muon", 1)


def tau_event(products, *, beta=None, energy_GeV=100.):
    """Tracks and particles of a tau (uid 1) of 3 m that decays to ``products`` {uid: pdgid} at (0, 0, 3) m.

    ``beta`` {uid: velocity} replaces the velocity 1 of a particle; ``energy_GeV`` is the
    kinetic energy of every particle in the table.
    """
    g4 = pytest.importorskip("lighthit_g4")
    decay_ns = 3.0 / 0.299792458
    particles = np.zeros(1 + len(products), g4.simulation.PARTICLE_DTYPE)
    particles["uid"] = [1, *products]
    particles["parent_uid"] = [0] + [1] * len(products)
    particles["pdgid"] = [15, *products.values()]
    particles["creator"] = [b"primary"] + [b"Decay"] * len(products)
    particles["z_m"][1:], particles["t_ns"][1:] = 3.0, decay_ns
    particles["e_kin_GeV"] = energy_GeV
    # two points a particle: its start and 3 m further at the speed of light
    uid = particles["uid"]
    tracks = np.zeros(2 * len(uid), g4.simulation.TRACK_DTYPE)
    tracks["uid"] = np.repeat(uid, 2)
    born_m = np.where(tracks["uid"] == 1, 0.0, 3.0)
    further_m = np.tile([0.0, 3.0], len(uid))
    tracks["z_m"], tracks["t_ns"] = born_m + further_m, (born_m + further_m) / 0.299792458
    tracks["beta"] = np.repeat([(beta or {}).get(number, 1.0) for number in uid.tolist()], 2)
    tracks["step_length_m"] = further_m
    return SimpleNamespace(tracks=tracks, particles=particles)


def test_the_muon_of_a_tau_decay_is_a_muon_component():
    """tau (1) -> mu (2) + pi (3): the muon alone leaves the shower; it starts at the decay point and time."""
    shower, muon = Detector.components(tau_event({2: 13, 3: -211}))
    assert (shower.kind, muon.kind, muon.primary_uid) == ("shower", "muon", 2)
    assert sorted(set(shower.source.uid.tolist())) == [1, 3]
    assert set(muon.source.uid.tolist()) == {2}
    np.testing.assert_allclose(muon.source.start_m[0], [0.0, 0.0, 3.0], atol=1e-12)
    assert muon.source.start_ns[0] == pytest.approx(3.0 / 0.299792458, rel=1e-12)


def test_a_tau_decay_without_a_radiating_muon_is_one_shower():
    """tau -> pi, and a muon below the Cherenkov threshold."""
    for event in (tau_event({2: -211}), tau_event({2: 13, 3: -211}, beta={2: 0.5})):
        assert [part.kind for part in Detector.components(event)] == ["shower"]


def test_a_tau_too_slow_to_radiate_leaves_the_muon_alone():
    """No light outside the muon component: no shower component."""
    muon, = Detector.components(tau_event({2: 13}, beta={1: 0.5}))
    assert (muon.kind, muon.primary_uid) == ("muon", 2)


def test_a_slow_muon_stays_with_the_shower():
    """The limit is the kinetic energy at birth, for a primary muon and for the muon of a tau decay."""
    for energy_GeV, kinds in ((MUON_ROUTE_MIN_GEV, ["shower", "muon"]), (0.99 * MUON_ROUTE_MIN_GEV, ["shower"])):
        event = tau_event({2: 13}, energy_GeV=energy_GeV)
        assert [part.kind for part in Detector.components(event)] == kinds
        event.particles["parent_uid"] = 0
        assert [part.kind for part in Detector.components(event)] == kinds


def test_every_light_element_of_a_tau_event_is_in_one_component():
    event = tau_event({2: 13, 3: -211, 4: 11})
    light = lh.G4Shower.from_rows(event.tracks).elements
    parts = [part.source for part in Detector.components(event)]
    for name in ("coefficient0", "coefficient2", "start_ns"):
        np.testing.assert_array_equal(np.sort(np.concatenate([getattr(part, name) for part in parts])),
                                      np.sort(getattr(light, name)))


def geant4_rows():
    """Rows of a muon (1) with an electron (2) and its photon's electron (4), and of a pion (3) with an electron (5)."""
    rng = np.random.default_rng(8)
    names = ("uid", "x_m", "y_m", "z_m", "t_ns", "beta", "step_length_m")
    tracks = []
    for uid, count in ((1, 40), (4, 12), (2, 15), (5, 9), (3, 20), (1, 5)):
        rows = np.zeros(count, dtype=[(name, float) for name in names])
        rows["uid"], rows["beta"] = uid, np.linspace(0.999, 0.9, count)
        steps = rng.normal(0.0, 1e-3, (count, 3)) + [0.0, 0.0, 5e-3]
        for name, column in zip(("x_m", "y_m", "z_m"), np.cumsum(steps, axis=0).T):
            rows[name] = column
        rows["t_ns"] = np.cumsum(np.full(count, 0.02))
        rows["step_length_m"] = 1.02 * np.linalg.norm(steps, axis=1)
        tracks.append(rows)
    particles = np.zeros(6, dtype=[("uid", int), ("parent_uid", int), ("pdgid", int), ("e_kin_GeV", float),
                                   ("mass_GeV", float), ("x_m", float), ("y_m", float), ("z_m", float),
                                   ("t_ns", float), ("creator", "U8")])
    # 6 is the photon between 1 and 4; the table is not sorted by uid
    particles["uid"], particles["parent_uid"] = [3, 1, 6, 5, 4, 2], [0, 0, 1, 3, 6, 1]
    particles["pdgid"], particles["e_kin_GeV"] = [211, 13, 22, 11, 11, 11], [50.0, 500.0, 2.0, 1.0, 1.0, 1.0]
    return np.concatenate(tracks), particles


def test_components_of_an_event_are_those_of_the_rows_of_each_family():
    from lighthit.detector import _g4_components

    tracks, particles = geant4_rows()
    shower, muon = _g4_components(tracks, particles)
    assert (shower.kind, muon.kind, muon.primary_uid) == ("shower", "muon", 1)
    for component, uids in ((shower, (3, 5)), (muon, (1, 2, 4))):
        expected = lh.G4Shower.from_rows(tracks[np.isin(tracks["uid"], uids)]).elements
        assert component.source.cone_model == "spectral"
        for name in ("start_m", "direction", "length_m", "coefficient0", "coefficient2", "beta", "start_ns", "end_ns",
                     "uid", "direction_kappa"):
            np.testing.assert_allclose(getattr(component.source, name), getattr(expected, name), rtol=1e-15, atol=1e-18)
    # the family of a step: the muon itself or the daughter of the muon that it descends from
    family = {1: 1, 2: 2, 4: 6}
    assert muon.ancestry["element_family"].tolist() == [family[uid] for uid in muon.source.uid]
    with pytest.raises(ValueError, match="missing from the particle table"):
        _g4_components(tracks, particles[particles["uid"] != 5])
