"""Packets of a muon event: every step once, the kinds of the families, the soft and late cells."""
from dataclasses import replace

import numpy as np
import pytest

from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.muon.muon_packets import (PacketConfig, SourcePacket, example_muon_event, family_delays,
                                        family_kind, muon_axis, partition_muon, support_sphere)
from lighthit.sources import SpectralLightElements


def random_event(seed=3, families=40, steps=600):
    """A muon along +z with random families: electrons, photons, hadrons, nuclear and unknown roots."""
    rng = np.random.default_rng(seed)
    c = C_VACUUM_M_PER_NS
    muon_z = np.linspace(0., 99., 100)
    root_z = rng.uniform(0., 100., families)
    root_uid = np.arange(10, 10 + families)
    pdg = rng.choice([11, -11, 22, 2112, 211, 13], families)
    energy = 10 ** rng.uniform(-3., 1., families)
    creator = rng.choice(["muIoni", "muPairProd", "photonNuclear", "Decay"], families)
    family = np.r_[np.ones(100, int), rng.choice(np.r_[root_uid, -1, 999], steps)]
    origin = np.array([[0., 0., z] for z in root_z])
    where = {uid: i for i, uid in enumerate(root_uid)}
    start = np.zeros((len(family), 3)); start[:100, 2] = muon_z
    start_ns = np.r_[muon_z / c, np.zeros(steps)]
    for k in range(100, len(family)):
        i = where.get(family[k])
        base = origin[i] if i is not None else np.array([0., 0., rng.uniform(0., 100.)])
        start[k] = base + rng.normal(scale=.3, size=3)
        start_ns[k] = base[2] / c + rng.choice([0.5, 1.0, 40.0, 300.0])
    direction = rng.normal(size=(len(family), 3)); direction[:100] = [0., 0., 1.]
    length = np.r_[np.ones(100), rng.uniform(.01, .2, steps)]
    beta = np.r_[np.ones(100), rng.uniform(.7, 1., steps)]
    c0 = 400. * length
    elements = SpectralLightElements(start, direction, length, c0, -c0 / beta ** 2, beta, start_ns,
                                     start_ns + length / c, np.arange(len(family)),
                                     np.where(family == 1, 1, 7), cone_model="spectral")
    ancestry = dict(uid=root_uid, family_uid=root_uid, pdgid=pdg, energy_GeV=energy, start_m=origin,
                    start_ns=root_z / c, creator=creator, element_family=family)
    return elements, ancestry


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_step_is_in_exactly_one_packet(seed):
    elements, ancestry = random_event(seed)
    packets = partition_muon(elements, ancestry, primary_uid=1)
    every = np.concatenate([p.indices for p in packets])
    np.testing.assert_array_equal(np.sort(every), np.arange(len(elements)))
    assert packets[0].kind == "primary" and np.all(elements.uid[packets[0].indices] == 1)
    assert {p.kind for p in packets} <= {"primary", "shower", "general", "late", "soft", "unknown"}
    unknown = np.concatenate([p.indices for p in packets if p.kind == "unknown"])
    np.testing.assert_array_equal(np.sort(unknown), np.flatnonzero(np.isin(ancestry["element_family"], [-1, 999])))


def test_a_pure_shower_family_is_one_quasi_shower():
    elements, ancestry = example_muon_event()
    prompt = np.array([5, 6, 7])
    family = ancestry["element_family"].copy()
    family[8] = 4                    # the late step of the shower goes to another family
    packets = partition_muon(elements, dict(ancestry, element_family=family), primary_uid=1)
    shower = [p for p in packets if p.kind == "shower"]
    assert len(shower) == 1 and shower[0].family_uid == 2 and shower[0].root_energy_GeV == 5.0
    np.testing.assert_array_equal(shower[0].indices, prompt)
    assert not any(p.kind == "late" and p.family_uid == 2 for p in packets)


def test_kinds_follow_the_root():
    elements, ancestry = example_muon_event()
    cases = {(11, 5.0, "muIoni"): "shower", (22, 5.0, "muBrems"): "shower", (11, 0.05, "muIoni"): "soft",
             (11, 5.0, "photonNuclear"): "general", (211, 5.0, "photonNuclear"): "general"}
    for (pdg, energy, creator), kind in cases.items():
        changed = dict(ancestry, pdgid=np.array([pdg, 11, 11]), energy_GeV=np.array([energy, .05, .05]),
                       creator=np.array([creator, "muIoni", "muIoni"]))
        packets = partition_muon(elements, changed, primary_uid=1)
        of_family = [p for p in packets if p.kind != "late" and p.family_uid == 2]
        if kind == "soft":
            assert not of_family and any(5 in p.indices for p in packets if p.kind == "soft")
        else:
            assert [p.kind for p in of_family] == [kind]


def test_late_steps_are_cut_by_their_delay_after_the_light_cone_of_the_root():
    elements, ancestry = example_muon_event()
    packets = partition_muon(elements, ancestry, primary_uid=1)
    late = [p for p in packets if p.kind == "late"]
    assert [p.indices.tolist() for p in late] == [[8]] and late[0].family_uid == 2
    delay = family_delays(elements.midpoints_m[[8]], .5 * (elements.start_ns + elements.end_ns)[[8]],
                          root_start_m=ancestry["start_m"][0], root_start_ns=ancestry["start_ns"][0])
    # step 8: start (0.2, 0, 6) m at 6/c + 100 ns along +x, 5 cm at beta 0.95; root at (0, 0, 1) m, 1/c ns
    c = C_VACUUM_M_PER_NS
    midpoint_ns = 6.0 / c + 100.0 + 0.025 / (0.95 * c)
    expected = midpoint_ns - 1.0 / c - np.hypot(0.225, 5.0) / c
    np.testing.assert_allclose(delay[0], expected, rtol=1e-15)
    # a cell of 200 ns, delays up to 200 ns are prompt for the threshold of 150 ns
    relaxed = partition_muon(elements, ancestry, primary_uid=1,
                             config=PacketConfig(prompt_delay_ns=150.0, late_cell_ns=200.0))
    assert not any(p.kind == "late" for p in relaxed)
    assert [p.indices.tolist() for p in relaxed if p.kind == "shower"] == [[5, 6, 7, 8]]


def test_soft_steps_are_grouped_in_cells_of_position_and_time_after_the_front():
    elements, ancestry = random_event(4)
    config = PacketConfig(soft_cell_m=7.0, late_cell_ns=20.0)
    packets = partition_muon(elements, ancestry, primary_uid=1, config=config)
    muon = muon_axis(elements, 1)
    z = muon.z_m(elements.midpoints_m)
    after_front = .5 * (elements.start_ns + elements.end_ns) - (muon.start_ns + z / C_VACUUM_M_PER_NS)
    soft = [p for p in packets if p.kind == "soft"]
    assert len(soft) > 2
    cells = [set(zip(np.floor(z[p.indices] / 7.0), np.floor(after_front[p.indices] / 20.0))) for p in soft]
    assert all(len(cell) == 1 for cell in cells)
    assert len(set.union(*cells)) == len(soft)


def test_soft_families_born_late_have_packets_of_their_own():
    elements, ancestry = random_event(4)
    config = PacketConfig()
    soft_root = [family_kind(pdgid=int(p), energy_GeV=e, creator=str(c), config=config) == "soft"
                 for p, e, c in zip(ancestry["pdgid"], ancestry["energy_GeV"], ancestry["creator"])]
    row = np.flatnonzero(np.array(soft_root) & np.isin(ancestry["uid"], ancestry["element_family"]))[0]
    uid = ancestry["uid"][row]
    before = partition_muon(elements, ancestry, primary_uid=1)
    assert not any(p.born_late for p in before)
    # the root starts 15 ns after the front, in the delay cell of 0-20 ns that prompt families share
    late_ns = ancestry["start_ns"].copy()
    late_ns[row] += 15.0
    of_family = ancestry["element_family"] == uid
    moved = replace(elements, start_ns=elements.start_ns + 15.0 * of_family, end_ns=elements.end_ns + 15.0 * of_family)
    packets = partition_muon(moved, dict(ancestry, start_ns=late_ns), primary_uid=1)
    marked = np.concatenate([p.indices for p in packets if p.born_late])
    np.testing.assert_array_equal(np.sort(marked), np.flatnonzero(of_family))
    every = np.concatenate([p.indices for p in packets])
    np.testing.assert_array_equal(np.sort(every), np.arange(len(elements)))


def test_partition_checks_its_input():
    elements, ancestry = example_muon_event()
    with pytest.raises(ValueError, match="align"):
        partition_muon(elements, dict(ancestry, element_family=ancestry["element_family"][:-1]), primary_uid=1)
    with pytest.raises(ValueError, match="primary"):
        partition_muon(elements, ancestry, primary_uid=9)
    with pytest.raises(ValueError):
        PacketConfig(soft_cell_m=0.0)


def test_the_support_sphere_holds_every_point_of_every_chord():
    elements, _ = random_event(5)
    part = SourcePacket("soft", np.arange(100, 300)).source(elements)
    sphere = support_sphere(part)
    s = np.linspace(0., 1., 11)
    points = part.start_m[:, None, :] + (s[None, :, None] * part.length_m[:, None, None]) * part.direction[:, None, :]
    assert np.all(np.linalg.norm(points - sphere.centre_m, axis=2) <= sphere.radius_m * (1 + 1e-12))
    far = sphere.centre_m + np.array([[0., 0., sphere.radius_m + 5.0]])
    np.testing.assert_allclose(sphere.distance_m(far), [5.0])


def test_the_axis_is_the_light_weighted_mean_direction_of_the_muon():
    # c_0 = 1 and 3 along +x and +y: a = (1, 3, 0)/sqrt(10); origin and clock of the first muon step
    direction = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    c0 = np.array([1., 3., 100.])
    elements = SpectralLightElements(np.array([[1., 2., 3.], [2., 2., 3.], [0., 0., 0.]]), direction,
                                     np.ones(3), c0, -c0, np.ones(3), np.array([4., 5., 0.]),
                                     np.array([5., 6., 1.]), np.arange(3), np.array([7, 7, 8]),
                                     cone_model="spectral")
    muon = muon_axis(elements, 7)
    np.testing.assert_allclose(muon.axis, np.array([1., 3., 0.]) / np.sqrt(10.), rtol=1e-15)
    assert muon.origin_m.tolist() == [1., 2., 3.] and muon.start_ns == 4.
    assert muon.primary.tolist() == [True, True, False]
    with pytest.raises(ValueError):
        muon_axis(elements, 9)


@pytest.mark.parametrize("pdgid, energy_GeV, creator, kind", [
    (11, 0.1, "muIoni", "shower"),            # the threshold belongs to the showers
    (11, np.nextafter(0.1, 0.), "muIoni", "soft"),
    (-11, 1.0, "muPairProd", "shower"),
    (22, 1.0, "muBrems", "shower"),
    (22, 1.0, "nCapture", "shower"),          # not a nuclear process by name
    (22, 1.0, "photonNuclear", "general"),
    (11, 0.01, "NUCLEARCapture", "general"),  # the name is compared without case
    (2112, 5.0, "", "general"),
    (13, 5.0, "Decay", "general"),
])
def test_the_kind_of_a_family_follows_its_root(pdgid, energy_GeV, creator, kind):
    assert family_kind(pdgid=pdgid, energy_GeV=energy_GeV, creator=creator, config=PacketConfig()) == kind
