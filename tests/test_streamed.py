"""Streamed showers (lighthit.streamed): the light of steps that are not kept."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")
from lighthit.direct_ring import RingConfig, direct_ring  # noqa: E402
from lighthit.emission_cells import CellFrame, EmissionCells, cell_sums, merge, merge_sums  # noqa: E402
from lighthit.event import common_time_origins  # noqa: E402
from lighthit.streamed import StreamPlan, stream_elements, streamed_clock, streamed_showers  # noqa: E402

from test_direct_ring import kernel_with  # noqa: E402


def kernel():
    rng = np.random.default_rng(8)
    strings = rng.uniform(-50, 50, size=(5, 2))
    positions = np.array([[x, y, z] for x, y in strings for z in np.arange(-90., 91., 15.)])
    ids = {"string_id": np.repeat(np.arange(len(strings)), len(positions) // len(strings))}
    return kernel_with(positions, np.tile([0., 0., -1.], (len(positions), 1)), ids)


def shower(seed=2, at=(3., -2., 5.), time=4.0):
    source = lh.SyntheticShower.gaussian(lh.SourcePose(at, [0.3, 0.2, 0.93], time),
                                         charged_track_length_m=30., elements=400, seed=seed)
    return replace(source.elements, cone_model="spectral")


def test_cells_from_sums_equal_the_step_cells_when_every_fine_cell_is_kept():
    steps = shower()
    cells = EmissionCells(min_fraction=1e-9)          # every finest cell holds enough light
    a, info_a = merge(steps, cells)
    b, info_b = merge_sums(cell_sums(steps, CellFrame.of(steps)), cells)
    assert info_a["per_level"][0] == info_a["cells"] == info_b["cells"]
    order_a = np.lexsort(np.c_[a.start_ns, a.coefficient0].T)
    order_b = np.lexsort(np.c_[b.start_ns, b.coefficient0].T)
    # the direction spread comes from the full second-moment tensor here: rounding of
    # nearly equal directions moves the stencil by ~1e-8 rad
    for name, atol in (("start_m", 1e-7), ("direction", 1e-7), ("length_m", 1e-12),
                       ("coefficient0", 1e-9), ("coefficient2", 1e-9), ("beta", 1e-12),
                       ("start_ns", 1e-9), ("end_ns", 1e-9)):
        np.testing.assert_allclose(getattr(b, name)[order_b], getattr(a, name)[order_a],
                                   rtol=1e-9, atol=atol, err_msg=name)


def test_cell_cascade_keeps_light_spectrum_and_direction():
    steps = shower()
    frame = CellFrame(tuple(steps.start_m[0]), (0.3, 0.2, 0.93), float(steps.start_ns.min()))
    merged, info = merge_sums(cell_sums(steps, frame), EmissionCells())
    assert info["cells"] < len(steps.length_m)
    assert merged.coefficient0.sum() == pytest.approx(steps.coefficient0.sum(), rel=1e-12)
    assert merged.coefficient2.sum() == pytest.approx(steps.coefficient2.sum(), rel=1e-12)
    mean = lambda e: np.sum(e.coefficient0[:, None] * e.direction, axis=0) / e.coefficient0.sum()
    np.testing.assert_allclose(mean(merged), mean(steps), atol=2e-3)


def test_sink_on_stored_steps_gives_the_ring_on_its_own_clock():
    k = kernel()
    steps = shower()
    plan = StreamPlan.of(k, steps.start_m[0], times_ns=steps.start_ns.min(), axis=(0.3, 0.2, 0.93))
    result = stream_elements(plan, steps)
    streamed, = streamed_showers(plan, result)
    earliest = result["earliest_ns"][0]
    origin = streamed.time_origin_ns
    width = plan.arrays["bin_w"]
    assert np.all(origin <= earliest + 1e-9) and np.all(origin > earliest - width - 1e-9)
    charge, bins = direct_ring(k, steps, origin, plan.relative_edges_ns, config=RingConfig())[:2]
    got_charge, got_bins = streamed.direct(origin)
    np.testing.assert_allclose(got_charge, charge, rtol=1e-12, atol=0)
    np.testing.assert_allclose(got_bins, bins, rtol=1e-11, atol=1e-14 * bins.max())
    # an earlier clock by whole bins reads the same light, shifted
    earlier = origin - 2 * width
    np.testing.assert_allclose(streamed.direct(earlier)[1][:, 2:], got_bins[:, :-2], atol=1e-15)
    with pytest.raises(ValueError):
        streamed.direct(origin - 0.5 * width)
    # the reading kernel must have the plan's time bins
    edges = plan.relative_edges_ns
    np.testing.assert_array_equal(streamed.direct(origin, edges)[1], got_bins)
    for other in (edges + width, edges[:-1], edges[0] + 0.5 * (edges - edges[0])):
        with pytest.raises(ValueError, match="other time bins"):
            streamed.direct(origin, other)
    part = streamed.restricted([1, 3])
    np.testing.assert_array_equal(part.direct(origin[[1, 3]])[1], got_bins[[1, 3]])
    assert len(streamed) == len(streamed.elements.length_m)


def test_components_share_one_clock_and_stored_sources_move_it_by_whole_bins():
    k = kernel()
    first, second = shower(seed=2), shower(seed=5, at=(-6., 4., -10.), time=1.0)
    steps = lh.SpectralLightElements(
        *(np.concatenate([getattr(first, n), getattr(second, n)]) for n in
          ("start_m", "direction", "length_m", "coefficient0", "coefficient2", "beta",
           "start_ns", "end_ns", "row_index", "uid")), cone_model="spectral")
    component = np.r_[np.zeros(len(first.length_m), int), np.ones(len(second.length_m), int)]
    plan = StreamPlan.of(k, [first.start_m[0], second.start_m[0]], times_ns=[4.0, 1.0],
                         components=2, early_margin_ns=40.0)
    result = stream_elements(plan, steps, component)
    a, b = streamed_showers(plan, result)
    np.testing.assert_array_equal(a.time_origin_ns, b.time_origin_ns)
    assert a.original_coefficient == pytest.approx(first.coefficient0.sum())
    # with the clock of the event, each component alone gives its own ring light
    for streamed, part in ((a, first), (b, second)):
        charge = direct_ring(k, part, streamed.time_origin_ns, plan.relative_edges_ns)[0]
        np.testing.assert_allclose(streamed.direct(streamed.time_origin_ns)[0], charge, rtol=1e-12)
    # a stored source 20 ns earlier moves the clock by whole bins
    early = replace(second, start_ns=second.start_ns - 20.0, end_ns=second.end_ns - 20.0)
    clock = common_time_origins(k, [a, b, early])
    shift = (a.time_origin_ns - clock) / plan.arrays["bin_w"]
    np.testing.assert_allclose(shift, np.round(shift), atol=1e-9)
    assert shift.max() >= 4
    reference = common_time_origins(k, [early])
    assert np.all(clock <= reference + 1e-9)
    a.shifts(clock)


def test_released_cells_leave_the_result_and_not_the_sources():
    plan = StreamPlan.of(kernel(), [0., 0., 0.], components=2)
    steps = shower(seed=2)
    result = stream_elements(plan, steps, np.arange(len(steps.length_m)) % 2)
    kept = streamed_showers(plan, result)
    released = streamed_showers(plan, result, release_cells=True)
    assert result["cell_key"] == result["cell_sums"] == [None, None]
    for one, other in zip(kept, released):
        for name in ("start_m", "direction", "coefficient0", "coefficient2", "start_ns", "uid"):
            np.testing.assert_array_equal(getattr(one.elements, name), getattr(other.elements, name))
        assert one.info == other.info


def test_plan_and_streamed_checks():
    k = kernel()
    plan = StreamPlan.of(k, [0., 0., 0.])
    assert plan.margin_bins >= 1 and plan.arrays["n_bins"] == len(plan.relative_edges_ns) - 1 + plan.margin_bins
    with pytest.raises(ValueError):
        StreamPlan.of(k, [0., 0., 0.], components=0)
    with pytest.raises(ValueError):
        stream_elements(plan, shower(), np.ones(400, int))
    uneven = kernel_with([[0., 0., 0.]], [[0., 0., -1.]])
    uneven.config = replace(uneven.config, relative_time_edges_ns=np.array([0., 5., 20.]))
    with pytest.raises(ValueError):
        StreamPlan.of(uneven, [0., 0., 0.])          # the ring needs uniform bins


def particle_table(rows):
    """A lighthit-g4 particle table from (uid, parent, pdg, creator, energy) rows."""
    dtype = np.dtype([("uid", "<i8"), ("parent_uid", "<i8"), ("pdgid", "<i8"), ("mass_GeV", "<f8"),
                      ("creator", "S24"), ("x_m", "<f8"), ("y_m", "<f8"), ("z_m", "<f8"),
                      ("t_ns", "<f8"), ("dx", "<f8"), ("dy", "<f8"), ("dz", "<f8"),
                      ("e_kin_GeV", "<f8"), ("tracked", "?")])
    table = np.zeros(len(rows), dtype)
    for i, (uid, parent, pdg, creator, energy) in enumerate(rows):
        table[i]["uid"], table[i]["parent_uid"], table[i]["pdgid"] = uid, parent, pdg
        table[i]["creator"], table[i]["e_kin_GeV"], table[i]["z_m"] = creator, energy, float(uid)
    return table


def test_particle_ancestry_gives_the_daughter_of_the_muon_of_every_step():
    from lighthit.streamed import particle_ancestry
    # 1 muon, 2 another primary; 3, 4 daughters of the muon; 5 of 3, 6 of 5; 7 of 2
    table = particle_table([(1, 0, 13, "primary", 100.), (2, 0, 11, "primary", 1.),
                            (3, 1, 11, "muIoni", 0.5), (4, 1, 22, "muBrems", 3.),
                            (5, 3, 22, "eBrem", 0.1), (6, 5, 11, "compt", 0.05),
                            (7, 2, 11, "eIoni", 0.01)])
    a = particle_ancestry(table[::-1], [1, 6, 5, 3, 4, 7, 2, 1], 1)
    np.testing.assert_array_equal(a["element_family"], [1, 3, 3, 3, 4, -1, -1, 1])
    np.testing.assert_array_equal(a["uid"], [4, 3])
    np.testing.assert_allclose(a["start_m"][:, 2], [4., 3.])
    assert list(a["creator"]) == ["muBrems", "muIoni"]
    with pytest.raises(ValueError, match="missing"):
        particle_ancestry(table, [8], 1)


def test_cells_never_mix_families_and_family_zero_changes_nothing():
    steps = shower()
    frame = CellFrame(tuple(steps.start_m[0]), (0.3, 0.2, 0.93), float(steps.start_ns.min()))
    family = np.where(np.arange(len(steps)) % 2 == 0, 10, 20)
    merged, _ = merge_sums(cell_sums(steps, frame, family=family), EmissionCells())
    assert set(np.unique(merged.uid)) == {10, 20}
    for f in (10, 20):
        own, _ = merge_sums(cell_sums(steps.subset(family == f), frame), EmissionCells(
            min_fraction=EmissionCells().min_fraction * steps.coefficient0.sum()
            / steps.coefficient0[family == f].sum()))
        assert merged.coefficient0[merged.uid == f].sum() == pytest.approx(own.coefficient0.sum(), rel=1e-12)
        assert np.count_nonzero(merged.uid == f) == len(own)
    plain, _ = merge_sums(cell_sums(steps, frame), EmissionCells())
    zero, _ = merge_sums(cell_sums(steps, frame, family=np.zeros(len(steps), np.int64)), EmissionCells())
    for name in ("start_m", "direction", "coefficient0", "uid"):
        np.testing.assert_array_equal(getattr(zero, name), getattr(plain, name))


def test_a_streamed_muon_keeps_its_own_steps_and_labels_the_cells_by_family():
    from lighthit.event import SourceComponent
    from lighthit.streamed import StreamedMuon, streamed_sources
    k = kernel()
    muon = lh.CherenkovTrack(np.array([-5., 4., 60.]), np.array([0.1, 0., -0.99]), 120.,
                             beta=0.9999).to_elements(step_m=0.5)
    muon = replace(muon, cone_model="spectral", uid=np.ones(len(muon), np.int64))
    halo = shower(seed=3, at=(-2., 4., 20.), time=130.)
    halo = replace(halo, uid=np.where(np.arange(len(halo)) % 3 == 0, 3, 4))
    steps = lh.SpectralLightElements.joined(muon, halo)
    family = np.where(steps.uid == 1, -1, steps.uid)
    plan = StreamPlan.of(k, muon.start_m[0], axis=(0.1, 0., -0.99))
    result = stream_elements(plan, steps, family=family)
    np.testing.assert_allclose(result["kept_steps"][0][:, 7], muon.coefficient0)
    assert set(np.unique(result["cell_key"][0][:, 7])) == {3, 4}
    table = particle_table([(1, 0, 13, "primary", 50.), (3, 1, 11, "muIoni", 0.2),
                            (4, 1, 22, "muBrems", 2.)])
    (source,) = streamed_sources(plan, result, muons={0: (table, 1)})
    assert isinstance(source, StreamedMuon) and source.primary_uid == 1
    own = source.elements.uid == 1
    np.testing.assert_array_equal(source.elements.start_m[own], muon.start_m)
    np.testing.assert_array_equal(source.ancestry["element_family"], source.elements.uid)
    assert source.elements.coefficient0.sum() == pytest.approx(steps.coefficient0.sum(), rel=1e-12)
    component = SourceComponent("muon", source)
    assert component.primary_uid == 1 and component.ancestry is source.ancestry
    np.testing.assert_array_equal(source.direct(source.time_origin_ns)[0], result["charge"][0])
    with pytest.raises(ValueError, match="not a muon"):
        streamed_sources(plan, result)
    with pytest.raises(ValueError, match="not daughters"):
        streamed_sources(plan, result, muons={0: (table[:2], 1)})
    # the released cells give the same elements and families
    (released,) = streamed_sources(plan, result, muons={0: (table, 1)}, release_cells=True)
    assert result["cell_key"] == result["cell_sums"] == [None]
    for name in ("start_m", "direction", "coefficient0", "uid"):
        np.testing.assert_array_equal(getattr(released.elements, name), getattr(source.elements, name))


def test_stored_muon_cells_equal_those_of_the_sink():
    from lighthit.streamed import (SOFT_FAMILY, muon_cells, particle_ancestry, stream_families,
                                   streamed_sources)
    k = kernel()
    muon = lh.CherenkovTrack(np.array([-5., 4., 60.]), np.array([0.1, 0., -0.99]), 120.,
                             beta=0.9999).to_elements(step_m=0.5)
    muon = replace(muon, cone_model="spectral", uid=np.ones(len(muon), np.int64))
    halo = shower(seed=3, at=(-2., 4., 20.), time=130.)
    halo = replace(halo, uid=np.where(np.arange(len(halo)) % 3 == 0, 3, 4))
    steps = lh.SpectralLightElements.joined(muon, halo)
    table = particle_table([(1, 0, 13, "primary", 50.), (3, 1, 11, "muIoni", 0.05),
                            (4, 1, 22, "muBrems", 2.)])
    ancestry = particle_ancestry(table, steps.uid, 1)
    plan = StreamPlan.of(k, muon.start_m[0], times_ns=muon.start_ns[0], axis=muon.direction[0])
    (sink,) = streamed_sources(plan, stream_elements(plan, steps, family=stream_families(table, steps.uid, 1)),
                               muons={0: (table, 1)})
    elements, table_cells, info = muon_cells(steps, ancestry, 1, max_phase=plan.arrays["max_phase"])
    assert info["kept_steps"] == len(muon) and set(np.unique(elements.uid)) == {1, 4, SOFT_FAMILY}
    for name in ("start_m", "direction", "length_m", "coefficient0", "coefficient2", "beta",
                 "start_ns", "end_ns", "uid"):
        np.testing.assert_allclose(getattr(elements, name), getattr(sink.elements, name),
                                   rtol=1e-12, atol=1e-12, err_msg=name)
    for name in ("uid", "pdgid", "energy_GeV", "start_m", "start_ns", "element_family"):
        np.testing.assert_allclose(table_cells[name], sink.ancestry[name], err_msg=name)
    # a step that does not descend from the muon leaves the steps as they are
    other = dict(ancestry, element_family=np.where(np.arange(len(steps)) == len(steps) - 1, -1,
                                                   ancestry["element_family"]))
    assert muon_cells(steps, other, 1, max_phase=plan.arrays["max_phase"]) is None


# ---- clock, constants and soft roots -------------------------------------------------

def example_plan(positions, vertices=(0., 0., 0.), **kwargs):
    from lighthit.direct_ring import example_kernel
    return StreamPlan.of(example_kernel(positions), list(vertices), **kwargs)


def test_provisional_clock_is_the_group_flight_time_from_the_earliest_vertex():
    from lighthit.constants import C_VACUUM_M_PER_NS
    from lighthit.direct_ring import example_kernel
    plan = example_plan([[3., 0., 0.], [0., 0., 8.]])
    n_group = plan.min_group_index
    assert 1.0 < n_group < 1.5
    np.testing.assert_allclose(plan.provisional_origin_ns, np.array([3., 8.]) * n_group / C_VACUUM_M_PER_NS)
    # two vertices: the OM takes the earlier of t_v + |y - x_v| n_g / c
    two = StreamPlan.of(example_kernel([[3., 0., 0.]]), [[0., 0., 0.], [3., 0., 4.]], times_ns=[0., -10.])
    flight = np.array([3., 4.]) * n_group / C_VACUUM_M_PER_NS
    assert two.provisional_origin_ns[0] == pytest.approx(np.min(np.array([0., -10.]) + flight), rel=1e-12)


def test_margin_is_ceil_of_the_flight_gap_over_the_bin_width_plus_one_bin():
    from lighthit.constants import C_VACUUM_M_PER_NS
    plan = example_plan([[3., 0., 0.], [0., 0., 12.]])
    # m = ceil(max_j |y_j - x| (n_g - 1) / c / w) + 1, here with |y - x| = 12 m
    reach_ns = 12.0 * (plan.min_group_index - 1.0) / C_VACUUM_M_PER_NS
    assert plan.margin_bins == int(np.ceil(reach_ns / plan.bin_width_ns)) + 1
    with_early = example_plan([[3., 0., 0.], [0., 0., 12.]], early_margin_ns=10.0)
    assert with_early.margin_bins == int(np.ceil((reach_ns + 10.0) / plan.bin_width_ns)) + 1


def test_margin_covers_the_light_front_for_different_vertex_times():
    from lighthit.constants import C_VACUUM_M_PER_NS
    from lighthit.direct_ring import example_kernel
    # the OM at the origin is 1 m from the late vertex and 19 m from the early one
    times = np.array([200., 0.])
    distance = np.array([1., 19.])
    plan = StreamPlan.of(example_kernel([[0., 0., 0.]]), [[0., 0., 1.], [0., 0., 19.]], times_ns=times)
    earliest_possible = np.min(times + distance / C_VACUUM_M_PER_NS)
    assert plan.provisional_origin_ns[0] - earliest_possible <= plan.margin_bins * plan.bin_width_ns


def test_streamed_clock_rounds_down_to_a_bin_edge_and_checks_the_margin():
    plan = example_plan([[3., 0., 0.]])
    width = plan.bin_width_ns
    origin = plan.provisional_origin_ns
    # E on a bin edge adds no bin; just before it adds one
    assert streamed_clock(plan, origin - 2 * width).shift_bins.tolist() == [2]
    assert streamed_clock(plan, origin - 2 * width + 1e-6).shift_bins.tolist() == [2]
    assert streamed_clock(plan, origin - 2 * width - 1e-6).shift_bins.tolist() == [3]
    # E after P: no shift; E = inf (no step reaches the OM): no shift
    assert streamed_clock(plan, origin + 5.0).shift_bins.tolist() == [0]
    assert streamed_clock(plan, [np.inf]).shift_bins.tolist() == [0]
    with pytest.raises(ValueError, match="margin"):
        streamed_clock(plan, origin - (plan.margin_bins + 1) * width)


def test_light_per_m_is_the_frank_tamm_prefactor():
    from lighthit.constants import FINE_STRUCTURE
    plan = example_plan([[3., 0., 0.]])
    assert plan.arrays["light_per_m"] == float(2 * np.pi * FINE_STRUCTURE * 1e9)


def test_soft_roots_are_low_energy_electromagnetic_daughters_not_from_nuclear_or_decay():
    from lighthit.streamed import _soft_roots
    ancestry = dict(
        uid=np.arange(1, 8), pdgid=np.array([11, -11, 22, 22, 13, 11, 11]),
        energy_GeV=np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.5, 0.05]),
        creator=np.array(["eIoni", "conv", "Decay", "photonNuclear", "muIoni", "eIoni", "compt"]))
    # 1 e-, 2 e+, 7 e- qualify; 3 decay, 4 nuclear, 5 a muon, 6 above the cut do not
    np.testing.assert_array_equal(_soft_roots(ancestry, 0.1), [1, 2, 7])
    assert len(_soft_roots(ancestry, 0.0)) == 0


def test_a_muon_component_is_a_tuple_of_the_table_and_the_uid():
    from lighthit.streamed import MuonComponent
    table = particle_table([(1, 0, 13, "primary", 50.)])
    component = MuonComponent(table, 1)
    particles, primary_uid = component
    assert particles is table and primary_uid == 1


def test_streamed_showers_is_streamed_sources_without_muons():
    from lighthit.streamed import streamed_sources
    plan = example_plan([[3., 0., 0.]])
    assert streamed_showers(plan, plan.empty_result()) == streamed_sources(plan, plan.empty_result()) == [None]
