"""Streamed showers (lighthit.streamed): the light of steps that are not kept."""
from dataclasses import replace

import numpy as np
import pytest

import lighthit as lh

pytest.importorskip("numba")
from lighthit.direct_ring import RingConfig, direct_ring  # noqa: E402
from lighthit.emission_cells import CellFrame, EmissionCells, cell_sums, merge, merge_sums  # noqa: E402
from lighthit.event import common_time_origins  # noqa: E402
from lighthit.streamed import StreamPlan, stream_elements, streamed_showers  # noqa: E402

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
