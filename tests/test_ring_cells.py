"""Cells of the widely spread steps of order 0 (lighthit.ring_cells) against the steps one by one."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("numba")

from lighthit import vmf  # noqa: E402
from lighthit.direct_ring import RingConfig, direct_ring, example_kernel, ring_steps, ring_tables  # noqa: E402
from lighthit.ring_cells import RingCells, wide_steps_in_cells  # noqa: E402
from lighthit.sources import SpectralLightElements  # noqa: E402

OMS_M = [[4.0, 1.0, 3.0], [-6.0, 5.0, 8.0], [15.0, 0.0, 20.0], [15.0, 0.0, 5.0], [-20.0, -25.0, 15.0]]


def slow_steps(count=20000, seed=3, sigma_deg=(5.0, 25.0)):
    """Steps of slow electrons along a shower axis: 1 mm long, wide cones, directions about the axis."""
    rng = np.random.default_rng(seed)
    direction = np.array([0.0, 0.0, 1.0]) + rng.normal(0.0, 0.5, (count, 3))
    direction /= np.linalg.norm(direction, axis=1)[:, None]
    z = rng.normal(2.0, 0.3, count)
    beta = rng.uniform(0.85, 1.0, count)
    light = rng.uniform(0.5, 1.5, count) * 1e7
    sigma = np.radians(rng.uniform(*sigma_deg, count))
    start = np.column_stack((rng.normal(0.0, 0.05, (count, 2)), z))
    return SpectralLightElements(
        start_m=start, direction=direction, length_m=np.full(count, 1e-3), coefficient0=light,
        coefficient2=-light / beta ** 2, beta=beta, start_ns=z / 0.2998, end_ns=z / 0.2998 + 0.0033,
        row_index=np.arange(count), uid=np.ones(count, int), reference_phase_index=1.36, cone_model="spectral",
        direction_kappa=1.0 / sigma ** 2)


def light_and_centre(steps):
    """Sum of the light, of the second coefficient and the mean position and time."""
    middle = steps.start_m + 0.5 * steps.length_m[:, None] * steps.direction
    time = 0.5 * (steps.start_ns + steps.end_ns)
    return np.r_[steps.c0.sum(), steps.c2.sum(), steps.c0 @ middle, steps.c0 @ time]


def test_cells_keep_the_light_and_its_centre():
    tables = ring_tables(example_kernel(OMS_M), RingConfig())
    steps = ring_steps(slow_steps())
    merged = wide_steps_in_cells(steps, tables)
    assert len(merged.c0) < 0.8 * len(steps.c0)
    np.testing.assert_allclose(light_and_centre(merged), light_and_centre(steps), rtol=1e-12)
    # the mean direction of the light, with the spread inside the steps, is kept as well
    mean = [(s.c0 * vmf.mean_cosine(s.kappa)) @ s.direction for s in (steps, merged)]
    np.testing.assert_allclose(mean[1], mean[0], rtol=1e-9, atol=1e-9 * steps.c0.sum())


def test_charge_and_bins_of_the_cells_are_those_of_the_steps():
    kernel = example_kernel(OMS_M)
    source = slow_steps()
    edges = np.arange(-20.0, 300.0, 5.0)
    origins = np.zeros(len(OMS_M))
    alone, cells = (direct_ring(kernel=kernel, source=source, time_origin_ns=origins, relative_edges_ns=edges,
                                config=RingConfig(cells=setting)) for setting in (None, RingCells()))
    assert cells[2]["elements_and_cells"] < 0.8 * alone[2]["elements_and_cells"]
    assert alone[2]["elements_and_cells"] == len(source)
    # measured: 1.3e-3 for the OM 4 m away with 10500 pe, whose Poisson error is 1e-2
    np.testing.assert_allclose(cells[0], alone[0], rtol=2e-3)
    assert np.abs(cells[1] - alone[1]).sum() < 5e-3 * alone[1].sum()


def test_smaller_cells_come_closer_to_the_steps():
    kernel = example_kernel(OMS_M)
    source = slow_steps(count=60000)

    def charge(cells):
        return direct_ring(kernel=kernel, source=source, time_origin_ns=np.zeros(len(OMS_M)),
                           relative_edges_ns=np.arange(-20.0, 300.0, 5.0), config=RingConfig(cells=cells))[0]
    exact = charge(None)
    coarse, fine = (np.abs(charge(RingCells(angle_share=share, largest_cell_m=1.0, min_reduction=1.0)) - exact).max()
                    for share in (2.0, 0.7))
    assert fine < 0.5 * coarse


def test_steps_that_no_cell_may_hold_are_returned_as_they_are():
    tables = ring_tables(example_kernel(OMS_M), RingConfig())
    # sharp cones; cones whose band only partly radiates; steps longer than any cell
    sharp = ring_steps(slow_steps(count=500, sigma_deg=(0.1, 0.4)))
    assert wide_steps_in_cells(sharp, tables, RingCells(min_reduction=1.0)) is sharp
    slow = slow_steps(count=500)
    threshold = 1.0 / tables.n_phase_min
    slow = replace(slow, beta=np.full(500, threshold), coefficient2=-slow.coefficient0 / threshold ** 2)
    slow = ring_steps(slow)
    assert wide_steps_in_cells(slow, tables, RingCells(min_reduction=1.0)) is slow
    long = ring_steps(replace(slow_steps(count=500), length_m=np.full(500, 0.3)))
    assert wide_steps_in_cells(long, tables, RingCells(min_reduction=1.0)) is long


def test_cells_beside_an_om_stay_within_its_gap():
    """Steps within 0.3 m of the surface of an OM: the cells shrink with the gap, the charge stays within 1 %."""
    kernel = example_kernel(np.array([[0.0, 0.0, 0.0]]))
    radius_m = ring_tables(kernel, RingConfig()).radius_m
    steps = slow_steps(count=4000)
    offsets = steps.start_m - steps.start_m.mean(axis=0)
    scale = 0.15 / np.abs(offsets).max()
    steps = replace(steps, start_m=np.array([radius_m + 0.18, 0.0, 0.0]) + scale * offsets)
    charges = [direct_ring(kernel=kernel, source=steps, time_origin_ns=0.0,
                           relative_edges_ns=kernel.config.relative_time_edges_ns,
                           config=RingConfig(cells=cells)).charge_pe[0]
               for cells in (None, RingCells(min_reduction=1.0))]
    assert charges[0] > 0
    assert charges[1] == pytest.approx(charges[0], rel=1e-2)


def test_cell_sizes_are_checked():
    with pytest.raises(ValueError, match="positive"):
        RingCells(angle_share=0.0)
    with pytest.raises(ValueError, match="min_reduction"):
        RingCells(min_reduction=0.5)
