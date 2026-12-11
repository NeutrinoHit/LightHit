"""The figures of lighthit.shower_nodes draw on a synthetic shower."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit import shower_nodes as sn
from lighthit import vmf
from lighthit.figures import shower_nodes as figures
from test_shower_nodes import GROUP_INDEX, synthetic_shower


def test_every_step_draws():
    steps = synthetic_shower(size=3000)
    config = sn.NodeConfig()
    n_phase = float(steps.reference_phase_index)
    light = sn.light_at_reference_index(steps)
    axis = sn.ShowerAxis.of(steps.subset(light > 0))
    placed = sn.place_steps_on_axis(steps, axis, config.slice_m, config.basis.beta_edges,
                                    n_phase=n_phase, n_group=GROUP_INDEX)
    kept = sn.steps_kept_as_steps(placed, light, steps.midpoints_m, axis, config,
                                  bins=config.basis.bins)
    used = np.flatnonzero(~kept.any)
    table = sn.node_table(steps, placed, light, used, axis, config)

    members = config.basis.components(0)
    kappa_j = np.asarray(config.basis.kappa)[members]
    degree = config.legendre_max
    moments = vmf.legendre(kappa_j, degree) @ np.ones(len(kappa_j))

    drawn = [
        figures.steps_on_axis(placed, light, kept),
        figures.light_profile(placed, light, used, slice_m=config.slice_m, bins=config.basis.bins),
        figures.front_lag(placed, light, axis, late_ns=config.late_ns),
        figures.cell_moments(moments, np.ones(len(kappa_j)), kappa_j),
        figures.node_times(table, config.basis, slice_m=config.slice_m),
        figures.node_light(table, placed, light, used, slice_m=config.slice_m),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
