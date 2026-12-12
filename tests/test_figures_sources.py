"""The figures of lighthit.sources and lighthit.g4_source draw on synthetic steps."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.g4_source import ROW_COLUMNS, STEP_SPREAD, step_light, steps_of_rows
from lighthit.figures import sources as figures
from lighthit.sources import G4Shower


def synthetic_rows(particles=20, vertices=30, seed=5):
    """Rows of slowing particles: beta falls from about 1 to 0.6, the chord shorter than the path."""
    rng = np.random.default_rng(seed)
    rows = np.zeros(particles * vertices, dtype=[(name, float) for name in ROW_COLUMNS])
    rows["uid"] = np.repeat(np.arange(particles), vertices)
    rows["beta"] = np.tile(np.linspace(0.999, 0.6, vertices), particles)
    step_m = rng.uniform(1e-4, 5e-3, len(rows))
    rows["z_m"] = np.cumsum(step_m * rng.uniform(0.8, 1.0, len(rows)))
    rows["step_length_m"] = step_m
    return rows


def test_every_step_draws():
    rows = synthetic_rows()
    steps = steps_of_rows(rows)
    light = step_light(beta_before=steps.beta_before, beta_after=steps.beta_after,
                       true_path_m=steps.true_path_m, phase_index=1.35)
    kappa = STEP_SPREAD.kappa(np.minimum(steps.chord_length_m / steps.true_path_m, 1.0))
    elements = G4Shower.from_rows(rows).elements
    drawn = [
        figures.chord_over_path(steps),
        figures.radiating_share(steps, light, phase_index=1.35),
        figures.beta_distribution(elements),
        figures.spread_kappa(steps.true_path_m, kappa, kinetic_energy_GeV=np.linspace(0.01, 1, len(steps))),
        figures.light_along_axis(elements),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
