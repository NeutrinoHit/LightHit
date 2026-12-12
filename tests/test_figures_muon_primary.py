"""Every figure of the primary muon draws on a small synthetic input."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import muon_primary as figures
from lighthit.muon.primary_polyline import PrimaryPolylineConfig, example_track, fit_primary_polyline
from lighthit.muon.track_first_atlas import example_atlas


def test_every_step_draws():
    steps = example_track()
    fit = fit_primary_polyline(steps, config=PrimaryPolylineConfig(max_length_m=2.0))
    atlas = example_atlas()
    look = np.array([0.6, 0.0, 0.8])
    drawn = [
        figures.polyline_over_track(steps, fit),
        figures.piece_errors(fit, PrimaryPolylineConfig(max_length_m=2.0)),
        figures.order1_per_piece(np.full((len(fit.elements), 3), 2.0), np.full((len(fit.elements), 3), 2.1)),
        figures.atlas_charge_slices(atlas, look),
        figures.atlas_time_slices(atlas, look),
        figures.bound_against_charge(np.array([1.0, 0.1]), np.array([10.0, 5.0])),
    ]
    assert len(fit.elements) > 1
    assert all(len(f.axes) >= 1 for f in drawn)
