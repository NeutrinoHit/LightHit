"""Every figure of order >= 2 of the primary muon draws on a small synthetic input."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import muon_ge2 as figures
from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas, write_example_atlas


def test_every_step_draws(tmp_path):
    atlas = DiskTrackGe2Atlas(write_example_atlas(tmp_path))
    edges = np.linspace(0.0, 10.0, 11)
    drawn = [
        figures.atlas_rows(atlas, np.array([0.6, 0.0, 0.8])),
        figures.atlas_against_direct(np.array([4.5, 5.5]), np.array([1.0, 1.01]), np.array([1.0, 1.0]),
                                     atlas.impact_nodes_m),
        figures.beta_modes_against_direct(np.array([0.98, 0.99, 1.0]), np.array([np.nan, 0.95, 1.0]),
                                          np.array([0.9, 0.95, 1.0]), beta_min=0.99),
        figures.time_between_anchors(edges, [np.ones(10), 2 * np.ones(10)], 1.5 * np.ones(10), direct_bins=np.ones(10),
                                     anchor_beta=[0.999, 1.0], beta=0.9995),
    ]
    assert all(len(f.axes) == 1 for f in drawn)


def test_charge_per_unit_u_is_the_row_primitive_slope_times_normalisation():
    """dq/d(u/rho_r) = rho_r N_r (Pi_{k+1} - Pi_k)/(u_{k+1} - u_k), at the panel centre over rho_r."""
    from types import SimpleNamespace

    row = SimpleNamespace(edges_m=np.array([0.0, 2.0, 6.0]), prefix=np.array([[0.0, 0.0], [2.0, 4.0], [10.0, 4.0]]))
    centres, charge = figures.charge_per_unit_u(row, {"impact_m": 2.0, "normalization": 0.5}, np.array([1.0, 0.5]))
    np.testing.assert_allclose(centres, [0.5, 2.0])
    # panel 1: (2 + 0.5 * 4) / 2 = 2; panel 2: (8 + 0) / 4 = 2; times N_r rho_r = 1
    np.testing.assert_allclose(charge, [2.0, 2.0])


def test_beta_modes_refuse_a_beta_axis_without_one():
    with pytest.raises(ValueError, match="include 1"):
        figures.beta_modes_against_direct(np.array([0.98, 0.99]), np.array([0.9, 1.0]), np.array([0.9, 1.0]),
                                          beta_min=0.98)
