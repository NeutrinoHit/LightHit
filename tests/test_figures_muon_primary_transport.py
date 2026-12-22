"""Primary transport figures on a synthetic straight track."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import muon_primary_transport as figures
from lighthit.muon.cone_line import nodes_along_the_line, nodes_around_the_photon
from lighthit.muon.first_charge_beta_atlas import example_first_beta_atlas
from lighthit.muon.first_charge_only import StationaryCharge
from lighthit.muon.primary_polyline import example_track
from lighthit.muon.universal_primary import first_coverage, piece_frame
from lighthit.near_field import NearFieldGe2
from lighthit.phase_functions import HenyeyGreenstein


def test_every_step_draws(tmp_path):
    pieces = example_track()
    water = HenyeyGreenstein(.9)
    frame = piece_frame(pieces, np.array([5., 0., 2.]))
    coverage = first_coverage(pieces, frame, np.array([1.5]), mode=example_first_beta_atlas(tmp_path))
    charge = StationaryCharge(np.array([1., 2.]), {})
    near = NearFieldGe2(oms=np.array([0]), charge_pe=np.array([1., 0.]), spectrum_pe=np.array([[1., 0.]]),
                        metadata={"table_radial_minimum_m": 2.})
    drawn = [figures.piece_coverage(frame, coverage),
             figures.stationary_charge(charge, charge.charge_pe),
             figures.cone_nodes(nodes_around_the_photon(.72, water), nodes_along_the_line(.72, water)),
             figures.cone_against_rays(np.array([2., 4.]), np.array([1., .51]), np.array([1., .5])),
             figures.panel_error(np.array([4, 6]), np.array([.01, .001])),
             figures.near_charge(near, np.array([1., 2.]))]
    for figure in drawn:
        assert figure.axes[0].has_data()
        figure.canvas.draw()


def test_panel_error_is_linear_when_an_error_is_zero():
    figure = figures.panel_error(np.array([4, 6]), np.array([0.01, 0.0]))
    assert figure.axes[0].get_yscale() == "linear"
