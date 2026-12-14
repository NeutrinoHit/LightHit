"""The figures of the muon preview and the OM selection draw on synthetic inputs."""
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("numba")

from lighthit.figures import muon_preview as figures  # noqa: E402
from lighthit.muon.adaptive_screen import adaptive_candidates  # noqa: E402
from lighthit.muon.angular_preview import acceptance_polynomial  # noqa: E402
from lighthit.muon.positive_fluence import PositiveFluenceAtlas, path_weights, photon_endpoints  # noqa: E402
from lighthit.muon.preview import Preview, group_elements  # noqa: E402


def test_every_step_draws():
    rng = np.random.default_rng(2)
    density = rng.uniform(0., 1., (2, 2, 3, 4))
    atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0., 1., 2., 4.]), z_edges_m=np.array([-2., -1., 0., 1., 3.]),
                                 beta_nodes=np.array([.8, 1.]), density=density, sigma=.1*density, metadata={})
    count = 40
    direction = np.tile([0., 0., 1.], (count, 1))
    beta = rng.uniform(.8, 1., count)
    source = SimpleNamespace(coefficient0=np.ones(count), coefficient2=-1/beta**2, beta=beta,
                             uid=rng.integers(0, 2, count), midpoints_m=rng.uniform(-20., 20., (count, 3)),
                             direction=direction, length_m=np.full(count, .1))
    groups = group_elements(source)
    positions = np.array([[0., 0., 0.], [0., 0., 15.], [60., 0., 0.], [60., 0., 15.]])
    scattered = np.array([[.05, .02], [1e-3, 1e-3], [1e-4, 0.], [2e-3, 1e-3]])
    preview = Preview(charge_components_pe=np.column_stack((np.zeros(4), scattered)),
                      charge_pe=scattered.sum(1), forced=np.array([False, True, False, False]),
                      sigma_pe=.1*scattered, metadata={}, angular_scattered_pe=.5*scattered)
    full = np.column_stack((np.array([0., .02, 0., 0.]), 1.3*scattered))
    detector = SimpleNamespace(positions_m=positions,
                               identifiers=dict(cluster_id=np.zeros(4, int), string_id=np.array([0, 0, 1, 1])))
    screen = adaptive_candidates(preview, detector, threshold=.01, evaluate=lambda ids: full[ids])
    active = full.sum(1) >= .01
    drawn = [
        figures.fluence_map(atlas, beta_index=0, order=1),
        figures.source_groups(source.midpoints_m, groups),
        figures.preview_against_full(preview, full, selected=screen.evaluated, threshold_pe=.01,
                                     margin=screen.audit["margin"]),
        figures.angular_against_scalar(preview),
        figures.selected_oms(positions, selected=screen.evaluated, forced=preview.forced,
                             sentinel=np.isin(np.arange(4), screen.audit["sentinel_oms"]), active=active),
        figures.margin_rounds(screen.audit),
    ]
    endpoints, scatterings, _ = photon_endpoints(count=2000, order=2, seed=4, g=.9)
    moments = rng.uniform(0., 1., (2, 2, 3, 4, 10))
    angular_atlas = PositiveFluenceAtlas(rho_edges_m=atlas.rho_edges_m, z_edges_m=atlas.z_edges_m,
                                         beta_nodes=atlas.beta_nodes, density=moments[..., 0].copy(),
                                         sigma=.1*moments[..., 0], metadata={}, angular_moments=moments)
    alpha = 4*np.pi*np.array([1., .5/3])
    radius = np.array([4., 12., 40.])
    attenuated = np.exp(-.04*radius)/radius**2
    drawn += [
        figures.photon_paths(scatterings, endpoints, proposal_p=.5),
        figures.weight_means(path_weights(scatterings, order=2, albedo=.3, extinction_per_m=.1),
                             expected_m=.3**2/.07),
        figures.atlas_lookup(atlas, z_m=.5, beta=1.),
        figures.arrival_moments(angular_atlas, beta_index=1, order=0, rho_index=1),
        figures.acceptance_curve(alpha),
        figures.orientation_response(moments[1, 0, :2, 1], ["ring 0", "ring 1"],
                                     polynomial=acceptance_polynomial(alpha)),
        figures.preview_scores(full[:, 0], scattered.sum(1), margin=2., threshold_pe=.01),
        figures.string_sentinels(full[:, 0], scattered.sum(1), strings=np.array([0, 0, 1, 1]),
                                 threshold_pe=.01, sentinel_fraction=1/64),
        figures.point_operator_radial(radius, attenuated*(1+1e-15), attenuated),
    ]
    for figure in drawn:
        figure.savefig(BytesIO(), format="png")
    assert all(len(figure.axes) >= 1 for figure in drawn)


def test_margins_stay_on_the_bars_of_their_rounds():
    audit = dict(rounds=[dict(round=0, receivers=5, margin_before=2., margin_after=3.),
                         dict(round="complete rejected audit", receivers=9),
                         dict(round=2, receivers=1, margin_before=3., margin_after=4.)])
    figure = figures.margin_rounds(audit)
    bars, margins = figure.axes
    assert [line.get_xdata().tolist() for line in margins.lines] == [[0, 2], [0, 2]]
    assert [label.get_text() for label in bars.get_xticklabels()] == ["0", "audit", "2"]


def test_strings_come_from_the_given_numbers_or_from_the_positions():
    positions = np.array([[0., 0., 0.], [0.04, 0., 15.], [60., 0., 0.]])
    by_position_xy, by_position = figures._strings_in_plane(positions, None)
    assert by_position.tolist() == [0, 0, 1]
    assert by_position_xy.tolist() == [[0., 0.], [60., 0.]]
    by_number_xy, by_number = figures._strings_in_plane(positions, np.array([3, 3, 3]))
    assert by_number.tolist() == [0, 0, 0]
    assert by_number_xy.tolist() == [[0., 0.]]


def test_atlas_helpers_find_the_node_and_the_cell():
    density = np.ones((2, 2, 2, 3))
    atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0., 1., 2.]), z_edges_m=np.array([-1., 0., 1., 2.]),
                                 beta_nodes=np.array([.8, 1.]), density=density, sigma=.1*density, metadata={})
    assert [figures._beta_node_index(atlas, beta) for beta in (.8, 1., .9, 1.1)] == [0, 1, None, None]
    assert [figures._z_cell(atlas, z) for z in (-1., -.5, 0., 1.5, 2.)] == [0, 0, 1, 2, 2]
