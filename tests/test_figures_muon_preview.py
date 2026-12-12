"""The figures of the muon preview and the OM selection draw on synthetic inputs."""
from io import BytesIO
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("matplotlib")
pytest.importorskip("numba")

from lighthit.figures import muon_preview as figures  # noqa: E402
from lighthit.muon.adaptive_screen import adaptive_candidates  # noqa: E402
from lighthit.muon.positive_fluence import PositiveFluenceAtlas  # noqa: E402
from lighthit.muon.preview import Preview, group_elements  # noqa: E402


def test_every_step_draws():
    rng = np.random.default_rng(2)
    density = rng.uniform(0., 1., (2, 2, 3, 4))
    atlas = PositiveFluenceAtlas(np.array([0., 1., 2., 4.]), np.array([-2., -1., 0., 1., 3.]),
                                 np.array([.8, 1.]), density, .1*density, {})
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
                      charge_pe=scattered.sum(1), unsafe_mask=np.array([False, True, False, False]),
                      sigma_pe=.1*scattered, metadata={}, angular_scattered_pe=.5*scattered)
    full = np.column_stack((np.array([0., .02, 0., 0.]), 1.3*scattered))
    detector = SimpleNamespace(positions_m=positions,
                               identifiers=dict(cluster_id=np.zeros(4, int), string_id=np.array([0, 0, 1, 1])))
    screen = adaptive_candidates(preview, detector, .01, lambda ids: full[ids])
    active = full.sum(1) >= .01
    drawn = [
        figures.fluence_map(atlas, beta_index=0, order=1),
        figures.source_groups(source.midpoints_m, groups),
        figures.preview_against_full(preview, full, selected=screen.evaluated, threshold_pe=.01,
                                     margin=screen.audit["margin"]),
        figures.angular_against_scalar(preview),
        figures.selected_oms(positions, selected=screen.evaluated, forced=preview.unsafe_mask,
                             sentinel=np.isin(np.arange(4), screen.audit["sentinel_oms"]), active=active),
        figures.margin_rounds(screen.audit),
    ]
    for figure in drawn:
        figure.savefig(BytesIO(), format="png")
    assert all(len(figure.axes) >= 1 for figure in drawn)
