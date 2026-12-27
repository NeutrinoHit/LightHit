"""Orders >=2 of the secondary packets: queues of point sources and the axial response."""
import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon.ge2_omission import OmissionPlan  # noqa: E402
from lighthit.muon.packet_points import secondary_optics  # noqa: E402
from lighthit.muon.prepared_fold import PreparedFold  # noqa: E402
from lighthit.muon.secondary_ge2 import TOO_LARGE, secondary_ge2  # noqa: E402
from lighthit.muon.secondary_light import no_progress  # noqa: E402
from lighthit.muon.settings import JointMuonConfig  # noqa: E402
from test_secondary_first import case  # noqa: E402
from test_secondary_light import IsotropicPointStore  # noqa: E402


def spectrum(tmp_path, *, plan=None, progress=no_progress, **settings):
    kernel, source, packets = case(tmp_path)
    optics = secondary_optics(kernel, [0, 1], [0., 0.], ge2_store=IsotropicPointStore())
    config = JointMuonConfig(**{**dict(ge2_blas_precision="float64", ge2_skip_epsilon=0.), **settings})
    return secondary_ge2(kernel, source, packets, optics=optics, fold=PreparedFold(), plan=plan or OmissionPlan(),
                         config=config, progress=progress)


def test_the_size_of_the_queue_changes_only_the_order_of_the_sum(tmp_path):
    together, each = spectrum(tmp_path, ge2_batch_points=100000), spectrum(tmp_path, ge2_batch_points=1)
    alone = spectrum(tmp_path, ge2_batch_points=0)
    assert np.all(together.spectrum_pe[0].real > 0.)
    np.testing.assert_allclose(each.spectrum_pe, together.spectrum_pe, rtol=1e-12)
    np.testing.assert_allclose(alone.spectrum_pe, together.spectrum_pe, rtol=1e-12)
    assert together.full.applied_points == each.full.applied_points > 0 and not together.full.waiting
    assert together.folded.applied_points == 0 and together.full.seconds["apply_cpu_s"] >= 0.


def test_a_packet_left_out_at_one_om_changes_only_that_om(tmp_path):
    full = spectrum(tmp_path)
    pruned = spectrum(tmp_path, plan=OmissionPlan(keep={1: np.array([False, True])}))
    assert pruned.spectrum_pe[0, 0].real < full.spectrum_pe[0, 0].real
    np.testing.assert_allclose(pruned.spectrum_pe[:, 1], full.spectrum_pe[:, 1], rtol=1e-13)
    assert pruned.packets[0]["ge2_skipped_receivers"] == 1 and "ge2_skipped_receivers" not in pruned.packets[1]


def test_packets_above_the_memory_limit_take_the_axial_response(tmp_path, monkeypatch):
    """The same light by another representation of the source, slices along the axis."""
    points = spectrum(tmp_path)
    monkeypatch.setattr("lighthit.muon.secondary_ge2.packet_points", lambda *args, **options: None)
    axial = spectrum(tmp_path)
    assert {row.get("ge2_fallback") for row in axial.packets} == {TOO_LARGE}
    np.testing.assert_allclose(axial.spectrum_pe[0].real, points.spectrum_pe[0].real, rtol=1e-4)
