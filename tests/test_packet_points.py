"""Common optics of the secondaries and the point sources of their packets."""
import numpy as np
import pytest

pytest.importorskip("numba")
from lighthit.muon import packet_points  # noqa: E402
from lighthit.muon.muon_packets import example_muon_event  # noqa: E402
from lighthit.muon.settings import JointMuonConfig  # noqa: E402
from test_secondary_light import IsotropicPointStore  # noqa: E402


def example_optics(tmp_path):
    from test_secondary_first import case
    kernel, _, _ = case(tmp_path)
    return kernel, packet_points.secondary_optics(kernel, [1, 0], [2., 3.], ge2_store=IsotropicPointStore())


def test_cherenkov_threshold_is_beta_n_above_one():
    beta = np.array([1 / 1.35 - 1e-9, 1 / 1.35 + 1e-9])
    np.testing.assert_array_equal(packet_points.radiates(beta, 1.35), [False, True])


def test_the_optics_follow_the_order_of_the_selected_oms(tmp_path):
    kernel, optics = example_optics(tmp_path)
    detector, wave = kernel.detector, kernel.wavelength
    np.testing.assert_array_equal(optics.positions_m, detector.positions_m[[1, 0]])
    np.testing.assert_array_equal(optics.looks, -detector.orientations[[1, 0]])
    weight = wave.weight_nm * detector.spectral_weight(wave.wavelength_nm)
    expected = np.outer(weight, detector.effective_area_m2[[1, 0]])
    np.testing.assert_allclose(optics.scale, expected, rtol=1e-15)
    with pytest.raises(ValueError, match="one finite local time origin"):
        packet_points.secondary_optics(kernel, [0, 1], [0.], ge2_store=IsotropicPointStore())


def test_the_points_keep_the_photons_of_the_packet(tmp_path):
    """The coefficient l = 0 summed over the points is the light of the steps in every node, over sqrt(4 pi)."""
    _, optics = example_optics(tmp_path)
    event, _ = example_muon_event()
    part = event.subset(event.uid == 2)
    frame = packet_points.packet_frame(part, optics)
    points = packet_points.packet_points(part, optics, frame=frame, config=JointMuonConfig())
    sine2 = 1. - 1. / (part.beta[:, None] * optics.phase_index)**2
    light = (part.coefficient0[:, None] * np.where(sine2 > 0., sine2, 0.)).sum(0) / optics.wavelength_nm**2
    ratio = points.angular[:, :, 0].sum(1) / light
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)
    single = packet_points.packet_points(part, optics, frame=frame, config=JointMuonConfig(), bands=[0])
    np.testing.assert_allclose(single.angular[0, :, 0].sum(), points.angular[0, :, 0].sum(), rtol=1e-12)


def test_a_packet_above_the_memory_limit_has_no_points(tmp_path, monkeypatch):
    from lighthit.muon import joint_source
    _, optics = example_optics(tmp_path)
    event, _ = example_muon_event()

    def refuse(**options):
        raise joint_source.SourceTooLarge("too large")
    monkeypatch.setattr(joint_source, "compile_joint_source", refuse)
    frame = packet_points.packet_frame(event, optics)
    assert packet_points.packet_points(event, optics, frame=frame, config=JointMuonConfig()) is None
