"""Order 1 of the muon secondaries in axial pieces (``first_source='axial'``)."""
import numpy as np
import pytest

pytest.importorskip("numba")
import lighthit as lh  # noqa: E402
from lighthit.muon.joint_muon import JointMuonConfig  # noqa: E402
from lighthit.muon.muon_packets import SourcePacket, axial_pieces  # noqa: E402
from lighthit.muon.secondary_first import evaluate_secondary_first  # noqa: E402
from test_secondary_first import case  # noqa: E402


def test_pieces_hold_every_secondary_step_once_in_axial_order(tmp_path):
    _, source, _ = case(tmp_path)
    pieces = axial_pieces(source, 0, 0.5)
    joined = np.concatenate([p.indices for p in pieces])
    np.testing.assert_array_equal(np.sort(joined), np.flatnonzero(source.uid != 0))
    axis = source.direction[0]
    z = (source.midpoints_m - source.start_m[0]) @ axis
    keys = [np.unique(np.floor(z[p.indices] / 0.5)) for p in pieces]
    assert all(len(k) == 1 for k in keys) and np.all(np.diff([k[0] for k in keys]) > 0)
    assert [p.kind for p in pieces] == ["axial"] * len(pieces)
    whole = axial_pieces(source, 0, 1e6)
    assert len(whole) == 1 and len(whole[0].indices) == 5
    only = source.subset(source.uid == 0)
    assert axial_pieces(only, 0, 10.) == []
    with pytest.raises(ValueError):
        axial_pieces(source, 0, 0.)
    with pytest.raises(ValueError):
        axial_pieces(source, 9, 1.)


def test_one_piece_is_the_grouped_order1_of_all_secondaries(tmp_path):
    kernel, source, packets = case(tmp_path)
    ids, origins = np.array([1, 0, 2]), np.array([.7, -.3, 0.])
    settings = lh.PromptConfig(element_method='grouped', screen=False, batch_charge_tolerance_pe=1e-6)
    secondary = np.flatnonzero(source.uid != 0)
    together = [packets[0], SourcePacket("axial", secondary)]
    q0, b0, _ = evaluate_secondary_first(kernel, source, together, ids, origins, config=settings)
    q, b, _ = evaluate_secondary_first(kernel, source, [packets[0]] + axial_pieces(source, 0, 1e6),
                                       ids, origins, config=settings)
    np.testing.assert_array_equal(q, q0)
    np.testing.assert_array_equal(b, b0)
    # per packet and in one piece the same light, grouped differently
    qp, _, _ = evaluate_secondary_first(kernel, source, packets, ids, origins, config=settings)
    np.testing.assert_allclose(q, qp, rtol=1e-3)


def test_large_shower_packets_stay_and_the_rest_is_cut(tmp_path):
    from lighthit.muon.muon_packets import axial_packets
    _, source, packets = case(tmp_path)
    packets[1] = SourcePacket("shower", packets[1].indices, 1, 5.0)
    out = axial_packets(source, packets, 0, 0.5, 1.0)
    assert out[:2] == packets[:2]
    rest = np.concatenate([p.indices for p in out[2:]])
    np.testing.assert_array_equal(np.sort(rest), [4, 5])
    assert {p.kind for p in out[2:]} == {"axial"}
    none = axial_packets(source, packets, 0, 0.5, np.inf)
    np.testing.assert_array_equal(np.sort(np.concatenate([p.indices for p in none[1:]])),
                                  np.flatnonzero(source.uid != 0))
    with pytest.raises(ValueError):
        axial_pieces(source, 0, 1., indices=[0, 4])


def test_first_source_is_validated():
    assert JointMuonConfig().first_source == 'packets'
    JointMuonConfig(first_source='axial', first_axial_m=50.)
    for options in [dict(first_source='one'), dict(first_source='axial', first_axial_m=0.),
                    dict(first_source='axial', first_axial_family_GeV=0.),
                    dict(first_source='axial', first_backend='atlas', first_skip_epsilon=0.,
                         first_fuse_bands=False)]:
        with pytest.raises(ValueError):
            JointMuonConfig(**options)


def test_packet_source_keeps_the_direction_spread():
    """A packet of steps with ``direction_kappa`` keeps the spread of its own steps."""
    import lighthit as lh
    n = 5
    elements = lh.SpectralLightElements(
        np.zeros((n, 3)), np.tile([0.0, 0.0, 1.0], (n, 1)), np.ones(n), np.ones(n), np.zeros(n),
        np.ones(n), np.arange(n, dtype=float), np.arange(n, dtype=float) + 1.0, np.arange(n),
        np.zeros(n, int), 1.35, direction_kappa=np.arange(1.0, n + 1.0))
    packet = SourcePacket("primary", np.array([3, 1]), 0)
    np.testing.assert_array_equal(packet.source(elements).direction_kappa, [2.0, 4.0])
