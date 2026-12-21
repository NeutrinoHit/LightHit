"""Every figure of the muon secondaries draws on a small synthetic input."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from lighthit.figures import muon_secondaries as figures
from lighthit.muon.halo_line import compile_halo_line, halo_steps
from lighthit.muon.joint_source import compile_joint_source
from lighthit.muon.muon_packets import example_muon_event, muon_axis, partition_muon


def test_every_step_draws():
    event, ancestry = example_muon_event()
    packets = partition_muon(event, ancestry, primary_uid=1)
    muon = muon_axis(event, 1)
    joint = compile_joint_source(event.subset(event.uid >= 5), [400.0, 500.0], [1.35, 1.34], z_step_m=0.5,
                                 mu_step=np.inf, tau_step_ns=0.5, transverse_step_m=np.inf, degree=6,
                                 azimuthal_degree=2)
    line = compile_halo_line(event, halo_steps(packets, 10.), primary_uid=1,
                             tables=dict(phase_index=[1.35], s0w=[1.], s2w=[0.]))
    charge = np.array([[1.0, 2.0], [0.1, 0.3], [0.01, 0.0], [0.02, 0.05]])
    drawn = [
        figures.packets_along_track(event, packets, muon),
        figures.packet_delays(event, packets, muon),
        figures.order1_per_packet(packets[1:], charge),
        figures.order1_sum_over_packets(charge, charge.sum(0)),
        figures.halo_light(line),
        figures.halo_against_steps(np.array([5., 12.]), charge[:2], charge[:2, 0], charge[:2, 1]),
        figures.joint_source_cells(joint, band=1),
        figures.joint_source_moments(joint),
    ]
    assert all(len(f.axes) >= 1 for f in drawn)
