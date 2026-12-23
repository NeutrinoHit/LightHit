"""Muon light transport.

``MuonTransport(kernel)(source, ancestry, primary_uid=uid)`` returns the
expected photoelectrons of every OM for a G4 muon event. The prepared tables
are described by ``muon-data.json`` (see :mod:`lighthit.muon.data`). Direct
light uses the original steps. The primary and secondary families share the
optical modules' time zeros for scattered light. See docs/muon-route.md.
"""
from ..readout import FREQUENCIES_PER_NS, READOUT_PER_NS
from .api import MuonTransport, muon_kernel, transport_muon
from .data import MuonData, write_manifest
from .joint_muon import JointMuonConfig
from .preview import independent_preview

MuonConfig = JointMuonConfig

__all__ = ["MuonTransport", "MuonData", "MuonConfig", "JointMuonConfig", "transport_muon",
           "muon_kernel", "independent_preview", "write_manifest",
           "FREQUENCIES_PER_NS", "READOUT_PER_NS"]
