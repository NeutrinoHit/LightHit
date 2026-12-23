"""Shower light transport.

Why
---
``ShowerTransport(kernel)(source)`` returns the expected photoelectrons of
every OM for a G4 shower (no dominant muon): exact continuous-spectrum direct
light, band-fused grouped first scattering, and the axial shower basis on
band-folded RTE kernels for multiple scattering. Prepared tables are found
through ``shower-data.json`` (or the muon manifest) next to the RTE cache;
see :mod:`lighthit.shower.data`.

Notation
--------
``source`` supplies charged steps or streamed emission cells. The response
contains the bin charges in pe on each OM's own clock, in ns.

Method
------
:mod:`lighthit.shower.api` follows the light through orders 0, 1 and >=2.
:mod:`lighthit.shower.data` finds the prepared transport tables.
"""
from ..readout import FREQUENCIES_PER_NS, READOUT_PER_NS
from .api import ShowerConfig, ShowerTransport, shower_kernel, transport_shower
from .data import ShowerData

__all__ = ["ShowerTransport", "ShowerConfig", "ShowerData", "transport_shower",
           "shower_kernel", "FREQUENCIES_PER_NS", "READOUT_PER_NS"]
