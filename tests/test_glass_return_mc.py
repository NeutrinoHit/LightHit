"""The photon Monte Carlo of the light that returns to the glass (``scripts/glass_return_mc.py``)."""
import runpy
from pathlib import Path

import numpy as np

from lighthit.directional import CouplingTable
from lighthit.medium import Medium
from lighthit.receiver_vertex import ReceiverVertexConfig, first_return

SCRIPT = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "glass_return_mc.py"))


def test_photons_return_after_one_scattering_as_the_geometry_says():
    mus, mua, g = SCRIPT["WATERS"][2]       # the strongest scattering, the smallest error
    batches = SCRIPT["returned"](5000, mus, mua, g, SCRIPT["RADIUS_M"]) / (4 * np.pi * SCRIPT["RADIUS_M"] ** 2)
    water = Medium(scattering_per_m=mus, absorption_per_m=mua, g=g, group_index=1.37, wavelength_nm=450.,
                   provenance="synthetic")
    expected = first_return(0., water, glass_radius_m=SCRIPT["RADIUS_M"], velocity_degree=2,
                            table=CouplingTable.build(source_degree=2, acceptance_degree=0),
                            config=ReceiverVertexConfig())[0, 0].real
    once = batches[:, 0]
    assert abs(once.mean() - expected) < 4 * SCRIPT["error"](once)
    # the return after more scatterings is the smaller one
    assert 0 < batches[:, 1:].sum(axis=1).mean() < .5 * once.mean()
