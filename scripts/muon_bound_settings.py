r"""Three settings of the muon tables and bounds that need no tables to be measured.

``looks``
    The ten looks of the atlases are picked from candidates by a pivoted QR
    (:func:`lighthit.muon.track_first_atlas.orientation_nodes`,
    :func:`lighthit.muon.track_ge2_primitive.orientation_basis_looks`). Printed is
    the condition number of their matrix for sets of candidates: it multiplies the
    round-off of the table when a look is put together from the ten.
``rectangles``
    The left-rectangle bound of
    :func:`lighthit.muon.track_first_bounds.yukawa_convolution_upper` over the
    integral itself, for :math:`N` rectangles, at impacts of 3-300 m and the
    attenuations of deep lake water; beside it the closed bound that the route uses.
``crossing``
    The round-off of the angle :math:`\delta` between a cone and a sphere, that
    ``CONE_CROSSING_RAD`` has to exceed.

    PYTHONPATH=src python scripts/muon_bound_settings.py
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad
from scipy.special import k0

from lighthit.muon import track_first_atlas as first
from lighthit.muon import track_first_bounds as bounds
from lighthit.muon import track_ge2_primitive as ge2

#: Attenuations, 1/m, of the two flights: between 20 m and 50 m of attenuation length.
EXTINCTIONS_PER_M = ((0.05, 0.05), (0.05, 0.02), (0.1, 0.02))
IMPACTS_M = (3.0, 30.0, 100.0, 300.0)


def looks() -> None:
    """Condition numbers over the candidate sets."""
    print("order 1: radii, azimuths, condition number")
    default = first.CANDIDATE_RADII, first.CANDIDATE_AZIMUTHS
    sets = [default, ((1.0, 0.5), 24), ((1.0, 0.75, 0.5, 0.25), 24), (tuple(np.linspace(1, 0.05, 20)), 24),
            (default[0], 12), (default[0], 96), (tuple(np.linspace(1, 0.05, 20)), 96)]
    for radii, azimuths in sets:
        first.CANDIDATE_RADII, first.CANDIDATE_AZIMUTHS = radii, azimuths
        shown = ", ".join(f"{r:g}" for r in radii) if len(radii) < 6 else f"{len(radii)} radii"
        print(f"  {shown:24} {azimuths:4d} {np.linalg.cond(first.orientation_nodes().matrix):8.2f}")
    first.CANDIDATE_RADII, first.CANDIDATE_AZIMUTHS = default
    print("order >= 2: cosines, azimuths, condition number")
    default = ge2.CANDIDATE_COSINES, ge2.CANDIDATE_AZIMUTHS
    for cosines, azimuths in (default, (11, 13), (41, 49), (81, 97)):
        ge2.CANDIDATE_COSINES, ge2.CANDIDATE_AZIMUTHS = cosines, azimuths
        print(f"  {cosines:4d} {azimuths:4d} {np.linalg.cond(ge2.look_polynomials(ge2.orientation_basis_looks())):8.2f}")
    ge2.CANDIDATE_COSINES, ge2.CANDIDATE_AZIMUTHS = default


def rectangles() -> None:
    """Bound over integral, the largest over impacts and attenuations."""
    numbers = (8, 16, 32, 64, 128)
    print("bound over integral: impact, m; attenuations, 1/m; N =", *numbers, "; closed bound")
    for impact_m in IMPACTS_M:
        for one, two in EXTINCTIONS_PER_M:
            exact = 4 * quad(lambda t: k0(impact_m * np.hypot(one * np.sin(t), two * np.cos(t))), 0, np.pi / 2,
                             epsabs=0, epsrel=1e-10)[0]
            ratios = [float(bounds.yukawa_convolution_upper(impact_m, one, two, nodes=n)) / exact for n in numbers]
            closed = float(bounds.yukawa_convolution_elementary_upper(impact_m, one, two)) / exact
            print(f"  {impact_m:5g} {one:5g} {two:5g} ", *(f"{r:7.3f}" for r in ratios), f"{closed:9.3f}")


def crossing() -> None:
    """Round-off of the difference of two angles."""
    print(f"crossing: DELTA_ROUNDOFF_RAD {bounds.DELTA_ROUNDOFF_RAD:.1e}, CONE_CROSSING_RAD {bounds.CONE_CROSSING_RAD:.0e}")


if __name__ == "__main__":
    looks()
    rectangles()
    crossing()
