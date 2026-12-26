r"""The path scale of the order-1 tables against the light itself.

The nodes of path of every row lie at :math:`S_k = r - R + w\sinh u_k` with
:math:`u_k` uniform and the scale (:func:`lighthit._receiver_first_lookup.path_width`)

.. math:: w = R + \frac r2|\sin\theta|\frac{1 - |g|}{1 + |g|} + \frac r4(1 - \cos\theta) .

It serves the tables when it is of the size of the excess path of the light.
For pencils at :math:`r` = 3-100 m and :math:`\theta` = 0.1-3 rad in the synthetic
water the script takes the direct profile
(:func:`lighthit.receiver_first.first_entry_profile`) and prints

* the median excess path :math:`S_{1/2} - (r - R)` of the detected light and its
  ratio to :math:`w`;
* the largest error, relative to the charge, of the cumulative light read
  linearly in :math:`u` between ``NODES`` nodes, with :math:`w` multiplied by 1/16 to 16.

    PYTHONPATH=src python scripts/order1_path_scale.py
"""
from __future__ import annotations

import numpy as np

from lighthit._receiver_first_lookup import path_width
from lighthit.medium import synthetic_medium
from lighthit.receiver import SphereSurface
from lighthit.receiver_first import first_entry_profile

WATER = synthetic_medium()
RADIUS_M = 0.216
#: Nodes of the fine grid of the glass tables.
NODES = 513
FACTORS = (1 / 16, 1 / 4, 1 / 2, 1, 2, 4, 16)
DISTANCES_M = (3.0, 10.0, 30.0, 100.0)
ANGLES_RAD = (0.1, 0.5, 1.5, 3.0)


def main() -> None:
    print(f"{'r, m':>5} {'theta':>5} {'median, m':>9} {'w, m':>7} {'ratio':>6}  error of {NODES} nodes with w times "
          + " ".join(f"{f:g}" for f in FACTORS))
    worst = np.zeros(len(FACTORS))
    for r in DISTANCES_M:
        for theta in ANGLES_RAD:
            front = r - RADIUS_M
            end = r + 40 / WATER.extinction_per_m
            profile = first_entry_profile(SphereSurface(RADIUS_M), distance_m=r, direction_cosine=np.cos(theta),
                                          g=WATER.g, max_path_m=end)
            path = np.asarray(profile.path_m)
            steps = np.diff(np.asarray(profile.cumulative_m_inv)[:, 0])
            light = np.concatenate(([0.0], np.cumsum(steps * np.exp(-WATER.extinction_per_m * (path[1:] + path[:-1]) / 2))))
            light /= light[-1]
            median = np.interp(0.5, light, path) - front
            w = path_width(r, theta, RADIUS_M, WATER.g)
            errors = []
            for factor in FACTORS:
                u = np.arcsinh((path - front) / (factor * w))
                nodes = np.linspace(0, u[-1], NODES)
                errors.append(np.max(np.abs(np.interp(u, nodes, np.interp(nodes, u, light)) - light)))
            worst = np.maximum(worst, errors)
            print(f"{r:5g} {theta:5g} {median:9.3f} {w:7.3f} {median / w:6.2f}  " + " ".join(f"{e:8.1e}" for e in errors))
    print(f"{'largest':>37}  " + " ".join(f"{e:8.1e}" for e in worst))


if __name__ == "__main__":
    main()
