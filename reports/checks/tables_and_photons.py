"""Do the tables agree with single photons followed one by one?

A Monte Carlo sends photons from an isotropic flash through the same water and
counts those that enter an OM. It shares no code with the solver of the tables.
Two orders are compared, light scattered once and light scattered twice or
more, for an OM that looks at the flash and one that looks away. A ratio passes
when it differs from one by less than three statistical errors and 1 %.

The distances up to 250 m decide. Farther away a flash of 10⁸ photons leaves
about 10⁻⁸ photoelectrons or less in an OM, and the light scattered once, a few
percent of that, sinks below the numerical error of the tables. These points are shown as well.
"""
import sys

import matplotlib.pyplot as plt
import numpy as np

from lighthit._flash_receiver import first_entry_contraction
from report import ROOT, SERIES

sys.path.append(str(ROOT / "scripts"))
import flash_tables_mc as photons  # noqa: E402

#: Photons per batch of the near and the far estimate, a fifth of those of scripts/flash_tables_mc.py.
NEAR_PHOTONS = 80_000
FAR_PHOTONS = 12_000
WAVELENGTH_NM = 450.0
#: Largest distance at which a ratio must pass, m.
CHECKED_M = 250.0
LOOKS = {"looks at the flash": 1.0, "looks away": -1.0}


def check(report):
    detector = report.detector
    table = photons.nearest_table(detector.data, WAVELENGTH_NM)
    medium = table.medium
    glass_m = table.receiver_contract["radius_m"]
    harmonics = photons.om_alpha(detector.data, table.table.acceptance_degree)
    acceptance = photons.acceptance_polynomial(harmonics)
    optics = (medium.scattering_per_m, medium.absorption_per_m, medium.g)

    # Mean and error of the Monte Carlo: (distance, order, look).
    near = [photons.mean_and_error(photons.near_spheres(NEAR_PHOTONS, *optics, acceptance,
                                                        photons.sphere_centres(radius_m), radius_m, glass_m))
            for radius_m in photons.NEAR_M]
    batches = photons.far_shells(FAR_PHOTONS, *optics, medium.speed_m_per_ns, acceptance,
                                 np.array(photons.FAR_M), glass_m)
    far_mean, far_error = photons.mean_and_error(batches.sum(axis=-1))
    mean = np.concatenate(([item[0] for item in near], far_mean))
    error = np.concatenate(([item[1] for item in near], far_error))
    radii_m = np.array([*photons.NEAR_M, *photons.FAR_M])

    figure, panels = plt.subplots(2, 1, figsize=(6.2, 7.0), sharex=True)
    rows = []
    for side, (words, look) in enumerate(LOOKS.items()):
        solved = np.array([first_entry_contraction(table, [radius_m], [look], harmonics)[0, 0].real for radius_m in radii_m])
        for order, label in enumerate(("scattered once", "twice or more")):
            ratio = solved[:, order] / mean[:, order, side]
            sigma = error[:, order, side] / mean[:, order, side]
            # The worst point of a curve speaks for all: its distance from one in units of the allowance.
            excess = np.abs(ratio - 1) / (3 * sigma + 0.01)
            checked = radii_m <= CHECKED_M
            report.number(f"{words}, {label}: worst deviation / allowed", excess[checked].max(), expected=0.0, tolerance=1.0)
            report.number(f"{words}, {label}: the same beyond {CHECKED_M:.0f} m", excess[~checked].max())
            panels[side].errorbar(radii_m, ratio, sigma, fmt="o-", color=SERIES[order + 1], label=label)
            rows += [[f"{words}, {label}", radius_m, value, spread] for radius_m, value, spread in zip(radii_m, ratio, sigma)]
        panels[side].set(xscale="log", ylabel="table / Monte Carlo", title=f"The OM {words}")
    panels[1].set_xlabel("distance, m")
    panels[0].legend()
    report.figure("Tables over Monte Carlo", figure, caption="Bars are one statistical error of the Monte Carlo.")
    report.table("All points", ["OM and light", "distance, m", "table / Monte Carlo", "error"], rows)
