"""How does the share of scattered light grow with distance?

Water scatters light about every 45 m at 450 nm, mostly forward. An OM near the
source sees direct light; far away most of the light has been scattered.
The figure shows the median share in rings of distance from an isotropic flash.
"""
import matplotlib.pyplot as plt
import numpy as np

import lighthit as lh
from report import ORDERS

#: Edges of the rings, m.
RINGS_M = np.arange(40.0, 281.0, 30.0)


def check(report):
    laser = lh.IsotropicFlash.monochromatic(position_m=[20.0, 0.0, 0.0], photons=1e8, wavelength_nm=450.0)
    detector = report.laser_detector
    response = detector.response(laser)
    charge_pe = response.charge_components_pe
    share = 100 * charge_pe / charge_pe.sum(axis=1, keepdims=True)
    distance_m = np.linalg.norm(detector.model.detector.positions_m - laser.position_m, axis=1)

    rings = [(low_m, high_m, share[(distance_m >= low_m) & (distance_m < high_m)])
             for low_m, high_m in zip(RINGS_M[:-1], RINGS_M[1:])]
    medians = np.array([np.median(inside, axis=0) for _, _, inside in rings if len(inside)])
    middles_m = np.array([(low_m + high_m) / 2 for low_m, high_m, inside in rings if len(inside)])
    report.table("Median share, %", ["distance, m", *ORDERS],
                 [[middle_m, *median] for middle_m, median in zip(middles_m, medians)])
    report.number("sum of the orders minus the charge", np.abs(charge_pe.sum(axis=1) - response.charge_pe).max(), unit="pe",
                  expected=0.0, tolerance=1e-9 * response.charge_pe.max())
    report.number("scattered twice or more, farthest ring", medians[-1, 2], unit="%")

    figure, axes = plt.subplots()
    for order, label in enumerate(ORDERS):
        axes.plot(middles_m, medians[:, order], "o-", label=label)
    axes.set(xlabel="distance from the flash, m", ylabel="median share of the charge, %", ylim=(0, 100))
    axes.legend()
    report.figure("Shares against distance", figure, caption="The three shares of one ring add up to about 100 %.")
