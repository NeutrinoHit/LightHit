"""How much light does a laser of 450 nm send to the array?

The first line is the question: it becomes the title of the page. Here, write
what you compute and what a good answer looks like.
"""
import matplotlib.pyplot as plt
import numpy as np

import lighthit as lh


def check(report):
    laser = lh.IsotropicFlash.monochromatic(position_m=[20.0, 0.0, 0.0], photons=1e8, wavelength_nm=450.0)

    # The detector of LIGHTHIT_DATA. A few OMs are enough for a first try.
    detector = report.detector.subset(np.arange(0, 288, 12))
    charge_pe = report.time("charge of 24 OMs", lambda: detector.flash_charge(laser), repeats=1)

    # A number passes when it is within the tolerance of what you expect.
    report.number("brightest OM", charge_pe.max(), unit="pe", expected=10.0, tolerance=10.0)
    report.table("Two sums", ["what", "charge, pe"], [["24 OMs", charge_pe.sum()], ["largest", charge_pe.max()]])

    distance_m = np.linalg.norm(detector.model.detector.positions_m - laser.position_m, axis=1)
    figure, axes = plt.subplots()
    axes.semilogy(distance_m, charge_pe, "o")
    axes.set(xlabel="distance from the laser, m", ylabel="photoelectrons")
    report.figure("Charge against distance", figure, caption="Every point is one OM.")
