"""Do the time bins of an OM add up to its charge?

The charge of an optical module (OM) holds the light of all times, and the bins
cover the 800 ns around its arrival. Their sum has to give the charge up to
the light that comes later. The source is a small synthetic shower.
"""
import matplotlib.pyplot as plt
import numpy as np

import lighthit as lh


def check(report):
    pose = lh.SourcePose(position_m=[30.0, 0.0, 0.0], direction=[0.30, -0.20, 0.93])
    shower = lh.SyntheticShower.gaussian(pose, charged_track_length_m=500.0)
    response = report.detector.response(shower.elements)
    active = response.active
    charge_pe = response.charge_pe[active]
    lost = 1 - response.bins_pe[active].sum(axis=1) / charge_pe

    report.number("charge outside the bins, whole array", 100 * (lost @ charge_pe) / charge_pe.sum(), unit="%",
                  expected=0.0, tolerance=1.0)
    report.number("largest share lost by an active OM", 100 * np.abs(lost).max(), unit="%")

    figure, axes = plt.subplots()
    axes.semilogx(charge_pe, 100 * lost, "o")
    axes.set(xlabel="charge of the OM, pe", ylabel="charge outside the bins, %")
    report.figure("What the bins miss", figure, caption="Every point is one active OM.")
