"""How does a diffuser change the light of the laser?

The laser of 10⁸ photons at 450 nm shines upwards through a diffuser: bright
along its axis, dark behind it. The OMs look down, so those above the laser see
the bright side. The response comes from a laser table with the harmonics of
the source, and its sum has to agree with `flash_charge`, which solves the
transport without the table.
"""
import matplotlib.pyplot as plt
import numpy as np

import lighthit as lh

#: Brightness of the diffuser, relative, against the angle to its axis, degrees.
ANGLE_DEG = [0, 20, 40, 60, 80, 180]
BRIGHTNESS = [1.0, 0.97, 0.80, 0.45, 0.08, 0.0]


def check(report):
    place = dict(position_m=[20.0, 0.0, 0.0], photons=1e8, wavelength_nm=450.0)
    laser = lh.DirectedFlash(**place, axis=[0.0, 0.0, 1.0],
                             emission=lh.EmissionTable(angle_deg=ANGLE_DEG, relative=BRIGHTNESS))
    isotropic = lh.IsotropicFlash.monochromatic(**place)
    detector = report.laser_detector
    try:
        response = report.time("response with the table", lambda: detector.response(laser))
    except ValueError as problem:
        report.missing(f"A laser table built with --source-degree 64. LightHit says: {problem}")
    solved_pe = report.time("charge without the table", lambda: detector.flash_charge(laser), repeats=0)
    report.light(response, source=laser, title="Laser with a diffuser, 450 nm", expected_pe=solved_pe.sum(),
                 tolerance_pe=1e-3 * solved_pe.sum())

    ratio = response.charge_pe / detector.response(isotropic).charge_pe
    height_m = detector.model.detector.positions_m[:, 2]
    figure, axes = plt.subplots()
    axes.plot(ratio, height_m, "o")
    axes.set(xlabel="charge with the diffuser / isotropic charge", ylabel="height above the laser, m")
    report.figure("Against an isotropic flash", figure, caption="Every point is one OM. Below the laser only scattered light is left.")
    report.number("OMs that gain light", np.sum(ratio > 1))
