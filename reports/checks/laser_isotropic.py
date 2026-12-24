"""How much light does an isotropic laser flash send to the array?

A flash of 10⁸ photons at 450 nm, 20 m from the centre of the array, shines
equally in all directions. The charge comes with all scatterings from the
laser table. `flash_charge` solves the same transport without the table, so
the two sums have to agree. The array has 288 optical modules (OMs) on eight
strings, and all OMs look down.
"""
import lighthit as lh


def check(report):
    laser = lh.IsotropicFlash.monochromatic(position_m=[20.0, 0.0, 0.0], photons=1e8, wavelength_nm=450.0)
    detector = report.laser_detector
    response = report.time("response with the table", lambda: detector.response(laser))
    solved_pe = report.time("charge without the table", lambda: detector.flash_charge(laser), repeats=0)
    report.light(response, source=laser, title="Laser flash, 450 nm", expected_pe=solved_pe.sum(),
                 tolerance_pe=1e-3 * solved_pe.sum())
