"""At which angle does a shower shine?

The first line is the question: it becomes the title of the page. Here, write
what you compute and what a good answer looks like: Cherenkov light leaves a
fast particle at the angle arccos(1/n), 41.7 degrees for n = 1.339.
"""
import matplotlib.pyplot as plt
import numpy as np

import lighthit as lh
from lighthit.examples import synthetic


def check(report):
    # 288 synthetic OMs. Direct light needs no tables; `report.detector` brings them for all the light.
    detector = lh.Detector(synthetic.baikal_like_model(strings=8, modules=36, string_radius_m=60.0))
    place = lh.SourcePose(position_m=[30.0, 0.0, 0.0], direction=[0.30, -0.20, 0.93])
    shower = lh.SyntheticShower.gaussian(place, charged_track_length_m=500.0)
    light = report.time("direct light", lambda: detector.direct(shower.elements))

    to_om = detector.model.detector.positions_m - place.position_m
    distance_m = np.linalg.norm(to_om, axis=1)
    angle_deg = np.degrees(np.arccos(to_om @ place.direction / distance_m))
    brightest = np.argmax(light.charge_pe)

    # A number passes when it is within the tolerance of what you expect.
    report.number("angle of the brightest OM", angle_deg[brightest], unit="degrees", expected=41.7, tolerance=6.0)
    report.table("The brightest OM", ["what", "value"], [["charge, pe", light.charge_pe[brightest]],
                                                         ["distance, m", distance_m[brightest]]])

    figure, axes = plt.subplots()
    axes.plot(angle_deg, light.charge_pe, "o")
    axes.set(xlabel="angle to the shower, degrees", ylabel="photoelectrons")
    report.figure("Charge against angle", figure, caption="Every point is one OM.")
