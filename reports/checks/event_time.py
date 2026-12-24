"""How long does one event take, step by step?

The source is the electron of 1 TeV. Opening the detector reads the model. The
first response also reads the tables, and later ones reuse them. The last two
rows are the direct light alone and an event in which only ten OMs matter.
"""
import numpy as np

import lighthit as lh


def check(report):
    event = report.event("electron", vertex_m=[30.0, 0.0, 0.0], direction=[0.30, -0.20, 0.93])
    report.time("open the detector", lh.Detector.open)
    response = report.time("full response, all OMs", lambda: report.detector.response(event))
    report.time("direct light, all OMs", lambda: report.detector.direct(event))
    brightest = report.detector.subset(np.argsort(response.charge_pe)[-10:])
    few = report.time("full response, the ten brightest OMs", lambda: brightest.response(event))
    whole_pe = np.sort(response.charge_pe)[-10:].sum()
    report.number("ten OMs alone against the whole array", few.charge_pe.sum(), unit="pe", expected=whole_pe,
                  tolerance=1e-6 * whole_pe)
    report.number("light elements of the shower", sum(len(part.source) for part in report.detector.components(event)))
