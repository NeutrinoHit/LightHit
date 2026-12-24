"""What does the interaction of a tau neutrino look like?

A tau neutrino of 1 TeV exchanges a W boson with a proton 30 m from the centre of
the array. In this event the tau flies 1.7 cm and decays to a pion, so its
light joins the shower of the hadrons.
"""


def check(report):
    event = report.event("nutau", vertex_m=[30.0, 0.0, 0.0], direction=[0.30, -0.20, 0.93])
    source = report.detector.components(event)
    response = report.time("response", lambda: report.detector.response(event), repeats=1)
    report.light(response, source=source, title="Tau neutrino, 1 TeV")
    report.table("Parts of the event", ["part", "light elements"], [[part.label, len(part.source)] for part in source])
