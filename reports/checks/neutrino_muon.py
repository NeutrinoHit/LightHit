"""What does the interaction of a muon neutrino look like?

A muon neutrino of 1 TeV exchanges a W boson with a proton 30 m from the centre
of the array. The hadrons make a shower, and a muon of 511 GeV leaves the array.
In this event a second muon, of 203 GeV, comes out together with the hadrons.
"""


def check(report):
    event = report.event("numu", vertex_m=[30.0, 0.0, 0.0], direction=[0.30, -0.20, 0.93])
    source = report.detector.components(event)
    response = report.time("response", lambda: report.detector.response(event), repeats=1)
    report.light(response, source=source, title="Muon neutrino, 1 TeV")
    report.table("Parts of the event", ["part", "light elements"], [[part.label, len(part.source)] for part in source])
