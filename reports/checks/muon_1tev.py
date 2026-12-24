"""How much light does a muon of 1 TeV leave along its track?

The muon starts below the lowest OMs and passes 14 m from the centre. On its way it
knocks out electrons and photons, and their light belongs to the event.
"""


def check(report):
    event = report.event("muon", vertex_m=[-72.2, 58.1, -270.4], direction=[0.30, -0.20, 0.93])
    source = report.detector.components(event)
    response = report.time("response", lambda: report.detector.response(event), repeats=1)
    report.light(response, source=source, title="Muon, 1 TeV")
    report.table("Parts of the event", ["part", "light elements"], [[part.label, len(part.source)] for part in source])
