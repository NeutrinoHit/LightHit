"""How much light does an electron of 1 TeV send to the array?

The electron starts 30 m from the centre of the array. Its shower is a few metres
long and holds about a million charged steps of Geant4. The light grows with the
energy: compare it with the electron of 100 GeV.
"""


def check(report):
    event = report.event("electron", vertex_m=[30.0, 0.0, 0.0], direction=[0.30, -0.20, 0.93])
    source = report.detector.components(event)
    response = report.time("response", lambda: report.detector.response(event), repeats=1)
    report.light(response, source=source, title="Electron, 1 TeV")
    report.table("Parts of the event", ["part", "light elements"], [[part.label, len(part.source)] for part in source])
