"""How much light does an electron of 100 GeV send to the array?

The electron starts 30 m from the centre of the array. Geant4 follows its
shower in water (package lighthit-g4), and LightHit computes the light in all
288 OMs with all scatterings. The book uses the same electron in its first
chapters.
"""


def check(report):
    try:
        from lighthit_g4 import Config, Primary, Simulation
    except ImportError:
        report.missing("The package lighthit-g4: python -m pip install --pre lighthit-g4")
    simulation = Simulation(Config(water_radius_m=300.0, water_height_m=800.0))
    electron = Primary(11, 100.0, (30.0, 0.0, 0.0), (0.30, -0.20, 0.93))
    event = simulation.run([electron], seed=3, particles="all")

    response = report.time("response", lambda: report.detector.response(event))
    report.light(response, source=report.detector.components(event), title="Electron, 100 GeV")
