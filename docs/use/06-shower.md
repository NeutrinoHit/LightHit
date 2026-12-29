# A shower

```{viewer} electron
```

This electron of 1 TeV starts in the {doc}`array in the windows <index>`.

Electrons, photons and hadrons end in a shower a few metres long. The electron
of {doc}`03-tables` was one; here are three particles of the same energy at the
same place.

```python
import lighthit as lh
from lighthit_g4 import Config, Primary, Simulation

detector = lh.Detector.open()
sim = Simulation(Config(water_radius_m=300.0, water_height_m=800.0))
for name, code in {"electron": 11, "photon": 22, "pion": 211}.items():
    particle = Primary(code, 100.0, (30.0, 0.0, 0.0), (0.30, -0.20, 0.93))
    event = sim.run([particle], seed=3, particles="all")
    response = detector.response(event)
    print(name, response.charge_pe.sum(), response.active.sum())
```

| Particle, 100 GeV | pe in the array | Active OMs |
|---|---:|---:|
| electron | {{ "%.1f" % ch06.electron_pe }} | {{ "%.0f" % ch06.electron_active }} |
| photon | {{ "%.1f" % ch06.photon_pe }} | {{ "%.0f" % ch06.photon_active }} |
| charged pion | {{ "%.1f" % ch06.pion_pe }} | {{ "%.0f" % ch06.pion_active }} |

A hadronic shower gives less light: part of its energy goes into neutrons,
nuclear binding and slow particles that emit nothing. One event is one random
history; repeat `sim.run` with other seeds to see the spread.

A shower took 12 to 17 s on 30 threads of an Intel Xeon Gold 5218 (LightHit 0.4.0a7).

## Save the result

```python
response.save("pion.npz")
page = lh.write_event_viewer(
    lh.viewer_payload(response, source=detector.components(event)), "pion.html")
print(page)
```
