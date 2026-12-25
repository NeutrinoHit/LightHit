# First light

An electron of 100 GeV starts in an array of 288 OMs. How much of its light
reaches each OM without scattering? This needs no tables, so it runs right
after the installation.

## The detector

```python
import lighthit as lh

model = lh.baikal_model()
model.save("baikal-2021.npz")
detector = lh.Detector(model)
print(detector.n_oms, model.medium.wavelength_nm, model.medium.absorption_per_m)
```

The model is the water together with the OMs. `lh.baikal_model()` gives one
cluster of Baikal-GVD: a string in the centre and seven around it on a circle of
60 m, each with 36 OMs at steps of 15 m. The water and the OMs are those of
the season of 2021, for light of 350 to 600 nm; the model is called
`baikal-2021`, and a later measurement of the water will have another name. The
centre of the array is the origin, $z$ points up and all lengths are in metres.
The model is the default: `lh.Detector()` gives the same detector. The file
`baikal-2021.npz` is the input of {doc}`the next chapter <03-tables>`.
{doc}`09-your-detector` shows how to describe your own instrument.

## The electron

```python
from lighthit_g4 import Config, Primary, Simulation

sim = Simulation(Config(water_radius_m=300.0, water_height_m=800.0))
electron = Primary(11, 100.0, (30.0, 0.0, 0.0), (0.30, -0.20, 0.93))
event = sim.run([electron], seed=3, particles="all")
print(len(event.tracks), "steps of charged particles")
```

A `Primary` is a particle by its PDG code, kinetic energy in GeV, position and
direction. Geant4 follows it and every secondary through the water. The result
is a list of short straight steps; each charged step faster than light in
water emits Cherenkov light.

## The light

```python
light = detector.direct(event)
brightest = light.charge_pe.argmax()
print(light.charge_pe.sum(), "pe in all OMs")
print(light.charge_pe[brightest], "pe in OM", brightest)
```

`charge_pe` holds the expected number of photoelectrons (pe) of every OM: the
mean over many repetitions of the light of these same steps. Here it is
{{ "%.1f" % ch02.direct_pe }} pe in the whole array and {{ "%.2f" % ch02.brightest_pe }} pe in the brightest OM.

When does the light arrive? `bins_pe` splits the charge into time bins of 5 ns.
Every OM has its own zero of time, `time_origin_ns`; with it added, all bins
stand on one clock that starts with the electron.

```python
import matplotlib.pyplot as plt

string = model.detector.identifiers["string_id"] == 0
z_m = model.detector.positions_m[string, 2]
charge = light.charge_pe[string]
bin_start_ns = light.relative_time_edges_ns[light.bins_pe[string].argmax(axis=1)]
lit = charge > 1e-3
plt.scatter((light.time_origin_ns[string] + bin_start_ns)[lit], z_m[lit],
            s=20 + 100 * charge[lit], c="tab:blue")
plt.xlabel("arrival time, ns")
plt.ylabel("height of the OM, m")
plt.savefig("first-light.png")
```

```{figure} ../figures/use/first-light.png
:width: 75%

The central string, 30 m from the electron. Each dot is an OM; its area grows with the
charge. The OMs closest in height see the light first. The string is brightest
above the electron, which flies upwards: Cherenkov light goes forward.
```

## What is missing

Water also scatters light. For this electron the OMs receive
{{ "%.1f" % ch03.total_pe }} pe in all, so {{ "%.0f" % ch03.scattered_percent }} % of the light arrives after scattering. That part
needs tables, which {doc}`the next chapter <03-tables>` prepares once for all
events.
