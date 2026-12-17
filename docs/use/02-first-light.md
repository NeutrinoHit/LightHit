# First light

An electron of 100 GeV starts in an array of 288 OMs. How much of its light
reaches each OM without scattering? This needs no tables, so it runs right
after the installation.

## The detector

```python
import lighthit as lh
from lighthit.examples import synthetic

model = synthetic.baikal_like_model(strings=8, modules=36, string_radius_m=60.0)
model.save("my-model.npz")
detector = lh.Detector(model)
print(detector.n_oms, model.medium.wavelength_nm, model.medium.absorption_per_m)
```

The model is the water together with the OMs. Here both are synthetic: eight
strings stand on a circle of 60 m, each with 36 OMs at steps of 15 m, and the
water absorbs and scatters light of 400 to 500 nm. The centre of the array is
the origin, $z$ points up and all lengths are in metres. The file
`my-model.npz` is the input of {doc}`the next chapter <03-tables>`.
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
mean over many such events. Here it is @FIRST_TOTAL@ pe in the whole array and
@FIRST_MAX@ pe in the brightest OM.

```python
import matplotlib.pyplot as plt

time_ns = light.time_origin_ns[brightest] + light.relative_time_edges_ns
plt.stairs(light.bins_pe[brightest], time_ns)
plt.xlabel("time after the start of the electron, ns")
plt.ylabel("photoelectrons per bin")
plt.savefig("first-light.png")
```

`bins_pe` splits the charge into time bins of 5 ns. Every OM has its own zero
of time, `time_origin_ns`; with it added, the bins stand on one clock.

## What is missing

Water also scatters light. For this electron the OMs receive @FULL_TOTAL@ pe in
all, so @SCATTERED_PERCENT@ % of the light arrives after scattering. That part
needs tables, which {doc}`the next chapter <03-tables>` prepares once for all
events.
