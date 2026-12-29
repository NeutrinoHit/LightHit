# A muon

```{viewer} muon
```

This muon of 1 TeV crosses two clusters of the {doc}`array in the windows <index>`.

## The event

```python
import numpy as np
import lighthit as lh
from lighthit_g4 import Config, Primary, Simulation

direction = np.array([0.30, -0.20, 0.93])
direction /= np.linalg.norm(direction)
start = np.array([15.0, 0.0, 0.0]) - 250.0 * direction
sim = Simulation(Config(water_radius_m=300.0, water_height_m=800.0))
muon = Primary(13, 100.0, tuple(start), tuple(direction))
event = sim.run([muon], seed=3, particles="all")
```

The muon of 100 GeV starts 250 m before the array and passes 15 m from its
centre. Geant4 also makes the electrons and photons that the muon knocks out
on its way. Their light belongs to the event, so keep `particles="all"`: with
the full list of particles LightHit knows which of them descend from the muon.

## Its light

```python
detector = lh.Detector.open()
direct = detector.direct(event)
response = detector.response(event)
print(direct.charge_pe.sum(), response.charge_pe.sum(), response.active.sum())
```

The array receives {{ "%.1f" % ch05.direct_pe }} pe directly and {{ "%.1f" % ch05.total_pe }} pe in all;
{{ ch05.active }} OMs are active. The direct light alone takes
1.0 s, the whole calculation 79 s on 30 threads of an Intel Xeon Gold 5218
(LightHit 0.4.0a7), after a first call that compiles the routines.

The time grows with the number of OMs close to the track. To look at a few of
them, calculate only those:

```python
brightest = np.argsort(direct.charge_pe)[::-1][:10]
sample = detector.subset(brightest).response(event)
print(np.abs(sample.charge_pe / response.charge_pe[brightest] - 1).max())
```

Row `i` of `sample` belongs to OM `brightest[i]` of the array. The charges are the same
as in the full calculation.

A muon born with less than 50 GeV goes through {doc}`the shower calculation <06-shower>`:
it stops in the array, bends on the way, and there the shower calculation is
both faster and more accurate. `response` chooses by itself.

## Threads

LightHit takes all cores. `NUMBA_NUM_THREADS`, set before Python starts,
changes the number:

```sh
export NUMBA_NUM_THREADS=4
export OPENBLAS_NUM_THREADS=1
```

Set the second variable on Linux in any case. The matrix library of NumPy has
threads of its own there, and without it both sets of threads wait for each
other. The charges do not depend on the number of threads.
