# How do I follow a 100 GeV muon?

```python
import os
import numpy as np
import lighthit as lh
from lighthit_g4 import Config, Primary, Simulation

detector = lh.Detector.open(threads=int(os.environ["NUMBA_NUM_THREADS"]))
array = detector.model.detector
clusters = array.identifiers["cluster_id"]
centre = array.positions_m[clusters == clusters.min()].mean(axis=0)
direction = np.array([0.3, -0.2, 0.93])
direction /= np.linalg.norm(direction)
side = np.cross(direction, [0.0, 0.0, 1.0])
side /= np.linalg.norm(side)
start = centre + 15.0 * side - 200.0 * direction
sim = Simulation(Config(center_m=tuple(centre), water_radius_m=700.0,
                        water_height_m=1400.0, seed=1))
muon = Primary(13, 100.0, tuple(start), tuple(direction))
event = sim.run([muon], seed=3, particles="all")
direct = detector.direct(event)
print(direct.charge_pe.sum(), direct.bins_pe.shape)
```

The muon crosses the first cluster: its track passes 15 m from the
centre of the cluster and starts 200 m before it.
`Primary` takes a PDG code, kinetic energy in GeV, position in metres
and direction. Keep `particles="all"` so LightHit can trace each secondary
back to its primary. Use a fresh Python process for each chapter and reuse
`sim` for further events in that process.

## What it looks like

```{viewer} muon
```

This muon has 1 TeV and crosses two clusters of the
{doc}`synthetic array <index>`.

## Direct light without tables

`direct` sums unscattered light (order 0) from the muon and its descendants.
It reads the model and needs no optical tables. On a MacBook Pro M4 Pro
with 24 GB of memory and 14 threads, the call above took 2.77 s the first
time and 0.29 s on repetition for all 1440 OMs, and gave 11.2
photoelectrons in total. Both calls used the same Geant4 event.
Compiling the routines with an empty Numba cache can take longer.

## Choose fewer OMs

```python
brightest = np.argsort(direct.charge_pe)[::-1][:10]
small = detector.subset(brightest)
sample = small.response(event)
print(brightest, sample.charge_pe)
```

This gives all scattering orders at the ten OMs with the largest direct
signal. Row `i` belongs to OM `brightest[i]` in the full array. Scattered
light can reach OMs that receive little direct light, so this selection
is useful for inspection only.

LightHit has no coarse muon bundle. The subset and the full array use the
same tables. If you have only the model, stay with `small.direct(event)`
until the tables are ready.

## All orders across the array

```python
response = detector.response(event)
print(response.active.sum(), response.charge_pe.sum())
print(response.bins_pe.shape)
```

For the muon above, the full calculation gave 82 active OMs and 18.5
expected photoelectrons in total, of which 11.2 are direct light. On the
same Mac with 14 threads it took 250 s the first time and 245 s on
repetition: a track through a cluster passes many OMs closely, and the
cost of the muon calculation grows with them.

The muon and {doc}`shower <06-shower>` calculations share one production bundle.
It occupied about 25 GB on the Mac. The cold Linux build took about
5 h 8 min with 48 workers, as recorded in the
{doc}`receiver bundle guide <../build-receiver-bundle>`.
See {doc}`the installation guide <01-install>` for the build command.

### How much do threads help?

Set `NUMBA_NUM_THREADS` before starting Python as described in
{doc}`the environment setup <02-environment>`.
The opening command passes the same count to `Detector.open`.
For example, run `export NUMBA_NUM_THREADS=14` in the shell to try
the last row. On Linux also set `OPENBLAS_NUM_THREADS=1`, which nearly halved
the time of a 1 TeV muon.

These times on the same Mac cover all 1440 OMs for the bundle's stored
100 GeV muon, a track that passes outside the clusters (12 active OMs). They measure the transport used by `detector.response`
with the charged steps and ancestry already available. The stored track
differs from the upward track above.

| Threads | First event | Warm median |
|---:|---:|---:|
| 1 | 37.805 s | 35.259 s |
| 4 | 29.738 s | 26.673 s |
| 14 | 29.037 s | 25.659 s |

For this track the warm calculation took **25.7 s** on 14 threads.
With four threads, order 0 alone took 6.30 ms for the nearest OM
and 7.21 ms for the nearest ten combined. Distance here is the minimum
distance to a step start.

The thread settings gave identical charges.
