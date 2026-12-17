# How do I calculate a 10 GeV electron shower?

```python
import os
import numpy as np
import lighthit as lh
from lighthit_g4 import Config, Primary, Simulation

detector = lh.Detector.open(threads=int(os.environ["NUMBA_NUM_THREADS"]))
array = detector.model.detector
clusters = array.identifiers["cluster_id"]
vertex = array.positions_m[clusters == clusters.min()].mean(axis=0)
direction = np.array([0.3, -0.2, 0.93])
direction /= np.linalg.norm(direction)
sim = Simulation(Config(center_m=tuple(vertex)))
electron = Primary(11, 10.0, tuple(vertex), tuple(direction))
event = sim.run([electron], seed=41, particles="all")
nearest = np.argsort(np.linalg.norm(array.positions_m - vertex, axis=1))
small = detector.subset(nearest[:10])
direct = small.direct(event)
print(direct.charge_pe)
```

This electron starts at the centre of the first cluster in the runtime
bundle. Geant4 follows the cascade in water. LightHit treats its charged
steps as one shower. The vertex shower in {doc}`the neutrino examples <07-neutrinos>` follows
the same route.

## What it looks like

```{viewer} electron
```

This electron has 1 TeV and starts in the {doc}`synthetic array <index>`.

## Direct light without tables

The ten numbers are expected photoelectrons from order 0, in order of
distance from the vertex. To inspect the closest OM alone, use
`detector.subset(nearest[:1]).direct(event)`.

On a MacBook Pro M4 Pro with 24 GB of memory, generating the event took
0.1252 s after Geant4 initialisation. With the steps converted to light
elements, the warm direct calculation took 8.86 ms for one OM and
14.32 ms for ten OMs together on four threads. That test ranked OMs by
distance to the nearest step start. The example uses the vertex so the
selection can be made before transport.

## Scattered light at selected OMs

```python
sample = small.response(event)
print(nearest[:10], sample.charge_pe)
print(sample.charge_pe - direct.charge_pe)
```

The last printout gives the change in charge at each OM. For example,
OM index 270 received 15.84 photoelectrons from direct light and
19.73 photoelectrons in total.

LightHit has no coarse shower bundle. Reducing the OM list
keeps the production tables and changes which OMs you ask for.

## The full shower

```python
response = detector.response(event)
om = response.charge_pe.argmax()
edges_ns = response.time_origin_ns[om] + response.relative_time_edges_ns
print(om, response.charge_pe[om])
print(edges_ns, response.bins_pe[om])
```

The edges put the brightest OM's bins on the event clock. The same
25 GB bundle serves {doc}`muon <05-muon>` and shower calculations. Its cold
build on Linux took about 5 h 8 min with 48 workers
({doc}`the bundle guide <../build-receiver-bundle>`). Follow
{doc}`the installation guide <01-install>` to build it once.

The table measures the shower transport used by `detector.response` for
this electron across all 1440 OMs on the Mac. It starts with prepared
light elements and excludes Geant4 and the initial table opening. For each row,
`NUMBA_NUM_THREADS` and `Detector.open(threads=...)` had the same value
for that run. See {doc}`the environment setup <02-environment>`.

| Threads | First event | Warm median |
|---:|---:|---:|
| 1 | 7.888 s | 3.114 s |
| 4 | 5.139 s | 1.348 s |
| 14 | 4.917 s | 1.053 s |

The warm median reached **1.05 s** on 14 threads. The charges and active
OMs were identical at all three settings. The bundle has no independent
reference for this 10 GeV electron.
