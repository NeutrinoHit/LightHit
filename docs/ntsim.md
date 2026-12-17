# Inside NTSim

NTSim keeps primary generation and Geant4 propagation and calls LightHit
instead of photon Monte Carlo (`enable_cherenkov=False`). With the prepared
tables next to `--cache`, every event is split into its light sources and
routed automatically; no option is needed.

| Event | LightHit sources | Route |
|---|---|---|
| muon | the muon with all its descendants | `lighthit.muon` |
| electron, photon, hadron | one shower | `lighthit.shower` |
| nu_e CC, NC (particles at one vertex) | one shower | `lighthit.shower` |
| nu_mu CC | the muon (with descendants) + the hadronic vertex shower | `lighthit.event` |
| list of primaries, muon bundle | each muon of at least 20 m; showers grouped by vertex | `lighthit.event` |
| calibration laser | isotropic flash, no Geant4 | `kernel.transport(IsotropicFlash)` |

In an NTSim simulation chain, one module replaces the photon Monte Carlo
(`CherenkovGenerator`, `MCPhotonPropagator`, `SmartRayTracer`) and feeds the
NTSim electronics with expected photoelectrons per OM and 5 ns bin; the tables
come from `LIGHTHIT_DATA` and do not depend on the detector layout:

```python
    ntsim.modules.ParticlePropagator(cascade_bounds_e=(0, 0)),
    ntsim.modules.LightHit(telescope=telescope, medium_prop=water) << 'light',
    ntsim.bgvd.BGVDElectronics() << 'daq',
```

Expert command line for single primaries or a laser flash, without
electronics (`run/run_lighthit_expert.py` in NTSim; `CACHE` is the prepared
RTE cache with `muon-data.json` beside it):

```bash
# electron (shower route)
python run/run_lighthit_expert.py 1 --cache "$CACHE" --clusters 1 2 3 4 5 \
  --pdg 11 --energy 100 --position 5 -269.5 330 --direction 0.35 -0.2 0.915 --output out/electron

# muon (muon route)
python run/run_lighthit_expert.py 1 --cache "$CACHE" --clusters 1 2 3 4 5 \
  --pdg 13 --energy 1000 --position 5 -269.5 330 --direction 0.2 0.9 0.3 --output out/muon

# nu_e CC final state at one vertex: one shower
python run/run_lighthit_expert.py 1 --cache "$CACHE" --clusters 1 2 3 4 5 --position 5 -269.5 330 \
  --particle 11 70 0.35 -0.2 0.915 --particle 211 25 0.45 -0.1 0.88 --particle 2212 5 0.2 -0.3 0.93 \
  --output out/nue

# nu_mu CC final state: muon + hadronic vertex shower, one event
python run/run_lighthit_expert.py 1 --cache "$CACHE" --clusters 1 2 3 4 5 --position 5 -269.5 330 \
  --particle 13 800 0.2 0.9 0.3 --particle 211 150 0.3 0.85 0.4 --particle 2212 50 0.1 0.95 0.2 \
  --output out/numu

# calibration flash (the laser cache is built once with --build-laser-cache)
python run/run_lighthit_expert.py 1 --cache "$CACHE" --clusters 1 2 3 4 5 --position -62 -385 361 \
  --laser 1e15 532 --laser-cache tables/laser-cache --output out/laser
```

Each run writes `event-<id>-hybrid-<route>.npz` (the response),
`event-<id>-hybrid-<route>.json` (the metadata below) and `viewer.html`.
`--muon-route off`, `--shower-route off` or any `--hybrid-*` option keep the
older hybrid route.

In Python, the same processor in an NTSim chain; `ParticleList` places any set
of primaries (e.g. a neutrino final state) at their vertices:

```python
import numpy as np
import lighthit as lh
import ntsim
from ntsim.event_chain import Chain, EmptyEventSource
from ntsim.LightTransport import LightHitTransport, bgvd_model_from_ntsim

model = bgvd_model_from_ntsim(ntsim.bgvd.Telescope(n_clusters=(1, 2, 3, 4, 5)), ntsim.bgvd.Water())
kernel = model.kernel(lh.KernelConfig(
    omega_per_ns=np.linspace(0.0, 1.2, 65), readout_omega_per_ns=np.linspace(0.0, 1.2, 321),
    relative_time_edges_ns=np.arange(-60.0, 745.0, 5.0),
    cache_directory=CACHE, cache_policy="require"))

primaries = ntsim.primary.ParticleList(                 # nu_e CC: electron + hadrons
    pdg=(11, 211, 2212), energy=(70.0, 25.0, 5.0),
    direction=((0.35, -0.20, 0.915), (0.45, -0.10, 0.88), (0.20, -0.30, 0.93)),
    position=((5.0, -269.5, 330.0),))                   # one vertex, or one per particle
geant = ntsim.modules.ParticlePropagator(random_seed=42, enable_cherenkov=False,
                                         cascade_bounds_e=(0.0, 0.0), save_process_name=True)
light = LightHitTransport(kernel=kernel, output_directory="ntsim-out")

for event in Chain(primaries, geant, light)(EmptyEventSource()):
    info = event.header.metadata["lighthit"]      # route, components, active OMs, ...
    response = light.responses[event.id]          # charge_pe, bins_pe, active, ...
    print(info["route"], info["active_modules"], info["total_expected_pe"])
    break
```

`event.header.metadata["lighthit"]` records the route (`lighthit.shower`,
`lighthit.muon`, `lighthit.event`), the sources found in the event
(`components`: kind, label, primaries, number of steps, light fraction), the
active OMs, the total expected photoelectrons and any route substitution
(`route_fallbacks`). `LightHitTransport(kernel, laser_kernel=...).laser(position,
photons, wavelength)` returns a flash response without Geant4.
