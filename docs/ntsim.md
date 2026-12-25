# Inside NTSim

NTSim is the simulation framework of Baikal-GVD: a chain of modules that make
primaries, carry them through water, produce light, and imitate the electronics
and the trigger. The module `ntsim.modules.LightHit` puts LightHit into this
chain. It does the work of four others: `ParticlePropagator` (Geant4),
`CherenkovGenerator`, `MCPhotonPropagator` and `SmartRayTracer` (photon Monte
Carlo).

## Run it

```sh
pip install 'ntsim[lighthit]'                 # NTSim, LightHit and lighthit-g4; Python 3.12 or newer
export LIGHTHIT_DATA=/path/to/baikal-2021     # the directory with model/ and tables/
python run/run_toygen_lighthit.py -E 1000 -o muon.h5 10
```

The last line makes ten muons of 1 TeV in random directions at the centre of the
first cluster and writes them after the electronics and the trigger. The same
chain in Python:

```python
import ntsim
import ntsim.samplers as smpl

telescope = ntsim.bgvd.Telescope(n_clusters=[1])
sim = ntsim.MainChain(
    ntsim.primary.ToyGen(energy=1000, pdg=13, position=telescope[0].position_m,
                         direction=smpl.direction()) << 'primary_gen',
    ntsim.modules.LightHit(telescope=telescope) << 'light',
    ntsim.bgvd.BGVDElectronics() << 'daq',
    ntsim.bgvd.BGVDTrigger() << 'trigger',
    ntsim.io.h5Writer(output_file='muon.h5') << 'writer')
sim['writer'].write_header(run_configuration=str(sim))
sim.run()
```

Any NTSim generator may stand first; `LightHit` takes all particles of the event
that are marked for propagation, except neutrinos.

## What happens to an event

1. Geant4 (`lighthit-g4`) carries the primaries through a cylinder of water around
   the telescope. No step is kept: each charged step goes once into the light sink
   of LightHit.
2. Every primary muon is one source of light and goes through `lighthit.muon` with
   all its descendants. All the other primaries together form one shower and go
   through `lighthit.shower`.
3. LightHit adds the sources on one clock and returns the expected photoelectrons
   of every OM in bins of 5 ns: direct light, light scattered once, and twice or
   more.
4. The bins become `event.hits['Hits']`, in the format of `SmartRayTracer`. The
   number `phe` of a hit is an expectation; `BGVDElectronics` draws the
   Poisson count. A bin is split into hits of at most 0.1 photoelectrons with
   times of their own, so that the photoelectrons of a bright bin spread
   independently.

## Where the detector comes from

| Input | Source |
|---|---|
| positions, directions and numbers of the OMs | the telescope of NTSim, any clusters |
| water, angular acceptance and efficiency of the OM | `model/bgvd-model.npz` in `LIGHTHIT_DATA` |
| light tables | `tables/` in `LIGHTHIT_DATA` |

The tables depend on the water and on the OM. They do not depend on where the OMs
stand, so one set serves every telescope. The radius of the OM must be that of
the tables; the module stops if it is not. The model `baikal-2021` of LightHit has
the water and the OM of `ntsim.bgvd` (`bgvd_model` 0.2.1).

## Settings

| Argument | Default | Meaning |
|---|---|---|
| `telescope` | required | the telescope of NTSim |
| `data` | `$LIGHTHIT_DATA` | directory of the tables |
| `threads` | 0 | threads of LightHit; 0 takes all cores |
| `water_margin_m` | 600 | water around the OMs, m, on the sides, above and below |
| `tau_decayer` | `"geant4"` | `"pythia"` decays the tau in Pythia 8 with its polarisation |

Every primary must start inside the water. Rock is not simulated: a muon that
comes from below starts at its position in the water.

## What is written

The metadata of the step hold the route, the sources with their numbers of
elements, the expected charge by the number of scatterings, the charge and the
number of active OMs, and the seconds spent in Geant4 and in LightHit. The
output has no tracks of Geant4 and no photons, because none are kept.

## Comparison with the photon Monte Carlo of NTSim

`experiments/photon_mc.py` runs an event of `lighthit-g4` through
`CherenkovGenerator`, `MCPhotonPropagator` and `SmartRayTracer` and stores the
hits with their number of scatterings. It gives `CherenkovGenerator` the phase
index of the water at every wavelength (`phase_wavelength_nm`,
`phase_refraction_index`), as LightHit does; without them the generator uses one
index for all wavelengths.
