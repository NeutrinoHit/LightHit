# Events in a detector

An event is a set of light sources in one detector: the charged steps of a
shower, a muon with its secondaries, several of these together, or a flash of
a calibration laser. LightHit returns the expected photoelectrons of every OM
in time bins, split into direct light, light scattered once and light
scattered twice or more (chapter 1). This chapter shows how to ask for it:
which inputs each source needs, which call transports it and what the answer
holds. The methods behind the calls are in Parts II and III. The notebooks
[A shower and a muon on one OM clock](../../notebooks/event_route.ipynb),
[One muon through the detector](../../notebooks/muon_route.ipynb) and
[From Geant4 steps to the OM clock](../../notebooks/shower_route.ipynb) run
these calls on Geant4 events.

## The optical cache

Direct light needs no table (chapter 8). Scattered light is read from prepared
tables: the first-entry tables of the glass sphere of the OM, the kernel pack
for two or more scatterings and, for muons, the atlases of the primary track
(chapter 7). They are built once for one medium and one OM response, and every
event reuses them. An event call never builds them. A kernel created with
`cache_policy="require"` stops with an error when a table is missing.

A table is found by the water coefficients at its wavelength, the anisotropy
$g$, the solver settings and the grid, so one cache serves every model object
with the same water and OM. The laser table also depends on the extent of the
detector.

The cache of an experiment is a directory to obtain from its authors, here
called `lighthit-glass-data`. It holds `bundle.json` (the SHA256 of every
file), `model/` with the serialized model, `tables/` with the two route
manifests `shower-data.json` and `muon-data.json`, and `check.py`. It runs
without Geant4. It comes in three forms. The full form is the directory
itself. The exact form keeps the primary arrays and leaves out every array that
LightHit rebuilds from them; its event answers differ from the full form by
floating-point round-off. The reduced form also stores the large arrays in
single precision or as POD factors (proper orthogonal decomposition) with a
recorded row error. Both compact forms become the full directory with
`lighthit-tables unpack`:

```sh
lighthit-tables unpack --input reduced --output lighthit-glass-data --jobs 8
lighthit-tables verify --bundle lighthit-glass-data
python lighthit-glass-data/check.py --bundle lighthit-glass-data --report cache-check.json
```

`unpack` compares the SHA256 of every transported file and refuses to finish
when an exactly transported file differs. `verify` compares the files of the
directory with `bundle.json` and lists the rebuilt and the reduced ones
separately. `check.py` recomputes two fixed events, an electron and a muon of
100 GeV, against stored answers. In the reduced form the row error stays below the tolerance given to
`pack`, and every CDF row keeps its end values and its monotonicity
(`test_reduced_transport_keeps_row_error_and_marks_order1`: error at most
$10^{-6}$ for `--tolerance 1e-6`). The reduced form omits the order-1 moments
of the RTE tables, which the event routes never read; the unpacked tables hold
NaN there, so any other use fails at once. The error is the largest
$|\hat x - x|/\max|x|$ over the rows $x$ of an array.

```{figure} ../figures/compact/01-encoding-error.png
:width: 70%

Error of the reduced form on analytic CDFs $1 - e^{-at}$, $a$ from 0.5 to 3, in
the notebook [Compact optical tables](../../notebooks/compact.ipynb). Each dot
is one sample; the dotted lines are the requested bound $10^{-6}$. With five
POD components the largest error is $1.64\times10^{-7}$
(`scripts/synthetic_measurements.py`).
```

To build the cache from a serialized model,
`tools/tables/build_receiver_bundle.py --model MODEL --output DIR --jobs N`
runs the stages in dependency order, resumes after an interruption and
rejects a changed model or recipe in the same directory. `--plan` prints the
stages without building; `--output DIR --check` verifies the finished
directory. Set the environment before an event run:

```sh
export LIGHTHIT_DATA=lighthit-glass-data
export LIGHTHIT_SHOWER_DATA=$LIGHTHIT_DATA/tables/shower-data.json
export LIGHTHIT_MUON_DATA=$LIGHTHIT_DATA/tables/muon-data.json
```

## The kernel

{py:func}`~lighthit.bgvd.load_model` reads a stored model: water, OM response and
geometry. {py:class}`~lighthit.transport.KernelConfig` names the frequency
grid, the time bins and the cache; `model.kernel(config)` returns the kernel
that all routes use.

```python
import os
from pathlib import Path
import numpy as np
import lighthit as lh

DATA = Path(os.environ["LIGHTHIT_DATA"])
model = lh.load_model(DATA / "model" / "bgvd-model.npz")
config = lh.KernelConfig(
    omega_per_ns=np.linspace(0.0, 1.2, 65),
    readout_omega_per_ns=np.linspace(0.0, 1.2, 321),
    relative_time_edges_ns=np.arange(-60.0, 745.0, 5.0),
    cache_directory=DATA / "tables" / "rte-cache", cache_policy="require")
kernel = model.kernel(config)
```

## A shower from Geant4 steps

The input of a shower is a set of charged steps: start, direction, chord and
true length, $\beta$, times and a UID per step
({py:class}`~lighthit.sources.SpectralLightElements`, chapter 5).
{py:class}`~lighthit.sources.G4Shower` reads them from an HDF5 file of
`lighthit-g4`. The reference phase index is the largest of the medium, so that
every step is kept that emits at some wavelength; the spectral cone then
applies the threshold of each wavelength. `placed` moves the light centroid and
the axis of the shower to a pose.

```python
from dataclasses import replace
from lighthit.shower import ShowerTransport

n_max = float(np.max(kernel.medium.sample(kernel.wavelength.wavelength_nm)["phase_index"]))
g4 = lh.G4Shower.from_hdf5(DATA / "events" / "geant4-electron-100GeV.h5", event=5,
                           reference_phase_index=n_max)
electron = replace(g4.elements, cone_model="spectral").placed(
    lh.SourcePose(position_m=[5.0, -269.5, 330.0], direction=[0.35, -0.20, 0.915]))

response = ShowerTransport(kernel)(electron)
print(response.metadata["route"], response.active.sum(),
      response.charge_components_pe.sum(axis=0))
```

{py:class}`~lighthit.shower.api.ShowerTransport` finds `shower-data.json` next to
the cache. The response holds `charge_pe` per OM, `bins_pe` per OM and time
bin, `components_pe` with a last axis of the three orders, and `active`, the
OMs computed in detail (chapter 11).

## A muon with its secondaries

A muon needs the steps and a family table of its secondaries: which step
descends from which first-generation secondary of the muon (`element_family`,
aligned with the steps) and the roots of the families (`uid`, `pdgid`,
`energy_GeV`, `start_m`, `start_ns`, `creator`).
{py:func}`~lighthit.streamed.particle_ancestry` builds it from the particle
table of Geant4. The primary track is transported from its atlases; the
secondaries go to emission cells (chapter 12).

```python
with np.load(DATA / "events" / "muon-1TeV-steps.npz") as f:
    muon_steps = lh.SpectralLightElements(
        **{k: f[k] for k in f.files if k != "metadata"}, cone_model="spectral")
with np.load(DATA / "events" / "muon-1TeV-ancestry.npz") as f:
    ancestry = {k: f[k] for k in f.files}

response = lh.MuonTransport(kernel)(muon_steps, ancestry, primary_uid=0)
```

The output has the arrays of a shower response.

## Several sources in one event

Light is additive, but the sources of one event must share the clock of each
OM and the selection of the OMs that get a detailed calculation depends on the
total light. {py:class}`~lighthit.event.EventTransport` does both. Each source
is a {py:class}`~lighthit.event.SourceComponent` with `kind` `"shower"` or
`"muon"` (a muon needs `ancestry` and `primary_uid`), spectral steps and a
free `label`.

```python
from lighthit.event import EventTransport, SourceComponent

response = EventTransport(kernel)([
    SourceComponent("muon", muon_steps, ancestry, primary_uid=0, label="muon"),
    SourceComponent("shower", electron, label="vertex shower"),
])
for part in response.metadata["event_components"]:
    print(part["label"], part["kind"], round(part["charge_pe"], 2), "pe")
print(response.metadata["completion_rounds"])
```

The origin of the time bins of OM $d$ is the earliest possible arrival over
all steps of all components,

$$
t_{0,d} = \min_a\, \min_i \left( t_i + \frac{n_{g,\min}\, d_{i,d}}{c} \right),
$$

with $t_i$ the start time of step $i$, $d_{i,d}$ its distance to the OM and
$n_{g,\min}$ the smallest group index
({py:func}`~lighthit.event.common_time_origins`). The routes run showers first
and muons second; each receives the summed charge of the components already
computed, so that its threshold test sees the light of the others. Then the
completion rounds recompute, in every component that only estimated it, each OM
that may reach the threshold. The bound of the summed charge counts an
estimated scattered charge $f$ times, with `safety` $f = 3$ by default, and the
loop runs at most `max_rounds` = 4 times. The response sums the charges and
the bins of the components for the OMs that are active in all of them, and
`event_components` in its metadata lists each source.

`test_shower_and_muon_routes_add_on_the_same_clock` runs a shower and a muon
alone and together on one clock: the charges, the bins and the spectrum of
the event equal the sums of the single responses, and an OM is active in the
event when it is active in both. The test needs `LIGHTHIT_DATA`. With a single
component the route of that component is called on its own clock and only the
metadata is added (`test_single_component_is_passed_through`). Chapter 13
describes the clock and the completion.

## The calibration laser

A flash is an isotropic monochromatic point source,
{py:meth}`~lighthit.sources.IsotropicFlash.monochromatic` with a position in
metres, the number of photons and the wavelength in nm. Its tables are built
for its own wavelength by `tools/tables/build_glass_laser.py`, which writes
`laser-data.json` into the table directory. The radial range of the kernel
must cover the detector, which {py:func}`~lighthit.event.laser_kernel` ensures
from the model.

```python
from lighthit.event import laser_kernel

laser = laser_kernel(model.medium, model.detector,
                     cache_directory=Path("laser-glass-532"), bin_ns=5.0,
                     omega_per_ns=np.linspace(0.0, 1.2, 321), cache_policy="require")
flash = lh.IsotropicFlash.monochromatic([-62.0, -385.0, 361.0], 1e15, 532.0)
response = EventTransport(kernel, laser_kernel=laser)(flash)
```

The three orders are counted at the first entry into the glass, as for the
shower and the muon. A flash goes through `laser_kernel` alone: it is refused
when mixed with components, and refused without a laser kernel
(`test_flash_goes_through_the_laser_kernel`,
`test_component_and_flash_arguments_are_checked`). The response equals that of
`laser.transport(flash)` bit by bit. The method is in chapter 13.

## Inside NTSim

NTSim keeps the generation of primaries and the Geant4 propagation and calls
LightHit in place of photon Monte Carlo (`enable_cherenkov=False`). With the
tables next to `--cache`, every event is split into its sources and routed
without an option:

| Event | Sources | Route |
|---|---|---|
| muon | the muon with all descendants | `lighthit.muon` |
| electron, photon, hadron | one shower | `lighthit.shower` |
| $\nu_e$ CC or NC | the particles of one vertex, one shower | `lighthit.shower` |
| $\nu_\mu$ CC | the muon and the hadronic vertex shower | `lighthit.event` |
| list of primaries, muon bundle | each muon and the showers grouped by vertex | `lighthit.event` |
| calibration laser | an isotropic flash, no Geant4 | `kernel.transport` |

In a simulation chain the module `ntsim.modules.LightHit` replaces the photon
Monte Carlo and passes the expected photoelectrons per OM and bin to the
electronics. In Python the same processor is `ntsim.LightTransport.LightHitTransport`; the model comes from
`bgvd_model_from_ntsim(telescope, water)`. After an event,
`event.header.metadata["lighthit"]` records the route, the sources found
(kind, label, primaries, steps, light fraction), the active OMs and the total
expected photoelectrons. The script `run/run_lighthit_expert.py` of NTSim runs one primary
(`--pdg`, `--energy`), a final state (`--particle`) or a flash (`--laser
PHOTONS NM`) without electronics. It writes the response as `.npz`, the metadata as `.json` and `viewer.html`.

## The command line

LightHit installs five commands.

| Command | Does |
|---|---|
| `lighthit` (also `python -m lighthit`) | the point Green function from a TOML file (chapter 6) |
| `lighthit-selftest` | builds a small synthetic flash table and checks positive charge, finite bins and non-negative single scattering; `--viewer` adds the event display |
| `lighthit-pencil-check` | solves a directed pencil and compares it with exact low orders, quadrature and Monte Carlo (chapter 14) |
| `lighthit-demo` | the synthetic demonstration: `geometry`, `cache`, `run` |
| `lighthit-tables` | `pack`, `unpack`, `verify`, `compare` for the cache |

Each prints its usage with `--help` (`test_command_help`). A point calculation
reads a file such as

```toml
[medium]
kind = "synthetic"

[source]
kind = "isotropic"

[detector]
displacement_m = [10.0, 0.0, 0.0]
```

and runs `lighthit --config point.toml --output point`. It writes
`spectrum.npz` and `report.json`, and with the readout also `profiles.npz`;
`--charge-only` computes the zero-frequency charge and `--plots` adds figures.
The directed pencil points along $+z$, and its default observation point lies
20 m from the source at $60^\circ$ to that direction
(`test_default_observation_is_20_m_from_the_source_at_60_degrees`). The charge of
the example is positive at every point
(`test_point_green_writes_spectrum_and_readout`).
