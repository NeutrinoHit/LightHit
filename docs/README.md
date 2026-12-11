# LightHit: how the code works

These pages describe the code of this repository as it is, module by module:
what each part computes, how, with which defaults, who calls it and what tests
it. Nothing here describes earlier designs. Where a statement is a measurement
rather than a property of the code, it says so (see `accuracy.md`).

The user guide with runnable examples is the top-level `README.md`. The
documentation is not part of the PyPI package.

| Page | Content |
|---|---|
| [code-style.md](code-style.md) | how the code is written: module and function docstrings with formulas, names, tests, figures, notebooks, diagrams; acceptance of a rewritten module |
| `diagrams/` | classes and calls of every layer, drawn from the code by `scripts/diagrams.py` |
| `figures/` | figures of the steps of every method, rendered from `notebooks/` by `scripts/figures.py` |
| `computation.md` | what each number of a response means and how it is computed: orders, inactive OMs, wavelengths, tables and their checks, radial range, OM selection, the photon Monte-Carlo comparison |
| `transport-kernel.md` | `TransportKernel` and `KernelConfig`: tables, cache keys, `build()`, the order >=2 pack, `transport` / `transport_prompt` / `transport_hybrid`, responses, readout |
| `receiver-first-entry.md` | geometry-only first-scattering profiles at the glass, for building finite-receiver tables; not yet used by default transport |
| `direct-first-entry.md` | default direct-light integration to the first glass entry, its error budgets and measured event cost |
| [pencil-validation.md](pencil-validation.md) | student laboratory: a directed photon, independent Monte Carlo, RTE, analytic limits, convergence and time diagnostics |
| [halfspace.md](halfspace.md) | half-space volume reference: normal pencil beam, tissue-air Fresnel optics, external aperture, reciprocal ports, frequency/time readout, absorption sensitivity and independent validation |
| `shower-route.md` | `lighthit.shower.ShowerTransport`, end to end |
| `direct-ring.md` | shower route (default since 2026-11-25): order 0 as central ray times the OM's solid angle (`direct_ring`), orders 1 and >=2 from emission cells; formulas and measurements |
| `shower-nodes.md` | option of the shower route: order 0 of an electromagnetic shower on axial vMF nodes instead of its steps; basis, projection, measurements |
| `streamed-showers.md` | showers whose steps are not kept (`lighthit.streamed`): order 0, clock and emission cells filled step by step, the lighthit-g4 light sink, measurements |
| `muon-route.md` | `lighthit.muon.MuonTransport`, end to end, and `muon-data.json` |
| `route-speed.md` | first-entry order 1 (width cubature tolerance, parent pixels) and the `MuonTransport` settings of 2026-11-26, with measurements |
| `event-and-laser.md` | `lighthit.event.EventTransport`: several sources on one clock, completion, fallbacks, the laser kernel |
| `sources-and-models.md` | source objects, Geant4 input, the BGVD model loaders and model file, manifests and the data bundle |
| `viewer.md` | the HTML event viewer and its payload |
| `experimental.md` | every module of `lighthit.experimental` with its status |
| `accuracy.md` | measured accuracy and speed, and what the tests check |
| `usage-map.md` | measured: which functions each default route executes |
| `known-issues.md` | defects and inconsistencies found in the code, to fix |

Every idea tried in LightHit (routes, options, research modules and scripts),
with its status, how to run it and its measured result, is registered in
`experiments/ideas/` (one file per idea, format in `experiments/README.md`); the
measured table is `experiments/REPORT.md`. The registry is the single place for
tried ideas; these pages describe the code.

## Layers

```text
sources.py, g4_source.py, hdf5_minimal.py      charged steps -> radiating elements
model.py, medium.py, bgvd.py, geometry.py      medium, detector, BGVD adapter
angular.py, cache.py, directional.py, green.py RTE in k-space -> cached tables
transport.py (+ _directional_numba, axial_*,  TransportKernel: tables, transport,
  _track_transport, _spectral_fold, readout)    prompt, hybrid
prompt.py, _prompt_numba.py, ballistic*.py     orders 0 and 1 in physical time
shower_basis.py, _shower_basis.py, band_fold   order >=2 source basis and packs
shower/                                        shower route
muon/                                          muon route
event.py                                       several sources, laser kernel
viewer.py, assets/                             HTML viewer
experimental/                                  research variants and references
```

The default routes are `ShowerTransport`, `MuonTransport`, `EventTransport`
(and its flash path through `TransportKernel.transport`). None of them imports
a module of `lighthit.experimental` with default settings.

## Requirements in practice

* Python >= 3.11, numpy, scipy.
* Numba (`lighthit[accelerate]`) is required by every route for charged
  sources: the default element path imports `_spectral_fold`, which imports
  `_directional_numba`, which needs Numba; `_transport_axial` raises without
  it. Without Numba only an isotropic flash and the single-band point solver
  (`PointGreenSolver`, the `lighthit` CLI) run.
* `h5py` is optional; without it `hdf5_minimal` reads the Geant4 HDF5 layout.
