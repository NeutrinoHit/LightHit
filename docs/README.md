# LightHit: how the code works

The book is built from `index.md`, `use/`, `book/`, `pencil-validation.md` and
the notebooks that `index.md` names (`make -C docs html`). The other pages are
notes for those who change the code.

These pages describe the code of this repository as it is, module by module:
what each part computes, how, with which defaults, who calls it and what tests
it. Nothing here describes earlier designs. Where a statement is a measurement
rather than a property of the code, it says so.

The documentation is not part of the PyPI package.

| Page | Content |
|---|---|
| `diagrams/` | classes and calls of every layer, drawn from the code by `scripts/diagrams.py` |
| `figures/` | figures of the steps of every method, rendered from `notebooks/` by `scripts/figures.py` |
| `computation.md` | what each number of a response means and how it is computed: orders, inactive OMs, wavelengths, tables and their checks, radial range, OM selection, the photon Monte-Carlo comparison |
| [green-function.md](green-function.md) | the point solver `PointGreenSolver`: the RTE in frequency and k-space, the angular system and its exact tail, the inverse transform in k, order 1 in coordinate space, readout to time bins; accuracy of the presets, analytic checks |
| [phase-functions.md](phase-functions.md) | the laws of scattering behind one interface: Henyey-Greenstein, Rayleigh, Fournier-Forand, a table, a mixture; what each changes in the light, the Legendre terms it needs |
| [directional-tables.md](directional-tables.md) | the directional tables `DirectionalCache`: what they hold, how they are built from the angular system, interpolation in log r and its error, the key and the file, the fused apply |
| `transport-kernel.md` | `TransportKernel` and `KernelConfig`: the glass receiver, tables, cache keys, `build()`, the order >=2 pack, `transport` (flash) and `transport_prompt`, responses, readout |
| [receiver-first-entry.md](receiver-first-entry.md) | the glass receiver of order 1: first-entry profiles and their fold, the exterior adjoint problem and the boundary vertex, saved tables; analytic checks |
| `receiver-surface.md` | scattered light at the glass surface: orders, preparation, data contracts and event measurements |
| [pencil-validation.md](pencil-validation.md) | student laboratory: a directed photon, independent Monte Carlo, RTE, analytic limits, convergence and time diagnostics |
| [halfspace.md](halfspace.md) | half-space volume reference: normal pencil beam, tissue-air Fresnel optics, external aperture, reciprocal ports, frequency/time readout, absorption sensitivity and independent validation |
| `shower-route.md` | `lighthit.shower.ShowerTransport`, end to end; the axial source and the band fold of order >=2 |
| `direct-ring.md` | order 0 of every route: central ray times the OM's solid angle (`direct_ring`); orders 1 and >=2 of the shower route from emission cells; formulas and measurements |
| `shower-nodes.md` | option of the shower route: order 0 of an electromagnetic shower on axial vMF nodes instead of its steps; basis, projection, measurements |
| `streamed-showers.md` | showers whose steps are not kept (`lighthit.streamed`): order 0, clock and emission cells filled step by step, the lighthit-g4 light sink, measurements |
| `muon-route.md` | `lighthit.muon.MuonTransport`, end to end, and `muon-data.json` |
| [muon-preview.md](muon-preview.md) | muon route: fluence atlas, preview of the scattered light and the choice of the OMs for the full solve; figures |
| [muon-primary.md](muon-primary.md) | order 1 of the primary muon: polyline of the steps, order 1 of a straight piece, the finite-track atlas, the bound of dark pieces; figures |
| [muon-ge2.md](muon-ge2.md) | order >= 2 of the primary muon: primitive along the track, disk atlas, beta < 1 modes of order >= 2 and order 1, order-1 time between beta anchors, OM cubature; figures |
| [muon-secondaries.md](muon-secondaries.md) | the secondaries of a muon: packets by ancestry, order 1 per packet, the joint source of orders >= 2 with exact cone moments; figures |
| [prompt.md](prompt.md) | orders 0 and 1 in physical time (`transport_prompt`): the steps, order 1 of one pencil in `tan(chi/2)`, the screen of the OMs and its measurement, figures |
| [order1.md](order1.md) | order 1 through pencil groups: pencils of the elements, groups of one OM, glass-table lookup and time bins; formulas, errors, figures |
| [order1-tables.md](order1-tables.md) | order-1 tables of the glass: rows, atlas, coarse time grid, geometry of the unit sphere and its band fold; errors, figures |
| [directed-flash.md](directed-flash.md) | a laser with a diffuser of any angular law: order 1 as an integral over two angles, orders >= 2 from one table with source harmonics; errors, Monte Carlo, times, figures |
| `event-and-laser.md` | `lighthit.event.EventTransport`: several sources on one clock, completion, fallbacks, the laser kernel |
| `sources-and-models.md` | source objects, Geant4 input, the BGVD model loaders and model file, manifests and the data bundle |
| `viewer.md` | the HTML event viewer and its payload |
| [command-line.md](command-line.md) | point Green solver, installation check, pencil validation and optical bundles |
| [flash-demo.md](flash-demo.md) | glass tables of one laser line in Baikal water, cache requirements and flash transport |
| `experimental.md` | every module of `lighthit.experimental` with its status |

Every idea tried in LightHit (routes, options, research modules and scripts),
with its status, how to run it and its measured result, is registered in
`experiments/ideas/` (one file per idea, format in `experiments/README.md`); the
measured table is `experiments/REPORT.md`. The registry is the single place for
tried ideas; these pages describe the code.

## Layers

```text
constants.py, _version.py, _memory.py,         base (docs/diagrams/base.md): constants,
_portable.py, phase_functions.py,              version, free memory, parameter
_phase_function_numba.py, medium.py,           fingerprints, laws of scattering, water,
model.py, receiver.py, geometry.py, vmf.py,    OMs, glass sphere,
hdf5_minimal.py                                detector extent, direction spread, HDF5 reader
sources.py, emission.py, g4_source.py,         sources (docs/diagrams/sources.md): charged
track_arrival.py, emission_cells.py,           steps -> radiating elements -> emission cells
cell_numbering.py, bgvd.py                     BGVD adapter
angular.py, green.py, single.py, readout.py    rte (docs/diagrams/rte.md): RTE in k-space,
                                               point Green function, single scattering, time bins
cache.py, directional.py, rotation.py,          tables (docs/diagrams/tables.md): RTE in
_directional_numba.py                          k-space -> cached directional tables
transport.py, _flash_receiver.py,              routes (docs/diagrams/routes.md): table
directed_flash.py, _directed_flash_numba.py     store, laser flash and prompt entry point
receiver_first.py, receiver_first_fold.py,     receiver (docs/diagrams/receiver.md): glass
_receiver_first_numba.py, receiver_adjoint.py, first-entry profiles and their fold,
receiver_vertex.py, receiver_data.py,          exterior adjoint, boundary vertex,
_table_checkpoint.py                           saved tables
receiver_*.py, _receiver_*.py (other)          first-entry (glass) tables of order 1;
                                               order1 (docs/diagrams/order1.md): pencil
                                               groups of one OM and their lookup
direct_ring.py, _direct_ring_numba.py,         order0 (docs/diagrams/order0.md): order 0
_ring_strings_numba.py, _ring_light_numba.py,  at the OM sphere, the direct Cherenkov ring
_spread_cone_numba.py, _near_ring_numba.py     of every step
prompt.py, prompt_order0.py, prompt_units.py,  orders 0 and 1 in physical time: steps,
prompt_pencils.py, prompt_response.py,         order 0, units of spectral cones, pencils
_prompt_numba.py, ballistic*.py                and parent pixels, the response
emission_cells.py                              steps merged into cells
axial_source.py, axial_fast.py, band_fold.py  order2 (docs/diagrams/order2.md): axial source
                                               of order >=2, band fold of its kernels
axial_slices.py, transverse_stencil.py,        order2: the axial-slice basis of order >=2,
slice_channels.py, basis_response.py,          its response and the screen of the response
basis_screen.py
shower_basis.py, ge2_kernel_store.py,          order2: settings of the basis, the order >=2
radial_tail.py, hybrid_orders.py,              kernel pack, the radial window and its far
hybrid_basis.py, spectral_hybrid.py,          light, prompt orders with order >=2 (hybrid),
spectral_bands.py                              one wavelength band of a spectral source
shower/                                        shower route
muon/                                          muon route
event.py                                       several sources, laser kernel
viewer.py, assets/                             HTML viewer
cli.py, __main__.py, providers.py,             commands (docs/diagrams/commands.md):
compact.py, selftest.py, examples/              point solver, bundles, checks and demo
experimental/                                  research variants and references
```

The default routes are `ShowerTransport`, `MuonTransport`, `EventTransport`
(and its flash path through `TransportKernel.transport`). None of them imports
a module of `lighthit.experimental` with default settings.

## Requirements in practice

* Python >= 3.11, numpy, scipy.
* The compiled code is kept on disk and compiled again when any source file it
  was built from has changed (`_jit.py`); all compiled modules take `njit` from
  there.
* Numba (`lighthit[accelerate]`) is required by every route, the flash
  included: the first-entry glass tables are built and read by compiled
  kernels. Without Numba only the single-band point solver
  (`PointGreenSolver`, the `lighthit` CLI) runs.
* `h5py` is optional; without it `hdf5_minimal` reads the Geant4 HDF5 layout.

## Release

The version is defined only in `src/lighthit/_version.py`.

```bash
python -m pytest -q tests src/lighthit/tests
LH_VERSION="$(python -c 'from lighthit._version import VERSION; print(VERSION)')"
rm -rf dist build
python -m build --sdist --wheel --outdir dist
python -m twine check "dist/lighthit-${LH_VERSION}-py3-none-any.whl" "dist/lighthit-${LH_VERSION}.tar.gz"
git tag -a "v${LH_VERSION}" -m "LightHit ${LH_VERSION}"
python -m twine upload -u __token__ "dist/lighthit-${LH_VERSION}-py3-none-any.whl" "dist/lighthit-${LH_VERSION}.tar.gz"
```

The book of the release is built with the tables of `lighthit-baikal-2021` in `LIGHTHIT_DATA`
and a laser table in `LIGHTHIT_LASER_DATA`; without them the notebooks that need
tables show their code only. It is attached to the GitHub release; publishing the release puts it, with the reports, on
<https://neutrinohit.github.io/LightHit/> (`.github/workflows/pages.yml`):

```bash
make -C docs html
tar -czf "dist/lighthit-book-${LH_VERSION}.tar.gz" -C docs/_build/html --exclude .doctrees --exclude .buildinfo .
gh release create "v${LH_VERSION}" --title "LightHit ${LH_VERSION}" --prerelease \
    "dist/lighthit-${LH_VERSION}-py3-none-any.whl" "dist/lighthit-${LH_VERSION}.tar.gz" \
    "dist/lighthit-book-${LH_VERSION}.tar.gz" "dist/lighthit-reports-${LH_VERSION}.tar.gz"
```

The reports are run with the code of the release on the computer with the
tables ([reports.md](reports.md)); their archive goes to `dist/`, and
`reports/data/` into git.

The distribution contains the package, the water and OM of
Baikal-GVD, the examples and the self-test only: no G4 data, measured positions, prepared tables, research scripts
or documentation sources (`MANIFEST.in` and `packaging_filter.py`).

## Licence and data

BSD 3-Clause, see `LICENSE`. The free-moment recursion and free-tail ratios in
`angular.py` derive from DN's earlier `baikal-rte` code. The water
and the OM response of Baikal-GVD (`assets/baikal-2021.json`) are part of the
package; the array is a regular lattice, and the measured positions are not
distributed. A detector of your own is a separate model file. The media and
detectors of `examples/synthetic.py` and `synthetic_medium` are artificial test
inputs.
