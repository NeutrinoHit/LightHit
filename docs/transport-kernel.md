# TransportKernel, tables and responses

`lighthit.TransportKernel(medium, detector, config)` (`transport.py`) holds a
`SpectralMedium`, a `DetectorArray` and a `KernelConfig`, owns the radiative
transfer tables and transports an isotropic flash. The shower and muon routes
build sibling kernels from it (same medium and detector, their own frequency
grids). Scattered light is counted where it first enters the glass sphere of
an OM: the detector needs `receiver_surface=SphereSurface(R)` with one common
radius (`receiver_contract`), otherwise the kernel raises.

## KernelConfig (`transport.py`, frozen dataclass)

| Field | Default | Meaning |
|---|---|---|
| `omega_per_ns` | `linspace(0, 1.2, 321)` | table frequency grid; must start at 0 and increase |
| `relative_time_edges_ns` | `arange(-60, 745, 5)` | 5 ns bins relative to each OM's time origin |
| `wavelength_nodes` | 32 | Gauss-Legendre wavelength nodes of orders 1 and >=2 and of the tables |
| `wavelength_range_nm` | None | None: the medium's full range |
| `scattering_degree` | 96 | truncation L of the phase function; see [Phase functions](phase-functions.md) |
| `source_degree` | 32 | source/output multipole degree (`SolverSettings.spatial_degree`); a table bundle has 48 |
| `azimuthal_degree` | 4 | largest \|m\| kept when compiling an axial source |
| `cell_m` | 0.12 | axial cell, m, of the lattice of the steps that the axial basis does not hold |
| `track_step_m` | 0.25 | longest element of a track, m |
| `k_max_per_m`, `k_panel_per_m`, `k_order` | 8.0, None, 10 | k quadrature: panels of width `k_panel` with `k_order` Gauss nodes up to `k_max`; None: `min(0.04, 2 pi / r_max)` of `radial_range_m` (`green.panel_width_per_m`); the tables of a flash with an axis take `k_max` 24 (`event.DIRECTED_K_MAX_PER_M`) |
| `radial_range_m` | (3, 300) | radial range of the tables; no extrapolation outside |
| `radial_nodes` | 220 | geometric radial grid |
| `angular_backend` | "auto" | numba if installed, else numpy |
| `acceptance_degree` | None | None: measured bandwidth of the OM acceptance; an integer forces a truncation |
| `acceptance_tolerance` | 1e-10 | tolerance of that measurement |
| `receiver_block` | 8 | Numba task grouping |
| `threshold_pe` | 0.01 | an OM is active when its charge reaches this |
| `detail_threshold_pe` | None | event routes compute in detail every OM whose estimate reaches this; None: `threshold_pe`; must be finite and >= 0; no effect at or above `threshold_pe` (below) |
| `cache_directory` | None | None: tables only in memory |
| `cache_policy` | "build" | "build" builds missing tables during transport; "require" raises `FileNotFoundError` |
| `readout_omega_per_ns` | None | denser readout grid of every route (`transport`, shower, muon); must end at the table cutoff |
| `receiver_vertex` | None | `ReceiverVertexConfig` of the first-entry tables; None: its defaults |
| `first_entry_tables` | None | directory of the order-1 glass tables (q1-reference, q1-adaptive, geometry, q1-bands); the manifests set it |

`kernel.acceptance()` measures the Legendre coefficients of the OM acceptance up
to `max(2*scattering_degree, 64)`. It raises if the response is not band-limited
there (unless `acceptance_degree` is set) or if the bandwidth exceeds
`scattering_degree`.

**Detail threshold** (`transport.py: DetailThreshold`). `ShowerTransport`
and `MuonTransport` run each call on `DetailThreshold(kernel).kernel`:
when `detail_threshold_pe < threshold_pe` it is a shallow copy of the route
kernel with `threshold_pe = detail_threshold_pe` (and
`detail_threshold_pe = None`), so every selection decision of the route
(screens, predictors, adaptive candidates) computes in detail each OM whose
estimate reaches the detail threshold. The route kernel keeps its settings, so
a call never changes what another call on the same kernel reads. The copy
shares the open tables and serves the next calls too.
`report(response, extra)` then sets
`active &= charge + extra >= threshold_pe` (the original value; `extra` is
the light of other sources) and records `threshold_pe`,
`detail_threshold_pe` and `active_modules` in the metadata.
`EventTransport` does not lower its
own kernel; it uses `min(threshold_pe, detail_threshold_pe)` in its
completion rounds and applies `report` to its result (`event-and-laser.md`).
`kernel.transport` and the other kernel paths ignore the field.

## The tables

The RTE is solved in k-space for each wavelength band (`angular.py`: free
Legendre moments with a Miller backward recurrence, tridiagonal solve with an
exact free-streaming tail; HG eigenvalues `mu_s g^l` up to L) and inverted to
radius. The table is stored per wavelength as cubic splines in log r of
coefficients divided by `exp(-mu_a r)/(4 pi r^2)`, with the flight phase
`exp(-i omega r / v)` removed: the first-entry directional table
(`directional.DirectionalCache`, file `directional-<key>.npz`),
`t_(l lambda |mu|)(r, omega)` counted at the first entry into the glass sphere
(rows `lambda <= L_A` of the m-block resolvent), both scattered orders (exactly
1 at finite L, and >=2). Order 1 of the event routes reads the glass tables of
`first_entry_tables` instead (`receiver-first-entry.md`).

**Cache keys** (`directional_cache_key`, which calls
`directional.table_key`; `directional-tables.md`). `sha256` (first 20
hex digits) of: the band's medium constants without the provenance label
(`band_key`: the node wavelength, absorption, scattering, g, group index),
the solver settings, the omega list, radial range and node count,
`phase="flight"`; directional keys add the acceptance degree and the receiver
contract (radius, vertex numerics, scattering degree). Each table
belongs to one wavelength node, and the >=2 pack key lists the directional
keys of all nodes, so changing `wavelength_nodes` or `wavelength_range_nm`
moves the nodes and changes every key. The angular backend, detector
positions, OM efficiency and area, `cell_m` and `azimuthal_degree` are
outside the hash.

`directional_cache_for` first checks open tables in memory. Then
`stored_table` tries the physics-key filename and scans the metadata of
`<kind>-*.npz` in the directory if that file is absent. A match requires
the stored band coefficients to agree with this kernel's within relative
1e-9 per value
(`_portable.py: same_values`). The solver settings and frequency grid must
be identical, the radii must agree within relative 1e-12, and the table must
have the flight phase, the same receiver boundary and acceptance degree,
and `exact_m_blocks` angular storage. The tolerance on the band allows
for roundoff in interpolating the water table. A table built on another CPU or maths
library can reproduce the coefficients to all but the last bits, which
changes its filename. The muon atlases use the same
tolerance for their optical contracts (`muon/optics_contract.py:
contract_matches`, `muon-route.md`).

## build()

`kernel.build(wavelengths_nm=None, *, source=None, force=False,
progress=None, ge2=True)` builds the tables a transport will read, regardless of
`cache_policy`, writes them atomically and writes `cache-manifest.json`.
A progress callback receives `CacheProgress` events; `progress="console"`
writes those events through the `lighthit.transport` logger at INFO level.
`last_build_report` counts tables built and reused, with one
`CacheBuildEntry` per band.

* `source=` decides the wavelengths exactly (a monochromatic flash needs its
  own line; other sources the kernel's wavelength quadrature).
* When the directional tables of every kernel wavelength were built, the kernel
  has a `cache_directory` and `ge2` is true, `build()` also prepares the order
  >=2 pack over all frequencies (below). The directional tables then leave
  memory (they stay on disk).

Prepare a reusable table set:

```python
kernel.build(source=some_shower)                 # RTE tables and the >=2 pack
kernel.ge2_kernel_store().save("tables/ge2-pack")
```

## The order >=2 pack (`ge2_kernel_store.Ge2KernelStore`)

A bundle keeps only the order >=2 cubic radial-spline coefficients of the
directional tables, stacked over wavelength: shape (wavelength, radial interval,
degree, pair, cubic power, frequency), `complex64` by default. Its key is (the
directional keys of every kernel wavelength, `source_degree`, frequency
indices). `bundle(kernel, indices)` returns a stored bundle, slices a denser
stored bundle (memory-mapped view for regular strides), or builds it from the
directional tables. `save(dir)` writes `<n>.npy` per bundle plus `pack.json`;
`load(dir)` memory-maps them. `kernel.ge2_kernel_store(path)` loads a pack onto
the kernel; without a path it returns the kernel's store.
`directional_cache_names` lets the pack match each band by the current
physics key or the filename found by metadata lookup.

## Transport paths

* `kernel.transport(flash)`: an `IsotropicFlash` only (`_flash_receiver.py`),
  counted at the first entry into the glass: direct flux into the sphere for
  order 0, the first-entry directional table at source degree 0 for orders 1
  and >=2 (`event-and-laser.md`, Receiver of the flash). Any other source
  raises `TypeError`: showers, muons and events go through `ShowerTransport`,
  `MuonTransport` and `EventTransport`.
* `kernel.transport_prompt(source, config=PromptConfig())` ->
  `prompt.transport_prompt`: orders 0 and 1 in physical time (`prompt.md`).
  Its order 0 is the point-module quadrature, or none with
  `ballistic_method="external"` (the shower route adds the direct ring);
  order 1 is counted at the first entry into the glass.

## Inspect a table store and a flash

[Open the transport kernel notebook](../notebooks/transport_kernel.ipynb)
to bind a kernel to a prepared cache, inspect the stored wavelengths and
radii, and see the charge of one flash along a line of modules, here in the water of
Baikal-GVD with the tables of {doc}`use/03-tables`.

![Flash charge by collision order and distance](figures/transport_kernel/02-flash-orders.png)

The direct flash uses 24 Gauss–Legendre nodes in the angle that parametrises
the impact parameter and 16 equally spaced azimuths. For smooth synthetic
acceptance $a(x)=e^x$, the maximum complex spectrum error over the measured
sweep was $1.52\times10^{-10}$ times the reference DC charge. The 12 × 16
and 24 × 8 rules gave $2.17\times10^{-6}$ and $5.36\times10^{-8}$,
respectively. The reference integrates the azimuth analytically and uses
a 96-node polar rule. Run the comparison with
`PYTHONPATH=src python scripts/measure_flash_quadrature.py`.

```mermaid
flowchart TD
    A[Flash wavelength and photon count] --> B[Resolve bands and receiver geometry]
    B --> C[Integrate direct entry paths]
    B --> D[Find first-entry directional table]
    D --> E[Contract isotropic source channel]
    C --> F[Sum band charge and bin direct arrivals]
    E --> G[Sum band spectra and invert scattered orders]
    F --> H[Response by collision order]
    G --> H
```

[Route diagrams](diagrams/routes.md)

## Responses and readout

`TransportResponse`, `HybridTransportResponse` (shower, muon and event routes)
and `PromptTransportResponse`
share the reading interface (`use/03-tables.md`, Reading a response):
`charge_pe`, `charge_components_pe` (OM, 3), `bins_pe`, `components_pe`
(OM, bin, 3), `active`, `time_origin_ns`, `relative_time_edges_ns`,
`metadata`, `save()`. The prompt response refuses to return order >=2
(`OrderNotComputedError`).

`readout.inverse_bins` turns a demodulated spectrum into bin integrals: a
half-axis Fourier integral with trapezoid frequency weights and exact
integration of `exp(-i omega t)` over each bin, optionally with a Gaussian
factor. It never clips or renormalises, so finite-band ringing stays visible.

A sum over frequencies spaced by `d_omega` repeats in time every
`2 pi / d_omega`: 335 ns for 65 equally spaced frequencies up to 1.2 rad/ns, shorter than the
805 ns window of the shower and muon routes. `readout.readout_bins`, used by
`kernel.transport` for the Fourier-derived orders, therefore interpolates the
demodulated spectrum onto `readout_omega_per_ns` (cubic spline of the real and
imaginary parts, as the shower and muon routes do for order >=2) and warns
(`RuntimeWarning`) when the window is longer than the period of the grid it
reads out on.

The spline loses light that arrives a time `T` after the origin where the step
of the table grid approaches `pi / T`. With 65 equally spaced frequencies an exponential of
80 ns loses 10 % of its charge. The tables of the routes therefore stand at
`readout.table_frequencies()`: 65 nodes `1.2 (k/64)^2` rad/ns moved to the
nodes of the 321-point readout grid, with steps from 0.00375 to 0.0375 rad/ns.
Late light is smooth, so its spectrum lives at small `omega`, where the nodes
are dense. On this grid exponentials of 20 to 120 ns agree with the full
readout grid to 2e-5 in half the sum of the absolute bin differences. The
manifests of a bundle record the grid as `kernel_settings.omega_per_ns`; a
bundle without this entry was built with equal steps and is read with them.

## Direct light on the OM sphere

Order 0 of the shower, muon and event routes is the direct ring
(`direct_ring.py`, `direct-ring.md`): the central ray of each element-OM pair
times the solid angle of the OM sphere. It needs one common glass radius and
uniform time bins; `direct_ring.require_ring` raises a `ValueError` naming
the reason otherwise.

## Near passes (`near_field.py`)

See [Primary transport](muon-primary-transport.md#near-passes) for the point
error at the table boundary and the quadrature check.

The order >=2 tables start at `radial_range_m[0]` (3 m). The muon and shower
routes leave source points closer than that out of their order >=2 sums and
`near_field.add_near_field` adds them back with an explicit approximation, the
near-field clamp: the order >=2 Green function of a point at distance
`r < r_min` is taken at `r_min` along the same directions (source cone and OM
orientation exact), with the flight phase of the actual distance. It rests on
the bounded behaviour of multiply scattered light near its source: two
scatterings within `r` are `O(r^2)` likely while the dilution is `r^-2`, so
`G>=2` tends to a finite limit instead of the `r^-2` growth of direct light.
The near portions are integrated on the original steps (Gauss, 5 cm panels).
Every OM that uses it is listed in `metadata["near_field"]` (OMs, clamped
charge) and named in a `RuntimeWarning`. Orders 0 and 1 do not use the radial
tables and are unaffected.

Measured on a 6 GeV muon passing an OM at 1.76 m (`muon-near-om` of the
registry): the clamp gives 0.051 pe of the OM's 0.167 pe order >=2 (orders 0
and 1: 59.7 and 3.6 pe; order 0 was 63.6 pe with the point receiver). The NTSim photon Monte Carlo of the same event (31
runs, hits split by their number of scatterings) gives 0.145 +- 0.024 pe for
order >=2 at that OM; without the near part LightHit would give 0.116 pe. Moving
the clamp radius from 3 m to 3.5 m or 4 m lowers the OM's order >=2 by 6 % or
17 % of the near part, so `G>=2` still grows towards the source and the clamp
at 3 m more likely underestimates the near part than overestimates it. The
clamp is an approximation, not a validated near-field solution: its error is
not bounded beyond these measurements. The boundary between the tables and the
clamp follows the original steps exactly for the primary of the muon route and
to within one basis cell (0.12-0.25 m) for shower basis points.

## Other modules of this layer

| Module | Role | Status |
|---|---|---|
| `angular.py`, `_angular_numba.py` | k-space angular solve (table building) | internal |
| `cache.py` | acceptance coefficients, radial and frequency grid | core |
| `directional.py`, `_directional_numba.py` | directional tables and their fused Numba apply | core |
| `green.py` | `SolverSettings` (hashed into keys), `PointGreenSolver` single-band point Green spectra | settings core; solver optional |
| `single.py`, `single_fast.py` | exact full-HG single scattering of a point source | references, readout |
| `readout.py` | spectra to bins | core |
| `near_field.py` | order >=2 of source points closer than the radial minimum (clamp) | core |
| `medium.py`, `model.py` | `Medium`, `SpectralMedium`, `WavelengthQuadrature`, `DetectorArray` | core |
| `geometry.py` | `describe_geometry`, `point_source_radial_range` | public; used by the laser kernel |
| `api.py` | `lh.build(medium, detector, config, ...)`: kernel + `build()` | public |
| `cli.py`, `__main__.py` | `lighthit` CLI: single-band point Green calculation from a TOML file (not `TransportKernel`) | standalone, untested |
| `providers.py` | one wavelength of a private `BaikalWater.py` (CLI only) | standalone |
| `selftest.py` | `lighthit-selftest`: two-OM flash on a two-band medium | standalone |
| `compact.py` | `lighthit-tables`: SHA256 check of a runtime bundle, its exact and reduced transports, unpack and array comparison ([build-receiver-bundle.md](build-receiver-bundle.md#a-supplied-runtime-bundle)) | standalone, tested |
| `baikal.py` | the default model: water and OM of Baikal-GVD, regular clusters of 288 OMs | standalone, tested |
| `examples/flash.py` | `lighthit-demo`: [an isotropic flash in one cluster, with tables of its own](flash-demo.md) | standalone |
| `examples/synthetic.py` | small arrays in artificial water for the tests | standalone |
