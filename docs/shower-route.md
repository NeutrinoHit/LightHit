# Shower route (`lighthit.shower`)

`ShowerTransport(kernel, data=None, *, config=None, threads=None)` returns the
response of one shower (any set of charged steps without a dominant muon: e,
gamma, hadrons, the vertex of a nu_e CC or NC event) in all three orders.
`transport_shower(kernel, source, ...)` is the same calculation as a function
with explicit tables. Modules: `shower/api.py`, `shower/ge2.py`,
`shower/data.py`, plus `prompt.py`, `direct_ring.py`, `axial_slices.py`,
`transverse_stencil.py`, `slice_channels.py`, `basis_response.py`,
`basis_screen.py`, `shower_basis.py`, `ge2_kernel_store.py`, `radial_tail.py`,
`near_field.py`, `band_fold.py`. The per-band reference of order >=2 with the
prompt orders (`transport_hybrid_basis`): `hybrid_basis.py`,
`spectral_hybrid.py`, `spectral_bands.py`, `hybrid_orders.py`.

## From steps to photoelectrons

```mermaid
flowchart TD
    A["Geant4 steps"] --> B["Frank–Tamm light of the open cones"]
    B --> C["Original steps or GO1 nodes"]
    C --> D["Order 0 · direct ring"]
    B --> E["Steps or merged emission cells"]
    E --> F["Order 1 · fused pencils"]
    E --> G["Order ≥2 · axial sources on folded bands"]
    A --> H["Earliest arrival · OM clock"]
    D --> I["Sum the orders in each OM time bin"]
    F --> I
    G --> I
    H --> I
```

The [shower route notebook](../notebooks/shower_route.ipynb) follows a
10 GeV Geant4 shower through these stages. It draws the light of the steps
and the three order profiles on the nearest active OMs. Render the local
figures with `python scripts/figures.py shower_route` and the prepared bundle;
the [shower route notebook](../notebooks/shower_route.ipynb) draws the light
of the steps and the OM time profiles by scattering order.

## Tables

* `data`: a `ShowerData`, a manifest path, or None. With None,
  `ShowerData.find(kernel.config.cache_directory)` tries, in order,
  `$LIGHTHIT_SHOWER_DATA`, `<cache>/shower-data.json`,
  `<cache>/../shower-data.json`, `<cache>/muon-data.json`,
  `<cache>/../muon-data.json`. A manifest needs `rte_cache` and `ge2_pack`
  (relative to the manifest); `ge2_band_fold` is optional.
  `ShowerData.of(rte_cache, ge2_pack)` takes the paths directly.
* `shower_kernel` reuses the given kernel when its cache directory is
  `data.rte_cache` and its grids are the route's (65 table frequencies,
  321 readout frequencies, both to 1.2 rad/ns); otherwise it builds a sibling
  kernel with those grids and `cache_policy="require"`.
* On the first event the >=2 pack is memory-mapped, the band fold is computed
  (`BandFold.of(kernel, rank=3)`) and the pack is folded onto the node bands.
  A prepared fold (`ge2_band_fold`) of the same rank, subdivision and
  frequencies is loaded instead and its bands are reused; its stored residual
  must match the kernel's (otherwise `ValueError`). A prepared fold of other
  settings is ignored and the route folds in memory.

## Requirements on the source

`cone_model="spectral"` (otherwise `ValueError`); the source defaults are
frozen, so use `replace(elements, cone_model="spectral")`. Steps with
`beta * n_max <= 1` are dropped.

A `lighthit.streamed.StreamedShower` (steps not kept: order 0, cells and clock
filled while the steps were made, `streamed-showers.md`) is taken in place of
steps: its order 0 and its cells are used as they are, on its own clock or on
a supplied one that differs from it by whole bins.

## Steps of one event

1. **Delayed emission (order >=2 only).** Relative to the earliest step, a
   step's delay is `start_ns - t0 - |x - x0|/c`. Steps delayed by at most
   `prompt_delay_ns` (20 ns) are prompt. Later steps that cannot reach the
   readout window count in the charge only (zero frequency); the others are
   grouped in `delayed_cell_ns` (20 ns) cells, each read on its own shifted
   clock. A cell keeps its own charge at every OM; its pulse shape is that of
   all cells together unless it brings `delayed_exact_pe` (0.01 pe) or more
   (step 7). Orders 0 and 1 are computed in physical time on all steps.
2. **Order >=2 source.** Each node band compiles its own threshold, phase index
   and photon weights `C0/lambda^2 + C2/(lambda^2 n^2)` into an axial-slice
   basis (`axial_slices.compile_axial_slices` with `ShowerBasis`: slices every
   0.25 m on the principal axis, cubic axial weights, a five-point transverse
   stencil reproducing moments up to second order, emission phases on a
   0.02 ns lattice), scaled by the band's `w * eta`.
3. **Radial window.** Basis points closer than the table's `r_min` are left
   out of order >=2 and the near-field clamp adds the light of the steps closer
   than `r_min` (`near_field.py`, `transport-kernel.md`; all near portions in
   one parallel pass; reported in `metadata["near_field"]` and by a
   `RuntimeWarning`). A source point inside an OM's glass (a particle crossing
   the OM) gives that OM no order 1 (as order 0, which skips `r <= R`); the OMs
   are listed in the prompt metadata `order1_oms_with_sources_inside_glass`.
   Order 1 skips in the same way the source points outside the radial range
   of the first-entry Q1 atlases (0.2162-1000 m in the Baikal-GVD bundle; the
   common range of the reference, adaptive, band and geometry atlases,
   `FirstEntryPrompt.radius_range`): beyond 1000 m the light is below
   `exp(-mu_a * 1000 m)`. Such points occur, e.g., along a muon from a hadron
   decay; the count per OM is `pencils_outside_atlas` in the order-1 numerics.
   The order >=2 light beyond
   `r_max` is not computed: it is estimated per OM, and OMs above 1e-4 pe
   (`ShowerBasis.radial_tail_tolerance_pe`) get a `RuntimeWarning` and are
   listed with their estimates in `metadata["radial_tail"]`
   (`radial_tail_policy="raise"` stops the route instead).
4. **Predictor.** Each band's points are collapsed into 2 m cells
   (`predictor_cell_m`) and the zero-frequency order >=2 charge is predicted for
   every reachable OM.
5. **Orders 0 and 1.** `kernel.transport_prompt` with the route's
   `PromptConfig(ballistic_method="external", fuse_bands=True, **ROUTE_PENCILS)`
   (`prompt.ROUTE_PENCILS`: cells of 0.25 m, 128 pixels per face and 384 azimuths
   in the fused unit and in those of single bands, group widths to 1e-3, parent
   pixels of face 16; measured in `prompt.md`, "Settings"):
   * order 0: `lighthit.direct_ring` on the original steps, computed for every
     OM before this step: central ray times the solid angle of the OM sphere,
     continuous spectrum, light counted at the first glass entry
     (`direct-ring.md`); its charge enters every threshold decision and the
     prompt computes order 1 only;
   * order 1: the exact single-scattering integral (full HG, extinction on both
     legs, group velocity, acceptance at the true arrival direction) evaluated
     by grouped pencils; steps above threshold in every band form one fused
     unit with a frozen cone at the mean phase index of the light left after
     40 m of water (`prompt.md`, "One cone for all bands"), the rest
     stay per band. A separate coarse charge pass selects OMs for the detailed
     calculation, with predicted order >=2 charge added to the selection.
     Coarse angular pixels are refined locally near a receiver direction;
     two positive radial nodes retain the curvature of the HG profile.
     Charge-only batches merge by distance, independently of emission time.
     Unselected charges are kept without event-dependent rescaling. The
     detailed grid and bins are unchanged.
     On the glass route the detailed groups integrate their angular width
     from 1e-3 of `theta^2 + (R/r)^2` and far from an OM's cone use parent
     pixels of face 12 (`scripts/route_speed/order1_settings.py`).
6. **Exact zero-frequency order >=2** for OMs whose threshold decision depends
   on it. If any exact value exceeds twice the prediction, all reachable OMs
   are computed exactly (`ge2_predictor.fallback_to_exact`). A predicted value
   never activates an OM.
7. **All frequencies** for active OMs. The delayed cells are many and dim: 37
   cells bring 0.55 of 3288 pe of a pi+ of 10 TeV, each less than 0.003 pe to
   any OM. Their steps, each on the clock of its cell, are therefore summed once
   over all frequencies, which gives the common pulse shape; the charge of
   every cell comes from its zero frequency (`shower.ge2.delayed_spectra`).
   Against every cell computed by itself the bins move by at most 5e-4 pe (pi+
   1 TeV) and 1.3e-3 pe (10 TeV), 3e-3 of their Poisson error, and the cells of
   the 10 TeV event take 3.4 s instead of 26 s. Then demodulation by
   the OM origin, cubic interpolation from 65 to 321 frequencies, inversion to
   bins (`readout.inverse_bins`).

Time origin per OM: given by the caller (`time_origin_ns`), otherwise the
earliest possible arrival (first step plus flight at the fastest group
speed, or `earliest_element_arrival` per OM for large or long sources).

## Detail threshold

`ShowerTransport.__call__` runs inside `transport.py: detail_threshold`. When
`KernelConfig.detail_threshold_pe` is set below `threshold_pe`, every
threshold decision of steps 5-7 (screen, exact >=2 candidates, active set,
full frequencies and bins) uses the detail threshold; afterwards `active` is
narrowed to the OMs whose charge plus `selection_extra_charge` reaches
`threshold_pe`, and the metadata record `threshold_pe` and
`detail_threshold_pe`. OMs between the two thresholds keep their full charges
and bins with `active` false. None (default) or a value at or above
`threshold_pe` changes nothing.

## What is exact and what is approximated

* Order 0 uses the original steps, the widely spread ones in fine cells
  (`direct-ring.md`, "Cells of the wide steps"), and the continuous spectrum.
  The receiver is
  the supplied OM sphere at every distance. The ring replaces the sphere's
  rays by the cap average around the central ray and the acceptance at the
  central ray; against the former first-entry integral over the sphere it
  differed by 0.004-0.009% in OM charge and 0.09-0.4% in bins (`direct-ring.md`).
* Approximated: the pulse shape of the dim delayed cells; emission cells for
  orders 1 and >=2 (from about 1 TeV);
  order 1 grouping and band fusion; the order >=2 source basis
  (axial interpolation, transverse stencil, time lattice); node-band
  interpolation of the kernels, cubic refit of the folded kernels, `complex64`
  storage; predicted order >=2 charge of inactive OMs; the 65 -> 321 frequency
  interpolation.

## ShowerConfig defaults

`basis=ShowerBasis()`, `prompt=PromptConfig(ballistic_method="external", fuse_bands=True, **ROUTE_PENCILS)`, `frequency_nodes=65`,
`band_rank=3`, `fold_subdivide=1`, `predictor_cell_m=2.0`,
`predictor_safety=2.0`, `prompt_delay_ns=20`, `delayed_cell_ns=20`,
`delayed_exact_pe=0.01`,
`ring=RingConfig()`, `cells=EmissionCells()`,
`nodes=None`. A `ShowerBasis` with `track_uid` or `apply_tolerance_pe`
is refused.

### What the settings are worth

`python scripts/settings_scan.py --shower EVENT.npz` on a pi+ of 300 GeV (25 pe, 40
active OMs, the brightest with 8 pe), 2026-12-26: the largest change of a charge and
of a time bin against the defaults, in units of the Poisson error (a bin counted as
at least 0.1 pe). No value moved an OM across the threshold.

| Setting | Default | Tried | Charge | Bins |
|---|---|---|---:|---:|
| `prompt_delay_ns` | 20 | 5 | 1.7e-4 | 1.6e-2 |
| | | 10 | 9.6e-5 | 1.3e-2 |
| | | 40 | 3.5e-5 | 1.0e-3 |
| `delayed_cell_ns` | 20 | 5, 10, 40 | 0 | 2.2e-4 |
| `COMMON_RELATIVE_TOLERANCE` | 0.002 | 0.001, 0.004 | 0 | 2.3e-5 |
| `COMMON_CHARGE_BUDGET` | 0.001 | 5e-4, 2e-3 | 0 | 0 |
| `BAND_RELATIVE_TOLERANCE` | 0.003 | 0.0015, 0.006 | 0 | 0 |
| `MIDPOINT_CHORD_FRACTION` | 0.1 | 0.02, 0.05, 0.2 | 0 | 3e-9 |
| `EmissionCells.min_reduction` | 2 | 1 (the pi+ is merged) | 3.4e-2 | 4.3e-2 |
| | | 4 | 0 | 0 |
| `ELEMENTS_PER_THREAD`, `DENSE_KEYS_PER_LINK` (speed only) | 20000, 8 | 5000, 80000; 2, 32 | 0 | 0 |

## Direct ring and emission cells

Order 0 is `lighthit.direct_ring` on the original
steps for every OM before step 5; its charge enters every threshold decision
(the prompt's `selection_extra_charge`), the prompt runs with
`ballistic_method="external"` (order 1 only) and the ring's charge and bins
replace order 0 of the response. `cells=EmissionCells()` merges the steps
into emission cells and uses them for steps 1-7 except order 0 when they
reduce the elements at least `cells.min_reduction` times (in practice from
about 1 TeV); the time origins are those of the steps (and are then passed
to the prompt). `metadata["direct"]` and `metadata["emission_cells"]` record
what was done. Detectors whose OMs are not spheres of one radius, and
non-uniform time bins, are refused (`direct_ring.require_ring`).
Formulas, numerics and measurements: `direct-ring.md`.

The merge is kept when
`N_cell * cells.min_reduction <= N_step`. A retained merge at the default
factor of two sends at most half as many elements to the scattering solvers.
On an electron of 1 TeV (118 pe) the cells take 37 s in place of 109 s (8 threads) and
change a charge by at most 0.05 of its Poisson error, 7 % at an OM of 0.6 pe. A pi+
of 300 GeV is not merged; with `min_reduction = 1` it is, in 39 s in place of 52 s,
and a charge moves by at most 0.03 of its Poisson error.

`nodes=NodeConfig()` (off by default) gives the direct ring the axial nodes of
an electromagnetic shower plus the steps they do not represent instead of all
steps (`shower-nodes.md`); everything else is unchanged.

Repeated calls on the same source object can reuse the compiled axial
sources. The cache also checks the cell settings, axial basis, node-band
wavelengths, phase indices and weights, angular degrees, frequency grid
and parameters that define the delayed groups. The source arrays are
assumed immutable. The compiled arrays describe the emission, so an OM
subset, an event clock or extra light from another source can be applied
without recompiling them.

## Axial source (`axial_source.py`, `axial_fast.py`)

Every order >=2 source reaches the kernel as an `AxialSource`: cells of a
lattice in the frame of the event's axis, each with the channels
`A_{j,lm}(omega)` of its light in real spherical harmonics. An element of
photons `Q`, direction `u` and Cherenkov cosine `mu` contributes
`Q P_l(mu) Y_lm(u')` (the harmonic expansion of its cone,
`axial_source.cone_harmonics`) with the phase of its own emission time,
`exp(i omega (t - t_ref))`. The default route builds the source with
`axial_slices.compile_axial_slices` (step 2 above, "Axial-slice basis" below); `representation="cells"`
builds it by a cloud-in-cell deposit with `axial_fast.compile_axial_source_fast`,
which sums the cells one at a time; `AxialSource.of` is its numpy reference
(the same lattice, channels and phases; another order of the additions). The
steps, in the module docstring of `axial_source`:

1. frame (`AxisFrame.of`): photon-weighted centre and principal axis;
2. chord points (`chord_quadrature`, `AxisFrame.coordinates`): Gauss-Legendre
   points along each chord, each with its own emission time;
3. deposit (`deposit_on_lattice`, `lattice_corners`): nearest or linear
   weights on the lattice nodes; the linear ones keep the light and its first
   moment; only occupied nodes become cells;
4. channels (`channel_index`, `cone_harmonics`; in Numba `harmonic_layout`,
   `_directional_numba.real_harmonics_kept_into`, `cone_harmonics_fast`);
5. sum (`cell_channels`; cell by cell `accumulate_cell_channels`).

Keeping `|m| <= M` (`azimuthal_degree`) drops the azimuthal structure of the
emission about the axis above `M`; `M = 0` is exactly the azimuthal average.
Closed-form tests: a point and a line source on the axis, the orthonormality
of the harmonics (`tests/test_axial_source.py`); the Numba recurrence against
scipy (`tests/test_axial_fast.py`).

## Axial-slice basis (`axial_slices.py`, `transverse_stencil.py`, `slice_channels.py`, `basis_response.py`, `basis_screen.py`)

The default order >=2 source. The light of the chord points goes to slices
`z_r = z0 + r h` of the principal axis (`h = 0.25` m) with the cubic Lagrange
weights of the four slices around each point (`lagrange_weights`; exact for
cubics in `z`, error `3 h^4 max|K''''| / 128`; linear weights: `h^2 max|K''| / 8`),
and its emission time to the ticks of a lattice of `0.02` ns (two ticks,
linear weights; at `omega = 0` one tick). A slice is thin when the rms
distance of its light from the axis, `sqrt(|Mxx + Myy| / |M0|)` of the
time-free light of field 0, is at most `stencil_threshold_m` (0.03 m, passed
by the route; `compile_axial_slices` has no default for it). A thin slice
keeps one point at the centroid of that light: exact in its `M0, Mx, My`;
every other channel, frequency and field keeps only its `M0`, an error of
first order in the threshold. A wider slice gets five points, its centre and
arms at `+-s` (`s = 0.2` m) along `e1` and `e2`, whose weights
`a0 = M0 - (Mxx + Myy)/s^2`, `a+-x = (Mxx/s^2 +- Mx/s)/2`,
`a+-y = (Myy/s^2 +- My/s)/2` keep the light, its first moments and its
diagonal second moments across the axis, per channel and frequency
(`transverse_stencil.five_point_values`); the mixed moment `Mxy` is dropped,
an error of second order in the transverse size. The steps, in the module
docstring of `axial_slices`:

1. frame (`AxisFrame.of`, or the common rows of all bands:
   `align_to_geometry_reference`);
2. chord points (`chord_quadrature`; the midpoint for chords shorter than
   `h / 10`, else two Gauss points);
3. slices and time lattice (`axial_origin`, `time_lattice`);
4. links of every point to (slice, tick) rows (`slice_tick_links`, `time_rows`);
5. thin and wide slices (`transverse_stencil.stencil_layout`);
6. rows of the requested points only (`select_rows`);
7. channels of the rows (`slice_channels.accumulate_channels`: the cone
   harmonics `P_l(mu) Y_lm(u')` of every point, summed by a matrix product per
   group of points that share their rows);
8. the Fourier sum over the ticks and the five stencil values
   (`point_channels`);
9. with `axial_clock_ns_per_m`, the phase of the travelling clock.

The response (`basis_response.response_two_fields`, `response_per_band`) sums
equation (*) of `directional` over the points and OMs in Numba, with a screen
(`basis_screen`) that skips a (point, OM, band) whose bound is below the
tolerance. The bundle of per-band kernels that it reads is
`basis_response.kernel_bundle`. Measured
effects of the approximations: the stencil against collapsing every slice on
the axis, order >=2 L1 0.309 % against 1.11 % (e 100 GeV) and 0.044 % against
18.2 % (pi 100 GeV) (`experiments/ideas/shower-basis-transverse.toml`); cubic
against linear axial weights (`shower-basis-axial-order.toml`); the slice
spacing (`shower-basis-cell.toml`); the time step and deposit
(`shower-basis-time-step.toml`, `shower-basis-time-deposit.toml`). Tests: the
five moments of a random cloud (`tests/test_transverse_stencil.py`); Lagrange
weights exact for degree 1 and 3, error ratios 4 and 16 on halving `h`, the
time-lattice bounds and the mean `(omega Delta t)^2 / 24` of the nearest tick,
`M0, Mx, My` of a thin slice, the deposit against plain numpy, and the
centroid stencil bit for bit against a recorded reference
(`tests/test_axial_slices.py`, `tests/test_slice_channels.py`,
`scripts/shower_basis/record_centroid_reference.py`); a point on the axis
gives the directional kernel itself (`tests/test_basis_response.py`); the
screen leaves out less than the tolerance (`tests/test_basis_screen.py`).

`notebooks/shower_basis.ipynb` compiles the basis of a Geant4 electron of
100 GeV and draws the steps with `lighthit.figures.shower_basis`
(`scripts/figures.py shower_basis`):

| Step | Figure |
|---|---|
| 1-3. frame and slices | ![](figures/shower_basis/01-slices-on-shower.png) |
| 3-4. weights of a slice or tick | ![](figures/shower_basis/02-interpolation-weights.png) |
| 5, 8. one slice, its points and weights | ![](figures/shower_basis/03-stencil-slice.png) |
| 7. channels per slice and degree | ![](figures/shower_basis/04-slice-coefficients.png) |
| response of four OMs (synthetic water) | ![](figures/shower_basis/05-om-response.png) |

## Band fold (`band_fold.py`)

For each degree l, the detector-weighted Cherenkov spectral columns
`F_l(lambda; beta) = a_lambda lambda^-2 (1 - 1/(beta n_lambda)^2) P_l(1/(beta n_lambda))`
(`cherenkov_columns`) are interpolated from three node bands
(`T_l = F_l F_l[J]^+`, `band_interpolation`; the node set J chosen to
minimise the worst residual for beta > 0.8 by `choose_bands`: by exhaustive
search up to 10,000 subsets, three of 32 nodes take 4960 subsets and about
18 s; above that greedily, one band at a time). Folded kernels
`sum_lambda T_l[lambda, j] K_lambda` are refitted as cubics in log r relative to
a common attenuation and flight speed (`fold_bundle`); a source is then
compiled in three bands instead of all wavelength nodes (32). The fold is
exact at the node bands and without dispersion; a constant kernel folds to
`K sum_lambda T_l[lambda, j]` and a cubic one with equal attenuation and speed
to the exact sum (`tests/test_band_fold.py`). Against all 32 bands, order >=2
changed by 4e-8 relative on the fifteen OMs at 20-50 m of the 100 GeV electron
and by +3.61e-7 on the 76 OMs at 50-100 m of the 100 GeV pion.
The chosen bands depend on the beta grid of
`cherenkov_columns` (`scripts/band_fold_grid.py`).

## Step by step

`notebooks/axial_source.ipynb` runs the axial source on a Geant4 electron of
100 GeV and the band fold for the water and OM of Baikal-GVD, and draws every step
with `lighthit.figures.axial` (`scripts/figures.py axial_source`):

| Step | Figure |
|---|---|
| axial source 1-2. frame, midpoints | ![](figures/axial_source/01-light-around-axis.png) |
| axial source 2-3. light along the axis | ![](figures/axial_source/02-axial-light-profile.png) |
| axial source 3. occupied cells | ![](figures/axial_source/03-cell-map.png) |
| axial source 4. moments about the axis | ![](figures/axial_source/04-direction-moments.png) |
| axial source 5. emission phase | ![](figures/axial_source/05-phase-coherence.png) |
| band fold 1. columns | ![](figures/axial_source/06-spectral-columns.png) |
| band fold 2-3. residual | ![](figures/axial_source/07-fold-residual.png) |
| band fold 2. interpolation | ![](figures/axial_source/08-fold-interpolation.png) |
| band fold 4. folded kernels (synthetic bundle) | ![](figures/axial_source/09-folded-kernel.png) |

Classes and calls of the modules: [diagrams/order2.md](diagrams/order2.md).

## Order >=2 step by step (`shower/ge2.py`)

`notebooks/shower_ge2.ipynb` runs steps 1-4 of `shower.ge2` on a Geant4
electron of 10 GeV (`lighthit-g4`, spectral cones) in the synthetic water and
OMs of `direct_ring.example_kernel` (8 wavelength nodes, `L = L_s = 6`,
`|m| <= 2`, 65 frequencies up to 1.2 rad/ns, 24 radii from 3 to 60 m), with
twelve OMs 10-50 m from the point 2.5 m along the axis at 0-135 degrees
from the axis, and draws every step with `lighthit.figures.shower_ge2`
(`scripts/figures.py shower_ge2`):

| Step | Figure |
|---|---|
| 1. delay of the steps behind the light front | ![](figures/shower_ge2/01-step-delays.png) |
| 2. basis points of the three node bands | ![](figures/shower_ge2/02-node-points.png) |
| 3. predictor, one point per 2 m cube | ![](figures/shower_ge2/03-predictor-cubes.png) |
| 3. exact over predicted charge per OM (open: OMs left out, see below) | ![](figures/shower_ge2/04-predicted-charge.png) |
| 4. time profiles of the three OMs at 45 degrees, node bands against every band | ![](figures/shower_ge2/05-time-profiles.png) |

Step 4 compares the bins of the node bands with folded kernels with those
of every band compiled and applied with its own kernel; the notebook prints
the bin L1 of every OM. The notebook's tables are coarse (synthetic water
with `g = 0.9`, `L = 6`, `k_max` = 2/m), with three artifacts that both ways
share:

* The OMs on the axis at 10, 20 and 35 m get an order >=2 charge at omega = 0
  of 2 to 6 % of the largest one, and at 10 m the sum of the bins has the other
  sign. The charge is far from
  converged in the degree: for one point 20 m from an OM at 45 degrees it is
  4.10, 5.16 and 5.80 (units of the point) at `L = L_s` = 6, 10 and 14.
* The bins oscillate with a period of about 20 ns, and light arrives before
  the readout origin (-10 to 0 ns), which no scattered photon can do at 45
  degrees: 32 % of the bins of one point 20 m away lie before the front.
  Neither changes with frequencies up to 2.4 rad/ns, degrees up to 14 or 48
  radial nodes; both change with the cut of the spatial Fourier transform of
  the RTE tables, `k_max`: at 4/m the share before the front falls to 16 %
  at 20 m and from 12 % to 0 % at 35 m.
* The sum of the bins (the light inside the window with the negative lobes)
  differs from the omega = 0 charge; the notebook prints both.

These were measured on one point source by
`PYTHONPATH=src python scripts/shower_ge2_tables.py`.

The settings were measured on the same electron and OMs by
`python scripts/shower_ge2_settings.py` (needs `lighthit-g4`):

| Setting | Measured |
|---|---|
| `ShowerBasis.stencil_threshold_m` (thin slices) | 0 m: 185 points of a node band; 0.03 m: 185 points, no slice of this shower is that thin; 0.1 m: 129 points, order >=2 bin L1 2.47e-3, largest change of a counted OM charge 4.63e-2 |
| `ShowerConfig.predictor_cell_m` (predictor) | exact over predicted charge of the counted OMs: 0.5 m, 57 points, 0.996-1.084; 1 m, 30, 0.983-1.098; 2 m, 18, 0.990-1.135; 4 m, 9, 0.970-1.164; the exact fallback starts at a factor 2 |
| `ge2_kernel_store.DEFAULT_DTYPE` (`complex64`) | against `complex128`: bin L1 5.82e-7, largest change of a counted OM charge 3.84e-6 |
| `radial_tail.TAIL_MARGIN` (10) | order >=2 charge of the tables over the estimate without the margin, Baikal water, 288 OMs, up to 300 m: at most 5.02 for one Cherenkov cone in 200 directions, 2.67 for a 10 GeV electron; the ratio stops growing at 150 m (`python scripts/far_light_margin.py`, needs the tables of `LIGHTHIT_DATA`) |

Counted are the eleven OMs whose order >=2 charge is positive and at least
1e-2 of the largest (3.06 pe); left out is the OM at 50 m, 135 degrees
(+0.026 pe).

Two layouts were tried before the present ones (design notes in the
docstring of `shower/ge2.py` of LightHit 0.3.0a1, commit ec553be; the measurement scripts
were not kept): stencils at the light centroid, shared by all bands
(`geometry_reference`), gave 5-19 % order >=2 bin L1 against a finer basis
on a hadronic shower 0.74 m wide, where the axis stencils gave 0.4-1.3 %;
and a predictor of contiguous axial chunks mispredicted single OMs of such a
shower by up to a factor 24, which led to the cubes of `collapse`.

## Tests

`tests/test_band_fold.py`, `tests/test_axial_source.py`,
`tests/test_axial_fast.py`, `tests/test_axial_slices.py`,
`tests/test_transverse_stencil.py`, `tests/test_slice_channels.py`,
`tests/test_basis_response.py`, `tests/test_basis_screen.py`: the closed
forms above.
`tests/test_ge2_kernel_store.py`: the stored splines equal the directional
tables at the radial grid, `complex64` is the `complex128` fit rounded, a
memory-mapped pack equals the one in memory bit for bit, frequency subsets and
one-band kernels are views.
`tests/test_radial_tail.py`: detected spectrum, mean absorption factor,
window counts and tail of single points, the screen's warning and refusal.
`tests/test_shower_ge2.py`: delay groups on their boundaries, the band field
is the Frank-Tamm yield, sources independent of the thread count, collapse of
coincident points is exact, the predictor of a point-like shower equals the
kernel of a point, through the store and through the directional tables.
`tests/test_hybrid_basis.py`: a source without order >=2 light gives the
prompt result, readout origins, the pair-screen bound of the bins, fused
against separate bands, frozen and spectral cones, the store omitted.
`tests/test_shower_route.py`: band-node exactness, full-rank fold convergence,
agreement with the per-band basis route (orders 0 and 1 equal, order >=2
within 2% charge and 5% bin L1), predictor never activating an OM, fused bands,
delayed-copy identity, the saved pack after `build()`. No test constructs
`ShowerTransport` with a manifest.
