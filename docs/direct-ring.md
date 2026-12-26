# Direct ring and emission cells

Two parts of the shower route (`ShowerConfig`, `shower-route.md`), default
since 2026-11-25:

* order 0 by `lighthit.direct_ring`: the central ray times the solid angle of
  the OM sphere. It is the only order 0 of the shower, muon and event routes;
  the former first-entry integrator `first_entry_ballistic` is removed;
* `cells=EmissionCells()`: orders 1 and >=2 from `lighthit.emission_cells`
  (steps merged into cells) instead of the steps; `cells=None` keeps the steps.

Both can be filled while the steps are made, without keeping them
(`streamed-showers.md`). The ring needs every OM to be a sphere of one radius
(`DetectorArray.receiver_surface`) and uniform time bins; any other kernel is
refused with a `ValueError` (`direct_ring.require_ring`), as are bins narrower
than `R n_g/c`, the time from the entry into the sphere to its centre plane. `MuonTransport`
computes its order 0 with the ring as well.

## Order 0: central ray times the solid angle

A step shorter than the window `R/sin(theta)` is a point emitter whose light
lies on the cone `cos theta(lambda) = 1/(beta n(lambda))`. In the angle
`alpha` between the step direction and the line to the OM centre the light of
the step is smooth on the band `[theta(lambda_max), theta(lambda_min)]` of the
wavelength range (0.96 degree wide at beta = 1 for n from 1.35 to 1.33, the
synthetic water of `direct_ring.example_kernel`):

    dN/dOmega(alpha) = S(lambda*) / (2 pi |d cos(theta) / d lambda|),   theta(lambda*) = alpha,
    S = (c0 + c2/n^2) / lambda^2.

The central ray gives `Q = dN/dOmega A acc eps exp(-mu_t r) / r^2`. The sphere
(radius `R`, angular radius `rho = asin(R/r)`) replaces the central value by its
cap average, written directly in wavelength so that `dn/dlambda` does not
appear:

    Q = A acc / (pi R^2) * Omega / (pi^2 rho^2)
        * int dlambda S eps exp(-mu_t r) g(mu_t R) sqrt(rho^2 - (theta(lambda) - alpha)^2) / sin(theta),
    Omega = 2 pi (1 - sqrt(1 - R^2/r^2)),   g(x) = 2/x^2 ((x - 1) e^x + 1).

`g` is the mean of `exp(mu_t sqrt(R^2 - b^2))` over the disk of impact
parameters: the light is counted at its first entry into the glass. `acc` is
the kernel's Legendre acceptance (`TransportKernel.acceptance`) at the central
ray, as in the other order-0 paths. The arrival time is
`t_emit + (r - s) n_g / c`, the entry depth `s` distributed as `2 s / R^2` on
`[0, R]`; its light is split between the two bins it can reach.

Far from the step (`rho` much smaller than the cone band) the cap average is
the central ray (`direct_ring.central_ray_charge`): `test_far_step_is_the_central_ray`
checks it at 400 m to 0.1 %.
Near the step the cap is wider than the band and takes in the whole ring across
it; the chord integral is then about `2 rho` times the band and `Q` falls as
`1/r` (figure 3 below).

Numerics (`RingConfig`): steps are divided into points every `piece_m = 0.02`
m; the wavelength integral is split at the knots of the medium and of the OM
efficiency tables; the two end pieces use six Gauss-Legendre nodes after
`lambda = l0 + (l1 - l0)(1 - cos(pi s))/2` (smooth square-root ends), the inner
pieces two. Tables are tabulated every 0.25 nm. Each default of `RingConfig`
and `CapBand` is checked by refining it (`scripts/direct_ring_settings.py`); the
docstrings of the two classes give the changes.

OMs are found through their strings (`DetectorArray.identifiers`
`cluster_id`, `string_id`), as in NTSim's `SmartRayTracer`: a string is a
vertical line through the mean position of its OMs; the cone band is widened
by `(R + d)/(h - d)` (`d` the largest horizontal offset of an OM from the line,
`h` the horizontal distance); the cone-line intersection is a quadratic in
height; only OMs inside the resulting height intervals are evaluated. Without
string identifiers every OM is its own line. A pair is skipped when a bound of
its charge is below `pair_tolerance_pe = 1e-9` (a strict bound for sharp steps
and for the narrow and the wide spread; the wide spread takes the cone of the
band nearest to the cap); the skipped bounds are summed per OM (`metadata["direct"]["skipped_bound_max_pe"]`). The step
range is split in `chunks = 16` fixed parts summed in order, so the result does
not depend on the number of threads.

The functions of each step (module docstring of `lighthit.direct_ring`). The
kernel is in five modules: `_direct_ring_numba` (the loop over the steps, the
sharp pair, the sums), `_ring_strings_numba` (step 2), `_ring_light_numba`
(steps 3-6), `_spread_cone_numba` (steps 7-8 of a spread step) and
`_near_ring_numba` (pairs closer than `near_radii`, ray by ray).

| Step | Python (`direct_ring.py`) | Numba kernel |
|---|---|---|
| 1. pieces | `ring_steps` | `ring_of_steps`, `ring_of_step` |
| 2. candidate OMs | `string_lines` | `candidate_oms`, `add_oms_in_heights` |
| 3. central ray and cap | `acceptance_table` | `central_ray`, `cap_solid_angle`, `pair_prefactor`, `acceptance_at` |
| 4. crossing interval | `medium_on_grid` | `crossing_interval`, `wavelength_of_phase_index` |
| 5. spectral integral | `entry_factor`, `ring_spectrum`, `central_ray_charge` | `sharp_pair`, `sharp_ring_light`, `end_piece_node`, `inner_piece_node` |
| 6. arrival time | `entry_time_ns`, `require_ring` | `add_to_bins` |
| 7. direction spread | `step_spread_angles`, `band_table`, `sub_band_tables` | `spread_pair`, `spread_cone_density`, `smeared_chord`, `spread_cone_cap_mean` |
| 8. bounds | | `sharp_pair`, `spread_pair`, `spread_peak_density`, `reach_of_spread_step` |
| 9. chunks | `direct_ring` | `order0` |
| near an OM | `RingConfig.near_radii` | `near_pair`, `near_sharp`, `near_spread`, `entry_gain` |

The kernel has a plain numpy version of each formula in
`tests/test_direct_ring.py`: `test_sharp_ring_against_numpy` (the sharp ring
against an adaptive integral over the wavelength, to 0.1 %),
`test_spread_ring_against_numpy` (the spread ring against the cap mean of the
exact density over 1000 wavelengths and 32 x 64 points of the cap: 7.0e-4 for
kappa = 1e5; 2.9e-3 and 4.0e-3 for kappa = 400 and 40 at beta = 1; 1.8e-3 and
5.7e-3 at beta = 0.745, where only part of the spectrum radiates),
`test_bessel_i0_scaled`, `test_spread_cone_density_against_numpy`,
`test_spread_cone_cap_mean_against_a_dense_cap`,
`test_smeared_chord_against_the_integral`, `test_bins_split_by_the_entry_depth`,
`test_sub_band_tables_against_a_dense_sum` (3.3e-7) and
`test_acceptance_table_is_the_acceptance`. Limits and edge cases:
`test_far_step_is_the_central_ray`, `test_large_kappa_is_the_sharp_ring`
(kappa = 1e14 gives the sharp ring to 1e-6),
`test_cutting_a_step_into_pieces_keeps_the_charge` (a step of 7 cm in pieces of
1.75 cm, or split at 3 cm, against pieces of 1 mm: 2.4e-4),
`test_a_step_below_the_threshold_gives_no_light`,
`test_a_point_inside_a_sphere_gives_that_om_no_light`,
`test_the_bound_of_a_pair_is_above_its_charge`, `test_reach_of_a_spread_step`,
`test_the_reach_cuts_the_string_search`,
`test_bins_narrower_than_the_entry_time_are_refused`.

The C++ sink of lighthit-g4 (`cpp/light_sink.cpp`) follows the kernel line by
line. Two tests of lighthit-g4 compare it with `lighthit.streamed.stream_elements`:
`tests/test_light.py::test_sink_equals_lighthit_and_does_not_depend_on_threads_or_blocks`
(sharp steps of a synthetic shower, to 1e-11) and
`tests/test_light.py::test_geant4_steps_into_the_sink_equal_lighthit_on_the_written_tracks`
(spread Geant4 steps, to 1e-10). The plan of the sink holds the tables of
`direct_ring.Tables` under short keys (`streamed.PLAN_KEYS`).

## Order 0 of elements with a spread direction

An element with `direction_kappa` (Geant4 steps: the spread inside the step,
`g4_source.StepSpread`; parametric sources: their own) has its direction drawn
from a von Mises-Fisher distribution vMF(kappa) about `direction`. The photon
density of a cone of half angle `theta` about such a direction, at angle `alpha`
from `direction`, is

    p(alpha) = kappa / (4 pi sinh kappa) exp(kappa cos alpha cos theta) I0(kappa sin alpha sin theta)

(unit integral over the sphere; evaluated as `kappa/(2 pi (1 - e^-2kappa))
exp(-kappa (1 - cos(alpha - theta))) i0e(kappa sin alpha sin theta)`). With
`sigma = sqrt(r'/kappa)` the transverse angular spread and `rho` the angular radius
of the OM sphere (`RingConfig`):

* `sigma <= band_sigma_deg` (0.5 degree) and `sigma/rho < 4`: near the cone `p` is
  a Gaussian band across it; the cap average replaces the semicircle
  `sqrt(rho^2 - dev^2)` by its convolution with that Gaussian, tabulated once
  (`band_table` on the grid `RingConfig.band = CapBand()`: 121 rows log-spaced in
  `sigma/rho` from 0.01 to 4, 1201 columns, exact cell masses of the semicircle
  convolved exactly with the Gaussian), wavelength by wavelength;
* otherwise `p` averaged over the cap (`cap_nodes = (6, 2, 0)` Gauss-Legendre nodes
  in the squared cap radius times twice as many azimuths: 72 points for
  `sigma/rho < cap_mid_y = 2`, 8 below `spread_switch = 5`, the centre alone above) in
  `spread_subbands = 6` wavelength sub-bands, with the light of each sub-band from
  tables of `int eps g exp(-mu r) / lambda^2 [/ n^2] dlambda` on `r = j 0.25 m`
  (`spread_subband_nodes = 16` per piece); one angular factor for the band when
  `sigma` exceeds `spread_shared_ratio = 10` times the width of the cone band.

The candidate OMs are those of the cone band widened by `spread_sigmas = 5`
sigma and within the distance `r_cut` beyond which no pair reaches
`pair_tolerance_pe`: the bound of a pair is the largest OM area and acceptance
times the peak of `p`, the light of the piece, `Omega(r)/(pi R^2)` and the
light of all sub-bands at `r`, all decreasing with `r`; `r_cut` is found by
bisection to the table step. The peak of `p` is the largest of seven samples
within two sigma of the cone times `spread_peak_margin = 1.2`: the samples lie
at most 2.19 % below the peak for kappa 0.5-1e5 and cone angles 0.05-1.4 rad
(`test_sampled_peak_of_the_spread_cone_is_within_the_margin`). Against the cap
mean of the exact `p` see `test_spread_ring_against_numpy` above; the changes of
the OM charges when the settings are refined (48 sub-bands instead of 6: 1.25 %
on one OM, 0.009 % in total; the switch `band_sigma_deg` at 0.25 or 1 degree:
1.1 %) are in the docstring of `RingConfig` (`scripts/direct_ring_settings.py`).
Cost on one thread of an Apple M4 Pro (`scripts/direct_ring_timing.py 100`): the
101,001 steps of a Geant4 electron of 100 GeV at the 288 OMs of a cluster of
Baikal-GVD take 3.03 s with their spread (3.9 million pairs) and 0.24 s
sharp; the direct light of the cluster is 4.605 and 4.603 pe.

## Cells of the wide steps

Slow electrons scatter strongly inside one Geant4 step, and their steps carry a
spread `sigma` of 1 to 30 degrees. At 10 TeV the steps with `sigma` above 10
degrees bring 14-25 % of the direct light and took 80 % of the time of order 0.
The light of such a step on an OM hardly changes when its direction, cone angle
or position moves by a small part of `sigma`, so steps that agree to that
accuracy shine as one (`lighthit.ring_cells`, `RingConfig.cells`).

A step goes into a cell when `sigma` exceeds 0.5 degrees, its whole band radiates
and it is shorter than the cell. A cell holds one class of `sigma` (`kappa`
within a factor of `2^(1/2)`); its size is

| variable | size of a cell |
|---|---|
| direction | `f sigma`, `f = 0.7` |
| cone angle | `f sigma / 2` |
| position | the largest power of two below `min(f sigma (r - R), 0.25 m)`, `r - R` the gap to the nearest OM sphere |
| time | 1 ns |

The step that shines for the cell has the summed light, the light-weighted mean
position and time, the mean direction and the `kappa` whose mean cosine is that
of the steps together. The light, its centre and the spread of its directions are
kept, so the error is of the fourth order in the size of the cell over `sigma`.
Sharp steps, and events whose steps the cells reduce by less than a factor of
1.25 (`min_reduction`), are taken step by step. `cells=None` takes every
step; the light sink of lighthit-g4 and `streamed.stream_elements` always do.

Measured on 2026-12-22 on Geant4 events at the 288 OMs of the example cluster of
the kit tables (Apple M4 Pro, 14 threads), against every step by itself. `sigma_Q`
is the Poisson error of the charge of the OM or of the bin, which is taken to
hold at least 0.1 pe:

| event | order 0, steps | with cells | charge, sum | OM above 0.1 pe, largest | OM, in `sigma_Q` | bin, in `sigma_Q` |
|---|---:|---:|---:|---:|---:|---:|
| e- 10 TeV | 46 s | 7.9 s | -4.9e-5 | 5.0e-4 | 2.0e-3 | 0.016 |
| pi+ 10 TeV | 39 s | 9.0 s | -1.1e-5 | 3.5e-4 | 6.2e-4 | 0.084 |
| mu- 10 TeV | 3.7 s | 2.6 s | -1.8e-5 | 2.2e-4 | 3.9e-4 | 0.009 |
| mu- 100 TeV | 59 s | 23 s | -3.3e-7 | 3.6e-4 | 1.7e-3 | 0.020 |

The times hold the faster evaluation of the spread cone as well (no divisions in
the Bessel factors, the tables of a distance side by side in memory). On a source
of wide steps alone, 4 m from an OM, the charge is low by 1.3e-3
(`tests/test_ring_cells.py`).

## Step by step

`notebooks/direct_ring.ipynb` runs the method step by step on one step and one
OM, then on a Geant4 electron of 10 GeV at the OMs of one cluster of
Baikal-GVD (`lighthit.baikal_model`), and draws every step with
`lighthit.figures.direct_ring`. Its figures (`scripts/figures.py direct_ring`):

| Step | Figure |
|---|---|
| 3-4. the cap and the cones of the crossing interval | ![](figures/direct_ring/01-ring-on-cap.png) |
| 5. spectral integrand | ![](figures/direct_ring/02-spectral-integrand.png) |
| 5. charge over its far limit, the central ray, against distance | ![](figures/direct_ring/03-charge-against-distance.png) |
| 5. near an OM: the ring over the rays, summed across the cone | ![](figures/direct_ring/04-near-field.png) |
| 6. arrival time | ![](figures/direct_ring/05-arrival-times.png) |
| 7. density of a cone with a spread direction | ![](figures/direct_ring/06-spread-density.png) |
| 7. smeared chord of the cap (narrow spread) | ![](figures/direct_ring/07-chord-table.png) |
| 7. light of the sub-bands against distance (wide spread) | ![](figures/direct_ring/08-sub-band-light.png) |
| 5, 7. charge across the cone, sharp and spread | ![](figures/direct_ring/09-charge-against-angle.png) |
| 8. charge and bound of a pair against distance | ![](figures/direct_ring/10-bounds-against-distance.png) |
| 2. candidate OMs of the string search | ![](figures/direct_ring/11-string-search.png) |
| 1-9. a 10 GeV electron at a cluster | ![](figures/direct_ring/12-cluster-charge.png) |
| 6. arrival time at its brightest OM | ![](figures/direct_ring/13-arrival-times.png) |

Classes and calls of the modules: [diagrams/order0.md](diagrams/order0.md).

## Emission cells

A cell is (axial slice, transverse square, polar and azimuthal bin of the step
direction about the shower axis, 1/beta bin, emission-delay bin) in the frame
of the photon-weighted centroid and principal axis. It keeps `sum c0` and
`sum c2` (so the spectrum and `1/beta^2 = -sum c2 / sum c0` of its steps) and
the photon-weighted position, time, length and duration. Five levels from fine
to coarse (`EmissionCells.levels`: 0.25/0.5/1/2/4 m axial, 0.1/0.25/0.5/1/2 m
transverse, 2/5/10/20/40 degrees, 1/beta 0.005/0.02/0.05/0.1/0.2, delay
0.1/0.5/2/10/40 ns); a cell with less than `min_fraction = 1e-5` of the shower
light passes its steps to the next level, the last keeps everything. With
`stencil` a cell becomes four elements that keep the mean and the covariance
of its step directions. Steps read from Geant4 rows carry `direction_kappa`,
from `s/t` (chord over true path): inside a step the particle direction is spread,
taken as a von Mises-Fisher distribution about the chord with mean resultant
`r' = 1 - g(u) u`, `u = 1 - s/t`, `g(u) = 0.4 + 0.25 clip(log10(u/0.0055), 0, 1)`
(`g4_source.StepSpread`, the lighthit-g4 sink gets the same numbers in its plan; the
vMF functions are in `lighthit.vmf`; fitted to Geant4 steps limited to 0.02 mm: the shape of
the light of e- showers of 1 and 10 GeV in cos to the primary, half L1, from
2.4 and 2.0 % by the chords to 0.9 and 0.7 %; `python scripts/msc_step_spread.py --output OUT`
simulates, fits and compares in 4 minutes on 20 cores). Each step adds `r' d` to the mean
direction and `(1 - 3b) d d^T + b I` (`b = r'/kappa`) to the second moments of
its cell, so the stencil carries this spread. Cells are found by hashing their integer keys
(`cell_numbering.cell_index`, the order of `np.unique(axis=0)`): 3.6 s for
the 4.2 million steps of e 10 TeV (Mac, one thread; 14.6 s with
`np.unique`). The cells replace the steps for orders 1 and >=2 only
when they have at most half as many elements (`min_reduction = 2`); order 0
and the time origins always use the steps. The method step by step with its figures:
`lighthit.emission_cells` and docs/sources-and-models.md, "Step by step". Order 0 is not computed from cells:
at one OM it depends on the step directions on the scale of the OM's angular
size (0.17-0.31 degree at 40-75 m).

## Measured

Near field, one sharp step against the exact first entry, ray by ray over the
sphere (`python scripts/direct_ring_near_field.py`: synthetic water, a curved
acceptance `(1 + c)^2/4`, 200 OMs across the band; the worst of three
orientations of the OM; L1 is weighted with the charge):

| r / R | r | ring: summed charge | ring: L1 | rays: L1 |
|---:|---:|---:|---:|---:|
| 1.01 | 0.218 m | -42 % | 42 % | 0.003 % |
| 1.5 | 0.324 m | -33 % | 36 % | 0.012 % |
| 2 | 0.43 m | -15 % | 18 % | 0.002 % |
| 5 | 1.08 m | -2.2 % | 5.2 % | 0.002 % |
| 10 | 2.16 m | -0.56 % | 2.4 % | 0.002 % |
| 20 | 4.3 m | -0.15 % | 1.2 % | 0.002 % |
| 30 | 6.5 m | -0.07 % | 0.78 % | 0.001 % |
| 100 | 21.6 m | -0.008 % | 0.17 % | 0.001 % |

The ring takes the cap flat and all its rays parallel, which fails close to the
sphere. Pairs closer than `RingConfig.near_radii = 30` sphere radii are
therefore taken ray by ray (`_near_ring_numba`): the first distance of the table
where the L1 of the ring is within 1 %. In the routes on the Baikal tables this
changes the order 0 by -0.25 % (electron of 10 GeV whose axis passes an OM at 1 m),
+0.15 % (100 GeV at 3 m) and +0.55 % (muon of 300 GeV at 1 m), at most 0.075 of the
Poisson error of an OM; nothing changes at 10 m, and the time of the routes stays
the same.

The rest of this section was measured on 2026-11-25 with the first four levels
(Mac M4 Pro, one thread, glass tables of the kit). Whole events against the former first-entry route on the same steps and clock
(the first-entry time is a first call):

| Event | Steps | First-entry | ring, `cells=None` | ring + cells (default) |
|---|---:|---:|---:|---:|
| e 100 GeV | 42,194 | 17.8 s | 9.4 s | 9.5 s (cells not used) |
| e 1 TeV | 420,169 | 137.0 s | 52.6 s | 31.9 s |
| pi+ 1 TeV | 338,177 | 232.9 s | 158.2 s | 125.2 s |
| e 10 TeV | 4,214,556 | 1527.4 s | 291.0 s | 136.1 s |

Order 0 of the ring against the first-entry order 0: charge per OM (OMs above
1e-3 pe) L1 0.004-0.009%, bias at most +0.003%; bins on the active OMs L1
0.09-0.40% (e 100 GeV 0.40%, e 1 TeV 0.17%, pi+ 1 TeV 0.22%, e 10 TeV 0.09%;
pi+ 100 GeV 0.99%, nu_e CC 0.59%). Direct-ring time: 0.22 s (e 100 GeV), 2.1 s
(e 1 TeV), 21.7 s (e 10 TeV); the first-entry order 0 of the e 10 TeV event takes
425 s (charge) and 824 s (bins). With the ring and `cells=None` orders 1
and >=2 are identical to the first-entry route and the active sets agree.

With cells, order 1 against the first-entry route: charge bias -0.41/-0.09/+0.02%, OM
L1 0.55/0.37/0.41%, bin L1 1.9/5.8/2.2% (e 1 TeV, pi+ 1 TeV, e 10 TeV); order
>=2 OM L1 at most 0.02%, bin L1 0.27-0.58%; totals OM L1 0.13-0.19%, bin L1
0.68-2.0%. The cells hold 87,528 / 127,191 / 108,022 elements. The pi+ order-1
bin difference sits in the late tail (bins after 50 ns, 4% of its order-1
light, carry 60% of the L1 at 100 GeV) and changes little with finer cells;
it has not been compared with an exact order-1 reference.

Not measured: muon routes (long steps), photon-MC matrix, other machines,
threads for the whole route.

### Four and five levels

Measured on 2026-12-22: synthetic array of 288 OMs, 14 threads of a machine
shared with other work, median of three calls. The coarsest level was added
for the wide dim halo of a hadronic shower, whose cells of the fourth level
hold less than `min_fraction` of the light.

Orders 1 and >=2 read the direction spread of a step only through the stencil
of the cells. With `cells=None` their light leaves along the chords, so that
calculation is no reference for the cells. The reference here takes every step
on its own with its direction drawn from the von Mises-Fisher distribution of
the step, mean of three draws. `sigma` is the Poisson error of the charge
of the OM, `sqrt(Q)`.

| | e- 1 TeV, 4 levels | 5 levels | tau 1 TeV to 3 charged pions, 4 levels | 5 levels |
|---|---:|---:|---:|---:|
| steps | 997,882 | 997,882 | 684,971 | 684,971 |
| elements | 103,248 | 84,040 | 242,829 | 147,977 |
| time of the route | 12.5 s | 9.7 s | 53.1 s | 28.3 s |
| total charge | -0.21 % | -0.23 % | -0.05 % | -0.03 % |
| order 1 | -0.60 % | -0.66 % | -0.20 % | -0.14 % |
| order >=2 | -0.06 % | -0.07 % | +0.06 % | +0.06 % |
| charge of an OM, mean | 0.96 % | 0.97 % | 0.54 % | 0.58 % |
| charge of an OM, largest | 4.1 % | 4.1 % | 2.8 % | 3.5 % |
| charge of an OM, largest in sigma | 0.073 | 0.083 | 0.027 | 0.030 |
| time bins of an OM, L1, mean | 2.3 % | 2.2 % | 3.7 % | 3.4 % |

The scatter of the draws leaves 0.09 % on average and up to 0.4 % in the
charge of an OM of the reference, 0.2-0.6 % in its bins.

On the glass tables of the kit the same tau, placed in the first cluster, gives
0.38 % and up to 1.1 % (0.006 sigma) with four levels, 0.41 % and up to 1.4 %
(0.008 sigma) with five, in 45.1 s and 22.5 s (second call).

Without cells the lost spread costs more than the merging: against the same
reference the charge of an OM changes by 3.7 % on average and up to 11 %
(0.24 sigma) for e- 1 TeV, by 2.1 % and up to 5.5 % (0.12 sigma) for the tau.
The default route meets this where the cells do not halve the elements: 1.8 %
and up to 5.7 % (0.045 sigma) for a pi+ of 100 GeV, 1.7 % and up to 4.7 %
(0.063 sigma) for a pi+ of 300 GeV.
