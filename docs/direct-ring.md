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
refused with a `ValueError` (`direct_ring.require_ring`). `MuonTransport`
computes its order 0 with the ring as well (`route-speed.md`).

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
the central ray: `test_far_step_is_the_central_ray` checks it at 400 m to 0.1 %.
Near the step the cap is wider than the band and takes in the whole ring across
it; the chord integral is then about `2 rho` times the band and `Q` falls as
`1/r` (figure 3 below).

Numerics (`RingConfig`): steps are divided into points every `piece_m = 0.02`
m; the wavelength integral is split at the knots of the medium and of the OM
efficiency tables; the two end pieces use six Gauss-Legendre nodes after
`lambda = l0 + (l1 - l0)(1 - cos(pi s))/2` (smooth square-root ends), the inner
pieces two. Tables are tabulated every 0.25 nm.

OMs are found through their strings (`DetectorArray.identifiers`
`cluster_id`, `string_id`), as in NTSim's `SmartRayTracer`: a string is a
vertical line through the mean position of its OMs; the cone band is widened
by `(R + d)/(h - d)` (`d` the largest horizontal offset of an OM from the line,
`h` the horizontal distance); the cone-line intersection is a quadratic in
height; only OMs inside the resulting height intervals are evaluated. Without
string identifiers every OM is its own line. A pair is skipped when an upper
bound of its charge is below `pair_tolerance_pe = 1e-9`; the skipped bounds
are summed per OM (`metadata["direct"]["skipped_bound_max_pe"]`). The step
range is split in `chunks = 16` fixed parts summed in order, so the result does
not depend on the number of threads.

The functions of each step (module docstring of `lighthit.direct_ring`):

| Step | Python (`direct_ring.py`) | Numba kernel (`_direct_ring_numba.py`) |
|---|---|---|
| 1. pieces | `ring_steps` | `ring_of_steps` |
| 2. candidate OMs | `string_lines` | `candidate_oms`, `add_oms_in_heights` |
| 3. central ray and cap | `acceptance_table` | `pair_prefactor`, `cap_solid_angle`, `acceptance_at` |
| 4. crossing interval | `medium_on_grid` | `wavelength_of_phase_index` |
| 5. spectral integral | `entry_factor`, `ring_spectrum` | `sharp_pair`, `sharp_ring_light`, `end_piece_node`, `inner_piece_node` |
| 6. arrival time | | `add_to_bins` |
| 7. direction spread | `step_spread_angles`, `band_table`, `sub_band_tables` | `spread_pair`, `spread_cone_density`, `smeared_chord`, `spread_cone_cap_mean` |
| 8. bounds | | `sharp_pair`, `spread_peak_density`, `reach_of_spread_step` |
| 9. chunks | `direct_ring` | `order0` |

The kernel has a plain numpy version of each formula in
`tests/test_direct_ring.py`: `test_sharp_ring_against_numpy` (the sharp ring
against an adaptive integral over the wavelength, to 0.1 %),
`test_spread_ring_against_numpy` (the spread ring against the cap mean of the
exact density, within 2e-3 for kappa = 1e5 and 1e-2 for kappa = 400 and 40
at beta = 1 and 0.751), `test_bessel_i0_scaled`,
`test_spread_cone_density_against_numpy`,
`test_spread_cone_cap_mean_against_a_dense_cap`,
`test_smeared_chord_against_the_integral` and
`test_bins_split_by_the_entry_depth`. Limits: `test_far_step_is_the_central_ray`,
`test_large_kappa_is_the_sharp_ring` (kappa = 1e14 gives the sharp ring to
1e-6), `test_split_step_keeps_the_charge` (two halves of a step give its charge
to 1e-10). The C++ sink of lighthit-g4 (`cpp/light_sink.cpp`) follows the kernel
line by line; `tests/test_light.py::test_sink_equals_lighthit_and_does_not_depend_on_threads_or_blocks`
in lighthit-g4 checks it against `lighthit.streamed.stream_elements` to 1e-11.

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
at most 2.6 % below the peak for kappa 0.5-1e5 and cone angles 0.05-1.4 rad
(`test_sampled_peak_of_the_spread_cone_is_within_the_margin`). Against the cap integral of the exact `p` (2D
quadrature): at most 0.3 % of the peak for `sigma >= 3` degrees, 0.5 % for
`rho <= 1.2` degrees, 1.0-1.4 % for `rho = 2.5` degrees and narrow spreads (the flat
cap of the sharp ring has the same 1.25 %). Six sub-bands against 48: OM charges
within 0.05 %. Cost on e- showers (VM, one thread): order 0 of e- 10 GeV 0.15 ->
1.65 s, e- 1 TeV 12 -> 108 s; the spread changes the direct light of the OMs of
the 1 TeV shower by +3.0 % in total, up to 0.77 Poisson sigma.

## Step by step

`notebooks/direct_ring.ipynb` runs the method step by step on one step and one
OM, then on a Geant4 electron of 10 GeV at the OMs of the first cluster of
Baikal-GVD (their positions; synthetic water and OM response,
`direct_ring.example_kernel`), and draws every step with
`lighthit.figures.direct_ring`. Its figures (`scripts/figures.py direct_ring`):

| Step | Figure |
|---|---|
| 3-4. the cap and the cones of the crossing interval | ![](figures/direct_ring/01-ring-on-cap.png) |
| 5. spectral integrand | ![](figures/direct_ring/02-spectral-integrand.png) |
| 5. charge against distance, the far limit | ![](figures/direct_ring/03-charge-against-distance.png) |
| 6. arrival time | ![](figures/direct_ring/04-arrival-times.png) |
| 7. density of a cone with a spread direction | ![](figures/direct_ring/05-spread-density.png) |
| 7. smeared chord of the cap | ![](figures/direct_ring/06-chord-table.png) |
| 5, 7. charge across the cone, sharp and spread | ![](figures/direct_ring/07-charge-against-angle.png) |
| 1-9. a 10 GeV electron at a cluster | ![](figures/direct_ring/08-cluster-charge.png) |
| 6. arrival time at its brightest OM | ![](figures/direct_ring/09-arrival-times.png) |

Classes and calls of the modules: [diagrams/order0.md](diagrams/order0.md).

## Emission cells

A cell is (axial slice, transverse square, polar and azimuthal bin of the step
direction about the shower axis, 1/beta bin, emission-delay bin) in the frame
of the photon-weighted centroid and principal axis. It keeps `sum c0` and
`sum c2` (so the spectrum and `1/beta^2 = -sum c2 / sum c0` of its steps) and
the photon-weighted position, time, length and duration. Four levels from fine
to coarse (`EmissionCells.levels`: 0.25/0.5/1/2 m axial, 0.1/0.25/0.5/1 m
transverse, 2/5/10/20 degrees, 1/beta 0.005/0.02/0.05/0.1, delay
0.1/0.5/2/10 ns); a cell with less than `min_fraction = 1e-5` of the shower
light passes its steps to the next level, the last keeps everything. With
`stencil` a cell becomes four elements that keep the mean and the covariance
of its step directions. Steps read from Geant4 rows carry `direction_kappa`,
from `s/t` (chord over true path): inside a step the particle direction is spread,
taken as a von Mises-Fisher distribution about the chord with mean resultant
`r' = 1 - g(u) u`, `u = 1 - s/t`, `g(u) = 0.4 + 0.25 clip(log10(u/0.0055), 0, 1)`
(`g4_source.StepSpread`, the lighthit-g4 sink gets the same numbers in its plan; the
vMF functions are in `lighthit.vmf`; fitted to Geant4 steps limited to 0.02 mm: the shape of
the light of e- showers of 1 and 10 GeV in cos to the primary, half L1, from
1.9-2.1 % by the chords to 0.46-0.66 %). Each step adds `r' d` to the mean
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

## Measured (2026-11-25, Mac M4 Pro, one thread, glass tables of the kit)

Single step against the former first-entry integrator `first_entry_ballistic`
(removed since, with the two comparison scripts) on OM 89, the angle scanned
across the band in 0.05 degree steps: the summed
charge over the scan agrees within 0.01% at r >= 20 m and within 0.25% (OM
facing the step) or 1.1% (OM turned sideways) at 2-10 m; the charge-weighted
L1 of the scan is 0.1-0.55% at r >= 20 m and up to 1.3% at 2 m.

Whole events against the former first-entry route on the same steps and clock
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
