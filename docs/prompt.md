# Orders 0 and 1 in physical time

`TransportKernel.transport_prompt(source, config)` computes the light that reaches
the OMs unscattered (order 0) and scattered exactly once (order 1), in physical
time and without the RTE tables of the kernel. The shower route calls it for order
1 (order 0 there is the direct ring, `direct-ring.md`); `lighthit.shower_basis`
calls it for the prompt orders of its hybrid response. The muon routes call the
order-1 algorithms directly, on units of light of their own. Order 1 is counted where a photon first
enters the glass of an OM, from the glass tables of the data bundle (`order1.md`,
`order1-tables.md`). The formulas of every step are in the docstrings of the modules
below; the figures come from `notebooks/prompt.ipynb`.

| Module | Steps |
|---|---|
| `prompt.py` | the method (`transport_prompt`): optics, source, OMs, orders 0 and 1, response; the order-1 integral of one pencil in `y = tan(chi/2)` |
| `prompt_order0.py` | order 0: the closed form of the cone root (`order0_charge`, `order0_bins`) |
| `prompt_units.py` | order 1 of a source (`order1_of_cone`): units of one frozen cone each, the screen, the fine pass and its check |
| `order1_unit.py` | what an order-1 algorithm takes: a unit of light (`LightUnit`) and the OMs (`OMGeometry`) |
| `prompt_pencils.py` | pencils of the elements (`compress`) and their parent pixels: the coarse pencils of the screen and the hierarchy of the fine pass |
| `prompt_response.py` | the response: orders, bins, metadata, `save` and `load` |
| `receiver_prompt.py` | order 1 of grouped pencils at the OMs (`grouped_order1`), its coarse charge for the screen (`screened_order1`) |
| `_receiver_prompt_numba.py` | the compiled loop over the OMs: `full_spectrum_order1`, `band_order1` |
| `receiver_segment.py` | order 1 of straight segments at the OMs (`segment_order1`) |
| `prompt_reference.py` | slow reference of order 1 by adaptive quadrature, for the tests |

Tests: `tests/test_prompt.py` (the integral in `y` against `lighthit.single` and
`prompt_reference`, order 1 of a point element on a glass of 1 cm against the ring
reference, the OMs beyond `max_distance_m`), `tests/test_prompt_order0.py` (a
straight track against its closed form, no light when the cone root lies off the
element, a spectral cone against its frozen nodes), `tests/test_prompt_units.py`
(the fused unit, the screen against the run without it),
`tests/test_prompt_pencils.py` (the light of every parent pixel, the pencils
against their cell ranges), `tests/test_receiver_prompt.py`,
`tests/test_figures_prompt.py`.
The examples of the docstrings run on the synthetic kernel of
`lighthit.examples.glass_tables` (32 wavelength nodes over 350-610 nm, small
order-1 tables of its glass).

## The steps

```mermaid
flowchart LR
    S["source<br/>elements c0, c2, beta"] --> O0["order 0<br/>cone root, e^(-mu_t d*)"]
    S --> U["units of bands<br/>one frozen cone each"]
    U --> SC["screen<br/>coarse q1~ at every OM"]
    SC -->|"q0 + qe + m q1~ >= T"| F["fine pass<br/>pencils, groups, glass tables"]
    SC -->|"below T"| L1["level 1<br/>q1~ only"]
    F --> B["bins of the active OMs"]
    O0 --> B
```

Steps of `prompt.transport_prompt`: 1 optics (`spectral_tables`,
`acceptance_polynomial`), 2 source (`prepare_source`), 3 OMs (`select_oms`),
4 order 0 (`prompt_order0.order0_charge`), 5 order 1 (`prompt_units.order1_of_cone`:
the units `cone_units`, one for a frozen cone; the screen `screen_units`; the fine
pass by `grouped_order1` or `segment_order1`; the check of the screen), 6 the call again without the batch
tolerance near the threshold, 7 active OMs and the bins of order 0
(`prompt_order0.order0_bins`), 8 the response (`prompt_response`).

## Order 0

The cone root is the point on an emitting chord from which a photon on the
Cherenkov cone reaches the centre of the OM. If the root lies on the chord, the
photon flies a distance `d* = d_perp / sin(theta_c)` to the OM. An emitting chord
interval `da` illuminates a ring with area `2 pi d_perp sin(theta_c) da` measured
across the rays. The fluence at the OM is the photons per unit chord length
divided by this area per metre, with attenuation over `d*` and acceptance at
the arrival direction.

Every wavelength node evaluates the photon spectrum
`c0 / lambda^2 + c2 / (lambda^2 n^2)`. For a track element `c2 = -c0 / beta^2`.
The source's field 2 stores the magnitude `-c2`, so the code subtracts its
contribution. For a spectral cone the node contributes only where `beta n > 1`.
The wavelength weight, OM area and efficiency convert each node's fluence to
photoelectrons. The same sum fills the bins within each OM's time window.
See [the order-0 tests](../tests/test_prompt_order0.py) for a check against
the closed form.

## Response

`PromptTransportResponse` stores all-time charges and time bins in columns
for orders 0 and 1. Its metadata records the source and cone model, optics
and wavelength quadrature, OM selection, order-1 resolution levels and
run timings. `save` and `load` carry this record as JSON alongside the
arrays in a compressed NumPy archive. The viewer pads a third column and
uses `computed_orders` to mark order ≥ 2 as uncomputed.

## Order 1 at several OMs

A single sort orders the pencils of each cell by parent pixel and then by
child pixel. The parent precedes its children, so an OM that accepts the
parent can skip directly to the next family.

For a full spectrum or stored band with quadratic bounds, one compiled loop
(`full_spectrum_order1` or `band_order1`) computes all selected OMs together. The time budget applies to each OM
separately. Full-spectrum bins add the coarse, fine and exact passes in
that order. Band bins follow the order of the groups. The timing
`order1_eval_seconds` covers the entire batch. Group counts, refinements
and error bounds remain available for each OM in `order1_surface_numerics`.
Spectra without stored bounds use the individual table reads.

## Order 1 of one pencil

A photon leaves in the direction `s0` at the angle `theta` to the direction of an OM
at the distance `r`, scatters once by `chi` and flies to the OM. With
`y = tan(chi/2)` the path is linear, `S = r cos(theta) + r sin(theta) y`, and

    N1 = mu_s / (r sin theta) int_{tan(theta/2)}^inf dy e^(-mu_t S) p(cos chi) A(s1.n) 2 / (1 + y^2):

the `1/rho^2` of the second flight cancels against the Jacobian of `chi`, and the
`1/sin(theta)` left is integrable over the directions of the source
(`prompt.order1_integrand`, derivation in the module docstring). The integrand
starts at the forward peak of the HG function and falls with the excess path
`S - r = r sin(theta) (y - tan(theta/2))`:

![](figures/prompt/01-order1-in-y.png)

## Steps 1-4 on the synthetic kernel

A track of 10 m along `z` in the synthetic water and OMs from 2 to 500 m, half on the
Cherenkov cone of the middle of the track and half in its middle plane
(`notebooks/prompt.ipynb`). Step 1, the optics of the wavelength nodes; step 2, the
elements of the source; step 3, the estimate `q_est` of the OMs, computed within
`max_distance_m`; step 4, order 0 (the OMs in the middle plane farther than
`5 tan(theta_c)` m have their cone root off the track):

| | |
|---|---|
| ![](figures/prompt/02-optics.png) | ![](figures/prompt/03-source.png) |
| ![](figures/prompt/04-selection.png) | ![](figures/prompt/05-order0.png) |

## Screen

With the grouped algorithm and a nonzero threshold (and, for a spectral cone,
`selection_extra_charge`; `prompt.screen_applies`), a coarse order 1 `q1~` (angle cells of ratio `receiver_prompt.SCREEN_THETA_RATIO` =
0.3, coarse pencils of `screen_*`) selects the OMs of the fine pass,
`q0 + qe + m max(q1~ + eps, 0) >= T` with `m = screen_margin = 3`. If the
smallest `q1~/q1` of the fine OMs, `xi`, is below `1/m`, the selection is widened
(`receiver_prompt.check_screen`, step 5d of `prompt.py`): the OMs left at the screen with
`q0 + qe + max(q1~ + eps, 0)/xi >= T` get the fine pass, `xi` is taken again over
all fine OMs, and so on until no OM is added (at most one pass per computed OM).
The one assumption is that an OM left at the screen has a ratio `q1~/q1` no
smaller than the smallest measured one; with `xi = 0` every OM left at the screen
gets the fine pass.

Measured with `python scripts/prompt_screen.py` (Geant4 electrons 10 m beside the
centre of cluster 0, order-1 settings of the shower route, `qe` the orders 0 and
>= 2 of the shower route, threshold 0.01 pe; 2026-12-12). The column `s` is the
time of the second of two screened calls (the first compiles), one process; the
same call measured twice in the run differs by up to 0.1 s (10 GeV) and 1.1 s
(100 GeV), so the column shows no difference between the rows.

| electron | ratio | fine OMs | xi | missed | order 1 of the screened OMs, pe | max (qe + q1)/T of the screened OMs | s |
|---|---|---|---|---|---|---|---|
| 10 GeV, 10,012 steps, 11 OMs above T | 0.08 | 15 | 0.931 | 0 | 0.024 | 0.424 | 0.91 |
| | 0.3 | 15 | 0.912 | 0 | 0.024 | 0.424 | 0.74 |
| | 1.2 | 13 | 0.729 | 0 | 0.029 | 0.677 | 0.64 |
| 100 GeV, 100,219 steps, 37 OMs above T | 0.08 | 50 | 0.924 | 0 | 0.035 | 0.589 | 3.02 |
| | 0.3 | 50 | 0.911 | 0 | 0.035 | 0.589 | 2.86 |
| | 1.2 | 48 | 0.729 | 0 | 0.040 | 0.688 | 3.07 |

No OM above the threshold lost its fine pass, and no widening was needed. The
ratio 0.3 selects the same OMs as 0.08, with `xi` 0.91 for 0.92-0.93; 1.2
leaves two more OMs at the screen and lowers `xi` to 0.73. The value is kept.

The settings of the coarse pencils, each halved and doubled (the same run, ratio
0.3):

| setting | value | xi, 10 GeV | xi, 100 GeV |
|---|---|---|---|
| defaults | | 0.912 | 0.911 |
| `screen_cell_m` | 1 | 0.909 | 0.911 |
| | 4 | 0.861 | 0.846 |
| `screen_pixel_face` | 4 | 0.874 | 0.904 |
| | 16 | 0.909 | 0.913 |
| `screen_ring_nodes` | 12 | 0.879 | 0.857 |
| | 48 | 0.914 | 0.915 |
| `screen_refine_factor` | 2 | 0.878 | 0.907 |
| | 8 | 0.910 | 0.913 |

Every row selects the same fine OMs (15 and 50) and misses none. A doubled
setting changes `xi` by at most 0.004; a halved one lowers it by 0.03-0.07 on at
least one electron. The defaults are the coarsest values whose `xi` stays within
0.01 of the finer ones on both electrons.

## Estimate of the far OMs

An OM beyond `max_distance_m` is omitted when the estimate `q_est` of step 3 of
`prompt.py` stays below the threshold. `q_est` is a heuristic: ten times the
isotropic light of the nearest element without the scattering loss. Measured
with `python scripts/prompt_screen.py` ("Estimate") on the OMs within
`max_distance_m`, where the true `q0 + q1` is computed (order 0 by the point
quadrature, no screen):

| source | OMs | `q0 + q1 > q_est` | largest `(q0 + q1)/q_est` | at, m |
|---|---|---|---|---|
| electron 10 GeV | 721 | 0 | 0.051 | 78 |
| electron 100 GeV | 726 | 0 | 0.047 | 74 |
| track of 100 m, 10 m beside the centre | 829 | 0 | 0.017 | 47 |

The estimate never fell below the light; the closest it came is a factor 20.
The largest acceptance of the estimate, sampled on
`prompt.ACCEPTANCE_SAMPLES` = 257 cosines, equals that on 65537 cosines.

## Settings

What halving and doubling each default of `PromptConfig` changes, measured with
`python scripts/prompt_settings.py` on the Baikal-GVD kernel (2026-12-12). The
columns: the relative change of the summed order 1 of the OMs above the threshold
with the defaults, the largest relative change of one of them, and the time of the
call relative to the defaults.

Pencils of the grouped algorithm, 10 GeV electron with its cone frozen (5 OMs
above the threshold, 2.02 pe, 1.17 s):

| setting | value | order 1 | largest OM | time |
|---|---|---|---|---|
| `cell_m` = 0.5 | 0.25 | -0.40 % | 1.5 % | 1.30 |
| | 1 | +0.91 % | 3.4 % | 0.83 |
| `pixel_face` = 32 | 16 | +5.8 % | 20 % | 0.79 |
| | 64 | -1.7 % | 4.0 % | 1.64 |
| `ring_nodes` = 96 | 48 | -0.74 % | 4.5 % | 0.98 |
| | 192 | -0.67 % | 3.0 % | 1.05 |

The fused unit, the same electron with its spectral cone and `fuse_bands` (5 OMs,
1.93 pe, 5.48 s):

| setting | value | order 1 | largest OM | time |
|---|---|---|---|---|
| `fused_pixel_face` = 64 | 32 | +1.2 % | 2.9 % | 0.89 |
| | 128 | +0.23 % | 0.91 % | 1.57 |
| `fused_ring_nodes` = 192 | 96 | +0.004 % | 1.4 % | 1.06 |
| | 384 | +0.16 % | 0.67 % | 1.17 |

The segment algorithm on a track of 1 m 10 m beside the centre of cluster 0 (one
OM above the threshold, 0.065 pe, 20.3 s; one call on the 711 OMs it computes
takes 20 s on 1 m and 140 s on 10 m, so a longer track was not scanned):

| setting | value | order 1 | time |
|---|---|---|---|
| `a_gauss` = 3 | 2 | -2.9e-4 | 0.67 |
| | 6 | -1.3e-4 | 2.03 |
| `front_width_ns` = 2.5 | 1.25 | 0 | 1.58 |
| | 5 | 0 | 0.75 |
| `grade_ratio` = 0.3 | 0.15 | -1.7e-4 | 1.01 |
| | 0.6 | -1.1e-4 | 1.05 |
| `grade_min` = 1e-4 | 5e-5, 2e-4 | 0 | 1.03, 1.04 |
| `panel_max_relative` = 0.5 | 0.25, 1 | 0 | 1.02, 1.03 |
| `phi_w_panel` = 1 | 0.5 | -6.5e-5 | 1.30 |
| | 2 | -8.7e-5 | 0.89 |
| `phi_gauss` = 4 | 2 | -4.2e-5 | 0.85 |
| | 8 | -1.1e-4 | 1.35 |
| `phi_uniform` = 16 | 8 | 0 | 0.68 |
| | 32 | 0 | 1.69 |

The track needs `max_a_breaks` = 8 (the default 20,000 is a guard). The two
algorithms on the first steps of the 10 GeV electron (frozen cone, no screen):

| steps | segment, s | grouped, s | grouped/segment order 1 - 1 |
|---|---|---|---|
| 64 | 766 | 0.18 | +3.2e-4 |
| 128 | 1508 | 0.19 | -3.0e-3 |
| 256 | 2890 | 0.24 | -4.0e-3 |

`segment_max_elements` = 256 sends up to 256 elements to the segment algorithm.
`python scripts/prompt_algorithms.py` (2026-12-12; the output is in its
docstring) compares both on Geant4 electrons 10 m beside the centre of cluster 0
with the order-1 light that first enters the glass, integrated by adaptive
Gauss-Kronrod rules that share no table or pencil with either algorithm (halving
or doubling each of its settings changes it by at most 1.9e-4 in the sum and 7e-3
on one OM, section 0 of the script). It
computes the 20 OMs nearest to each electron (10-59 m), so that the segment
algorithm stays under 30 min; the spectral cone of the 1 GeV electron is left
out (its reference would take about 2 h). In the table, bias is
sum(q)/sum(q_ref) - 1 over the OMs (positive when the algorithm gives more light
than the reference), L1 the charge-weighted sum of |q - q_ref| over the sum of
q_ref, max OM the largest |q/q_ref - 1|, all in %, and s the time of one call on
a loaded machine:

| electron, cone | steps | segment: bias, L1, max OM | s | grouped: bias, L1, max OM | s | grouped, finer pencils: bias, L1, max OM | grouped, shower route: bias |
|---|---|---|---|---|---|---|---|
| 10 MeV, frozen | 15 | +0.13, 0.13, 0.8 | 8 | -0.73, 1.81, 30.8 | 0.04 | +0.29, 0.30, 10.1 | +0.26 |
| 30 MeV, frozen | 41 | +0.16, 0.16, 1.0 | 17 | -2.13, 2.13, 13.8 | 0.03 | -0.18, 0.19, 1.6 | -1.59 |
| 100 MeV, frozen | 105 | +0.15, 0.15, 1.0 | 40 | -1.26, 1.76, 8.3 | 0.06 | +0.08, 0.08, 0.9 | -0.76 |
| 300 MeV, frozen | 284 | +0.21, 0.21, 0.7 | 111 | -0.59, 0.59, 23.3 | 0.08 | -0.21, 0.25, 1.1 | -0.08 |
| 1 GeV, frozen | 1031 | +0.18, 0.18, 0.4 | 391 | +0.44, 0.75, 19.0 | 0.05 | -0.18, 0.19, 2.5 | +1.56 |
| 10 MeV, spectral | 15 | +0.13, 0.13, 0.8 | 6 | -0.25, 1.12, 34.4 | 0.21 | -0.03, 0.04, 2.5 | +0.19 |
| 30 MeV, spectral | 41 | +0.17, 0.17, 1.0 | 18 | -2.23, 2.73, 4.8 | 0.31 | -0.16, 0.18, 1.6 | -2.21 |
| 100 MeV, spectral | 105 | +0.15, 0.15, 0.9 | 40 | -0.96, 1.09, 27.7 | 0.56 | -0.05, 0.05, 0.7 | -0.14 |
| 300 MeV, spectral | 284 | +0.17, 0.17, 0.7 | 119 | +1.57, 1.61, 13.3 | 1.25 | -0.32, 0.33, 0.8 | -0.16 |

"Grouped" has the defaults of `PromptConfig`; "finer pencils" has `cell_m`,
`pixel_face` and `ring_nodes` four times finer (0.125 m, 128, 384) and takes at
most 2.3 s. The segment algorithm is within 0.21 % of the reference in the sum
and within 1.1 % on every OM. The grouped one with the defaults misses the bias of
0.6 % stated for it against the original steps on 6 of the 9
sources, by up to 2.2 %, and single OMs by up to 34 %; the order-1 settings of
the shower route (`ShowerConfig().prompt`, last column) give biases from -2.2 to
+1.6 %. The error comes from the pencils: four times finer pencils bring the bias
within 0.32 % and every OM within 10.1 %. `auto` therefore keeps the segment algorithm for
small sources.

The same on the Geant4 electrons of 10 and 100 GeV of the shower route
(`python scripts/prompt_shower_pencils.py`, 2026-12-13; the output is in its
docstring), frozen cone, against the same reference on every step. The
reference covers the 10 OMs nearest to the 10 GeV shower (9.9-50 m) and, at
100 GeV, the 7 of the 10 nearest (9.7-48.5 m) whose grouped order 1 reaches the
threshold T; all 10 would take 3.3 h. Merging steps into point emitters per cube
and direction pixel loses 11-35 % of the order 1 and is not used. Bias as above,
max OM over the OMs with q_ref >= T, s the time of the second of two calls on
these OMs, all on 4 threads:

| shower | grouped: bias, max OM, s | shower route settings: bias, max OM, s | finer pencils: bias, max OM, s |
|---|---|---|---|
| 10 GeV | +1.62, 1.74, 0.06 | +2.58, 2.64, 0.06 | -0.25, 0.26, 0.67 |
| 100 GeV | +1.03, 4.90, 0.20 | +2.01, 5.68, 0.21 | -0.30, 0.34, 3.52 |

The whole shower route (all OMs, its screen, spectral cone) takes 1.03 s
(order 1 and 0 of the prompt step 0.70 s) at 10 GeV and 6.17 s (4.28 s) at
100 GeV with `ShowerConfig().prompt`, and 1.46 s (1.14 s) and 12.06 s (10.20 s)
with the finer pencils on it.

Which setting carries the error (`refinements` of the same script, 2026-12-13,
on the stored references; the electrons of 10 MeV to 1 GeV as in the first table,
frozen cone, their references at the tolerance of the showers). Each cell is
bias, max OM in %; max OM over the OMs with q_ref >= T, over all OMs for 10 and
30 MeV where none reaches T. x2 and x4 refine `cell_m`, `pixel_face` and
`ring_nodes` together (x4 is the finer pencils above), the others one of them:

| source | defaults | x2 | cell x4 | pixel x4 | ring x4 | x4 |
|---|---|---|---|---|---|---|
| 10 MeV | -0.73, 30.80 | -0.15, 8.45 | -0.73, 30.80 | -1.34, 20.20 | -1.03, 12.20 | +0.29, 10.10 |
| 30 MeV | -2.13, 13.80 | -0.58, 13.00 | -2.13, 13.80 | -2.05, 13.70 | +3.33, 51.10 | -0.18, 1.61 |
| 100 MeV | -1.26, 0.32 | -0.44, 0.30 | -1.19, 0.30 | -0.85, 0.58 | -0.78, 0.19 | +0.08, 0.03 |
| 300 MeV | -0.59, 0.40 | +0.00, 0.18 | -0.87, 0.58 | -0.54, 0.50 | -0.44, 0.09 | -0.21, 0.25 |
| 1 GeV | +0.44, 2.84 | -0.55, 0.67 | -1.08, 1.44 | +0.07, 1.47 | -0.34, 3.71 | -0.18, 0.34 |
| 10 GeV | +1.62, 1.74 | -0.56, 0.65 | +0.56, 4.00 | -0.23, 0.31 | +0.85, 2.46 | -0.25, 0.26 |
| 100 GeV | +1.03, 4.90 | -0.43, 0.59 | +0.32, 2.31 | -0.28, 0.53 | +0.48, 3.94 | -0.30, 0.34 |

Time of the grouped order 1 on the OMs of the showers, s:

| shower | defaults | x2 | cell x4 | pixel x4 | ring x4 | x4 |
|---|---|---|---|---|---|---|
| 10 GeV | 0.06 | 0.21 | 0.14 | 0.20 | 0.08 | 0.67 |
| 100 GeV | 0.20 | 0.73 | 0.53 | 0.69 | 0.35 | 3.52 |

With the pencils refined by 2 the whole route takes 1.18 s (prompt step 0.86 s)
at 10 GeV and 8.12 s (6.25 s) at 100 GeV, against 1.09 s (0.77 s) and 6.15 s
(4.29 s) with the defaults in the same run. Refining by 2 keeps the bias within
0.58 % on all seven sources, refining by 4 within 0.30 %. No setting refined
alone does that: `pixel_face` alone brings the showers within 0.28 % and leaves
-2.05 % at 30 MeV, `cell_m` alone does not change the 10 and 30 MeV electrons,
and `ring_nodes` alone gives +3.33 % at 30 MeV.

`prompt_pencils.compress` on the 100,219 steps of the 100 GeV electron, 14
threads, median of 5 runs:

| ring nodes per range | 2^16 | 2^17 | 2^18 (default) | 2^19 | 2^20 |
|---|---|---|---|---|---|
| s | 0.074 | 0.072 | 0.085 | 0.078 | 0.091 |

The notebook runs the 10 GeV electron on the tables of the synthetic model: its
288 OMs by level against their distance, and orders 0 and 1 of the brightest OM
in the time bins (`python scripts/figures.py prompt` writes `06-screened-oms.png`
and `07-time-profiles.png`; both stay out of git).
