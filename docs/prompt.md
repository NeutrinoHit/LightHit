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

Measured with `python scripts/prompt_screen.py` on one cluster of Baikal-GVD
(Geant4 electrons 10 m beside the centre of its 288 OMs, order-1 settings of
the shower route, `qe` the orders 0 and >= 2 of the shower route, threshold
0.01 pe; 2026-12-26). The column `s` is the time of the second of two screened
calls (the first compiles) with 6 threads on a MacBook Pro M4 Pro.

| electron | ratio | fine OMs | xi | missed | order 1 of the screened OMs, pe | max (qe + q1)/T of the screened OMs | s |
|---|---|---|---|---|---|---|---|
| 10 GeV, 9584 steps, 9 OMs above T | 0.08 | 13 | 0.935 | 0 | 0.025 | 0.452 | 0.38 |
| | 0.3 | 13 | 0.921 | 0 | 0.025 | 0.452 | 0.35 |
| | 1.2 | 13 | 0.722 | 0 | 0.025 | 0.452 | 0.34 |
| 100 GeV, 96,490 steps, 35 OMs above T | 0.08 | 48 | 0.887 | 0 | 0.034 | 0.576 | 2.44 |
| | 0.3 | 48 | 0.876 | 0 | 0.034 | 0.576 | 2.40 |
| | 1.2 | 44 | 0.712 | 0 | 0.043 | 0.690 | 2.32 |

No OM above the threshold lost its fine pass, and no widening was needed. The
ratio 0.3 selects the same OMs as 0.08 and lowers `xi` by about 0.01; 1.2 leaves more
OMs at the screen at 100 GeV and lowers `xi` to 0.71. The value is kept.

The settings of the coarse pencils, each halved and doubled (the same run, ratio
0.3):

| setting | value | xi, 10 GeV | xi, 100 GeV |
|---|---|---|---|
| defaults | | 0.921 | 0.876 |
| `screen_cell_m` = 2 | 1 | 0.923 | 0.875 |
| | 4 | 0.901 | 0.878 |
| `screen_pixel_face` = 8 | 4 | 0.878 | 0.863 |
| | 16 | 0.927 | 0.858 |
| `screen_ring_nodes` = 24 | 12 | 0.851 | 0.787 |
| | 48 | 0.939 | 0.897 |
| `screen_refine_factor` = 4 | 2 | 0.883 | 0.863 |
| | 8 | 0.926 | 0.858 |

Every row misses no OM and selects 13 fine OMs at 10 GeV and 48 at 100 GeV. The
finer pencils change `xi` by at most 0.02. Fewer pixels, ring nodes or refinements lower
it by 0.01 to 0.09; every value stays far above `1/m` = 0.33.

## Estimate of the far OMs

An OM beyond `max_distance_m` is omitted when the estimate `q_est` of step 3 of
`prompt.py` stays below the threshold. `q_est` is a heuristic: ten times the
isotropic light of the nearest element without the scattering loss. Measured
with `python scripts/prompt_screen.py` ("Estimate") on the OMs within
`max_distance_m`, where the true `q0 + q1` is computed (order 0 by the point
quadrature, no screen):

| source | OMs | `q0 + q1 > q_est` | largest `(q0 + q1)/q_est` | at, m |
|---|---|---|---|---|
| electron 10 GeV | 288 | 0 | 0.056 | 19 |
| electron 100 GeV | 288 | 0 | 0.052 | 17 |
| track of 100 m, 10 m beside the centre | 288 | 0 | 0.016 | 41 |

The estimate never fell below the light; the closest it came is a factor 18.
The largest acceptance of the estimate, sampled on
`prompt.ACCEPTANCE_SAMPLES` = 257 cosines, equals that on 65537 cosines.

## Settings

### Pencils

`python scripts/route_speed/order1_settings.py EVENT.npz` (2026-12-26) runs the
shower route on Geant4 electrons in the Baikal-GVD array with other pencils and
compares the order 1 with pencils of 0.0625 m, 384 pixels and 768 azimuths, all on the
shared cone of the bands (its own error is in "One cone for all bands" below). An
electron of 10 MeV to 1 GeV passes 5 m beside an OM. The one of 100 GeV passes at 10 m
or at 3 m. The one of 1 TeV is an event of the array; its steps are taken in the
emission cells of the route. Each cell of the table is the largest relative error
of an OM (OMs with 1 pe of order 1, else the brightest), %:

| `cell_m`, `pixel_face`, `ring_nodes` | 10 MeV | 30 MeV | 100 MeV | 300 MeV | 1 GeV | 100 GeV, 10 m | 100 GeV, 3 m | 1 TeV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5, 32, 96 | 0.06 | 0.05 | 5.35 | 0.91 | 0.39 | 5.24 | 2.47 | 14.39 |
| 0.5, 64, 192 | 0.04 | 0.97 | 1.33 | 0.10 | 0.00 | 0.74 | 0.13 | 3.23 |
| 0.5, 96, 192 | 0.02 | 0.13 | 0.65 | 0.13 | 0.17 | 0.50 | 0.09 | 0.91 |
| 0.25, 64, 192 | 0.04 | 0.97 | 0.09 | 0.02 | 0.02 | 0.70 | 0.03 | 2.91 |
| 0.25, 128, 192 | 0.02 | 0.04 | 0.03 | 0.05 | 0.02 | 0.21 | 0.03 | 0.54 |
| **0.25, 128, 384** (routes) | 0.05 | 0.00 | 0.04 | 0.01 | 0.05 | 0.05 | 0.05 | 0.34 |
| 0.125, 128, 192 | 0.02 | 0.04 | 0.03 | 0.05 | 0.00 | 0.17 | 0.04 | 0.52 |
| **0.125, 128, 384** (defaults) | 0.05 | 0.00 | 0.04 | 0.01 | 0.02 | 0.05 | 0.04 | 0.28 |

The same runs in units of the Poisson error of an OM and of a time bin (a bin
counted as at least 0.1 pe), and the time of orders 0 and 1 on 12 threads of a
machine shared with other work:

| Pencils | OM, 100 GeV at 10 / 3 m | 1 TeV | bin, 100 GeV at 10 / 3 m | 1 TeV | s, 1 GeV | s, 100 GeV | s, 1 TeV |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0.5, 32, 96 | 0.031 / 0.031 | 0.293 | 0.037 / 0.042 | 0.285 | 0.71 | 5.6 | 3.7 |
| 0.5, 64, 192 | 0.006 / 0.007 | 0.052 | 0.009 / 0.041 | 0.046 | 0.71 | 6.5 | 4.6 |
| 0.5, 96, 192 | 0.007 / 0.003 | 0.015 | 0.009 / 0.041 | 0.031 | 0.74 | 7.3 | 3.7 |
| 0.25, 64, 192 | 0.006 / 0.006 | 0.041 | 0.007 / 0.025 | 0.057 | 0.75 | 7.3 | 4.0 |
| 0.25, 128, 192 | 0.005 / 0.002 | 0.005 | 0.005 / 0.021 | 0.016 | 0.87 | 10.7 | 5.5 |
| **0.25, 128, 384** (routes) | 0.002 / 0.001 | 0.003 | 0.004 / 0.024 | 0.016 | 0.97 | 10.4 | 6.6 |
| 0.125, 128, 192 | 0.005 / 0.002 | 0.005 | 0.005 / 0.008 | 0.006 | 0.92 | 12.2 | 7.4 |
| **0.125, 128, 384** (defaults) | 0.001 / 0.001 | 0.003 | 0.002 / 0.009 | 0.008 | 1.05 | 13.8 | 9.4 |

Pixels set the charge of an OM and cells set the time bins near the shower. The
shower and muon routes take `prompt.ROUTE_PENCILS`, the defaults with a cell of
0.25 m. For a quick look `replace(ShowerConfig().prompt, cell_m=0.5,
pixel_face=96, ring_nodes=192, fused_pixel_face=96, fused_ring_nodes=192)` saves
30 % of the time of a 100 GeV shower and keeps an OM within 1 %.

### One cone for all bands

With `fuse_bands` (the shower route, the secondaries of a muon) the elements that
emit at every wavelength node take one Cherenkov cone for all nodes. It opens at
the mean index of the light left after `L` = 40 m of water,

    n = sum_b s0_b exp(-mua_b L) n_b / sum_b s0_b exp(-mua_b L),

`prompt_units.shared_cone_index`. An OM sees the light that the water let through;
the mean over the emitted light (`L` = 0) opens the cone too wide by the light that
is absorbed on the way.

`python scripts/route_speed/shared_cone.py EVENT.npz` (2026-12-29) compares the order 1
with a cone at the index of every node, on the Geant4 events of 1 TeV in the
Baikal-GVD array. "electron, 4 m" is the electron moved until an OM lies at 4 m from
the centre of its light on the Cherenkov ray. Each cell is the rms / the largest
relative error of an OM with at least 0.1 pe of order 1, %:

| event | OMs | `L` = 0 | 20 m | **40 m** | shift of an OM at 40 m, Poisson errors |
|---|---:|---:|---:|---:|---:|
| electron | 18 | 0.71 / 1.14 | 0.31 / 0.57 | 0.12 / 0.27 | 0.004 |
| electron, 20 m | 16 | 0.82 / 1.57 | 0.39 / 0.80 | 0.17 / 0.34 | 0.010 |
| electron, 10 m | 13 | 0.82 / 1.40 | 0.40 / 0.66 | 0.21 / 0.42 | 0.021 |
| electron, 4 m | 14 | 0.75 / 1.85 | 0.40 / 0.93 | 0.24 / 0.52 | 0.033 |
| `nu_e` | 18 | 0.63 / 1.14 | 0.29 / 0.67 | 0.15 / 0.42 | 0.003 |
| `nu_mu` | 14 | 0.48 / 0.76 | 0.19 / 0.30 | 0.08 / 0.17 | 0.002 |
| `nu_tau` | 18 | 0.57 / 0.99 | 0.26 / 0.48 | 0.12 / 0.22 | 0.001 |
| muon | 11 | 0.11 / 0.29 | 0.15 / 0.45 | 0.21 / 0.64 | 0.006 |

One path serves every distance. The OMs close to a source want a shorter one: the
muon passes near its brightest OMs, and there 40 m is worse than the emitted light,
by 0.005 of the Poisson error of an OM. The summed order 1 moves by at most
0.4 % with 40 m.

A cone per node takes 5 to 7 times the time of the event for the electron (340-390 s
against 45-64 s on 8 threads) and 18 times for the muon (914 s against 50 s).

Photons followed one by one from a synthetic shower of 500 m of track, at the OM with
the most light (37 m away, near the cone): order 1 is 0.27 % below them with an error
of 0.22 % of the photons; with the mean over the emitted light it was 2.6 % below.

### Straight tracks

What halving and doubling each setting changes, `python scripts/prompt_settings.py`
(2026-12-12): the relative change of the order 1 and the time relative to the
defaults.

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
algorithms on the first steps of the 10 GeV electron (frozen cone, no screen,
pencils of 0.5 m, 32 pixels and 96 azimuths):

| steps | segment, s | grouped, s | grouped/segment order 1 - 1 |
|---|---|---|---|
| 64 | 766 | 0.18 | +3.2e-4 |
| 128 | 1508 | 0.19 | -3.0e-3 |
| 256 | 2890 | 0.24 | -4.0e-3 |

Light elements therefore take the grouped algorithm at every size, and a
`CherenkovTrack` the segment one.

### Against an independent reference

`python scripts/prompt_algorithms.py` (2026-12-12; the output is in its
docstring) compares both on Geant4 electrons 10 m beside the centre of cluster 0
with the order-1 light that first enters the glass, integrated by adaptive
Gauss-Kronrod rules that share no table or pencil with either algorithm (halving
or doubling each of its settings changes it by at most 1.9e-4 in the sum and 7e-3
on one OM, section 0 of the script). It
computes the 20 OMs nearest to each electron (10-59 m); the spectral cone of the
1 GeV electron is left out (its reference would take about 2 h). In the table, bias is
sum(q)/sum(q_ref) - 1 over the OMs (positive when the algorithm gives more light
than the reference), L1 the charge-weighted sum of |q - q_ref| over the sum of
q_ref, max OM the largest |q/q_ref - 1|, all in %, and s the time of one call on
a loaded machine. "Grouped" has the defaults, "coarse pencils" 0.5 m, 32 pixels
and 96 azimuths:

| electron, cone | steps | segment: bias, L1, max OM | s | grouped: bias, L1, max OM | grouped, coarse pencils: bias, L1, max OM |
|---|---|---|---|---|---|
| 10 MeV, frozen | 15 | +0.13, 0.13, 0.8 | 8 | +0.29, 0.30, 10.1 | -0.73, 1.81, 30.8 |
| 30 MeV, frozen | 41 | +0.16, 0.16, 1.0 | 17 | -0.18, 0.19, 1.6 | -2.13, 2.13, 13.8 |
| 100 MeV, frozen | 105 | +0.15, 0.15, 1.0 | 40 | +0.08, 0.08, 0.9 | -1.26, 1.76, 8.3 |
| 300 MeV, frozen | 284 | +0.21, 0.21, 0.7 | 111 | -0.21, 0.25, 1.1 | -0.59, 0.59, 23.3 |
| 1 GeV, frozen | 1031 | +0.18, 0.18, 0.4 | 391 | -0.18, 0.19, 2.5 | +0.44, 0.75, 19.0 |
| 10 MeV, spectral | 15 | +0.13, 0.13, 0.8 | 6 | -0.03, 0.04, 2.5 | -0.25, 1.12, 34.4 |
| 30 MeV, spectral | 41 | +0.17, 0.17, 1.0 | 18 | -0.16, 0.18, 1.6 | -2.23, 2.73, 4.8 |
| 100 MeV, spectral | 105 | +0.15, 0.15, 0.9 | 40 | -0.05, 0.05, 0.7 | -0.96, 1.09, 27.7 |
| 300 MeV, spectral | 284 | +0.17, 0.17, 0.7 | 119 | -0.32, 0.33, 0.8 | +1.57, 1.61, 13.3 |

The grouped algorithm takes at most 2.3 s on these sources. At 10 and 30 MeV
the 20 OMs together hold 8e-4 and 3e-3 pe. Two other electrons, of 10 and
30 MeV at 12.5-59.9 m (2026-12-26, frozen cone), give the grouped algorithm a bias of -0.12 %
and -0.82 % with a largest OM of 0.5 % and 2.0 %, and the coarse pencils +0.24 %
and -2.4 % with 15 % and 9.3 %.

The same on the Geant4 electrons of 10 and 100 GeV of the shower route
(`python scripts/prompt_shower_pencils.py`, 2026-12-13; the output is in its
docstring), frozen cone, against the same reference on every step. The
reference covers the 10 OMs nearest to the 10 GeV shower (9.9-50 m) and, at
100 GeV, the 7 of the 10 nearest (9.7-48.5 m) whose grouped order 1 reaches the
threshold T; all 10 would take 3.3 h. Merging steps into point emitters per cube
and direction pixel loses 11-35 % of the order 1 and is not used. Bias as above,
max OM over the OMs with q_ref >= T, s the time of the second of two calls on
these OMs, all on 4 threads:

| shower | grouped: bias, max OM, s | coarse pencils: bias, max OM, s |
|---|---|---|
| 10 GeV | -0.25, 0.26, 0.67 | +1.62, 1.74, 0.06 |
| 100 GeV | -0.30, 0.34, 3.52 | +1.03, 4.90, 0.20 |

`refinements` of the same script refines one setting of the coarse pencils at a
time (2026-12-13, on the stored references; the electrons of 10 MeV to 1 GeV as in
the first table, frozen cone, their references at the tolerance of the showers).
Each cell is bias, max OM in %; max OM over the OMs with q_ref >= T, over all OMs
for 10 and 30 MeV where none reaches T. x2 and x4 refine the three settings
together (x4 gives the defaults), the others one of them:

| source | coarse | x2 | cell x4 | pixel x4 | ring x4 | x4 |
|---|---|---|---|---|---|---|
| 10 MeV | -0.73, 30.80 | -0.15, 8.45 | -0.73, 30.80 | -1.34, 20.20 | -1.03, 12.20 | +0.29, 10.10 |
| 30 MeV | -2.13, 13.80 | -0.58, 13.00 | -2.13, 13.80 | -2.05, 13.70 | +3.33, 51.10 | -0.18, 1.61 |
| 100 MeV | -1.26, 0.32 | -0.44, 0.30 | -1.19, 0.30 | -0.85, 0.58 | -0.78, 0.19 | +0.08, 0.03 |
| 300 MeV | -0.59, 0.40 | +0.00, 0.18 | -0.87, 0.58 | -0.54, 0.50 | -0.44, 0.09 | -0.21, 0.25 |
| 1 GeV | +0.44, 2.84 | -0.55, 0.67 | -1.08, 1.44 | +0.07, 1.47 | -0.34, 3.71 | -0.18, 0.34 |
| 10 GeV | +1.62, 1.74 | -0.56, 0.65 | +0.56, 4.00 | -0.23, 0.31 | +0.85, 2.46 | -0.25, 0.26 |
| 100 GeV | +1.03, 4.90 | -0.43, 0.59 | +0.32, 2.31 | -0.28, 0.53 | +0.48, 3.94 | -0.30, 0.34 |

No setting refined alone brings every source within 0.5 %.

### Pencils in parallel

`prompt_pencils.compress` on the 100,219 steps of the 100 GeV electron, 14
threads, median of 5 runs:

| ring nodes per range | 2^16 | 2^17 | 2^18 (default) | 2^19 | 2^20 |
|---|---|---|---|---|---|
| s | 0.074 | 0.072 | 0.085 | 0.078 | 0.091 |

The notebook runs the 10 GeV electron on the tables of {doc}`use/03-tables`: its
288 OMs by level against their distance, and orders 0 and 1 of the brightest OM
in the time bins.

![](figures/prompt/06-screened-oms.png)
![](figures/prompt/07-time-profiles.png)
