# Muon preview and OM selection

Before the full solve of a muon event, the muon route
([muon-route.md](muon-route.md), steps 3-4) estimates the scattered light of
every OM cheaply and chooses the OMs that get the full solve. Four modules
do it:

| module | concept |
|---|---|
| `lighthit.muon.positive_fluence` | the fluence atlas of a point Cherenkov emitter, by order of scattering, with its sampling spread |
| `lighthit.muon.angular_preview` | arrival-direction moments of the atlas: the preview with the real OM acceptance and orientation |
| `lighthit.muon.preview` | groups of the light elements, the atlas lookup, the forced OMs |
| `lighthit.muon.adaptive_screen` | the selection: score, sentinels, rounds that check the preview against the solved OMs |

The order >=2 of the muon's secondaries in the full solve is applied by
`lighthit.muon.point_ge2_blas` (batched matrix products of the point
operator); its last section here shows one check of it.

The formulas are in the module docstrings; this page goes through the steps
with the figures of `notebooks/muon_preview.ipynb`
(`lighthit.figures.muon_preview`).

## The flow

```mermaid
flowchart TD
    P["photon paths from a point<br/>order 1 and order >= 2, weights w"] -->|"cells of rho, z about the cone<br/>sum w / (N V), times the Cherenkov light"| A["atlas D_o(beta, rho, z)<br/>m^-2 nm^-1, and its spread"]
    P -->|"arrival directions"| M["moments M_ij of every cell"]
    E["light elements of the event<br/>C0, C2 in photons nm"] -->|"4 m cells, direction cells, velocity class"| G["groups<br/>x_g, axis, beta_g, C0, extent R_g"]
    A --> Q["lookup at every OM<br/>F_j,o = sum_g C0 D_o"]
    G --> Q
    Q -->|"area times largest acceptance"| PV["preview Q_j,o and spread"]
    Q -->|"near or uncertain"| F["forced OMs"]
    M -->|"real acceptance and orientation"| AP["preview for the OMs left out"]
    PV --> S["selection: score, sentinels, rounds"]
    F --> S
    S -->|"selected OMs"| FS["full solve<br/>order >= 2 of the secondaries: point_ge2_blas"]
    FS -->|"solved charges reopen clusters, grow the margin"| S
```

## Step by step

### Paths and weights (`positive_fluence`, steps 1-2)

Photons start at the origin along the cone, fly
$\mathrm{Exp}(1)$ mean free paths, scatter with Henyey-Greenstein angles;
order 1 has one scattering, order $\ge 2$ draws $n \ge 2$ scatterings with
$P(n) = q^{n-2}(1-q)$, $q = 0.5$. The endpoint (collision $n+1$) with the
weight $w = p^n/(\mu_t P(n))$ estimates the fluence; the mean weight is
the integral of the fluence over space, $p^2/\mu_a$ for order $\ge 2$:

![scatterings](figures/muon_preview/01-photon-paths.png)
![mean weight](figures/muon_preview/02-weight-means.png)

### Atlas (`positive_fluence`, steps 3-4)

Per cell of the $(\rho, z)$ grid about the source axis

$$
\Phi_{ab} = \frac{\sum w_i}{N V_{ab}}, \qquad
\sigma_{ab} = \frac{\sqrt{\sum w_i^2}}{N V_{ab}} .
$$

The figure shows the synthetic water of `lighthit.medium.synthetic_medium`,
$\beta = 1$, $n = 1.35$, per emitted photon (m$^{-2}$):

![order 1](figures/muon_preview/03-fluence-map.png)
![order >=2](figures/muon_preview/04-fluence-map.png)

The atlas of the data bundle is built by
`tools/tables/build_positive_fluence.py` with the water and OM spectrum of the
bundle; each wavelength node adds its Cherenkov light
$s_\lambda (1 - 1/(\beta n_\lambda)^2)\,\Phi$, so the atlas $D$ is in
m$^{-2}$ nm$^{-1}$ and $C_0 D$ (with $C_0$ in photons nm) in photons per
m$^2$.

### Lookup (`positive_fluence`, step 5)

A lookup is linear in $\rho$ and $\beta$ between the nodes and takes the
cell in $z$:

![lookup](figures/muon_preview/05-atlas-lookup.png)

### Atlas against the RTE

`tests/test_muon_preview.py::test_point_source_preview_against_the_rte`
compares the preview of one point emitter, built as above, with the cone
average of `lighthit.green.PointGreenSolver` (orders 1 and $\ge 2$);
`test_bundle_atlas_against_the_rte_summed_over_wavelengths` compares the
selection atlas of the glass bundle at $\beta = 1$ with the RTE summed over
its 32 wavelength nodes. Off the Cherenkov ridge both agree within the
normal tolerance of their spreads (16 comparisons at a false alarm of
$10^{-3}$: 4.0 $\sigma$; the bundle atlas at most 2.9 $\sigma$). On the
ridge the fluence changes faster than the cells and the cell value lies
below the point value: on the bundle atlas the cell over the point value is
0.18 and 0.17 for order 1, 0.49 and 0.60 for order $\ge 2$ on the two ridge
cells of the test (`pytest -s` prints them). This error is not in
$\sigma$, one reason why the selection uses a margin. The notebook prints
the comparison of the synthetic atlas.

### Arrival directions and the acceptance (`angular_preview`, steps 1-4)

The same paths give per cell the moments of the arrival direction; the OM
acceptance, a Legendre series of degree 3, is contracted with them in the
power form. The figures use the acceptance of the OM of
Baikal-GVD (`lighthit.baikal_model`):

![arrival directions](figures/muon_preview/06-arrival-moments.png)
![acceptance](figures/muon_preview/07-acceptance-curve.png)
![orientation](figures/muon_preview/08-orientation-response.png)

### Groups (`preview`, step 1)

Elements are grouped by a 4 m spatial cell, the cells of their direction
components, the velocity class and the primary flag. A group keeps
$\sum C_0$ and $\sum C_2$, so its light at every index equals that of its
members:

![groups](figures/muon_preview/09-source-groups.png)

### Preview and forced OMs (`preview`, steps 2-5)

Every group is looked up at every OM; the charge is the atlas times $C_0$,
the OM area and the largest value of the acceptance. An OM is forced into
the full solve when a member of a group may come closer to it than the
near end of the order $\ge 2$ tables, 3 m
(`KernelConfig.radial_range_m[0]`): the distance to the group centre minus
the group extent $R_g$ is below 3 m. It is also forced when its spread
exceeds a quarter of its estimate and the estimate plus four spreads
reaches an eighth of the threshold. The preview with the real acceptance
and orientation (`angular_preview`) is kept for the OMs left out.

The lookups (`preview.screen_points`, `angular_preview.angular_points`) run
over the OMs in parallel, in `numba.get_num_threads()` blocks of OMs; each
OM sums its groups in their order on one thread, so the result is the same
bit for bit on any number of threads
(`tests/test_angular_preview.py::test_lookups_are_the_same_on_one_thread_and_on_all`).
The three lookups of the route (the atlas, the selection-only proposal atlas
and the lookup with the OM orientation) on the golden muons
(`NUMBA_NUM_THREADS=4 LIGHTHIT_DATA=... PYTHONPATH=src:experiments python
scripts/muon_preview/preview_threads.py`, stored in
`scripts/muon_preview/preview_threads.txt`):

| muon | group-OM pairs per lookup | 1 thread, s | 4 threads, s | speed-up |
|---|---|---|---|---|
| 1 TeV | 68 513 760 | 8.07 | 2.15 | 3.76 |
| 300 GeV | 48 790 080 | 7.00 | 2.06 | 3.40 |

Times are the three lookups together, median of three calls, measured on
2026-12-13 with other jobs running on the machine.

### Selection (`adaptive_screen`)

The OMs with $Q^{(0)} + m P \ge T$ (step 1), the forced ones and one
sentinel per string (step 2) are solved; a solved OM that the score put below the threshold but is
above it reopens its cluster; the margin grows to $s$ times the largest
observed ratio of solved to preview scattered charge. The selection on the
golden muons, with every OM solved afterwards for the comparison
(`LIGHTHIT_DATA=... PYTHONPATH=src:experiments python scripts/muon_preview/selection.py`,
glass bundle, threshold 0.01 pe, 1440 OMs; the output is stored in
`scripts/muon_preview/selection.txt`):

| muon | elements | groups | OMs selected (sentinels) | OMs at or above $T$ | missed | full / preview, OMs above $T/8$ | selection, s | the other OMs, s |
|---|---|---|---|---|---|---|---|---|
| bundle 1 TeV | 293729 | 46731 | 76 (19) | 32 | 0 | 0.038 .. 1.03 (77 OMs) | 49 | 518 |
| Geant4 300 GeV | 205228 | 32710 | 84 (9) | 60 | 0 | 0.106 .. 1.03 (110 OMs) | 55 | 262 |

No OM was forced by the preview on these muons, and the margin stayed at
its starting value 2.

The notebook draws a muon of 100 GeV in one cluster of Baikal-GVD: the preview against
the full solve, the scores and the selected OMs. No OM above the threshold is left out.

![](figures/muon_preview/10-preview-against-full.png)
![](figures/muon_preview/12-preview-scores.png)
![](figures/muon_preview/14-selected-oms.png)

### Order $\ge 2$ of the full solve (`point_ge2_blas`)

The order $\ge 2$ light of the secondaries is a sum over point-OM pairs,
done as matrix products of design rows and table coefficients. For an
isotropic point and OM with the coefficient of $\tau^0$ equal to 1 it is
the attenuated inverse square; the two agree to round-off
(`tests/test_point_ge2_blas.py` checks this case and a plain numpy sum of
the formula):

![point operator](figures/muon_preview/16-point-operator-radial.png)

The same operator one pair at a time, with Horner's rule for the radial
cubic, is `lighthit.muon.point_ge2.apply_point_spectral` (`backend='scalar'`):
its docstring writes the operator and its eight steps (frame and clock, pair
geometry, OM axis, rotation of the source harmonics, angular weight, radial
table, scale and phase, sum). It is the reference of the BLAS backend and is
checked against the complex-field route `lighthit.basis_response.response_per_band`
(`tests/test_point_ge2.py`).

## Approximations and what is not certified

* The atlas is a Monte Carlo histogram: $\sigma$ is its sampling spread
  only; interpolation in $\rho$ and $\beta$, the cell in $z$ and the
  grouping add errors that $\sigma$ does not contain.
* The preview is an estimate, not a bound: OMs left out are marked
  (`metadata["fine_charge_mask"]`), and nothing is certified dark
  (`inactivity_certified=False`).
* The constants of the selection leave a wide margin. `python
  scripts/settings_scan.py --muon EVENT.npz ...` on Geant4 muons of 300 GeV and
  1 TeV (24 and 54 active OMs, 2026-12-26) gives the same light, within 3e-12 of the
  Poisson error, with `CELL_M` 2 and 8 m (4), `DIRECTION_STEP` 0.25 and 0.75 (0.5),
  `UNCERTAIN_FRACTION` 1/8 and 1/2 (1/4), `SPREAD_MULTIPLE` 0, 2 and 8 (4),
  `REACH_FRACTION` 1/16, 1/4 and 1/2 (1/8), the margin 1, 1.5 and 4 (2),
  `feedback_safety` 1 and 3 (1.5), `sentinel_fraction` 1/256 and 1/16 (1/64),
  `max_rounds` 2 and 6 (3), `maximum_margin` 32 and 512 (128) and `BLIND_FRACTION`
  1e-5 and 1e-11 (1e-8). `BLIND_FRACTION` does not change the
  blind test of an informative OM with solved scattered charge above
  `REACH_FRACTION` $T$: below `REACH_FRACTION / maximum_margin` of the
  threshold (1/1024 for the defaults) the margin bound already forces every
  OM. For an informative OM with less solved scattered charge it decides
  whether the OM enters the ratio.
