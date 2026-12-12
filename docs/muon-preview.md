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
operator); it is described in its module docstring.

The formulas are in the module docstrings; this page goes through the steps
with the figures of `notebooks/muon_preview.ipynb`
(`lighthit.figures.muon_preview`).

## Step by step

### Atlas (`positive_fluence`, steps 1-4)

Photons start at the origin along the cone, fly
$\mathrm{Exp}(1)$ mean free paths, scatter with Henyey-Greenstein angles;
order 1 has one scattering, order $\ge 2$ draws $n \ge 2$ scatterings with
$P(n) = q^{n-2}(1-q)$. The endpoint (collision $n+1$) with the weight
$w = p^n/(\mu_t P(n))$ estimates the fluence; per cell of the
$(\rho, z)$ grid about the source axis

$$
\Phi_{ab} = \frac{\sum w_i}{N V_{ab}}, \qquad
\sigma_{ab} = \frac{\sqrt{\sum w_i^2}}{N V_{ab}} .
$$

The figure shows the synthetic water of `lighthit.medium.synthetic_medium`,
$\beta = 1$, $n = 1.35$:

![order 1](figures/muon_preview/01-fluence-map.png)
![order >=2](figures/muon_preview/02-fluence-map.png)

The atlas of the data bundle is built by
`tools/tables/build_positive_fluence.py` with the water and OM spectrum of the
bundle; each wavelength node adds its Cherenkov light per unit $C_0$,
$s_\lambda (1 - 1/(\beta n_\lambda)^2)$.

### Atlas against the RTE

`tests/test_muon_preview.py::test_point_source_preview_against_the_rte`
compares the preview of one point emitter, built as above, with the cone
average of `lighthit.green.PointGreenSolver` (orders 1 and $\ge 2$). Off the
Cherenkov ridge the two agree within four sampling spreads
(`preview.SPREAD_MULTIPLE`). On the ridge the fluence changes faster than
the cells and the cell value lies below the point value; this error is not
in $\sigma$, one reason why the selection uses a margin. The notebook prints
the comparison.

### Groups (`preview`, step 1)

Elements are grouped by a 4 m spatial cell, the cells of their direction
components, the velocity class and the primary flag. A group keeps
$\sum C_0$ and $\sum C_2$, so its light at every index equals that of its
members:

![groups](figures/muon_preview/03-source-groups.png)

### Preview and forced OMs (`preview`, steps 2-5)

Every group is looked up at every OM; the charge is the fluence times the OM
area and the largest value of the acceptance. An OM is forced into the full
solve when a group is within 3 m, or when its spread exceeds a quarter of
its estimate and the estimate plus four spreads reaches an eighth of the
threshold. The preview with the real acceptance and orientation
(`angular_preview`) is kept for the OMs left out.

### Selection (`adaptive_screen`)

The OMs with $Q^{(0)} + m P \ge T$, the forced ones and one sentinel per
string are solved; a solved OM that the score put below the threshold but is
above it reopens its cluster; the margin grows to $s$ times the largest
observed ratio of solved to preview scattered charge. The selection on the
golden muons, with every OM solved afterwards for the comparison
(`LIGHTHIT_DATA=... PYTHONPATH=src:experiments python scripts/muon_preview/selection.py`,
glass bundle, threshold 0.01 pe, 1440 OMs):

| muon | elements | groups | OMs selected (sentinels) | OMs at or above $T$ | missed | full / preview, OMs above $T/8$ | selection, s | the other OMs, s |
|---|---|---|---|---|---|---|---|---|
| bundle 1 TeV | 293729 | 46731 | 76 (19) | 32 | 0 | 0.038 .. 1.03 (77 OMs) | 62 | 511 |
| Geant4 300 GeV | 205228 | 32710 | 84 (9) | 60 | 0 | 0.106 .. 1.03 (110 OMs) | 38 | 251 |

No OM was forced by the preview on these muons, and the margin stayed at
its starting value 2.

The figures of the preview against the full solve, of the selected OMs and
of the rounds are drawn on the 100 GeV muon of the data bundle; they use the
private water and OM calibration and are rendered locally only
(`python scripts/figures.py muon_preview`, not committed).

## Approximations and what is not certified

* The atlas is a Monte Carlo histogram: $\sigma$ is its sampling spread
  only; interpolation in $\rho$ and $\beta$, the cell in $z$ and the
  grouping add errors that $\sigma$ does not contain.
* The preview is an estimate, not a bound: OMs left out are marked
  (`metadata["fine_charge_mask"]`), and nothing is certified dark
  (`inactivity_certified=False`).
* The constants of the grouping, the forced rule and the screen defaults
  are the values of the code before the rewrite; the selection with them is
  measured on the golden muons, the constants themselves were not tuned by a
  recorded measurement.
