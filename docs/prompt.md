# Orders 0 and 1 in physical time

`TransportKernel.transport_prompt(source, config)` computes the light that reaches
the OMs unscattered (order 0) and scattered exactly once (order 1), in physical
time and without the RTE tables of the kernel. The shower route calls it for order
1 (order 0 there is the direct ring, `direct-ring.md`); `lighthit.shower_basis`
calls it for the prompt orders of its hybrid response. The muon routes call the
order-1 step `prompt.order1` directly. Order 1 is counted where a photon first
enters the glass of an OM, from the glass tables of the data bundle (`order1.md`,
`order1-tables.md`). The formulas of every step are in the docstrings of the modules
below; the figures come from `notebooks/prompt.ipynb`.

| Module | Steps |
|---|---|
| `prompt.py` | the method: optics, source, OMs, order 0, order 1 with the screen, bins, the response; the order-1 integral of one pencil in `y = tan(chi/2)` |
| `_prompt_screen.py` | parent pixels of the pencils: the coarse pencils of the screen and the hierarchy of the fine pass |
| `receiver_prompt.py` | order 1 of grouped pencils at the OMs (`grouped_order1`) |
| `receiver_segment.py` | order 1 of straight segments at the OMs (`segment_order1`) |
| `prompt_reference.py` | slow reference of order 1 by adaptive quadrature, for the tests |

Tests: `tests/test_prompt.py` (the integral in `y` against `lighthit.single` and
`prompt_reference`, order 1 of a point element on a glass of 1 cm against the ring
reference, order 0 of a straight track against its closed form, the screen against
the run without it, the pencils against their cell ranges),
`tests/test_prompt_screen.py`, `tests/test_receiver_prompt.py`,
`tests/test_figures_prompt.py`.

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
4 order 0 (`order0_charge`), 5 order 1 (`order1`; for spectral cones
`spectral_units`, `screen_units`, `fine_units`), 6 the call again without the
batch tolerance near the threshold, 7 active OMs and the bins of order 0
(`order0_bins`), 8 the response.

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

## Screen

With `selection_extra_charge`, the grouped algorithm and a nonzero threshold, a
coarse order 1 `q1~` (angle cells of ratio `receiver_prompt.SCREEN_THETA_RATIO` =
0.3, coarse pencils of `screen_*`) selects the OMs of the fine pass,
`q0 + qe + m max(q1~ + eps, 0) >= T` with `m = screen_margin = 3`. The column
`s` is the time of the second of two screened calls (the first compiles), one
process, 2026-12-12. If the smallest
`q1~/q1` of the fine OMs, `kappa`, is below `1/m`, the selection is widened
(step 5d of `prompt.py`).

Measured with `python scripts/prompt_screen.py` (Geant4 electrons 10 m beside the
centre of cluster 0, order-1 settings of the shower route, `qe` the orders 0 and
>= 2 of the shower route, threshold 0.01 pe; 2026-12-12):

| electron | ratio | fine OMs | kappa | missed | order 1 of the screened OMs, pe | max (qe + q1)/T of the screened OMs | s |
|---|---|---|---|---|---|---|---|
| 10 GeV, 10,012 steps, 11 OMs above T | 0.08 | 15 | 0.931 | 0 | 0.024 | 0.424 | 0.64 |
| | 0.3 | 15 | 0.912 | 0 | 0.024 | 0.424 | 0.62 |
| | 1.2 | 13 | 0.729 | 0 | 0.029 | 0.677 | 0.60 |
| 100 GeV, 100,219 steps, 37 OMs above T | 0.08 | 50 | 0.924 | 0 | 0.035 | 0.589 | 3.05 |
| | 0.3 | 50 | 0.911 | 0 | 0.035 | 0.589 | 2.83 |
| | 1.2 | 48 | 0.729 | 0 | 0.040 | 0.688 | 2.81 |

No OM above the threshold lost its fine pass, and no widening was needed. The
ratio 0.3 selects the same OMs as 0.08, at 3-7 % less time (the fine pass
dominates the call); 1.2 leaves two more OMs at the screen and saves no more time.
The value is kept.

Figures (rendered locally from the Baikal-GVD water; not in git): the OMs of the
10 GeV electron by level against their distance,
`figures/prompt/02-screened-oms.png`, and orders 0 and 1 of its brightest OM in the
time bins, `figures/prompt/03-time-profiles.png`.
