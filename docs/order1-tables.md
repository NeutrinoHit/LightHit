# Order-1 tables of the glass

Order 1 of a pencil at an OM depends on the distance `r` of the pencil start from
the OM centre, its angle `theta` to the OM direction, the water and the spectrum.
One row of the glass profile and its fold take milliseconds, and an event has
millions of pencil groups, so the routes read the order-1 light from tables. This
page goes through the tables; the formulas of every step are in the docstrings of
the modules below, the figures come from `notebooks/order1_tables.ipynb` (synthetic
water, one band). The groups that read the tables are on the page
[Order 1 through pencil groups](order1.md).

| Module | Steps |
|---|---|
| `receiver_first_rows.py` | one row: optics, radii, row directions, path extent, time map, fold, time primitive, lookup cell |
| `receiver_first_atlas.py` | `FirstEntryAtlas`: the rows over (`ln r`, `x`) for one spectrum, reading and grouping, files |
| `receiver_first_adaptive.py` | `AdaptiveFirstEntry`: a coarse time grid with the bound of its error, fine rows where needed |
| `receiver_geometry.py` | `ReceiverGeometry`: the rows of the unit sphere before the attenuation, for any water |
| `_receiver_geometry_lookup.py` | the compiled lookup of the geometry rows by straight segments |
| `_receiver_geometry_fold.py` | the analytic fold of a cubic geometry piece with the attenuation |
| `receiver_first_spectral.py` | `SpectralFirstEntry`: the geometry folded with the extinction of every band |
| `receiver_segment.py` | order 1 of straight track segments through the geometry rows |
| `receiver_prompt.py` | the tables of a kernel: loading, screening of the OMs, order 1 of the elements |

```mermaid
flowchart TD
    W["water: mu_t, mu_s, v per band<br/>spectrum s_f,b"] --> A
    P["pencil row (r, theta)<br/>hit or miss branch"] --> A["atlas row<br/>fold over the spectrum, over sigma_f(r)<br/>Q, F(t_k), primitive I(t_k)"]
    P --> G["geometry row, unit sphere<br/>D(S_k) before the attenuation"]
    G -->|"e^(-mu_t,b (S - S_f)) per band"| B["band row<br/>G_b(S_k)"]
    A --> L["lookup: bilinear in (ln r, x),<br/>linear in u; clock window from I"]
    B --> L
    A -.->|"every s-th time node<br/>bound e of the error"| C["coarse atlas"]
    C --> L
    L --> O["charge and time bins of a pencil group at an OM"]
```

Tests: `tests/test_order1_tables.py` (the atlas reads its rows at the nodes, the
error between the rows, the convergence of the coarse time error, the exponential
moments and the fold of a flat density, the band fold, the geometry rows at the
nodes, the time maps against their compiled formulas, the time primitive of a
linear profile, the clock window as it shrinks, the tail beyond the miss extent,
the geometry as the bound of every band), `tests/test_figures_receiver_atlas.py`, and the older
`tests/test_receiver_first_atlas.py`, `tests/test_receiver_geometry.py`,
`tests/test_receiver_spectral.py`, `tests/test_receiver_linear_fold.py`,
`tests/test_receiver_prompt.py`. The measurements below come from
`python scripts/order1_tables.py`.

## Rows

A pencil whose line enters the glass belongs to the *hit* branch, the others to the
*miss* branch. Each branch has its own angular rows `x_j = j/(J - 1)`. The hit rows
are uniform in `arcsin b`, where `b = (r/R) sin theta` is the impact parameter in
glass radii, so they are dense in `b` near the edge of the glass. The miss rows are
uniform in `theta - alpha` near the edge and logarithmic in it beyond `R/r`. Both
crowd at the edge, where the order 1 changes fastest (step 1 of
`receiver_first_rows.py`).

| Figure | What it shows |
|---|---|
| ![](figures/order1_tables/01-row-directions.png) | The angles of the 9 hit and 33 miss rows of the notebook at `r = 3` m; the dotted line is the edge angle `alpha = arcsin(R/r)`. |

A row is folded over the spectrum and stored at the times `t_k = t_f + w sinh u_k`:
`t_f` is the front time of the straight path to the glass, and `w` grows with the
angle, so the same nodes resolve both the sharp rise of the rows near the glass and
the slow rise of the rows behind it.

| Figure | What it shows |
|---|---|
| ![](figures/order1_tables/02-row-profiles.png) | Cumulative charge of four miss rows at `r = 3` m over their charge, against the time. |
| ![](figures/order1_tables/03-charge-table.png) | Charge per photon of all rows at the three radii of the notebook, against the angle. |

A source with a uniform clock window of width `Delta` needs the profile averaged
over the window, `(P(t + Delta/2) - P(t - Delta/2))/Delta`, with `P` the integral of
`F` in time. The atlas stores that integral at the nodes, `I_k`, exact for a profile
linear in `u` (step 6 of `receiver_first_rows.py`), so the average costs two reads.

| Figure | What it shows |
|---|---|
| ![](figures/order1_tables/04-clock-primitive.png) | Profile of one miss pencil at `r = 3` m and its average over a 10 ns clock window, over the charge; the dotted line is the front `t_f`. |

## Lookup

The atlas reads a pencil bilinearly in `ln r` and `x` and linearly in `u`. In the
synthetic water, the default settings at radii a factor `e^0.05` apart read a pencil
halfway between the rows within 1.8e-3 of its charge on the hit branch. On the miss
branch the error is within 2.2e-3, except in the first cell next to the edge of the
glass, where it is 1.6e-2. That error comes from the angular interpolation: it is
already 1.5e-2 at a radial row. The L1 norm of 1 ns bins behaves the same. These are
six sampled cells per branch (section 2 of the script). The rows with 128 path nodes
(the default) differ from those with 256 by at most 1.3e-6 of the charge (section 3).
One row takes 3.9 ms, the lookup of one group with 80 time bins 6.8 us (section 1,
2026-12-12).

| Figure | What it shows |
|---|---|
| ![](figures/order1_tables/05-interpolation-error.png) | Relative error of the charge read halfway between the angular rows of the coarse notebook atlas (radii 2, 3 and 4.5 m) at `r = 3` m, against the direct profile; the dotted line is the edge `alpha`. |

## Coarse time grid

`AdaptiveFirstEntry` reads most groups from every `s`-th time node. The bound of its
error is the total variation of the difference between the fine and the coarse
profile; groups whose bound exceeds the budget are read from the fine rows. For 1000
random groups, stride 4 and a budget of 0.002 of the charge, the bound left is
2.0e-3 and the actual error 5.0e-5 of the charge (section 4).

| Figure | What it shows |
|---|---|
| ![](figures/order1_tables/06-coarse-time-grid.png) | A fine row (dots), its coarse row on every 8th node (line) and their difference (red), over the charge. |

## Geometry and bands

The geometry tables hold the profile of a pencil in path length before the
attenuation, for a glass of radius 1, so one table serves every water. A band reads
it at `rho = r/R` and folds it with its extinction: the cubic pieces of the profile
times the exponential are integrated in closed form (`_receiver_geometry_fold.py`).
`SpectralFirstEntry` stores that fold for every band of the spectrum.

The path grid of a row is `S_k = rho - 1 + w sinh(u_k)`, with `u_k` uniform on
`[0, u_max]` and the scale `w = 1 + (rho/2)|sin(theta)|(1 - |g|)/(1 + |g|) +
(rho/4)(1 - cos(theta))`. A pencil that misses the glass ends at
`S_end = rho + eps_max`, a pencil that hits it at the tangent,
`sqrt(rho^2 - 1)`; a hit has the extra node `S_e = rho cos(theta) -
sqrt(1 - rho^2 sin^2(theta))`, the path to the entry, where the profile has a
kink. The light of a missing pencil beyond `S_end` is bounded by
`mu_s 2 pi p_max exp(-mu_t R S_end) / R` per unit moment, with the path `R S_end`
in metres. The readable reading is `ReceiverGeometry.profile` and `.fold`; the
compiled reading of many groups is `sum_geometry_groups` for a cubic profile and
`sum_linear_pencils` for a linear one, both in `_receiver_geometry_lookup.py`.
The linear fold takes the pencils of all segments and bands at one receiver and
runs the segments in parallel: a segment has 61 pencils on average at the ends of a
100 GeV muon track, too few to share between threads. With one look each
pencil contracts the moments before folding. Several looks share a fold
of all ten moments. The sum visits pencils in input order and moments in
column order, independent of the number of workers.

| Figure | What it shows |
|---|---|
| ![](figures/order1_tables/07-geometry-fold.png) | Geometry profile of one pencil before the attenuation at `t = S/v` (black) and its order-1 charge after the attenuation (blue), over their totals, against the time. |
| ![](figures/order1_tables/08-band-tables.png) | Charge of the folded geometry rows of three bands at `r = 3` m, against the angle: the bands differ by the attenuation behind the front. |
