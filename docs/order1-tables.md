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

Tests: `tests/test_order1_tables.py` (the atlas reads its rows at the nodes, the
error between the rows, the convergence of the coarse time error, the exponential
moments and the fold of a flat density, the band fold, the geometry rows at the
nodes), `tests/test_figures_receiver_atlas.py`, and the older
`tests/test_receiver_first_atlas.py`, `tests/test_receiver_geometry.py`,
`tests/test_receiver_spectral.py`, `tests/test_receiver_linear_fold.py`,
`tests/test_receiver_prompt.py`. The measurements below come from
`python scripts/order1_tables.py`.

## Rows

A pencil whose line enters the glass belongs to the *hit* branch, the others to the
*miss* branch. Each branch has its own angular rows `x_j = j/(J - 1)`. The hit rows
are even in the impact parameter; the miss rows are even in the cosine near the edge
of the glass and in the angle beyond it, where the light changes slowly.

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

## Lookup

The atlas reads a pencil bilinearly in `ln r` and `x` and linearly in `u`. In the
synthetic water, the default settings at radii a factor `e^0.05` apart read a pencil
halfway between the rows within 1.8e-3 of its charge on the hit branch and within
1.6e-2 on the miss branch, in the charge and in the L1 norm of 1 ns bins (section 2
of the script). The rows with 128 path nodes (the default) differ from those with
256 by at most 1.3e-6 of the charge (section 3). One row takes 4.3 ms, the lookup of
one group with 80 time bins 7.7 us (section 1, 2026-12-12).

| Figure | What it shows |
|---|---|
| ![](figures/order1_tables/04-interpolation-error.png) | Relative error of the charge read between the rows of the coarse notebook atlas (radii 2, 3 and 4.5 m), against the direct profile. |

## Coarse time grid

`AdaptiveFirstEntry` reads most groups from every `s`-th time node. The bound of its
error is the total variation of the difference between the fine and the coarse
profile; groups whose bound exceeds the budget are read from the fine rows. For 1000
random groups, stride 4 and a budget of 0.002 of the charge, the bound left is
2.0e-3 and the actual error 5.0e-5 of the charge (section 4).

| Figure | What it shows |
|---|---|
| ![](figures/order1_tables/05-coarse-time-grid.png) | A fine row (dots), its every 8th node (line) and their difference (red). |

## Geometry and bands

The geometry tables hold the profile of a pencil in path length before the
attenuation, for a glass of radius 1, so one table serves every water. A band reads
it at `rho = r/R` and folds it with its extinction: the cubic pieces of the profile
times the exponential are integrated in closed form (`_receiver_geometry_fold.py`).
`SpectralFirstEntry` stores that fold for every band of the spectrum.

| Figure | What it shows |
|---|---|
| ![](figures/order1_tables/06-geometry-fold.png) | Geometry profile of one pencil in path length (black) and its order-1 charge in time after the attenuation (blue). |
