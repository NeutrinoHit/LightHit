# Order >= 2 of the primary muon and its beta < 1 corrections

Order 1 of the primary (`muon-primary.md`) is the light scattered once; the
rest, order >= 2, comes from the directional tables of the RTE
(`directional-tables.md`). Along a straight piece of a muon it is a
primitive in the position of the emitter, tabulated once per water and OM in
a disk atlas. The tables are built for beta = 1; slower pieces near the end
of a muon get corrections from two more tables. Seven modules do it:

| Step | Module | What it gives |
|---|---|---|
| primitive | `muon/track_ge2_primitive.py` | point response of the cone at an OM, its primitive along the track, rows of ten looks |
| atlas | `muon/track_ge2_atlas.py` | rows at nodes of the distance on disk; spectrum and charge of a piece by interpolation in distance |
| cone of beta < 1 | `muon/ge2_beta_response.py` | the cone in powers of delta = 1/beta - 1; the direct order >= 2 of slow pieces |
| beta modes, order >= 2 | `muon/ge2_charge_beta_atlas.py` | charge of a piece of beta in [beta_min, 1] from two modes on the atlas panels |
| beta mode, order 1 | `muon/first_charge_beta_atlas.py` | order-1 charge of a piece of beta < 1 from one mode and the exact yield |
| time, order 1 | `muon/first_time_beta.py` | order-1 time bins of a slow piece between two anchor atlases |
| OM cubature | `muon/response_cubature.py` | a positive rule over the glass that keeps the responses of the order-1 tables |

The formulas of every step are in the module docstrings (Why, Notation,
Method). Tests: `tests/test_track_ge2_primitive.py`,
`tests/test_track_ge2_disk_atlas.py`, `tests/test_ge2_beta_response.py`,
`tests/test_ge2_charge_beta_atlas.py`, `tests/test_first_charge_beta_atlas.py`,
`tests/test_first_time_beta.py`, `tests/test_response_cubature.py`. The bundle
builders are `tools/tables/build_track_ge2_atlas.py`,
`build_ge2_beta_charge.py`, `build_first_beta_charge.py` and
`build_response_cubature.py`; their checks on the data bundle are in
`build-receiver-bundle.md`.

```mermaid
flowchart LR
    P["straight piece<br/>rho, look, u_s, u_e, beta"] --> R{"rho inside the<br/>checked rows?"}
    R -->|no| D["direct primitive<br/>or tail batch"]
    R -->|yes| B{"beta = 1?"}
    B -->|yes| A["atlas<br/>three rows in rho"]
    B -->|"beta_min <= beta < 1"| M["atlas + delta q1 + delta^2 q2"]
    B -->|"beta < beta_min"| D
    A --> Q["order >= 2 at the OM"]
    M --> Q
    D --> Q
```

## Primitive and atlas

A point of the track at the signed distance `u` before the point closest to
the OM emits a cone; the order >= 2 tables give its response
`g(u, omega)` at the OM, times the emission phase. Its integral along the
track on Gauss-Legendre panels is a prefix `P(u)`, and a piece is
`S(omega) = c0' exp(i omega t_c) [P(u_s) - P(u_e)]`. Ten looks give the
coefficients of the ten monomials `n_x^i n_z^j`, `i + j <= 3`, so any look is a
sum of ten rows. The atlas keeps these rows at nodes `rho_r`, divided by
the look-averaged charge `N_r`; a query mixes the three rows around `rho`
with Lagrange weights, at `u rho_r / rho`, shifted by the arrival of the
front. The ends of a piece are clamped to the radial window of the tables;
the light of the part of a piece beyond the window is not computed.

## Beta < 1

With `delta = 1/beta - 1` the cone at node `b` has
`x_b = (1 + delta)/n_b`. Order >= 2 keeps the parabola through the exact
cones at `0`, `delta_max/2` and `delta_max`, `delta_max = 1/beta_min - 1`, and
tabulates its two modes on the panels of the atlas:
`q(beta) = q0 + delta q1 + delta^2 q2`. Order 1 has the exact yield ratio
`r = 1 - s Y'`, `s = 1/beta^2 - 1`, times one mode `d` fitted at the anchor
`beta = 0.999`. The order-1 time bins are linear in `s` between the atlases of
the two anchors `0.999` and `1`, built with the actual cone and clock. A piece
outside these ranges goes to the direct integral.

## Step by step

`notebooks/muon_ge2.ipynb` runs the steps in the synthetic water of
`ge2_kernel_store.example_ge2_kernel` and `direct_ring.example_kernel`, with
all tables built in the notebook, and draws them with
`lighthit.figures.muon_ge2`. Its figures (`scripts/figures.py muon_ge2`):

| Step | Figure |
|---|---|
| atlas rows: charge along the track | ![](figures/muon_ge2/01-atlas-rows.png) |
| interpolation in radius | ![](figures/muon_ge2/02-atlas-against-direct.png) |
| beta modes against direct | ![](figures/muon_ge2/03-beta-modes-against-direct.png) |
| order-1 time between anchors | ![](figures/muon_ge2/04-time-between-anchors.png) |

In the notebook (six rows at 4 to 27 m, a factor about 1.5 apart, on panels of
the default size) the atlas equals the direct primitive at its nodes and
differs from it by up to 2.95e-2 in charge and 3.31e-2 in the L1 norm of the
spectrum between them, at the geometric middles of the nodes, on the piece
`[-rho, 2 rho]`. The two beta modes differ from the exact cone by at most
3.12e-9 in charge at `rho` = 9 m for beta from 0.99 to 1. Order 1 between the
anchors 0.999 and 1, for a piece of 20 m with beta = 0.9995 at 8 m from the OM,
gives 4.5538 pe against 4.551 pe of direct order 1; the bins of 1 ns differ by
1.02e-1 in L1, because the coarse anchors (time cells of 0.1 ns/m, 0.8 ns at
8 m) smear the peak (last figure).

The [primary transport](muon-primary-transport.md) combines these tables.
For the mode check, `PHYSICAL_RTOL` in `first_time_beta.py` is the
four-epsilon tolerance of the [polyline](muon-primary.md) plus one epsilon
for each of two cuts. Each cut multiplies both coefficients by a common
fraction, with up to half an epsilon of relative rounding on each product.

## Numbers to measure

Derived in the docstrings of their constants: `CLOCK_ULPS`, `RADIAL_ROUNDOFF`
and `NEGLIGIBLE_RADIAL_WEIGHT` (roundoff), `ROW_BRACKET` and `RADIAL_NODES`
(three-point Lagrange in `rho`), `NO_OM_THRESHOLD_PE` (a finite threshold no
charge reaches). The defaults of `uniform_ge2_bundle`, `write_example_atlas`,
`example_beta_atlas` and `example_first_beta_atlas` are example values of the
tests and the notebook.

The numbers below need a measurement or a scan; each keeps its value until it
is done, and a new value is taken only if the golden cases stay bit for bit.
`scripts/measure_muon_ge2.py` runs each scan on the data bundle
(`NUMBA_NUM_THREADS=1 LIGHTHIT_DATA=... python scripts/measure_muon_ge2.py <scan>`)
and prints a table of the number against its error.

| Number | Where | Scan and command |
|---|---|---|
| `PANEL_ORDER` = 8, `MAX_PANEL_M` = 4.0, `ASINH_STEP` = 0.15 | `track_ge2_primitive.py` | charge and spectrum of the five cuts of the builder against panels of half the size and order 14, at the radius nodes: `measure_muon_ge2.py panels --orders 6 8 10 12 --max-panel 2 4 8 --asinh-step 0.075 0.15 0.3` |
| `CANDIDATE_COSINES` = 21, `CANDIDATE_AZIMUTHS` = 25 | `track_ge2_primitive.py` | condition number of the look matrix (26.96 now) over the candidate grids; a new set needs a new atlas: `measure_muon_ge2.py looks --cosines 11 21 41 --azimuths 13 25 49` |
| `TAIL_CELL_M` = 0.25, `TAIL_AZIMUTHAL_DEGREE` = 4, `TAIL_TIME_STEP_NS` = 0.02, `TAIL_RADIAL_TOLERANCE_PE` = 1e-4 | `ge2_beta_response.py` | order >= 2 of the stopping tail of the golden muons with each halved and doubled: `measure_muon_ge2.py tail --case muon-300GeV --factors 0.5 1 2` |
| `minimum_span_over_rho` = 0.05 | `tools/tables/build_first_beta_charge.py` | error of the mode against direct order 1 on short cuts: `measure_muon_ge2.py first-span --spans 0.01 0.02 0.05 0.1 0.2` |
| `RESIDUAL_CLOCK_NS` = 1e-3 | `first_time_beta.py` | largest clock residual of the pieces of the golden muons and the bin error it causes: `measure_muon_ge2.py clock-residual --case muon-300GeV --case muon-1TeV` |
| `MOMENT_DEFECT_TOLERANCE` = 1e-7 | `response_cubature.py` | largest moment defect of the HiGHS vertex and the charge error of the bundle rule: `measure_muon_ge2.py cubature --ranks 16 20 24 28` |

Classes and calls of the modules: [diagrams/muon.md](diagrams/muon.md).
