# Order 1 of the primary muon

Geant4 gives a muon as thousands of short steps; the muon route
(`muon-route.md`, fine evaluation) computes order 1 of the primary on a few
long straight pieces instead. Four modules do it:

| Step | Module | What it gives |
|---|---|---|
| pieces | `muon/primary_polyline.py` | the steps as a connected polyline with the light of its steps |
| optics | `muon/optics_contract.py` | the wavelength rule of the primary and the optical contract of the tables |
| order 1 of a piece | `muon/muon_integral.py` | order 1 of straight pieces at chosen OMs, directly |
| atlas | `muon/track_first_primitive.py`, `muon/track_first_atlas.py`, `muon/_atlas_batch_numba.py` | order 1 of a straight beta = 1 piece from a table over distance, look, position and time |
| bound | `muon/track_first_bounds.py` | upper bounds of order 1 of a piece, to leave out dark pieces |

The formulas of every step are in the module docstrings (Why, Notation,
Method). Tests: `tests/test_primary_polyline.py`, `tests/test_optics_contract.py`,
`tests/test_muon_integral.py`, `tests/test_track_first_primitive.py`,
`tests/test_track_first_atlas.py`, `tests/test_atlas_batch.py`,
`tests/test_track_first_bounds.py`, `tests/test_receiver_prompt.py` (rows and
atlas on glass tables).

```mermaid
flowchart LR
    S["steps of the primary<br/>uid of the muon"] --> P["polyline<br/>chords within tolerances"]
    P --> A{"beta = 1 and inside<br/>radii and cells?"}
    A -->|yes| T["atlas<br/>rows of ten looks, radius mix"]
    A -->|no| B["bound of the piece"]
    B -->|"sum of bounds <= 1e-6 pe"| D["left out"]
    B -->|otherwise| I["direct order 1<br/>order1_integrals"]
    T --> Q["order 1 of the OM"]
    I --> Q
```

The route (`muon/universal_primary.py`) also has a beta < 1 correction of the
atlas (`muon/first_charge_beta_atlas.py`); it is on [muon-ge2.md](muon-ge2.md).

For the charge, time selection and direct integrals of both scattered orders,
see [Primary transport](muon-primary-transport.md).

## Polyline

`fit_primary_polyline(steps, phase_indices=...)` splits the steps into runs
that join in position and time, and every run recursively at the middle of
its path, until the chord from the start of the first step to the end of the
last fits the steps:

    delta_x = max |p - x_a - s v|,                   s = clip((p - x_a).v, 0, L)
    delta_t = max |t_p - t_a - s/L (t'_b - t_a)|
    delta_u = (sum_i w_i arccos^2(u_i.v))^(1/2),    w_i = c0_i / C0
    delta_beta = max beta_i - min beta_i

over every start and end point `p` of the steps, with `PrimaryPolylineConfig`
limits (defaults: chord 250 m, 1 cm, 0.01 ns, 3 mrad, 2e-4 in beta, 1e-3 in
the light per metre) and no wavelength node whose threshold lies between the
slowest and the fastest step. A piece keeps `C0 = sum c0_i`, `C2 = sum c2_i`,
so its spectrum `(C0 + C2/n^2)/lambda^2` is that of its steps at every
wavelength, and `beta_eff = sqrt(-C0/C2)`.

The tolerances constrain geometry, emission clock and spectrum of the pieces.
They are no bound on the signal: the same 1 cm offset matters at an OM 1 m
away and not at 100 m. The signal error is measured: on 3 OMs of the 1 TeV
muon of the data bundle 35 pieces reproduce the order-1 charges of the steps
within 2.3e-4 and their bins within 9.9e-4 in L1, largest position error
9.6 mm (`experiments/ideas/muon-primary-polyline.toml`). In the notebook below
(200 GeV, synthetic water, 16 OMs from 5 to 40 m) 4289 steps over 110 m
become 3 pieces (55.0, 27.6 and 27.4 m, largest position error 5.7 mm), and
order 1 of the pieces differs from that of the steps by at most 3.9e-3.

## Order 1 of a straight piece

`order1_integrals(kernel, elements, time_origin_ns=...)` sums over the
wavelength nodes `b` of the kernel order 1 of the elements above threshold at
that node, `E_b = {e: beta_e n_b > 1}`, each with its cone frozen at `n_b`:

    q1 = sum_b q1_b(E_b),   h1 = sum_b h1_b(E_b),

`h1` the time bins, every node through `prompt.order1` (segment or grouped
algorithm, no screen). This is step 5 of `transport_prompt` for a spectral cone with the
segment algorithm, without its selection of OMs; the test
`test_order1_of_a_straight_piece_equals_transport_prompt` checks both on the
same elements.

The wavelength rule of the primary is its own
(`optics_contract.primary_spectral_quadrature`): two Gauss-Legendre nodes on
every interval between the knots of the water tables and of the OM
efficiency (70 nodes on the bundle model, `computation.md`), so that a
spectrum piecewise quadratic between the knots is integrated exactly.

## Atlas

A row (`track_first_primitive.build_track_first_rows`) fixes the distance
`rho` of the OM from the line, its look and the clock speed `v`. The emitter
at `u` before the OM is at `(0, 0, -u)` and emits at `-u/v`; source cells
`[u_k, u_k+1]` of one photon-nm per metre give `q_k` and time bins `b_km` in
the canonical time `tau`, and their left and right prefixes give any source
interval and any time bins by differences, linear inside a cell and between
time edges. With `v` above every group speed no light arrives before
`tau = 0`.

The atlas (`track_first_atlas`) stores the rows of ten looks at every radius
node in the scaled variables `x = u/rho`, `y = tau/rho`. An acceptance cubic
in the arrival cosine makes order 1 a cubic polynomial of the look; the
mirror symmetry of the track and the OM leaves ten monomials
`f_m = n_x^i n_z^j`, `i + j <= 3`, and the rows of ten looks chosen by a
pivoted QR (condition number below 32) give their coefficients exactly.
Between radius nodes the shape is mixed linearly and the scale
geometrically:

    q = A ((1 - w) q_j/a_j + w q_j+1/a_j+1),   A = a_j^(1-w) a_j+1^w.

The interpolations in `x`, `y` and `rho` are the approximation. At a radius
node, on cell and time edges the atlas returns the direct row
(`test_atlas_at_its_grid_points_equals_the_direct_rows`). For one 1 TeV row
the bundle atlas reproduces the direct charge within 0.12-0.68 % and the
bins within 0.81-2.1 % in L1 at three time shifts, and within 7.4 % at the
0.74 ns shift where the charge is 1.2e-11 pe
(`experiments/ideas/track-first-atlas.toml`). The bundle atlas has 19 radii
from 3 to 300 m and `|u| <= 8.5 rho` (`computation.md`). The store
(`TrackFirstAtlasStore`) reads the charge prefixes at once and the time CDFs
of a radius on demand ("Reading the rows" below), and refuses a kernel with
other optics (`optics_contract.contract_matches`).
`query_many` repeats the scalar query in a compiled kernel
(`_atlas_batch_numba.first_bracket`).

A query is four steps (module docstring, 3a-3d): the scaled ends and edges
`x = u/rho`, `y = tau/rho`; the monomials, the cells and the radius bracket
(`acceptance_features`, `source_cells`, `radius_bracket`); the charge and the
bins at the two radius nodes (`charge_at_radius` for the charge, shared by
`query`, `query_charge` and `query_charge_many`); the mix of the two nodes
(`radius_mix`). A reconstructed charge or bin below `-N eps a_j`
(`NEGATIVE_RECONSTRUCTION_ULPS`) is refused and the piece is computed
directly. `write_atlas_store` writes an in-memory atlas in the layout of the
store, which is how the examples and tests read a store without the bundle.

### Reading the rows

OMs are asked one by one and lie at different distances from the track, so
the same rows are needed again and again: a muon of 100 GeV asks 3176 times for
the time tables of 72 files of 41 MB. `muon/row_files.py` serves these requests for all
atlases of the process:

1. a file is compared with its SHA-256 once per process, and again when its
   size, time stamp or inode changes (each request reads them);
2. a row stored without compression (the time anchors) is mapped read-only: its
   pages belong to the file cache of the system, are shared by all processes on
   the machine and are given back when memory is short. A compressed row is read
   into the memory of the process;
3. the rows used last are kept up to `LIGHTHIT_MUON_ROWS_GB`, 1 GB by default,
   mapped rows included. Threads share them under one lock.

The limit does not set the speed when the rows are mapped. The same muon, 14 cores,
warm, one process:

| Limit, GB | Rows mapped or read | Wall, s | CPU, s |
|---|---|---|---|
| 0.05 | 1220 | 31.6, 30.6 | 99.4, 101.7 |
| 0.25 | 715 | 31.3, 31.9 | 100.6, 102.4 |
| 0.5 | 394 | 32.2, 31.4 | 101.8, 100.7 |
| 1 | 316 | 32.6, 31.0 | 103.1, 100.8 |
| 2 | 158 | 31.8, 32.8 | 102.6, 103.6 |
| 4 | 72 | 33.9, 29.1 | 106.1, 100.9 |

1 GB holds all 57 rows of a compressed atlas of the synthetic detector
(12.1 MB each, 0.69 GB), which an atlas without time anchors uses.

## Bound

`track_first_bounds` bounds the all-time order 1 of a piece at an OM from
above: a finite-ray bound (a lower bound of the path `ell + d` by projection,
the largest value of the phase function off the cone, and an angular bound of the
pencil response) and an infinite-line bound (the Yukawa convolution over
the line, bounded in closed form or by left rectangles). Both carry the
factor `4 A_OM A_max`: at most `4 pi a^2` times the largest fluence enters
the glass of radius `a`, and a photon that enters is detected with at most
`A_OM A_max / (pi a^2)`; the latter assumes that detection depends on the
direction of the photon only, not on where it enters the glass (step 1 of the
module docstring). The route sorts the pieces by their bound
and leaves out pieces while the sum of their bounds stays at most 1e-6 pe
(`muon-route.md`). The bound is never added to a signal; in the notebook it
exceeds order 1 of every OM by a factor of 263 or more.
`test_combined_bound_exceeds_the_order1_charge_of_polyline_pieces_at_many_oms`
and `test_spherical_primary_tail_bound_exceeds_actual_first_entry_charge`
check `bound >= order 1` on OMs from 3 to 25 m.

On the golden muons `scripts/check_primary_bounds.py` runs the route and
integrates every piece it sends to the direct integral on its own. The 1 TeV
muon of the data bundle sends 5 (OM, piece) pairs on 5 OMs; every bound is
above its charge, by a factor of at least 232 (median 497). With
exact charges in place of the bounds no piece would be sent: the looseness
costs the direct integral of these 5 pieces, 3.9 s (measured at a load
average of about 30). The 300 GeV muon of the golden case sends none.

## Step by step

`notebooks/muon_primary.ipynb` runs the steps on a Geant4 muon of 200 GeV
(`lighthit-g4`) in the synthetic water of `direct_ring.example_kernel`, with
order-1 tables of the glass built in the notebook, and draws them with
`lighthit.figures.muon_primary`. Its figures (`scripts/figures.py muon_primary`):

| Step | Figure |
|---|---|
| polyline over the steps | ![](figures/muon_primary/01-polyline-over-track.png) |
| errors of the chords | ![](figures/muon_primary/02-piece-errors.png) |
| order 1 per piece and of its steps | ![](figures/muon_primary/03-order1-per-piece.png) |
| atlas rows: charge along the track | ![](figures/muon_primary/04-atlas-charge-slices.png) |
| atlas rows: time profile | ![](figures/muon_primary/05-atlas-time-slices.png) |
| bound against order 1 | ![](figures/muon_primary/06-bound-against-charge.png) |

In the notebook the small atlas (cells of 0.25 in `x`) at its radius node
12 m differs from the direct order 1 of the pieces by -3.8e-3 to +5.7e-2
in charge: within 3.8e-3 on the four (OM, piece) pairs above 4 pe, and from
2.6e-4 to 5.7e-2 on the four pairs below 0.2 pe.

## Numbers to measure

The tolerances of roundoff are derived in the docstrings of their constants
(`JOIN_ROUNDOFF`, `BETA_CONSISTENCY_RTOL`, `SOURCE_RANGE_ROUNDOFF`,
`BOUND_ROUNDOFF`, `LINE_BOUND_ROUNDOFF`, `ANTIPODAL_SERIES_RAD`,
`DELTA_ROUNDOFF_RAD`). The numbers
below need a measurement or a scan; each keeps its value until it is done,
and a new value is taken only if the golden cases stay bit for bit.

| Number | Where | Measurement |
|---|---|---|
| `NEGATIVE_RECONSTRUCTION_ULPS` = 256 | `track_first_atlas.py` | the most negative `q/(eps a_j)` and bin over all queries of the golden muon routes; the smallest `N` above it |
| `NEGATIVE_ROUNDOFF_ULPS` = 512 | `track_first_primitive.py` | the most negative bin over `eps q_k` of every cell of the bundle atlas (`tools/tables/build_track_first_atlas.py`, all radii) |
| `WINDOW_CHARGE_RTOL` = 1e-8, `WINDOW_CHARGE_ATOL_PE` = 1e-25 | `track_first_primitive.py` | the largest `(sum_m b_km - q_k)/q_k` of the same build |
| `PrimaryPolylineConfig` defaults | `primary_polyline.py` | each tolerance over a grid at the others fixed, on the golden muons: pieces and order-1 error of the pieces against the steps (`scripts/shower_basis/benchmark_primary_polyline.py`) |
| `PRIMARY_SPECTRAL_ORDER` = 2 | `optics_contract.py` | order 1 of the pieces of the golden muons with orders 2, 3 and 4 against order 8 (`order1_integrals` with `primary_spectral_quadrature(order=p)`) |
| `CONVOLUTION_RECTANGLES` = 32 | `track_first_bounds.py` | the left-rectangle bound over `N` against the elementary bound (the default) on the pieces of the golden muons |
| `CANDIDATE_RADII`, `CANDIDATE_AZIMUTHS` | `track_first_atlas.py` | condition number of `M` over sets of radii and azimuth counts; a new set needs a new atlas |
| `CONE_CROSSING_RAD` = 1e-12 | `track_first_bounds.py` | the smallest `delta` of the pieces of the golden muons; the bound is strict above it, since it takes `delta` less its roundoff `DELTA_ROUNDOFF_RAD` |

Classes and calls of the modules: [diagrams/muon.md](diagrams/muon.md).
