# Order 1 through pencil groups

Order 1 is the light that scatters exactly once between its Cherenkov element and
the glass of an OM. Every route (shower, muon, event) computes it the same way:
the elements become *pencils*, the pencils seen from one OM become *groups*, and
every group reads the glass tables once. This page goes through the method; the
formulas of every step are in the docstrings of the modules below, the figures come
from `notebooks/order1.ipynb`. The glass tables themselves are on the page
[Order-1 tables of the glass](order1-tables.md).

| Module | Steps |
|---|---|
| `_prompt_numba.py` | pencils: ring nodes of the elements binned by position cell and direction pixel |
| `_receiver_first_groups.py` | groups of one OM: geometry, frame, angular spread, cells, sums, width cubature, regrouping |
| `_receiver_angle_cells.py` | the logarithmic angle cells and their lookup tables |
| `_receiver_emission_geometry.py` | pencils of one emission point and clock, which share their geometry |
| `_receiver_acceptance_moments.py` | the coefficients `v_m` of the arrival moments for an OM axis, and their rotation |
| `_receiver_screening.py` | the screening pass: the two-angle rule and the loop over OMs |
| `_receiver_first_lookup.py` | charge and time bins of the groups from the glass tables (`FirstEntryAtlas`) |
| `_receiver_band_first.py` | the same from the band tables (`SpectralFirstEntry`) |
| `receiver_time.py` | quadratic time panels and the time levels of the adaptive tables |
| `_receiver_segment_numba.py` | point pencils of a straight segment, for the primary muon track |

Tests: `tests/test_order1.py` (analytic limits, the grouping error, numpy references
of the kernels), `tests/test_figures_order1.py`, and the older
`tests/test_receiver_first_atlas.py`, `tests/test_receiver_time.py`,
`tests/test_receiver_radial_rule.py`, `tests/test_receiver_group_rotation.py`.
The measurements quoted below come from `python scripts/order1_accuracy.py`; the
run times in the module comments from `NUMBA_NUM_THREADS=1 python scripts/time_order1.py`
and `scripts/time_order1_kernels.py`.

## The physics

```mermaid
flowchart LR
    E["element<br/>Cherenkov ring of c0, c2"] --> P["pencil<br/>point, direction, spread"]
    P -->|"travels s, scatters once<br/>(mu_s, HG phase)"| S["scattering point"]
    S -->|"travels rho to the glass<br/>e^(-mu_t (s + rho))"| G["glass of the OM<br/>first entry, acceptance A"]
    G --> T["time t = t_e + (s + rho)/v"]
```

A unit pencil leaves a point at the distance `r` from the OM centre, at the angle
`theta` to the direction of the OM. Scattered at `s` along its path, at the
distance `rho = sqrt(r^2 + s^2 - 2 r s cos(theta))` from the OM, by the angle
`chi` with `cos(chi) = (r cos(theta) - s)/rho`, it brings to a glass of radius
`R << rho`

    dN/ds = mu_s exp(-mu_t (s + rho)) p(cos chi) pi R^2 / rho^2

at the time `t = (s + rho)/v`. The integral over `s` is `pi R^2` times the
fluence of `lighthit.single.single_scattering_rate`
(`tests/test_figures_order1.py` checks it to 1e-6). The glass tables hold the same
integral for the real sphere, with the direction of every photon at its entry,
as ten arrival moments `1, x, z, xx, xz, zz, xxx, xxz, xzz, zzz` and their time
profile, for a grid of `r` and `theta` (`receiver-first-entry.md`).

| | |
|---|---|
| ![](figures/order1/02-scattering-points.png) | Light per metre of the pencil that reaches the glass (blue) and its arrival time (orange), for the brightest pencil of the notebook. The light comes from the first metres of the path. |

## Pencils

An element of length `l` is cut into `n_a = ceil(l/(cell_m/2))` pieces; the
Cherenkov ring of a piece is sampled at `N = ring_nodes` azimuths with a phase
that moves by the golden ratio from element to element. A node goes to the bin of
its position cell (`cell_m`) and its direction pixel on the equi-angular cube sphere
(`6 pixel_face^2` pixels). A bin keeps the light-weighted first and second moments
of position and direction; the arc of a node and the length of a piece add their
uniform variances `delta^2/12`. The pencil of a bin is the mean point, the direction
of the resultant `R = <s>` and the direction covariance `<s s^T> - R R^T` on its two
axes. The total light is kept exactly (`test_ring_bins_hold_the_moments_of_uniform_rings_on_segments`).

A pencil is 18 numbers, 144 bytes: position, direction, two lights, time, major axis,
two direction variances and four numbers of the position spread on the axes
(`_prompt_numba.pencil_shape`). A parent pixel adds its row and the time variance of its
children. The table of all pencils of a component is the largest array of a big event;
`prompt_pencils.GrowingTable` fills it range by range, so it is in memory once.

| | |
|---|---|
| ![](figures/order1/01-pencils-of-elements.png) | Pencils of the 400 synthetic elements of the notebook (14,116 pencils from 478 pieces). |

## From the call to the formula

`transport_shower` (and `TransportKernel.transport_prompt` for one source) reaches the
formula in five steps, each of them a step of the method:

| Call | What it does |
|---|---|
| `prompt.transport_prompt` | selects the OMs, takes order 0 and order 1, gives the response |
| `prompt_units.order1_of_cone` | screen, selection, fine pass of every spectral unit, check of the screen |
| `receiver_prompt.grouped_order1` | pencils of one unit, the budget of its bins, the compiled loop over the OMs |
| `_receiver_prompt_numba.full_spectrum_order1`, `band_order1` | groups of one OM, then its light |
| `_receiver_prompt_numba._spectrum_om`, `_band_om` | charge, time grids and bins of the groups: the formulas below |

The times, counts and metadata are kept by the outer calls; the last two rows only compute.
Nothing is carried from one event to the next: an event gives the same bits before and
after a source ten thousand times brighter or dimmer.

## Groups of one OM

The tables depend on a pencil only through `r`, `theta`, its clock and the arrival
moments weighted with the acceptance `A(c) = a0 + a1 c + a2 c^2 + a3 c^3` of the
OM. In the frame of the pencil the OM axis has the components `(l_x, l_y, l_z)`;
the mirror symmetry in `y` and `u_y^2 = 1 - u_x^2 - u_z^2` turn the counted
charge into ten coefficients `v_m` of the moments (module docstring of
`_receiver_acceptance_moments.py`; `test_narrow_moments_give_the_mean_acceptance_of_mirror_symmetric_arrivals`
checks them against the mean acceptance of random arrivals).

Pencils in the same cell of `ln r` (`merge_log_r = 0.02`), angle (cells of
relative width `merge_theta_ratio = 0.08` above `merge_theta_min = 2e-3` rad),
arrival clock `t_e + r/v` (`merge_tau_ns = 0.5` ns) and branch (inside or outside
the cone of the glass) are summed into one group. A pencil whose angular spread
seen from the OM, `var(direction) + var(position)/r^2`, exceeds
`covariance_tolerance (theta^2 + (R/r)^2)` is *wide*: its group keeps the cubic
monomials of the OM axis and is spread by a Gauss-Hermite rule of its covariance
before it is put back onto the cells, one group after another. A group is read at its mean geometry and
carries the mean clock and a uniform clock window of width `sqrt(12 var(tau))`.
Light that arrives later than 10 ns (`LATE_MARGIN_NS`) after the last time bin
counts in the charge alone and shares one clock cell. For the late secondaries of
a muon of 10 TeV this makes 3.3 million groups of 30 million and halves the time of
their packet; the charges of the OMs move by at most 5e-5 pe, the bins by 1e-7 pe
(`test_light_after_the_window_shares_one_clock_cell`).

| | |
|---|---|
| ![](figures/order1/03-pencil-groups.png) | The 2,178 groups of one OM 2.4-3 m from the source in the plane (`r`, `theta`): the size of a point is its light, the colour its clock. |

**Error of the grouping.** The linear term of the tables in the cell variables
cancels in the mean; what is left is of higher order in the cell widths. Against
single pencils (cells a million times smaller), with all cells scaled by `s`
(`scripts/order1_accuracy.py`, sections 3 and 4):

| `s` | blob: charge | blob: bins (L1) | notebook: charge | notebook: bins (L1) |
|---|---|---|---|---|
| 0.25 | +5.1e-7 | 2.9e-6 | +4.2e-5 | 1.0e-4 |
| 0.5 | -3.3e-5 | 5.5e-5 | -1.8e-4 | 3.5e-4 |
| 1 | -6.0e-4 | 6.2e-4 | -2.0e-3 | 2.5e-3 |
| 2 | -3.6e-3 | 4.0e-3 | -5.8e-3 | 1.1e-2 |
| 4 | -1.3e-2 | 1.5e-2 | -2.4e-2 | 2.8e-2 |

The blob is 3000 pencils of 0.15 m and 0.25 rad seen from 3 m
(`test_grouping_error_is_small_and_of_second_order_in_the_cell_widths`), the
notebook source its 14,116 pencils. From `s = 4` to `s = 0.25` the error falls at
least as fast as the square of the cells on average (by 2.5e4 and 5.2e3 for the
blob, 570 and 280 for the notebook source, against 256), but not steadily: the
factor per halving goes from 1.3 to 65. Without the width cubature the convexity
of the kernel in `theta` makes a wide group 0.31-0.40 % too dark
(`scripts/route_speed/order1_settings.py`).

## Lookup and time bins

A group reads the four table corners of its cell, bilinear in `ln r` and in the
angle coordinate (`(2/pi) asin(r sin(theta)/R)` inside the cone of the glass,
`asinh(r/R (theta - alpha))/asinh(r/R (pi - alpha))` outside, `alpha = asin(R/r)`),
and scales them by `sum_b s_fb mu_s,b exp(-mu_t,b (r - R))/r`. The time profile of a
group is stored on `u = asinh((t - t_f)/w)` with the straight path to the glass
`t_f = (r - R)/v` and the width
`w = (R + r |sin(theta)| (1 - |g|)/(2(1 + |g|)) + r (1 - cos(theta))/4)/v`.
At a bin edge it is read directly, or, with a clock window, through the primitive
in `u`; the quadratic panels of `receiver_time.py` deposit a whole panel at once
when their total-variation bound allows.

| | |
|---|---|
| ![](figures/order1/04-time-profile.png) | Order-1 time profile of the notebook OM from the groups (blue) and from the single pencils (dotted). |

**Checks.**

* A glass of 1 cm at 2 m in the synthetic water: the route gives `pi R^2` times the
  single-scattering fluence within +0.46 %, +0.34 %, +0.14 % in the charge and
  0.62 %, 1.02 %, 0.71 % in the bins (L1) for `theta` = 0.3, 1, 2.5 rad at 129
  angular nodes; the charge difference halves with every doubling of the nodes
  at `theta` = 0.3 (+0.95 % at 65 nodes, +0.23 % at 257)
  (`test_order1_of_a_small_glass_is_pi_r2_times_the_single_scattering_fluence`).
* A pencil aimed at the glass: all its order 1 arrives between the straight path
  `(r - R)/v` and the tangent length `sqrt(r^2 - R^2)/v`, but for 6.4e-5 of it that
  the radial interpolation of the tables puts later
  (`test_order1_of_a_pencil_aimed_at_the_glass_lies_between_the_straight_and_the_tangent_path`).
* The tables against direct glass profiles: 3 % in charge and bins
  (`test_interpolated_charge_and_bins_match_direct_glass_profiles`).

## Straight segments

For the primary track of a muon, `_receiver_segment_numba.segment_pencils` places
point pencils on the segment and its Cherenkov cone directly: Gauss-Legendre panels
along the segment that shrink geometrically towards the point where the cone passes
through the OM centre and are cut so that the front time changes by at most
`front_width` per panel; on the cone a `sinh`-mapped azimuth with a panel edge
where the cone crosses the edge of the glass. The weights of a unit density add up
to the length and every node lies on the cone
(`test_segment_nodes_lie_on_the_cone_and_carry_the_segment_light`). The constants of
the grading (`CONE_GRADING_ANGLE`, `ROOT_OUTSIDE_STEP`, `FAR_FROM_CONE`), halved or
doubled, change the order 1 of a 6 m segment at OMs 0.5-3 m from it by at most
4.2e-4 in the charge and 1.3e-3 in the bins (`scripts/order1_accuracy.py`, section 5).
The steps are separate functions (`axis_frame`, `segment_panel_edges`, `azimuth_rule`,
`azimuth_nodes`, `emit_point_pencils`); their limits (an OM on the axis, a cone far from the
OM, the storage bound of the nodes) are tested in `tests/test_receiver_segment_numba.py`.

## Step by step

`notebooks/order1.ipynb` runs the method on the synthetic water and a synthetic set
of 400 elements and draws every step with `lighthit.figures.order1`
(`scripts/figures.py order1`). Classes and calls of the modules:
[diagrams/order1.md](diagrams/order1.md).
