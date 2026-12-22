# Light of a primary muon at an optical module

The [primary fit](muon-primary.md) turns the steps into straight pieces.
The [atlases](muon-ge2.md) give integrals of such pieces for one optical
model. `muon.universal_primary.transport_universal_primary` combines them
at the receivers of an event. A piece can contribute through several
methods at one OM. For example, the centre can lie in the order-1 atlas
while both ends need explicit integration.

```mermaid
flowchart TD
    S[Primary steps] --> R[Direct ring on original steps]
    S --> P[Fitted pieces in each OM frame]
    P --> A{Inside the atlas domain?}
    A -->|yes| B[Difference of two primitives]
    A -->|no| C{Beta correction supported?}
    C -->|yes| M[Charge modes]
    C -->|no| D[Explicit segments: rays, or the cone as a line]
    P -->|inside inner sphere| N[Near part on original steps]
    B --> Q[Sum all-time charges]
    M --> Q
    D --> Q
    R --> Q
    Q --> T[Select time profiles]
    T --> F[Align clocks or integrate directly]
    F --> H[Sum and bin at the receiver]
    N -->|after selection| H
```

## Piece geometry and selection

For an OM at displacement $\mathbf D$ from a piece start, `piece_frame`
computes $z=\mathbf D\cdot\hat a$ and $\rho=|\mathbf D-z\hat a|$.
At distance $s$ along the piece the signed distance to closest approach
is $u=z-s$. An atlas primitive is evaluated at both endpoints in $u$.
Order 1 takes the OM normal in this frame. Order $\ge2$ takes the opposite
look. For an atlas clock $\alpha_0$ and an actual clock $\alpha$, the shift

$$t_c+(\alpha_0-\alpha)(u_l+u_h)/2$$

makes the times equal at the midpoint. If the difference at either end
exceeds the 1 ps allowance of [the time anchors](muon-ge2.md), the time
profile needs direct integration. For order 1, `first_coverage` gives the
lengths that pass the radius, interval and cone tests before the charge
budget and time checks. `split_source` scales both spectral coefficients
by the fraction of length kept. `subset_kernel` restricts the receivers
without changing the optical model.

## Stationary charge

In `muon.first_charge_only.first_scattering_charge_only` a wavelength
node contributes only for an open cone, $\beta n_b>1$. Its positive
weight multiplies the light $c_0+c_2/n_b^2$ and the response of a segment
at that cone. The time integral of a shifted impulse is one. Hence
the stationary calculation needs neither a histogram nor a clock.
When all OMs have already been selected and time anchors are available,
the time integral also gives the explicit order-1 charge.

For each order-1 interval outside the base rows, both
[segment bounds](muon-primary.md#bound) majorise the positive quadrature.
If $q_{jb}\le B_{jb}$, summing with $w_b\ge0$ preserves the inequality.
Taking the smaller of the two total bounds also preserves it. Drop the
longest prefix $D$ in increasing bound order within the per-OM budget.

$$0\le \sum_{j\in D}q_j\le\sum_{j\in D}B_j\le 10^{-6}\ {\rm pe}.$$

This statement uses the glass acceptance assumption in the bound derivation.
It covers the discrete positive spectral rule in exact arithmetic.
Wavelength discretisation, roundoff and interpolation have separate errors.

The line of "The cone as a line" below serves the route in place of most explicit
order-1 integrals.

## Filon panels

For $u\le0$ the time $\tau=\sqrt{\rho^2+u^2}/v-\alpha u$ decreases
strictly in $u$. In `muon.filon_ge2`, `backward_panels` splits the
interval at radial knots and in viewing angle. `retarded_inverse`
maps time nodes back to $u$. Each `wavelength_plane` supplies the
unphased point response $G$ for all queries before the mapping closes.
On $\tau=m+hx$ interpolate only $A=G/(\alpha-u/(vr))$. For Legendre
coefficients $a_\ell$, `filon_integral` evaluates

$$h e^{i\omega m}\sum_\ell 2i^\ell j_\ell(h\omega)a_\ell.$$

The plane wave has modulus one, so replacing $A$ by $I$ costs at most
$2h\max|A-I|$ per panel. The polynomial tests in `test_filon_ge2.py`
check all degrees through the interpolation degree. `backward_ge2_filon_many`
adds the bands before restoring density and the closest-approach phase.
Its alternative, `gauss_points`, resolves both amplitude and phase in $u$.

## Direct rules

Measured 2026-12-13 with the glass bundle and the stored muon inputs.
Run from the repository root with `LIGHTHIT_DATA` set. The input directory
contains the trusted event files described by the script.

```sh
NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/shower_basis/probe_direct_ge2_backend.py INPUTS
```

Set `INPUTS` to the golden checker's `data/inputs` directory, containing
`bundle-muon-1TeV.pkl` and `g4-muon-300GeV.pkl`.

The 1 TeV muon had no direct order $\ge2$ charge or spectrum intervals.
The 300 GeV muon had seven spectrum intervals and no direct charge calls.
For those seven rows the error is $\sum|S-S_{24}|/\sum|S_{24}|$ over
all intervals and frequencies. Times are wall seconds for one pass after
warming the first interval. The point contractions are compared on the
same RTE pack. The reference doubles the fixed order on each panel.

| Rule | Point contraction | Relative error | s |
|---|---|---:|---:|
| fixed24 | fused-looks | 0 | 9.754 |
| fixed12 | fused-looks | 3.332e-7 | 3.221 |
| adaptive | fused-looks | 3.332e-7 | 3.123 |
| fixed24 | generic | 1.701e-14 | 2.576 |
| fixed12 | generic | 3.332e-7 | 1.279 |
| adaptive | generic | 3.332e-7 | 1.256 |
| Filon, all bands | fused-looks | 3.327e-7 | 1.841 |
| Filon, prepared fold | fused-looks | 2.481e-5 | 0.1999 |

`DirectGe2` uses fixed12 by default. The route uses `DirectGe2.many`
with Filon on five intervals and spatial Gauss on two. `foldable` accepts
the prepared fold up to a relative residual of 1e-3 over degrees
([band selection](computation.md)). The last two rows separate the effect
of folding from that of time integration. The full-band comparison rules
are available in the measurement script. For these spans the adaptive
spatial rule reaches the fixed order.

The same command gives the effect of the primary limits. The cone cut
(1e-6 rad) and the speed cut ($|1-\beta|>10^{-5}$) exclude respectively
0 and 0 of 35 fitted chords at 1 TeV, 15 and 2 of 33 at 300 GeV, before
radial cuts. Both samples have maximum relative coefficient defect
2.22e-16. The largest omitted bounds were 3.98e-7 and 9.71e-7 pe,
respectively. The time margin 1.05 covers a fractional score deficit
$1-1/1.05$ (4.76%) at threshold. In the joint route the fine receivers
already have threshold zero. None of these tests certifies the atlas
error on arbitrary trajectories.

### Resolution in synthetic water

```sh
NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/measure_primary_panels.py
```

The receding piece starts at twice the minimum radius in transverse
distance. Against order 24 on panels of at most 2 m the results are

| Span (m) | Gauss nodes | Relative error | Filon nodes | Relative error |
|---:|---:|---:|---:|---:|
| 0.03 | 2 | 6.43e-12 | 6 | 1.93e-14 |
| 0.1 | 3 | 8.66e-14 | 6 | 6.80e-15 |
| 0.25 | 4 | 9.93e-15 | 6 | 8.09e-16 |
| 0.6 | 6 | 2.48e-16 | 6 | 4.79e-14 |
| 1 | 8 | 2.02e-16 | 6 | 1.26e-11 |
| 2 | 12 | 1.96e-16 | 12 | 4.52e-12 |
| 8 | 48 | 3.08e-8 | 36 | 1.17e-9 |
| 16 | 96 | 2.18e-8 | 42 | 1.65e-7 |

The short rules retain high accuracy with fewer points. For long
backward intervals the batch uses six-node Filon panels from 8 m if
they need at most 65% of the spatial points, leaving room for the
inverse map and Bessel moments. At 8 m the count ratio is 0.75,
at 16 m it is 0.4375. These are measured examples, not an optimum.

## The cone as a line

Outside the order-1 atlas, the passes closer than its 3 m first of all, the
rays through the glass tables cost about half a second per OM. Seen from an
OM the muon is a uniform straight line whose photons leave at one angle, and
order 1 of such a line is a smooth integral over three angles without tables
(`muon/cone_line.py`, formula and variables in its docstring; the triangle and
the glass are shared with the halo, `muon/line_light.py`). With
`primary_cone_line` (on in `route_config()`) the route works in this order:

1. the atlas and the time anchors answer what they support;
2. `on_line` decides for each OM which of the remaining pieces may join the
   line. An OM closer than `MIN_DISTANCE_M` = 0.5 m to the track keeps the
   rays, and so do the pieces whose Cherenkov angle is more than
   `MAX_CONE_SHIFT_RAD` = 0.01 rad from that of $\beta=1$ or that turn by more
   than 1 degree from the nearest one (`MAX_BEND_DEG`);
3. `cone_line_order1` computes all these OMs in one call, with the 25
   wavelength nodes of the reduced rule.

Error of the line against the rays for a track shifted to the given distance
from an OM: three muons of 100 GeV and 1 TeV, charge and sum of the absolute
differences of the 5 ns bins over the charge.

| Distance, m | Charge, % | Bins, % |
|---:|---:|---:|
| 0.25 | -6 to -12 | 7 to 8 |
| 0.3 | -4 to -5 | 4 to 6 |
| 0.5 | -1 to -3.4 | 1 to 4 |
| 0.7 to 1 | -1 to -2 | 1 to 10 |
| 1.5 to 3 | +0.3 to +1 | 1 to 3 |
| 6 to 50 | -0.5 to +2 | 0.3 to 7 |

The largest differences in the bins are sharp fronts that fall on the other
side of an edge. Below 0.5 m the glass, 0.2 m in radius, is no longer small,
hence the limit. The other approximations are weaker at the distances
tested, 0.5 to 8 m: a Cherenkov angle 0.01 rad away from that of $\beta=1$
changes the error by at most 1.3 %, and kinks of the 100 GeV muon enlarged 30
times, to 5.6 degrees within 60 m of the OM, by 0.4 %.

The bend matters where a muon stops. An OM ahead of the end of the track gets
the light of the last pieces close to the Cherenkov angle, the nearest piece is
the one that scattered most, and its prolongation points past the track. Whole
events on the synthetic array, 2026-12-22, against single steps with drawn
directions (the reference of `direct-ring.md`, "Four and five levels"): largest
difference of the charge of an OM in units of its Poisson error for the limit of
the bend

| Muon, GeV | seed | 60 degrees | 3.5 | 2 | 1 | rays only |
|---:|---:|---:|---:|---:|---:|---:|
| 13.28 | 21 | 0.181 | | 0.012 | | 0.012 |
| 13.28 | 3 | 0.133 | | 0.021 | | 0.021 |
| 20 | 1 | 0.158 | 0.064 | 0.035 | 0.023 | |
| 30 | 1 | 0.088 | 0.055 | 0.055 | 0.055 | 0.055 |
| 45 | 2 | 0.059 | 0.022 | 0.022 | 0.022 | |
| 62, 100, 200 | 1 | 0.014-0.021 | | same | | same |

The rest at 30 GeV belongs to the halo line. The 100 GeV muon along a string takes
18.3 and 18.7 s with the limit of 1 degree, 15.7 and 17.5 s with 60; one of its OMs
changes by 9 %, 0.08 of its Poisson error.

Whole events, rays against the line (Baikal-GVD cluster, 14 cores):

| Muon | Wall, s | CPU, s | Charge of an OM, median / largest difference | 2 ln L |
|---|---|---|---|---|
| 100 GeV along a string | 34 -> 23 | 132 -> 78 | 0.04 % / 0.07 % | 0.0009 |
| 1 TeV, 1.5 m from a string | 69 -> 44 | 374 -> 268 | 0.0001 % / 0.07 % | 0.0011 |
| 100 GeV, 20 m from a string | 13 -> 13 | 42 -> 42 | below 1e-6 | below 1e-5 |
| 100 GeV, inclined | 14 -> 13 | 41 -> 37 | below 1e-6 | below 1e-5 |

The times are of the second call in one process, after compilation. Far from
the OMs the atlas and the time anchors answer almost everything, and the line
has little to do.

The columns have the meaning of [the halo table](muon-secondaries.md#the-halo-as-a-line).
`replace(route_config(), primary_cone_line=False)` integrates the pieces that
the atlas and the time anchors leave ray by ray.

The notebook repeats the comparison without private data, on one piece of a
100 GeV muon at 4 to 12 m. The rays need good tables: with 10 distances between
0.5 and 40 m the line is 4 to 7 % below them, with 40 distances and the
default nodes 0.6 to 1.7 %.

`tests/test_cone_line.py` compares the line with the sum of directed pencils
(`single_spectrum`) for two pieces of track within 1 %, with the rays through
the glass tables within 2 % in charge and 4 % in the bins, and checks the
steps of the integrals, the limits and the route.

## Near passes

`near_field.near_portions` intersects each finite step with the open ball
of radius $R$ at each OM. A line with $\rho<R$ can miss it entirely
over the step. `near_field_ge2` uses the amplitude at $R$ in the actual
directions and the phase at $r$. For a differentiable continuation the
point error is at most $(R-r)\sup|\partial_rG|$. It vanishes at $R$.
Inside the sphere that derivative is unknown. See the
[near-pass measurements](transport-kernel.md#near-passes-near_fieldpy).
`add_near_field` updates detailed charges, active time bins and the
stored spectrum, and reports affected OMs.

The synthetic script above compares 5 cm panels of order 6 with half
the width and twice the order. Relative spectral errors at zero impact,
the numerical axial displacement of 1 nm, half the radial minimum and
grazing incidence were 6.95e-16, 6.95e-16, 1.42e-15 and 1.64e-16
(2026-12-13). This checks integration of the clamp alone.

## Step by step

[The notebook](../notebooks/muon_primary_transport.ipynb) follows a
100 GeV Geant4 muon. Run `python scripts/figures.py muon_primary_transport`
to draw these figures with `lighthit.figures.muon_primary_transport`.

| Step | Figure |
|---|---|
| Available lengths at one OM | ![](figures/muon_primary_transport/01-piece-coverage.png) |
| Stationary order 1 and the time integral | ![](figures/muon_primary_transport/02-stationary-charge.png) |
| Where the cone line collects its light | ![](figures/muon_primary_transport/03-cone-nodes.png) |
| The cone line and the rays | ![](figures/muon_primary_transport/04-cone-against-rays.png) |
| Phase integration on a smooth amplitude | ![](figures/muon_primary_transport/05-panel-error.png) |
| The part inside the first radial row | ![](figures/muon_primary_transport/06-near-charge.png) |

Classes and calls are in [muon](diagrams/muon.md) and [order 2](diagrams/order2.md).
