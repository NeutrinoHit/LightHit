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
    C -->|no| D[Explicit segments]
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
| Phase integration on a smooth amplitude | ![](figures/muon_primary_transport/03-panel-error.png) |
| The part inside the first radial row | ![](figures/muon_primary_transport/04-near-charge.png) |

Classes and calls are in [muon](diagrams/muon.md) and [order 2](diagrams/order2.md).
