# Shower nodes for order 0

`ShowerConfig(nodes=NodeConfig())` computes the direct light (order 0) of an
electromagnetic shower on a few hundred elements on the shower axis instead of
its charged steps (10^5 for 100 GeV, 10^6 for 1 TeV). The direct ring
(`direct-ring.md`) is unchanged; only its source is. Orders 1 and >=2 and the
time origins stay on the steps or their emission cells. The option is off by
default: it is fitted on electron and photon showers and not yet checked on
hadronic ones.

Code: `src/lighthit/shower_nodes.py`; the route calls it through
`lighthit.shower.api.order0_nodes`. Basis: `src/lighthit/assets/em_node_basis.json`.
Tests: `tests/test_shower_nodes.py`, `tests/test_shower_route.py`
(`test_order0_on_shower_nodes_leaves_the_scattered_orders`).

## Basis

The steps of a shower in one bin of the effective velocity beta point about
the shower axis with a distribution that hardly depends on the energy or the
depth. `NodeBasis` describes it as a mixture of von Mises-Fisher (vMF)
distributions about the axis:

    f_b(alpha) = sum_j prior_j vMF(alpha; kappa_j),   vMF(alpha; kappa) = kappa exp(kappa (cos alpha - 1)) / (2 pi (1 - exp(-2 kappa))),

with 7 bins of beta (edges 0.74, 0.9, 0.95, 0.98, 0.99, 0.995, 0.998, 1.0001)
and 1, 1, 1, 2, 2, 2, 4 components. Each component carries the node velocity
`beta_j` of its bin. The fit used the smeared step directions of Geant4
electron and photon showers of 1 and 10 GeV (the provenance text of the JSON
file says how; `scripts/shower_nodes/fit_basis.py` makes it). Each step has its own spread inside the step (vMF of
`direction_kappa`, `lighthit.g4_source.StepSpread`), so the directions are
compared through their Legendre moments, which for a vMF factorise:

    <P_l(cos alpha)> = A_l(kappa) P_l(cos alpha_0),   A_l(kappa) = I_{l+1/2}(kappa) / I_{1/2}(kappa)

(`lighthit.vmf.legendre`; large kappa: `exp(-l(l+1)/(2 kappa))`).

## From steps to nodes

`shower_nodes(steps, group_index=..., config=NodeConfig())`:

1. **Axis.** The principal axis of the light (light-weighted centroid and the
   leading eigenvector of the position covariance), oriented along the mean
   direction. The front time `T` is the light-weighted median of `t - s/c`
   (`s` along the axis).
2. **Slices.** The axis is cut in `slice_m = 0.25` m slices; a step goes to the
   slice of its midpoint and to the beta bin of its velocity.
3. **Weights.** In every slice and beta bin the light-weighted moments
   `M_l = sum w P_l(cos alpha) A_l(kappa_step)`, l = 0..20, are fitted by
   nonnegative component light `pi_j`: `sum_j pi_j A_l(kappa_j) = M_l` (least
   squares with the l = 0 row weighted by `light_row_weight = 1e3`, then
   `pi` rescaled to `M_0`). The light of the slice is kept exactly.
4. **Times.** A step is shared among the components by its responsibility
   `r_j ∝ prior_j vMF(alpha; kappa_j)`. Its time is moved along its Cherenkov
   cone to the node point `x_n` on the axis:

       t_e = t_mid - (x_mid - x_n).u min(1/(beta n), 1) n_g / c,

   with `n` the reference phase index of the steps and `n_g` the mean group
   index of the detected spectrum (weights `w_k eta_k / lambda_k^2`,
   `lighthit.shower_basis.detected_spectrum`). A component's time is the
   `r_j w`-weighted mean of `t_e`.
5. **Elements.** Each component with `pi_j > 0` becomes one element along the
   axis over its slice: velocity `beta_j`, `direction_kappa = kappa_j`,
   `c0 = pi_j / (1 - 1/(beta_j n)^2)`, `c2 = -c0 / beta_j^2` (so its light at
   the reference index is `pi_j`), start time `t - slice_m / (2c)`.

Steps stay steps (with their own spread) when a node cannot hold them:

* `t_e - s/c - T > late_ns = 5` ns: light from photonuclear products, decays
  and neutron captures, up to 10^5 ns late, about 10^-4 of the light;
* midpoint farther than `off_axis_m = 1` m from the axis;
* midpoint closer than `near_receiver_m = 1` m to an OM: an OM inside the
  shower sees the transverse spread of the light that axial nodes leave out
  (OMs on the axis 3 m from a 100 GeV shower centre: +14 % and +38 % with the
  nodes alone, within 1.4 % with this rule);
* below the Cherenkov threshold at the reference index or outside the beta bins.

`metadata["direct"]["nodes"]` reports the counts of nodes and kept steps, the
axis and the settings.

## Step by step

`notebooks/shower_nodes.ipynb` runs the method step by step on a stored Geant4
electron of 100 GeV and draws every step with `lighthit.figures.shower_nodes`.
Its figures (`scripts/figures.py shower_nodes`):

| Step | Figure |
|---|---|
| 1-3. axis, placement, kept steps | ![](figures/shower_nodes/01-steps-on-axis.png) |
| 3. lag behind the front | ![](figures/shower_nodes/02-front-lag.png) |
| 2. light per slice and bin | ![](figures/shower_nodes/03-light-profile.png) |
| 4-5. moments of one cell | ![](figures/shower_nodes/04-cell-moments.png) |
| 6. node times | ![](figures/shower_nodes/05-node-times.png) |
| 7. light of nodes and steps | ![](figures/shower_nodes/06-node-light.png) |

Classes and calls of the module: [diagrams/shower-nodes.md](diagrams/shower-nodes.md).

## Why only order 0

The node directions are wide (`kappa` down to 1). Order 0 integrates a wide
vMF exactly (the ring's spread quadrature). Orders 1 and >=2 take sharp
directions: the four-point cell stencil of a wide vMF fails (order 1 was 80 %
low through cells of nodes), and an equal-probability ring quadrature of the
components kept the mean cosine but left 10-15 % errors and made more elements
than the cells of the steps. The scattered orders therefore stay on cells.

## Measured (2026-12-05, Mac M4 Pro, one thread)

Geant4 electron showers in the BGVD water model, order 0 of the direct ring on
the nodes against the same ring on the steps.

**OM map.** Virtual OMs (glass of the kit, looking down) at 5-70 m from the
shower centre, polar angles 0-180 degrees from the axis, 4 azimuths, 1 ns bins;
40 showers of 10 GeV, 20 of 100 GeV, 4 of 1 TeV:

* on the Cherenkov cone the charge agrees within about 1.5 %, the mean time
  within 0.1 ns;
* single OMs at 45 degrees and 40-70 m from 10 GeV showers: up to 15 %, below
  0.13 Poisson sigma;
* backward (polar angle >= 150 degrees): -5 to -15 %, below 0.25 sigma; the mean time 0.3-0.6 ns early
  against an arrival-time rms of 1.3-3.4 ns;
* the whole map: total charge within -3 to +4 % per shower.

**OMs inside the shower** (`near_receiver_m`). OMs at 3, 5 and 10 m from the
centre, polar angles 0-180 degrees:

| Showers | `near_receiver_m` | Steps kept near OMs | Largest bias (OM) | Largest in sigma |
|---|---|---:|---|---:|
| 100 GeV (4) | 0 | 0 | +38 % (3 m, backward) | 13.4 |
| 100 GeV (4) | 1 m | 12,000-24,000 | within 1.4 % | 0.8 |
| 1 TeV (2) | 0 | 0 | +18 % (3 m, backward), +14 % (3 m, on axis) | 50 |
| 1 TeV (2) | 1 m | 164,000-169,000 | +1.5 % (3 m, 15 degrees) | 3.9 |
| 1 TeV (2) | 2 m | 471,000-504,000 | +1.0 % (3 m, 30 degrees) | 2.2 |

At 1 TeV an OM 3 m from the shower holds 10^4-10^5 pe, so 1.5 % is many
Poisson sigma; such OMs saturate in practice. 1 m is the default.

**Whole route** (`ShowerTransport` on the BGVD cluster, default settings
against `nodes=NodeConfig()`; CPU of one event):

| Shower | Steps | Nodes | Direct ring | Node build | Order 0 on OMs above 1 pe | Orders 1, >=2 |
|---|---:|---:|---|---:|---|---|
| e 100 GeV, seed 1 | 20.5 s | 17.9 s | 3.32 -> 0.28 s | 0.08 s | +2.4 % (2 OMs), 0.15 sigma | identical |
| e 100 GeV, seed 2 | 18.7 s | 15.8 s | 3.27 -> 0.23 s | 0.08 s | -1.6 % (2 OMs), 0.15 sigma | 1 OM differs by 1e-5 pe |
| e 1 TeV, seed 1 | 86.3 s | 53.9 s | 33.0 -> 0.52 s | 0.80 s | -0.9 % (6 OMs), 0.21 sigma | identical |
| e 1 TeV, seed 2 | 94.2 s | 64.4 s | 31.5 -> 0.54 s | 0.77 s | -1.3 % (6 OMs), 0.30 sigma | identical |

The node build is 0.08 s for the 10^5 steps of 100 GeV and 0.80 s for the
10^6 steps of 1 TeV. With the nodes the event is dominated by order 1 (the
prompt stage: 12 s of 18 s at 100 GeV, 38 s of 54 s at 1 TeV).

Not measured: hadronic and muon showers, energies above 1 TeV, other machines.
