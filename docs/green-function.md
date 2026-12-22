# Green function of the RTE: the point solver

`PointGreenSolver` computes the light of one photon at point detectors in an
infinite homogeneous medium, separately for the orders of scattering 0, 1 and
>=2, as spectra in the angular frequency omega; `GreenResult.readout` turns
them into time bins. It needs no tables, caches or private data, and the
tables of the routes are integrals of the same Green function.

Code: `src/lighthit/angular.py` (the angular system, layer `rte`),
`_angular_numba.py`, `green.py`, `single.py`, `single_fast.py`, `readout.py`.
Tests: `tests/test_angular.py`, `test_angular_m_blocks.py`,
`test_angular_numba.py`, `test_green.py`, `test_single.py`,
`test_single_fast.py`, `test_readout.py`, `test_backend_selection.py`.
Notebook: `notebooks/green_function.ipynb`. Classes and calls:
[diagrams/rte.md](diagrams/rte.md).

```python
import numpy as np
import lighthit as lh

solver = lh.PointGreenSolver(lh.synthetic_medium())          # SolverSettings() defaults
result = solver.solve(np.linspace(0.0, 1.2, 121),            # omega, rad/ns, from 0
                      [[10.0, 0.0, 0.0], [0.0, 20.0, 5.0]],  # detector - source, m
                      direction=None)                        # isotropic flash
result.charge_per_m2                                         # photons per m^2, all orders
profile = result.readout(np.arange(0.0, 600.0, 5.0), sigma_ns=2.0)
profile.components                                           # (detector, bin, order)
```

## The physics in one picture

```mermaid
flowchart LR
  A["RTE of one photon<br/>(1/v d/dt + s.grad + mu_t) u = mu_s P u + delta"] -->|"e^{+i omega t}, e^{-i k.x}"| B["(d0 + i k mu) u = mu_s P u + delta<br/>d0 = mu_t - i omega/v"]
  B -->|"reciprocity, Legendre p_l(mu)"| C["tridiagonal system in l<br/>gamma_l = mu_s g^l, l <= L"]
  C -->|"free ratios R_l close row L"| D["h_l(k, omega) of orders 1 and >=2"]
  D -->|"j_l(kr) P_l(c) k^2 w_k / 2 pi^2"| E["G_>=2(r, omega)"]
  F["order 1 in coordinate space<br/>full HG, closed formula + quadrature"] --> G["G_1(r, omega), time bins"]
  H["order 0: e^{-mu_t r}/4 pi r^2 at r/v"] --> I["time bins"]
  E -->|"(1/pi) Re sum w_i ... e^{-i omega t}, exact per bin"| I
  G --> I
```

## 1. The RTE in frequency and k-space

The radiance `u(x, s, t)` of one photon emitted at the origin at t = 0 in the
direction `s0` obeys

    (1/v d/dt + s.grad + mu_t) u = mu_s int p(s.s') u(s') dOmega' + delta(x) delta(t) delta(s - s0)

with the phase function p of the medium ([Phase functions](phase-functions.md)). LightHit
transforms time with `U(omega) = int u(t) e^{+i omega t} dt` and space with
`u(x) = int d^3k/(2 pi)^3 e^{i k.x} u(k)`, so `d/dt -> -i omega` and
`s.grad -> i k mu`, `mu = s.k/|k|`:

    (d0 + i k mu) u = mu_s int p u dOmega' + delta(s - s0),     d0 = mu_t - i omega / v.

A point detector that counts every photon measures the fluence
`int u dOmega`. The operator `d0 + i k mu - mu_s P` is complex symmetric
(multiplication by mu and the kernel p(s.s') are symmetric), so the fluence
for the source direction s0 equals `w(mu0)`, the solution of the same
equation with the uniform source 1, at `mu0 = s0.k/|k|`. That solution has
no azimuth about k: it is expanded in the orthonormal Legendre polynomials
`p_l = sqrt((2l+1)/2) P_l`, `w = sum_l h_l p_l(mu)`. Derivation in the module
docstring of `lighthit.angular` (steps 1-2).

## 2. The angular system

HG scattering is diagonal, `int p p_l dOmega' = g^l p_l`, and Bonnet's
recurrence gives `mu p_l = a_{l+1} p_{l+1} + a_l p_{l-1}`,
`a_l = l / sqrt(4 l^2 - 1)`. For every (omega, k):

    (d0 - gamma_l) h_l + i k (a_l h_{l-1} + a_{l+1} h_{l+1}) = f_l,     gamma_l = mu_s g^l (l <= L), 0 above,

and the uniform source is `f_l = sqrt(2) delta_{l0}`.

**Free moments** (`free_moments_and_ratios`). Without scattering
`w = 1/(d0 + i k mu)` with the moments `b_l = int p_l / (d0 + i k mu) dmu`,
`b_0 = sqrt(2) arctan(k/d0)/k`. `F_l = int P_l/(d0 + i k mu) dmu` obeys
`(l+1) F_{l+1} = (2l+1) z F_l - l F_{l-1}`, `z = i d0/k`,
`F_1 = z F_0 + 2/(i k)`; F is the solution that decays as `rho^l`,
`rho = 1/(z + sqrt(z-1) sqrt(z+1))` (`|rho| < 1`, `eta = -ln|rho|`). Where
`eta (N+3) < 3` the forward recurrence loses less than a factor e^6 = 400 to
rounding and is used; elsewhere the ratios come from the backward (Miller)
recurrence started `max(32, ceil(28/eta))` degrees above N+1, which damps the
error of its start by e^-56 (W. Gautschi, "Computational aspects of
three-term recurrence relations", SIAM Review 9 (1967) 24-82). The Numba
backend (`lighthit._angular_numba`) runs the same recurrences node by node.

**Exact tail.** Above L the right-hand side is zero and the solution is the
free one, `h_{l+1} = R_l h_l` with `R_l = b_{l+1}/b_l`. Row L then closes with
the extra diagonal `i k a_{L+1} R_L`, the exact Schur complement of all higher
degrees (`solve_tail_system`). The streaming is never truncated; only the
scattering is. The degrees `L < l <= J` follow from the free ratios.

**Orders.** Free: b. One scattering: the free system with `f = gamma b`.
Two and more: the full system with `f = gamma h1` (`angular_components`).
Each order has its own right-hand side, so no nearly equal numbers are
subtracted. At k = 0 the orders are the whole-space integrals
`int G_0 = 1/d0`, `int G_1 = mu_s/d0^2`, `int G_>=2 = mu_s^2/(a d0^2)`,
`a = mu_a - i omega/v` (times sqrt 2; `tests/test_angular.py`).

**Azimuthal blocks** (`resolvent_rows`). An OM with an angular acceptance
needs the blocks m != 0, coupled by `a_lm = sqrt((l^2 - m^2)/(4 l^2 - 1))`,
`l >= |m|`. Their free ratios come from those of m = 0 by the raising
relation of the associated Legendre functions written in ratios
(`free_tail_ratios_m`), checked against a continued fraction
(`tail_ratios_continued_fraction`). The tables of the routes
(`lighthit.directional`, `lighthit.receiver_vertex`) use them.

## 3. From k to the detectors

With the plane-wave expansion
`e^{i k.r} = sum_l (2l+1) i^l j_l(kr) P_l(k.r/kr)` and the addition theorem,
`int dOmega_k e^{i k.r} P_l(k.s0/k) = 4 pi i^l j_l(kr) P_l(c)`, `c = r.s0/r`:

    G(r) = sum_k sum_{l <= J} [w_k k^2 / (2 pi^2)] sqrt((2l+1)/2) i^l j_l(kr) P_l(c) h_l(k)

(`spatial_weights`). An isotropic flash keeps l = 0 only. The integral over k
runs on Gauss-Legendre panels up to `k_max`, with the weights multiplied
above `k_max/2` by `T = 1 - I_a(5, 5) = (1-a)^5 (1 + 5a + 15a^2 + 35a^3 + 70a^4)`,
`a = 2k/k_max - 1`, whose first four derivatives vanish at both ends
(`taper`).

## 4. Order 1 and order 0

The truncation at L suits order >= 2, but the light scattered once keeps the
sharp forward peak of the HG function (`0.9^96 = 4e-5`). `lighthit.single`
computes it in coordinate space with the full function:

* directed photon, scattering at `a s0` and flying `b` to the detector,
  `a + b = S = v t`:
  `a = (S^2 - r^2)/(2(S - r c))`, `cos theta_s = (r c - a)/b`, and
  `dPhi_1/dt = mu_s v p(cos theta_s) e^{-mu_t S} / (b (S - r c))`;
* isotropic flash, scattering points on the prolate spheroid with foci at
  source and detector:
  `dPhi_1/dt = 2 mu_s v e^{-mu_t S} Y <p> / (r S)`,
  `Y = artanh(r/S)`, `cos theta_s = 1 - 2 delta cosh^2 y`,
  `delta = (S^2 - r^2)/S^2`, `<p>` the mean over `y in [0, Y]` by a 48-point
  Gauss rule (`spheroid_rule`; converged to 1e-13 for g <= 0.95,
  `tests/test_single.py`).

Spectra: one adaptive quadrature in the excess path up to `36/mu_t`
(`single_spectrum`); bins: the rate integrated per bin, or against the
Gaussian readout (`single_bins`). Order 0 of an isotropic flash is
`e^{-mu_t r} e^{i omega r/v}/(4 pi r^2)`; a directed photon has no order 0
off its ray.

## 5. Readout

A real signal has `U(-omega) = conj U(omega)`, so
`u(t) = (1/pi) Re int_0^inf U e^{-i omega t} d omega`. Per bin the time
integral is exact, `Delta_j sinc(omega Delta_j / 2 pi) e^{-i omega tbar_j}`,
with `tbar_j` the bin centre; a
Gaussian resolution multiplies U by `e^{-sigma^2 omega^2/2}`; the integral over
omega is the trapezoid rule on the grid (`inverse_bins`). A grid spaced by
`d omega` repeats the waveform every `2 pi / d omega`: `readout_bins`
interpolates a coarse table grid onto a finer readout grid with the same cut
and warns when the window is longer than the period. In the point solver
orders 0 and 1 are integrated in physical time (`time_bins`); only order >= 2
is inverted.

## Settings and their accuracy

`scripts/green_settings.py` (2026-12-12) compares order >= 2 with a
converged reference (L = 160, J = 640, k_max = 20 /m, panels 0.015 /m of 12
nodes) in the synthetic medium, omega = 0, 0.1, 0.3 rad/ns, at 7 detectors.
The reference itself differs from a finer one (L = 192, J = 768,
k_max = 24 /m, panels 0.0125 /m) by at most 4e-5 in the charge and 1.1e-5
in the spectra of a directed photon (1e-10 for an isotropic flash), so the
entries below are all meaningful. Each entry is the signed relative
difference of the charge (omega = 0), (G - G_ref)/G_ref, then the largest
|G - G_ref|/|G_ref| over the three frequencies:

| detector | quick | defaults | refined |
|---|---|---|---|
| directed, 9.5 m, 18 deg | -0.46 / 1.0 | -0.034 / 0.16 | -0.039 / 0.041 |
| directed, 14.1 m, 45 deg | +0.14 / 0.20 | -7.7e-4 / 2.9e-3 | +2.1e-3 / 2.7e-3 |
| directed, 10.4 m, 55 deg | -0.31 / 0.68 | -4.4e-4 / 0.016 | -7.8e-4 / 0.019 |
| directed, 20 m, 90 deg | +0.14 / 4.4 | -8.2e-5 / 8.0e-4 | +4.1e-3 / 0.10 |
| directed, 14.1 m, 135 deg | +0.041 / 6.5 | +1.4e-5 / 1.4e-3 | +8.4e-4 / 0.67 |
| directed, 30.4 m, 171 deg | -5.8 / 10 | +0.18 / 1.7 | +0.053 / 2.9 |
| directed, 10 m, 180 deg | +13 / 13 | +6.4e-4 / 2.1e-3 | +1.4 / 2.0 |
| isotropic, all 7 detectors, largest | 1.0e-4 / 8.3e-3 | 1.8e-7 / 1.9e-6 | 5.8e-8 / 2.6e-4 |
| solve time, 7 detectors, directed / isotropic | 0.26 / 0.10 s | 1.21 / 0.25 s | 4.44 / 0.29 s |

(times on a loaded Mac). The same script changes one setting of the
defaults at a time (directed photon, charge / largest):

| detector | defaults | L = 160 | J = 320 | finer k grid |
|---|---|---|---|---|
| 9.5 m, 18 deg | -0.034 / 0.16 | -0.034 / 0.16 | -0.034 / 0.16 | +1.9e-3 / 2.3e-3 |
| 30.4 m, 171 deg | +0.18 / 1.7 | +0.18 / 1.7 | +1.4e-4 / 2.4e-3 | +4.8 / 103 |
| 10 m, 180 deg | +6.4e-4 / 2.1e-3 | +3.5e-5 / 2.1e-3 | +6.4e-4 / 2.1e-3 | +4.4 / 70 |

(finer k grid: k_max = 20 /m, panels 0.015 /m of 12 nodes; J = 640 gives
the same as J = 320). So three different settings limit the defaults: near
the forward ray the grid in k (a warning is given above `c = 0.98`); far
from the source J, which must exceed about k_max r, the largest argument of
`j_l(kr)` that the k integral reaches (160 against 182 at 30.4 m); straight
backward L. For the same reason a larger k_max alone needs a larger J: with
k_max = 20 /m and J = 160 the backward points are several times off.
`refined` (L = 48) is less accurate than the defaults at most of these
points. `quick` is meant for an isotropic flash.

## Analytic checks

* no scattering: the isotropic Green function is the ballistic
  `e^{-mu_a r} e^{i omega r/v}/(4 pi r^2)` to 1e-14, a directed photon gives
  zero, the readout spreads the delta by the normal distribution
  (`test_green.py::test_no_scattering_limit_is_the_ballistic_green_function`);
* weak scattering at fixed extinction: G_1 proportional to mu_s, G_>=2 to
  mu_s^2;
* far field of isotropic scattering: the pole `k = i kappa` of the k-space
  resolvent, `1 = (mu_s/kappa) artanh(kappa/mu_t)`, gives
  `G -> kappa^2 e^{-kappa r}/(2 pi r mu_s^2 [mu_t/(mu_t^2 - kappa^2) - 1/mu_s])`;
  the solver agrees to 5e-5 at 12-15 m (mu_a = 0.05, mu_s = 1 /m), and kappa
  is within 2 % of the diffusion value `sqrt(3 mu_a mu_t)`
  (`test_far_field_is_the_diffusion_mode`);
* the transform with l > 0: order 1 of a directed photon (g = 0.5, r = 5 m,
  30 to 180 degrees), as h^(1)_l(k) of the angular system through the
  spatial weights, against the coordinate-space integral of `single_spectrum`:
  within 1.3e-3 at 30 degrees and 1.4e-4 beyond, the difference falling
  ninefold from k_max = 12 to 20 /m
  (`test_directed_order_one_through_the_k_transform`);
* the isotropic real-space Green function of g = 0 against an independent
  sine-transform quadrature (`test_isotropic_real_space_against_infinite_sine_integral`);
* the angular system against a dense quadrature in mu
  (`dense_finite_rank_reference`), the free moments against a direct
  quadrature in both branches, the m blocks against a dense inverse;
* order 1: the isotropic rate is the mean of the directed rate over the
  directions; the directed charge against the first-flight integral; the
  isotropic g = 0 closed form;
* readout: a Gaussian delta and the exponentially modified Gaussian pulse
  against their exact bins (`test_readout.py`).

## Step by step

`notebooks/green_function.ipynb` goes through the steps in the synthetic
medium and ends with the time response in the Baikal water at 450 nm next
to it. Its figures (`scripts/figures.py green_function`; the last one, with
the Baikal water, is not in the repository):

| Step | Figure |
|---|---|
| angular 4. free moments | ![](figures/green_function/01-free-moments.png) |
| angular 5-6. orders, tail above L | ![](figures/green_function/02-angular-orders.png) |
| green 1. quadrature in k | ![](figures/green_function/03-k-quadrature.png) |
| green 2-3. integrand in k | ![](figures/green_function/04-k-integrand.png) |
| green 4. order 1 | ![](figures/green_function/05-first-order-rate.png) |
| green 3-5. spectra, isotropic flash | ![](figures/green_function/06-spectrum.png) |
| green 3-5. spectra, directed photon at 55 deg | ![](figures/green_function/07-spectrum.png) |
| readout 3-4. weights | ![](figures/green_function/08-resolution-weights.png) |
| readout 1-4. a known pulse | ![](figures/green_function/09-known-pulse.png) |
| readout 5. period of the grid | ![](figures/green_function/10-grid-period.png) |
| readout 6. time response, isotropic flash | ![](figures/green_function/11-time-response.png) |
| readout 6. time response, directed photon | ![](figures/green_function/12-time-response.png) |
