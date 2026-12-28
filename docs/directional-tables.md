# Directional tables: the scattered light at a directional OM

A directional table holds the light scattered once (order 1) and two and more
times (order >=2) that an OM with an angular acceptance counts from a source
cell with a directed emission, as a function of one variable, the distance
`r` between the cell and the OM, for every frequency `omega`. The directions
of the source, of the OM axis and of the line between them enter through
exact rotations. The routes read these tables for every (cell, OM) pair of an
event; the order >=2 pack of the shower and muon routes is built from them
(`transport-kernel.md`, `computation.md` section "Tables").

Code: `src/lighthit/cache.py` (grid and acceptance), `rotation.py`
(couplings, Wigner d, real rotation rows, frames), `directional.py` (the
table, its key and file, the numpy definition of the response),
`_directional_numba.py` (the fused response). Tests: `tests/test_cache.py`,
`test_rotation.py`, `test_directional.py`, `test_directional_numba.py`,
`test_figures_directional.py`. Notebook: `notebooks/directional_tables.ipynb`.
Classes and calls: [diagrams/tables.md](diagrams/tables.md). Timing script:
`scripts/time_directional.py`.

```python
import numpy as np
import lighthit as lh
from lighthit.cache import CacheGrid
from lighthit.directional import DirectionalCache

settings = lh.SolverSettings(scattering_degree=16, spatial_degree=16, k_max_per_m=3.0,
                             k_panel_per_m=0.05, k_order=8)
grid = CacheGrid.geometric(3.0, 60.0, n_radii=48, omega_per_ns=[0.0, 0.05, 0.1])
table = DirectionalCache.build(lh.synthetic_medium(), settings, grid,
                               acceptance_degree=3, radial_phase="flight")
table.coefficients.shape        # (omega 3, radius 48, source degree 17, pair 10, order 2)
table.coefficients_at([12.5])   # the spline at any r inside the grid
```

## The tables in one picture

```mermaid
flowchart LR
  A["angular system in k-space<br/>rows G^(nu)_(lambda l)(k), nu <= lambda <= L_A"] -->|"fold +-nu with c(lambda, l, J, nu)"| B["g_(lambda l J)(k)"]
  B -->|"sum_k w_k k^2 j_J(kr) / 2 pi^2"| C["T_(lambda l J)(r)"]
  C -->|"sum_J i^J c(lambda, l, J, mu)"| D["t_(l lambda |mu|)(r, omega)<br/>file directional-key.npz"]
  D -->|"cubic spline in ln r of t e^(-i omega r/v) / s(r)"| E["t at any r"]
  E -->|"rotate S to the frame of r_hat, Y_(lambda mu)(n_hat), alpha_lambda"| F["R: light at the OM, orders 1 and >=2"]
```

## What a table holds

`DirectionalCache.coefficients[w, i, l, p, o]` is
`t_(l lambda |mu|)(r_i, omega_w)` in m^-2 (photons per m^2 of OM area per
photon of the source channel), with

| axis | variable | grid |
|---|---|---|
| `w` | `omega`, rad/ns | `CacheGrid.omega_per_ns`; the routes use 65 |
| `i` | `r`, m | `CacheGrid.radii_m`, geometric; the routes use 220 radii from 3 to 300 m |
| `l` | source degree `l <= L_s` | the routes use `L_s = 32` |
| `p` | pair `(lambda, |mu|)`, `|mu| <= lambda <= L_A` | `CouplingTable.pair_lambda`, `pair_mu`; 10 pairs for `L_A = 3` |
| `o` | scattered order | `cache.MOMENT_ORDERS = ("one_finite_L", "two_or_more")` |

The light counted by an OM from one source cell, in the frame whose polar
axis is `r_hat`, is

    R(r, omega) = sum_(l, lambda, mu) alpha_lambda t_(l lambda |mu|)(r, omega) Y_(lambda mu)(n_hat) S_(l mu)(omega)      (*)

with `alpha_lambda` the Legendre coefficients of the acceptance
`A(x) = sum (2 lambda + 1)/(4 pi) alpha_lambda P_lambda(x)`
(`cache.acceptance_coefficients`), `n_hat` the OM axis and `S_(l mu)` the
real harmonic moments of the emission (`axial_source`). For an isotropic OM
(`alpha_0 = 4 pi`) and an isotropic flash (`S_00 = 1/sqrt(4 pi)`) the
response is `t_000`.

## How it is built

The formulas, with the derivation, are in the docstring of
`lighthit.directional`; the steps of `DirectionalCache.build`, in the order
of the code:

1. **Couplings** (`CouplingTable.build`, `rotation.clebsch_gordan`):
   `c(lambda, l, J, mu) = (-1)^mu <lambda mu; l -mu | J 0>`, nonzero only
   for `l + lambda + J` even.
2. **Bessel weights** (`bessel_weights`), once for all frequencies:
   `B_J(r, k) = w_k k^2/(2 pi^2) j_J(kr)`.
3. **Angular rows** (`angular_rows`), for every `omega`: the rows
   `G^(nu)_(lambda l)(k)` of both scattered orders of the angular system
   (`lighthit.angular`), at a point OM or at the first entry into the glass
   sphere (`receiver_vertex`).
4. **Fold** (`fold_azimuthal_blocks`):
   `g_(lambda l J) = sum_nu (2 - delta_nu0) c(lambda, l, J, nu) G^(nu)_(lambda l)`.
5. **Bessel transform and pairs** (`radial_coefficients`):
   `T_(lambda l J)(r) = sum_k B_J(r, k) g_(lambda l J)(k)` and
   `t_(l lambda mu) = sum_J i^J c(lambda, l, J, mu) T_(lambda l J)`.

At `lambda = 0` the table is the Green function of the point solver
(`green-function.md`): `sum_l sqrt(2l + 1) P_l(c) t_(l00)(r)` is the
fluence of a photon emitted at the angle `arccos c` to `r_hat`.
`tests/test_directional.py::test_the_table_at_its_radii_is_the_green_function`
checks this to relative 1e-11 for an isotropic flash and a directed photon.

## How it is interpolated

`DirectionalCache.coefficients_at(r)`: a cubic spline (not-a-knot) in `ln r`
of `t(r) exp(-i omega r / v) / s(r)`, `s(r) = exp(-mu_a r)/(4 pi r^2)`
(`reference_amplitude`, `flight_phase`). Dividing out the spreading, the
absorption and the phase of the flight time leaves a slowly varying
function. With at least 4 radii (`cache.MIN_CUBIC_RADII`) the spline is
exact for a cubic in `ln r`, and for a smooth function its error falls as
`h^4`, `h = Delta ln r` (`tests/test_directional.py`: ratio between 12 and
20 when `h` halves); with 2 or 3 radii it is the line or the parabola
through them. The routes' tables have `h = ln(100)/219 = 0.021`; halfway between
their radii the spline is within 1.1e-5 up to 100 m (next section). In the notebook (`L_s = 16`) the
largest error relative to the largest value of each channel is 0.11 at 24
radii from 3 to 60 m (`h = 0.13`) and 3.2e-3 at 48 radii (`h = 0.064`), a
ratio of 33 instead of 16: the channels of high `l` oscillate in `r` and are
not yet in the `h^4` regime there. Radii outside the grid are refused.

`PreparedDirectionalKernel.from_cache` stores the same spline per interval
for the fused kernel of `_directional_numba`, which evaluates (*) for every
(OM, cell) pair without forming the arrays of the numpy definition
`directional_response`. In the case of `scripts/time_directional.py` (64
cells, 8 OMs, `L_s = 8`, `L_A = 3`, 2 frequencies) the numpy definition
takes 20 ms and the fused kernel 0.9 ms (2026-12-12, loaded 14-core Mac).

## Settings of the solve

What a finer value of each default of `KernelConfig` changes in a table
(`python scripts/directional_convergence.py`: synthetic water, 0 and 0.3 rad/ns,
`L_A = 3`). The number is the largest `|T - T'| / |T'|` over the radii and
frequencies of the interval, with the norm over all channels; "smooth" keeps the
source degrees `l <= 8`, a source about 15 degrees wide. Order 1 / orders >= 2:

| finer setting | 3-4 m | 5-7 m | 7-10 m | 10-30 m | 30-100 m | 100-300 m |
|---|---|---|---|---|---|---|
| `scattering_degree` 96 -> 128 | 9e-8 / 3e-7 | 9e-8 / 2e-7 | 9e-8 / 1e-7 | 1e-7 / 1e-7 | 4e-8 / 2e-8 | 3e-5 / 6e-7 |
| `radial_nodes` 220 -> 439 | 1e-5 / 6e-6 | 1e-6 / 5e-7 | 4e-7 / 2e-7 | 5e-7 / 8e-8 | 1e-7 / 1e-8 | 1e-2 / 7e-5 |
| `k_order` 10 -> 16 | 4e-16 / 6e-16 | 5e-16 / 6e-16 | 6e-16 / 6e-16 | 5e-15 / 2e-15 | 6e-12 / 3e-13 | 3e-2 / 7e-5 |
| panels of half the width | 4e-16 / 7e-16 | 5e-16 / 6e-16 | 6e-16 / 6e-16 | 5e-15 / 2e-15 | 1e-11 / 4e-13 | 8e-3 / 3e-5 |
| `k_max_per_m` 8 -> 24 | 0.67 / 0.47 | 0.26 / 0.16 | 1e-2 / 8e-3 | 2e-4 / 1e-4 | 1e-7 / 2e-8 | 8e-2 / 1e-4 |
| the same, smooth | 3e-2 / 1e-2 | 9e-4 / 3e-4 | 1e-4 / 3e-5 | 1e-5 / 2e-6 | 1e-7 / 5e-9 | 8e-2 / 6e-5 |

The channel `l` needs `k r > l`, and the taper lets `k` pass freely only up to
`k_max/2`: with `k_max = 8` /m the degrees up to 32 are complete from
`2 * 32 / 8 = 8` m on. For sharp sources closer than that, set
`k_max_per_m = 24` (32 gives the same numbers; the build takes 33 s in place of
13 s). The glass tables have the same limit. `lighthit-laser-table` takes 24 for a
source with harmonics ([directed flash](directed-flash.md), "Near the laser"). The
tables of the shower and muon routes hold 48 harmonics and take 24 as well. They are
read for the orders >= 2 only. Against 96 harmonics, for the cone of a muon at 3.4 to
100 m (water of Baikal-GVD, 480 nm), the light of a long track changes by at most
0.08 % with 48 harmonics and by 0.34 % with 32; that of a track that ends near the OM,
by 0.4 % and 1.0 %. In the last column order 1 has
fallen to about 1e-16 of its value at 3 m (`exp(-0.092 * 297) (3/300)^2`), and the
round-off of the integral over `k` shows.

## Key and file

`directional.table_key`: `directional-<key>.npz`, the key being the first 20
hex digits of the SHA-256 of the JSON of everything that changes the
numbers:

| entry | why |
|---|---|
| the medium of the band without its provenance label (wavelength, absorption, scattering, `g`, group index) | the RTE |
| `SolverSettings` (`scattering_degree`, `spatial_degree`, `k_max_per_m`, `k_panel_per_m`, `k_order`, `taper`) | the angular system and the quadrature in `k` |
| the frequencies, radial range and number of radii | the grid (the radii are geometric, so range and number fix them) |
| `radial_phase` (`"flight"` for the routes) | the phase removed before the spline |
| `L_A` | the pairs |
| `KERNEL_KIND`, now `"directional_m_blocks"` | the method; a change of the solver that moves the numbers at equal settings takes a new name |
| `receiver_contract` (`first_entry_contract`: glass radius, vertex numerics, scattering degree) | the boundary of step 3 |

The angular backend, the OM positions, efficiency and area do not enter.
`tests/test_directional.py` checks that the key changes with every entry and
not with the provenance label, the backend or the detector, and that it
equals a fixed reference key (the names of existing
files). It also holds a few numbers of two small tables: when they move, the
test asks for a new name of the method, so that a table of the earlier method
is not read as one of the new. How a kernel finds a stored table and what it checks on load is in
`computation.md` section "Tables".

The file (`DirectionalCache.save`, `load`) is an `.npz` with `radii_m` (R,),
`omega_per_ns` (W,), `coefficients` (W, R, L_s + 1, P, 2) complex and
`metadata`, the JSON of `DirectionalCache.metadata()`: the method (absent in
files written before 0.4.0a7), medium, settings,
source and acceptance degrees, `moment_orders`, `radial_phase`, units,
angular backend, receiver contract and build times.

## Step by step

`notebooks/directional_tables.ipynb` goes through the steps in the synthetic
medium with a small table (`L = L_s = 16`, `L_A = 3`, `k <= 3` /m, 48 radii
from 3 to 60 m, 3 frequencies). Its figures (`scripts/figures.py
directional_tables`):

| Step | Figure |
|---|---|
| 1. couplings | ![](figures/directional_tables/01-coupling-table.png) |
| 4. rows folded over the azimuthal blocks | ![](figures/directional_tables/02-folded-rows.png) |
| 5. the table divided by `s(r)` | ![](figures/directional_tables/03-table-against-distance.png) |
| 6. interpolation error, `h = 0.064` | ![](figures/directional_tables/04-interpolation-error.png) |
| 7. light at OMs around a narrow beam (`kappa = 10`), with its sign | ![](figures/directional_tables/05-response-against-direction.png) |
