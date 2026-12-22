# Phase functions

The phase function $p(\cos\chi)$ is the angular law of one scattering: the
probability per steradian that a photon turns by the angle $\chi$. A `Medium`
and a `SpectralMedium` carry it, and every route reads it from there. The
formulas and their sources are in the docstring of
`src/lighthit/phase_functions.py`. The figure comes from
`notebooks/water_and_om.ipynb`, the tables below from
`python scripts/phase_function_light.py` (about a minute).

## The functions

```python
import lighthit as lh

lh.Medium(absorption_per_m=0.02, scattering_per_m=0.022, g=0.9, group_index=1.37)   # Henyey-Greenstein

water = lh.Rayleigh(depolarization=0.039)
dust = lh.FournierForand(particle_index=1.10, size_slope=3.58)
dust = lh.FournierForand.from_backscatter(0.0183)
mine = lh.TabulatedPhaseFunction(angle_deg=angles, values=p, below_first_angle="power")
mix = lh.Mixture([water, dust], shares=[0.1, 0.9])

lh.Medium(absorption_per_m=0.02, scattering_per_m=0.022, phase_function=mix, group_index=1.37)
```

`g` is the short way to write `phase_function=lh.HenyeyGreenstein(g)`; a call
with both is refused.

| Class | Light it describes | Parameters |
|---|---|---|
| `HenyeyGreenstein` | one-parameter law with a smooth forward peak | `g`, the mean cosine |
| `Rayleigh` | the molecules of the water | `depolarization`, the ratio at 90 degrees; 0.039 for pure water |
| `FournierForand` | suspended particles whose number falls as a power of the radius | `particle_index` relative to the water, `size_slope` between 3 and 5 |
| `TabulatedPhaseFunction` | a measurement | angles and values |
| `Mixture` | several kinds of scatterers | functions and their shares of the scattering coefficient |

Every function answers the same questions:

| Call | Answer |
|---|---|
| `p.density(angle_rad)` | $p$, 1/sr |
| `p.share_beyond(angle_rad)` | share of the light scattered by more than the angle |
| `p.angle_of_share(share)` | the inverse |
| `p.mean_cosine`, `p.backward_share` | $\langle\cos\chi\rangle$ and the share beyond 90 degrees |
| `p.legendre_coefficients(L)` | $\beta_0 \ldots \beta_L$ |
| `p.plot()` | the curve |

Three of them side by side, all with parameters used below:

| | HG, $g = 0.9$ | FF, $n = 1.10$, slope 3.5835 | Rayleigh |
|---|---|---|---|
| mean cosine | 0.9 | 0.930 | 0 |
| share beyond 90 degrees | 0.0229 | 0.0183 | 0.5 |
| share within 1 degree | 0.014 | 0.255 | 0.0001 |
| $p$ at 1 degree, 1/sr | 14.5 | 72.8 | 0.117 |
| $p$ at 180 degrees, 1/sr | 0.0022 | 0.0029 | 0.117 |
| $\beta_{96}$ | 0.00004 | 0.20 | 0 |

![Phase functions](figures/water_and_om/03-phase-functions.png)

## A table of measured values

`TabulatedPhaseFunction` takes angles from the first measured one to 180
degrees. Between them $\ln p$ is a smooth monotone cubic in $\ln\chi$. The
values are divided by their integral, and a warning gives the integral if it
differs from 1 by more than 1 %. A measurement seldom reaches 0 degrees, and
the light below its first angle has to be chosen with `below_first_angle`:
`"power"` continues the power law of the first two points, and `"constant"`
holds the first value.

## Forward core

The Fournier-Forand function grows without limit at $\chi \to 0$, and so does
a table continued as a power. Inside 0.01 degrees both are replaced by a
finite function with the same share of the light. A photon turned by 0.01
degrees moves 1.7 cm sideways over 100 m, less than the size of an OM.

## Dependence on the wavelength

The shares of a mixture may be arrays over the wavelengths of the medium. The
molecules and the particles then keep their own functions while their
proportion follows the scattering coefficients:

```python
share = scattering_water / (scattering_water + scattering_dust)
mix = lh.Mixture([water, dust], shares=[share, 1 - share])
medium = lh.SpectralMedium(..., scattering_per_m=scattering_water + scattering_dust, phase_function=mix)
```

`medium.band(wavelength)` gives the mixture at one wavelength. The point
solver and the tables of the orders $\ge 2$ take it band by band. The order-1
tables of the glass sphere and the light of a muon hold one function for all
wavelengths; they refuse shares that depend on the wavelength and name the
reason. There the shares have to be numbers.

## The light at a point

Fluence at 20 m from a source in water with $\mu_a = 0.02$ /m and
$\mu_s = 0.022$ /m, summed over time. The first row gives order 1 and orders
$\ge 2$ in 1/m² per photon; the other rows give the ratios of the same two
numbers to the first row. The angle is counted from the beam, or from the axis
of a cone of 41 degrees.

| Function | flash | beam, 5° | beam, 60° | beam, 150° | cone, 90° | cone, 140° |
|---|---|---|---|---|---|---|
| HG, $g = 0.9$ | 3.87e-5, 1.12e-5 | 3.16e-3, 8.2e-4 | 3.68e-6, 3.29e-6 | 3.67e-7, 4.94e-7 | 2.14e-6, 1.99e-6 | 5.49e-7, 6.82e-7 |
| FF, $n = 1.10$, slope 3.58 | 0.99, 0.97 | 0.57, 0.85 | 0.70, 0.71 | 1.16, 1.10 | 0.72, 0.75 | 0.93, 0.94 |
| HG with the mean cosine of FF | 0.99, 0.96 | 0.91, 1.13 | 0.68, 0.67 | 0.68, 0.66 | 0.68, 0.67 | 0.68, 0.66 |
| 0.1 Rayleigh + 0.9 FF | 1.02, 1.19 | 0.55, 0.76 | 1.57, 1.87 | 5.62, 5.18 | 1.83, 2.21 | 3.94, 4.03 |

An isotropic flash hardly sees the function: the mean over directions keeps
the charge within 5 % for equal mean cosines. A beam sees all of it. One tenth
of molecular scattering raises the light seen from behind five times. The mean
cosine alone does not fix the answer: HG with the mean cosine of the particles
gives 0.68 at 150 degrees where the particles give 1.16.

## Legendre terms

Orders 0 and 1 use $p$ itself. The orders $\ge 2$ use its Legendre
coefficients up to `scattering_degree` $L$ (96 by default). HG with $g = 0.9$
is resolved by the default. The peak of FF is sharper, and its coefficients
fall slowly. The change of the orders $\ge 2$ from $L$ to 768, FF with
$n = 1.10$, same points:

| Source | $L = 96$ | $L = 192$ | $L = 384$ |
|---|---|---|---|
| flash, charge | 0.000005 % | below | below |
| flash, spectrum at 0.3 rad/ns | 1.4 % | 0.31 % | 0.043 % |
| beam, 5° | 6.3 % | 4.4 % | 0.41 % |
| beam, 60° | 11 % | 3.7 % | 1.2 % |
| beam, 150° | 15 % | 5.1 % | 1.7 % |
| cone, 90° | 0.89 % | 0.097 % | 0.035 % |
| cone, 140° | 33 % | 17 % | 0.51 % |

HG with $g = 0.9$ changes by at most 0.0011 % at $L = 96$ in the same table.
The value at 768 is itself uncertain by about 0.5 % for a beam: that is its
change at $L = 1536$ and twice the range of $k$. The point at 140 degrees from
the axis of the cone lies almost exactly opposite to one of its rays, where
the truncated series rings most.

A degree $L$ is seen at the distance $r$ only if the grid in $k$ reaches
$L / r$, so a larger $L$ needs a larger `k_max_per_m` close to the source.

A track and a shower average over directions, and the tables of the routes
describe their light with 32 degrees of the source (`source_degree`). For a
track of 120 m that passes 20 m from the point, the charge of the orders
$\ge 2$ differs from the converged one by

| `source_degree`, `scattering_degree` | 32, 96 (default) | 32, 384 | 64, 96 |
|---|---|---|---|
| HG, $g = 0.9$ | 0.26 % | 0.26 % | 0.045 % |
| FF, $n = 1.10$ | 1.1 % | 1.1 % | 0.4 % |

So the default tables serve FF as well: more terms of the phase function
change nothing, and 64 degrees of the source reduce the error. The sharp peak
needs `scattering_degree` of 384 or more only for one narrow beam in the point
solver. There a series that ends where a coefficient is still above 0.1 gives
a `RuntimeWarning` with the degree and the coefficient.

## Tables

Tables of the scattered light hold the function they were built for, with all
its parameters. A kernel with another function refuses them; equal mean
cosines are not enough. Tables built for HG by earlier versions stay valid,
and their keys have not changed.

## What takes only Henyey-Greenstein

The half-space and plane-parallel solvers of `lighthit.experimental` and the
reference integrals next to them are written for HG. With another function
they stop with an error that names it.

## Tests

| File | Checks |
|---|---|
| `tests/test_phase_functions.py` | normalisation, published numbers, Legendre coefficients, shares and their inverse, the compiled functions |
| `tests/test_phase_function_transport.py` | the orders at a point: analytic limits, numpy against numba, bands of a mixture |
| `tests/test_phase_function_glass.py` | order 1 at the glass sphere |
| `tests/test_phase_function_muon.py` | muon lines, bounds, table checks, an independent photon Monte Carlo |
