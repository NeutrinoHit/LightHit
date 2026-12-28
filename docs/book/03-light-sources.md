# Light sources

Every route of LightHit starts from the light of a source. A charged particle
leaves a Geant4 event as a list of vertices; LightHit turns each pair of
neighbouring vertices into a straight light element that carries two
wavelength-free coefficients, a velocity and a spread of direction. The same
element type holds the steps of an event, a straight track, an artificial
cascade, the nodes of a shower (chapter 6) and the emission cells described at
the end of this chapter. The code is {py:mod}`lighthit.g4_source` (steps),
{py:mod}`lighthit.sources` (elements), {py:mod}`lighthit.vmf` (the spread) and
{py:mod}`lighthit.emission_cells` with {py:mod}`lighthit.cell_numbering`
(cells). The notebook [Light sources](../../notebooks/light_sources.ipynb)
follows an electron of 10 GeV and a muon of 100 GeV from Geant4 rows to cells.
It needs `lighthit-g4`; the figures below are from its electron.

## A Geant4 step as a Cherenkov emitter

Rows $i-1$ and $i$ of one particle make a step: the chord from vertex $i-1$ to
vertex $i$, of length $s$, and the true path $t$ that Geant4 stores with row $i$
({py:func}`~lighthit.g4_source.steps_of_rows`). Multiple scattering inside the
step makes $s \le t$. The velocities $\beta_0$, $\beta_1$ at the two vertices
give the Lorentz factors $\gamma_0$, $\gamma_1$.

**Radiating part.** Over a short step the energy loss per unit path is nearly
constant, so $\gamma$ is linear in the true path $\ell$:
$\gamma(\ell) = \gamma_0 + (\gamma_1 - \gamma_0)\,\ell/t$. The particle radiates
while $\beta n > 1$, that is $\gamma > \gamma_{th} = 1/\sqrt{1 - 1/n^2}$, with
$n$ the reference phase index {py:data}`~lighthit.g4_source.REFERENCE_PHASE_INDEX`
= 1.35, for which $\gamma_{th} = 1.489$. The radiating share of the step is
$f = 0$ if both ends are below $\gamma_{th}$, $f = 1$ if both are above, and
otherwise $f = (\gamma_> - \gamma_{th})/(\gamma_> - \gamma_<)$ with
$\gamma_>$ and $\gamma_<$ the larger and the smaller end
({py:func}`~lighthit.g4_source.radiating_fraction`). The step radiates over
the path $L = f\,t$.

```{figure} ../figures/light_sources/03-radiating-share.png
:width: 70%

Radiating share $L/t$ of the steps of an electron of 10 GeV against the
Lorentz factor at the start of the step. Steps that start below the threshold
(red line) give no light. The steps that cross it radiate over a part, which
grows with $\gamma_0$; from $\gamma_0 \approx 2.5$ nearly all steps radiate in
full.
```

**Yield.** The Frank-Tamm number of photons per unit path and wavelength of a
particle of charge one is

$$
\frac{d^2N}{d\ell\, d\lambda} = \frac{2\pi\alpha}{\lambda^2}
\left(1 - \frac{1}{\beta^2 n^2(\lambda)}\right).
$$

Integrated over the radiating path $L$, with $\lambda$ in nm and $\ell$ in m,

$$
\frac{dN}{d\lambda} = \frac{1}{\lambda^2}\left(c_0 + \frac{c_2}{n^2(\lambda)}\right),
\qquad c_0 = K L, \qquad c_2 = -c_0\,\langle\beta^{-2}\rangle,
$$

where $K = 2\pi\alpha\cdot 10^9 = 4.585\times10^7$ nm/m
({py:data}`~lighthit.constants.FRANK_TAMM_PREFACTOR_NM_PER_M`) and
$\langle\beta^{-2}\rangle$ is the mean of $1/\beta^2$ over $L$. The
coefficients do not depend on the wavelength: the medium gives $n(\lambda)$,
and each band of the transport builds its own spectrum, threshold and cone from
$c_0$ and $c_2$. The effective velocity of the step is
$\beta = \langle\beta^{-2}\rangle^{-1/2}$, and the cone of its light is
$\cos\theta_c = 1/(\beta n)$ (the cone of chapter 6). A step that does not
radiate has $L = 0$ and is dropped.

The mean has a closed form. With the Lorentz factor linear in the path, from
$\gamma_s$ at the radiating end to $\gamma_e$ where the radiation stops,

$$
\langle\beta^{-2}\rangle = 1 + \frac{1}{\gamma_e - \gamma_s}
\left[\tfrac12\ln\frac{\gamma-1}{\gamma+1}\right]_{\gamma_s}^{\gamma_e}
= 1 + \frac{1}{\gamma_s\gamma_e - 1}\,\frac{\operatorname{artanh} z}{z},
\qquad z = \frac{|\gamma_s-\gamma_e|}{\gamma_s\gamma_e-1}.
$$

The second form ({py:func}`~lighthit.g4_source.mean_inverse_beta2`) keeps its
digits at large $\gamma$, where the two logarithms cancel, and holds at
$\gamma_s = \gamma_e$. The test
`test_a_beta_one_step_gives_the_frank_tamm_closed_form` compares the density of
a step at $\beta = 1$ with $K t (1 - 1/n^2)/\lambda^2$: they agree within
$10^{-14}$. `test_the_light_of_a_step_is_the_integral_along_it` compares the
formula with an adaptive quadrature up to $\gamma = 10^8$: they agree within
$10^{-12}$.

The radiating part is cut at the threshold of one index: the reference index by
default and, in the spectral routes, the largest index of the medium. At a
wavelength with a smaller $n(\lambda)$ the end of the radiating part adds
negative light, so the coefficients are exact at the index of the cut.

## The spread of a step direction

The chord is the integral of the particle direction $\hat d(\ell)$ along the
step: $s\,\hat m = \int_0^t \hat d\, d\ell$. Hence $s/t$ is the mean cosine
between $\hat d$ and the chord direction $\hat m$. LightHit takes the
direction of the light of a step as a von Mises-Fisher (vMF) distribution about
$\hat m$, with density per steradian at angle $\alpha$ from $\hat m$

$$
f(\alpha) = \frac{\kappa\, e^{\kappa(\cos\alpha - 1)}}{2\pi\,(1 - e^{-2\kappa})},
$$

where $\kappa \ge 0$ is the concentration ({py:func}`~lighthit.vmf.log_density`).
The mean cosine and the transverse second moment along each of two axes
normal to $\hat m$ are

$$
r' = \langle\cos\alpha\rangle = \coth\kappa - \frac1\kappa, \qquad
\langle(\hat d\cdot\hat e)^2\rangle = \frac{r'}{\kappa}
$$

({py:func}`~lighthit.vmf.mean_cosine`, {py:func}`~lighthit.vmf.moments`).
For large $\kappa$ the density is a Gaussian of variance $1/\kappa$ per
transverse axis; for $\kappa \to 0$ it is isotropic; $\kappa = \infty$ is the
sharp direction. {py:func}`~lighthit.vmf.kappa_of_spread` inverts $r'$: it
returns the $\kappa$ with $1 - r'(\kappa) = $ a given spread, and $\infty$ for
a spread of 0. `tests/test_vmf.py` checks that the density is normalised and that $\kappa$ and $r'$ invert each other to a relative $10^{-10}$. The module also samples the distribution ({py:func}`~lighthit.vmf.sample_cosine`) and gives its Legendre moments ({py:func}`~lighthit.vmf.legendre`).

**The spread of a step.** The light is spread by less than the geometric $1 - s/t$. {py:class}`~lighthit.g4_source.StepSpread`
sets

$$
1 - r' = g(u)\, u, \qquad u = 1 - \frac{s}{t}, \qquad
g(u) = b + a\,\mathrm{clip}\!\left(\frac{\log_{10}(u/u_0)}{D}, 0, 1\right),
$$

with $b = 0.4$, $a = 0.25$, $u_0 = 0.0055$, $D = 1$ decade (the object
{py:data}`~lighthit.g4_source.STEP_SPREAD`). The factor $g$ is an empirical
fit, made so that the light of default Geant4 steps, spread in this
way, is close to the light of Geant4 steps limited to 0.02 mm. One command,
`scripts/msc_step_spread.py`, simulates the electrons, fits $g$ in bins of $u$ and
compares: for showers of 1 and 10 GeV the angular shape of the light differs from
that of the short steps by 2.4 and 2.0 % when the light goes about the chords and
by 0.9 and 0.7 % with this spread. The factor runs from 0.4 for $u < u_0$ to 0.65 for $u > 10\,u_0$. A
straight step ($s = t$) has $\kappa = \infty$. For example a step with
$s/t = 0.9$ has $1 - r' = 0.065$ and $\kappa = 15.4$, and one with
$s/t = 0.999$ has $\kappa = 2500$
(`STEP_SPREAD.kappa`; the doctest of `StepSpread` gives the spread).
`test_the_spread_vanishes_for_a_straight_step_and_follows_its_formula` checks
the formula and that the vMF of the resulting $\kappa$ has the mean cosine
$r'$, to $10^{-9}$.

```{figure} ../figures/light_sources/07-spread-kappa.png
:width: 70%

Concentration $\kappa$ of the steps of an electron of 10 GeV against their true
path, coloured by the kinetic energy at the end of the step. Low-energy steps,
scattered strongly, have the lowest $\kappa$; energetic steps are nearly
sharp. The straight steps ($\kappa = \infty$) are not drawn.
```

The direct light of a spread step is computed in chapter 6; the spread enters
the moments of the emission cells below.

## Light elements

{py:class}`~lighthit.sources.SpectralLightElements` holds $N$ straight
elements. Each has a start point, a unit direction, a chord length, the
coefficients $c_0 \ge 0$ and $c_2 \le 0$, an effective velocity $\beta$, the
emission times at its two ends, and optionally $\kappa$
(`direction_kappa`). It emits uniformly in time along the chord. The cone model
`cone_model` is `"frozen"` (default), where the cone is that of $n_{ref}$ at
every wavelength, or `"spectral"`, where it is that of $n(\lambda)$; the
shower, muon and event routes need `"spectral"`.

Four sources produce elements:

* {py:meth}`G4Shower.from_rows <lighthit.sources.G4Shower.from_rows>` and
  {py:meth}`~lighthit.sources.G4Shower.from_hdf5`: the radiating steps of a
  Geant4 event, with their $\kappa$.
* {py:class}`~lighthit.sources.CherenkovTrack`: a straight track of constant
  $\beta$, cut into elements of 0.5 m by `to_elements`.
* {py:class}`~lighthit.sources.SyntheticShower`: a deterministic artificial
  cascade.
* {py:class}`~lighthit.sources.IsotropicFlash`: a point flash of a laser, a
  separate type that holds a photon number and one wavelength or a spectrum.

The transport takes the two terms of the spectrum apart
({py:meth}`~lighthit.sources.SpectralLightElements.field`): field 0 has $c_0$
photons, field 2 has $-c_2$ photons, both on the cone of $n$, and the second
is subtracted.

{py:func}`~lighthit.sources.light_axis` gives the $c_0$-weighted centroid and
principal axis $\hat a$ of a set of elements (the eigenvector of the largest
eigenvalue of the position covariance, turned along the light). A
{py:class}`~lighthit.sources.SourcePose` (position, direction, earliest time)
places a source: `placed` rotates $\hat a$ onto the direction and moves the
centroid and the earliest start.

## Emission cells

The cost of orders 1 and $\ge 2$ grows with the number of elements, and a
Geant4 shower of several TeV has millions of steps. Steps that emit from nearly
the same place, in nearly the same direction, at nearly the same time and with
nearly the same spectrum can be summed into one element, because the transport
is linear. The cells ({py:class}`~lighthit.emission_cells.EmissionCells`) do
this for orders 1 and $\ge 2$. Order 0 depends on the step directions at the
angular size of an OM, and is always computed on the steps (chapter 6).

**Coordinates.** The frame ({py:func}`~lighthit.emission_cells.frame_of_steps`)
has the light axis $\hat a$, two transverse vectors $\hat u$, $\hat v$ and the
delay origin $\tau_0 = \min_i(t_i - z_i/c)$. Every step gets seven
coordinates ({py:func}`~lighthit.emission_cells.step_coordinates`): the
midpoint $(z, x_u, x_v)$ in the frame, the polar and azimuthal angles
$(\theta, \varphi)$ of its direction about $\hat a$, $1/\beta$, and the delay
$\tau = t - z/c - \tau_0$, the time behind a front that moves along the axis at
the speed of light.

**Levels.** A level {py:class}`~lighthit.emission_cells.CellLevel` gives a bin
size for each coordinate; the integer bins form a key, and steps with equal
keys form a cell ({py:func}`~lighthit.emission_cells.cell_keys`). There are
five levels, fine to coarse:

| level | axial, m | transverse, m | angle | $1/\beta$ | delay, ns |
|---:|---:|---:|---:|---:|---:|
| 0 | 0.25 | 0.10 | 2° | 0.005 | 0.1 |
| 1 | 0.50 | 0.25 | 5° | 0.02 | 0.5 |
| 2 | 1.00 | 0.50 | 10° | 0.05 | 2.0 |
| 3 | 2.00 | 1.00 | 20° | 0.10 | 10.0 |
| 4 | 4.00 | 2.00 | 40° | 0.20 | 40.0 |

({py:data}`~lighthit.emission_cells.DEFAULT_LEVELS`.) A cell that holds less
than `min_fraction` = $10^{-5}$ of the total light $\sum c_0$ passes its steps
to the next level; the last level keeps everything
({py:func}`~lighthit.emission_cells.assign_cells`). The cells kept before the
last level hold disjoint sets of steps with at least `min_fraction` of the
light each, so there are at most $1/$`min_fraction` of them, and the total is
at most $1/$`min_fraction` plus the number of occupied cells of the coarsest
level (`test_the_cascade_bounds_the_number_of_cells`).

```{figure} ../figures/light_sources/13-cells-per-level.png
:width: 60%

Cells kept at each level for an electron of 10 GeV, 7362 cells from 9944
steps. Level 0 is the finest. Steps in cells with less than $10^{-5}$ of the
light pass to the next level.
```

**Sums.** A cell keeps $W = \sum c_0$ and $C_2 = \sum c_2$ exactly. Its
spectrum $\lambda^{-2}(W + C_2/n^2)$ is then the sum of the spectra of its
steps at every wavelength, and its velocity is $\beta = (-C_2/W)^{-1/2}$.
`test_merging_conserves_the_light_at_every_wavelength` checks the sum at three
wavelengths within a relative $10^{-12}$. Position, emission time, length
and duration are $c_0$-weighted means; the direction is that of
$\sum_i c_{0,i}\, r'_i\, \hat d_i$, with $r'_i$ the mean cosine of the
vMF of the step.

**Stencil.** A step spread as a vMF about $\hat d_i$ has the second moments
$\langle\hat d\hat d^T\rangle = (1 - 3b_i)\,\hat d_i\hat d_i^T + b_i I$ with
$b_i = r'_i/\kappa_i$. The light-weighted second moments $S$ of the directions of a cell in the plane
normal to its mean direction $\hat m$ follow from these
({py:func}`~lighthit.emission_cells.tangent_moments_of_steps`). The cell becomes four elements at $\hat m \pm \sqrt{2\lambda_k}\,\hat a_k$
(normalised), each with a quarter of the light, where $\lambda_k$, $\hat a_k$
are the eigenvalues and eigenvectors of $S$. Their mean is $\hat m$ and their
second moment along $\hat a_k$ is $\lambda_k$ before the normalisation, so the
cell keeps the mean and the covariance of the directions of its steps
(`test_the_stencil_keeps_the_mean_and_the_second_moments`). A cell without
spread stays one element. {py:func}`~lighthit.emission_cells.merge` runs all
the steps and returns the elements; a step generator that does not store steps
fills the sums of the finest level ({py:func}`~lighthit.emission_cells.cell_sums`)
and {py:func}`~lighthit.emission_cells.merge_sums` continues from them.

```{figure} ../figures/light_sources/17-direction-of-light.png
:width: 70%

Light of an electron of 10 GeV against the cosine of the direction to the axis,
for the 9944 steps and for the 29448 elements of its cells. The two histograms
follow each other over the whole range of angles.
```

A route uses the cells only when they have at most $1/$`min_reduction` = 1/2
as many elements as there are steps. The electron of 10 GeV gives 29448
elements from 9944 steps (the stencil splits its cells), so its route keeps
the steps.

## Numbering the cells

The cells are the distinct rows of an integer key array with millions of rows.
{py:func}`~lighthit.cell_numbering.first_seen` finds them in one pass with an
open-addressed hash table and sorts only the distinct rows;
{py:func}`~lighthit.cell_numbering.cell_index` numbers them in the order of
`np.unique(key, axis=0)`. `tests/test_cell_numbering.py` compares the numbers
with `np.unique` on 20,000 keys of eight columns: they are equal.

The light sink of a shower of 200 TeV gives 43 million finest cells of 200 bytes
each, and the keys of all of them at one more level would take another 2.8 GB.
{py:func}`~lighthit.emission_cells.merge_sums` therefore numbers them with
{py:func}`~lighthit.cell_numbering.order_of_appearance`: the keys are computed for
blocks of $2^{18}$ cells, each block is numbered on its own, and only its distinct
keys go into the common table. The numbers are those of one pass over all keys
(`test_keys_computed_in_blocks_get_the_numbers_of_one_pass`).
