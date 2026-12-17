# One directed photon: a transport laboratory

A source emits one monochromatic photon from the origin along **+z**. Find
the response of the medium in three independent ways: analytically, with the
radiative transfer equation (RTE) and by Monte Carlo (MC). The problem has no
Geant4 shower, Cherenkov spectrum, grouping of charged particles or
precomputed OM tables, so it tests the transport kernel itself and its
numerical resolution.

## Running it

```sh
python -m pip install --pre 'lighthit[validation]'
lighthit-pencil-check --profile quick --output pencil-quick
```

The result is `pencil-quick/REPORT.md` with its figures. Geant4 and tables are
not needed. The medium is synthetic: $\mu_a=0.07$ m⁻¹, $\mu_s=0.022$ m⁻¹,
Henyey-Greenstein (HG) scattering with $g=0.9$, group index $n_g=1.36$,
$\lambda=450$ nm.

`quick` is a first look: 60 000 histories, two distances, several RTE
resolutions. `full` uses 1.6 million histories at 10, 30 and 125 m, separate
refinements of $L$, $J$, $k$ and of the cell quadrature, an additional
reference solution, other MC estimators and a check in time. On a MacBook Pro M4
Pro `quick` took 23 s and `full` about 6 min.

```sh
# Reuse only arrays with the same parameters and code hashes:
lighthit-pencil-check --profile full --output pencil-full --resume

# Your own ensemble size, without figures and without the check in time:
lighthit-pencil-check --profile full \
  --photons-per-batch 80000 --batches 32 --no-time --no-plots \
  --output pencil-more-statistics

# The water of your own model at 450 nm:
lighthit-pencil-check --profile full \
  --model my-model.npz --wavelength 450 --output pencil-water
```

Fix the number of histories and the profiles before the comparison. A better
agreement with the MC is no reason to change the seed or the resolution.

## What "the signal at a point" means

A scattered photon hits a mathematical point with probability zero. The MC
therefore measures the **scalar fluence in a finite volume**. A cell is an
interval of the radius $r$ and of the cosine $\mu=\cos\theta$ of the polar
angle; the azimuth covers $2\pi$. With a directed source, an isotropic medium
and a scalar receiver the problem is symmetric about the axis, so the average
over azimuth keeps the whole dependence on the angle to the axis.

The volume of a cell is

$$
 V=\frac{2\pi}{3}(\mu_+-\mu_-)(r_+^3-r_-^3).
$$

Every history gives the sum of the weighted lengths of all parts of its path
inside the cell, divided by $V$. All repeated entries and exits count. After
division by the number of emitted photons the unit of the answer is
**m⁻² per photon**.

The cell is an open volume: it has no glass and absorbs nothing, and its
signal differs from the probability of a first entry. For the comparison the
RTE is averaged **over the same volume**. The files `rte-cell-refinement.npz`
and `point-centres.npz` allow a separate study of the approximation by the
value at the centre.

The polar cap contains the axis of the initial ray. Its $Q_0$ is finite after
the average over the volume. On the axis of a directed point source the answer
is a distribution and $Q_1$ has a singularity. A cap that shrinks to the axis
has no ordinary finite limit. Away from the axis a smaller cell must approach
the regular answer at a point, and there the comparison of the centre with the
average is useful.

## Three orders and analytic checks

The order is the number of scatterings **before the measured part of the
path**: 0, exactly 1, at least 2. Absorption does not count as scattering.

- **$Q_0$.** Away from the initial axis it is exactly zero. For the cap
  $\exp[-(\mu_a+\mu_s-i\omega/v)r]$ is integrated analytically along the
  direct ray and divided by $V$.
- **$Q_1$.** The RTE solver uses the exact HG integral in coordinate space. An
  independent quadrature over the collision angle $\chi$ checks it at regular
  points (`prompt_reference.py`).
- **$Q_{\ge2}$.** This order tests the spectral RTE solution and the inverse
  spatial transform at finite $L$, $J$ and $k_{max}$.

A useful check **over all space** holds for any direction:

$$
 d=\mu_a+\mu_s-i\omega/v,\qquad a=\mu_a-i\omega/v,
$$

$$
 \int G_0\,d^3x=\frac1d,\quad
 \int G_1\,d^3x=\frac{\mu_s}{d^2},\quad
 \int G_{\ge2}\,d^3x=\frac{\mu_s^2}{a d^2},\quad
 \int G\,d^3x=\frac1a.
$$

At $\omega=0$ the sum is $1/\mu_a$, in metres per photon: the integral of a
fluence over space has its own unit. The MC checks these formulas, and the RTE
at $k=0$. The laboratory uses the convention $\exp(+i\omega t)$ throughout.

### A finite OM: a separate check of $Q_0$

For a sphere of radius $R$ centred at $(\rho,0,z)$ the initial ray crosses the
glass when $\rho<R$ and $z>0$. The distance to the first entry is
$\ell=z-\sqrt{R^2-\rho^2}$ and the probability of an entry without scattering
is $\exp[-(\mu_a+\mu_s)\ell]$. For $\rho>R$, or with the sphere behind the
source, $Q_0=0$.

In the report this check has the unit of a **probability**; the efficiency and
the angular response equal one. The MC checks the survival up to the first
entry independently. Scattered light on the glass surface is outside this
laboratory, so compare the volume $Q_{\ge2}$ with a volume answer only.

## How the independent MC works

The main estimator samples the free path with the coefficient
**$\mu_s$**. Absorption enters through the weight $\exp(-\mu_a S)$ and is
integrated exactly on every measured segment. The direction turns by the HG
distribution. The crossings of spherical and conical boundaries are found
analytically, and the part between two roots is tested for membership in the
cell. The code uses no RTE matrix, no Bessel function and no precomputed
kernel.

A path has no fixed maximum length or number of collisions. Small weights go
through **Russian roulette**: a photon of weight $w<\varepsilon$ survives with
probability $w/\varepsilon$ and gets the weight $\varepsilon$. The expectation
stays the same. The threshold $\varepsilon$ changes the variance and the cost;
a separate check varies it by two orders of magnitude.

For weak backward tails the full profile proposes a mixture of physical HG
directions and isotropic ones. At every step the weight is multiplied by the
**ratio of the physical density to the density of the proposal**, so the
expected signal stays physical. A separate check uses HG alone.

Another estimator samples the physical absorption length and ends the history
at the absorption. This analogue estimate carries no continuous absorption
weight. It must agree with the weighted estimate within their errors and
usually has worse statistics at large distances.

To read the code without compilation, call
`estimate_cells(..., backend='python')` on a small ensemble. The local
`numpy.random.Generator` leaves the global NumPy state unchanged.

## Statistics and convergence

The MC keeps independent batches and the second moments of **complete
histories**. Repeated visits are first summed and then squared. The error of a
sum of orders is computed after the orders are added, with their correlations.
Two estimates of the standard error (SE) and the effective number of histories
are given. The comparison uses the larger of the batch and history estimates,
chosen in advance as a conservative diagnostic. It is no strict confidence
interval.

Status of a row of the report:

| Status | Meaning |
|---|---|
| `structural_zero` | $Q_0$ away from the ray: both answers are exactly zero |
| `insufficient_histories` | too few effective histories |
| `statistics_limited` | the SE of the MC exceeds the requested relative accuracy |
| `resolution_limited` | the reference RTE solution still changes under refinement by more than the target |
| `discrepancy` | at resolved accuracy the difference exceeds 3 SE |
| `consistent` | at this accuracy the difference is within 3 SE |

The default threshold of 3% belongs to this **diagnostic experiment**. The
numerical tolerances of $Q_0$ and the event settings of LightHit are separate.
The criterion of one row gives no simultaneous statistical guarantee for all
rows. A small ensemble can give one large pull; that is no reason to change the
seed, to cut the errors or to normalise the answer.

The RTE is refined separately in:

- **$L$**, the number of harmonics of the HG scattering operator;
- **$J$**, the angular expansion in space of the inverse transform;
- **$k_{max}$** and the width of the $k$ panels;
- the radial and polar quadrature of the average over a cell.

$L$ and $J$ are different limits. The free angular tail of the solver extends
beyond $L$. The profile `event_bandwidth` shows $J=32$ in this experiment; the
event route adds its own sources, angular response and tables. The comparison
with the MC uses a stricter reference solution fixed in advance, and the
sensitivity of the coarse profiles is stored separately. The observed spread of
the refinements estimates the convergence and gives no proven bound on the
remaining error.

### An example

The table of `quick` has 24 rows. One of them, the light scattered twice or
more at 125 m in the forward cell, gets the status `discrepancy`:

| Profile | Photons | RTE, m⁻² | MC ± SE, m⁻² | Pull |
|---|---:|---:|---:|---:|
| `quick` | 60 000 | 1.140e-9 | (1.181 ± 0.012)e-9 | −3.49 |
| `full` | 1 600 000 | 1.140e-9 | (1.145 ± 0.004)e-9 | −1.43 |

With 27 times more photons the difference falls from 3.6 % to 0.4 %, and all 27
rows with light agree. The first answer was a fluctuation of a small ensemble.
A true error would have stayed at 3.6 % while its pull grew.

## Time and the Fourier transform

The full profile also follows one regular cell at 30 m. Three curves are
compared:

1. The MC histogram in time, built directly from the parts of the paths in the
   cell.
2. The same histogram after a band-limited representation in frequency.
3. The RTE after the same transform.

The difference of the first two characterises the frequency cut and the
reconstruction. The difference of the last two characterises the transport.
The laboratory also changes the frequency step and the upper cut, merges the
bins of the histogram, and checks the share of the charge in the window and the
causal front $r_{min}/v$. A finite frequency grid can give negative
oscillations and repetitions with the period $2\pi/\Delta\omega$; the values
are neither cut nor normalised.

## Results and exercises

The output directory contains:

- `REPORT.md`, `report.json`, `comparison.csv`: a summary to read and for
  programs;
- `mc-*.npz`: the MC batches, the second moments and, on request, time bins;
- `rte-*.npz`: the solutions with all settings and the hashes of inputs and
  code;
- `charge.png`, `geometry.png`, `convergence.png`, `time.png`: the figures.

`--resume` refuses arrays whose parameters or hashes differ. `--strict`
returns 1 for a discrepancy or a failed analytic check, 2 for charge
comparisons of unresolved accuracy and 0 when these criteria hold. The check in
time is outside this return code, so a successful `--strict` says nothing about
the convergence of the pulse shape in the upper frequency. An ordinary run
completes the report whatever the scientific result, with the status of every
row.

Exercises:

1. Compare $L=24$ and 48 at fixed $J$, then $J=128$ and 256 at fixed $L$.
2. Shrink a cell away from the axis and compare its average with the solution
   at a point. Repeat this for the cap and explain why the limit on the axis
   differs.
3. Change the absorption. Check the normalisation $1/\mu_a$ and its analogue at
   nonzero frequency.
4. Compare physical HG sampling with the mixture that includes isotropic
   proposals. Explain how the variance changes while the mean stays.
5. Compare the raw time histogram with its reconstruction from a finite
   spectrum. Find the numerical parameter that changes the front and the one
   that changes the repetition of the signal.
6. Use the Python interface to make the source isotropic and to set $g=0$.
   Check that the average over the full sphere does not depend on the initial
   direction.

The laboratory tests the kernel and the estimators under these assumptions.
The conversion of Geant4 steps, the spectrum, the OM geometry and the photon
tracer of NTSim need their own checks.
