# Checks and limits

A response of LightHit is a sum of three parts, and each part has its own
check. The checks fall in three groups: closed forms and limits that need no
second code; independent photon Monte Carlo (MC) codes that share no matrix,
quadrature or Fourier inversion with the solver; and a laboratory in which one
directed photon is followed by the solver, by MC and by analytic limits. The
last section lists where the approximations of the package stop holding. Each
check is a test in `tests/` or a command; every number below is a bound read
from a test or a measured value with its case. The medium is the synthetic one,
{py:func}`~lighthit.medium.synthetic_medium` ($\mu_a = 0.07$ /m,
$\mu_s = 0.022$ /m, $g = 0.9$), unless a test sets another.

The independent codes live in {py:mod}`lighthit.experimental` and
{py:mod}`lighthit.validation`. No default route imports them.

## Analytic limits

The solver of chapter 4, {py:class}`~lighthit.green.PointGreenSolver`, has
cases with a known answer. `tests/test_green.py` runs them:

* **No scattering.** At $\mu_s = 0$ the isotropic Green function is
  $e^{-\mu_a r} e^{i\omega r/v}/(4\pi r^2)$ and orders 1 and $\ge 2$ vanish; a
  directed photon gives zero off its ray
  (`test_no_scattering_limit_is_the_ballistic_green_function`, agreement
  within $10^{-14}$).
* **Weak scattering.** At fixed extinction, order 1 is proportional to $\mu_s$
  and order $\ge 2$ to $\mu_s^2$. Halving $\mu_s$ halves order 1 within
  $10^{-9}$ and quarters order $\ge 2$ within $2\times10^{-2}$
  (`test_weak_scattering_limit_scales_the_orders_as_powers_of_mu_s`).
* **Isotropic scattering.** Order $\ge 2$ of an isotropic medium at 20 m is
  inverted independently with QUADPACK from its analytic spectral resolvent:
  agreement within $2\times10^{-5}$
  (`test_isotropic_real_space_against_infinite_sine_integral`).
* **Far field.** For $\mu_a \ll \mu_s$ and isotropic scattering, the light far
  from the flash is the diffusion mode $e^{-\kappa r}/r$, with $\kappa$ the
  root of $1 = (\mu_s/\kappa)\,\mathrm{artanh}(\kappa/\mu_t)$. The solver
  follows it at 12 m and 15 m within $5\times10^{-5}$, and $\kappa$ is within
  2 % of $\sqrt{3\mu_a\mu_t}$ (`test_far_field_is_the_diffusion_mode`).
* **Order 1 in coordinate space.** Order 1 of a directed photon through the
  $k$-transform agrees with the integral of
  {py:func}`~lighthit.single.single_spectrum` to $3\times10^{-4}$ from 60° to
  180° and to $2\times10^{-3}$ at 30°, where the cut of the $k$ integral
  matters most; the bounds are asserted in
  `test_directed_order_one_through_the_k_transform`.

The direct light of chapter 6 has the same kind of checks: the far limit of the
ring against the central ray, and the sharp ring against plain numpy.

## The stationary $P_N$ reference

{py:mod}`lighthit.experimental.stationary_modes` solves the time-integrated
problem of an isotropic flash in a second way. The angular system is cut at
degree $N$ (the $P_N$ method), which differs from the discretisation of
{py:mod}`lighthit.angular`. Its eigenmodes make the fluence a sum of decaying
exponentials, so no Fourier integral over $k$ occurs.
{py:func}`~lighthit.experimental.stationary_modes.collision_components` splits
the total into orders 0, 1 and $\ge 2$. Order 1 is computed in coordinate
space. The tests of `tests/test_stationary_modes.py` bound:

* order 1 against an independent integral, within $2\times10^{-8}$ at 12, 40
  and 128 m (`test_independent_first_order_scalar`);
* the eigenmode sum at two degrees, within $2\times10^{-8}$
  (`test_positive_eigensum_converges_and_has_finite_leading_mode`);
* the balance $\nabla\!\cdot\! F = -\mu_a Q$ within $10^{-8}$
  (`test_radial_balance`);
* degree 1 against the diffusion formula, within $10^{-14}$
  (`test_degree_one_is_diffusion`).

This is the reference for the total light and the radial current, with no time
profile.

## Independent photon Monte Carlo

Two MC codes of `lighthit.experimental` test the isotropic flash. They sample
free paths with $\mu_s$ and the HG angle directly, and take absorption as the
weight $e^{-\mu_a S}$ along the path. One set of trajectories serves several
absorptions at once.

{py:func}`~lighthit.experimental.shell_mc.shell_estimate` is a track-length
estimator: it sums the path inside a spherical shell and divides by the shell
volume. Every recrossing counts, so the answer is a volume average over the
shell and differs from a first-entry probability. The test
`test_order_zero_matches_closed_form` takes $\mu_s = 0.5$ /m and a shell
$[1.5, 2.5]$ m and compares order 0 with the closed form of the shell: they
agree within 1 %.

{py:func}`~lighthit.experimental.crossing_mc.crossing_estimate` finds every
crossing of an infinitely thin sphere analytically and tallies the scalar
fluence and the outward current. It has no shell-width bias. Against the
$P_N$ eigenmodes, at 20 m and 80 m, with 8000 photons in each of 4 batches
(`tests/test_crossing_mc.py`):

* order 0 reaches the sphere along the radius, and its charge equals
  $e^{-\mu_t r}/(4\pi r^2)$ within 5 %
  (`test_unscattered_order_crosses_head_on`);
* the total charge equals the eigenmode sum within $3\times10^{-3}$
  (`test_total_charge_matches_the_eigenmode_sum`);
* the mean cosine of orders 1 and 2 at the crossing differs from the
  eigenmode value by less than 4 standard errors
  ({py:func}`~lighthit.experimental.crossing_mc.mean_cosine`,
  `test_mean_cosine_matches_the_eigenmode_sum`).

Both codes test the identity of path selection: the derivative of an observable
with respect to $\mu_a$ equals minus the covariance of the observable with the
path. For the crossing code the derivative, taken by differences of
$\pm 2\times10^{-3}$ /m, equals the covariance within $10^{-3}$
(`test_absorption_derivative_equals_minus_covariance`); for the shell code
within $2\times10^{-5}$
(`test_positive_weighted_paths_and_absorption_covariance`).

For a surface, `lighthit.experimental.halfspace` solves the RTE in a
half-space with a Fresnel interface, and
{py:func}`~lighthit.experimental.halfspace_mc.sample_halfspace` is the analog MC
that checks it with no shared mesh. For an isotropic medium
($\mu_a = 0.2$ /m, $\mu_s = 1$ /m, $g = 0$, group index 1.4) the first-collision
term of a pencil beam is $\tfrac{\mu_s}{2\mu_t}(1 - \ln 2)$ in closed form; the
MC of $1.5\times10^5$ photons reproduces it within 5 standard errors, also with
an added absorption (`test_full_hg_reference_matches_exact_isotropic_first_collision`).

## The directed-photon laboratory

The laboratory follows one monochromatic photon emitted along $+z$. It has no
Geant4 shower, no spectrum and no tables of an OM, so it tests the transport
kernel alone. The code is `lighthit.validation`; the command is

```bash
python -m pip install -e '.[validation]'
lighthit-pencil-check --profile quick --output results/pencil
```

A scattered photon hits a mathematical point with probability zero. The MC
therefore measures the scalar fluence in a finite cell, bounded by two radii and
two cosines of the polar angle, with volume
$V = \tfrac{2\pi}{3}(\mu_+ - \mu_-)(r_+^3 - r_-^3)$, and the solver is averaged
over the same cell. The answer is in 1/m² per photon.
`test_cell_volume_and_refinement_keep_the_forward_distribution` fixes this
volume, and `test_cell_average_reduces_to_a_regular_point_away_from_the_axis`
shows that a cell of width 0.002 m at 10 m, 53° off the axis, gives the
point value of all orders within $2\times10^{-5}$. A cell that holds the axis
has no point limit: the answer on the axis is a distribution.

The MC of the laboratory ({py:func}`~lighthit.validation.beam_mc.estimate_cells`)
keeps the weights $e^{-\mu_a S}$, applies Russian roulette below a set weight
and, in the full profile, draws a mixture of HG and isotropic directions with
the density ratio as weight. Each of these has a test: roulette keeps the mean
weight, and the mixture weight equals the density ratio to $10^{-12}$
(`test_roulette_keeps_the_mean_weight`,
`test_mixture_proposal_weight_is_the_density_ratio`). The weighted estimate, the
analog one and different roulette thresholds agree within 6 standard errors
(`test_analog_and_weighted_estimators_and_roulette_thresholds_agree`).

The integrals over all space are exact controls:

$$
\int G_0\, d^3x = \frac1d, \quad
\int G_1\, d^3x = \frac{\mu_s}{d^2}, \quad
\int G_{\ge2}\, d^3x = \frac{\mu_s^2}{a\, d^2}, \quad
\int G\, d^3x = \frac1a ,
$$

with $d = \mu_t - i\omega/v$ and $a = \mu_a - i\omega/v$. The MC matches the
total within 6 standard errors
(`test_global_normalization_and_frequency_phase_with_independent_batches`) and
the solver at $k = 0$ within $10^{-9}$
(`test_rte_at_zero_wave_number_is_the_global_spectrum`).

Every row of the report gets one status, decided in a fixed order by
`row_status` (`test_row_status_in_the_order_of_its_tests`):
`structural_zero`, `insufficient_histories`, `statistics_limited`,
`resolution_limited`, `discrepancy` (difference above 3 standard errors) and
`consistent`. The profile sizes are fixed before a run: `quick` has 12 batches
of 5000 photons, `full` 32 batches of 50,000, 1.6 million in all
(`test_profiles_are_fixed_before_the_run`). The `full` profile refines the
harmonics $L$, the spatial degree $J$, the cut $k_{\max}$ and the cell
quadrature one at a time. The observed spread of these refinements estimates
convergence; it is not a proof of a bound on the remaining error. The 3 %
target is that of this laboratory and changes no tolerance of the event routes.
`--strict` returns 1 on a discrepancy, 2 on a comparison whose precision is not
reached, and 0 otherwise. The time diagnostics are outside this code.

## Where the approximations fail

* **Medium and OM.** The OMs are spheres of one radius in a homogeneous medium
  with one phase function (chapter 2). Boundaries, shadowing by cables and neighbours,
  electronics, noise and the trigger are not modelled.
* **Near field of order $\ge 2$.** The prepared tables start at the distance
  $r_{\min}$ = 3 m from an OM. Source points closer to an OM take their
  order $\ge 2$ part as at 3 m ({py:mod}`lighthit.near_field`). This is an
  estimate: the shower and muon routes cut the near points on
  fitted chords and integrate the correction on original steps, so the two sets
  differ slightly. The OMs that used the clamp are listed in
  `metadata["near_field"]`. A primary muon line that passes through the centre
  of an OM raises in `MuonTransport`; `EventTransport` then takes the shower
  route and records it in `route_fallbacks`.
* **Close OMs in order 0.** The direct ring needs a small cap
  $\rho = \arcsin(R/r)$. The table of chapter 6 gives the error against the
  exact first entry: 2.4 % of charge OM by OM at 2 m, 0.07 % at 20 m. A
  point inside the sphere gives that OM no direct light.
* **Laser.** The laser is a point, isotropic or with a brightness that depends
  on the angle to one axis. A diffuser without this symmetry and the housing of
  the laser are not represented (chapter 11a).
* **Tables.** The glass tables, the order $\ge 2$ pack and the muon atlases
  belong to one medium and one OM response; a change of either needs new
  tables.
* **Numba.** Every route needs it, since the glass tables are evaluated by
  compiled kernels.
* **Shower nodes.** The basis is fitted on electron and photon showers and has
  not been checked on hadronic ones (chapter 6).
* **The laboratory itself.** It tests the kernel under stated assumptions and
  does not replace a check of the conversion of Geant4 steps, of the spectrum,
  of the OM geometry or of a full event.
