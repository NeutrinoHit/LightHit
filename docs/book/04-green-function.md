# The point Green function

The Green function of the radiative transfer equation (RTE) is the light that
one flash at a point leaves at another point of an infinite homogeneous
medium. LightHit computes it for a point detector that counts every photon, and
splits it by the number of scatterings: order 0 (none), order 1 (exactly one),
order $\ge 2$. The code is {py:mod}`lighthit.angular` (the angular system),
{py:mod}`lighthit.green` (the solver), {py:mod}`lighthit.single` (order 1) and
{py:mod}`lighthit.readout` (time bins). The notebook
[Green function](../../notebooks/green_function.ipynb) runs each step in the
synthetic medium {py:func}`~lighthit.medium.synthetic_medium` ($\mu_a = 0.07$ /m,
$\mu_s = 0.022$ /m, $g = 0.9$).

## The RTE for a point flash

Let one photon be emitted at the origin at $t = 0$ in the direction
$\hat s_0$. Its radiance $u(\mathbf x, \hat s, t)$ obeys

$$
\Big(\frac1v\partial_t + \hat s\cdot\nabla + \mu_t\Big) u
= \mu_s \int p(\hat s\cdot\hat s')\, u(\hat s')\, d\Omega'
+ \delta(\mathbf x)\,\delta(t)\,\delta(\hat s - \hat s_0),
$$

with $v = c/n_g$ and $p$ the phase function of chapter 2. With
$U(\omega) = \int u\, e^{+i\omega t} dt$ and the Fourier transform in space,
$\partial_t \to -i\omega$ and $\hat s\cdot\nabla \to ik\mu$, where $\mu$ is the
cosine between $\hat s$ and $\hat k$. For every $(\omega, k)$

$$
(d_0 + ik\mu)\,\tilde u = \mu_s \int p\,\tilde u\, d\Omega' + \delta(\hat s - \hat s_0),
\qquad d_0 = \mu_t - \frac{i\omega}{v}
$$

({py:func}`~lighthit.angular.complex_extinction`).
A point detector that counts every photon measures $\int \tilde u\, d\Omega$.
The operator on the left is complex symmetric, so this fluence equals $w(\mu_0)$,
the solution of the same equation with the uniform source 1, at
$\mu_0 = \hat s_0\cdot\hat k$. The source is uniform, so $w$ has no azimuth
about $\hat k$. It is expanded in the orthonormal Legendre polynomials
$p_\ell = \sqrt{(2\ell+1)/2}\,P_\ell$:
$w = \sum_\ell h_\ell\, p_\ell(\mu)$.

## The angular system and its tail

HG scattering is diagonal in $\ell$, with $\int p\, p_\ell\, d\Omega' = g^\ell p_\ell$,
and streaming couples $\ell$ to $\ell\pm1$ through the recurrence
$\mu p_\ell = a_{\ell+1}p_{\ell+1} + a_\ell p_{\ell-1}$,
$a_\ell = \ell/\sqrt{4\ell^2-1}$. The coefficients obey the tridiagonal system

$$
(d_0 - \gamma_\ell)\, h_\ell + ik\,(a_\ell h_{\ell-1} + a_{\ell+1} h_{\ell+1}) = f_\ell,
\qquad \gamma_\ell = \mu_s g^\ell\ (\ell \le L),\quad \gamma_\ell = 0\ (\ell > L),
$$

with $f_\ell = \sqrt2\,\delta_{\ell0}$
({py:func}`~lighthit.angular.scattering_eigenvalues`). Only the scattering is
truncated, at the degree $L$. The streaming is kept to every degree.

Without scattering, $w = 1/(d_0 + ik\mu)$ and its moments
$b_\ell = \int p_\ell\, d\mu/(d_0 + ik\mu)$ start from
$b_0 = \sqrt2\arctan(k/d_0)/k$ and follow the same three-term recurrence. It
decays as $\rho^\ell$, $\rho = 1/(z + \sqrt{z-1}\sqrt{z+1})$, $z = id_0/k$. The code runs the recurrence
forward where it is stable and backward (Miller) elsewhere
({py:func}`~lighthit.angular.free_moments_and_ratios`).

Above $L$ the right-hand side is zero, so the solution is the free one,
$h_{\ell+1} = R_\ell h_\ell$ with $R_\ell = b_{\ell+1}/b_\ell$. Row $L$ then
closes with the extra diagonal term $ik\,a_{L+1}R_L$, which is the exact Schur
complement of all degrees above $L$
({py:func}`~lighthit.angular.solve_tail_system`). The degrees
$L < \ell \le J$ follow from the free ratios
({py:func}`~lighthit.angular.extend_above_truncation`). The orders
({py:func}`~lighthit.angular.angular_components`) have separate right-hand
sides: the free solution is $b$, one scattering solves the free system with
$f = \gamma b$, two or more solve the full system with $f = \gamma h^{(1)}$.
No nearly equal fields are subtracted.

```{figure} ../figures/green_function/02-angular-orders.png
:width: 70%

The coefficients $|h_\ell|$ of the three orders at three wave numbers, with
$L = 24$ (dash-dotted line). At $k = 0.05$ /m they fall by tens of decades over
64 degrees. At $k = 3$ /m they hardly fall, because streaming populates high
degrees there; the free ratios carry them beyond $L$.
```

## From $k$ to the detector

For a detector at $\mathbf r$, $c = \hat r\cdot\hat s_0$, the plane-wave
expansion and the addition theorem give

$$
G(\mathbf r) = \sum_{\ell \le J}\sum_k
\frac{w_k k^2}{2\pi^2}\sqrt{\tfrac{2\ell+1}{2}}\; i^\ell j_\ell(kr)\, P_\ell(c)\; h_\ell(k)
$$

({py:func}`~lighthit.green.spatial_weights`). The nodes $k$ and weights $w_k$
are Gauss-Legendre panels up to $k_{max}$, and above $k_{max}/2$ the weights are
multiplied by the taper $T = 1 - I_a(5,5)$, $a = 2k/k_{max} - 1$
({py:func}`~lighthit.green.taper`; `test_taper_is_the_complement_of_the_incomplete_beta_function`,
$10^{-15}$). An isotropic flash is the mean over $\hat s_0$, and only
$\ell = 0$ survives. All detectors of one call share the angular solve
({py:func}`~lighthit.green.multiple_scattering_spectrum`).

```{figure} ../figures/green_function/04-k-integrand.png
:width: 70%

The integrand of order $\ge 2$ against $k$ for an isotropic flash at 10, 20 and
40 m, each scaled to its maximum. It oscillates with the period $2\pi/r$ and
is carried by $k$ below about 1 /m.
```

The settings are in {py:class}`~lighthit.green.SolverSettings`: $L$ = 96,
$J$ = 160, $k_{max}$ = 6 /m, panels of 0.04 /m with 8 nodes (1200 nodes in
all), taper on. The degree $J$ must exceed about $k_{max} r$, the largest argument of
$j_\ell(kr)$ that the integral reaches.

## Order 1 and order 0 in coordinate space

For the Henyey-Greenstein law with $g = 0.9$ the last retained coefficient is
$g^{96} \approx 4\times10^{-5}$, so a series truncated at $L$ cannot hold the forward peak of the phase function
that light scattered once keeps. {py:mod}`lighthit.single` computes order 1 in
coordinate space with the full phase function. Let $S = vt$ be the path length, $a$
and $b$ the flights before and after the scattering, and $\theta_s$ the
scattering angle. A directed photon scatters at $a\hat s_0$ and flies
$b = |\mathbf r - a\hat s_0|$ to the detector, with $a + b = S$; then

$$
\frac{d\Phi_1}{dt} = \frac{\mu_s v\, p(\cos\theta_s)\, e^{-\mu_t S}}{b\,(S - rc)},
\qquad a = \frac{S^2 - r^2}{2(S - rc)}.
$$

For an isotropic flash the scattering points of one $S$ lie on a prolate
spheroid with foci at the source and the detector, and

$$
\frac{d\Phi_1}{dt} = \frac{2\mu_s v\, e^{-\mu_t S}}{rS}\, Y\langle p\rangle,
\qquad Y = \operatorname{artanh}\frac rS,
$$

where $\langle p\rangle$ is the mean of $p$ over the spheroid coordinate
$y \in [0, Y]$, taken by a 48-point Gauss rule
({py:func}`~lighthit.single.spheroid_rule`). The rate has an integrable
logarithmic peak at the front $S = r$. The spectrum is one adaptive quadrature
in the excess path $S - r$ up to $36/\mu_t$
({py:func}`~lighthit.single.single_spectrum`), and the time bins integrate the
rate in each bin ({py:func}`~lighthit.single.single_bins`).

Order 0 of an isotropic flash is $e^{-\mu_t r}e^{i\omega r/v}/(4\pi r^2)$
({py:func}`~lighthit.green.ballistic_spectrum`). A directed photon reaches a
point off its ray by scattering only, so its order 0 is zero. A detector on the
ray ($c \ge 1 - 10^{-12}$) is refused.

## Readout to time bins

A real signal has $U(-\omega) = \overline{U(\omega)}$, so
$u(t) = \pi^{-1}\,\mathrm{Re}\int_0^\infty U e^{-i\omega t}d\omega$. The
integral over a bin $[t_j, t_{j+1}]$ is exact,
$\Delta_j\,\mathrm{sinc}(\omega\Delta_j/2\pi)\,e^{-i\omega\bar t_j}$, with
$\bar t_j$ the bin centre. A Gaussian time resolution $\sigma$ multiplies $U$ by
$e^{-\sigma^2\omega^2/2}$, and the integral over $\omega$ is the trapezoid rule
on the grid ({py:func}`~lighthit.readout.frequency_weights`). Together
({py:func}`~lighthit.readout.inverse_bins`)

$$
u_j = \mathrm{Re}\sum_i \frac{w_i}{\pi}\, e^{-\sigma^2\omega_i^2/2}\,
\Delta_j\,\mathrm{sinc}\Big(\frac{\omega_i\Delta_j}{2\pi}\Big)
e^{-i\omega_i\bar t_j}\, U(\omega_i).
$$

The cut at $\omega_{max}$ leaves signed ringing in the bins; it is kept.

A sum over frequencies spaced by $\delta\omega$ repeats in time every
$2\pi/\delta\omega$. A table of 65 equally spaced frequencies up to 1.2 rad/ns repeats every
335 ns; in a window of 805 ns a pulse of $\tau = 40$ ns is counted about 2.4
times (`test_table_grid_repeats_the_waveform_inside_a_long_window`).
{py:func}`~lighthit.readout.readout_bins` interpolates such a table onto a finer
readout grid with the same cut (cubic splines of the real and imaginary parts)
and warns when the window exceeds the period.

The spline carries a pulse that arrives a time $T$ after the origin only while
the step of the table is well below $\pi/T$. With equal steps an exponential of
80 ns loses 10 % of its charge. Late light is smooth, so its spectrum is
concentrated at small $\omega$, and the tables of the routes place their nodes there
({py:func}`~lighthit.readout.table_frequencies`):

$$
\omega_k = \omega_{max}\Big(\frac{k}{N-1}\Big)^2, \qquad N = 65,
$$

each moved to a node of the readout grid. The steps grow from 0.00375 to
0.0375 rad/ns. On this grid exponentials of 20 to 120 ns agree with the full
readout grid to $2\times10^{-5}$ in half the sum of the absolute bin
differences.

`scripts/flash_tables_mc.py` checks the finished tables with a Monte Carlo that
follows single photons of a flash. For an OM of Baikal-GVD at 100 m that looks away from it,
$0.0646 \pm 0.0001$ of order $\ge2$ comes later than 100 ns after the front (457 nm).
The tables give 0.0650. In clearer water, where this share is 0.134, equal steps gave 0.097.
The charge of order $\ge2$ agrees within 1.4 % from 3 to 20 m, where the error of the Monte
Carlo is up to 0.8 %. From 30 to 293 m it agrees within 0.07 % for an OM that faces the
flash and within 0.3 % for one that looks away.

The point solver ({py:func}`~lighthit.readout.time_bins`, called by
{py:meth}`~lighthit.green.GreenResult.readout`) inverts order $\ge 2$ only.
Orders 0 and 1 are integrated in physical time, so their front stays sharp:
for a flash at the time $t_e$, order 0 is a delta of weight $e^{-\mu_t r}/(4\pi r^2)$ at $t_e + r/v$, placed in
its bin or spread by the normal distribution.

```{figure} ../figures/green_function/09-known-pulse.png
:width: 70%

The pulse $e^{-t/\tau}/\tau$ with $\tau = 10$ ns and $\omega_{max} = 1.2$ rad/ns,
read out into 2 ns bins from its spectrum (lines) against the exact bins
(points). Without resolution the sharp start leaves negative bins and an
overshoot; with $\sigma = 2$ ns the bins follow the exact ones.
```

```{figure} ../figures/green_function/11-time-response.png
:width: 70%

The three orders of an isotropic flash at 10, 20 and 40 m in bins of 5 ns with
$\sigma = 2$ ns. Orders 0 and 1 start at the front $r/v$. Order $\ge 2$ (dotted)
trails it and shows small negative bins before the front, the signed ringing of
the inverse transform.
```

## Accuracy of the presets

`scripts/green_settings.py` compares order $\ge 2$ with a converged reference
($L = 160$, $J = 640$, $k_{max} = 20$ /m, panels of 0.015 /m with 12 nodes) in
the synthetic medium at $\omega$ = 0, 0.1 and 0.3 rad/ns and 7 detectors. The
reference is within $4\times10^{-5}$ in the charge of a finer one ($L = 192$,
$J = 768$, $k_{max} = 24$ /m). The table gives the signed
relative difference of the charge ($\omega = 0$) of a directed photon, then
the isotropic flash (largest of 7).

| detector | `quick` | defaults | `refined` |
|---|---:|---:|---:|
| directed, 9.5 m, $18^\circ$ | −0.46 | −0.034 | −0.039 |
| directed, 14.1 m, $45^\circ$ | +0.14 | −7.7e-4 | +2.1e-3 |
| directed, 30.4 m, $171^\circ$ | −5.8 | +0.18 | +0.053 |
| directed, 10 m, $180^\circ$ | +13 | +6.4e-4 | +1.4 |
| isotropic, largest | 1.0e-4 | 1.8e-7 | 5.8e-8 |

{py:meth}`~lighthit.green.SolverSettings.quick` ($L = 24$, $J = 96$,
$k_{max} = 3$ /m) is meant for an isotropic flash.
{py:meth}`~lighthit.green.SolverSettings.refined` ($L = 48$, $J = 208$,
$k_{max} = 8$ /m, 0.025 /m panels of 10 nodes) is less accurate than the
defaults at most of these points. Changing one setting of the defaults at a time shows
what limits them, for a directed photon:

* near the ray, the grid in $k$: at $18^\circ$ the finer grid brings the charge
  from −0.034 to +1.9e-3, and the solver warns above $c = 0.98$;
* far from the source, $J$: at $171^\circ$ and 30.4 m, $k_{max}r = 182$ exceeds
  $J = 160$, and $J = 320$ brings the charge from +0.18 to +1.4e-4;
* straight backward, $L$: at 10 m, $L = 160$ brings the charge from +6.4e-4
  to +3.5e-5.

## Checks against analytic results

* No scattering: the isotropic Green function is the ballistic one to
  $10^{-14}$, a directed photon gives zero off its ray, and the readout spreads the
  order-0 delta over the bins by the normal distribution to $10^{-14}$
  (`test_no_scattering_limit_is_the_ballistic_green_function`).
* The exact tail: with $L = 8$, $J = 18$ the orders agree with a dense
  resolvent in $\mu$ within `rtol` $3\times10^{-10}$
  (`test_exact_tail_against_dense_resolvent`).
* Far field of isotropic scattering: the pole $k = i\kappa$ of the resolvent,
  $1 = (\mu_s/\kappa)\operatorname{artanh}(\kappa/\mu_t)$, gives
  $G \to \kappa^2 e^{-\kappa r}/\big(2\pi r\mu_s^2
  [\mu_t/(\mu_t^2-\kappa^2) - 1/\mu_s]\big)$. The solver agrees within
  `rtol` $5\times10^{-5}$ at 12 and 15 m for $\mu_a = 0.05$ /m,
  $\mu_s = 1$ /m, and $\kappa$ is within 2 % of the diffusion value
  $\sqrt{3\mu_a\mu_t}$ (`test_far_field_is_the_diffusion_mode`).
* The inverse transform at $g = 0$: against an independent sine-transform
  quadrature at 20 m, within `rtol` $2\times10^{-5}$
  (`test_isotropic_real_space_against_infinite_sine_integral`).
* The transform with $\ell > 0$: order 1 of a directed photon ($g = 0.5$, 5 m,
  $30^\circ$ to $180^\circ$) through $h^{(1)}_\ell$ and the spatial weights
  against the coordinate-space integral of
  {py:func}`~lighthit.single.single_spectrum`. The bounds are $2\times10^{-3}$ at
  $30^\circ$ and $3\times10^{-4}$ beyond, and the error at $30^\circ$ falls at
  least fivefold from $k_{max} = 12$ to 20 /m
  (`test_directed_order_one_through_the_k_transform`).
* Order 1: the directed charge against an independent first-flight integral
  within `rtol` $10^{-9}$ (`test_directed_charge_against_independent_first_flight_integral`);
  the 48-point spheroid rule against a 200-point one within $10^{-13}$ for
  $g \le 0.95$ (`test_spheroid_rule_is_converged`).
* Readout: the pulse $e^{-t/\tau}/\tau$ smeared by a Gaussian
  ($\tau = 10$ ns, $\sigma = 2$ ns, 2.5 ns bins, $\omega \le 5$ rad/ns, 4001
  nodes) against the exact exponentially modified Gaussian within `atol`
  $2\times10^{-7}$ (`test_smeared_exponential_pulse_against_its_exact_bins`).
