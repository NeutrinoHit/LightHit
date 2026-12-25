# Orders 2 and higher: diffuse light

Light scattered twice or more has lost the direction and the sharp timing of
its source. It is smooth in space and in angle, and it is computed with the
directional kernel of chapter 5, which gives the response of an OM to a point
emitter of a given direction and frequency. A 100 GeV shower has some
$10^5$ radiating steps, so applying the kernel step by step costs steps times
OMs. Three pieces cut that cost. The *axial source* sums the steps into a few
hundred points of the shower axis, each with the angular distribution of its
light as harmonic coefficients. The *band fold* lets this source be built in
three wavelength bands in place of all 32. The *slice basis* is the form of the
axial source that the shower route uses. The modules are
{py:mod}`lighthit.axial_source`, {py:mod}`lighthit.axial_slices`,
{py:mod}`lighthit.band_fold` and {py:mod}`lighthit.shower_basis`; the notebooks
[Axial source and band fold](../../notebooks/axial_source.ipynb),
[Axial-slice basis](../../notebooks/shower_basis.ipynb) and
[Order 2 and higher of a shower](../../notebooks/shower_ge2.ipynb) run each
step on a Geant4 electron in synthetic water.

## Channels of a source element

The transport is linear in the source. Let an element $i$ emit $Q_i$ photons
uniformly along its chord $\mathbf x_i(s) = \mathbf x_i + s\,h_i\hat u_i$,
$s \in [0, 1]$, at the time $t_i(s)$, on the cone
$\hat k\cdot\hat u_i = \mu_i = 1/(\beta_i n)$. The angular distribution of the
cone is expanded in real orthonormal spherical harmonics $Y_{\ell m}$
({py:func}`~lighthit.axial_source.cone_harmonics`):

$$
\frac{\delta(\hat k\cdot\hat u - \mu)}{2\pi}
= \sum_{\ell m} P_\ell(\mu)\, Y_{\ell m}(\hat u)\, Y_{\ell m}(\hat k).
$$

The coefficient $P_\ell(\mu_i)\,Y_{\ell m}(\hat u_i)$ is the *channel*
$(\ell, m)$ of the element. The code keeps $\ell \le L$ and $|m| \le M$, in all
$C = \sum_{\ell=0}^{L}(2\min(\ell, M) + 1)$ channels
({py:func}`~lighthit.axial_source.channel_index`;
`test_channel_index_counts_the_kept_orders`). The harmonics are taken in the
frame of the event axis. $M = 0$ is exactly the average of the light over the
azimuth about the axis (`test_keeping_m_zero_is_the_azimuthal_average`,
agreement within $10^{-10}$ relative); a larger $M$ keeps more of the
azimuthal structure.

## The axis frame and the cells

A shower is a needle. {py:class}`~lighthit.axial_source.AxisFrame` takes the
photon-weighted centre $\bar{\mathbf x}$ and the principal axis $\hat a$ of
the covariance of the emission points, pointed along the light, and completes
it with $\hat e_1, \hat e_2$. A point has the coordinates $z$ along the axis
and $(\rho_1, \rho_2)$ across it.

```{figure} ../figures/axial_source/01-light-around-axis.png
:width: 75%

Light of a Geant4 electron of 100 GeV in the axis frame, summed in bins of $z$
and of the distance $\rho$ from the axis. Most of the light lies within a few
tenths of a metre of the axis and spreads over several metres along it.
```

Every chord is integrated by a Gauss-Legendre rule in $s$
({py:func}`~lighthit.axial_source.chord_quadrature`), exact for polynomials of
degree $2q - 1$ for $q$ points; each point keeps its own emission time. The
points are spread over the nodes $\mathbf X_j$ of a lattice with weights
$W_j$ ({py:func}`~lighthit.axial_source.deposit_on_lattice`). The linear
(cloud-in-cell) deposit keeps the light and its first moment
(`test_the_linear_deposit_keeps_the_count_and_the_first_moment`), so the error
for a smooth kernel is of second order in the cell. The nearest deposit keeps
the light only
(`test_the_nearest_deposit_keeps_the_count_but_not_the_moment`). The channel
of a cell, with $t_{ref}$ the earliest start time, is

$$
A_{j,\ell m}(\omega) = \sum_i Q_i \sum_q w_q\, W_j(\mathbf x_i(s_q))\,
P_\ell(\mu_i)\, Y_{\ell m}(\hat u'_i)\, e^{i\omega (t_i(s_q) - t_{ref})},
$$

with $\hat u'_i$ the direction in the axis frame
({py:func}`~lighthit.axial_source.cell_channels`). The response of an OM is
$N(\omega) = e^{i\omega t_{ref}} \sum_j \sum_{\ell m} A_{j,\ell m}(\omega)\,
K_{\ell m}(\mathbf X_j, \omega)$, with $K$ the directional kernel.
{py:class}`~lighthit.axial_source.AxialSource` holds the result;
`test_a_point_source_has_its_cone_harmonics_in_closed_form` and
`test_a_line_source_on_the_axis_has_the_closed_form_of_its_phase` compare it
with closed forms for a point and for a line along the axis.

The cut at $L$ and the cell size limit the accuracy. The lattice version is
built by {py:func}`~lighthit.axial_fast.compile_axial_source_fast`;
its plain numpy reference is {py:meth}`~lighthit.axial_source.AxialSource.of`.

## The slice basis

The lattice needs cells small in all three directions. The shower route uses
instead a basis that exploits the needle shape
({py:func}`~lighthit.axial_slices.compile_axial_slices`).

**Slices along the axis.** Slices $z_r = z_0 + r h$ lie $h$ apart. A chord
point at $z = z_0 + (b + \xi)h$ with $0 \le \xi < 1$ gives its light to the
slices $b + r$ with the Lagrange weights
$w_r(\xi) = \prod_{r' \ne r}(\xi - r')/(r - r')$ of the nodes
$r \in \{0, 1\}$ (linear) or $\{-1, 0, 1, 2\}$ (cubic). The response
$\sum_r w_r K(z_{b+r})$ is the Lagrange interpolant of the kernel, with the
error at most $|K''|h^2/8$ (linear) or $3|K''''|h^4/128$ (cubic). The tests
`test_halving_the_spacing_divides_the_error_by_4_and_16` and
`test_the_error_is_within_its_bound` check both orders on $\sin z$ at
$h = 0.2$: the error lies between half the bound and the bound.

**Five points across the axis.** A slice has the moments
$M_0, M_x, M_y, M_{xx}, M_{yy}$ of its light across the axis. A wide slice
puts its channels on five points: the centre and four arms at $\pm s$ along
$x$ and $y$, with the weights

$$
a_0 = M_0 - \frac{M_{xx} + M_{yy}}{s^2}, \qquad
a_{\pm x} = \frac12\left(\frac{M_{xx}}{s^2} \pm \frac{M_x}{s}\right),
$$

and the same in $y$. The five points keep $M_0$, the first moments and the
diagonal second moments, for every channel and frequency. A slice whose light
lies within $\rho_{thin}$ (rms) of the axis keeps one point at its centroid.
The test `test_a_thin_slice_keeps_the_light_and_centroid_of_field_0` checks the
light and the centroid of such a slice to $10^{-12}$.

```{figure} ../figures/shower_basis/03-stencil-slice.png
:width: 65%

One wide slice of a 100 GeV electron, with the chord midpoints across the axis
and the five points with their share $a_p/M_0$ of the light. The centre point
holds 0.876 of the light; the arms hold 0.021 to 0.037 each.
```

**Time lattice.** The phase $e^{i\omega t}$ is interpolated from ticks
$\Delta t$ apart. The linear weights give a phase error at most
$(\omega\Delta t)^2/8$ and the cubic weights $3(\omega\Delta t)^4/128$
(`test_the_time_weights_interpolate_the_phase_within_their_bounds`, at
$\omega = 1.2$ rad/ns and $\Delta t = 0.1$ ns). The nearest tick has the mean
phase error $(\omega\Delta t)^2/24$, confirmed within 0.1 % by
`test_the_nearest_tick_has_mean_phase_error_omega_dt_squared_over_24`.

The coefficients of every slice, tick and moment are one sum over the chord
points ({py:mod}`lighthit.slice_channels`):

$$
A_{r,\ell m}^{(j)}(\omega) = \sum_i Q_i \sum_q w_q\, P_\ell(\mu_i)\,
Y_{\ell m}(\hat u'_i)\, w_r(z_i(s_q))\, f_j(\mathbf x_i(s_q))\,
e^{i\omega (t_i(s_q) - t_{ref})},
$$

with $f_j = 1, x, y, x^2, y^2$. The stencil then turns the five moments into
the channels of the five points. `test_the_deposit_is_the_numpy_sum_over_points_and_links`
compares the compiled deposit with the numpy sum. {py:mod}`lighthit.basis_response`
contracts the points with the directional kernel, for all wavelength nodes at
once: the geometry of a pair and the rotation into the frame of its vector
$\hat r$ are computed once per pair, and only the radial spline, the
attenuation and the flight phase depend on the wavelength.

The settings are the fields of {py:class}`~lighthit.shower_basis.ShowerBasis`:

| field | symbol | default |
|---|---|---|
| `cell_m` | slice spacing $h$ | 0.25 m |
| `axial_order` | Lagrange order | 3 |
| `transverse` | `"stencil"` or `"collapse"` (every point on the axis) | `"stencil"` |
| `stencil_m` | arm $s$ | 0.2 m |
| `stencil_threshold_m` | $\rho_{thin}$ | 0.03 m |
| `time_step_ns` | tick $\Delta t$ | 0.02 ns |

Every weight sums to one, so $\sqrt{4\pi}\sum_p A_{p,00}(0) = \sum_i Q_i$.

## The band fold

A Cherenkov source has its own threshold, cone and yield in each wavelength
band, so the axial source would be compiled once per node of the kernel. The
phase index changes little over the spectrum, so the angular coefficients of
all nodes lie close to the span of their values at a few node bands. An element
of velocity $\beta$ in band $\lambda$ has the channels
$a_\lambda c_{\lambda,\ell} = C_0\, F_\ell(\lambda;\beta)\, G_\ell$ with

$$
F_\ell(\lambda;\beta) = \frac{a_\lambda}{\lambda^2}
\Bigl(1 - \frac{1}{\beta^2 n_\lambda^2}\Bigr) P_\ell\bigl(\mu_\lambda(\beta)\bigr),
\qquad a_\lambda = w_\lambda\eta_\lambda,
$$

where $w_\lambda$ is the quadrature weight, $\eta_\lambda$ the spectral
efficiency of the OM, $C_0$ the Frank-Tamm coefficient and $G_\ell$ holds
everything that does not depend on the wavelength
({py:func}`~lighthit.band_fold.cherenkov_columns`;
`test_the_columns_are_the_frank_tamm_yield_times_the_cone_legendre`).

For a set $J$ of node bands, {py:func}`~lighthit.band_fold.band_interpolation`
finds by least squares, over a grid of $\beta$ from 1 to the threshold of the
largest index, the matrix $T_\ell = F_\ell F_\ell[J]^+$, so that

$$
F_\ell(\lambda;\beta) \approx \sum_{j\in J} T_\ell[\lambda, j]\, F_\ell(j;\beta),
\qquad
\rho_\ell(\beta) = \frac{\|F_\ell - T_\ell F_\ell[J]\|_\lambda}{\|F_0\|_\lambda}.
$$

{py:func}`~lighthit.band_fold.choose_bands` takes the $J$ that minimises
$\max_{\ell,\ \beta>\beta_{design}}\rho_\ell(\beta)$, with
$\beta_{design} = 0.8$ in the notebook; for 3 bands of 32 nodes it searches all
4960 subsets. {py:func}`~lighthit.band_fold.fold_bundle` then folds the kernels,

$$
\tilde K_{j,\ell}(r) = \sum_\lambda T_\ell[\lambda, j]\, K_{\lambda,\ell}(r),
$$

and fits them again as cubics in $\log r$. The source is compiled in the $|J|$
bands only, and the response is $\sum_j \tilde K_{j,\ell}\, a_j c_{j,\ell}$.

The fold is exact at the node bands, where $T_\ell[j, j'] = \delta_{jj'}$
(`test_the_node_bands_are_interpolated_by_themselves`), and for a phase index
that does not depend on the wavelength, where one band suffices
(`test_without_dispersion_one_band_folds_all_of_them_exactly`: residual below
$10^{-12}$). A constant kernel folds to the sum of its interpolation, and a
cubic kernel folds exactly after the refit
(`test_a_constant_kernel_folds_to_the_sum_of_its_interpolation`,
`test_a_cubic_kernel_without_relative_factor_folds_exactly`).

```{figure} ../figures/axial_source/07-fold-residual.png
:width: 70%

The residual $\max_\ell \rho_\ell(\beta)$ of a fold onto three bands of the
water of Lake Baikal, against $\beta$. It is about $10^{-4}$ at the design value
$\beta = 0.8$, falls below $10^{-5}$ toward $\beta = 1$ and rises steeply near
the Cherenkov threshold, where the yield of every band vanishes.
```

The chosen bands depend on the grid of $\beta$
(`band_fold.BETA_GRID_POINTS` = 800). `scripts/band_fold_grid.py` fits three
bands of the 32 nodes on 350-600 nm in the water of Lake Baikal at $L = 32$ for
three grid sizes:

| grid points | bands | worst residual, $\beta > 0.8$ |
|---:|---|---:|
| 400 | 10, 15, 20 | $3.49\times10^{-4}$ |
| 800 | 10, 16, 21 | $1.87\times10^{-4}$ |
| 1600 | 9, 13, 21 | $1.39\times10^{-4}$ |

The three grids pick three sets of bands, with worst residuals within a factor
3 of each other.

## Order 2 and higher of a shower

{py:mod}`lighthit.shower.ge2` joins the pieces. The steps up to
`prompt_delay_ns` = 20 ns behind the light front keep the clock of the shower;
later steps form groups of 20 ns, each on its own shifted clock. The slice basis
is compiled in each node band with its own cone, threshold and yield, and
applied with the folded kernels. A predictor sums the zero-frequency channels
in cubes of `predictor_cell_m` = 2 m and gives the charge of every OM from one
point per cube; the exact basis charge is computed only for the OMs that twice
the predicted charge could bring to the threshold. The time profiles come from
the spectrum $N_d(\omega)$ read into bins after the readout origin of each OM.

```{figure} ../figures/shower_ge2/05-time-profiles.png
:width: 80%

Order 2 and higher of a 10 GeV electron at three OMs, 45 degrees from the
axis, at 20, 35 and 50 m. Lines: the basis in the three node bands with folded
kernels. Dots: every one of the eight bands compiled and applied with its own
kernel. Both computations share the coarse tables of the notebook, so the
comparison shows the fold alone.
```

`scripts/shower_ge2_settings.py` varies `stencil_threshold_m`
($\rho_{thin}$ = 0, 0.03 and 0.1 m) and `predictor_cell_m` (0.5 to 4 m) on a
Geant4 electron of 10 GeV in synthetic water with the coarse tables of the
notebook ($L = 6$), and prints the change of the order 2 and higher response of
twelve OMs at 10-50 m. The shower route that calls this code is chapter 9;
the muon route, which uses the same basis for slow pieces, is chapter 10.
