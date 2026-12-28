# Tables and the glass receiver

Light scattered once or more is computed from tables. A table holds the
response of an OM to a directed source as a function of the distance between
them; every pair of source cell and OM in an event reads it by interpolation and
by rotations. The OM counts a photon at its first entry into the glass sphere
(chapter 2). The code is {py:mod}`lighthit.directional` (the table),
{py:mod}`lighthit.cache` (its grid and the OM acceptance),
{py:mod}`lighthit.receiver_first` (the first entry of one pencil),
{py:mod}`lighthit.receiver_vertex` (the glass as a boundary of the free-space
solution), {py:mod}`lighthit.receiver_bank` (building) and
{py:mod}`lighthit.transport` (the kernel that serves the tables). The notebooks
[Directional tables](../../notebooks/directional_tables.ipynb),
[Glass entry](../../notebooks/glass_entry.ipynb) and
[Transport kernel](../../notebooks/transport_kernel.ipynb) run each step in the
synthetic medium.

## What a table holds

Let a source cell emit with the angular channels $S_{\ell\mu}(\omega)$ (the
real harmonic moments of its emission), and let the OM with axis
$\hat n$ count a photon that arrives along $\hat s$ with probability
$A(\hat s\cdot\hat n)$. Here $\hat s$ is the direction of flight and $\hat n = -\hat o$ points
against the look $\hat o$ of the OM, so light that hits the OM head on has
$\hat s\cdot\hat n = 1$ and $A$ is the acceptance $a$ of chapter 2. The Legendre coefficients of the acceptance are

$$
\alpha_\lambda = 2\pi\int_{-1}^{1} A(x)\,P_\lambda(x)\,dx
$$

({py:func}`~lighthit.cache.acceptance_coefficients`). In the frame whose polar
axis is the line $\hat r$ from the cell to the OM, the scattered light that the
OM counts at the frequency $\omega$ is

$$
R(\mathbf r,\omega) = \sum_{\ell\le L_s}\ \sum_{\lambda\le L_A}\
\sum_{|\mu|\le\min(\ell,\lambda)}
\alpha_\lambda\, t_{\ell\lambda|\mu|}(r,\omega)\,
Y_{\lambda\mu}(\hat n)\, S_{\ell\mu}(\omega),
$$

with $Y_{\lambda\mu}$ the real orthonormal harmonics, $L_s$ the source degree
and $L_A$ the degree of the acceptance. Only the table $t$ depends on the
medium, and it depends on one geometric variable, the distance $r$. The
directions of the source, of the OM axis and of the line between them enter
through exact rotations. The table is made once per medium, wavelength band and
glass radius, for the two scattered orders separately (order 1 and order
$\ge 2$, chapter 4).

Three facts keep it small. The OM index $\lambda$ stops at $L_A$, the
bandwidth of the acceptance ({py:func}`~lighthit.directional.acceptance_bandwidth`:
3 for a cubic). The sum over the azimuthal blocks about $\hat k$ is done before
the table is stored. The coupling vanishes unless $\ell+\lambda+J$ is even.

## How a table is built

The angular system of chapter 4 gives, for every wave number $k$, the rows
$G^{(\nu)}_{\lambda\ell}(k)$ between the OM harmonic $\lambda$ and the source
harmonic $\ell$. {py:meth}`~lighthit.directional.DirectionalCache.build` brings
them back to space:

$$
t_{\ell\lambda\mu}(r,\omega)=\frac1{2\pi^2}\sum_J i^J\,c(\lambda,\ell,J,\mu)
\int_0^\infty k^2 j_J(kr)\,g_{\lambda\ell J}(k)\,dk,\qquad
g_{\lambda\ell J}=\sum_\nu c(\lambda,\ell,J,\nu)\,G^{(\nu)}_{\lambda\ell},
$$

where $j_J$ is the spherical Bessel function and
$c(\lambda,\ell,J,\mu)=(-1)^\mu\langle\lambda\,\mu;\ell\,{-\mu}\,|\,J\,0\rangle$
is a Clebsch-Gordan coupling
({py:class}`~lighthit.directional.CouplingTable`). The index $J$ is the degree
of the plane wave $e^{i\mathbf k\cdot\mathbf r}$ in the frame of $\hat r$. The
Bessel weights depend on $r$ and $k$ only and are computed once; the rows are
computed for each $\omega$. The integral over $k$ runs on the quadrature of
{py:class}`~lighthit.green.SolverSettings`.

At $\lambda=0$ the table is the response of an isotropic OM, which is the
Green function of chapter 4. `test_the_table_at_its_radii_is_the_green_function`
builds a table with $L_A=0$ and compares its sum over $\ell$ with
{py:class}`~lighthit.green.PointGreenSolver` for an isotropic flash and for a
directed photon: they agree within $10^{-11}$ relative. For a medium without
scattering the two scattered orders vanish, and the build returns zeros
(`test_a_medium_without_scattering_gives_a_zero_table`).

## Interpolation in distance

The table holds the grid $r_i$ of {py:class}`~lighthit.cache.CacheGrid`,
geometric because the response falls by orders of magnitude. The values are
read between the nodes
({py:meth}`~lighthit.directional.DirectionalCache.coefficients_at`) by a
not-a-knot cubic spline in $\ln r$ of

$$
t(r)\,e^{-i\omega r/v}\,/\,s(r),\qquad s(r)=\frac{e^{-\mu_a r}}{4\pi r^2},
$$

so that the spreading, the absorption and the phase of the flight time are
divided out and the spline sees a slowly varying function. With $h=\Delta\ln r$
the error of a smooth function falls as $h^4$: in
`test_directional.py` the ratio of the errors, with $h$ halved, lies between 12
and 20 (a bound; the ideal is 16). Radii outside the grid are refused.

```{figure} ../figures/directional_tables/03-table-against-distance.png
:width: 80%

Five channels $|t_{\ell\lambda|\mu|}|/s(r)$ of the order $\ge2$ table at
$\omega=0$, in the synthetic medium, $L_s=16$, 48 radii from 3 to 60 m. The
dots are the nodes. The isotropic channel varies smoothly; the
channel $(3,3,3)$ oscillates at short distance.
```

The notebook measures the error on this table. With 24 radii ($h=0.13$) the
largest error, relative to the largest value of each channel, is 0.11; with 48
radii ($h=0.064$) it is $3.2\times10^{-3}$. The ratio is 33, above the ideal 16:
the channels of high $\ell$ oscillate in $r$ and have not reached the $h^4$ regime.
The routes use 220 radii from 3 to 300 m ($h=\ln 100/219=0.021$,
`KernelConfig.radial_nodes` and `radial_range_m`); the error of that grid is not
measured.

```{figure} ../figures/directional_tables/04-interpolation-error.png
:width: 70%

Relative error of the spline at $h=0.064$ in the notebook case. It peaks at
$3\times10^{-3}$ near 10 m and falls by two orders towards 50 m.
```

## First entry into the glass

A table for a glass sphere counts a photon once, at its first entry, with the
clock $t=t_e+n_g S/c$ of that entry, where $S$ is the total path from the
source. A pencil that hits the sphere stops there.

For order 1 the geometry is integrated once. Let a pencil start at the origin
along $\hat z$, and let the sphere of radius $R$ have its centre in the $xz$
plane at distance $r$ and angle $\theta$ from the pencil. The code takes the
cumulative profile of first entries per unit cross-section of the sphere,
with the moments $d_x^i d_z^j$ of the arrival direction
($(i,j)$ in {py:data}`~lighthit.receiver_first.MOMENT_POWERS`):

$$
F_{ij}(S)=\frac1{\pi R^2}\int_0^S dS'\int d\ell_2
\Big|\frac{\partial\cos\alpha}{\partial\ell_2}\Big|
\int_0^{2\pi}p(d_z)\,d_x^i d_z^j\,d\varphi .
$$

The photon scatters after the path $\ell_1=S'-\ell_2$, flies $\ell_2$ to the
glass on the cone of half-angle $\alpha$ about the line to the centre, and
$p$ is the phase function of chapter 2. The water enters afterwards, as
$\mu_s\int e^{-\mu_t S}\,dF_{ij}(S)$ entries per unit area per photon of the
pencil
({py:func}`~lighthit.receiver_first.first_entry_profile`,
{py:func}`~lighthit.receiver_first_fold.fold_first_entry`). Ten moments suffice
for any cubic acceptance and any orientation of the OM: the powers of $d_y$
follow from $|\hat d|=1$ and the odd ones vanish by reflection.

```{figure} ../figures/glass_entry/01-pencil.png
:width: 55%

A pencil at $r=4.6R$ and $\cos\theta=0.99$. The path range is cut at the front
$s_f$, the entry $s_e$ and the tangent $s_t$ (in glass radii), where the
density of entries is singular or ends.
```

For a pencil that hits the sphere the profile ends at the tangent path
$\sqrt{r^2-R^2}$. Other pencils have a tail to infinity, so the table extent `max_path_m` is
explicit and the user of the profile bounds the rest.

Checks (`tests/test_receiver_first.py`):

* `test_first_entry_direction_moments_match_independent_cap_rays` compares all
  ten attenuated moments with an integral over the scattering site and the
  visible cap, for $\theta=0, 0.7, 2.8$ and $g=0.9$ and $-0.4$, within a
  relative bound $4\times10^{-6}$.
* `test_head_on_isotropic_scattering_is_the_solid_angle_of_the_sphere`: for
  $g=0$ and $\theta=0$ the total is the solid angle of the sphere along the
  pencil,
  $F_1(\infty)=\big[(r-R)-\sqrt{r^2-R^2}+R\arccos(R/r)\big]/(2\pi R^2)$,
  within $10^{-7}$ relative.
* `test_head_on_hg_scattering_is_the_phase_function_over_the_visible_cap`
  gives the same for the HG function, within $10^{-6}$.

```{figure} ../figures/glass_entry/06-fold-in-time.png
:width: 70%

The folded first entry of one pencil in time, as the share of its total
charge, for a flat acceptance and an OM that looks along or against the
pencil. Looking along the pencil collects the early, forward light.
```

## The glass as a boundary of the table

A pencil gives order 1 for one source. A table needs both scattered orders for
every source degree, so the glass enters the free-space solution of chapter 4 as
a boundary ({py:mod}`lighthit.receiver_vertex`). Let $\psi^\dagger$ be the
importance, the light that an OM counts from a photon at a given phase-space
point. Outside the glass it satisfies the free-space adjoint equation.
Setting it to zero inside creates a jump on the sphere, and the derivative of
the jump is a surface source,

$$
V(\mathbf x,\hat s)=-(\hat s\cdot\hat n)\,\psi^\dagger(R^+,\hat s)\,
\delta(|\mathbf x|-R),
$$

where $\hat n$ is the outward normal. On the inward half ($\hat s\cdot\hat n<0$)
$\psi^\dagger$ is the acceptance $A$, which is known. On the outward half it
is the light that leaves the glass and comes back after scatterings, taken at
order 1 and order $\ge2$ ({py:mod}`lighthit.receiver_adjoint`). Propagation to the
distant sources stays the free-space resolvent, so only the vertex needs the
sphere. `test_first_return_of_isotropic_scattering_is_the_attenuated_solid_angle`
(`tests/test_receiver_vertex.py`) checks that the first return of the vertex is
the attenuated solid angle of the glass seen from each point of an outgoing
ray.

A photon that has left the glass comes back after two or more scatterings much more
rarely than after one. In the synthetic water at 450 nm photons followed one by one
(`scripts/glass_return_mc.py`) return after one scattering with the moment
1.126 × 10⁻⁴ 1/m², as the geometry says, and after more with 1.9 × 10⁻⁶ 1/m², 1.7 % of
it. The tables leave this part out: a solve on the glass with 192 pairs of
directions errs by ten times as much (`later_return` of
{py:class}`~lighthit.receiver_vertex.ReceiverVertexConfig`). Tables built with the
solve keep their contract and are read as before.

The glass radius, the numerics of
{py:class}`~lighthit.receiver_vertex.ReceiverVertexConfig` and the scattering degree form the boundary
{py:func}`~lighthit.directional.first_entry_contract`, which belongs to the key
of the table. The radius is the field `radius_m` of
{py:class}`~lighthit.receiver.SphereSurface`, one value for all OMs or one per
OM; `test_surface_roundtrip_and_receiver_subset_keep_physical_radii` checks
that three radii survive saving and selecting OMs.

## Key and file

A table is found by {py:func}`~lighthit.directional.table_key`: the first 20 hex
digits of the SHA-256 of the JSON of everything that changes its numbers. These
are the medium of the band without its provenance label, the solver settings,
the frequencies, the radial range and number of radii, the phase removed before
the spline, $L_A$, the kind of kernel and the glass boundary. The angular
backend, the positions of the OMs and the efficiency do not enter, so one table
serves any detector of the same glass. `test_the_table_key_changes_with_every_input_of_the_numbers`
and `test_the_table_key_ignores_labels_backend_and_om_positions` check both
sides.

The file `directional-<key>.npz` ({py:meth}`~lighthit.directional.DirectionalCache.save`)
holds `radii_m`, `omega_per_ns`, the complex `coefficients` of shape
$(W, R, L_s+1, P, 2)$ ($P$ pairs $(\lambda,|\mu|)$; the last axis is the two
scattered orders) and the metadata as JSON.

## Building a bank

The frequencies of a table are independent. {py:func}`~lighthit.receiver_bank.prepare_receiver_bank`
cuts the frequency axis into blocks of `frequency_block` = 8 consecutive
frequencies, the same for every band. Each block is a file with a signature, the
SHA-256 of its options. A build that stops is started again with the same
arguments and solves the blocks that are missing. The blocks are joined along
the frequency axis, and the manifest with the file and the hash of every band
is written last. A bank without a manifest is incomplete, and a complete bank is
never overwritten.

## The transport kernel

A {py:class}`~lighthit.transport.TransportKernel` holds one spectral medium, one
detector and the tables of its wavelength bands, and several sources on the same
geometry share them. {py:class}`~lighthit.transport.KernelConfig` sets, with the
defaults:

| setting | default |
|---|---|
| `wavelength_nodes` (Gauss-Legendre nodes of the spectrum) | 32 |
| `scattering_degree` $L$ | 96 |
| `source_degree` $L_s$ | 32 (48 in the tables of the shower and muon routes) |
| `radial_range_m`, `radial_nodes` | (3, 300) m, 220 |
| `omega_per_ns` | 321 points from 0 to 1.2 rad/ns |

A flash of $N$ photons with the spectral shape $f$ puts
$N_i=N w_i f(\lambda_i)/\sum_j w_j f(\lambda_j)$ in the node $\lambda_i$ of
weight $w_i$. The kernel finds the table
of each band by its key, reuses an open one, loads the file or builds it if the
policy allows ({py:meth}`~lighthit.transport.TransportKernel.build`). The shower
and muon routes read the order $\ge2$ part of the tables, contracted with the OM
acceptance, from a pack that `build` writes.

The sum over frequencies repeats in time with the period $2\pi/\Delta\omega$.
{py:func}`~lighthit.readout.inverse_bins` turns the spectrum into bin integrals
with an exact integral of $e^{-i\omega t}$ over each bin, and the kernel warns
when the time window is longer than this period. For a flash it returns the
charge and the bins separately for orders 0, 1 and $\ge2$
({py:class}`~lighthit.transport.TransportResponse`); {py:class}`~lighthit.transport.OrderSums`
sums or selects them.

The tables hold for an infinite homogeneous medium. Their limits are the
truncation of the HG function at $L$, the finite quadrature in $k$, the source
degree $L_s$, the acceptance band-limited at $L_A$ and the interpolation in $r$.
