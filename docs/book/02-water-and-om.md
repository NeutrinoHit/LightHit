# Water and the optical module

Every route of LightHit sees the world through two objects: the water, which
absorbs, scatters and delays the light, and the optical module (OM), which
counts what reaches its glass. The water is a set of tables over the
wavelength ({py:class}`~lighthit.model.SpectralMedium`) that yields one
homogeneous, infinite medium per wavelength ({py:class}`~lighthit.medium.Medium`).
The OM is a glass sphere with an effective area, an angular acceptance and a
spectral efficiency ({py:class}`~lighthit.model.DetectorArray`,
{py:class}`~lighthit.receiver.SphereSurface`). A third object, the wavelength
quadrature ({py:class}`~lighthit.model.WavelengthQuadrature`), joins them: it
chooses the wavelengths at which a route computes. The notebook
[Water and optical module](../../notebooks/water_and_om.ipynb) goes through
each object; the water and the OM of its examples are those of Baikal-GVD,
{py:func}`~lighthit.baikal.baikal_model`.

## Absorption and scattering

Let a photon travel in a medium with absorption coefficient $\mu_a$ and
scattering coefficient $\mu_s$, both in 1/m. It runs a free path $r$ before an
interaction with the density

$$
\mu_t\, e^{-\mu_t r}, \qquad \mu_t = \mu_a + \mu_s ,
$$

where $\mu_t$ is the extinction coefficient
({py:attr}`~lighthit.medium.Medium.extinction_per_m`). The absorption length
is $1/\mu_a$ and the scattering length $1/\mu_s$. Absorption has to be
positive ($\mu_a > 0$), because the transport assumes that every path is
attenuated; $\mu_s \ge 0$. {py:class}`~lighthit.medium.Medium` refuses any
other value (`test_medium_refuses_unphysical_values`).

The water of {py:func}`~lighthit.medium.synthetic_medium` has $\mu_a = 0.07$ /m,
$\mu_s = 0.022$ /m, $g = 0.9$ and $n_g = 1.36$ at 450 nm, so
$\mu_t = 0.092$ /m (the doctest of the function). The values illustrate the
code and describe no real water.

## The phase function

The phase function $p(\cos\theta)$ is the probability per steradian that a
scattered photon turns by the angle $\theta$. By default it is the
Henyey-Greenstein law

$$
p(\cos\theta) = \frac{1}{4\pi}\,
\frac{1 - g^2}{\left(1 + g^2 - 2g\cos\theta\right)^{3/2}},
\qquad \int p\, d\Omega = 1, \qquad \langle\cos\theta\rangle = g .
$$

The function is {py:class}`~lighthit.phase_functions.HenyeyGreenstein`. Its
Legendre coefficients are $g^\ell$, and the angular solvers of chapter 4 use
them. The anisotropy $g$ ($-1 < g < 1$) is an input of the model.

Natural water holds two kinds of scatterers. The molecules follow the Rayleigh
law, which is almost isotropic. Suspended particles throw most of the light
forward, and the function of Fournier and Forand describes them by their
refractive index relative to the water and the slope of their size
distribution. The argument `phase_function` of the medium takes either law, a
table of measured values, or a mixture:

```python
molecules = lh.Rayleigh()
particles = lh.FournierForand(particle_index=1.10, size_slope=3.58)
mix = lh.Mixture([molecules, particles], shares=[0.1, 0.9])
medium = lh.Medium(absorption_per_m=0.02, scattering_per_m=0.022,
                   phase_function=mix, group_index=1.37)
```

A mixture is $p = \sum_c s_c\, p_c$, where $s_c$ is the share of the
component in $\mu_s$. The shares may depend on the wavelength, and this is how
the phase function follows $\lambda$. The laser and the point solver take such
a mixture band by band; the order-1 tables of the glass and the muon need
shares that are numbers.

Equal mean cosines do not mean equal light. The Fournier-Forand function above
and the Henyey-Greenstein law with the same $\langle\cos\theta\rangle = 0.93$
differ by a factor of 1.7 in the light that a beam sends to a point at 20 m
and 150 degrees, and one tenth of molecular scattering raises that light five
times (`scripts/phase_function_light.py`). The particles scatter a quarter of
the light by less than one degree. For a narrow beam the series of chapter 4
then needs `scattering_degree=384` or more, and a series that is cut too early
gives a warning. A track averages over directions: there the default 96 terms
give the charge of the orders $\ge 2$ to 1.1 %, against 0.26 % for the
Henyey-Greenstein law with $g = 0.9$.

Let the medium be homogeneous and infinite. It has no surface and no layers,
and polarisation is not followed. These are the limits of validity of every
formula in the book.

## Refractive index and group velocity

The phase index $n(\lambda)$ fixes the Cherenkov angle,
$\cos\theta_c = 1/(\beta n)$, the threshold $\beta n > 1$ and the yield of a
step (chapter 3). The group index

$$
n_g = n - \lambda\,\frac{dn}{d\lambda}
$$

fixes the speed of a light pulse,

$$
v_g = \frac{c}{n_g}, \qquad c = 0.299792458\ \text{m/ns}
$$

({py:attr}`~lighthit.medium.Medium.speed_m_per_ns`). Every route times the
light at $v_g$. `test_extinction_and_group_velocity` checks
$v_g\, n_g = c$ to a relative $10^{-15}$. The relation between $n$ and $n_g$
is a property of a water model. The notebook checks it on the model it loads
with the five-point centred difference
$dn/d\lambda \approx (n_{i-2} - 8n_{i-1} + 8n_{i+1} - n_{i+2})/(12h)$ on the
table step $h$; `test_group_index_of_the_baikal_model_is_n_minus_lambda_dn_dlambda`
runs the same check, with the bound $5\times10^{-7}$ on the inner
wavelengths.

A band yields light only above the threshold.
{py:func}`~lighthit.spectral_bands.band_field` gives the light of a step in
the band $(\lambda_b, n_b)$ as $c_0/\lambda_b^2 + c_2/(\lambda_b^2 n_b^2)$
for $\beta n_b > 1$ and none otherwise. For $\beta = 0.8$ the band closes at
$n_b = 1.25$ and opens at 1.2501 (`test_band_light_closes_at_the_threshold_beta_n_equal_one`).

## The water as a function of wavelength

{py:class}`~lighthit.model.SpectralMedium` stores $\mu_a$, $\mu_s$, $n$ and
$n_g$ on increasing wavelengths $\lambda_j$ and interpolates each linearly,

$$
y(\lambda) = y_j + \frac{\lambda - \lambda_j}{\lambda_{j+1} - \lambda_j}
(y_{j+1} - y_j), \qquad \lambda_j \le \lambda \le \lambda_{j+1} .
$$

({py:meth}`~lighthit.model.SpectralMedium.sample`). A wavelength outside the
tables raises a `ValueError`.
{py:meth}`~lighthit.model.SpectralMedium.band` returns the
{py:class}`~lighthit.medium.Medium` of one wavelength. Tables that are linear
in $\lambda$ are reproduced exactly between their nodes
(`test_spectral_medium_interpolates_linearly_and_returns_bands`).

The water of Lake Baikal, {py:func}`~lighthit.baikal.baikal_model`, has 26 nodes from
350 to 600 nm in steps of 10 nm and $g = 0.9$. Six of them:

| $\lambda$, nm | $\mu_a$, 1/m | $\mu_s$, 1/m | $n$ | $n_g$ |
|---:|---:|---:|---:|---:|
| 350 | 0.314 | 0.038 | 1.3512 | 1.4035 |
| 400 | 0.141 | 0.033 | 1.3453 | 1.3826 |
| 450 | 0.076 | 0.019 | 1.3413 | 1.3713 |
| 490 | 0.042 | 0.014 | 1.3389 | 1.3655 |
| 550 | 0.067 | 0.014 | 1.3361 | 1.3578 |
| 600 | 0.176 | 0.016 | 1.3345 | 1.3513 |

The water is most transparent at 490 nm, where the absorption length is 24 m and the
scattering length 71 m. Because the interpolation is piecewise linear, this minimum of
$\mu_a(\lambda)$ is a kink. The quadrature below has to resolve it.

## The wavelength quadrature

A route integrates over the wavelength,

$$
\int_{\lambda_1}^{\lambda_2} F(\lambda)\, d\lambda \approx \sum_i w_i F(\lambda_i),
$$

with the Gauss-Legendre nodes $x_i$ and weights $w_i^{GL}$ of $[-1, 1]$
mapped onto the interval,

$$
\lambda_i = \lambda_1 + h\,(x_i + 1), \qquad w_i = h\, w_i^{GL}, \qquad
h = \frac{\lambda_2 - \lambda_1}{2}.
$$

{py:meth}`~lighthit.model.WavelengthQuadrature.gauss_legendre` builds the
rule. With $N$ nodes it integrates polynomials of degree $2N - 1$ exactly;
`test_gauss_legendre_is_exact_for_degree_2n_minus_1` checks $N = 1$, 3 and 9
on 300–600 nm to a relative $10^{-13}$, and the weights sum to the length of
the interval. The number of nodes has no default in this function. The
kernel setting `KernelConfig.wavelength_nodes` = 32 sets it for the routes, on
the wavelength range of the medium or on `KernelConfig.wavelength_range_nm`
when that is given.

The scattered orders (chapters 7 and 8) integrate
$e^{-\mu_t(\lambda) r}$ over the detected spectrum. A narrow window of low
absorption can fall between the nodes of a coarse rule. The test
`test_default_quadrature_keeps_attenuated_spectrum_within_one_percent` builds
a synthetic water with its absorption minimum $0.043$ /m at 500 nm between
values of 0.045 /m at 490 nm and 0.055 /m at 530 nm, and an efficiency that falls
from 0.32 at 420 nm to 0.22 at 500 nm. The attenuated, efficiency-weighted
light of 32 nodes agrees with a trapezoid sum over 200 001 wavelengths within
$10^{-2}$ at $r = 0$, 20, 50 and 100 m. With nine nodes the light at
100 m falls below 0.85 of that sum (`test_nine_nodes_miss_the_transparency_window`).
This is a bound of the test. The loss grows with $r$, because the long paths
weigh the window most.

## The optical module

An OM $k$ sits at $\mathbf{r}_k$ and looks along the unit vector $\hat o_k$.
Light that arrives from the direction $\hat s$ (from the OM towards where the
light comes from) has the head-on cosine $\cos\eta = \hat o_k \cdot \hat s$:
$+1$ when it hits the OM head on. A photon of wavelength $\lambda$ counts with
the weight

$$
A_k\; a(\cos\eta)\; \varepsilon(\lambda),
$$

where $A_k$ is the effective area (m²), $a$ the angular acceptance and
$\varepsilon$ the spectral efficiency, the quantum efficiency times the
transmission of gel and glass. {py:class}`~lighthit.model.DetectorArray` holds
the positions, the orientations, the areas and the two response functions, and
evaluates them
({py:meth}`~lighthit.model.DetectorArray.head_on_cosine`,
{py:meth}`~lighthit.model.DetectorArray.angular_weight`,
{py:meth}`~lighthit.model.DetectorArray.spectral_weight`).
On construction it calls $a$ at 17 cosines in $[-1, 1]$ and $\varepsilon$ at
350, 450 and 550 nm, and refuses a response that returns a negative or
non-finite value. An attribute `wavelength_knots_nm` on $\varepsilon$ gives
the breakpoints of its table to the spectral integrals; chapter 6 cuts its
wavelength integral there.

The OM of Baikal-GVD ({py:class}`~lighthit.bgvd.OMResponse`) has, with $x = \cos\eta$,

$$
a(x) = 0.3082 + 0.54192\,x + 0.19831\,x^2 - 0.04912\,x^3, \qquad
\varepsilon(\lambda) = E(\lambda)\,T(\lambda) .
$$

The acceptance is 0.999 head on, 0.308 transverse and 0.014 from the rear. $E$ is the
efficiency of the photocathode, linear between its nodes, and $T$ the transmission of
gel and glass, whose logarithm is linear between its nodes. The glass closes the
ultraviolet: $\varepsilon$ is 0.0005 at 350 nm, 0.203 at 400 nm and 0.266 at its peak near
419 nm; at 500 nm it is 0.198 and at 600 nm 0.045
(`test_the_om_of_baikal_gvd_has_the_response_of_the_book`). The glass sphere has
the radius $R = 0.216$ m and the effective area is $A = \pi R^2 = 0.1466$ m².

The routes of the model need the response as a series in Legendre
polynomials of $\cos\eta$. The kernel expands $a$ on a probe of degree
$\max(2L, 64)$ for the scattering degree $L$ and refuses an acceptance that
needs a degree above $L$
({py:class}`~lighthit.transport.TransportKernel`, chapter 4).

## The glass sphere

The response above gives the weight of a photon. The place where the photon
is counted is the first entry into the glass sphere, of radius $R$ (one for
all OMs, or one per OM). {py:class}`~lighthit.receiver.SphereSurface` finds
it. Let the ray start at $\mathbf{o}$ relative to the OM centre with unit
direction $\hat u$. With $p = -\mathbf{o}\cdot\hat u$ and
$q = |\mathbf{o}|^2 - R^2$ the ray meets the sphere where
$t^2 - 2pt + q = 0$.

1. An origin inside or on the sphere ($q \le 0$) is at the receiver: $t = 0$.
2. A ray from outside enters when $p^2 \ge q$ and $p > 0$, at the nearer root

   $$
   t_- = \frac{q}{p + \sqrt{p^2 - q}},
   $$

   written so that no cancellation occurs when $p^2 \gg q$.
3. Any other ray misses: $t = \infty$.

{py:meth}`~lighthit.receiver.SphereSurface.entry_distance` evaluates this for
arrays of rays. `test_entry_distance_of_rays_at_every_impact_parameter` sends
rays along $z$ from 3 m at 31 impact parameters $b$ between 0 and 0.3 m
against $R = 0.216$ m: those with $b \le R$ enter at $d - \sqrt{R^2 - b^2}$
to a relative $10^{-14}$ and the others return $\infty$. The tables of
chapter 5 and the direct light of chapter 6 use the first entry.

The radius $R$ is geometry. The effective area, the acceptance and the
efficiency are response. The OM of Baikal-GVD takes $A = \pi R^2$; the two inputs
are independent, and a change of $R$ leaves $a$ and $\varepsilon$ as they are.
