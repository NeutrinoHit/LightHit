# Order 0: direct light

Direct light is the Cherenkov light that reaches the glass of an optical module
(OM) without being scattered. It is the sharpest part of a response, in charge
and in time, and every route of LightHit (shower, muon, event) computes it in
the same way: for each charged step and each OM in reach of its cone, the
light that crosses the sphere of the OM is integrated directly from the
geometry of the cone and the sphere. No table of the light field is involved.
The code is {py:mod}`lighthit.direct_ring`; the notebook
[Direct light](../../notebooks/direct_ring.ipynb) runs every step below on one
step and one OM, then on a Geant4 electron of 10 GeV at a cluster of Baikal-GVD.

## A step as a point emitter

A charged step of velocity $\beta$ emits, per nanometre of wavelength,

$$
S(\lambda) = \frac{c_0 + c_2/n^2(\lambda)}{\lambda^2}
$$

photons on the cone

$$
\cos\theta(\lambda) = \frac{1}{\beta\, n(\lambda)}
$$

about its direction $\hat d$. The light coefficients $c_0$ and $c_2$ come from
the source (chapter 3); $n$ is the phase index of the water. Since $n$ falls
with $\lambda$, so does $\theta$: the light of one step fills a band of cone
angles. In the simple water of the first part of the notebook, at $\beta = 1$, the band runs
from $42.21^\circ$ to $41.25^\circ$, a width of $0.96^\circ$.

Let the step have length $L$. It is cut into $N_p = \lceil L/\ell \rceil$
pieces, $\ell$ = `RingConfig.piece_m` = 0.02 m, and each piece emits
$c_{0,2}/N_p$ from its middle point at the middle of its time. A piece is a
point when it is much shorter than the window $R/\sin\theta$ in which its cone
crosses an OM sphere of radius $R$; for the OM of the notebook this window is
about 0.33 m. The test `test_cutting_a_step_into_pieces_keeps_the_charge`
cuts a step of 7 cm into pieces of 1.75 cm and compares the charge with pieces
of 1 mm: they agree within $5\times10^{-4}$.

## The cap of an OM

Let the centre of the OM be at distance $r$ from the emission point, at angle
$\alpha$ from $\hat d$. The rays that enter the sphere fill a cap about this
central ray, of angular radius and solid angle

$$
\rho = \arcsin\frac{R}{r}, \qquad
\Omega = 2\pi\left(1 - \sqrt{1 - R^2/r^2}\right).
$$

A photon that crosses the disk $\pi R^2$ is detected with probability
$A\, a(c)\, \varepsilon(\lambda)/(\pi R^2)$: $A$ is the effective area of the
OM, $a(c)$ its angular acceptance at the cosine $c$ of the central ray to the
OM axis, $\varepsilon(\lambda)$ its spectral efficiency. The cone of
wavelength $\lambda$ crosses the cap when $|\theta(\lambda) - \alpha| < \rho$,
that is on the wavelength interval

$$
\big[\lambda(\theta = \alpha + \rho),\ \lambda(\theta = \alpha - \rho)\big].
$$

```{figure} ../figures/direct_ring/01-ring-on-cap.png
:width: 70%

The cap of an OM at 10 m ($\rho = 1.24^\circ$) and the cones of seven
wavelengths that cross it. Each cone leaves a chord on the cap; the chord is
longest for the wavelength whose cone passes through the central ray.
```

## The charge of one step at one OM

For a sharp cone, the photons of one wavelength per steradian are
$S\,\delta(\cos\psi - \cos\theta)/2\pi$, with $\psi$ the angle to $\hat d$.
Their mean over the cap, taken flat with area $\pi\rho^2$, is the length of the
chord $2\sqrt{\rho^2 - (\theta - \alpha)^2}$ divided by
$2\pi\sin\theta\,\pi\rho^2$. Multiplied by $\Omega$, by the detection
probability and by the attenuation, it gives the charge

$$
Q = \frac{A\, a}{\pi R^2}\, \frac{\Omega}{\pi^2\rho^2}
    \int d\lambda\; S\, \varepsilon\, g(\mu_t R)\, e^{-\mu_t r}\,
    \frac{\sqrt{\rho^2 - (\theta(\lambda) - \alpha)^2}}{\sin\theta(\lambda)} ,
$$

with $\mu_t$ the attenuation coefficient (absorption plus scattering). The
factor $e^{-\mu_t r}$ carries the light to the plane through the centre of the
OM, and

$$
g(x) = \frac{2}{x^2}\big((x - 1)e^x + 1\big)
$$

({py:func}`~lighthit.direct_ring.entry_factor`) moves it back to the first
entry into the glass: it is the mean of $e^{\mu_t s}$ over the entry depth $s$,
whose density on $[0, R]$ is $2s/R^2$. The wavelength integral is written
directly in $\lambda$, so $dn/d\lambda$ never appears. The code cuts it at the
knots of the medium and efficiency tables and maps the two end pieces with
$\lambda = \lambda_a + (\lambda_b - \lambda_a)(1 - \cos\pi s)/2$, which makes
the square-root ends smooth for Gauss-Legendre quadrature in $s$. The test
`test_sharp_ring_against_numpy` compares the result with an adaptive integral
over $\lambda$ written in plain numpy: they agree within $10^{-3}$.

Far from the step the cap is much narrower than the band of cone angles. The
chord integral then tends to $\pi\rho^2/(2|d\theta/d\lambda|)$ and the charge
to that of the central ray,

$$
Q_\infty = \frac{dN}{d\Omega}(\alpha)\;
           \frac{A\, a\, \varepsilon\, g\, e^{-\mu_t r}}{r^2}, \qquad
\frac{dN}{d\Omega} = \frac{S(\lambda^*)}{2\pi\,|d\cos\theta/d\lambda|},
\quad \theta(\lambda^*) = \alpha .
$$

`test_far_step_is_the_central_ray` checks this limit at 400 m against the
closed form for an index linear in $\lambda$, within $10^{-3}$
({py:func}`~lighthit.direct_ring.central_ray_charge` gives $Q_\infty$ for
any step and OM).

```{figure} ../figures/direct_ring/03-charge-against-distance.png
:width: 80%

Charge over its far limit against distance, for an OM on the cone. From
100 m on, the ring and the central ray differ by less than 1 %. Below 20 m the cap is wider than the band and
takes in all of it, so $Q$ falls as $1/r$ while $Q_\infty$ falls as $1/r^2$;
the ratio drops. In between, where cap and band have similar widths, it
passes through a maximum of about 1.05.
```

The formula takes the cap flat, the acceptance at the central ray and the
attenuation as $e^{-\mu_t r} g$. All three need $\rho$ small.
`scripts/direct_ring_near_field.py` compares one sharp step with the exact
first entry into the glass, ray by ray over the sphere, for OMs scanned across
the band in synthetic water with the acceptance $(1 + c)^2/4$. The table gives
the worst of three orientations of the OM; L1 is the difference OM by OM,
weighted with the charge:

| $r/R$ | $r$ | ring: summed charge | ring: L1 | rays: L1 |
|---:|---:|---:|---:|---:|
| 1.01 | 0.218 m | −42 % | 42 % | 0.003 % |
| 1.5 | 0.324 m | −33 % | 36 % | 0.012 % |
| 2 | 0.43 m | −15 % | 18 % | 0.002 % |
| 5 | 1.08 m | −2.2 % | 5.2 % | 0.002 % |
| 10 | 2.16 m | −0.56 % | 2.4 % | 0.002 % |
| 20 | 4.3 m | −0.15 % | 1.2 % | 0.002 % |
| 30 | 6.5 m | −0.07 % | 0.78 % | 0.001 % |
| 100 | 21.6 m | −0.008 % | 0.17 % | 0.001 % |

## Close to an OM

Close to the sphere the rays of one cone enter it at very different angles, and
some pass beside it. Pairs with $r < 30\,R$, or 6.5 m, are therefore taken ray
by ray ({py:mod}`lighthit._near_ring_numba`, `RingConfig.near_radii`). From an
emission point at the distance $r$ the ray at the angle $\gamma$ to the
direction of the centre enters the glass after the path

$$
\ell(\gamma) = r\cos\gamma - \sqrt{R^2 - r^2\sin^2\gamma},
\qquad r\sin\gamma \le R .
$$

A cone of angle $\theta$ about the step, seen at the angle $\alpha$ from the
centre of the OM, meets the sphere on the arc $|\varphi| < \varphi_{max}$ with

$$
\cos\gamma = \cos\alpha\cos\theta + \sin\alpha\sin\theta\cos\varphi,
\qquad
\cos\varphi_{max} = \frac{\sqrt{1 - R^2/r^2} - \cos\alpha\cos\theta}{\sin\alpha\sin\theta} .
$$

The light of the cone on the OM is the integral over this arc of
$a(\hat s)\,e^{-\mu_t \ell}$, with the acceptance $a$ taken for the direction
$\hat s$ of the ray itself. The square root of the entry path makes the ends of
the arc steep, so the nodes are placed as for the wavelength above. The rays
agree with the exact first entry within 0.013 % from the surface of the sphere
on. An emission point inside the sphere ($r \le R$) gives that OM no direct
light (`test_a_point_inside_a_sphere_gives_that_om_no_light`).

```{figure} ../figures/direct_ring/04-near-field.png
:width: 80%

The charge of the ring over that of the rays, summed over 80 OMs across the cone
at each distance.
```

## Arrival time

The light of wavelength $\lambda$ reaches the centre plane of the OM at
$t_e + r\, n_g/c$, with $n_g$ the group index, and enters the glass a time
$s\, n_g/c$ earlier. With the entry depth distributed as $2s/R^2$, the light of
a pair is split between the bin of the centre-plane time and the bin before
it. This requires uniform time bins no narrower than $R\, n_{g,\max}/c$;
{py:func}`~lighthit.direct_ring.require_ring` refuses any other binning
(`test_bins_narrower_than_the_entry_time_are_refused`).

```{figure} ../figures/direct_ring/05-arrival-times.png
:width: 70%

The light of one step at an OM 10 m away in bins of 1 ns: the centre-plane
time falls in the bin 45–46 ns, and the part that enters the glass earlier
goes to the bin before.
```

## A step whose direction is spread

Inside a Geant4 step the particle is scattered many times, so the direction of
its light is spread about the chord. LightHit takes this spread as a von
Mises-Fisher distribution of concentration $\kappa$ about $\hat d$ (chapter 3),
with transverse angle $\sigma = \sqrt{r'/\kappa}$, where
$r' = \coth\kappa - 1/\kappa$. A cone of half-angle $\theta$ about such a
direction has the photon density per steradian, at angle $\alpha$ from $\hat d$,

$$
p(\alpha) = \frac{\kappa}{4\pi\sinh\kappa}\,
            e^{\kappa\cos\alpha\cos\theta}\,
            I_0(\kappa\sin\alpha\sin\theta).
$$

Two cases are computed differently ({py:class}`~lighthit.direct_ring.RingConfig`):

* **Narrow spread**, $\sigma \le$ `band_sigma_deg` = 0.5° and $y = \sigma/\rho < 4$.
  Near the cone, $p$ is a Gaussian across it, and the chord of the sharp ring
  becomes the chord smeared by that Gaussian,
  $\rho\, c\big((\theta - \alpha)/\rho,\ y\big)$ with
  $c(x, y) = \int_{-1}^{1}\sqrt{1 - t^2}\, N(t - x; y)\, dt$. The function $c$
  is tabulated once ({py:func}`~lighthit.direct_ring.band_table`: 121 rows
  log-spaced in $y$ from 0.01 to 4, 1201 columns).
* **Wide spread.** $p$ is averaged over the cap in `spread_subbands` = 6
  bands of the spectrum, with the light of each band tabulated against $r$
  ({py:func}`~lighthit.direct_ring.sub_band_tables`). A slow step,
  $\beta\, n_{\min} \le 1$, radiates in part of the spectrum only and is
  integrated wavelength by wavelength.

```{figure} ../figures/direct_ring/09-charge-against-angle.png
:width: 80%

Charge of one step at OMs across its cone, sharp and with three spreads. The
sharp ring has the width of the band plus the cap; $\kappa = 10^4$ rounds its
edges, $\kappa = 10^3$ and $10^2$ spread the same light over tens of degrees.
```

The checks: for $\kappa = 10^{14}$ the narrow spread reproduces the sharp ring
within $10^{-6}$ (`test_large_kappa_is_the_sharp_ring`), and
`test_spread_ring_against_numpy` compares the spread ring with the cap mean of
the exact $p$ over 1000 wavelengths and $32\times64$ points of the cap. On the
OMs above $10^{-3}$ of the brightest the differences are $7.0\times10^{-4}$ for
$\kappa = 10^5$, $2.9\times10^{-3}$ and $4.0\times10^{-3}$ for $\kappa = 400$
and 40 at $\beta = 1$, $1.8\times10^{-3}$ and $5.7\times10^{-3}$ at
$\beta = 0.745$.

## Which pairs are computed

A detector has thousands of OMs and an event up to millions of steps, so the
pairs are chosen before they are computed. The OMs of one string lie near a
vertical line. The band of cone angles of a step, widened by the angle of an
OM sphere about that line, crosses the line in height intervals that follow
from a quadratic equation, and only OMs inside them are tested
({py:func}`~lighthit.direct_ring.string_lines`). For a spread step the band is
widened by `spread_sigmas` = 5 $\sigma$, and OMs farther than the distance at
which no pair can reach the tolerance are left out.

A pair is skipped when an upper bound of its charge is below
`pair_tolerance_pe` = $10^{-9}$ pe. The bound is strict for sharp steps and for
both spreads (`test_the_bound_of_a_pair_is_above_its_charge`). The skipped
bounds are summed per OM, and the largest of these sums is reported in
`metadata["direct"]["skipped_bound_max_pe"]`. The steps are divided into
`chunks` = 16 fixed parts summed in order, so the result does not depend on the
number of threads.

```{figure} ../figures/direct_ring/12-cluster-charge.png
:width: 85%

Direct light of a Geant4 electron of 10 GeV at the 288 OMs of a cluster of
Baikal-GVD, string by string: 0.458 pe in all.
```

On one thread of an Apple M4 Pro, `scripts/direct_ring_timing.py 100` computes
the 101,001 steps of a Geant4 electron of 100 GeV at the 288 OMs of the cluster
in 3.0 s with the spread of the step directions (3.9 million pairs) and in
0.24 s without it. The spread leaves the direct light of the cluster at 4.60 pe and
moves it between the OMs.

## Many wide steps shine as one

At 10 TeV an event has millions of steps, and most of them belong to slow
electrons that scatter strongly: their $\sigma$ is 1° to 30°. The light of such
a step on an OM hardly changes when its direction, its cone angle or its position
moves by a small part of $\sigma$. Steps that agree to that accuracy are
therefore replaced by one ({py:mod}`lighthit.ring_cells`, `RingConfig.cells`).

The cells are cubes in direction of side $0.7\,\sigma$, intervals of
$0.35\,\sigma$ in the cone angle, cubes in space that look no wider than
$0.7\,\sigma$ from the surface of the nearest OM and are at most 0.25 m, and intervals of 1 ns.
With the weights $w_i = c_{0,i}$ and $W = \sum w_i$ the step that shines for a
cell has

$$
\mathbf x = \frac{1}{W}\sum_i w_i\,\mathbf x_i,\qquad
t = \frac{1}{W}\sum_i w_i\,t_i,\qquad
r'(\kappa)\,\hat d = \frac{1}{W}\sum_i w_i\,r'(\kappa_i)\,\hat d_i ,
$$

where $r'(\kappa)$ is the mean cosine of the von Mises-Fisher distribution. The
light, its centre in space and time, its mean direction and the spread about it
are kept. A sharp step stays by itself.

For Geant4 electrons, pions and muons of 10 TeV and a muon of 100 TeV the
direct charge of the array moves by at most $5\times10^{-5}$ and that of an OM
above 0.1 pe by at most $5\times10^{-4}$, which is $2\times10^{-3}$ of its
Poisson error. The tests of `tests/test_ring_cells.py` compare a source of wide
steps with and without the cells.

## Showers on nodes

For an electromagnetic shower, `ShowerConfig(nodes=NodeConfig())` computes the
direct light from a few hundred elements on the shower axis in place of its
$10^5$–$10^6$ charged steps ({py:mod}`lighthit.shower_nodes`). In each slice of
the axis and each bin of $\beta$, the directions of the steps are fitted by a
mixture of von Mises-Fisher components about the axis, and every component
becomes one element; the ring above is unchanged. Steps that a node cannot
hold stay steps: late light, steps more than 1 m off the axis, steps within
1 m of an OM. The option is off by default: its basis is fitted on electron
and photon showers and has not been checked on hadronic ones. The notebook
[Direct light of a shower from nodes](../../notebooks/shower_nodes.ipynb)
shows each step.
