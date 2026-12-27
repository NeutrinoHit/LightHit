# A laser with a diffuser

A real calibration laser shines through a diffuser: a frosted plate, a ball
with a dark back side, or no diffuser at all, a beam a few degrees wide. The
brightness then depends on the angle to the axis, and the isotropic flash of
the previous chapter does not describe it. This chapter derives the light of
such a source at an optical module (OM) in every order of scattering. The code
is {py:mod}`lighthit.directed_flash`; the notebook
[A laser with a diffuser](../../notebooks/directed_flash.ipynb) runs it on
synthetic water.

## A shower contracted to a point

Let the source send $N$ photons from one point at one moment, with
$f(\theta)$ photons per steradian and per emitted photon at the angle $\theta$
to the axis $\hat a$,

$$
2\pi \int_0^\pi f(\theta) \sin\theta\, d\theta = 1 .
$$

Three laws cover most devices: a matte plate, $f = \cos\theta/\pi$ in the
forward half of space; a beam, $f \propto e^{-\theta^2/2\sigma^2}$; and a table
of measured brightness ({py:mod}`lighthit.emission`).

```{figure} ../figures/directed_flash/01-emission-laws.png
:width: 75%

Brightness of four laws over that of an isotropic source, $4\pi f$.
```

A shower (chapter 9) is a cloud of cells along an axis, each with its own
angular distribution, time and colour. The laser is one such cell of one
colour. The shower route therefore already holds the answer for the light
scattered many times. The light scattered once becomes simpler than in a
shower: with a single point of emission its integral can be reduced to two
angles for any $f$.

| Order | Isotropic flash | Laser with a diffuser |
|---|---|---|
| 0 | integral over the glass | the same with $f$ on every ray |
| 1 | table, harmonic $\ell = 0$ | integral over two angles, no table |
| $\ge 2$ | table, harmonic $\ell = 0$ | table with harmonics $\ell \le 64$, the shower route with one cell |

## Order 0

Every ray from the source to the glass carries the brightness of its own
direction. In the integral over the glass of chapter 11 the factor $1/4\pi$
becomes $f(\theta)$ on the ray. Far from the source the direct light is
$4\pi f(\theta_0)$ times that of an isotropic flash, where $\theta_0$ is the
angle between the axis and the direction to the OM
(`test_direct_light_follows_the_law`).

## Order 1: both inverse squares cancel

A photon leaves the source $S$ at the angle $\gamma$ to the line $SO$ to the OM
$O$, goes the path $s$, scatters by the angle $\chi$ and goes the path $\rho$ to
the OM, where it arrives at the angle $\alpha$ to the line $SO$. The angles of
the triangle obey $\chi = \gamma + \alpha$, and the sines give the sides,

$$
s = r\,\frac{\sin\alpha}{\sin\chi}, \qquad
\rho = r\,\frac{\sin\gamma}{\sin\chi},
$$

with $r = SO$. The light scattered once is an integral over the point of
scattering,

$$
Q_1 = N\eta A\,\mu_s \int d^3x\; \frac{f(\theta)}{s^2}\; p(\cos\chi)\;
\frac{\kappa(\rho)\,a}{\rho^2}\; e^{-\mu_t L} .
$$

Here $\eta$ and $A$ are the efficiency and the area of the OM, $\mu_s$ and
$\mu_t$ the coefficients of scattering and extinction, $p$ the phase function,
$a$ the acceptance, $\kappa$ and $L$ the solid angle of the glass and the path in
the water (chapter 7). The integrand is singular at the source and at the OM.
Take $\gamma$, $\alpha$ and the azimuth $\varphi$ about $SO$ as coordinates. At a
fixed $\gamma$ the path grows as $ds = r\sin\gamma\, d\alpha/\sin^2\chi$, so

$$
d^3x = s^2\, ds\, \sin\gamma\, d\gamma\, d\varphi
     = \frac{s^2 \rho^2}{r}\; d\alpha\, d\gamma\, d\varphi ,
$$

and both inverse squares are gone:

$$
\boxed{\;
Q_1 = \frac{N\eta A\,\mu_s}{r} \int_0^\pi\! d\gamma \int_\gamma^\pi\! d\chi\;
p(\cos\chi)\,\kappa\, e^{-\mu_t L} \int_0^{2\pi}\! d\varphi\; f\, a \;}
$$

A check by hand: an isotropic source, isotropic scattering, clear water and an
OM with $a = 1$ give $f p = 1/16\pi^2$. The triangle $0 < \gamma < \chi < \pi$ has
the area $\pi^2/2$, the azimuth adds $2\pi$, and per photon and unit of $\eta A$

$$
Q_1 = \frac{\mu_s}{r}\cdot\frac{1}{16\pi^2}\cdot 2\pi \cdot \frac{\pi^2}{2}
    = \frac{\pi\mu_s}{16\,r}
$$

(`test_order_1_in_clear_water_has_a_closed_form`). Light scattered once falls
as $1/r$, direct light as $1/r^2$: far from the source the scattered light wins
even in clear water.

### The azimuth is a finite sum

The law depends on $\cos\theta = \cos\gamma\cos\theta_0 +
\sin\gamma\sin\theta_0\cos\varphi$. The acceptance depends on the angle between
the arriving photon and the look $\hat n$ of the OM,

$$
c = n_\parallel \cos\alpha - n_\perp \sin\alpha \cos(\varphi - \varphi_n),
$$

with the components $n_\parallel$, $n_\perp$ of $\hat n$ along and across $SO$
and its azimuth $\varphi_n$. The acceptance is a polynomial of low degree $K$ in
$c$, so it is a polynomial of the same degree in $\cos(\varphi - \varphi_n)$. The integral over
$\varphi$ needs only $K + 1$ moments

$$
M_k(\gamma) = \int_0^{2\pi} f(\theta)\, \cos^k(\varphi - \varphi_n)\, d\varphi ,
\qquad k = 0 \dots K .
$$

They depend on $\gamma$ alone. The integral over $\chi$ inside uses them as
constants, and a triple integral costs as much as a double one. This is the
gain of a point source: in a shower every cell would need its own moments.

### Time

At a fixed $\gamma$ the path $P = s + \rho$ grows with $\chi$, from $r$ at
$\chi = \gamma$ to infinity at $\chi = \pi$. The triangle with a given sum of two
sides is found in closed form, so the edge of a time bin is a known $\chi(P)$.
The integral is cut there, and each piece goes to its bin. The front of order 1
stays sharp, without the ringing of an inverse Fourier transform.

## Orders $\ge 2$: one table for every diffuser

The light scattered twice and more depends on the law linearly. The law is a
Legendre series,

$$
f(\theta) = \sum_\ell \frac{2\ell + 1}{4\pi}\, f_\ell\, P_\ell(\cos\theta),
$$

and the directional table (chapter 5) holds the response to every harmonic at
every distance and frequency. The axis, the position of the laser and the look
of the OM enter through rotations. A new diffuser therefore changes the numbers
$f_\ell$ and leaves the table as it is. For the matte plate
$f_\ell = 1, 2/3, 1/4, 0, -1/24 \dots$; for a beam
$f_\ell \approx e^{-\ell(\ell+1)\sigma^2/2}$.

Two scatterings blur the source, so the series converges faster than that of
the law itself. A beam of $\sigma = 15^\circ$ has converged at $\ell = 32$ within
$6\times10^{-5}$. The table ends at $\ell = 64$, and a smooth filter
$F_\ell = e^{-12\,(\ell/65)^8}$ damps the last harmonics, so that a beam narrower
than the series can follow does not ring.

The harmonic $\ell$ reaches the distance $r$ only through wavenumbers $k > \ell/r$. The
isotropic flash needs none of the large ones, and its table stops at $k = 8$ m$^{-1}$. The
table with harmonics goes to 24 m$^{-1}$: with 8 the orders $\ge 2$ at 3 m from the laser
lost up to 34 % for a beam of $5^\circ$, and at 10 m nothing.

The harmonics of order 0 and order 1 would converge far more slowly. These two orders
take the integrals above, and the table serves the orders $\ge 2$ alone. These are smooth in time, and
65 frequencies, dense at zero, are enough: against a table with 321 equal steps the
bins of an isotropic law change by at most $1.1\times10^{-5}$ of the charge.

## What the OMs see

A beam of $\sigma = 15^\circ$ in water with the absorption length 50 m and the
scattering length 33 m, OMs 20 m away that face the laser:

```{figure} ../figures/directed_flash/02-charge-around.png
:width: 75%

Charge against the angle to the axis, by order.
```

On the axis 61 % of the light is direct. At $45^\circ$ the three orders are
comparable. At $90^\circ$ and behind the laser the direct light is gone, order 1 gives
40 % and 33 %, and the rest has scattered twice or more. A calculation with
order 1 alone would lose two thirds of the light there.

```{figure} ../figures/directed_flash/04-charge-map.png
:width: 75%

Charge in the plane of the axis, all orders. The laser stands at the origin and
shines up; OMs closer than 4 m are left out.
```

```{figure} ../figures/directed_flash/06-waveforms.png
:width: 75%

The same beam seen at $90^\circ$, 20 m away. The light arrives late and lasts
for hundreds of nanoseconds; after 20 ns the orders $\ge 2$ are the largest.
```

## Checks

* **Isotropic limit.** With $f = 1/4\pi$ the orders 0 and $\ge 2$ equal those of
  the isotropic flash to rounding. Order 1 comes from two methods with nothing
  in common, the integral and the table; from 10 m on they agree within
  $5\times10^{-4}$, at 3 m within 0.5 %.
* **Integral over space.** `test_order_1_is_the_integral_over_space` sums the
  original integral over $d^3x$ from vectors, without the triangle and the
  moments, and agrees within its own error of 1 %.
* **Linearity.** Two opposite lasers with the law $(1 + \cos\theta)^2$ give
  together one source with the law $1 + \cos^2\theta$.
* **Photon Monte Carlo.** A separate code follows $6.4\times10^7$ photons per law and
  counts their paths in rings about the axis at 10, 40 and 100 m, for a matte plate
  and beams of $15^\circ$, $5^\circ$ and $2^\circ$. Order 1 at a point
  agrees within its statistical error (1.3 errors rms over 60 rings). The orders
  $\ge 2$ agree within 0.7 % from 40 m on wherever the Monte Carlo itself is
  better than 0.5 %. At 10 m the size of the glass shows: an OM misses the
  scatterings on the last $2R/3$ of the path, about 1.3 % per order for
  $R = 0.2$ m. The full table is in
  [directed-flash.md](https://github.com/NeutrinoHit/LightHit/blob/main/docs/directed-flash.md).

## Cost

On the 288 OMs of a cluster of Baikal-GVD one flash takes 68 ms with all
orders and time bins, against 17 ms for the isotropic flash (MacBook Pro M4 Pro, 14 threads). Order 1 takes most
of it. The table is built once per wavelength, in 322 s on 10 processes
of an Intel Xeon Gold 5218 with other jobs running, and takes 283 MB. The charge alone needs no table:
{py:meth}`~lighthit.detector.Detector.flash_charge` solves the zero frequency in
36 s on the Mac with other jobs running. {doc}`/docs/use/04-laser` gives the commands, and the notebook
[Laser in a detector](../../notebooks/laser_workshop.ipynb) works through them.

## Limits

The brightness depends on one angle; a diffuser without symmetry about its
axis is not described. The source is a point without a housing and shines for
an instant; a pulse of finite length is a convolution of the bins. For a beam of
$2^\circ$ the harmonics up to 64 lose 2 to 3 % of the orders $\ge 2$ within
$3^\circ$ of the axis at 40 to 100 m, less than 0.7 % of the charge there. Narrower beams have not
been compared with a Monte Carlo.
