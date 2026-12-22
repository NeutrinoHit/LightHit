r"""Compiled kernel of the glass entry after one scattering: the direction moments per path.

Why
---
A photon of a pencil scatters once in the water and then enters the glass
sphere of an OM for the first time. :func:`lighthit.receiver_first.first_entry_profile`
needs the rate of these entries per total path :math:`S` with the ten
moments of the arrival direction. At a fixed :math:`S` this is a double
integral: over the length :math:`\ell_2` of the flight after the scattering
and over the azimuth :math:`\varphi` of the outgoing direction about the
line to the centre. The azimuth is integrated analytically (complete
elliptic integrals of the Henyey-Greenstein (HG) phase function); only
:math:`\ell_2` and :math:`S` are integrated by quadrature. One profile with
the defaults of :func:`~lighthit.receiver_first.first_entry_profile` calls
the density of step 4 about 4100 times (512 path intervals for a pencil
that misses the glass, two pieces of 256, with 8 Gauss nodes in each),
and a table of order 1 needs one profile per pencil of its grid, so the
kernel is compiled. Its plain
Python reference in the tests is the independent integral over the
scattering point and the visible cap (``tests/test_receiver_first.py``).

Geometry
--------
Lengths are in units of the glass radius (unit sphere). The pencil starts at
the origin along :math:`\hat z`; the centre of the sphere lies in the
:math:`xz` plane at distance :math:`r` and angle :math:`\theta` from the
pencil:

.. math::
    \mathbf c = (\rho, 0, z_c), \qquad \rho = r\sin\theta, \qquad z_c = r\cos\theta .

The pencil hits the sphere if :math:`z_c > 0` and :math:`\rho \le 1`; it
enters at :math:`\ell_e = z_c - \sqrt{1-\rho^2}` and would leave at
:math:`z_c + \sqrt{1-\rho^2}`.

Notation
--------
=======================  ========================  ==============================
symbol                   name in the code          unit
=======================  ========================  ==============================
:math:`r,\ \cos\theta`   ``r``, ``cosine``         glass radii, 1
:math:`\rho,\ z_c`       ``rho``, ``z``            glass radii
:math:`S`                ``path``                  total path, glass radii
:math:`\ell_1,\ \ell_2`  first flight, ``last``    before and after the
                                                   scattering, glass radii
:math:`D`                ``distance``              scattering point to centre
:math:`\alpha`           cone half-angle           :math:`\cos\alpha` = ``cos_alpha``
:math:`\varphi`          azimuth on the cone       rad
:math:`g`                ``g``                     HG asymmetry
:math:`J_k`              ``hg_azimuth_integrals``  see step 2
:math:`f_{ij}(S)`        ``entry_density``         glass radii\ :sup:`-2`
=======================  ========================  ==============================

Method
------
1. **Scattering cone.** The photon scatters at :math:`P = (0, 0, \ell_1)`,
   :math:`\ell_1 = S - \ell_2`. The unit vector from :math:`P` to the centre
   is :math:`\hat u = (\rho, 0, \ell_2 - s)/D` with :math:`s = S - z_c` and
   :math:`D = |\mathbf c - P| = \sqrt{\rho^2 + (\ell_2 - s)^2}`. A ray
   from :math:`P` meets the sphere first after :math:`\ell_2` if it lies on
   the cone about :math:`\hat u` with

   .. math::
       \cos\alpha = \frac{D^2 + \ell_2^2 - 1}{2 D \ell_2}, \qquad
       1 - \cos\alpha = \frac{1 - (D - \ell_2)^2}{2 D \ell_2}
       \quad\text{(the form used)}.

   Its directions are :math:`\hat d = \cos\alpha\,\hat u +
   \sin\alpha\,(\cos\varphi\,\hat e_1 + \sin\varphi\,\hat y)`,
   :math:`\hat e_1 = (-u_z, 0, u_x)`, so

   .. math::
       d_x = x_0 + x_1\cos\varphi, \quad d_z = z_0 + z_1\cos\varphi,
       \quad x_0 = \cos\alpha\,u_x,\ x_1 = -\sin\alpha\,u_z,\
       z_0 = \cos\alpha\,u_z,\ z_1 = \sin\alpha\,u_x .

2. **Azimuth.** The scattering cosine is :math:`d_z`, and the HG phase
   function :math:`p(\mu) = (1-g^2)/(4\pi(1+g^2-2g\mu)^{3/2})` has on the cone
   the denominator :math:`a - b\cos\varphi`, :math:`a = 1+g^2-2gz_0`,
   :math:`b = 2gz_1`. With :math:`\varphi \to -\varphi` symmetry,

   .. math::
       \int_0^{2\pi} p\, \cos^k\varphi\, d\varphi
       = \frac{1-g^2}{2\pi}\, J_k, \qquad
       J_k = \int_0^\pi \frac{\cos^k\varphi\, d\varphi}{(a - b\cos\varphi)^{3/2}},
       \quad k = 0..3

   (:func:`hg_azimuth_integrals`). The minimum of the denominator,
   ``gap`` :math:`= a - |b|`, is passed on its own, as
   :math:`(1-|g|)^2 + 2|g|(1 \mp z_0 - |z_1|)`, because for a sharp forward
   peak :math:`a - |b|` rounds to zero.

3. **Moments.** :math:`d_x^i d_z^j` is a polynomial of degree
   :math:`i + j \le 3` in :math:`\cos\varphi`; its coefficients multiply
   :math:`J_0..J_3`. Odd powers of :math:`d_y` vanish by the reflection
   :math:`y \to -y`.

4. **Density in** :math:`S` (:func:`entry_density`). With the Jacobian
   :math:`|\partial\cos\alpha/\partial\ell_2|_{\ell_1}` of
   :math:`(\ell_1, \cos\alpha) \to (S, \ell_2)` and the collection area
   :math:`\pi` of the unit sphere,

   .. math::
       f_{ij}(S) = \frac{1}{\pi} \int d\ell_2\,
       \Big|\frac{\partial\cos\alpha}{\partial\ell_2}\Big|
       \int_0^{2\pi} p(d_z)\, d_x^i d_z^j\, d\varphi,
       \qquad
       \Big|\frac{\partial\cos\alpha}{\partial\ell_2}\Big|
       = \frac{N - 2 s \ell_2}{2 D \ell_2^2},

   :math:`N = s^2 + \rho^2 - 1` (``numerator``, written as
   :math:`(S-\ell_e)(S-\ell_x)` for a pencil that hits). The limits of
   :math:`\ell_2`: the cone exists, :math:`D - \ell_2 \le 1`, so
   :math:`\ell_2 \ge N/(2(s+1))`; the entry is on the near side of the
   sphere, :math:`N - 2s\ell_2 > 0`; :math:`\ell_1 \ge 0`; a pencil that
   hits stops at its entry, :math:`\ell_1 \le \ell_e`. The integral runs in
   :math:`q = \ln\ell_2` on Gauss-Legendre panels of unit width.
5. **Cumulative moments** (:func:`cumulative_entry_moments`). Between two
   nodes of the path grid,
   :math:`S = \bar S + h\sin(\pi x/2)`, :math:`dS = h\,\tfrac{\pi}{2}\cos(\pi x/2)\,dx`
   puts the Gauss nodes close to both ends, where the density has
   integrable square-root and logarithmic singularities; a pencil that hits
   is split again at its entry :math:`\ell_e`, the logarithmic singularity
   inside an interval.

The scattering coefficient, the attenuation :math:`e^{-\mu_t S}`, the
spectrum and the radius are applied later
(:mod:`lighthit.receiver_first`, :mod:`lighthit.receiver_first_fold`).
``docs/receiver-first-entry.md`` shows the profiles step by step and lists
the analytic checks.
"""
from __future__ import annotations

import math
from collections import namedtuple

import numpy as np

try:
    from numba import njit

    from ._phase_function_numba import PhaseTable, azimuth_integrals
except ImportError as exc:  # pragma: no cover - exercised only without numba
    raise ImportError("_receiver_first_numba requires the optional 'accelerate' extra: "
                      "python -m pip install 'lighthit[accelerate]'") from exc

#: Complete elliptic integrals :math:`K(m)` and :math:`E(m)`.
EllipticIntegrals = namedtuple("EllipticIntegrals", ["K", "E"])

#: Below this :math:`\eta = |b|/a` the azimuth integrals are summed as a
#: power series: the elliptic forms subtract nearly equal numbers for small
#: :math:`\eta` (they divide by :math:`\eta^3`). At :math:`\eta = 0.1999`
#: and 0.2001 both forms agree with direct quadrature to :math:`10^{-14}`
#: of the largest integral (``tests/test_receiver_first.py``).
SERIES_ETA_LIMIT = .2


@njit(cache=True)
def complete_elliptic_integrals(m: float, complementary_m: float) -> EllipticIntegrals:
    r"""Complete elliptic integrals :math:`K(m)` and :math:`E(m)` by the arithmetic-geometric mean.

    .. math::
        K = \frac{\pi}{2\,\mathrm{AGM}(1, \sqrt{1-m})}, \qquad
        E = K\Big(1 - \sum_{n\ge0} 2^{n-1} c_n^2\Big),
        \quad c_0^2 = m,\ c_{n+1} = (a_n - b_n)/2 .

    The iteration stops when :math:`c_n \le 4\epsilon\, a_n`
    (:math:`\epsilon` the machine epsilon).

    Parameters
    ----------
    m : float
        Parameter :math:`m = k^2`.
    complementary_m : float
        :math:`1 - m`, passed on its own to keep its precision near
        :math:`m = 1`; in :math:`(0, 1]`.

    Returns
    -------
    EllipticIntegrals
        :math:`K(m)` and :math:`E(m)`.

    Example
    -------
    >>> values = complete_elliptic_integrals(0.0, 1.0)
    >>> round(values.K, 12), round(values.E, 12)
    (1.570796326795, 1.570796326795)
    """
    if not math.isfinite(m) or not math.isfinite(complementary_m) or not 0<complementary_m<=1:
        raise FloatingPointError('elliptic integral needs a finite positive complementary parameter')
    a, b = 1., math.sqrt(complementary_m)
    weighted, power = m/2, 1.
    while True:
        c = (a-b)/2
        weighted += power*c*c
        a, b = (a+b)/2, math.sqrt(a*b)
        power *= 2
        if abs(c) <= 4*np.finfo(np.float64).eps*a:
            break
    K = math.pi/(2*a)
    return EllipticIntegrals(K, K*(1-weighted))


@njit(cache=True)
def mean_cosine_power(power: int) -> float:
    r"""Mean of :math:`\cos^n\varphi` over a period: :math:`(n-1)!!/n!!` for even :math:`n`, 0 for odd.

    Parameters
    ----------
    power : int
        :math:`n \ge 0`.

    Returns
    -------
    float

    Example
    -------
    >>> mean_cosine_power(2), mean_cosine_power(3), mean_cosine_power(4)
    (0.5, 0.0, 0.375)
    """
    if power % 2:
        return 0.
    value = 1.
    for j in range(1, power//2+1):
        value *= (2*j-1)/(2*j)
    return value


@njit(cache=True)
def hg_azimuth_integrals(gap: float, b: float) -> np.ndarray:
    r"""Step 2: :math:`J_k = \int_0^\pi \cos^k\varphi\,(a - b\cos\varphi)^{-3/2}\,d\varphi`, :math:`k = 0..3`, :math:`a = \mathrm{gap} + |b|`.

    With :math:`\eta = |b|/a` write
    :math:`(a - |b|\cos\varphi)^{-3/2} = a^{-3/2}(1-\eta\cos\varphi)^{-3/2}`.

    * :math:`\eta <` :data:`SERIES_ETA_LIMIT`: binomial series,

      .. math::
          J_k = \frac{\pi}{a^{3/2}} \sum_{n\ge0} \frac{(3/2)_n}{n!}\,\eta^n\,
          \langle\cos^{n+k}\rangle,

      summed until a term is below the machine epsilon (and at least six
      terms), :math:`\langle\cos^n\rangle` from :func:`mean_cosine_power`.
    * otherwise, with :math:`\cos\varphi = (1 - (1-\eta\cos\varphi))/\eta`,
      :math:`J_k` is a binomial combination of
      :math:`I_\nu = \int_0^\pi (1-\eta\cos\varphi)^{\nu}\,d\varphi`,
      :math:`\nu = -3/2, -1/2, 1/2, 3/2`, which are complete elliptic
      integrals of :math:`m = 2\eta/(1+\eta)`:

      .. math::
          I_{-3/2} = \frac{2E}{(1-\eta)\sqrt{1+\eta}},\
          I_{-1/2} = \frac{2K}{\sqrt{1+\eta}},\
          I_{1/2} = 2\sqrt{1+\eta}\,E,\
          I_{3/2} = \tfrac23 (1+\eta)^{3/2}\,(2(2-m)E - (1-m)K),

      :math:`J_k = a^{-3/2}\,\eta^{-k} \sum_{i\le k} \binom{k}{i}(-1)^i I_{i-3/2}`,
      and :math:`1-\eta = \mathrm{gap}/a`, :math:`1-m = \mathrm{gap}/(\mathrm{gap}+2|b|)`
      are formed from ``gap`` without cancellation.

    A negative :math:`b` is :math:`\varphi \to \pi - \varphi`: the odd
    :math:`J_k` change sign.

    Parameters
    ----------
    gap : float
        :math:`a - |b| > 0`, the minimum of the denominator over
        :math:`\varphi`.
    b : float
        Coefficient of :math:`\cos\varphi`.

    Returns
    -------
    (4,) array
        :math:`J_0..J_3`.

    Notes
    -----
    A nonfinite or nonpositive ``gap`` raises ``FloatingPointError`` (the
    elliptic iteration would not stop).

    Example
    -------
    Without :math:`b` only the even powers survive,
    :math:`J_0 = \pi`, :math:`J_2 = \pi/2` at :math:`a = 1`:

    >>> np.round(hg_azimuth_integrals(1.0, 0.0) / np.pi, 12)
    array([1. , 0. , 0.5, 0. ])
    """
    if not math.isfinite(gap) or gap<=0 or not math.isfinite(b):
        raise FloatingPointError('HG azimuth needs a finite positive minimum denominator')
    a = gap+abs(b)
    eta = abs(b/a)
    out = np.zeros(4)
    if eta < SERIES_ETA_LIMIT:
        # binomial series of (1 - eta cos)^(-3/2); term = (3/2)_n eta^n / n!
        term, n = 1., 0
        while True:
            for k in range(4):
                out[k] += term*mean_cosine_power(n+k)
            if n > 4 and abs(term) < np.finfo(np.float64).eps:
                break
            term *= eta*(n+1.5)/(n+1)
            n += 1
        out *= math.pi/a**1.5
    else:
        complementary_m = gap/(gap+2*abs(b))
        m = 1-complementary_m
        K, E = complete_elliptic_integrals(m, complementary_m)
        root = math.sqrt(1+eta)
        # I0..I3 = I_(-3/2), I_(-1/2), I_(1/2), I_(3/2)
        I0 = 2*E/((gap/a)*root)
        I1 = 2*K/root
        I2 = 2*root*E
        I3 = 2*root**3*(2*(2-m)*E-(1-m)*K)/3
        out[0] = I0
        out[1] = (I0-I1)/eta
        out[2] = (I0-2*I1+I2)/eta**2
        out[3] = (I0-3*I1+3*I2-I3)/eta**3
        out /= a**1.5
    if b < 0:
        out[1] *= -1
        out[3] *= -1
    return out


@njit(cache=True)
def entry_density(r: float, cosine: float, path: float, g: float, gx: np.ndarray,
                  gw: np.ndarray, table: PhaseTable | None = None) -> np.ndarray:
    r"""Step 4: density :math:`f_{ij}(S)` of the ten direction moments at one total path, unit sphere.

    .. math::
        f_{ij}(S) = \frac{1}{\pi}\int_{\ell_{lo}}^{\ell_{hi}} d\ell_2\,
        \frac{N - 2s\ell_2}{2D\ell_2^2}\;
        \frac{1-g^2}{2\pi} \sum_k c_{ij,k}\, J_k,

    where :math:`c_{ij,k}` are the coefficients of :math:`\cos^k\varphi` in
    :math:`d_x^i d_z^j` (steps 1-3 of the module docstring); the factor
    :math:`(1-g^2)/(2\pi^2)` of the code is
    :math:`\frac{1}{\pi}\cdot\frac{1-g^2}{2\pi}`. The moments are in the order of
    :data:`lighthit.receiver_first.MOMENT_POWERS`:
    :math:`1, x, z, x^2, xz, z^2, x^3, x^2z, xz^2, z^3`.

    Parameters
    ----------
    r : float
        Distance of the centre from the pencil start, glass radii.
    cosine : float
        :math:`\cos\theta` of the centre seen from the pencil.
    path : float
        Total path :math:`S`, glass radii.
    g : float
        HG asymmetry.
    gx, gw : (n,) arrays
        Gauss-Legendre nodes and weights on :math:`[-1, 1]` for every unit
        panel of :math:`\ln\ell_2`.

    Returns
    -------
    (10,) array
        :math:`f_{ij}(S)`, glass radii\ :sup:`-2`; zero before the front
        :math:`S \le r - 1` and, for a pencil that hits, after the tangent
        path :math:`\sqrt{r^2-1}`.

    Notes
    -----
    The density has an integrable logarithmic singularity at the direct
    entry :math:`S = \ell_e` of a pencil that hits; a node there raises
    ``FloatingPointError``.

    Example
    -------
    >>> x, w = np.polynomial.legendre.leggauss(16)
    >>> density = entry_density(r=6.0, cosine=0.0, path=6.5, g=0.0, gx=x, gw=w)
    >>> bool(density[0] > 0), bool(abs(density[1]) <= density[0])
    (True, True)
    """
    result = np.zeros(10)
    if path <= r-1:
        return result
    z = r*cosine
    rho = r*math.sqrt((1-cosine)*(1+cosine))
    hit = z > 0 and rho <= 1
    if hit and path >= math.sqrt((r-1)*(r+1)):
        return result
    shift = path-z
    if hit:
        root = math.sqrt(max(0., (1-rho)*(1+rho)))
        entry, exit_path = z-root, z+root
        numerator = (path-entry)*(path-exit_path)
    else:
        numerator = (path*(path-2*z)+(r-1)*(r+1) if z<=0
                     else shift*shift+(rho-1)*(rho+1))
    # limits of the outgoing length: the cone exists (D - l2 <= 1), computed
    # directly so that its small positive value near the direct entry is kept
    last_lo = max(0., numerator/(2*(path-(z-1))))
    last_hi = path
    if hit:
        # the pencil stops at its entry: l1 <= entry
        last_lo = max(last_lo, path-entry)
    # near side of the sphere: N - 2 s l2 > 0
    if shift > 0:
        last_hi = min(last_hi, numerator/(2*shift))
    elif shift < 0:
        last_lo = max(last_lo, numerator/(2*shift))
    elif numerator <= 0:
        return result
    if last_hi <= last_lo:
        return result
    if last_lo<=0:
        raise FloatingPointError('path quadrature sampled the direct-entry singularity')
    qa, qb = math.log(last_lo), math.log(last_hi)
    panels = max(1, int(math.ceil(qb-qa)))
    for p in range(panels):
        left = qa+(qb-qa)*p/panels
        right = qa+(qb-qa)*(p+1)/panels
        for j in range(len(gx)):
            q = (left+right)/2+(right-left)/2*gx[j]
            last = math.exp(q)
            # 1. the cone about the direction u to the centre
            axial = last-shift
            distance = math.hypot(rho, axial)
            entry_jacobian = numerator-2*shift*last
            if entry_jacobian <= 0:
                continue
            jacobian = entry_jacobian/(2*distance*last*last)
            one_minus_cos_alpha = (1-(distance-last)**2)/(2*distance*last)
            one_minus_cos_alpha = min(1., max(0., one_minus_cos_alpha))
            cos_alpha = 1-one_minus_cos_alpha
            sin_alpha = math.sqrt(one_minus_cos_alpha*(2-one_minus_cos_alpha))
            ux, uz = rho/distance, axial/distance
            x0, x1 = cos_alpha*ux, -sin_alpha*uz
            z0, z1 = cos_alpha*uz, sin_alpha*ux
            # 2, 4. azimuth integrals of the phase function on the cone, and the
            # weight of the node: dq * l2 (from q = ln l2) * Jacobian * factor
            if table is None:
                # HG in closed form without its (1-g^2)/(4 pi): factor (1-g^2)/(2 pi^2)
                angular_gap = (max(0., 1-z0-abs(z1)) if g >= 0
                               else max(0., 1+z0-abs(z1)))
                gap = (1-abs(g))**2+2*abs(g)*angular_gap
                J = hg_azimuth_integrals(gap, 2*g*z1)
                weight = (right-left)/2*gw[j]*last*jacobian*(1-g*g)/(2*math.pi**2)
            else:
                # another function from its table: factor 2/pi
                J = azimuth_integrals(z0, z1, table)
                weight = (right-left)/2*gw[j]*last*jacobian*2/math.pi
            # 3. moments: (x0 + x1 cos)^i (z0 + z1 cos)^j expanded in powers of cos
            result[0] += weight*J[0]
            result[1] += weight*(x0*J[0]+x1*J[1])
            result[2] += weight*(z0*J[0]+z1*J[1])
            result[3] += weight*(x0*x0*J[0]+2*x0*x1*J[1]+x1*x1*J[2])
            result[4] += weight*(x0*z0*J[0]+(x0*z1+x1*z0)*J[1]+x1*z1*J[2])
            result[5] += weight*(z0*z0*J[0]+2*z0*z1*J[1]+z1*z1*J[2])
            result[6] += weight*(x0**3*J[0]+3*x0*x0*x1*J[1]
                                 +3*x0*x1*x1*J[2]+x1**3*J[3])
            result[7] += weight*(x0*x0*z0*J[0]+(x0*x0*z1+2*x0*x1*z0)*J[1]
                                 +(2*x0*x1*z1+x1*x1*z0)*J[2]+x1*x1*z1*J[3])
            result[8] += weight*(x0*z0*z0*J[0]+(x1*z0*z0+2*x0*z0*z1)*J[1]
                                 +(2*x1*z0*z1+x0*z1*z1)*J[2]+x1*z1*z1*J[3])
            result[9] += weight*(z0**3*J[0]+3*z0*z0*z1*J[1]
                                 +3*z0*z1*z1*J[2]+z1**3*J[3])
    return result


# Hot loop: one profile with the defaults of first_entry_profile takes 7 ms
# (scripts/glass_entry_settings.py profile, 14-core Mac under load, 2026-12-12).
@njit(cache=True)
def cumulative_entry_moments(r: float, cosine: float, paths: np.ndarray, g: float, sx: np.ndarray,
                             sw: np.ndarray, ex: np.ndarray, ew: np.ndarray,
                             table: PhaseTable | None = None) -> np.ndarray:
    r"""Step 5: cumulative moments :math:`F_{ij}(S_n) = \int_{S_0}^{S_n} f_{ij}(S)\,dS` on a path grid, unit sphere.

    Between neighbouring nodes :math:`[S_{n-1}, S_n]`,
    :math:`S = \bar S + h\sin(\pi x/2)` with :math:`h` the half-width and
    Gauss-Legendre nodes :math:`x`; a node that rounds onto an end of the
    interval is moved to the next float inside, or dropped if there is none.

    Parameters
    ----------
    r : float
        Distance of the centre, glass radii.
    cosine : float
        :math:`\cos\theta`.
    paths : (P,) array
        Increasing path grid :math:`S_n`, glass radii.
    g : float
        HG asymmetry.
    sx, sw : (n,) arrays
        Gauss-Legendre rule of the path intervals.
    ex, ew : (n,) arrays
        Gauss-Legendre rule of the panels in :math:`\ln\ell_2`
        (:func:`entry_density`).

    Returns
    -------
    (P, 10) array
        :math:`F_{ij}(S_n)`, zero at the first node, nondecreasing in the
        moment :math:`1`.

    Example
    -------
    >>> x, w = np.polynomial.legendre.leggauss(8)
    >>> F = cumulative_entry_moments(r=6.0, cosine=0.0, paths=np.array([5.0, 6.0, 8.0]), g=0.0,
    ...                              sx=x, sw=w, ex=x, ew=w)
    >>> F.shape, bool(F[0, 0] == 0.0), bool(F[2, 0] > F[1, 0] > 0)
    ((3, 10), True, True)
    """
    output = np.zeros((len(paths), 10))
    rho=r*math.sqrt((1-cosine)*(1+cosine))
    hit=cosine>0 and rho<=1
    entry=r*cosine-math.sqrt(max(0.,(1-rho)*(1+rho))) if hit else -1.
    for n in range(1, len(paths)):
        lo, hi = paths[n-1], paths[n]
        value = np.zeros(10)
        # The Python grid and this compiled code may place the entry on
        # neighbouring floats: split again at the entry computed here, so
        # that no node falls on the logarithmic singularity.
        split=hit and lo<entry<hi
        for part in range(2 if split else 1):
            left=entry if split and part==1 else lo
            right=entry if split and part==0 else hi
            for j in range(len(sx)):
                angle = math.pi/2*sx[j]
                path = (left+right)/2+(right-left)/2*math.sin(angle)
                if path <= left:
                    path = np.nextafter(left, right)
                elif path >= right:
                    path = np.nextafter(right, left)
                if path <= left or path >= right:
                    # no representable node inside the interval
                    continue
                weight = (right-left)/2*math.pi/2*math.cos(angle)*sw[j]
                value += weight*entry_density(r=r, cosine=cosine, path=path, g=g, gx=ex, gw=ew,
                                              table=table)
        output[n] = output[n-1]+value
    return output
