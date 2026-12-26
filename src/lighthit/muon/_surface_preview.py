r"""Order 1 of a Cherenkov cone at a glass sphere: arrival moments averaged over the cone azimuth.

Why
---
The preview of a muon track needs, for every optical module (OM), the light
of scattering order 1 (one scattering in water, then the first entry into the
glass sphere of the OM) that a point of the track emits on its Cherenkov
cone. The first-entry tables of the glass give this light for one *pencil*: a
ray emitted at the distance :math:`r` from the centre of the sphere under the
angle :math:`\theta` to the direction of the centre. This module integrates
the pencils of the cone over its azimuth :math:`\varphi` and returns the ten
arrival moments in the frame of the track, from which the charge of an OM
with any orientation follows
(:func:`lighthit.muon.angular_preview.cubic_response`). Time is integrated
out: the moments are stationary.

Notation
--------
The emission point is the origin, the track runs along :math:`\hat z`, the
centre of the sphere lies in the plane :math:`y = 0` at :math:`(\rho, 0, z)`.

==========================  ===========================  ========================================
symbol                      code                         meaning
==========================  ===========================  ========================================
:math:`\rho,\ z`            ``rho``, ``z``               cylindrical coordinates of the centre, m
:math:`r`                   ``r``                        :math:`\sqrt{\rho^2 + z^2}`, m
:math:`\hat h`              ``h_x``, ``h_z``             unit vector to the centre, :math:`(\rho/r, 0, z/r)`
:math:`\gamma`              ``gamma``                    polar angle of :math:`\hat h`, rad
:math:`R`                   ``R``                        radius of the glass sphere, m
:math:`\alpha`              ``alpha``                    angular radius of the sphere, :math:`\arcsin(R/r)`
:math:`\beta`               ``beta``                     speed of the source over :math:`c`
:math:`n_b`                 ``phase[band]``              phase refractive index of band :math:`b`
:math:`\theta_c`            ``cos_theta_c``,             Cherenkov angle,
                            ``sin_theta_c``              :math:`\cos\theta_c = 1/(\beta n_b)`
:math:`\varphi`             ``phi``                      azimuth of the pencil on the cone, rad
:math:`\hat d(\varphi)`     ``d_x``, ``d_y``, ``d_z``    direction of the pencil
:math:`\theta(\varphi)`     ``theta``                    angle between :math:`\hat d` and :math:`\hat h`, rad
:math:`\mu_t,\ \mu_s`       ``mu[band]``, ``ms[band]``   extinction and scattering, 1/m
:math:`v`                   ``speed[band]``              group speed, m/ns
:math:`s_0,\ s_2`           ``s0[band]``, ``s2[band]``   weights of the two Cherenkov fields
:math:`q_m(r, \theta)`      ``q``                        ten meridian moments of a unit pencil
:math:`M_m`                 ``result``                   ten moments of the cone in the track frame
==========================  ===========================  ========================================

The ten *meridian moments* are the light-weighted monomials of the arrival
direction :math:`\hat u` that are even in the component normal to a mirror
plane, in the order (:data:`N_MERIDIAN_MOMENTS`)

.. math::
    1,\ u_x,\ u_z,\ u_x^2,\ u_x u_z,\ u_z^2,\ u_x^3,\ u_x^2 u_z,\ u_x u_z^2,\ u_z^3 .

The twenty *cubic moments* are all monomials up to degree 3
(:data:`N_CUBIC_MOMENTS` = 1 + 3 + 6 + 10), in the order of
``lighthit._receiver_acceptance_moments.EXPONENTS``:

.. math::
    1;\ \ x,\ y,\ z;\ \ xx,\ xy,\ xz,\ yy,\ yz,\ zz;\ \
    xxx,\ xxy,\ xxz,\ xyy,\ xyz,\ xzz,\ yyy,\ yyz,\ yzz,\ zzz .

Method
------
For every band :math:`b` above the Cherenkov threshold :math:`\beta n_b > 1`:

1. **Point** (:func:`point_geometry`): :math:`r`, :math:`\hat h`,
   :math:`\gamma` and :math:`\alpha`.

2. **Band weight** (:func:`band_weight`). The tables hold the moments of a
   unit pencil divided by the scale of the charge of order 1,
   :math:`\mu_s e^{-\mu_t (r - R)}/r`: the scattering rate, the attenuation
   over the shortest path :math:`r - R` to the glass and the factor
   :math:`1/r` are taken out so that the stored numbers vary slowly (the
   convention of :mod:`lighthit._receiver_band_first` and of step 5 of
   :mod:`lighthit.receiver_first_rows`). The
   Cherenkov light of the band is
   :math:`s_0 - s_2/\beta^2 = \int (1 - 1/(\beta^2 n^2))\,dN` with
   :math:`s_0 = \int dN` and :math:`s_2 = \int dN/n^2` over the band
   (``s0w``, ``s2w`` of :func:`lighthit.prompt.spectral_tables`). Together

   .. math::
       W_b = \Big(s_0 - \frac{s_2}{\beta^2}\Big)\,
             \frac{\mu_s\, e^{-\mu_t (r - R)}}{r} .

3. **Azimuthal average**. The pencils of the cone are
   :math:`\hat d(\varphi) = (\sin\theta_c\cos\varphi,\ \sin\theta_c\sin\varphi,\
   \cos\theta_c)`, uniform in :math:`\varphi`:

   .. math::
       M_m = \sum_b W_b\, \frac{1}{2\pi}\int_0^{2\pi}
             \big[\text{moment } m \text{ of the pencil } \hat d(\varphi)
             \text{ in the track frame}\big]\, d\varphi
           = \sum_b W_b\, \frac{1}{\pi}\int_0^{\pi} [\dots]\, d\varphi .

   The reflection :math:`y \to -y` maps the pencil :math:`\varphi` to
   :math:`-\varphi` and leaves the meridian moments unchanged, hence the
   integral over half of the azimuth.

4. **Map of the azimuth** (:func:`azimuth_map`). The angle of the pencil to
   the centre is

   .. math::
       \cos\theta(\varphi) = \hat d\cdot\hat h
       = h_x \sin\theta_c \cos\varphi + h_z \cos\theta_c .

   At :math:`\varphi = 0` it is :math:`\cos(\gamma - \theta_c)`; expanding
   both sides to the second order,

   .. math::
       \theta^2(\varphi) \approx (\gamma - \theta_c)^2 + k^2\varphi^2,
       \qquad k^2 = h_x \sin\theta_c .

   The moments of a pencil change over :math:`\theta \sim \alpha`, the
   angular radius of the sphere, around the closest approach
   :math:`\theta(0) = |\gamma - \theta_c|`. In :math:`\varphi` this is the
   width

   .. math::
       s = \frac{\sqrt{(\gamma - \theta_c)^2 + \alpha^2}}{k},

   (for a cone that passes through the centre, :math:`\theta = \alpha` at
   :math:`\varphi = s`). The substitution :math:`\varphi = s\sinh w`,
   :math:`d\varphi = s\cosh w\,dw`, is linear in :math:`w` for
   :math:`\varphi \ll s` and logarithmic beyond, so equal panels in
   :math:`w` resolve the peak and cover the rest of the cone; :math:`w` runs from 0 to
   :math:`w_{max} = \operatorname{asinh}(\pi/s)`. For :math:`k = 0` (the
   centre on the track axis, or :math:`\theta_c = 0`) :math:`\theta` does not
   depend on :math:`\varphi` and :math:`s = \pi`. The result does not depend
   on :math:`s`; it sets where the nodes are.

   The tables have two branches, pencils that cross the sphere
   (:math:`\theta \le \alpha`) and pencils that miss it. The integral is cut
   at the tangent pencil :math:`\theta(\varphi_t) = \alpha`:

   .. math::
       \cos\varphi_t = \frac{\sqrt{1 - R^2/r^2} - h_z\cos\theta_c}{k^2},
       \qquad w_t = \operatorname{asinh}(\varphi_t/s),

   when :math:`|\cos\varphi_t| < 1`. Each of the intervals
   :math:`[0, w_t]` and :math:`[w_t, w_{max}]` is divided into equal panels
   no wider than ``panel_width`` with the Gauss-Legendre nodes ``gx`` in
   each.

5. **Frame of the pencil** (:func:`pencil_frame`). The tables are written in
   the frame :math:`(\hat e, \hat f, \hat d)` of the pencil:

   .. math::
       \hat e = \frac{\hat h - (\hat h\cdot\hat d)\,\hat d}
                     {|\hat h - (\hat h\cdot\hat d)\,\hat d|},
       \qquad \hat f = \hat d\times\hat e ,

   so that the centre of the sphere lies in the plane :math:`(\hat e, \hat d)`
   and :math:`\theta` is the angle between :math:`\hat d` and :math:`\hat h`.
   The axes of the track frame have the components
   :math:`X = (\hat x\cdot\hat e,\ \hat x\cdot\hat f,\ \hat x\cdot\hat d)` and
   :math:`Z = (\hat z\cdot\hat e,\ \hat z\cdot\hat f,\ \hat z\cdot\hat d)`.

6. **Moments of the pencil** (:func:`interpolate_pencil_moments`,
   :func:`expand_meridian_moments`): the ten :math:`q_m(r, \theta)` from the
   tables, completed to the twenty cubic moments in the frame of the pencil.

7. **Projection** (:func:`add_projected_moments`): the moments along
   :math:`\hat x` and :math:`\hat z`, for example
   :math:`\langle u_x u_z\rangle = \sum_{ij} X_i Z_j \langle u_i u_j\rangle`,
   are added to :math:`M_m` with the weight
   :math:`W_b\, s\cosh w\, \Delta w\, g_n/(2\pi)` of the node (:math:`g_n` the
   Gauss weight on :math:`[-1, 1]`, :math:`\Delta w` the panel).

A point at or inside the innermost radius of the tables gets zeros: the
exterior tables do not describe it, and the preview treats such OMs with its
near-source guard.

The tables and the preview are described in ``docs/muon-preview.md`` and
``docs/order1.md``.
"""
import math

import numpy as np
from .._jit import njit

from .._receiver_first_lookup import atlas_cell
from .._receiver_acceptance_moments import second_moment, third_moment

#: Meridian moments of a pencil: 1, x, z, xx, xz, zz, xxx, xxz, xzz, zzz.
N_MERIDIAN_MOMENTS = 10

#: All monomials of a direction up to degree 3: 1 + 3 + 6 + 10.
N_CUBIC_MOMENTS = 20


@njit(cache=True, nogil=True)
def cone_first_moments(
    rho: float, z: np.ndarray, beta: float, R: float, g: float,
    log_r: np.ndarray, hit: np.ndarray, miss: np.ndarray, mu: np.ndarray,
    ms: np.ndarray, speed: np.ndarray, s0: np.ndarray, s2: np.ndarray,
    phase: np.ndarray, gx: np.ndarray, gw: np.ndarray, panel_width: float,
) -> np.ndarray:
    r"""Stationary order-1 arrival moments of a Cherenkov cone, integrated over its azimuth.

    .. math::
        M_m(\rho, z) = \sum_b \Big(s_0 - \frac{s_2}{\beta^2}\Big)
        \frac{\mu_s e^{-\mu_t (r - R)}}{r}\;
        \frac{1}{\pi}\int_0^{\pi}
        \big[q(r, \theta(\varphi)) \text{ in the track frame}\big]_m\, d\varphi ,

    the seven steps of the module docstring. Half of the azimuth is integrated
    (reflection :math:`y \to -y`) in the coordinate
    :math:`\varphi = s\sinh w`, cut at the pencil tangent to the sphere, where
    the tables change branch.

    Parameters
    ----------
    rho : float
        Distance :math:`\rho` of the sphere centre from the track axis, m.
    z : (N,) array
        Coordinates :math:`z` of the centre along the track, relative to the
        emission point, m.
    beta : float
        Speed of the source over :math:`c`.
    R : float
        Radius of the glass sphere, m.
    g : float
        Asymmetry of the Henyey-Greenstein phase function.
    log_r : (I,) array
        :math:`\ln r` of the radial rows of the tables, :math:`r` in m.
    hit, miss : (B, I, J, 10) arrays
        Meridian moments of the pencils that cross and that miss the sphere,
        per band, radial row and angular row.
    mu, ms : (B,) arrays
        Extinction :math:`\mu_t` and scattering :math:`\mu_s` of the bands, 1/m.
    speed : (B,) array
        Group speed of the bands, m/ns.
    s0, s2 : (B,) arrays
        Weights :math:`s_0`, :math:`s_2` of the two Cherenkov fields.
    phase : (B,) array
        Phase refractive index :math:`n_b`.
    gx, gw : (G,) arrays
        Gauss-Legendre nodes and weights on :math:`[-1, 1]`.
    panel_width : float
        Largest width of a panel in :math:`w`.

    Returns
    -------
    (N, 10) array
        :math:`M_m` in the track meridian: columns
        :math:`\langle 1\rangle, \langle u_x\rangle, \langle u_z\rangle,
        \langle u_x^2\rangle, \langle u_x u_z\rangle, \langle u_z^2\rangle,
        \langle u_x^3\rangle, \langle u_x^2 u_z\rangle,
        \langle u_x u_z^2\rangle, \langle u_z^3\rangle`,
        in the unit of :math:`s_0` per m\ :sup:`2`. A row with :math:`r` at
        or below the innermost radius of the tables is zero and needs the
        near-source guard of the preview.

    Raises
    ------
    ValueError
        A point beyond the outermost radius of the tables.

    Notes
    -----
    Limits. Below the threshold, :math:`\beta n_b \le 1`, a band emits no
    light and is skipped. A band with :math:`W_b = 0` is skipped.

    Example
    -------
    One band with :math:`n = 1.35` and a source with :math:`\beta = 0.7`:
    :math:`\beta n = 0.945 < 1`, no Cherenkov light.

    >>> tables = np.ones((1, 2, 2, 10))
    >>> one = np.ones(1)
    >>> gx, gw = np.polynomial.legendre.leggauss(4)
    >>> optics = (0.05 * one, 0.03 * one, 0.22 * one, one, one / 1.35**2, 1.35 * one)
    >>> cone_first_moments(1.0, np.array([2.0]), 0.7, 0.2, 0.9, np.log(np.array([1.0, 10.0])),
    ...                    tables, tables, *optics, gx, gw, 0.5)
    array([[0., 0., 0., 0., 0., 0., 0., 0., 0., 0.]])

    Tables with :math:`q_0 = 1` everywhere give :math:`M_0 = W_b`, because
    :math:`(1/\pi)\int_0^\pi d\varphi = 1`. For :math:`\beta = 1`:
    :math:`W = (1 - 1/1.35^2) \cdot 0.03\, e^{-0.05(\sqrt 5 - 0.2)}/\sqrt 5 = 0.005469`.

    >>> moments = cone_first_moments(1.0, np.array([2.0]), 1.0, 0.2, 0.9, np.log(np.array([1.0, 10.0])),
    ...                              tables, tables, *optics, gx, gw, 0.5)
    >>> round(float(moments[0, 0]), 6)
    0.005469
    """
    result = np.zeros((len(z), N_MERIDIAN_MOMENTS))
    raw = np.zeros(N_CUBIC_MOMENTS)
    q = np.empty(N_MERIDIAN_MOMENTS)
    for iz in range(len(z)):
        # 1. the point: r, unit vector h to the centre, its polar angle, angular radius of the sphere
        r, h_x, h_z, gamma, alpha = point_geometry(rho, z[iz], R)
        # The interior is outside this exterior kernel's domain. These cells
        # must force detailed evaluation through the preview's near-source guard.
        if r <= math.exp(log_r[0]):
            continue
        if r > math.exp(log_r[-1]):
            raise ValueError('preview point outside prepared Q1 range')
        for band in range(len(mu)):
            # Cherenkov threshold: beta n > 1
            if beta * phase[band] <= 1:
                continue
            cos_theta_c = 1 / (beta * phase[band])
            sin_theta_c = math.sqrt(1 - cos_theta_c * cos_theta_c)

            # 2. light of the band times the scale of the order-1 charge
            W = band_weight(beta, r, R, mu[band], ms[band], s0[band], s2[band])
            if W == 0:
                continue

            # 4. phi = s sinh(w); w = 0 .. w_tangent .. w_max
            s, w_tangent, w_max = azimuth_map(r, h_x, h_z, gamma, alpha, R,
                                              cos_theta_c, sin_theta_c)
            breaks = np.array([0., w_tangent, w_max])
            for interval in range(2):
                low, high = breaks[interval], breaks[interval + 1]
                if high <= low:
                    continue
                panels = max(1, int(math.ceil((high - low) / panel_width)))
                for p in range(panels):
                    a = low + (high - low) * p / panels
                    b = low + (high - low) * (p + 1) / panels
                    for n in range(len(gx)):
                        # 3. node of (1/pi) int_0^pi dphi, with dphi = s cosh(w) dw
                        w = (a + b) / 2 + (b - a) / 2 * gx[n]
                        phi = s * math.sinh(w)
                        weight = W * s * math.cosh(w) * (b - a) / 2 * gw[n] / math.pi

                        # 5. the pencil d(phi), its angle to the centre and its frame
                        theta, X, Z = pencil_frame(phi, h_x, h_z, cos_theta_c, sin_theta_c)

                        # 6. moments of this pencil in its own frame
                        interpolate_pencil_moments(
                            radius=r, theta=theta, R=R, log_r=log_r, hit=hit,
                            miss=miss, g=g, speed=speed, band=band, q=q,
                        )
                        expand_meridian_moments(q, raw)

                        # 7. their projection on the track frame
                        add_projected_moments(result[iz], weight, q, raw, X, Z)
    return result


@njit(cache=True, inline="always")
def point_geometry(rho: float, z: float, R: float) -> tuple:
    r"""Distance, direction and angular size of the sphere seen from the emission point (step 1).

    .. math::
        r = \sqrt{\rho^2 + z^2},\quad \hat h = (\rho/r,\ 0,\ z/r),\quad
        \gamma = \operatorname{atan2}(\rho, z),\quad \alpha = \arcsin(R/r) .

    Parameters
    ----------
    rho, z : float
        Cylindrical coordinates of the sphere centre, m.
    R : float
        Radius of the sphere, m; :math:`R \le r`.

    Returns
    -------
    r, h_x, h_z, gamma, alpha : float
        m, 1, 1, rad, rad.

    Example
    -------
    The 3-4-5 triangle; a sphere of 2.5 m at 5 m has the angular radius
    :math:`\arcsin(1/2) = 30^\circ`:

    >>> r, h_x, h_z, gamma, alpha = point_geometry(3.0, 4.0, 2.5)
    >>> r, round(h_x, 12), round(h_z, 12), round(math.degrees(alpha), 9)
    (5.0, 0.6, 0.8, 30.0)
    """
    r = math.hypot(rho, z)
    h_x = rho / r
    h_z = z / r
    gamma = math.atan2(rho, z)
    alpha = math.asin(R / r)
    return r, h_x, h_z, gamma, alpha


@njit(cache=True, inline="always")
def band_weight(beta: float, r: float, R: float, mu_t: float, mu_s: float,
                s_0: float, s_2: float) -> float:
    r"""Cherenkov light of a band times the scale of the order-1 charge (step 2).

    .. math::
        W = \Big(s_0 - \frac{s_2}{\beta^2}\Big)\,
            \frac{\mu_s\, e^{-\mu_t (r - R)}}{r} .

    Parameters
    ----------
    beta : float
        Speed of the source over :math:`c`.
    r, R : float
        Distance to the sphere centre and radius of the sphere, m.
    mu_t, mu_s : float
        Extinction and scattering of the band, 1/m.
    s_0, s_2 : float
        :math:`\int dN` and :math:`\int dN/n^2` over the band.

    Returns
    -------
    float
        In the unit of :math:`s_0` per m\ :sup:`2`.

    Example
    -------
    At the surface of the sphere, without the :math:`1/n^2` field:
    :math:`W = s_0\mu_s/R = 2 \cdot 0.03/0.2 = 0.3`.

    >>> round(band_weight(1.0, 0.2, 0.2, 0.05, 0.03, 2.0, 0.0), 12)
    0.3
    """
    return (s_0 - s_2 / (beta * beta)) * mu_s * math.exp(-mu_t * (r - R)) / r


@njit(cache=True, inline="always")
def azimuth_map(r: float, h_x: float, h_z: float, gamma: float, alpha: float, R: float,
                cos_theta_c: float, sin_theta_c: float) -> tuple:
    r"""Width of the map :math:`\varphi = s\sinh w` and its limits in :math:`w` (step 4).

    .. math::
        k = \sqrt{h_x\sin\theta_c},\qquad
        s = \frac{\sqrt{(\gamma - \theta_c)^2 + \alpha^2}}{k},\qquad
        w_{max} = \operatorname{asinh}\frac{\pi}{s},

    and the tangent pencil, :math:`\theta(\varphi_t) = \alpha`, that is
    :math:`h_x\sin\theta_c\cos\varphi_t + h_z\cos\theta_c = \sqrt{1 - R^2/r^2}`:

    .. math::
        \cos\varphi_t = \frac{\sqrt{(1 - R/r)(1 + R/r)} - h_z\cos\theta_c}{k^2},
        \qquad w_t = \operatorname{asinh}\frac{\varphi_t}{s} .

    Parameters
    ----------
    r : float
        Distance to the sphere centre, m.
    h_x, h_z : float
        Unit vector to the centre.
    gamma, alpha : float
        Polar angle of the centre and angular radius of the sphere, rad.
    R : float
        Radius of the sphere, m.
    cos_theta_c, sin_theta_c : float
        Cherenkov angle of the band.

    Returns
    -------
    s, w_tangent, w_max : float
        Width of the map (rad) and the limits in :math:`w`. ``w_tangent`` is
        0 when no pencil of the cone is tangent to the sphere
        (:math:`|\cos\varphi_t| \ge 1`: the whole cone crosses or the whole
        cone misses), and the integral then has one interval.

    Notes
    -----
    Special point :math:`k = 0` (centre on the track axis, or
    :math:`\theta_c = 0`): :math:`\theta` does not depend on :math:`\varphi`,
    the width is set to :math:`s = \pi` and there is no tangent pencil.

    Example
    -------
    A centre on the track axis: :math:`s = \pi`,
    :math:`w_{max} = \operatorname{asinh}(1) = \ln(1 + \sqrt 2) = 0.881374`.

    >>> s, w_tangent, w_max = azimuth_map(5.0, 0.0, 1.0, 0.0, 0.1, 0.5, 0.74, 0.6726)
    >>> round(s, 6), w_tangent, round(w_max, 6)
    (3.141593, 0.0, 0.881374)
    """
    k = math.sqrt(max(0., h_x * sin_theta_c))
    gap = abs(gamma - math.acos(cos_theta_c))
    s = math.sqrt(gap * gap + alpha * alpha) / k if k > 0 else math.pi
    w_max = math.asinh(math.pi / s)
    w_tangent = 0.
    if k > 0:
        cos_phi_t = (math.sqrt((1 - R / r) * (1 + R / r)) - h_z * cos_theta_c) / (k * k)
        if -1 < cos_phi_t < 1:
            w_tangent = math.asinh(math.acos(cos_phi_t) / s)
    return s, w_tangent, w_max


@njit(cache=True, inline="always")
def pencil_frame(phi: float, h_x: float, h_z: float,
                 cos_theta_c: float, sin_theta_c: float) -> tuple:
    r"""Angle of the pencil :math:`\hat d(\varphi)` to the centre and the track axes in its frame (step 5).

    .. math::
        \hat d = (\sin\theta_c\cos\varphi,\ \sin\theta_c\sin\varphi,\ \cos\theta_c),
        \quad \cos\theta = \hat h\cdot\hat d,
        \quad \vec e = \hat h - \cos\theta\,\hat d,
        \quad \sin\theta = |\vec e|,
        \quad \hat e = \vec e/\sin\theta,
        \quad \hat f = \hat d\times\hat e .

    Parameters
    ----------
    phi : float
        Azimuth of the pencil on the cone, rad.
    h_x, h_z : float
        Unit vector to the sphere centre, :math:`(h_x, 0, h_z)`.
    cos_theta_c, sin_theta_c : float
        Cherenkov angle of the band.

    Returns
    -------
    theta : float
        Angle between the pencil and the direction of the centre, rad.
    X, Z : (3,) arrays
        :math:`(\hat x\cdot\hat e, \hat x\cdot\hat f, \hat x\cdot\hat d)` and
        :math:`(\hat z\cdot\hat e, \hat z\cdot\hat f, \hat z\cdot\hat d)`.

    Notes
    -----
    Special point :math:`\sin\theta = 0` (the pencil aimed at the centre): any
    :math:`\hat e \perp \hat d` serves, because the moments of such a pencil
    are symmetric about :math:`\hat d`. The code takes
    :math:`\hat e = (\cos\theta_c, 0, -\sin\theta_c)`, which is
    :math:`\hat d(0)` turned by :math:`90^\circ` in the meridian.

    Example
    -------
    A cone of :math:`\theta_c = 90^\circ`, the pencil along :math:`\hat x`,
    the centre on the :math:`z` axis: :math:`\theta = 90^\circ`,
    :math:`\hat e = \hat z`, :math:`\hat f = \hat x\times\hat z = -\hat y`.

    >>> theta, X, Z = pencil_frame(0.0, 0.0, 1.0, 0.0, 1.0)
    >>> round(math.degrees(theta), 9), X + 0.0, Z + 0.0
    (90.0, array([0., 0., 1.]), array([1., 0., 0.]))
    """
    d_x = sin_theta_c * math.cos(phi)
    d_y = sin_theta_c * math.sin(phi)
    d_z = cos_theta_c
    cosine = min(1., max(-1., h_x * d_x + h_z * d_z))
    e_x = h_x - cosine * d_x
    e_y = -cosine * d_y
    e_z = h_z - cosine * d_z
    sine = math.sqrt(e_x * e_x + e_y * e_y + e_z * e_z)
    theta = math.atan2(sine, cosine)
    if sine > 0:
        e_x /= sine
        e_y /= sine
        e_z /= sine
    else:
        e_x = cos_theta_c
        e_y = 0.
        e_z = -sin_theta_c
    # f = d x e; its x and z components are d_y e_z - d_z e_y and d_x e_y - d_y e_x
    X = np.array([e_x, d_y * e_z - d_z * e_y, d_x])
    Z = np.array([e_z, d_x * e_y - d_y * e_x, d_z])
    return theta, X, Z


@njit(cache=True, inline="always")
def add_projected_moments(row: np.ndarray, weight: float, q: np.ndarray, raw: np.ndarray,
                          X: np.ndarray, Z: np.ndarray) -> None:
    r"""Add the moments of one pencil, projected on the track axes, to the sums of a point (step 7).

    With :math:`u_x = X\cdot u'` and :math:`u_z = Z\cdot u'` (:math:`u'` the
    arrival direction in the frame of the pencil), the moments are
    :math:`\langle u_x\rangle = X_e\langle u'_e\rangle + X_d\langle u'_d\rangle`
    (the moment along :math:`\hat f` vanishes by symmetry),
    :math:`\langle u_x u_z\rangle = \sum_{ij} X_i Z_j\langle u'_i u'_j\rangle`,
    and so on to the third degree.

    Parameters
    ----------
    row : (10,) array
        Sums :math:`M_m` of the point, updated in place.
    weight : float
        Weight of the node.
    q : (10,) array
        Meridian moments of the pencil in its frame.
    raw : (20,) array
        The same moments completed by :func:`expand_meridian_moments`.
    X, Z : (3,) arrays
        Track axes in the frame of the pencil (:func:`pencil_frame`).

    Example
    -------
    Light that arrives along the pencil, :math:`u' = \hat d`, with the pencil
    along the track, :math:`\hat d = \hat z`: only the powers of :math:`u_z`
    are 1.

    >>> q = np.array([1., 0., 1., 0., 0., 1., 0., 0., 0., 1.])
    >>> raw = np.zeros(20)
    >>> expand_meridian_moments(q, raw)
    >>> row = np.zeros(10)
    >>> add_projected_moments(row, 1.0, q, raw, np.array([1., 0., 0.]), np.array([0., 0., 1.]))
    >>> row
    array([1., 0., 1., 0., 0., 1., 0., 0., 0., 1.])
    """
    row[0] += weight * q[0]
    row[1] += weight * (X[0] * q[1] + X[2] * q[2])
    row[2] += weight * (Z[0] * q[1] + Z[2] * q[2])
    row[3] += weight * second_moment(raw, X, X)
    row[4] += weight * second_moment(raw, X, Z)
    row[5] += weight * second_moment(raw, Z, Z)
    row[6] += weight * third_moment(raw, X, X, X)
    row[7] += weight * third_moment(raw, X, X, Z)
    row[8] += weight * third_moment(raw, X, Z, Z)
    row[9] += weight * third_moment(raw, Z, Z, Z)


@njit(cache=True, inline="always")
def interpolate_pencil_moments(radius: float, theta: float, R: float,
                               log_r: np.ndarray, hit: np.ndarray,
                               miss: np.ndarray, g: float, speed: np.ndarray,
                               band: int, q: np.ndarray) -> None:
    r"""Meridian moments :math:`q_m(r, \theta)` of a unit pencil, bilinear in the tables (step 6).

    The cell :math:`(i, j)` and the fractions :math:`f_r`, :math:`f_a` towards
    the next radial and angular rows come from
    :func:`lighthit._receiver_first_lookup.atlas_cell`: the radial coordinate
    is :math:`\ln r`; a pencil with :math:`\theta \le \arcsin(R/r)` crosses
    the sphere and is read from ``hit``, any other from ``miss``, each branch
    on its own angular coordinate. With :math:`T` the table of the branch and
    the band,

    .. math::
        q_m = (1 - f_r)\big[(1 - f_a)\,T_{i,j,m} + f_a\,T_{i,j+1,m}\big]
              + f_r\big[(1 - f_a)\,T_{i+1,j,m} + f_a\,T_{i+1,j+1,m}\big] .

    Parameters
    ----------
    radius : float
        Distance :math:`r` from the emission point to the sphere centre, m.
    theta : float
        Angle between the pencil and the direction of the centre, rad.
    R : float
        Radius of the sphere, m.
    log_r : (I,) array
        :math:`\ln r` of the radial rows.
    hit, miss : (B, I, J, 10) arrays
        Tables of the two branches.
    g : float
        Asymmetry of the Henyey-Greenstein phase function.
    speed : (B,) array
        Group speed of the bands, m/ns.
    band : int
        Band :math:`b`.
    q : (10,) array
        Receives the ten moments.

    Example
    -------
    Tables linear in the radial row, 0 at :math:`r = 2` m and 1 at 8 m, read
    at the geometric mean :math:`r = 4` m: :math:`f_r = \ln 2/\ln 4 = 1/2`.

    >>> table = np.zeros((1, 2, 2, 10))
    >>> table[0, 1] = 1.0
    >>> q = np.empty(10)
    >>> interpolate_pencil_moments(4.0, 0.0, 0.2, np.log(np.array([2.0, 8.0])), table, table,
    ...                            0.9, np.array([0.22]), 0, q)
    >>> q.round(12)
    array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5])
    """
    cell = atlas_cell(radius, theta, R, log_r, hit.shape[2], miss.shape[2], g, speed[band])
    i, j = cell.i, cell.j
    fr, fa = cell.radial_fraction, cell.angular_fraction
    table = hit if cell.hit else miss
    for moment in range(N_MERIDIAN_MOMENTS):
        q[moment] = ((1 - fr) * ((1 - fa) * table[band, i, j, moment] + fa * table[band, i, j + 1, moment])
                     + fr * ((1 - fa) * table[band, i + 1, j, moment] + fa * table[band, i + 1, j + 1, moment]))


@njit(cache=True, inline="always")
def expand_meridian_moments(q: np.ndarray, raw: np.ndarray) -> None:
    r"""The twenty cubic moments from the ten meridian moments (step 6).

    The light of a pencil is symmetric under the reflection in its meridian
    plane :math:`y = 0`, so the moments odd in :math:`u_y` are zero. The three
    moments with :math:`u_y^2` follow from the unit length of the arrival
    direction, :math:`u_x^2 + u_y^2 + u_z^2 = 1`:

    .. math::
        \langle u_y^2\rangle = \langle 1\rangle - \langle u_x^2\rangle - \langle u_z^2\rangle,\quad
        \langle u_x u_y^2\rangle = \langle u_x\rangle - \langle u_x^3\rangle - \langle u_x u_z^2\rangle,\quad
        \langle u_z u_y^2\rangle = \langle u_z\rangle - \langle u_x^2 u_z\rangle - \langle u_z^3\rangle .

    Layouts (module docstring): ``q`` = 1, x, z, xx, xz, zz, xxx, xxz, xzz,
    zzz; ``raw`` = 1; x, y, z; xx, xy, xz, yy, yz, zz; xxx, xxy, xxz, xyy,
    xyz, xzz, yyy, yyz, yzz, zzz.

    Parameters
    ----------
    q : (10,) array
        Meridian moments.
    raw : (20,) array
        Receives the even entries. The seven entries odd in :math:`y`
        (2, 5, 8, 11, 14, 16, 18) are not written: the caller keeps them zero.

    Examples
    --------
    A ray in the positive x direction has zero transverse variance.

    >>> raw = np.zeros(20)
    >>> expand_meridian_moments(np.array([1., 1., 0., 1., 0., 0., 1., 0., 0., 0.]), raw)
    >>> float(raw[7])
    0.0
    """
    raw[0] = q[0]                    # 1
    raw[1] = q[1]                    # x
    raw[3] = q[2]                    # z
    raw[4] = q[3]                    # xx
    raw[6] = q[4]                    # xz
    raw[7] = q[0] - q[3] - q[5]      # yy = 1 - xx - zz
    raw[9] = q[5]                    # zz
    raw[10] = q[6]                   # xxx
    raw[12] = q[7]                   # xxz
    raw[13] = q[1] - q[6] - q[8]     # xyy = x - xxx - xzz
    raw[15] = q[8]                   # xzz
    raw[17] = q[2] - q[7] - q[9]     # zyy = z - xxz - zzz
    raw[19] = q[9]                   # zzz
