r"""Monte Carlo reference for the light of two and more scatterings at a glass sphere.

Why
---
The preview tables of a muon track hold the light of scattering orders
:math:`\ge 2` that first enters the glass sphere of an optical module (OM).
Where the spectral solution of the transport equation gives a value that is
not physical, the table builder (``tools/tables/build_surface_preview.py``)
needs an independent estimate. This module gives one as a sum over photon
paths in which every term is positive, so the estimate cannot be negative,
and it comes with its statistical error. No expansion in angular harmonics
and no fit enter it.

The method follows the photon through its first :math:`n \ge 1` collisions
(the *prefix*) and takes the rest, one more scattering followed by the first
entry into the glass, from the first-entry tables of order 1 (the *tail*).
The estimate therefore covers the orders :math:`n + 1 \ge 2`.

Notation
--------
The emission point is the origin, the track runs along :math:`\hat z`; the
centre of the sphere is at :math:`\vec c = (\rho, 0, z)`.

=========================  ============================  ==========================================
symbol                     code                          meaning
=========================  ============================  ==========================================
:math:`\rho,\ z`           ``rho``, ``z``                cylindrical coordinates of the centre, m
:math:`R`                  ``R``                         radius of the glass sphere, m
:math:`\mu_t,\ \mu_s`      ``mu[band]``, ``ms[band]``    extinction and scattering of a band, 1/m
:math:`\varpi`             ``albedo``                    :math:`\mu_s/\mu_t`, survival of a collision
:math:`g`                  ``g``                         Henyey-Greenstein asymmetry
:math:`\cos\theta_c`       ``cones[band]``               cosine of the Cherenkov angle of a band
:math:`\varphi`            ``phi``                       azimuth of the emission on the cone, rad
:math:`w_b`                ``source_weights[band]``      light emitted in band :math:`b`
:math:`n`                  ``count``                     collisions of the prefix, :math:`n \ge 1`
:math:`p`                  ``proposal``                  parameter of the distribution of :math:`n`
:math:`P(n)`               ``probability``               :math:`(1 - p)\,p^{n-1}`
:math:`\tau_k`             ``flights[k]``                optical depth of flight :math:`k`
:math:`\vec x_k`           ``path[k]``                   collision :math:`k` (:math:`\vec x_0 = 0`)
:math:`\hat s_k`           ``directions[k]``             direction after collision :math:`k`
:math:`T_m`                ``tail``                      ten order-1 moments of a pencil
=========================  ============================  ==========================================

The ten moments are those of :mod:`lighthit.muon._surface_preview`: the
light-weighted monomials :math:`1, u_x, u_z, u_x^2, u_x u_z, u_z^2, u_x^3,
u_x^2 u_z, u_x u_z^2, u_z^3` of the arrival direction :math:`\hat u` in the
frame of the track.

Method
------
For each of :math:`N` samples:

1. **Sphere centre** (:func:`sample_point_in_cell`): uniform over the cell
   :math:`[\rho_0, \rho_1] \times [z_0, z_1]` with the weight of the ring,
   :math:`\rho\,d\rho\,dz`, that is uniform in :math:`\rho^2` and in :math:`z`.

2. **Number of collisions** (:func:`sample_prefix_order`):
   :math:`P(n) = (1 - p)\,p^{n-1}`, :math:`n = 1, 2, \dots`, without an
   upper limit.

3. **Prefix in optical depth** (:func:`sample_prefix`): :math:`n` flights
   with :math:`\tau_k` from :math:`e^{-\tau}`, each followed by a
   Henyey-Greenstein scattering; the photon starts along :math:`+\hat z`.
   One prefix serves all bands: in band :math:`b` the lengths are
   :math:`\tau_k/\mu_t`.

4. **Emission on the cone** (:func:`rotate_onto_cone`): the prefix is turned
   so that its first direction is
   :math:`(\sin\theta_c\cos\varphi, \sin\theta_c\sin\varphi, \cos\theta_c)`
   with a uniform :math:`\varphi`.

5. **First entry** (:func:`prefix_enters_glass`): a prefix one of whose
   flights crosses the sphere contributes zero. That light entered the glass
   at a lower order; only the *first* entry is counted.

6. **Tail** (``evaluate``, in production :func:`first_tail`): the order-1
   moments :math:`T_m` of the pencil that leaves the last collision
   :math:`\vec x_n` along :math:`\hat s_n`.

7. **Weight**. The flights were drawn from the extinction law
   :math:`\mu_t e^{-\mu_t \ell}\,d\ell`; the density of *scatterings* is
   :math:`\mu_s e^{-\mu_t \ell}\,d\ell`, the ratio is :math:`\varpi` per
   collision. With the probability of the drawn :math:`n` divided out,

   .. math::
       \hat M_m = \sum_b w_b\,\frac{\varpi_b^{\,n}}{P(n)}\,
                  T_m(\vec c - \vec x_n,\ \hat s_n) ,

   whose mean over the samples is the sum over all :math:`n \ge 1`.

8. **Mean and error** (:func:`mean_and_standard_error`).

The variance of step 7 is finite when
:math:`\sum_n \varpi^{2n}/P(n) \propto \sum_n (\varpi^2/p)^n` converges, that
is for :math:`p > \varpi^2`.

Use: ``tools/tables/build_surface_preview.py``; the tables are described in
``docs/muon-preview.md``.
"""
import math
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
from .._jit import njit

from .._phase_function_numba import PhaseTable, scattered_cosine
from ._surface_preview import (N_CUBIC_MOMENTS, N_MERIDIAN_MOMENTS, add_projected_moments,
                               expand_meridian_moments, interpolate_pencil_moments)

#: Below this :math:`|g|` the scattering is drawn isotropic: the inverse of
#: the Henyey-Greenstein distribution divides by :math:`2g`.
ISOTROPIC_G = 1e-12

#: A direction with :math:`|s_z|` below this takes its first perpendicular
#: axis from :math:`\hat z\times\hat s`, any other from
#: :math:`\hat x\times\hat s` (:func:`perpendicular_axes`). Any value
#: strictly between 0 and 1 serves; with 0.9 the first cross product is never
#: shorter than :math:`\sqrt{1 - 0.9^2} = 0.44` and the second never shorter
#: than 0.9.
NEAR_Z_AXIS = .9


class MomentEstimate(NamedTuple):
    """Monte Carlo estimate of the ten moments (:func:`positive_multiple_cell`).

    Attributes
    ----------
    mean : (10,) array
        Sample means in the track meridian.
    standard_error : (10,) array
        Their standard errors.
    """
    mean: np.ndarray
    standard_error: np.ndarray


class Prefix(NamedTuple):
    r"""The first collisions of one photon, in optical depth (:func:`sample_prefix`).

    Attributes
    ----------
    path : (n + 1, 3) array
        Emission point :math:`\vec x_0 = 0` and the collisions
        :math:`\vec x_1 \dots \vec x_n`.
    directions : (n + 1, 3) array
        :math:`\hat s_0 = \hat z` and the directions after each collision.
    flights : (n,) array
        Optical depths :math:`\tau_k` of the flights.
    """
    path: np.ndarray
    directions: np.ndarray
    flights: np.ndarray


@njit(cache=True, nogil=True)
def positive_multiple_cell(
    samples: int, seed: int, rho_bounds: np.ndarray, z_bounds: np.ndarray,
    R: float, g: float, mu: np.ndarray, ms: np.ndarray, source_weights: np.ndarray,
    cones: np.ndarray, evaluate: Callable, arguments: tuple, proposal: float = .5,
    fixed_prefix: int = 0, radial_high: float = np.inf, table: PhaseTable | None = None,
) -> MomentEstimate:
    r"""Light of the orders :math:`\ge 2` at a glass sphere, averaged over a cell of its position.

    .. math::
        \langle M_m\rangle = \frac 1N \sum_{\text{samples}}\ \sum_b
        w_b\,\frac{\varpi_b^{\,n}}{P(n)}\,T_m(\vec c - \vec x_n,\ \hat s_n),
        \qquad \varpi_b = \frac{\mu_{s,b}}{\mu_{t,b}},

    the eight steps of the module docstring. A sample whose prefix enters the
    glass gives zero for that band.

    Parameters
    ----------
    samples : int
        Number :math:`N` of samples, at least 2.
    seed : int
        Seed of the random numbers; the result is reproducible.
    rho_bounds, z_bounds : (2,) arrays
        Cell of the sphere centre relative to the emission point:
        :math:`\rho` from the track axis and :math:`z` along the track, m.
    R : float
        Radius of the glass sphere, m.
    g : float
        Henyey-Greenstein asymmetry.
    mu, ms : (B,) arrays
        Extinction :math:`\mu_t` and scattering :math:`\mu_s` of the bands, 1/m.
    source_weights : (B,) array
        Light :math:`w_b` emitted in each band.
    cones : (B,) array
        :math:`\cos\theta_c` of each band.
    evaluate : callable
        Tail of step 6, compiled:
        ``evaluate(dx, dy, dz, sx, sy, sz, band, arguments, out)`` writes the
        ten moments :math:`T_m` of the pencil with the direction
        :math:`\hat s` whose origin sees the sphere centre at :math:`\vec d`
        (m) into ``out``. In production :func:`first_tail`.
    arguments : tuple
        Passed to ``evaluate`` unchanged.
    proposal : float
        Parameter :math:`p` of :math:`P(n)`, :math:`0 < p < 1`. The mean does
        not depend on it; the variance is finite for :math:`p > \varpi^2`.
    fixed_prefix : int
        If positive, every prefix has this :math:`n` and :math:`P = 1`: the
        result is the single order :math:`n + 1`.
    radial_high : float
        Samples with the centre farther than this from the emission point,
        m, contribute zero and still count in the mean.
    table : lighthit._phase_function_numba.PhaseTable or None
        Another phase function (:meth:`lighthit.phase_functions.PhaseFunction.kernel`);
        None for Henyey-Greenstein with ``g``.

    Returns
    -------
    MomentEstimate
        ``mean`` and ``standard_error``, (10,) arrays, in the unit of
        :math:`w_b` times that of :math:`T`.

    Notes
    -----
    A cell can straddle the glass. Emission at or inside the sphere has
    no first entry from water and contributes zero to the cell average.

    Example
    -------
    Without glass (:math:`R = 0`) and with a tail that is 1 for every pencil,
    order :math:`n + 1` contributes :math:`\varpi^n`. For :math:`n = 2` and
    :math:`\varpi = 0.2/1 = 0.2` every sample gives exactly 0.04:

    >>> @njit
    ... def unit_tail(dx, dy, dz, sx, sy, sz, band, arguments, out):
    ...     out[:] = 0.0
    ...     out[0] = 1.0
    >>> one = np.ones(1)
    >>> estimate = positive_multiple_cell(100, 1, np.array([1.0, 1.0]), np.array([3.0, 3.0]), 0.0, 0.9,
    ...                                   one, 0.2 * one, one, one, unit_tail, (), fixed_prefix=2)
    >>> round(float(estimate.mean[0]), 12), float(estimate.standard_error[0]) < 1e-9
    (0.04, True)
    """
    np.random.seed(seed)
    total = np.zeros(N_MERIDIAN_MOMENTS)
    square = np.zeros(N_MERIDIAN_MOMENTS)
    tail = np.empty(N_MERIDIAN_MOMENTS)
    for sample in range(samples):
        # 1. centre of the sphere, uniform over the cell in rho^2 and z
        rho, z = sample_point_in_cell(rho_bounds, z_bounds)
        radius = math.hypot(rho, z)
        if radius <= R or radius > radial_high:
            continue

        # 2. number n of collisions and its probability P(n)
        count, probability = sample_prefix_order(proposal, fixed_prefix)

        # 3. the n flights and scatterings, in optical depth, started along +z
        prefix = sample_prefix(count, g, table)

        # 4. azimuth of the emission on the Cherenkov cone
        phi = 2 * math.pi * np.random.random()
        cos_phi = math.cos(phi)
        sin_phi = math.sin(phi)

        value = np.zeros(N_MERIDIAN_MOMENTS)
        for band in range(len(mu)):
            if source_weights[band] == 0 or ms[band] == 0:
                continue
            cos_theta_c = cones[band]
            sin_theta_c = math.sqrt(max(0., 1 - cos_theta_c * cos_theta_c))

            # 5. light that entered the glass during the prefix is of a lower order
            if prefix_enters_glass(prefix, count, rho, z, R, mu[band],
                                   cos_theta_c, sin_theta_c, cos_phi, sin_phi):
                continue

            # 6. order-1 moments of the pencil that leaves the last collision
            x, y, zz = rotate_onto_cone(prefix.path[count, 0], prefix.path[count, 1], prefix.path[count, 2],
                                        cos_theta_c, sin_theta_c, cos_phi, sin_phi)
            sx, sy, sz = rotate_onto_cone(prefix.directions[count, 0], prefix.directions[count, 1],
                                          prefix.directions[count, 2],
                                          cos_theta_c, sin_theta_c, cos_phi, sin_phi)
            evaluate(rho - x / mu[band], -y / mu[band], z - zz / mu[band], sx, sy, sz, band, arguments, tail)

            # 7. w_b albedo^n / P(n)
            albedo = ms[band] / mu[band]
            weight = source_weights[band] * albedo**count / probability
            value += weight * tail
        total += value
        square += value * value

    # 8. mean and its standard error
    mean, standard_error = mean_and_standard_error(total, square, samples)
    return MomentEstimate(mean, standard_error)


# ---------------------------------------------------------------------------
# Steps 1 and 2: where the sphere is and how many collisions precede the tail
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def sample_point_in_cell(rho_bounds: np.ndarray, z_bounds: np.ndarray) -> tuple:
    r"""A point uniform in the volume of a cylindrical cell (step 1).

    The volume element is :math:`2\pi\rho\,d\rho\,dz`, so :math:`\rho^2` and
    :math:`z` are uniform:

    .. math::
        \rho = \sqrt{\rho_0^2 + U_1(\rho_1^2 - \rho_0^2)},\qquad
        z = z_0 + U_2 (z_1 - z_0) .

    Parameters
    ----------
    rho_bounds, z_bounds : (2,) arrays
        Edges of the cell, m.

    Returns
    -------
    rho, z : float
        m.

    Example
    -------
    A cell of zero size is its point:

    >>> sample_point_in_cell(np.array([3.0, 3.0]), np.array([4.0, 4.0]))
    (3.0, 4.0)
    """
    rho = math.sqrt(rho_bounds[0]**2 + np.random.random() * (rho_bounds[1]**2 - rho_bounds[0]**2))
    z = z_bounds[0] + np.random.random() * (z_bounds[1] - z_bounds[0])
    return rho, z


@njit(cache=True, inline='always')
def sample_prefix_order(proposal: float, fixed_prefix: int) -> tuple:
    r"""Number of collisions :math:`n` of the prefix and the probability with which it was drawn (step 2).

    Geometric distribution :math:`P(n) = (1 - p)\,p^{n-1}`, :math:`n \ge 1`.
    Its tail is :math:`P(n > k) = p^k`, so with a uniform :math:`U`

    .. math::
        n = 1 + \Big\lfloor \frac{\ln(1 - U)}{\ln p} \Big\rfloor .

    Parameters
    ----------
    proposal : float
        :math:`p`, in :math:`(0, 1)`.
    fixed_prefix : int
        If positive, :math:`n` is this number, :math:`P = 1` and no random
        number is drawn.

    Returns
    -------
    count : int
        :math:`n`.
    probability : float
        :math:`P(n)`.

    Example
    -------
    >>> sample_prefix_order(0.5, 3)
    (3, 1.0)
    """
    if fixed_prefix > 0:
        return fixed_prefix, 1.
    count = 1 + int(math.log1p(-np.random.random()) / math.log(proposal))
    probability = (1 - proposal) * proposal**(count - 1)
    return count, probability


# ---------------------------------------------------------------------------
# Step 3: the prefix in optical depth
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def henyey_greenstein_cosine(g: float, u: float) -> float:
    r"""Scattering cosine from a uniform number, Henyey-Greenstein distribution.

    .. math::
        \cos\theta = \frac{1}{2g}\left[1 + g^2
        - \left(\frac{1 - g^2}{1 - g + 2gu}\right)^2\right],

    the inverse of the cumulative distribution; :math:`2u - 1` (isotropic) for
    :math:`|g| <` :data:`ISOTROPIC_G`, where the formula divides by
    :math:`2g`.

    Parameters
    ----------
    g : float
        Mean cosine, :math:`-1 < g < 1`.
    u : float
        Uniform number in :math:`[0, 1]`.

    Returns
    -------
    float

    Example
    -------
    The median for :math:`g = 0.9`: the denominator is 1 at :math:`u = 1/2`,
    :math:`\cos\theta = (1.81 - 0.0361)/1.8 = 0.9855`.

    >>> round(henyey_greenstein_cosine(0.9, 0.5), 9), henyey_greenstein_cosine(0.0, 0.25)
    (0.9855, -0.5)
    """
    if abs(g) < ISOTROPIC_G:
        return 2 * u - 1
    return (1 + g * g - ((1 - g * g) / (1 - g + 2 * g * u))**2) / (2 * g)


@njit(cache=True, inline='always')
def perpendicular_axes(x: float, y: float, z: float) -> tuple:
    r"""Two unit vectors :math:`\hat a`, :math:`\hat b` that complete the direction :math:`\hat s = (x, y, z)` to a right-handed frame.

    .. math::
        \vec a = \hat z\times\hat s = (-y, x, 0) \quad (|z| < 0.9), \qquad
        \vec a = \hat x\times\hat s = (0, -z, y) \quad (\text{otherwise}),

    :math:`\hat a = \vec a/|\vec a|`, :math:`\hat b = \hat s\times\hat a`.
    The second form avoids the short vector :math:`(-y, x, 0)` of a direction
    close to :math:`\pm\hat z` (:data:`NEAR_Z_AXIS`).

    Parameters
    ----------
    x, y, z : float
        Unit direction.

    Returns
    -------
    ax, ay, az, bx, by, bz : float

    Example
    -------
    For :math:`\hat s = \hat x`: :math:`\hat a = \hat y`,
    :math:`\hat b = \hat x\times\hat y = \hat z`.

    >>> np.array(perpendicular_axes(1.0, 0.0, 0.0)) + 0.0
    array([0., 1., 0., 0., 0., 1.])
    """
    if abs(z) < NEAR_Z_AXIS:
        ax = -y
        ay = x
        az = 0.
    else:
        ax = 0.
        ay = -z
        az = y
    norm = math.sqrt(ax * ax + ay * ay + az * az)
    ax /= norm
    ay /= norm
    az /= norm
    bx = y * az - z * ay
    by = z * ax - x * az
    bz = x * ay - y * ax
    return ax, ay, az, bx, by, bz


@njit(cache=True, nogil=True)
def sample_prefix(count: int, g: float, table: PhaseTable | None = None) -> Prefix:
    r"""The first ``count`` flights and scatterings of a photon emitted along :math:`+\hat z` (step 3).

    For :math:`k = 0 \dots n - 1`:

    .. math::
        \tau_k = -\ln(1 - U),\qquad
        \vec x_{k+1} = \vec x_k + \tau_k\,\hat s_k,\qquad
        \hat s_{k+1} = \cos\theta\,\hat s_k
        + \sin\theta\,(\cos\psi\,\hat a + \sin\psi\,\hat b),

    with :math:`\cos\theta` from the Henyey-Greenstein distribution
    (:func:`henyey_greenstein_cosine`), :math:`\psi` uniform in
    :math:`[0, 2\pi)` and :math:`\hat a, \hat b` perpendicular to
    :math:`\hat s_k` (:func:`perpendicular_axes`).

    Parameters
    ----------
    count : int
        Number :math:`n` of collisions.
    g : float
        Henyey-Greenstein asymmetry.
    table : lighthit._phase_function_numba.PhaseTable or None
        Another phase function (:meth:`lighthit.phase_functions.PhaseFunction.kernel`);
        None for Henyey-Greenstein with ``g``.

    Returns
    -------
    Prefix
        Path, directions and flights in optical depth. The caller divides the
        lengths by :math:`\mu_t` of each band to get metres.

    Example
    -------
    The first flight is along :math:`+\hat z`, and the directions stay unit
    vectors:

    >>> np.random.seed(3)
    >>> prefix = sample_prefix(2, 0.9)
    >>> bool(prefix.path[1, 2] == prefix.flights[0]), float(prefix.path[1, 0]), float(prefix.path[1, 1])
    (True, 0.0, 0.0)
    >>> np.linalg.norm(prefix.directions, axis=1).round(12)
    array([1., 1., 1.])
    """
    path = np.zeros((count + 1, 3))
    directions = np.zeros((count + 1, 3))
    directions[0, 2] = 1.
    flights = np.empty(count)
    for step in range(count):
        # flight: survival exp(-tau)
        length = -math.log1p(-np.random.random())
        flights[step] = length
        path[step + 1] = path[step] + length * directions[step]

        # scattering: polar angle from the phase function, uniform azimuth
        x, y, zz = directions[step]
        uniform = np.random.random()
        if table is None:
            cos_theta = henyey_greenstein_cosine(g, uniform)
        else:
            cos_theta = scattered_cosine(uniform, table)
        sin_theta = math.sqrt(max(0., 1 - cos_theta * cos_theta))
        psi = 2 * math.pi * np.random.random()
        ax, ay, az, bx, by, bz = perpendicular_axes(x, y, zz)
        cos_psi = math.cos(psi)
        sin_psi = math.sin(psi)
        directions[step + 1, 0] = cos_theta * x + sin_theta * (cos_psi * ax + sin_psi * bx)
        directions[step + 1, 1] = cos_theta * y + sin_theta * (cos_psi * ay + sin_psi * by)
        directions[step + 1, 2] = cos_theta * zz + sin_theta * (cos_psi * az + sin_psi * bz)
    return Prefix(path, directions, flights)


# ---------------------------------------------------------------------------
# Steps 4 and 5: the prefix on the Cherenkov cone and the first entry
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def rotate_onto_cone(x: float, y: float, z: float, cos_theta_c: float, sin_theta_c: float,
                     cos_phi: float, sin_phi: float) -> tuple:
    r"""Turn a vector by the Cherenkov angle about :math:`\hat y`, then by :math:`\varphi` about :math:`\hat z` (step 4).

    .. math::
        R_z(\varphi)\,R_y(\theta_c)
        \begin{pmatrix} x\\ y\\ z \end{pmatrix}
        = \begin{pmatrix}
          x'\cos\varphi - y\sin\varphi\\
          x'\sin\varphi + y\cos\varphi\\
          -x\sin\theta_c + z\cos\theta_c
          \end{pmatrix},
        \qquad x' = x\cos\theta_c + z\sin\theta_c .

    Parameters
    ----------
    x, y, z : float
        Vector in the frame whose :math:`\hat z` is the emission direction.
    cos_theta_c, sin_theta_c : float
        Cherenkov angle.
    cos_phi, sin_phi : float
        Azimuth of the emission on the cone.

    Returns
    -------
    x, y, z : float
        The vector in the frame of the track.

    Example
    -------
    The emission direction :math:`\hat z` goes to
    :math:`(\sin\theta_c\cos\varphi, \sin\theta_c\sin\varphi, \cos\theta_c)`;
    for :math:`\cos\theta_c = 0.6` and :math:`\varphi = 90^\circ`:

    >>> rotate_onto_cone(0.0, 0.0, 1.0, 0.6, 0.8, 0.0, 1.0)
    (0.0, 0.8, 0.6)
    """
    radial = cos_theta_c * x + sin_theta_c * z
    return radial * cos_phi - y * sin_phi, radial * sin_phi + y * cos_phi, -sin_theta_c * x + cos_theta_c * z


@njit(cache=True, inline='always')
def prefix_enters_glass(prefix: Prefix, count: int, rho: float, z: float, R: float, mu_t: float,
                        cos_theta_c: float, sin_theta_c: float, cos_phi: float, sin_phi: float) -> bool:
    r"""Whether one of the flights of the prefix crosses the glass sphere (step 5).

    Flight :math:`k` starts at :math:`\vec p = \vec x_k/\mu_t - \vec c`
    relative to the centre and runs along :math:`\hat s_k` for the length
    :math:`\tau_k/\mu_t`. The sphere :math:`|\vec p + t\,\hat s|^2 = R^2` is

    .. math::
        t^2 + 2\,(\vec p\cdot\hat s)\,t + |\vec p|^2 - R^2 = 0,\qquad
        t_{entry} = -\vec p\cdot\hat s
        - \sqrt{(\vec p\cdot\hat s)^2 - (|\vec p|^2 - R^2)} ,

    and the flight enters when the discriminant is not negative and
    :math:`0 \le t_{entry} \le \tau_k/\mu_t`.

    Parameters
    ----------
    prefix : Prefix
        Path in optical depth, started along :math:`+\hat z`.
    count : int
        Number of flights.
    rho, z : float
        Centre of the sphere :math:`\vec c = (\rho, 0, z)`, m.
    R : float
        Radius of the sphere, m.
    mu_t : float
        Extinction of the band, 1/m.
    cos_theta_c, sin_theta_c, cos_phi, sin_phi : float
        Emission direction on the cone (:func:`rotate_onto_cone`).

    Returns
    -------
    bool

    Notes
    -----
    Special point :math:`R = 0`: a point has no surface to enter, and the
    answer is ``False`` also for a flight aimed exactly at the centre (zero
    discriminant).

    Example
    -------
    A photon emitted along the track (:math:`\theta_c = 0`) flies 5 optical
    depths with :math:`\mu_t = 1`/m. A sphere of 0.5 m centred 3 m ahead is
    entered at 2.5 m; a sphere centred 2 m off the axis is not.

    >>> prefix = Prefix(np.array([[0., 0., 0.], [0., 0., 5.]]),
    ...                 np.array([[0., 0., 1.], [0., 0., 1.]]), np.array([5.]))
    >>> prefix_enters_glass(prefix, 1, 0.0, 3.0, 0.5, 1.0, 1.0, 0.0, 1.0, 0.0)
    True
    >>> prefix_enters_glass(prefix, 1, 2.0, 3.0, 0.5, 1.0, 1.0, 0.0, 1.0, 0.0)
    False
    """
    for step in range(count):
        # start of the flight relative to the centre, m
        x, y, zz = rotate_onto_cone(prefix.path[step, 0], prefix.path[step, 1], prefix.path[step, 2],
                                    cos_theta_c, sin_theta_c, cos_phi, sin_phi)
        x = x / mu_t - rho
        y /= mu_t
        zz = zz / mu_t - z
        sx, sy, sz = rotate_onto_cone(prefix.directions[step, 0], prefix.directions[step, 1],
                                      prefix.directions[step, 2],
                                      cos_theta_c, sin_theta_c, cos_phi, sin_phi)
        # t^2 + 2 (p.s) t + |p|^2 - R^2 = 0
        dot = x * sx + y * sy + zz * sz
        discriminant = dot * dot - (x * x + y * y + zz * zz - R * R)
        if R > 0 and discriminant >= 0:
            entry = -dot - math.sqrt(discriminant)
            if 0 <= entry <= prefix.flights[step] / mu_t:
                return True
    return False


# ---------------------------------------------------------------------------
# Step 6: the tail from the first-entry tables
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def pencil_axes(dx: float, dy: float, dz: float, r: float, sx: float, sy: float, sz: float) -> tuple:
    r"""Angle of a pencil to the sphere centre and the track axes in the frame of the pencil.

    With :math:`\hat h = \vec d/r` the direction to the centre and
    :math:`\hat s` the pencil,

    .. math::
        \cos\theta = \hat h\cdot\hat s,\qquad
        \vec e = \hat h - \cos\theta\,\hat s,\qquad \sin\theta = |\vec e|,
        \qquad \hat e = \vec e/\sin\theta,\qquad \hat f = \hat s\times\hat e ,

    the frame :math:`(\hat e, \hat f, \hat s)` in which the first-entry
    tables are written (:mod:`lighthit.muon._surface_preview`, step 5).

    Parameters
    ----------
    dx, dy, dz : float
        Vector from the origin of the pencil to the sphere centre, m.
    r : float
        Its length, m.
    sx, sy, sz : float
        Unit direction of the pencil.

    Returns
    -------
    theta : float
        Angle between the pencil and the direction of the centre, rad.
    X, Z : (3,) arrays
        :math:`(\hat x\cdot\hat e, \hat x\cdot\hat f, \hat x\cdot\hat s)` and
        :math:`(\hat z\cdot\hat e, \hat z\cdot\hat f, \hat z\cdot\hat s)`.

    Notes
    -----
    Special point :math:`\sin\theta = 0` (the pencil aimed at the centre):
    the moments are symmetric about :math:`\hat s` and any
    :math:`\hat e\perp\hat s` serves. The code takes the part of
    :math:`\hat x` perpendicular to :math:`\hat s`,
    :math:`\hat x - s_x\hat s`, or :math:`\hat y` when
    :math:`\hat s = \pm\hat x`.

    Example
    -------
    A pencil along :math:`\hat z` with the centre on the :math:`x` axis:
    :math:`\theta = 90^\circ`, and the frame of the pencil is the frame of
    the track.

    >>> theta, X, Z = pencil_axes(2.0, 0.0, 0.0, 2.0, 0.0, 0.0, 1.0)
    >>> round(math.degrees(theta), 9), X + 0.0, Z + 0.0
    (90.0, array([1., 0., 0.]), array([0., 0., 1.]))
    """
    cosine = min(1., max(-1., (dx * sx + dy * sy + dz * sz) / r))
    ex = dx / r - cosine * sx
    ey = dy / r - cosine * sy
    ez = dz / r - cosine * sz
    sine = math.sqrt(ex * ex + ey * ey + ez * ez)
    if sine > 0:
        ex /= sine
        ey /= sine
        ez /= sine
    else:
        ex = 1. - sx * sx
        ey = -sx * sy
        ez = -sx * sz
        norm = math.sqrt(ex * ex + ey * ey + ez * ez)
        if norm == 0.:
            ex = 0.
            ey = 1.
            ez = 0.
        else:
            ex /= norm
            ey /= norm
            ez /= norm
    # f = s x e; its x and z components are sy ez - sz ey and sx ey - sy ex
    X = np.array([ex, sy * ez - sz * ey, sx])
    Z = np.array([ez, sx * ey - sy * ex, sz])
    return math.atan2(sine, cosine), X, Z


@njit(cache=True, nogil=True)
def first_tail(
    dx: float, dy: float, dz: float, sx: float, sy: float, sz: float,
    band: int, arguments: tuple, out: np.ndarray,
) -> None:
    r"""Order-1 moments of a pencil outside the glass, from the first-entry tables (step 6).

    .. math::
        T_m = \frac{\mu_s\, e^{-\mu_t (r - R)}}{r}\;
        \big[q(r, \theta) \text{ in the track frame}\big]_m ,
        \qquad r = |\vec d| .

    The tables store the moments of a unit pencil divided by the scale
    :math:`\mu_s e^{-\mu_t(r - R)}/r` (step 5 of
    :mod:`lighthit.receiver_first_rows`):
    :math:`q_m = \frac{r}{\mu_s e^{-\mu_t(r-R)}}\int \mu_s e^{-\mu_t S}\,dF_m(S)`
    with :math:`S` the total path and :math:`F_m` the geometric arrival
    moments. The product restores
    :math:`T_m = \int \mu_s e^{-\mu_t S}\,dF_m(S)`: one scattering with the
    rate :math:`\mu_s` and the attenuation over the whole path.
    Between the glass and the first radial row :math:`q_m` is that of the
    row; the scale is that of :math:`r`.

    Parameters
    ----------
    dx, dy, dz : float
        Vector :math:`\vec d` from the origin of the pencil (the last
        collision) to the sphere centre, m.
    sx, sy, sz : float
        Unit direction :math:`\hat s` of the pencil.
    band : int
        Wavelength band.
    arguments : tuple
        ``(R, g, log_r, hit, miss, mu, ms, speed)``: radius of the glass (m),
        Henyey-Greenstein asymmetry, :math:`\ln r` of the radial rows, the
        tables of crossing and missing pencils, shape (B, I, J, 10),
        extinction and scattering (1/m) and group speed (m/ns) of the bands.
    out : (10,) array
        Receives :math:`T_m`: the moments
        :math:`1, u_x, u_z, u_x^2, u_x u_z, u_z^2, u_x^3, u_x^2 u_z,
        u_x u_z^2, u_z^3` of the arrival direction in the frame of the track,
        in the unit of the scale, 1/m\ :sup:`2`.

    Raises
    ------
    ValueError
        :math:`r` inside the glass or beyond the last row of the tables.

    Example
    -------
    Tables with :math:`q_0 = 1` give :math:`T_0` equal to the scale. At
    :math:`r = 2` m with :math:`R = 0.2` m, :math:`\mu_t = 0.05`/m and
    :math:`\mu_s = 0.03`/m: :math:`0.03\,e^{-0.09}/2 = 0.013709`.

    >>> tables = np.zeros((1, 2, 2, 10))
    >>> tables[..., 0] = 1.0
    >>> one = np.ones(1)
    >>> arguments = (0.2, 0.9, np.log(np.array([1.0, 10.0])), tables, tables, 0.05 * one, 0.03 * one, 0.22 * one)
    >>> out = np.empty(10)
    >>> first_tail(2.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0, arguments, out)
    >>> round(float(out[0]), 6)
    0.013709
    """
    R, g, log_r, hit, miss, mu, ms, speed = arguments
    r = math.sqrt(dx * dx + dy * dy + dz * dz)
    if r < R or r > math.exp(log_r[-1]):
        raise ValueError('positive reference needs a wider Q1 charge table')
    # the first row of the tables lies 1.001 R from the centre: a collision
    # in the thin layer between it and the glass reads this row
    r_row = max(r, math.exp(log_r[0]))

    # frame of the pencil and the track axes in it
    theta, X, Z = pencil_axes(dx, dy, dz, r, sx, sy, sz)

    # moments of the unit pencil in its own frame
    q = np.empty(N_MERIDIAN_MOMENTS)
    interpolate_pencil_moments(
        radius=r_row, theta=theta, R=R, log_r=log_r,
        hit=hit, miss=miss, g=g, speed=speed, band=band, q=q,
    )
    raw = np.zeros(N_CUBIC_MOMENTS)
    expand_meridian_moments(q, raw)

    # their projection on the track frame, times the scale of the tables
    out[:] = 0.
    add_projected_moments(out, 1., q, raw, X, Z)
    out *= ms[band] * math.exp(-mu[band] * (r - R)) / r


# ---------------------------------------------------------------------------
# Step 8: mean and error
# ---------------------------------------------------------------------------

@njit(cache=True, inline='always')
def mean_and_standard_error(total: np.ndarray, square: np.ndarray, samples: int) -> tuple:
    r"""Mean of the samples and its standard error from their sums (step 8).

    .. math::
        \bar v = \frac 1N\sum v,\qquad
        \sigma_{\bar v} = \sqrt{\frac{\frac 1N\sum v^2 - \bar v^2}{N - 1}} ,

    a negative rounding residue under the root is set to zero.

    Parameters
    ----------
    total, square : arrays
        :math:`\sum v` and :math:`\sum v^2`.
    samples : int
        :math:`N \ge 2`.

    Returns
    -------
    mean, standard_error : arrays

    Example
    -------
    The samples 1 and 3: mean 2, and
    :math:`\sqrt{((1 + 9)/2 - 4)/1} = 1`.

    >>> mean_and_standard_error(np.array([4.0]), np.array([10.0]), 2)
    (array([2.]), array([1.]))
    """
    mean = total / samples
    standard_error = np.sqrt(np.maximum(0., (square / samples - mean * mean) / (samples - 1)))
    return mean, standard_error
