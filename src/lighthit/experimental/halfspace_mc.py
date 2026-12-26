r"""Independent analog half-space Monte Carlo with full HG scattering.

Why
---
These histories check the half-space solver without sharing its angular
quadrature, mode matching, or spatial and temporal inversions. Flight
lengths and HG angles are sampled directly; the dielectric plane is smooth.
The entry is weighted by the Fresnel transmission :math:`T`, and the
reflection at the plane from inside is sampled with the probability
:math:`R`. So no angular or depth mesh and no modal solver enters. The
solver that these histories check is :mod:`lighthit.experimental.halfspace`.

Notation
--------
The medium fills :math:`z \ge 0`; the plane :math:`z = 0` is the interface
to the exterior; the outward normal is :math:`-\hat z`.

===================  ===========================  ======  ========================================================
symbol               code                         unit    meaning
===================  ===========================  ======  ========================================================
:math:`\mu_a`        ``mu_a``                     1/m     absorption coefficient
:math:`\mu_s`        ``mu_s``                     1/m     scattering coefficient
:math:`\mu_t`        ``mu_t``                     1/m     :math:`\mu_a + \mu_s`
:math:`g`            ``g``                        1       HG anisotropy, :math:`\langle\cos\theta\rangle`
:math:`n`            ``n``                        1       interior-to-exterior phase-index ratio
:math:`v`            ``speed_m_per_ns``           m/ns    group speed in the medium
:math:`\xi`          ``uniform``                  1       uniform random number in [0, 1)
:math:`\mu_0`        ``directions[:, 2]``         1       cosine of the incident exterior ray to the inward normal
:math:`\mu_e`        ``cosine_external``          1       cosine to the outward normal after escape
:math:`\mu_i`        ``incidence_cosine``         1       cosine of the angle of incidence at the plane
:math:`\mu`          ``cosine``                   1       HG scattering cosine
:math:`(x, y)`       ``x_m``, ``y_m``             m       escape point in the plane
:math:`s`            ``path_m``                   m       total length travelled in the medium
:math:`T`            ``entered_weight``           1       Fresnel transmission at the entry, :math:`1-R`
:math:`\mathbf q`    ``q_per_m``                  rad/m   horizontal wavevector
:math:`\omega`       ``omega_per_ns``             rad/ns  angular frequency
:math:`\sigma`       ``source_sigma_m``           m       standard deviation of the Gaussian launch spot
:math:`\alpha`       ``half_angle_rad``           rad     half-angle of the exterior aperture
:math:`\delta\mu_a`  ``absorption_offset_per_m``  1/m     absorption added to the traced medium
:math:`\mathbf x_d`  ``detector_xy_m``            m       centre of the Gaussian detector in the plane
:math:`\sigma_d`     ``detector_sigma_m``         m       standard deviation of the Gaussian detector
:math:`\ell_c`       ``cell_path_m``              m       path length of one history inside cell :math:`c`
:math:`V_c`          ``volume_m3``                m^3     volume of cell :math:`c`
cell                 ``cells_m``                  m       box, lower and upper corner, shape (2, 3)
===================  ===========================  ======  ========================================================

Method
------
1. **Entry.** Draw an external ray with probability proportional to the port
   flux weights. Refract it with Snell's law, :math:`n \sin\theta_t =
   \sin\theta_0`, so that :math:`u_z = \sqrt{1 - (1-\mu_0^2)/n^2}` and the
   horizontal components are divided by :math:`n`. The photon enters with the
   weight :math:`T = 1 - R(\mu_0, 1/n)`; a photon with :math:`T = 0` is lost
   at the entry. With a Gaussian spot the start :math:`(x, y)` is drawn from
   a normal distribution of width :math:`\sigma`.
2. **Free flight and collision.** Draw :math:`s = -\ln\xi / \mu_t`. At a
   collision the photon is absorbed with probability :math:`\mu_a/\mu_t`;
   otherwise it scatters. The HG cosine is the inverse of its cumulative
   distribution (with :math:`q = 1 + g^2 - 2 g \mu`):

   .. math:: \sqrt q = \frac{1 - g^2}{1 - g + 2 g \xi}, \qquad
             \mu = \frac{1 + g^2 - q}{2 g},

   and :math:`\mu = 2\xi - 1` in the limit :math:`g \to 0`. The azimuth is
   uniform in :math:`[0, 2\pi)`.
3. **Plane.** If the flight reaches :math:`z = 0` first, the photon meets
   the plane with the incidence cosine :math:`\mu_i = -u_z`. It is reflected
   with the probability :math:`R(\mu_i, n)` and escapes otherwise. Metres
   of path in each sensitivity cell are accumulated along every segment
   (slab method, :func:`_segment_cells`).
4. **Record and estimate.** At an escape the point :math:`(x, y)`, the path
   :math:`s`, the exterior cosine :math:`\mu_e` and the collision order
   (0, 1, 2 meaning two or more) are stored. The estimators of
   :class:`HalfSpaceSamples` average over all incident photons weights of the
   form :math:`T\,\mathbf 1[\mu_e \ge \cos\alpha]\,
   e^{-\delta\mu_a s}\,e^{i\omega s/v - i\mathbf q\cdot\mathbf x}`
   (:math:`\alpha` is the aperture half-angle, :math:`\delta\mu_a` an
   optional added absorption).

In the code, step 1 is :func:`_enter_photon`; steps 2 and 3 are
:func:`_flight_length_m`, :func:`_distance_to_plane_m`, :func:`_advance`,
:func:`_collide` and :func:`_meet_plane`, called in this order by
:func:`_trace_history`; step 4 is :func:`_record_escape` and the estimators.

Fresnel reflectance of :func:`_interface`, for the ratio
:math:`r = n_\mathrm{in}/n_\mathrm{out}` and the incidence cosine
:math:`\mu_i`:

.. math:: \sin^2\theta_t = r^2 (1 - \mu_i^2), \quad
          \cos\theta_t = \sqrt{1 - \sin^2\theta_t}, \quad
          r_s = \frac{r\mu_i - \cos\theta_t}{r\mu_i + \cos\theta_t}, \quad
          r_p = \frac{\mu_i - r\cos\theta_t}{\mu_i + r\cos\theta_t}, \quad
          R = \tfrac12 (r_s^2 + r_p^2),

with :math:`R = 1` for :math:`\sin^2\theta_t \ge 1` (total reflection) and
:math:`R = 0` for :math:`r = 1`.

Notes
-----
Every entered history ends in absorption or in one exterior escape. The event
limit ``max_events`` raises an error instead of silently truncating light.

See the independent checks in ``docs/halfspace.md``.
"""
from dataclasses import dataclass
import math
from typing import NamedTuple, TypedDict

import numpy as np
from numpy.typing import ArrayLike
from .._jit import njit

from ..phase_functions import required_asymmetry
from ..medium import Medium
from .halfspace import SurfacePort
from .halfspace_boundary import HalfSpaceBoundary


#: Smallest uniform number used in a flight, so that -ln(xi) stays finite:
#: -ln(1e-300) = 690.8 mean free paths. It lies above the smallest normal
#: double, 2.2e-308. The numba generator returns multiples of 2**-53, so the
#: clamp acts only when it returns exactly 0, with probability 2**-53 = 1.1e-16.
_MIN_FLIGHT_UNIFORM = 1e-300

#: The transverse frame of a direction u is built from u x e_z when
#: |u_z| < 0.9 and from u x e_x otherwise. Then the cross product keeps
#: |a|^2 >= 1 - 0.9^2 = 0.19 and its normalisation never divides by zero.
_TRANSVERSE_FRAME_SWITCH = 0.9

#: Default of ``sample_halfspace(photons=...)``. The error of an estimate
#: follows from the count of detected histories and is returned with it as
#: ``stderr_real``. The count 2e5 gives a relative standard error of 0.6 %
#: on an escaped fraction of 0.13, and the error falls as 1/sqrt(photons)
#: (``PYTHONPATH=src python scripts/halfspace_mc_budget.py``).
_DEFAULT_PHOTONS = 200000

#: Default of ``sample_halfspace(max_events=...)``: the event count (flights)
#: allowed per history. Exceeding it raises an error, so a value too small is
#: visible and never biases a result. The number of collisions before an
#: absorption is geometric with mean mu_t/mu_a, so 2e5 histories stay below
#: 1e4 events (on average one history exceeds it) while mu_a/mu_t >
#: ln(2e5)/1e4 = 1.2e-3, checked by the same script; weaker absorption needs a
#: larger limit, which the validation experiments set as 100 mu_t/mu_a.
_DEFAULT_MAX_EVENTS = 10000

#: Default seed of ``sample_halfspace``. It is arbitrary and fixed only so
#: that runs are reproducible.
_DEFAULT_SEED = 20261103

#: Orders of the estimators: 0, 1 and "two or more" collisions.
_ORDER_COUNT = 3


class _InterfaceRay(NamedTuple):
    """Result of one crossing attempt of the plane."""

    reflectance: float
    transmitted_cosine: float


class _Photon(NamedTuple):
    """Position (m) and unit direction of a photon in the medium."""

    x_m: float
    y_m: float
    z_m: float
    ux: float
    uy: float
    uz: float


class _Entry(NamedTuple):
    """Photon after step 1; ``weight`` is :math:`T`, zero when it is lost."""

    photon: _Photon
    weight: float


class _Optics(NamedTuple):
    """Optical constants of the traced medium and plane."""

    mu_a: float
    mu_t: float
    g: float
    n: float


class _Collision(NamedTuple):
    """Photon after a collision; ``absorbed`` ends the history."""

    photon: _Photon
    absorbed: bool


class _PlaneCrossing(NamedTuple):
    """Photon at the plane: reflected inward, or escaping with ``cosine_external``."""

    photon: _Photon
    reflected: bool
    cosine_external: float


class _HistoryArrays(NamedTuple):
    """Per-photon output of the kernel :func:`_histories`."""

    x_m: np.ndarray
    y_m: np.ndarray
    path_m: np.ndarray
    cosine_external: np.ndarray
    order: np.ndarray
    entered_weight: np.ndarray
    cell_path_m: np.ndarray
    reached_event_limit: np.ndarray


class PhotonBalance(TypedDict):
    """Fractions per incident photon, as returned by :meth:`HalfSpaceSamples.photon_balance`."""

    specular: float
    entered: float
    absorbed: float
    escaped: float
    residual: float


@njit(cache=True)
def _interface(incidence_cosine, ratio):
    r"""Unpolarized power reflectance and Snell cosine at a smooth plane.

    Parameters
    ----------
    incidence_cosine : float
        :math:`\mu_i`, cosine of the angle of incidence to the normal, in [0, 1].
    ratio : float
        :math:`r = n_\mathrm{in}/n_\mathrm{out}`, index of the incident side
        over index of the other side.

    Returns
    -------
    _InterfaceRay
        ``reflectance`` :math:`R` and ``transmitted_cosine`` :math:`\cos\theta_t`.

    Notes
    -----
    .. math:: \sin^2\theta_t = r^2 (1 - \mu_i^2), \qquad
              r_s = \frac{r\mu_i - \cos\theta_t}{r\mu_i + \cos\theta_t}, \quad
              r_p = \frac{\mu_i - r\cos\theta_t}{\mu_i + r\cos\theta_t}, \quad
              R = \tfrac12 (r_s^2 + r_p^2).

    Limits: :math:`r = 1` gives :math:`R = 0` and :math:`\cos\theta_t = \mu_i`;
    :math:`\sin^2\theta_t \ge 1` is total reflection, :math:`R = 1`, with
    :math:`\cos\theta_t = 0`; normal incidence gives
    :math:`R = ((r-1)/(r+1))^2`.

    Example
    -------
    Normal incidence from the exterior onto a medium with :math:`n = 1.4`
    gives :math:`R = (0.4/2.4)^2 = 1/36`, and the ray stays normal:

    >>> reflectance, transmitted_cosine = _interface(1., 1/1.4)
    >>> round(reflectance, 12) == round(1/36, 12), transmitted_cosine
    (True, 1.0)
    """
    if ratio == 1.:
        return _InterfaceRay(0., incidence_cosine)
    sin2_transmitted = ratio * ratio * max(0., (1 - incidence_cosine) * (1 + incidence_cosine))
    if sin2_transmitted >= 1.:
        return _InterfaceRay(1., 0.)
    cos_transmitted = math.sqrt(1 - sin2_transmitted)
    r_s = (ratio * incidence_cosine - cos_transmitted) / (ratio * incidence_cosine + cos_transmitted)
    r_p = (incidence_cosine - ratio * cos_transmitted) / (incidence_cosine + ratio * cos_transmitted)
    return _InterfaceRay((r_s * r_s + r_p * r_p) / 2, cos_transmitted)


@njit(cache=True)
def _segment_cells(x_m, y_m, z_m, ux, uy, uz, length_m, cells_m, track_m):
    r"""Add the path length of one segment inside each box to ``track_m``.

    The segment is :math:`\mathbf r(t) = \mathbf r_0 + t\,\mathbf u`,
    :math:`0 \le t \le L`. For each axis the slab of a box with corners
    :math:`c_\mathrm{lo}, c_\mathrm{hi}` is entered and left at

    .. math:: t_\mathrm{lower} = \min(a, b), \quad t_\mathrm{upper} = \max(a, b),
              \qquad a, b = (c_\mathrm{lo,hi} - r_0)/u,

    and the length inside the box is
    :math:`\max(0, \min_\mathrm{axis} t_\mathrm{upper} - \max_\mathrm{axis}
    t_\mathrm{lower})`, limited to :math:`[0, L]`. An axis with :math:`u = 0`
    keeps the segment only when :math:`r_0` lies within the slab.

    Parameters
    ----------
    x_m, y_m, z_m : float
        Start of the segment, m.
    ux, uy, uz : float
        Unit direction.
    length_m : float
        Segment length :math:`L`, m.
    cells_m : ndarray, shape (cells, 2, 3)
        Lower and upper corner of each box, m.
    track_m : ndarray, shape (cells,)
        Path length per cell, m. Updated in place.
    """
    position = (x_m, y_m, z_m)
    direction = (ux, uy, uz)
    for cell in range(len(cells_m)):
        t_enter, t_leave = 0., length_m
        for axis in range(3):
            if direction[axis] == 0:
                if position[axis] < cells_m[cell, 0, axis] or position[axis] > cells_m[cell, 1, axis]:
                    t_leave = -1.
                    break
            else:
                t_lower_m = (cells_m[cell, 0, axis] - position[axis]) / direction[axis]
                t_upper_m = (cells_m[cell, 1, axis] - position[axis]) / direction[axis]
                t_enter = max(t_enter, min(t_lower_m, t_upper_m))
                t_leave = min(t_leave, max(t_lower_m, t_upper_m))
        if t_leave > t_enter:
            track_m[cell] += t_leave - t_enter


@njit(cache=True)
def _hg_cosine_from_uniform(g, uniform):
    r"""HG scattering cosine for the uniform number :math:`\xi`, by inverting its cumulative distribution.

    With :math:`q = 1 + g^2 - 2 g \mu`, the cumulative distribution
    :math:`F(\mu)` of the HG cosine is inverted by

    .. math:: \sqrt q = \frac{1 - g^2}{D}, \quad D = 1 + g m, \quad m = 2\xi - 1, \qquad
              \mu = \frac{1 + g^2 - q}{2 g}.

    The difference :math:`1 + g^2 - q` loses its digits to cancellation as
    :math:`g \to 0` (error :math:`\varepsilon/2g`). Substituting :math:`q` and
    expanding in :math:`g` cancels the factor :math:`g` analytically:

    .. math:: \mu = \frac{m + g (m^2 + 3)/2 + g^2 m + g^3 (m^2 - 1)/2}{D^2},

    which is exact at :math:`g = 0` (:math:`\mu = m`) and at :math:`m = \pm 1`
    (:math:`\mu = \pm 1`). The result is clipped to [-1, 1].

    Example
    -------
    The median :math:`\xi = 1/2` of :math:`g = 0.9` gives
    :math:`\sqrt q = 0.19/1.0`, so :math:`\mu = (1.81 - 0.0361)/1.8 = 0.9855`:

    >>> round(_hg_cosine_from_uniform(.9, .5), 6)
    0.9855
    >>> _hg_cosine_from_uniform(0., .25)
    -0.5
    """
    m = 2*uniform - 1
    denominator = 1 + g*m
    numerator = m + g*(m*m + 3)/2 + g*g*m + g**3*(m*m - 1)/2
    return max(-1., min(1., numerator / (denominator*denominator)))


@njit(cache=True)
def _hg_cosine(g):
    """Draw the HG scattering cosine; takes one uniform number, see :func:`_hg_cosine_from_uniform`."""
    return _hg_cosine_from_uniform(g, np.random.random())


@njit(cache=True)
def _turn_direction(ux, uy, uz, cosine, phi):
    r"""Rotate the unit vector :math:`\mathbf u` by the polar cosine and the azimuth.

    The transverse frame is :math:`\mathbf a \perp \mathbf u`, built from
    :math:`\mathbf u \times \hat e_z` (for :math:`|u_z| < 0.9`) or
    :math:`\mathbf u \times \hat e_x`, normalised, and
    :math:`\mathbf b = \mathbf u \times \mathbf a`. Then

    .. math:: \mathbf u' = \mu\,\mathbf u + \sqrt{1-\mu^2}\,
              (\cos\varphi\,\mathbf a + \sin\varphi\,\mathbf b).
    """
    sine = math.sqrt(max(0., 1 - cosine*cosine))
    if abs(uz) < _TRANSVERSE_FRAME_SWITCH:
        ax, ay, az = uy, -ux, 0.
    else:
        ax, ay, az = 0., uz, -uy
    norm = math.sqrt(ax*ax + ay*ay + az*az)
    ax, ay, az = ax/norm, ay/norm, az/norm
    bx, by, bz = uy*az - uz*ay, uz*ax - ux*az, ux*ay - uy*ax
    cos_phi, sin_phi = math.cos(phi), math.sin(phi)
    return (cosine*ux + sine*(cos_phi*ax + sin_phi*bx),
            cosine*uy + sine*(cos_phi*ay + sin_phi*by),
            cosine*uz + sine*(cos_phi*az + sin_phi*bz))


@njit(cache=True)
def _scatter_direction(ux, uy, uz, g):
    """Draw an HG cosine and a uniform azimuth and turn the direction."""
    cosine = _hg_cosine(g)
    phi = 2 * math.pi * np.random.random()
    return _turn_direction(ux, uy, uz, cosine, phi)


@njit(cache=True)
def _draw_ray_index(cumulative_weights):
    r"""Index :math:`j` of the port ray drawn with probability :math:`w_j`.

    ``cumulative_weights`` is the running sum of the flux weights. The draw
    compares :math:`\xi` with it directly, which gives :math:`P(j) = w_j` because
    :class:`SurfacePort` requires :math:`\sum_j w_j = 1` to within
    ``DIRECTION_TOLERANCE``. The last index also absorbs the rounding deficit
    of the sum.

    Example
    -------
    Weights 0.25 and 0.75 have the cumulative sums 0.25 and 1, so
    :math:`\xi < 0.25` gives index 0 and the rest index 1. A single ray
    always gives index 0:

    >>> int(_draw_ray_index(np.array([1.])))
    0
    """
    index = np.searchsorted(cumulative_weights, np.random.random())
    return min(index, len(cumulative_weights) - 1)


@njit(cache=True)
def _enter_photon(directions, cumulative_weights, n, sigma_m):
    r"""Step 1: draw a port ray, refract it, weight it by :math:`T = 1 - R(\mu_0, 1/n)`.

    The photon starts at the origin, or at a normal-distributed point of
    width ``sigma_m`` in the plane. A photon with :math:`T = 0` is lost: its
    position and direction are zero and no further number is drawn.
    """
    ray = _draw_ray_index(cumulative_weights)
    entry_ray = _interface(directions[ray, 2], 1 / n)
    weight = 1 - entry_ray.reflectance
    if weight == 0:
        return _Entry(_Photon(0., 0., 0., 0., 0., 0.), weight)
    ux, uy = directions[ray, 0] / n, directions[ray, 1] / n
    x_m, y_m = 0., 0.
    if sigma_m > 0:
        x_m, y_m = sigma_m * np.random.normal(), sigma_m * np.random.normal()
    return _Entry(_Photon(x_m, y_m, 0., ux, uy, entry_ray.transmitted_cosine), weight)


@njit(cache=True)
def _flight_length_m(mu_t):
    r"""Step 2: free flight :math:`s = -\ln\xi/\mu_t`; takes one uniform number."""
    return -math.log(max(np.random.random(), _MIN_FLIGHT_UNIFORM)) / mu_t


@njit(cache=True)
def _distance_to_plane_m(photon):
    r"""Distance :math:`-z/u_z` to the plane :math:`z = 0`; infinite when moving away from it."""
    if photon.uz < 0:
        return -photon.z_m / photon.uz
    return np.inf


@njit(cache=True)
def _advance(photon, length_m, cells_m, track_m):
    """Move the photon by ``length_m`` along its direction, adding the path in each cell to ``track_m``."""
    _segment_cells(photon.x_m, photon.y_m, photon.z_m, photon.ux, photon.uy, photon.uz,
                   length_m, cells_m, track_m)
    return _Photon(photon.x_m + photon.ux * length_m, photon.y_m + photon.uy * length_m,
                   photon.z_m + photon.uz * length_m, photon.ux, photon.uy, photon.uz)


@njit(cache=True)
def _collide(photon, optics):
    r"""Step 2: absorb with probability :math:`\mu_a/\mu_t`, otherwise scatter (HG, uniform azimuth)."""
    if np.random.random() < optics.mu_a / optics.mu_t:
        return _Collision(photon, True)
    ux, uy, uz = _scatter_direction(photon.ux, photon.uy, photon.uz, optics.g)
    return _Collision(_Photon(photon.x_m, photon.y_m, photon.z_m, ux, uy, uz), False)


@njit(cache=True)
def _meet_plane(photon, n):
    r"""Step 3: the photon is at the plane; reflect with :math:`R(-u_z, n)` or escape.

    The photon is placed at :math:`z = 0`. A reflection reverses :math:`u_z`.
    At an escape the exterior cosine is the Snell cosine of :func:`_interface`.
    """
    on_plane = _Photon(photon.x_m, photon.y_m, 0., photon.ux, photon.uy, photon.uz)
    exit_ray = _interface(-photon.uz, n)
    if np.random.random() < exit_ray.reflectance:
        reflected = _Photon(on_plane.x_m, on_plane.y_m, 0., on_plane.ux, on_plane.uy, -on_plane.uz)
        return _PlaneCrossing(reflected, True, 0.)
    return _PlaneCrossing(on_plane, False, exit_ray.transmitted_cosine)


@njit(cache=True)
def _record_escape(out, index, photon, path_m, cosine_external, collisions, track_m):
    """Step 4: store the escape of history ``index`` in the output arrays."""
    out.x_m[index] = photon.x_m
    out.y_m[index] = photon.y_m
    out.path_m[index] = path_m
    out.cosine_external[index] = cosine_external
    out.order[index] = min(collisions, _ORDER_COUNT - 1)
    out.cell_path_m[index] = track_m


@njit(cache=True)
def _trace_history(photon, optics, cells_m, max_events, out, index):
    """Steps 2-4 for one entered photon; returns False if it used up ``max_events`` flights."""
    path_m, collisions = 0., 0
    track_m = np.zeros(len(cells_m))
    for _ in range(max_events):
        flight_m = _flight_length_m(optics.mu_t)
        plane_m = _distance_to_plane_m(photon)
        if plane_m <= flight_m:
            photon = _advance(photon, plane_m, cells_m, track_m)
            path_m += plane_m
            crossing = _meet_plane(photon, optics.n)
            photon = crossing.photon
            if not crossing.reflected:
                _record_escape(out, index, photon, path_m, crossing.cosine_external, collisions, track_m)
                return True
            continue
        photon = _advance(photon, flight_m, cells_m, track_m)
        path_m += flight_m
        collision = _collide(photon, optics)
        if collision.absorbed:
            return True
        photon = collision.photon
        collisions += 1
    return False


@njit(cache=True)
def _empty_history_arrays(photons, cell_count):
    """Output arrays for ``photons`` histories; ``order`` is -1 (no escape) until a history escapes."""
    return _HistoryArrays(np.zeros(photons), np.zeros(photons), np.zeros(photons),
                          np.zeros(photons), np.full(photons, -1, np.int64),
                          np.zeros(photons), np.zeros((photons, cell_count)),
                          np.zeros(photons, np.bool_))


@njit(cache=True)
def _histories(mu_a, mu_s, g, n, directions, weights, photons, seed, max_events, sigma_m, cells_m):
    r"""Trace ``photons`` analog histories through the half-space (steps 1-4).

    Parameters
    ----------
    mu_a, mu_s : float
        Absorption and scattering coefficients, 1/m.
    g : float
        HG anisotropy.
    n : float
        Interior-to-exterior phase-index ratio.
    directions : ndarray, shape (rays, 3)
        Exterior unit directions of the port; the third component is the
        cosine to the inward normal.
    weights : ndarray, shape (rays,)
        Flux weight of each port ray; a ray is drawn with probability
        proportional to it.
    photons : int
        Number of incident photons.
    seed : int
        Seed of the Numba random generator.
    max_events : int
        Flights allowed per history.
    sigma_m : float
        Standard deviation of the Gaussian launch spot, m; 0 for a point.
    cells_m : ndarray, shape (cells, 2, 3)
        Sensitivity boxes, m.

    Returns
    -------
    _HistoryArrays
        One row per incident photon; ``order`` is -1 for no escape.
        ``reached_event_limit`` marks the histories that used up
        ``max_events`` flights.
    """
    np.random.seed(seed)
    out = _empty_history_arrays(photons, len(cells_m))
    cumulative_weights = np.cumsum(weights)
    optics = _Optics(mu_a, mu_a + mu_s, g, n)
    for index in range(photons):
        entry = _enter_photon(directions, cumulative_weights, n, sigma_m)
        out.entered_weight[index] = entry.weight
        if entry.weight == 0:
            continue
        finished = _trace_history(entry.photon, optics, cells_m, max_events, out, index)
        out.reached_event_limit[index] = not finished
    return out


@dataclass(frozen=True)
class MonteCarloEstimate:
    """Mean per incident photon and marginal standard errors of its parts.

    ``mean`` is the average of the history values over all incident photons.
    ``stderr_real`` and ``stderr_imag`` are the standard errors of the real
    and imaginary parts, :math:`\\sqrt{(\\langle v^2\\rangle - \\langle v\\rangle^2)/(N-1)}`
    for the values :math:`v` of :math:`N` histories. All three have the same shape.
    """

    mean: np.ndarray
    stderr_real: np.ndarray
    stderr_imag: np.ndarray


class _Wavevectors(NamedTuple):
    """Checked estimator axes: ``q_per_m`` (K, 2) and ``omega_per_ns`` (F,)."""

    q_per_m: np.ndarray
    omega_per_ns: np.ndarray


class _RadialDetector(NamedTuple):
    """Checked radial profile: detector distances ``radii_m`` (K,) and width ``sigma_m``."""

    radii_m: np.ndarray
    sigma_m: float


class _Detector(NamedTuple):
    """Checked Gaussian detector: centre ``xy_m`` (2,) and width ``sigma_m``, m."""

    xy_m: np.ndarray
    sigma_m: float


def _checked_wavevectors_and_frequencies(q_per_m: ArrayLike, omega_per_ns: ArrayLike) -> _Wavevectors:
    """Return ``q`` of shape (K, 2) and ``omega`` of shape (F,) as float arrays."""
    q_per_m = np.atleast_2d(np.asarray(q_per_m, float))
    omega_per_ns = np.atleast_1d(np.asarray(omega_per_ns, float))
    q_is_valid = q_per_m.ndim == 2 and q_per_m.shape[1] == 2 and np.isfinite(q_per_m).all()
    omega_is_valid = omega_per_ns.ndim == 1 and np.isfinite(omega_per_ns).all()
    if not (q_is_valid and omega_is_valid):
        raise ValueError("q must contain finite two-vectors and omega a finite vector")
    return _Wavevectors(q_per_m, omega_per_ns)


def _checked_absorption_offset(absorption_offset_per_m: float) -> float:
    """Return the added absorption in 1/m; it must be finite and nonnegative."""
    offset = float(absorption_offset_per_m)
    if not math.isfinite(offset) or offset < 0:
        raise ValueError("absorption_offset_per_m must be finite and nonnegative")
    return offset


def _checked_radii_and_sigma(radii_m: ArrayLike, detector_sigma_m: float) -> _RadialDetector:
    """Return the radii (K,) and the detector width in metres."""
    radius_m = np.atleast_1d(np.asarray(radii_m, float))
    sigma_m = float(detector_sigma_m)
    radii_are_valid = radius_m.ndim == 1 and np.isfinite(radius_m).all() and not np.any(radius_m < 0)
    if not (radii_are_valid and math.isfinite(sigma_m) and sigma_m > 0):
        raise ValueError("radii must be finite and nonnegative and detector sigma positive")
    return _RadialDetector(radius_m, sigma_m)


def _checked_time_edges(edges_ns: ArrayLike) -> np.ndarray:
    """Return the bin edges in ns; they must be finite and strictly increasing."""
    edges = np.asarray(edges_ns, float)
    if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
        raise ValueError("time edges must be finite and strictly increasing")
    return edges


def _checked_detector(detector_xy_m: ArrayLike, detector_sigma_m: float) -> _Detector:
    """Return the detector centre (2,) and its width in m."""
    xy_m = np.asarray(detector_xy_m, float)
    sigma_m = float(detector_sigma_m)
    if xy_m.shape != (2,) or not np.isfinite(xy_m).all() or not math.isfinite(sigma_m) or sigma_m <= 0:
        raise ValueError("detector position must be finite and its sigma positive")
    return _Detector(xy_m, sigma_m)


def _checked_frequency(omega_per_ns: float) -> float:
    """Return the angular frequency in rad/ns; it must be finite."""
    omega = float(omega_per_ns)
    if not math.isfinite(omega):
        raise ValueError("omega_per_ns must be finite")
    return omega


def _checked_count(value, name: str, minimum: int) -> int:
    """Return ``value`` as an int; it must be an integer (not bool) >= ``minimum``."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return int(value)


def _checked_seed(seed) -> int:
    """Return the seed as an int in [0, 2**32)."""
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    return int(seed)


def _checked_source_sigma(source_sigma_m: float) -> float:
    """Return the launch-spot width in m; it must be finite and nonnegative."""
    sigma_m = float(source_sigma_m)
    if not math.isfinite(sigma_m) or sigma_m < 0:
        raise ValueError("source_sigma_m must be finite and nonnegative")
    return sigma_m


def _checked_cells(sensitivity_cells_m: ArrayLike | None) -> np.ndarray:
    """Return the cells as an array (cells, 2, 3) in metres, with lower < upper and z >= 0."""
    if sensitivity_cells_m is None:
        return np.empty((0, 2, 3))
    cells_m = np.asarray(sensitivity_cells_m, float)
    shape_is_valid = cells_m.ndim == 3 and cells_m.shape[1:] == (2, 3)
    if not (shape_is_valid and np.isfinite(cells_m).all()
            and not np.any(cells_m[:, 0] >= cells_m[:, 1]) and not np.any(cells_m[:, 0, 2] < 0)):
        raise ValueError("sensitivity cells must have finite lower/upper corners in z>=0")
    return cells_m


@dataclass
class HalfSpaceSamples:
    """One row per incident photon, with escape weights and flight geometry.

    Escape order uses 0, 1 and 2 (two or more volume scatterings). Order -1
    denotes no escape, which includes absorbed and fully rejected photons.
    Escape coordinates and path lengths are in metres. A time of flight
    follows by dividing path length by the group speed in m/ns.

    Attributes
    ----------
    x_m, y_m : ndarray, shape (photons,)
        Escape point in the plane, m.
    path_m : ndarray, shape (photons,)
        Total path in the medium up to the escape, m.
    cosine_external : ndarray, shape (photons,)
        Cosine of the exterior direction to the outward normal.
    order : ndarray of int, shape (photons,)
        Escape order, -1 for no escape.
    entered_weight : ndarray, shape (photons,)
        Fresnel transmission :math:`T` at the entry.
    cell_path_m : ndarray, shape (photons, cells)
        Path length inside each sensitivity cell, m.
    speed_m_per_ns : float
        Group speed :math:`v`, m/ns.
    cells_m : ndarray, shape (cells, 2, 3)
        Sensitivity boxes (lower and upper corner), m.
    """

    x_m: np.ndarray
    y_m: np.ndarray
    path_m: np.ndarray
    cosine_external: np.ndarray
    order: np.ndarray
    entered_weight: np.ndarray
    cell_path_m: np.ndarray
    speed_m_per_ns: float
    cells_m: np.ndarray

    def _estimate(self, value: ArrayLike) -> MonteCarloEstimate:
        """Mean over the last axis (histories) and the standard errors of its parts."""
        value = np.asarray(value)
        count = len(self.order)
        mean = value.mean(axis=-1)
        stderr_real = np.sqrt(np.maximum(0., (np.mean(value.real**2, axis=-1) - mean.real**2) / (count - 1)))
        stderr_imag = np.sqrt(np.maximum(0., (np.mean(value.imag**2, axis=-1) - mean.imag**2) / (count - 1)))
        return MonteCarloEstimate(mean, stderr_real, stderr_imag)

    def _estimate_by_order(self, value: ArrayLike) -> MonteCarloEstimate:
        """Estimate ``value`` (..., photons) separately for escape orders 0, 1, >= 2; shape (..., 3)."""
        masks = np.stack([self.order == order for order in range(_ORDER_COUNT)])
        return self._estimate(np.asarray(value)[..., None, :] * masks)

    def _weights(self, half_angle_rad: float) -> np.ndarray:
        r"""Weight :math:`T\,\mathbf 1[\text{escaped},\ \mu_e \ge \cos\alpha]` per history."""
        angle = float(half_angle_rad)
        if not math.isfinite(angle) or not 0 < angle <= math.pi / 2:
            raise ValueError("aperture half-angle must lie in (0, pi/2]")
        return self.entered_weight * ((self.order >= 0) & (self.cosine_external >= math.cos(angle)))

    def _detector_profile(self, x_m: float, y_m: float, sigma_m: float) -> np.ndarray:
        r"""Normalised Gaussian :math:`e^{-d^2/2\sigma^2}/(2\pi\sigma^2)`, 1/m², per escape point.

        :math:`d` is the distance from the escape point to :math:`(x, y)`.
        """
        squared_offset = (self.x_m - x_m)**2 + (self.y_m - y_m)**2
        return np.exp(-squared_offset / (2*sigma_m*sigma_m)) / (2*np.pi*sigma_m*sigma_m)

    def spectrum(self, q_per_m: ArrayLike, omega_per_ns: ArrayLike, *,
                 half_angle_rad: float = np.pi / 2, absorption_derivative: bool = False,
                 absorption_offset_per_m: float = 0.) -> MonteCarloEstimate:
        r"""Escape spectrum, optionally reweighted to a larger absorption.

        The estimator averages over the incident photons

        .. math:: \left\langle T\,\mathbf 1[\mu_e \ge \cos\alpha]\,
                  e^{-\delta\mu_a s}\, e^{i\omega s/v - i\mathbf q\cdot\mathbf x}
                  \right\rangle,

        because the probability of a detected path changes by
        :math:`e^{-\delta\mu_a s}` when only the absorption changes. The
        derivative with respect to the absorption multiplies the weight by
        :math:`-s`. The offset :math:`\delta\mu_a` is relative to the medium
        used to trace these histories. It does not change the stored base
        photon balance or generate trajectories for a smaller absorption.

        Parameters
        ----------
        q_per_m : array_like, shape (K, 2) or (2,)
            Horizontal wavevectors, rad/m.
        omega_per_ns : array_like, shape (F,) or scalar
            Angular frequencies, rad/ns.
        half_angle_rad : float
            Aperture half-angle :math:`\alpha` in (0, pi/2], rad.
        absorption_derivative : bool
            Return the derivative with respect to the absorption.
        absorption_offset_per_m : float
            Added absorption :math:`\delta\mu_a \ge 0`, 1/m.

        Returns
        -------
        MonteCarloEstimate
            Arrays of shape (F, K, 3); the last axis is the escape order
            0, 1, >= 2. The unweighted spectrum is dimensionless.

        Example
        -------
        A medium that only absorbs (``mu_s = 0``) lets no photon escape, so
        every order is zero:

        >>> medium = Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)
        >>> samples = sample_halfspace(medium=medium, boundary=HalfSpaceBoundary(),
        ...                            source=SurfacePort.pencil(), photons=2)
        >>> samples.spectrum([[0., 0.]], [0.]).mean.real.ravel().tolist()
        [0.0, 0.0, 0.0]

        At :math:`\mathbf q = 0`, :math:`\omega = 0` the weight is :math:`T` on
        every escaped history, so the sum over the orders is the escaped
        fraction of :meth:`photon_balance`:

        >>> scattering = Medium(absorption_per_m=.2, scattering_per_m=1., g=.3, group_index=1.4)
        >>> samples = sample_halfspace(medium=scattering, boundary=HalfSpaceBoundary(n=1.4),
        ...                            source=SurfacePort.pencil(), photons=1000)
        >>> total = samples.spectrum([0., 0.], 0.).mean.sum().real
        >>> bool(abs(total - samples.photon_balance()["escaped"]) < 1e-12)
        True
        """
        q_per_m, omega_per_ns = _checked_wavevectors_and_frequencies(q_per_m, omega_per_ns)
        offset_per_m = _checked_absorption_offset(absorption_offset_per_m)
        weight = self._weights(half_angle_rad) * np.exp(-offset_per_m*self.path_m)
        if absorption_derivative:
            weight = -weight * self.path_m
        shape = (len(omega_per_ns), len(q_per_m), _ORDER_COUNT)
        mean = np.zeros(shape, complex)
        stderr_real = np.zeros(shape)
        stderr_imag = np.zeros(shape)
        for f, omega in enumerate(omega_per_ns):
            for k, q in enumerate(q_per_m):
                phase = omega * self.path_m / self.speed_m_per_ns - q[0] * self.x_m - q[1] * self.y_m
                estimate = self._estimate_by_order(weight * np.exp(1j * phase))
                mean[f, k] = estimate.mean
                stderr_real[f, k] = estimate.stderr_real
                stderr_imag[f, k] = estimate.stderr_imag
        return MonteCarloEstimate(mean, stderr_real, stderr_imag)

    def radial_density(self, radii_m: ArrayLike, *, detector_sigma_m: float,
                       half_angle_rad: float = np.pi / 2) -> MonteCarloEstimate:
        r"""Gaussian-smoothed escape density in 1/m², by radius and order.

        .. math:: \rho(r) = \left\langle T\,\mathbf 1[\mu_e \ge \cos\alpha]\,
                  \frac{e^{-|\mathbf x - (r, 0)|^2/2\sigma^2}}{2\pi\sigma^2}
                  \right\rangle

        Detector centres lie along the positive x axis in the surface plane.
        For an azimuthally symmetric source this equals the radial profile.

        Parameters
        ----------
        radii_m : array_like, shape (K,)
            Detector distances :math:`r \ge 0` from the origin, m.
        detector_sigma_m : float
            Width :math:`\sigma > 0` of the Gaussian detector, m.
        half_angle_rad : float
            Aperture half-angle :math:`\alpha` in (0, pi/2], rad.

        Returns
        -------
        MonteCarloEstimate
            Arrays of shape (K, 3); the last axis is the escape order
            0, 1, >= 2. ``stderr_imag`` is zero.

        Example
        -------
        With no escape (pure absorber) the density is zero:

        >>> medium = Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)
        >>> samples = sample_halfspace(medium=medium, boundary=HalfSpaceBoundary(),
        ...                            source=SurfacePort.pencil(), photons=2)
        >>> samples.radial_density([0.], detector_sigma_m=1.).mean.tolist()
        [[0.0, 0.0, 0.0]]
        """
        radius_m, sigma_m = _checked_radii_and_sigma(radii_m, detector_sigma_m)
        weight = self._weights(half_angle_rad)
        mean = np.zeros((len(radius_m), _ORDER_COUNT))
        stderr_real = np.zeros_like(mean)
        for i, r_m in enumerate(radius_m):
            estimate = self._estimate_by_order(weight * self._detector_profile(r_m, 0., sigma_m))
            mean[i] = estimate.mean
            stderr_real[i] = estimate.stderr_real
        return MonteCarloEstimate(mean, stderr_real, np.zeros_like(stderr_real))

    def time_bins(self, edges_ns: ArrayLike, *,
                  half_angle_rad: float = np.pi / 2) -> MonteCarloEstimate:
        r"""Escape probability in each left-closed, right-open time bin, by order.

        The time of flight is :math:`t = s/v`; bin :math:`i` holds the
        histories with :math:`t_i \le t < t_{i+1}` and averages
        :math:`T\,\mathbf 1[\mu_e \ge \cos\alpha]` over them.

        Parameters
        ----------
        edges_ns : array_like, shape (B + 1,)
            Strictly increasing bin edges, ns.
        half_angle_rad : float
            Aperture half-angle :math:`\alpha` in (0, pi/2], rad.

        Returns
        -------
        MonteCarloEstimate
            Arrays of shape (B, 3); the last axis is the escape order
            0, 1, >= 2. ``stderr_imag`` is zero.

        Example
        -------
        With no escape (pure absorber) every bin is zero:

        >>> medium = Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)
        >>> samples = sample_halfspace(medium=medium, boundary=HalfSpaceBoundary(),
        ...                            source=SurfacePort.pencil(), photons=2)
        >>> samples.time_bins([0., 1.]).mean.tolist()
        [[0.0, 0.0, 0.0]]

        Bins that cover every flight time hold the whole escaped fraction:

        >>> scattering = Medium(absorption_per_m=.2, scattering_per_m=1., g=.3, group_index=1.4)
        >>> samples = sample_halfspace(medium=scattering, boundary=HalfSpaceBoundary(n=1.4),
        ...                            source=SurfacePort.pencil(), photons=1000)
        >>> edges_ns = [0., samples.path_m.max() / samples.speed_m_per_ns + 1.]
        >>> bool(abs(samples.time_bins(edges_ns).mean.sum() - samples.photon_balance()["escaped"]) < 1e-12)
        True
        """
        edges_ns = _checked_time_edges(edges_ns)
        weight = self._weights(half_angle_rad)
        time_ns = self.path_m / self.speed_m_per_ns
        bin_count = len(edges_ns) - 1
        mean = np.zeros((bin_count, _ORDER_COUNT))
        stderr_real = np.zeros((bin_count, _ORDER_COUNT))
        for i in range(bin_count):
            in_bin = (time_ns >= edges_ns[i]) & (time_ns < edges_ns[i+1])
            estimate = self._estimate_by_order(weight * in_bin)
            mean[i] = estimate.mean
            stderr_real[i] = estimate.stderr_real
        return MonteCarloEstimate(mean, stderr_real, np.zeros_like(stderr_real))

    def photon_balance(self) -> PhotonBalance:
        r"""Return specular, entered, absorbed, escaped and residual fractions.

        All values are fractions per incident photon:
        ``entered`` is :math:`\langle T\rangle`, ``specular`` is
        :math:`1 - \langle T\rangle`, ``escaped`` is :math:`\langle T\,
        \mathbf 1[\text{order} \ge 0]\rangle`, ``absorbed`` is
        :math:`\langle T\,\mathbf 1[\text{order} < 0]\rangle` and
        ``residual`` is ``absorbed + escaped - entered``. The orders
        :math:`< 0` and :math:`\ge 0` partition the histories, so the
        residual is a rounding check that is zero by construction, not an
        independent test.

        Example
        -------
        A pure absorber absorbs everything that enters; for a normal pencil on
        ``n = 1.4`` the specular fraction is :math:`((n-1)/(n+1))^2 = 1/36`:

        >>> medium = Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)
        >>> samples = sample_halfspace(medium=medium, boundary=HalfSpaceBoundary(),
        ...                            source=SurfacePort.pencil(), photons=2)
        >>> samples.photon_balance()["absorbed"]
        1.0
        >>> glass = sample_halfspace(medium=medium, boundary=HalfSpaceBoundary(n=1.4),
        ...                          source=SurfacePort.pencil(), photons=2)
        >>> round(glass.photon_balance()["specular"], 12) == round(1/36, 12)
        True
        """
        entered = float(self.entered_weight.mean())
        absorbed = float(np.mean(self.entered_weight * (self.order < 0)))
        escaped = float(np.mean(self.entered_weight * (self.order >= 0)))
        return PhotonBalance(specular=1-entered, entered=entered, absorbed=absorbed,
                             escaped=escaped, residual=absorbed+escaped-entered)

    def cell_absorption_sensitivity(self, *, detector_xy_m: ArrayLike = (1., 0.),
                                    detector_sigma_m: float, half_angle_rad: float = np.pi / 2,
                                    by_order: bool = False,
                                    omega_per_ns: float = 0.) -> MonteCarloEstimate:
        r"""Derivative of the detected density with respect to the absorption in each cell, from the path length in the cell.

        The derivative with respect to the absorption of a cell weights a
        history by minus its length :math:`\ell_c` inside the cell,
        divided by the cell volume :math:`V_c`, times the detector density:

        .. math:: S_c = \left\langle -\frac{\ell_c}{V_c}\; T\,
                  \mathbf 1[\mu_e \ge \cos\alpha]\,
                  \frac{e^{-|\mathbf x - \mathbf x_d|^2/2\sigma^2}}{2\pi\sigma^2}\;
                  e^{i\omega s/v}\right\rangle \quad (\mathrm{m}^{-4}).

        Parameters
        ----------
        detector_xy_m : array_like, shape (2,)
            Detector centre :math:`\mathbf x_d` in the plane, m. The default,
            1 m on the x axis, is the reference position of the banana
            check in ``experiments/validate_halfspace.py``.
        detector_sigma_m : float
            Width :math:`\sigma > 0` of the Gaussian detector, m.
        half_angle_rad : float
            Aperture half-angle :math:`\alpha` in (0, pi/2], rad.
        by_order : bool
            Split by detected volume order (0, 1, >= 2).
        omega_per_ns : float
            Angular frequency :math:`\omega`, rad/ns. A nonzero value gives
            the derivative of the escape spectrum, as in :meth:`spectrum`.

        Returns
        -------
        MonteCarloEstimate
            Arrays of shape (cells,), or (cells, 3) with ``by_order``.

        Example
        -------
        With no escape (pure absorber) the sensitivity is zero:

        >>> medium = Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)
        >>> samples = sample_halfspace(medium, HalfSpaceBoundary(), SurfacePort.pencil(),
        ...                            photons=2, sensitivity_cells_m=[[[0., 0., 0.], [1., 1., 1.]]])
        >>> np.allclose(samples.cell_absorption_sensitivity(detector_sigma_m=0.1).mean, 0.)
        True
        """
        detector_xy_m, sigma_m = _checked_detector(detector_xy_m, detector_sigma_m)
        omega = _checked_frequency(omega_per_ns)
        gaussian = self._detector_profile(detector_xy_m[0], detector_xy_m[1], sigma_m)
        weight = self._weights(half_angle_rad) * gaussian
        if omega:
            weight = weight * np.exp(1j * omega * self.path_m / self.speed_m_per_ns)
        volume_m3 = np.prod(self.cells_m[:, 1] - self.cells_m[:, 0], axis=1)
        value = (-self.cell_path_m * weight[:, None] / volume_m3).T
        if not by_order:
            return self._estimate(value)
        return self._estimate_by_order(value)


def sample_halfspace(medium: Medium, boundary: HalfSpaceBoundary, source: SurfacePort, *,
                     photons: int = _DEFAULT_PHOTONS, seed: int = _DEFAULT_SEED,
                     max_events: int = _DEFAULT_MAX_EVENTS, source_sigma_m: float = 0.,
                     sensitivity_cells_m: ArrayLike | None = None) -> HalfSpaceSamples:
    """Trace analog photon histories (exponential flights, HG scattering, Fresnel plane) for the rays of an exterior port.

    Parameters
    ----------
    medium : Medium
        Absorption, scattering, anisotropy and group index of the water.
    boundary : HalfSpaceBoundary
        Phase-index ratio of the plane.
    source : SurfacePort
        Exterior rays and flux weights.
    photons : int
        Number of incident photons, at least 2. The standard error of every
        estimate is returned with it.
    seed : int
        Seed in [0, 2**32); arbitrary, fixed so that runs repeat.
    max_events : int
        Flights allowed per history. A breach raises ``RuntimeError``.
    source_sigma_m : float
        Standard deviation of the optional Gaussian launch spot, m.
    sensitivity_cells_m : array_like, shape (cells, 2, 3), optional
        Lower and upper corner of each cell in metres, within the water at
        z >= 0.

    Returns
    -------
    HalfSpaceSamples
        One row per incident photon.

    Example
    -------
    >>> samples = sample_halfspace(Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.),
    ...                            HalfSpaceBoundary(), SurfacePort.pencil(), photons=2)
    >>> samples.photon_balance()["absorbed"] == samples.photon_balance()["entered"]
    True
    >>> samples.spectrum([0., 0.], 0.).mean.shape
    (1, 1, 3)
    >>> float(samples.radial_density([0., 1.], detector_sigma_m=0.1).mean.sum())
    0.0
    >>> samples.time_bins([0., 10.]).mean.shape
    (1, 3)
    """
    photons = _checked_count(photons, "photons", 2)
    max_events = _checked_count(max_events, "max_events", 1)
    seed = _checked_seed(seed)
    sigma_m = _checked_source_sigma(source_sigma_m)
    cells_m = _checked_cells(sensitivity_cells_m)
    g = required_asymmetry(medium, "the half-space Monte Carlo")
    result = _histories(mu_a=medium.absorption_per_m, mu_s=medium.scattering_per_m, g=g,
                        n=boundary.n, directions=source.directions_external,
                        weights=source.flux_weights, photons=photons, seed=seed,
                        max_events=max_events, sigma_m=sigma_m, cells_m=cells_m)
    event_limit_count = int(result.reached_event_limit.sum())
    if event_limit_count:
        raise RuntimeError(f"{event_limit_count} histories exceeded max_events; "
                           "no truncated estimate returned")
    return HalfSpaceSamples(x_m=result.x_m, y_m=result.y_m, path_m=result.path_m,
                            cosine_external=result.cosine_external, order=result.order,
                            entered_weight=result.entered_weight, cell_path_m=result.cell_path_m,
                            speed_m_per_ns=medium.speed_m_per_ns, cells_m=cells_m)
