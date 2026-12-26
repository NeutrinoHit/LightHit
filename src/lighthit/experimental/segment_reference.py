r"""Independent single-scattering reference for directed flashes and segments.

Why
---
Nothing here touches :mod:`lighthit.angular`, :mod:`lighthit.cache` or any
real-``k`` Fourier inversion. The first-scattered signal is built directly in
coordinate space from the three factors a photon experiences: an exponential
flight to the scattering point, one phase-function turn, and a second
exponential flight to the receiver. The receiver is an isotropic point of unit
effective area, so a signal here is photons per square metre per emitted
photon, the same normalisation :mod:`lighthit.cache` uses.

Two phase functions are provided. ``"hg"`` is the full Henyey-Greenstein
kernel; ``"truncated"`` keeps only degrees ``0..L`` of its Legendre series,

.. math::

    p_L(x) = \sum_{l=0}^{L} \frac{2l+1}{4\pi}\, g^l P_l(x),

which is the kernel a finite-``L`` angular solve actually applies at first
order. Comparing a cache against ``"hg"`` therefore mixes angular truncation
with every other numerical effect; comparing it against ``"truncated"`` at the
same ``L`` isolates the rest. Both are available on purpose.

Two independent routes to the same finite-segment number are provided as well.
:func:`segment_first_order` integrates over emission points and cone azimuth,
with an inner flight quadrature. :func:`segment_first_order_mc` samples arrival
directions at the receiver instead and needs the unscattered cone field, not
the emission parametrisation. They share no quadrature and no variable.

The geometry is exact in every case: emission points follow the straight
segment, each with its own time, and the Cherenkov cone is integrated over its
own azimuth rather than replaced by an average direction.

Notation
--------
====================  ===========================  ======  =============================================
symbol                code                         unit    meaning
====================  ===========================  ======  =============================================
:math:`\omega`        ``omega``                    rad/ns  angular frequency
:math:`\mu_s`         ``scattering_per_m``         1/m     scattering coefficient
:math:`\mu_t`         ``extinction_per_m``         1/m     extinction (absorption + scattering)
:math:`v`             ``medium.speed_m_per_ns``    m/ns    group speed of light in water
:math:`\beta c`       ``particle_speed_m_per_ns``  m/ns    speed of the emitting particle
:math:`g`             ``medium.g``                 1       Henyey-Greenstein anisotropy
:math:`L_{\rm seg}`   ``length_m``                 m       length of the track segment
:math:`L`             ``degree``                   1       Legendre degree of the truncated kernel
:math:`a`             ``distance_m``               m       distance from the segment start
:math:`d`             ``flight_m``                 m       distance from emission to scatter
:math:`l`             ``ell``                      m       distance from scatter to receiver
:math:`\rho`          ``impact``                   m       transverse distance of receiver
:math:`\varrho`       ``rho``                      m       polar radius in the emission plane
:math:`\phi`          ``azimuth_rad``              rad     azimuth around the segment axis
:math:`\cos\theta_C`  ``cone_cosine``              1       :math:`1/(\beta n)`
:math:`\sin\theta_C`  ``sin_theta_c``              1       sine of the Cherenkov angle
:math:`\beta`         ``beta``                     1       particle speed over :math:`c`
:math:`n`             ``phase_index``              1       phase refractive index
:math:`\hat n(\phi)`  ``cone_directions``          1       emission direction on the cone
:math:`s`             ``incoming_direction``       1       direction of the unscattered ray at the scatter
:math:`N'`            ``photons_per_m``            1/m     Cherenkov photons per metre
:math:`p_L`           ``phase_function``           1/sr    phase function (degree :math:`L`)
:math:`K_1`           ``directed_first_order``     1/m²    once-scattered spectrum of one ray
:math:`K_{\rm seg}`   ``segment_first_order``      1/m²    once-scattered spectrum of the segment
:math:`F`             ``fluence_per_m2``           1/m²    unscattered fluence
:math:`t`             ``arrival_time_ns``          ns      arrival time of the unscattered light
====================  ===========================  ======  =============================================

Method
------
Route A, :func:`segment_first_order` (quadrature over the emission domain):

A1. Locate the ballistic root of the receiver, the emission point and azimuth
    whose cone ray reaches it (:meth:`SegmentGeometry.ballistic_root`). A closed
    cone (:math:`\beta n \le 1`) emits no Cherenkov light and the spectrum is
    zero; this is a limit, not a step.
A2. Build emission nodes :math:`(a_k, \phi_k)` with weights, polar around the
    root or as a product rule.
A3. For each node, project the receiver on its cone ray and integrate the two
    flights and one scattering turn (:func:`directed_first_order`).
A4. Sum :math:`N' w_k e^{i\omega t_k} K_1` over the nodes, with the emission
    time :math:`t_k` of each.

Route B, :func:`segment_first_order_mc` (sampling of arrival directions):

B1. Sample the arrival direction :math:`\hat n` and the last flight :math:`l`.

B2. Evaluate the unscattered field :math:`F, t, s` at :math:`x' = R - l\hat n`
(:func:`segment_ballistic_field`).

B3. Turn the ray from :math:`s` to :math:`\hat n` with the phase function.

B4. Average the weights over the samples and batches.

Route C, :func:`ballistic_by_ray_counting` (check of the unscattered fluence):

C1. Find the emission stretch whose cone passes near the receiver.

C2. Sample emission points and cone azimuths in a window around the aim.

C3. Count the rays through a small sphere around the receiver, attenuated by
:math:`e^{-\mu_t s}`.

C4. Scale by :math:`N' (a_{\rm high} - a_{\rm low}) (W/\pi)/(\pi r^2)`.

The finite segment integrates (``a`` along the track, ``phi`` the cone azimuth)

.. math::

    K_{\rm seg}(\omega) = N' \int_0^{L_{\rm seg}} \mathrm{d}a\,
        \frac{1}{2\pi}\int_0^{2\pi} \mathrm{d}\phi\;
        e^{i\omega (t_0 + a/(\beta c))}\,
        K_1\bigl(\omega;\, x_0 + a u,\; \hat n(\phi)\bigr),
    \qquad
    \hat n(\phi) = \cos\theta_C\, u + \sin\theta_C(\cos\phi\, e_1 + \sin\phi\, e_2),

where :math:`K_1` is the once-scattered spectrum of a single directed ray.

See the segment checks in ``docs/experimental.md``.
"""

from dataclasses import dataclass
from typing import Iterator, NamedTuple, Protocol

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad_vec
from scipy.special import eval_legendre, roots_legendre

from ..phase_functions import required_asymmetry
from ..constants import C_VACUUM_M_PER_NS
from ..medium import Medium

__all__ = ["phase_function", "directed_first_order", "segment_first_order",
           "segment_first_order_mc", "segment_ballistic_field",
           "ballistic_by_ray_counting", "SegmentGeometry"]


# Cutoffs of the independent quadratures.
_UNIT_NORM_TOLERANCE = 1e-12
"""A direction is a unit vector when its norm differs from 1 by less than this:
the rounding of a normalised double-precision vector is a few 1e-16."""
_ON_RAY_M = 1e-12
"""Receiver closer than this to an emission ray is refused: 1/l² diverges. Coordinates
up to 1 km have a rounding of 2.2e-13 m, so a nearer receiver is on the ray."""
_TAIL_EXTINCTION_LENGTHS = 40
"""Flight integral is cut here; the dropped tail is e**-40 = 4.2e-18 of the integrand."""
_MAX_INTERIOR_PEAK_HINTS = 8
"""At most this many closest approaches are given to one adaptive panel: 0, 8 and 64 give
the same light to 1e-14 (``python scripts/reference_settings.py``)."""
_NEAR_PARALLEL = 1e-15
"""A direction component below this counts as parallel to a rectangle side: a few
roundings of a unit vector. Over 1 km it shifts the ray by 1e-12 m."""
_MIN_RADIUS_M = 1e-300
"""Floor of a transverse distance, only to avoid 0/0 at unlit points: the end of the
normal float64 numbers (2.2e-308) with room for a product."""
_MIN_AZIMUTH_LEVER_M = 1e-12
"""Floor of the lever arm that turns azimuth into a distance: the rounding of the
coordinates, as ``_ON_RAY_M``."""
_RAY_SCAN_POINTS = 4001
"""Scan points along the segment, a step of L/4000. The scan only frames the stretch that is
sampled: 1001 points frame the same one (``scripts/reference_settings.py``)."""
_RAY_SCAN_MARGIN_RADII = 8
"""Emission stretch is widened by this many acceptance radii on each side. One radius already
holds every hit; 8 keep the edge fraction at 0 and make the statistical error 3 times
larger (``scripts/reference_settings.py``)."""
_AZIMUTH_WINDOW_RADII = 8
"""Default azimuth window, in angular radii of the sphere (see
:func:`_default_azimuth_window`)."""
_MIN_AZIMUTH_WINDOW_RAD = 1e-3
"""Default azimuth window never narrower than a milliradian. A wider window costs
histories and adds no error; the hits stay 1 in 6000 of the full turn or more."""
_MIN_RECEIVER_DISTANCE_M = 1e-9
"""Floor of the nearest emission-to-receiver distance in the window, only to avoid a
division by 0: below ``acceptance_radius_m`` the window is the full turn."""
_EDGE_THRESHOLD = 0.9
"""A hit counts as an edge hit when it lies in the outer 10 % of the sampling box."""
_MIN_INTERVAL_M = 1e-30
"""Floor of the sampled emission interval, only to avoid 0/0: an empty interval has no hit."""

# Defaults of the flight quadrature (``quad_vec``). Against 1e-13, 2000 subdivisions and 64
# panels they change the light of a segment of 8 m at a lit and at an unlit receiver by at most
# 1.6e-14 of its value (``python scripts/reference_settings.py``).
_DEFAULT_EPSABS = 1e-32
"""Absolute tolerance below any signal, so that ``epsrel`` alone controls the flight
integral: 1e-32 is ``epsrel`` of a signal of 1e-22 photons."""
_DEFAULT_EPSREL = 1e-10
"""Relative tolerance of one adaptive panel of the flight integral; 1e-6 gives an error of
8e-10 and saves a quarter of the time."""
_DEFAULT_LIMIT = 400
"""Subdivision limit of one adaptive panel; 50 are enough there."""
_DEFAULT_PANELS = 16
"""Closest-approach panels per call; see :func:`_integrate_flights`. 4 to 32 give the same
light to 1e-14."""


class _ConeSegment(Protocol):
    """Geometry and emission fields read by the segment references."""

    start_m: tuple[float, float, float]
    direction: tuple[float, float, float]
    length_m: float
    beta: float
    phase_index: float
    photons_per_m: float
    start_time_ns: float


class BallisticField(NamedTuple):
    """Unscattered cone field at ``N`` points (a tuple, so it can be unpacked).

    Attributes
    ----------
    fluence_per_m2 : numpy.ndarray
        Fluence :math:`F` per emitted track metre per photon, 1/m², shape ``(N,)``.
    incoming_direction : numpy.ndarray
        Unit direction of the arriving ray, shape ``(N, 3)``.
    arrival_time_ns : numpy.ndarray
        Arrival time :math:`t` of the unscattered light, ns, shape ``(N,)``.
    """

    fluence_per_m2: np.ndarray
    incoming_direction: np.ndarray
    arrival_time_ns: np.ndarray


class SpectrumEstimate(NamedTuple):
    """Monte Carlo estimate of a spectrum, shape ``(F,)`` over the frequencies.

    Attributes
    ----------
    mean : numpy.ndarray
        Mean over the batches, complex.
    standard_error : numpy.ndarray
        Spread of the batch means over ``sqrt(batches)``; the real and the
        imaginary spread are stored separately as the real and imaginary
        part of this complex array.
    """

    mean: np.ndarray
    standard_error: np.ndarray


class RayCountEstimate(NamedTuple):
    """Ray-counting estimate of the unscattered fluence at one point.

    Attributes
    ----------
    fluence_per_m2 : float
        Estimated fluence, 1/m².
    standard_error_per_m2 : float
        Statistical error of the estimate, 1/m².
    edge_fraction : float
        Fraction of the accepted rays that lie in the outer 10 % of the
        sampling box; near 0 when the box is wide enough.
    """

    fluence_per_m2: float
    standard_error_per_m2: float
    edge_fraction: float


class BallisticRoot(NamedTuple):
    """Emission point whose cone ray reaches a receiver.

    Attributes
    ----------
    distance_m : float
        Distance :math:`a` from the segment start, m; outside ``[0, L_seg)`` the
        ray starts off the segment. ``-inf`` for a closed cone.
    azimuth_rad : float
        Cone azimuth :math:`\\phi` of that ray, rad.
    """

    distance_m: float
    azimuth_rad: float


class ConeFrame(NamedTuple):
    """Right-handed orthonormal frame of a segment: ``cross(first, second) == axis``."""

    axis: np.ndarray
    first: np.ndarray
    second: np.ndarray


class EmissionInterval(NamedTuple):
    """Stretch ``[low_m, high_m]`` of the segment, in metres from its start."""

    low_m: float
    high_m: float


@dataclass(frozen=True)
class _DirectedRays:
    """Directed rays and a receiver, after projection (step 1).

    Attributes
    ----------
    starts_m, unit_vectors : numpy.ndarray
        Emission points and directions, shape ``(N, 3)``.
    detector_m : numpy.ndarray
        Receiver, shape ``(3,)``.
    closest_flight_m : numpy.ndarray
        Flight :math:`d` at the closest approach of each ray, clipped at 0, shape ``(N,)``.
    single : bool
        True when the call passed one ray, so the result drops the ray axis.
    """

    starts_m: np.ndarray
    unit_vectors: np.ndarray
    detector_m: np.ndarray
    closest_flight_m: np.ndarray
    single: bool


@dataclass(frozen=True)
class _EmissionNodes:
    """Quadrature nodes ``(a, phi)`` of the emission domain, all of shape ``(M,)``.

    ``weights_m`` is the weight of ``da dphi / (2 pi)``, in metres.
    """

    distance_m: np.ndarray
    azimuth_rad: np.ndarray
    weights_m: np.ndarray


@dataclass(frozen=True)
class _FlightQuadrature:
    """Settings of the adaptive flight integral (see :func:`directed_first_order`).

    Attributes
    ----------
    epsabs, epsrel : float
        Absolute and relative tolerance of one adaptive panel.
    limit : int
        Subdivision limit of one adaptive panel.
    panels : int
        Number of closest-approach panels.
    """

    epsabs: float
    epsrel: float
    limit: int
    panels: int


def phase_function(cosine: ArrayLike, medium: Medium, *, kind: str = "hg",
                   degree: int | None = None) -> np.ndarray:
    r"""Scattering kernel per steradian, normalised to one over the sphere.

    Full Henyey-Greenstein,

    .. math:: p(x) = \frac{1 - g^2}{4\pi\,(1 + g^2 - 2 g x)^{3/2}},

    which needs no special case at :math:`g = 0`: it gives :math:`1/(4\pi)`.
    The truncated kernel keeps degrees :math:`0..L` of its Legendre series,

    .. math:: p_L(x) = \sum_{l \le L} \frac{2l + 1}{4\pi}\, g^l P_l(x),

    and is isotropic for every :math:`g` at :math:`L = 0`.

    Parameters
    ----------
    cosine : array_like
        Cosine :math:`x` of the turn angle, any shape.
    medium : Medium
        Provides :math:`g`.
    kind : {"hg", "truncated"}
        Full or truncated kernel.
    degree : int, optional
        :math:`L`; required for ``kind="truncated"``.

    Returns
    -------
    numpy.ndarray
        Kernel in 1/sr, same shape as ``cosine``.

    Example
    -------
    Forward scattering at :math:`g = 0.5` is :math:`(1+g)/((1-g)^2\,4\pi) = 6/(4\pi)`:

    >>> medium = Medium(absorption_per_m=1., scattering_per_m=1., g=0.5, group_index=1.)
    >>> bool(np.isclose(phase_function(1., medium), 6 / (4 * np.pi)))
    True
    >>> bool(np.isclose(phase_function(0., Medium(1., 1., g=0., group_index=1.)), 1 / (4 * np.pi)))
    True

    The truncated kernel at :math:`L = 1` and :math:`x = 1` is
    :math:`(1 + 3g)/(4\pi) = 2.5/(4\pi)`, since :math:`P_0 = P_1 = 1`:

    >>> bool(np.isclose(phase_function(1., medium, kind="truncated", degree=1), 2.5 / (4 * np.pi)))
    True
    """
    x = np.asarray(cosine, float)
    g = required_asymmetry(medium, "the segment reference")
    if kind == "hg":
        return (1 - g * g) / (4 * np.pi * (1 + g * g - 2 * g * x) ** 1.5)
    if kind != "truncated":
        raise ValueError("kind must be 'hg' or 'truncated'")
    if degree is None:
        raise ValueError("the truncated kernel needs an explicit degree")
    ell = np.arange(int(degree) + 1)
    weights = (2 * ell + 1) * g ** ell / (4 * np.pi)
    return np.tensordot(weights, eval_legendre(ell.reshape((-1,) + (1,) * x.ndim),
                                               x[None, ...]), axes=1)


def directed_first_order(omega: ArrayLike, sources_m: ArrayLike, directions: ArrayLike,
                         detector_m: ArrayLike, medium: Medium, *, kind: str = "hg",
                         degree: int | None = None, epsabs: float = _DEFAULT_EPSABS,
                         epsrel: float = _DEFAULT_EPSREL, limit: int = _DEFAULT_LIMIT,
                         panels: int = _DEFAULT_PANELS) -> np.ndarray:
    r"""Once-scattered spectrum of directed point flashes, by one quadrature.

    A photon leaves ``sources_m`` along a unit vector :math:`n`, scatters once
    at distance :math:`d` along that ray and continues to the receiver
    :math:`R`:

    .. math::

        K_1(\omega) = \int_0^\infty \mu_s\, e^{-\mu_t d}\, p(\cos\theta)\,
            \frac{e^{-\mu_t l}}{l^2}\, e^{i\omega (d + l)/v}\,\mathrm{d}d,
        \qquad l = |R - (x_0 + d\,n)|,

    with :math:`\cos\theta` the turn angle at the scattering point. The
    :math:`1/l^2` spreading factor is the only singular feature. For an
    off-ray receiver, the quadrature is told where each ray's closest
    approach sits. A receiver within 1e-12 m of the forward ray, its emission
    point included, triggers ValueError because the on-ray integral diverges.
    The tail is cut 40 extinction lengths beyond the last closest approach
    (the dropped part is :math:`e^{-40} \approx 4\cdot 10^{-18}`).

    Parameters
    ----------
    omega : array_like
        Angular frequencies, rad/ns, shape ``(F,)`` or scalar.
    sources_m, directions : array_like
        Emission points (m) and unit directions, shape ``(3,)`` or ``(N, 3)``;
        they broadcast against each other, so one call can carry a whole set
        of emission points and cone azimuths.
    detector_m : array_like
        Receiver, m, shape ``(3,)``.
    medium : Medium
        Water of the band.
    kind, degree
        Phase function, see :func:`phase_function`.
    epsabs, epsrel, limit
        Absolute and relative tolerance and subdivision limit of one adaptive
        panel (``scipy.integrate.quad_vec``).
    panels : int
        Number of closest-approach panels; see ``_integrate_flights``.

    Returns
    -------
    numpy.ndarray
        Complex, photons per square metre per photon from each ray, shape
        ``(N, F)``, or ``(F,)`` for a single ray.

    Example
    -------
    No scattering gives zero:

    >>> directed_first_order(omega=0., sources_m=[0., 0., 0.], directions=[0., 0., 1.],
    ...                      detector_m=[1., 0., 0.],
    ...                      medium=Medium(absorption_per_m=1., scattering_per_m=0.,
    ...                                    g=0., group_index=1.)).tolist()
    [0j]

    With isotropic scattering, :math:`\mu_s = \mu_t = 1` and receiver at
    distance 1 from the ray, the integral at :math:`\omega = 0` is
    :math:`\int_0^\infty e^{-d - l}/(4\pi l^2)\,\mathrm{d}d`,
    :math:`l = \sqrt{1 + (d - d_0)^2}`; a Gauss rule on :math:`[0, 40]` checks it:

    >>> medium = Medium(absorption_per_m=1e-9, scattering_per_m=1., g=0., group_index=1.)
    >>> value = directed_first_order(omega=0., sources_m=[0., 0., 0.], directions=[0., 0., 1.],
    ...                              detector_m=[1., 0., 0.], medium=medium)[0].real
    >>> nodes, weights = roots_legendre(400)
    >>> d = 20 * (nodes + 1)
    >>> l = np.sqrt(1 + d ** 2)
    >>> reference = 20 * np.sum(weights * np.exp(-d - l) / (4 * np.pi * l ** 2))
    >>> bool(np.isclose(value, reference, rtol=1e-6))
    True
    """
    omega_rad_per_ns = np.atleast_1d(np.asarray(omega, float))
    # 1. Project each directed ray onto the receiver's closest approach.
    rays = _directed_rays(sources_m=sources_m, directions=directions, detector_m=detector_m)

    def integrand(flight_m):
        return _flight_kernel(flight_m=flight_m, rays=rays, omega=omega_rad_per_ns,
                              medium=medium, kind=kind, degree=degree)

    # 2. Integrate its flight and turn over closest-approach panels.
    quadrature = _FlightQuadrature(epsabs=epsabs, epsrel=epsrel, limit=limit, panels=panels)
    return _integrate_flights(integrand=integrand, rays=rays, n_omega=len(omega_rad_per_ns),
                              extinction_per_m=medium.extinction_per_m,
                              quadrature=quadrature)


def _directed_rays(*, sources_m, directions, detector_m) -> _DirectedRays:
    """Project each displacement along the ray and reject a singular hit.

    The distance to the forward half-ray is the impact parameter in front of
    the source and the distance to the source behind it; at the emission
    point itself, ``l = d`` and the integrand is ``1/d**2``, as divergent as
    on the ray.
    """
    starts = np.asarray(sources_m, float)
    unit_vectors = np.asarray(directions, float)
    single = starts.ndim == 1 and unit_vectors.ndim == 1
    starts, unit_vectors = np.atleast_2d(starts), np.atleast_2d(unit_vectors)
    starts, unit_vectors = np.broadcast_arrays(starts, unit_vectors)
    receiver = np.asarray(detector_m, float)
    if receiver.shape != (3,) or starts.shape[1:] != (3,) or unit_vectors.shape[1:] != (3,):
        raise ValueError("sources, directions and detector must be 3-vectors")
    if not np.allclose(np.linalg.norm(unit_vectors, axis=1), 1, atol=_UNIT_NORM_TOLERANCE):
        raise ValueError("directions must be unit vectors")
    relative = receiver[None, :] - starts
    along = np.einsum("ij,ij->i", relative, unit_vectors)
    impact = np.sqrt(np.maximum(np.einsum("ij,ij->i", relative, relative)
                                - along ** 2, 0.0))
    to_half_ray = np.where(along > 0, impact, np.sqrt(np.einsum("ij,ij->i", relative, relative)))
    if np.any(to_half_ray < _ON_RAY_M):
        raise ValueError("A receiver sits on an emission ray; the 1/l**2 "
                         "integrand is not integrable there")
    return _DirectedRays(starts_m=starts, unit_vectors=unit_vectors, detector_m=receiver,
                         closest_flight_m=np.maximum(along, 0.0), single=single)


def _flight_kernel(*, flight_m, rays, omega, medium, kind, degree):
    r"""Integrand of :math:`K_1`: two exponential flights and one turn.

    :math:`\mu_s\, p(\cos\theta)\, e^{-\mu_t (d + l)}\, l^{-2}\,
    e^{i\omega (d + l)/v}`, flattened over ``(ray, frequency)``.
    """
    gap = rays.detector_m[None, :] - (rays.starts_m + flight_m * rays.unit_vectors)
    ell = np.sqrt(np.einsum("ij,ij->i", gap, gap))
    cos_turn = np.einsum("ij,ij->i", gap, rays.unit_vectors) / ell
    kernel = phase_function(cos_turn, medium, kind=kind, degree=degree)
    amplitude = (medium.scattering_per_m * kernel
                 * np.exp(-medium.extinction_per_m * (flight_m + ell)) / ell ** 2)
    return (amplitude[:, None]
            * np.exp(1j * omega[None, :] * (flight_m + ell)[:, None] / medium.speed_m_per_ns)).ravel()


def _integrate_flights(*, integrand, rays, n_omega, extinction_per_m, quadrature):
    """Integrate the flight kernel over ``d`` in panels at the closest approaches.

    The integrand of each ray peaks at its closest approach. One panel per ray
    would cost one adaptive call per emission node (``M`` of them in
    :func:`segment_first_order`), so the peaks are summarised by
    ``quadrature.panels`` quantiles and the adaptive rule is left to find the
    rest; ``panels`` trades cost against that reliance. The
    range stops ``_TAIL_EXTINCTION_LENGTHS`` extinction lengths past the last
    peak.

    Returns the complex integral, shape ``(rays, n_omega)``, or ``(n_omega,)``
    for a single ray.
    """
    peaks = rays.closest_flight_m
    far = float(peaks.max()) + _TAIL_EXTINCTION_LENGTHS / extinction_per_m
    if len(peaks) <= quadrature.panels:
        marks = np.unique(peaks)
    else:
        marks = np.unique(np.quantile(peaks, np.linspace(0, 1, int(quadrature.panels))))
    breaks = np.unique(np.concatenate([[0.0], marks, [far]]))
    total = np.zeros(len(rays.unit_vectors) * n_omega, complex)
    for lo, hi in zip(breaks, breaks[1:]):
        if hi <= lo:
            continue
        inside = [float(p) for p in np.unique(peaks[(peaks > lo) & (peaks < hi)])]
        hints = inside if 0 < len(inside) <= _MAX_INTERIOR_PEAK_HINTS else None
        value, _ = quad_vec(integrand, lo, hi, epsabs=quadrature.epsabs,
                            epsrel=quadrature.epsrel, limit=quadrature.limit, points=hints)
        total += value
    total = total.reshape((len(rays.unit_vectors), n_omega))
    return total[0] if rays.single else total


@dataclass(frozen=True)
class SegmentGeometry:
    r"""The part of a cone segment this reference needs, in plain numbers.

    Attributes
    ----------
    start_m : tuple of float
        Start :math:`x_0` of the track, m.
    direction : tuple of float
        Unit vector :math:`u` along the track.
    length_m : float
        Track length :math:`L_{\rm seg}`, m.
    beta : float
        Particle speed over :math:`c`.
    phase_index : float
        Phase refractive index :math:`n` of the water.
    photons_per_m : float
        Cherenkov photons :math:`N'` emitted per metre of track in the band, 1/m.
    start_time_ns : float
        Time :math:`t_0` at which the particle is at ``start_m``, ns.
    """
    start_m: tuple[float, float, float]
    direction: tuple[float, float, float]
    length_m: float
    beta: float
    phase_index: float
    photons_per_m: float
    start_time_ns: float = 0.0

    @classmethod
    def of(cls, segment: _ConeSegment) -> "SegmentGeometry":
        """Read the geometric and emission fields from a cone segment.

        >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
        ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
        >>> SegmentGeometry.of(segment).length_m
        2.0
        """
        if isinstance(segment, cls):
            return segment
        return cls(start_m=tuple(segment.start_m), direction=tuple(segment.direction),
                   length_m=float(segment.length_m), beta=float(segment.beta),
                   phase_index=float(segment.phase_index), photons_per_m=float(segment.photons_per_m),
                   start_time_ns=float(segment.start_time_ns))

    @property
    def cone_cosine(self) -> float:
        """Cherenkov cosine 1 / (beta * phase_index) for an open cone.

        >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
        ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
        >>> segment.cone_cosine
        0.5
        """
        return 1 / (self.beta * self.phase_index)

    @property
    def sin_theta_c(self) -> float:
        """Sine of the Cherenkov angle, ``sqrt(1 - cone_cosine**2)``; zero for a closed cone.

        >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
        ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
        >>> float(segment.sin_theta_c) == float(np.sqrt(3) / 2)
        True
        """
        return np.sqrt(max(1 - self.cone_cosine * self.cone_cosine, 0.0))

    @property
    def particle_speed_m_per_ns(self) -> float:
        """Speed of the emitting particle, beta times the vacuum light speed.

        Not the group speed :math:`v` of light in the water, which is
        ``medium.speed_m_per_ns``.

        >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
        ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
        >>> segment.particle_speed_m_per_ns == C_VACUUM_M_PER_NS
        True
        """
        return self.beta * C_VACUUM_M_PER_NS

    def frame(self) -> ConeFrame:
        """Return the segment axis and two transverse unit vectors.

        The caller supplies a unit segment direction. Crossing it with the
        Cartesian axis least aligned with it avoids a vanishing cross product.

        >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
        ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
        >>> axis, first, second = segment.frame()
        >>> np.allclose(np.cross(first, second), axis)
        True
        """
        u = np.asarray(self.direction, float)
        helper = np.eye(3)[int(np.argmin(np.abs(u)))]
        e1 = np.cross(u, helper)
        e1 /= np.linalg.norm(e1)
        return ConeFrame(axis=u, first=e1, second=np.cross(u, e1))

    def cone_directions(self, azimuths: ArrayLike) -> np.ndarray:
        r"""Return a unit emission vector at each azimuth in radians.

        .. math:: \hat n(\phi) = \cos\theta_C\, u + \sin\theta_C (\cos\phi\, e_1 + \sin\phi\, e_2).

        For an open cone each vector projects onto the segment axis with
        cosine ``cone_cosine``, regardless of azimuth. For a closed cone
        these are not unit vectors.

        >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
        ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
        >>> segment.cone_directions([0., np.pi])[:, 2].tolist()
        [0.5, 0.5]
        """
        u, e1, e2 = self.frame()
        azimuths = np.atleast_1d(np.asarray(azimuths, float))
        return (self.cone_cosine * u[None, :]
                + self.sin_theta_c * (np.cos(azimuths)[:, None] * e1[None, :]
                                      + np.sin(azimuths)[:, None] * e2[None, :]))

    def ballistic_root(self, detector_m: ArrayLike) -> BallisticRoot:
        r"""Emission point whose cone ray reaches the receiver, and its azimuth.

        With receiver coordinates (along, impact) relative to the track, the
        cone requires :math:`(\text{along} - a)/\text{impact} = \cos\theta_C/\sin\theta_C`,
        so :math:`a = \text{along} - \text{impact}\,\cos\theta_C/\sin\theta_C`; the
        transverse displacement fixes the azimuth. ``a`` outside ``[0, L_seg)``
        means the cone never reaches that receiver, and the once-scattered
        integrand is then free of an interior near-ray peak. A closed cone
        (``beta * phase_index <= 1``) reaches no receiver, so its root is
        ``-inf``, without dividing by ``sin(theta_C) = 0``.

        Parameters
        ----------
        detector_m : array_like
            Receiver, m, shape ``(3,)``.

        Returns
        -------
        BallisticRoot
            ``(distance_m, azimuth_rad)``.

        Example
        -------
        At :math:`n = 2`, :math:`\beta = 1` (:math:`\mu = 1/2`,
        :math:`\sin\theta_C = \sqrt3/2`) a receiver on the first transverse axis at
        impact :math:`\sqrt3/2` and along 1.5 has :math:`a = 1.5 - 0.5 = 1`:

        >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
        ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
        >>> root = segment.ballistic_root([0., np.sqrt(3) / 2, 1.5])
        >>> round(float(root.distance_m), 12), round(float(root.azimuth_rad), 12)
        (1.0, 0.0)
        """
        u, e1, e2 = self.frame()
        relative = np.asarray(detector_m, float) - np.asarray(self.start_m, float)
        along = float(relative @ u)
        across = relative - along * u
        impact = float(np.linalg.norm(across))
        azimuth = float(np.arctan2(across @ e2, across @ e1)) if impact > 0 else 0.0
        if self.sin_theta_c == 0.0:
            return BallisticRoot(distance_m=-np.inf, azimuth_rad=azimuth)
        return BallisticRoot(distance_m=along - impact * self.cone_cosine / self.sin_theta_c,
                             azimuth_rad=azimuth)


def segment_ballistic_field(points_m: ArrayLike, segment: _ConeSegment,
                            medium: Medium) -> BallisticField:
    r"""Unscattered cone fluence at arbitrary points, with its arrival data.

    The unscattered fluence at a point receiver, written as a field so that it
    can be scattered once more. At transverse radius :math:`\rho` from the
    track, the cone ray that arrives travelled :math:`\rho/\sin\theta_C`;
    uniform azimuth contributes :math:`1/(2\pi\rho)`, and projecting the cone
    rays onto a cylindrical surface supplies the remaining
    :math:`1/\sin\theta_C`:

    .. math::

        F(x) = \frac{N'\, e^{-\mu_t \rho/\sin\theta_C}}{2\pi\,\rho\,\sin\theta_C},
        \qquad a = \text{along} - \rho\,\cos\theta_C/\sin\theta_C \in [0, L_{\rm seg}),

    .. math::

        t(x) = t_0 + \frac{a}{\beta c} + \frac{\rho/\sin\theta_C}{v}.

    The emission root :math:`a`, the flight, the incoming direction and the
    time all follow the exact straight segment. Points the cone never reaches
    get zero fluence, and so does every point when the cone is closed
    (``beta * phase_index <= 1``, no Cherenkov light; there
    ``sin(theta_C) = 0`` would divide). The direction and time of an unlit
    point are finite placeholders that carry no weight.

    Parameters
    ----------
    points_m : array_like
        Receivers, m, shape ``(N, 3)`` or ``(3,)``.
    segment : SegmentGeometry or object with its fields
        The cone segment.
    medium : Medium
        Water of the band; provides :math:`\mu_t` and :math:`v`.

    Returns
    -------
    BallisticField
        ``(fluence_per_m2, incoming_direction, arrival_time_ns)``.

    Example
    -------
    :math:`\beta = 1`, :math:`n = 2`, :math:`\sin\theta_C = \sqrt3/2`, a point
    at :math:`\rho = \sqrt3/2` m lit from :math:`a = 1` m has flight 1 m, so
    with :math:`\mu_t = 1/\text{m}` the fluence is
    :math:`e^{-1}/(2\pi \cdot 3/4)`:

    >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
    ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
    >>> medium = Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)
    >>> field = segment_ballistic_field(points_m=[[0., np.sqrt(3) / 2, 1.5]],
    ...                                 segment=segment, medium=medium)
    >>> round(float(field.fluence_per_m2[0]), 6), round(float(np.exp(-1) / (1.5 * np.pi)), 6)
    (0.078066, 0.078066)

    A point behind the cone gets zero:

    >>> segment_ballistic_field(points_m=[[1., 0., -1.]], segment=segment,
    ...                         medium=medium).fluence_per_m2.tolist()
    [0.0]
    """
    geometry = SegmentGeometry.of(segment)
    x = np.atleast_2d(np.asarray(points_m, float))
    x0 = np.asarray(geometry.start_m, float)
    u = np.asarray(geometry.direction, float)
    cone_cosine = geometry.cone_cosine
    sin_theta_c = geometry.sin_theta_c
    relative = x - x0
    if sin_theta_c == 0.0:
        unlit = np.zeros(len(x))
        return BallisticField(fluence_per_m2=unlit, incoming_direction=np.zeros_like(x),
                              arrival_time_ns=unlit + geometry.start_time_ns)
    along = relative @ u
    impact_m = np.linalg.norm(relative - along[:, None] * u, axis=1)
    clamped_impact_m = np.maximum(impact_m, _MIN_RADIUS_M)
    root = along - clamped_impact_m * cone_cosine / sin_theta_c
    distance = clamped_impact_m / sin_theta_c
    lit = (root >= 0) & (root < geometry.length_m) & (impact_m > 0)
    fluence = np.where(lit, geometry.photons_per_m
                       * np.exp(-medium.extinction_per_m * distance)
                       / (2 * np.pi * clamped_impact_m * sin_theta_c), 0.0)
    incoming = (x - (x0 + root[:, None] * u)) / np.maximum(distance, _MIN_RADIUS_M)[:, None]
    time = (geometry.start_time_ns + root / geometry.particle_speed_m_per_ns
            + distance / medium.speed_m_per_ns)
    return BallisticField(fluence_per_m2=fluence, incoming_direction=incoming,
                          arrival_time_ns=time)


def _polar_sectors(*, root, length, half_width):
    """Polar-angle ranges in which the emission rectangle is visible.

    The emission domain is ``a`` in ``[0, length]`` and one full turn of the
    cone azimuth, the latter rescaled to a transverse length so that the two
    coordinates are comparable. Seen from a centre inside the rectangle every
    direction meets it, and the corners split the circle into four sectors.
    Seen from a centre outside it — a cone that just misses the receiver, where
    the integrand still has that peak sitting beyond the segment end — only one
    arc meets it, and the corners split that arc instead. Both cases are
    returned as a list of ranges, each with a smooth radial extent inside it.
    """
    corners = np.array([(0.0 - root, -half_width), (length - root, -half_width),
                        (length - root, half_width), (0.0 - root, half_width)])
    angles = np.arctan2(corners[:, 1], corners[:, 0])
    inside = (0.0 <= root <= length) and half_width > 0
    if inside:
        ordered = np.sort(angles % (2 * np.pi))
        return [(float(ordered[i]),
                 float(ordered[(i + 1) % 4] + (2 * np.pi if i == 3 else 0.0)))
                for i in range(4)]
    # Outside: unwrap the corner angles around the direction of the rectangle's
    # centre, then the visible arc is simply their span.
    middle = float(np.arctan2(0.0, length / 2 - root))
    shifted = np.sort(middle + np.angle(np.exp(1j * (angles - middle))))
    return [(float(lo), float(hi)) for lo, hi in zip(shifted, shifted[1:]) if hi > lo]


def _polar_extent(*, psi, root, length, half_width):
    """Entry and exit radii of the rectangle along each direction ``psi``.

    Slab clipping, so it works whether the centre is inside the rectangle
    (entry radius zero) or outside it.
    """
    cos, sin = np.cos(psi), np.sin(psi)
    near = np.zeros(psi.shape)
    far = np.full(psi.shape, np.inf)
    for component, low, high in ((cos, 0.0 - root, length - root),
                                 (sin, -half_width, half_width)):
        with np.errstate(divide="ignore", invalid="ignore"):
            first = np.where(np.abs(component) > _NEAR_PARALLEL, low / component, -np.inf)
            second = np.where(np.abs(component) > _NEAR_PARALLEL, high / component, np.inf)
        lower = np.minimum(first, second)
        upper = np.maximum(first, second)
        parallel = np.abs(component) <= _NEAR_PARALLEL
        outside = parallel & ((low > 0) | (high < 0))
        near = np.maximum(near, np.where(parallel, 0.0, lower))
        far = np.minimum(far, np.where(parallel, np.inf, upper))
        far = np.where(outside, 0.0, far)
    return near, np.maximum(far, near)


def segment_first_order(omega: ArrayLike, segment: _ConeSegment, detector_m: ArrayLike,
                        medium: Medium, *, kind: str = "hg", degree: int | None = None,
                        longitudinal_order: int = 32, azimuth_order: int = 64,
                        radial_order: int = 24, polar_order: int = 24,
                        product_rule: bool = False, epsabs: float = _DEFAULT_EPSABS,
                        epsrel: float = _DEFAULT_EPSREL, limit: int = _DEFAULT_LIMIT,
                        panels: int = _DEFAULT_PANELS) -> np.ndarray:
    r"""Once-scattered spectrum of a finite straight Cherenkov segment.

    The emission-point and cone-azimuth integrals are explicit; the flight
    integral inside each of them is :func:`directed_first_order`. Every
    emission point carries its own time ``t0 + a / (beta c)``, so the
    longitudinal phase is never averaged. The code sums, over nodes
    :math:`(a_k, \phi_k)` with weights :math:`w_k` (of
    :math:`\mathrm{d}a\,\mathrm{d}\phi/(2\pi)`),

    .. math::

        K_{\rm seg}(\omega) = N' \sum_k w_k\,
            e^{i\omega (t_0 + a_k/(\beta c))}\,
            K_1\bigl(\omega;\, x_0 + a_k u,\; n(\phi_k)\bigr),

    the quadrature of

    .. math::

        N' \int_0^{L_{\rm seg}} \mathrm{d}a\, \frac{1}{2\pi}\int_0^{2\pi} \mathrm{d}\phi\;
        e^{i\omega (t_0 + a/(\beta c))}\, K_1(\omega;\, x_0 + a u,\; \hat n(\phi)),
        \qquad \hat n(\phi) = \cos\theta_C\, u + \sin\theta_C(\cos\phi\, e_1 + \sin\phi\, e_2).

    When the cone reaches the receiver ballistically, the once-scattered
    integrand has an integrable :math:`1/\varrho` peak at that emission point
    and azimuth: photons scattered by a vanishing angle just before the receiver
    arrive from rays passing arbitrarily close to it. Near the root, a ray
    that passes the receiver at distance :math:`\varrho` contributes a flight
    integral close to :math:`\int \mathrm{d}s/(s^2 + \varrho^2) = \pi/\varrho`.
    The emission measure in polar coordinates is
    :math:`\varrho\,\mathrm{d}\varrho\,\mathrm{d}\psi/(2\pi\lambda)`, with
    :math:`\lambda` the length that rescales the azimuth, so the factor
    :math:`\varrho` cancels the peak. A product rule in
    ``(a, phi)`` converges very slowly against such a peak, and it converges
    slowly again when the peak sits just *outside* the segment, which happens
    whenever the cone almost reaches the receiver. Both cases are handled by
    integrating in polar coordinates centred on that point, inside or outside
    the domain, with the azimuth rescaled into a transverse distance first; the
    polar Jacobian cancels the peak exactly and the rectangle is clipped
    sector by sector. ``radial_order`` and ``polar_order`` control it.

    ``product_rule=True`` selects the plain tensor rule in ``(a, phi)``
    instead, with ``longitudinal_order`` and ``azimuth_order``. It is there as
    an independent second discretisation, not as the default: for geometries
    far from any ballistic root the two agree to many digits, and where they
    do not the polar rule is the one that converges. Convergence must be
    checked by raising the orders, never assumed.

    A closed cone (``beta * phase_index <= 1``) emits no Cherenkov light, so
    its spectrum is zero; neither rule is evaluated, since the cone
    directions of :meth:`SegmentGeometry.cone_directions` are not unit
    vectors there and the polar rule would divide by ``sin(theta_C) = 0``.

    Parameters
    ----------
    omega : array_like
        Angular frequencies, rad/ns, shape ``(F,)`` or scalar.
    segment : SegmentGeometry or object with its fields
        The track.
    detector_m : array_like
        Receiver, m, shape ``(3,)``.
    medium : Medium
        Water of the band.
    kind, degree
        Phase function, see :func:`phase_function`.
    longitudinal_order, azimuth_order : int
        Gauss-Legendre nodes along the track and uniform azimuths of the
        product rule.
    radial_order, polar_order : int
        Gauss-Legendre nodes in radius and in polar angle per sector.
    product_rule : bool
        Use the tensor rule instead of the polar rule.
    epsabs, epsrel, limit, panels
        Flight quadrature, see :func:`directed_first_order`.

    Returns
    -------
    numpy.ndarray
        Complex spectrum per emitted photon, 1/m², shape ``(F,)``.

    Example
    -------
    The receiver lies behind the cone. With no scattering the spectrum is
    exactly zero. With scattering, the product rule is run at
    ``longitudinal_order`` 4 and 8 (``azimuth_order`` 8 and 16); the two agree
    to 1 %, which shows the convergence of the rule on this geometry:

    >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
    ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
    >>> unscattered = Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)
    >>> segment_first_order(omega=0., segment=segment, detector_m=[1., 0., -1.],
    ...                     medium=unscattered, product_rule=True,
    ...                     longitudinal_order=2, azimuth_order=2).tolist()
    [0j]
    >>> scattering = Medium(absorption_per_m=1., scattering_per_m=1., g=0., group_index=1.)
    >>> coarse, fine = (segment_first_order(omega=0., segment=segment, detector_m=[1., 0., -1.],
    ...                                     medium=scattering, product_rule=True,
    ...                                     longitudinal_order=order, azimuth_order=2 * order)[0].real
    ...                 for order in (4, 8))
    >>> bool(abs(coarse - fine) < 0.01 * fine)
    True

    The polar rule and the product rule discretise the same integral; at a
    receiver far from the cone they agree:

    >>> polar, product = (segment_first_order(omega=0., segment=segment,
    ...                                       detector_m=[1., 0., -1.], medium=scattering,
    ...                                       product_rule=flag, longitudinal_order=16,
    ...                                       azimuth_order=32)[0].real
    ...                   for flag in (False, True))
    >>> bool(abs(polar - product) < 0.01 * product)
    True
    """
    omega_rad_per_ns = np.atleast_1d(np.asarray(omega, float))
    geometry = SegmentGeometry.of(segment)
    receiver_m = np.asarray(detector_m, float)
    # Limit: a closed cone emits no Cherenkov light.
    if geometry.beta * geometry.phase_index <= 1:
        return np.zeros(len(omega_rad_per_ns), complex)
    # A1. Ballistic root of the receiver: where the integrand peaks.
    root = geometry.ballistic_root(receiver_m)
    # A2. Emission nodes (a, phi) with weights of da dphi / (2 pi).
    if product_rule:
        batches = iter([_product_nodes(length_m=geometry.length_m,
                                       longitudinal_order=longitudinal_order,
                                       azimuth_order=azimuth_order)])
    else:
        batches = _polar_nodes(geometry=geometry, receiver_m=receiver_m, root=root,
                               polar_order=polar_order, radial_order=radial_order)
    # A3-A4. Sum N' w exp(i omega t_k) K_1 over the nodes.
    quadrature = _FlightQuadrature(epsabs=epsabs, epsrel=epsrel, limit=limit, panels=panels)
    total = np.zeros(len(omega_rad_per_ns), complex)
    for nodes in batches:
        total += _segment_contribution(nodes=nodes, geometry=geometry,
                                       receiver_m=receiver_m, omega=omega_rad_per_ns,
                                       medium=medium, kind=kind, degree=degree,
                                       quadrature=quadrature)
    return total


def _segment_contribution(*, nodes: _EmissionNodes, geometry: SegmentGeometry,
                          receiver_m, omega, medium, kind, degree,
                          quadrature: _FlightQuadrature) -> np.ndarray:
    r"""Sum :math:`N' w_k e^{i\omega t_k} K_1` over one batch of emission nodes, shape ``(F,)``."""
    a, phi, weight = nodes.distance_m, nodes.azimuth_rad, nodes.weights_m
    sources = (np.asarray(geometry.start_m, float)[None, :]
               + a[:, None] * np.asarray(geometry.direction, float)[None, :])
    rays = geometry.cone_directions(phi)
    inner = directed_first_order(omega=omega, sources_m=sources, directions=rays,
                                 detector_m=receiver_m, medium=medium, kind=kind,
                                 degree=degree, epsabs=quadrature.epsabs,
                                 epsrel=quadrature.epsrel, limit=quadrature.limit,
                                 panels=quadrature.panels)
    phase = np.exp(1j * omega[None, :] * (geometry.start_time_ns
                                          + a[:, None] / geometry.particle_speed_m_per_ns))
    return (weight[:, None] * geometry.photons_per_m * phase * inner).sum(axis=0)


def _product_nodes(*, length_m, longitudinal_order, azimuth_order) -> _EmissionNodes:
    """Map a Legendre rule to the segment and take uniform azimuths."""
    nodes, weights = roots_legendre(int(longitudinal_order))
    half = length_m / 2
    a = half * (nodes + 1)
    phi = 2 * np.pi * np.arange(int(azimuth_order)) / int(azimuth_order)
    grid_a = np.repeat(a, len(phi))
    grid_phi = np.tile(phi, len(a))
    weight = np.repeat(half * weights, len(phi)) / len(phi)
    return _EmissionNodes(distance_m=grid_a, azimuth_rad=grid_phi, weights_m=weight)


def _polar_nodes(*, geometry: SegmentGeometry, receiver_m, root: BallisticRoot,
                 polar_order, radial_order) -> Iterator[_EmissionNodes]:
    r"""Build one emission rule per visible sector of the rectangle.

    Polar coordinates :math:`(\rho, \psi)` centred on the ballistic root
    :math:`(a_0, \phi_0)`, with the azimuth scaled to a transverse distance
    by the lever :math:`\lambda`:
    :math:`a = a_0 + \rho\cos\psi`, :math:`\phi = \phi_0 + \rho\sin\psi/\lambda`.
    The weight of :math:`\mathrm{d}a\,\mathrm{d}\phi/(2\pi)` is
    :math:`\rho\,\mathrm{d}\rho\,\mathrm{d}\psi/(2\pi\lambda)`.
    """
    x0 = np.asarray(geometry.start_m, float)
    u = np.asarray(geometry.direction, float)
    # Measure the azimuth as the transverse distance it moves the ray at the
    # receiver, so that one polar radius means the same thing along both axes.
    lever = max(np.linalg.norm(receiver_m - (x0 + root.distance_m * u)), _MIN_AZIMUTH_LEVER_M) \
        * geometry.sin_theta_c
    half_width = np.pi * lever
    psi_nodes, psi_weights = roots_legendre(int(polar_order))
    rho_nodes, rho_weights = roots_legendre(int(radial_order))
    for lo, hi in _polar_sectors(root=root.distance_m, length=geometry.length_m,
                                  half_width=half_width):
        half = (hi - lo) / 2
        psi = lo + half * (psi_nodes + 1)
        near, far = _polar_extent(psi=psi, root=root.distance_m, length=geometry.length_m,
                                  half_width=half_width)
        span = far - near
        rho = near[:, None] + span[:, None] * (rho_nodes[None, :] + 1) / 2
        # The polar Jacobian rho is what removes the 1/rho peak; the 1/lever
        # turns the transverse coordinate back into an azimuth measure.
        weight = (half * psi_weights)[:, None] * (span[:, None] / 2) \
            * rho_weights[None, :] * rho / (2 * np.pi * lever)
        a = root.distance_m + rho * np.cos(psi)[:, None]
        phi = root.azimuth_rad + rho * np.sin(psi)[:, None] / lever
        keep = weight != 0
        if not np.any(keep):
            continue
        yield _EmissionNodes(distance_m=a[keep], azimuth_rad=phi[keep], weights_m=weight[keep])


def segment_first_order_mc(omega: ArrayLike, segment: _ConeSegment, detector_m: ArrayLike,
                           medium: Medium, *, kind: str = "hg", degree: int | None = None,
                           samples: int = 200000, seed: int = 11,
                           batches: int = 16) -> SpectrumEstimate:
    r"""Once-scattered segment spectrum from arrival directions, by sampling.

    Writing the last scattering point as :math:`x' = R - l\,\hat n` turns the volume
    element into :math:`l^2\,\mathrm{d}l\,\mathrm{d}\Omega_n`, which cancels the
    :math:`1/l^2` spreading factor of the final flight. What is left,

    .. math::

        K_{\rm seg} = \int \mathrm{d}\Omega_n \int \mathrm{d}l\; \mu_s\,
              p(s\cdot \hat n)\, F(x')\, e^{-\mu_t l}\, e^{i\omega (t(x') + l/v)},

    where :math:`\hat n` is the unit vector from :math:`x'` to the receiver
    :math:`R` and :math:`s` the incoming direction of the unscattered ray at
    :math:`x'`, is sampled with :math:`\hat n` uniform on the sphere and :math:`l` exponential
    with rate :math:`\mu_t`, which gives the weight
    :math:`4\pi\,\mu_s\, p\, F/\mu_t` per sample. :math:`F` and :math:`t` come
    from :func:`segment_ballistic_field`, so this route shares no variable,
    quadrature or series with :func:`segment_first_order`. The ``1/impact``
    ridge of the unscattered cone field makes the batch spread an empirical
    uncertainty estimate without a Gaussian guarantee.

    Parameters
    ----------
    omega : array_like
        Angular frequencies, rad/ns, shape ``(F,)`` or scalar.
    segment : SegmentGeometry or object with its fields
        The track.
    detector_m : array_like
        Receiver, m, shape ``(3,)``.
    medium : Medium
        Water of the band.
    kind, degree
        Phase function, see :func:`phase_function`.
    samples : int
        Rays per batch, so the total is ``samples * batches``.
    seed : int
        Seed of the random generator.
    batches : int
        Number of independent batches; at least 2 for an error estimate.

    Returns
    -------
    SpectrumEstimate
        ``(mean, standard_error)``, complex, shape ``(F,)``. The standard
        error stores the real and the imaginary spread separately.

    Example
    -------
    Without scattering every weight is zero:

    >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
    ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
    >>> estimate = segment_first_order_mc(
    ...     omega=0., segment=segment, detector_m=[1., 0., -1.], samples=4, batches=2,
    ...     medium=Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.))
    >>> estimate.mean.tolist()
    [0j]
    """
    omega_rad_per_ns = np.atleast_1d(np.asarray(omega, float))
    geometry = SegmentGeometry.of(segment)
    receiver_m = np.asarray(detector_m, float)
    rng = np.random.default_rng(seed)
    speed_m_per_ns = medium.speed_m_per_ns
    extinction_per_m = medium.extinction_per_m
    estimates = np.zeros((int(batches), len(omega_rad_per_ns)), complex)
    for batch in range(int(batches)):
        # B1. Sample the arrival direction n and the last flight l.
        toward_receiver = rng.normal(size=(int(samples), 3))
        toward_receiver /= np.linalg.norm(toward_receiver, axis=1)[:, None]
        ell = rng.exponential(1 / extinction_per_m, int(samples))
        points = receiver_m[None, :] - ell[:, None] * toward_receiver
        # B2. Unscattered field F, t and incoming direction s at x' = R - l n.
        field = segment_ballistic_field(points_m=points, segment=geometry, medium=medium)
        # B3. Turn s -> n.
        kernel = phase_function(np.einsum("ij,ij->i", field.incoming_direction, toward_receiver),
                                medium, kind=kind, degree=degree)
        # B4. Uniform sphere density 1/(4 pi) and exponential density mu_t e^{-mu_t l}
        # divide out; the exponential exactly cancels the flight attenuation.
        weight = 4 * np.pi * medium.scattering_per_m * kernel * field.fluence_per_m2 / extinction_per_m
        estimates[batch] = (weight[:, None]
                            * np.exp(1j * omega_rad_per_ns[None, :]
                                     * (field.arrival_time_ns[:, None] + ell[:, None] / speed_m_per_ns))
                            ).mean(axis=0)
    mean = estimates.mean(axis=0)
    error = (estimates.real.std(axis=0, ddof=1) + 1j * estimates.imag.std(axis=0, ddof=1))
    return SpectrumEstimate(mean=mean, standard_error=error / np.sqrt(int(batches)))


def ballistic_by_ray_counting(segment: _ConeSegment, detector_m: ArrayLike,
                              medium: Medium, *, acceptance_radius_m: float = 0.05,
                              samples: int = 200000, seed: int = 7,
                              azimuth_window: float | None = None) -> RayCountEstimate:
    r"""Unscattered fluence at a small sphere, counted ray by ray.

    A pure geometry estimate with no factor in common with
    :func:`segment_ballistic_field`: emission points and cone azimuths are
    sampled, each ray is tested for passage through a sphere of radius
    :math:`r` around the receiver, and the surviving weight
    :math:`e^{-\mu_t s}` (:math:`s` the distance to the closest approach) is
    divided by the sphere's cross-section :math:`\pi r^2`:

    .. math::

        F \approx N'\,(a_{\rm high} - a_{\rm low})\,\frac{W}{\pi}\,
            \frac{1}{\pi r^2}\,\bigl\langle \mathbf 1_{\rm hit}\, e^{-\mu_t s}\bigr\rangle,

    where :math:`W` is the half-width of the azimuth window and the average
    runs over the sampled :math:`(a, \phi)`. As :math:`r` shrinks the
    estimate converges to the point-receiver fluence, so it certifies the
    analytic Jacobian to the level of its own bias and statistics, not to
    machine precision.

    Only a narrow band of azimuths can possibly hit a small sphere, so the
    azimuth is drawn from a window around the one aimed at the receiver and
    the weight carries the window's width. The window is sampling only: no
    part of the answer assumes it, and the returned ``edge_fraction`` says how
    close the accepted rays came to either sampling rim. If a window clips
    rays that would otherwise hit the sphere, the expected count is a lower
    bound. A physical segment endpoint is not such a rim: there is no
    emission beyond it to miss, so hits next to it are not counted as edge
    hits.

    Parameters
    ----------
    segment : SegmentGeometry or object with its fields
        The track.
    detector_m : array_like
        Centre of the sphere, m, shape ``(3,)``.
    medium : Medium
        Water of the band; provides :math:`\mu_t`.
    acceptance_radius_m : float
        Radius :math:`r` of the sphere, m.
    samples : int
        Number of sampled rays, in total.
    seed : int
        Seed of the random generator.
    azimuth_window : float, optional
        Half-width :math:`W` of the azimuth window, rad; the default is
        :func:`_default_azimuth_window`.

    Returns
    -------
    RayCountEstimate
        ``(fluence_per_m2, standard_error_per_m2, edge_fraction)``.

    Example
    -------
    A point behind the track is never hit:

    >>> segment = SegmentGeometry(start_m=(0., 0., 0.), direction=(0., 0., 1.),
    ...                           length_m=2., beta=1., phase_index=2., photons_per_m=1.)
    >>> medium = Medium(absorption_per_m=1., scattering_per_m=0., g=0., group_index=1.)
    >>> counted = ballistic_by_ray_counting(segment=segment, detector_m=[0., 0., -1.],
    ...                                     medium=medium, samples=4)
    >>> bool(counted.fluence_per_m2 == 0.)
    True

    A point lit from :math:`a = 1` m, as in :func:`segment_ballistic_field`
    (analytic value 0.0781), is recovered to a few per cent:

    >>> counted = ballistic_by_ray_counting(segment=segment,
    ...                                     detector_m=[0., np.sqrt(3) / 2, 1.5],
    ...                                     medium=medium, acceptance_radius_m=0.02,
    ...                                     samples=100000, seed=1)
    >>> bool(abs(counted.fluence_per_m2 / 0.078066 - 1) < 0.1)
    True
    """
    rng = np.random.default_rng(seed)
    geometry = SegmentGeometry.of(segment)
    receiver_m = np.asarray(detector_m, float)
    if geometry.sin_theta_c == 0.0:
        # A closed cone (beta * phase_index <= 1) emits no Cherenkov ray, as in
        # segment_ballistic_field; its cosine is not a direction cosine.
        return RayCountEstimate(fluence_per_m2=0.0, standard_error_per_m2=0.0, edge_fraction=0.0)
    x0 = np.asarray(geometry.start_m, float)
    u, e1, e2 = geometry.frame()
    # C1. Emission stretch whose cone can pass near the sphere.
    interval = _ray_count_interval(geometry=geometry, receiver_m=receiver_m,
                                   acceptance_radius_m=acceptance_radius_m)
    low, high = interval.low_m, interval.high_m
    # C2. Sample emission points a and cone azimuths phi around the aimed one.
    a = rng.uniform(low, high, int(samples))
    gap = receiver_m[None, :] - (x0[None, :] + a[:, None] * u[None, :])
    distance = np.linalg.norm(gap, axis=1)
    aim = np.arctan2(gap @ e2, gap @ e1)
    if azimuth_window is None:
        azimuth_window = _default_azimuth_window(acceptance_radius_m=acceptance_radius_m,
                                                 nearest_distance_m=distance.min())
    offset = azimuth_window * (2 * rng.random(int(samples)) - 1)
    unit_vectors = geometry.cone_directions(aim + offset)
    # C3. Test passage through the sphere and attenuate by e^{-mu_t s}.
    along = np.einsum("ij,ij->i", gap, unit_vectors)
    impact_squared_m2 = np.einsum("ij,ij->i", gap, gap) - along ** 2
    hit = (along > 0) & (impact_squared_m2 < acceptance_radius_m ** 2)
    weight = np.where(hit, np.exp(-medium.extinction_per_m * np.abs(along)), 0.0)
    # C4. Scale by N' (a_high - a_low) (W / pi) / (pi r^2).
    scale = (geometry.photons_per_m * (high - low)
             * (azimuth_window / np.pi) / (np.pi * acceptance_radius_m ** 2))
    edge_fraction = _edge_fraction(a=a[hit], offset=offset[hit], interval=interval,
                                   length_m=geometry.length_m, azimuth_window=azimuth_window)
    return RayCountEstimate(fluence_per_m2=scale * weight.mean(),
                            standard_error_per_m2=scale * weight.std(ddof=1) / np.sqrt(int(samples)),
                            edge_fraction=edge_fraction)


def _default_azimuth_window(*, acceptance_radius_m: float, nearest_distance_m: float) -> float:
    r"""Default half-width :math:`W` of the azimuth window, rad.

    A ray that hits a sphere of radius :math:`r` at distance :math:`D` leaves
    within :math:`r/D` of the aimed direction; a change :math:`\delta\phi` of
    the cone azimuth turns the ray by :math:`\sin\theta_C\,\delta\phi`, so the
    hitting azimuths lie within about :math:`r/(D\sin\theta_C)` of the aim.
    The window is 8 angular radii :math:`8 r/D`, which covers that bound for
    :math:`\sin\theta_C \ge 1/8`, never less than a milliradian and never more
    than :math:`\pi`. A narrower cone is not covered; ``edge_fraction`` of the
    estimate then reports the clipping.

    >>> round(_default_azimuth_window(acceptance_radius_m=0.05, nearest_distance_m=10.), 12)
    0.04
    """
    return float(min(np.pi, max(_MIN_AZIMUTH_WINDOW_RAD,
                                _AZIMUTH_WINDOW_RADII * acceptance_radius_m
                                / max(nearest_distance_m, _MIN_RECEIVER_DISTANCE_M))))


def _edge_fraction(*, a, offset, interval: EmissionInterval, length_m: float,
                   azimuth_window: float) -> float:
    """Fraction of the hits within the outer 10 % of the sampling box.

    ``a`` and ``offset`` are the emission distances (m) and azimuth offsets
    (rad) of the hits. The distance to the nearer rim of the emission
    interval is measured in units of half its length; an end at 0 or at the
    segment length is physical, not a rim. Zero when there is no hit.
    """
    if len(a) == 0:
        return 0.0
    low, high = interval
    to_low = a - low if low > 0.0 else np.inf
    to_high = high - a if high < length_m else np.inf
    edge = np.maximum(np.abs(offset) / azimuth_window,
                      1 - 2 * np.minimum(to_low, to_high) / max(high - low, _MIN_INTERVAL_M))
    return float(np.mean(edge > _EDGE_THRESHOLD))


def _ray_count_interval(*, geometry: SegmentGeometry, receiver_m,
                        acceptance_radius_m) -> EmissionInterval:
    """Stretch of the segment whose cone passes within a margin of the sphere.

    Scans the smallest reachable impact parameter at ``_RAY_SCAN_POINTS``
    points, which is geometry and not the Jacobian under test, and widens the
    stretch of near points by ``_RAY_SCAN_MARGIN_RADII`` acceptance radii.
    If no scan point is near, the whole segment is returned.
    """
    x0 = np.asarray(geometry.start_m, float)
    u = np.asarray(geometry.direction, float)
    scan = np.linspace(0.0, geometry.length_m, _RAY_SCAN_POINTS)
    reach = receiver_m[None, :] - (x0[None, :] + scan[:, None] * u[None, :])
    span = np.linalg.norm(reach, axis=1)
    opening = np.arccos(np.clip((reach @ u) / span, -1, 1))
    closest = span * np.sin(np.abs(opening - np.arccos(geometry.cone_cosine)))
    near = np.flatnonzero(closest < _RAY_SCAN_MARGIN_RADII * acceptance_radius_m)
    if len(near) == 0:
        return EmissionInterval(low_m=0.0, high_m=geometry.length_m)
    margin_m = _RAY_SCAN_MARGIN_RADII * acceptance_radius_m
    return EmissionInterval(low_m=max(0.0, scan[near[0]] - margin_m),
                            high_m=min(geometry.length_m, scan[near[-1]] + margin_m))
