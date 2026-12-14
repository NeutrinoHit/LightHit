r"""Independent analog half-space Monte Carlo with full HG scattering.

Continuous free flights and HG angles are sampled directly. A smooth
dielectric plane uses analog Fresnel reflection; no angular/depth mesh or
modal solver is used. Source-entry transmission is a packet weight. Every
entered history ends in absorption or one exterior escape. The event limit
raises an error instead of silently truncating light.

Why
---
These histories check the half-space solver without sharing its angular
quadrature, mode matching, or spatial and temporal inversions.

Notation
--------
- \(\mu_a,\mu_s\), ``mu_a`` and ``mu_s``, are rates per metre.
- \((x,y,z)\) and ``length`` are the position and flight length in metres.
- \(n\), ``n``, is the interior-to-exterior phase index ratio.
- \(\mu\), ``cosine_external``, is the cosine to the outward normal after escape.
- \(s\), ``path_m``, is the total length travelled in the medium, in metres.

Method
------
1. Draw an external ray using the port flux weights. Refract it into the
   water and carry its Fresnel transmission as a weight.
2. Draw an exponential flight with rate \(\mu_t=\mu_a+\mu_s\) per metre.
   At a volume collision absorb with probability \(\mu_a/\mu_t\);
   otherwise draw the scattering cosine from the HG distribution.
3. If the flight reaches the plane first, reflect or escape with the
   Fresnel probabilities. Accumulate metres of path in each sensitivity cell.
4. At escape record the position, total path, exterior direction cosine and
   collision order. Apply the detector weighting and average over histories.

See the independent checks in ``docs/halfspace.md``.
"""
from dataclasses import dataclass
import math
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from numba import njit

from ..medium import Medium
from .halfspace import SurfacePort
from .halfspace_boundary import HalfSpaceBoundary


# Numerical guards in the sampling and frame construction.
_MIN_FLIGHT_UNIFORM = 1e-300
_ISOTROPIC_G_THRESHOLD = 1e-12
_TRANSVERSE_FRAME_SWITCH = 0.9


class _InterfaceRay(NamedTuple):
    reflectance: float
    transmitted_cosine: float


class _HistoryArrays(NamedTuple):
    x_m: np.ndarray
    y_m: np.ndarray
    path_m: np.ndarray
    cosine_external: np.ndarray
    order: np.ndarray
    entered_weight: np.ndarray
    cell_path_m: np.ndarray
    event_limit_count: int


@njit(cache=True)
def _interface(mu, ratio):
    """Unpolarized power reflectance and Snell cosine for n_in / n_out."""
    if ratio == 1.:
        return _InterfaceRay(0., mu)
    sin2 = ratio * ratio * max(0., (1 - mu) * (1 + mu))
    if sin2 >= 1.:
        return _InterfaceRay(1., 0.)
    transmitted = math.sqrt(1 - sin2)
    rs = (ratio * mu - transmitted) / (ratio * mu + transmitted)
    rp = (mu - ratio * transmitted) / (mu + ratio * transmitted)
    return _InterfaceRay((rs * rs + rp * rp) / 2, transmitted)


@njit(cache=True)
def _segment_cells(x, y, z, ux, uy, uz, length, cells, track):
    position = (x, y, z)
    direction = (ux, uy, uz)
    for cell in range(len(cells)):
        low, high = 0., length
        for axis in range(3):
            if direction[axis] == 0:
                if position[axis] < cells[cell, 0, axis] or position[axis] > cells[cell, 1, axis]:
                    high = -1.
                    break
            else:
                a = (cells[cell, 0, axis] - position[axis]) / direction[axis]
                b = (cells[cell, 1, axis] - position[axis]) / direction[axis]
                low = max(low, min(a, b))
                high = min(high, max(a, b))
        if high > low:
            track[cell] += high - low


@njit(cache=True)
def _scatter_direction(ux, uy, uz, g):
    """Invert the HG cosine CDF and turn by a uniform azimuth."""
    uniform = np.random.random()
    if abs(g) < _ISOTROPIC_G_THRESHOLD:
        cosine = 2 * uniform - 1
    else:
        sqrt_hg_denominator = (1 - g*g) / (1 - g + 2*g*uniform)
        cosine = max(-1., min(1., (1 + g*g - sqrt_hg_denominator*sqrt_hg_denominator) / (2*g)))
    sine = math.sqrt(max(0., 1 - cosine*cosine))
    phi = 2 * math.pi * np.random.random()
    if abs(uz) < _TRANSVERSE_FRAME_SWITCH:
        ax, ay, az = uy, -ux, 0.
    else:
        ax, ay, az = 0., uz, -uy
    norm = math.sqrt(ax*ax + ay*ay + az*az)
    ax, ay, az = ax/norm, ay/norm, az/norm
    bx, by, bz = uy*az-uz*ay, uz*ax-ux*az, ux*ay-uy*ax
    c, s = math.cos(phi), math.sin(phi)
    return (cosine*ux+sine*(c*ax+s*bx),
            cosine*uy+sine*(c*ay+s*by),
            cosine*uz+sine*(c*az+s*bz))


@njit(cache=True)
def _histories(mu_a, mu_s, g, n, directions, weights, photons, seed, max_events, sigma, cells):
    np.random.seed(seed)
    x_out = np.zeros(photons)
    y_out = np.zeros(photons)
    length_out = np.zeros(photons)
    cosine_out = np.zeros(photons)
    order_out = np.full(photons, -1, np.int64)
    entered = np.zeros(photons)
    cell_path = np.zeros((photons, len(cells)))
    cumulative = np.cumsum(weights)
    failed = 0
    extinction = mu_a + mu_s
    for photon in range(photons):
        ray = min(np.searchsorted(cumulative, np.random.random()), len(weights) - 1)
        external_mu = directions[ray, 2]
        entry_ray = _interface(external_mu, 1 / n)
        entered[photon] = 1 - entry_ray.reflectance
        uz = entry_ray.transmitted_cosine
        if entered[photon] == 0:
            continue
        ux, uy = directions[ray, 0] / n, directions[ray, 1] / n
        x, y, z = 0., 0., 0.
        if sigma > 0:
            x, y = sigma * np.random.normal(), sigma * np.random.normal()
        path, collisions = 0., 0
        track = np.zeros(len(cells))
        completed = False
        for _ in range(max_events):
            flight = -math.log(max(np.random.random(), _MIN_FLIGHT_UNIFORM)) / extinction
            boundary_distance = -z / uz if uz < 0 else np.inf
            if boundary_distance <= flight:
                _segment_cells(x, y, z, ux, uy, uz, boundary_distance, cells, track)
                x += ux * boundary_distance
                y += uy * boundary_distance
                path += boundary_distance
                z = 0.
                exit_ray = _interface(-uz, n)
                if np.random.random() < exit_ray.reflectance:
                    uz = -uz
                    continue
                x_out[photon], y_out[photon] = x, y
                length_out[photon], cosine_out[photon] = path, exit_ray.transmitted_cosine
                order_out[photon] = min(collisions, 2)
                cell_path[photon] = track
                completed = True
                break
            _segment_cells(x, y, z, ux, uy, uz, flight, cells, track)
            x += ux * flight
            y += uy * flight
            z += uz * flight
            path += flight
            if np.random.random() < mu_a / extinction:
                completed = True
                break
            collisions += 1
            ux, uy, uz = _scatter_direction(ux, uy, uz, g)
        if not completed:
            failed += 1
    return _HistoryArrays(x_out, y_out, length_out, cosine_out, order_out,
                          entered, cell_path, failed)


@dataclass(frozen=True)
class MonteCarloEstimate:
    """Mean per incident photon and marginal standard errors of its parts."""

    mean: np.ndarray
    stderr_real: np.ndarray
    stderr_imag: np.ndarray


@dataclass
class HalfSpaceSamples:
    """One row per incident photon, with escape weights and flight geometry.

    Escape order uses 0, 1 and 2 (two or more volume scatterings). Order -1
    denotes no escape, which includes absorbed and fully rejected photons.
    Escape coordinates and path lengths are in metres. A time of flight
    follows by dividing path length by the group speed in m/ns.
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
        value = np.asarray(value)
        count = len(self.order)
        mean = value.mean(axis=-1)
        real = np.sqrt(np.maximum(0., (np.mean(value.real**2, axis=-1) - mean.real**2) / (count - 1)))
        imag = np.sqrt(np.maximum(0., (np.mean(value.imag**2, axis=-1) - mean.imag**2) / (count - 1)))
        return MonteCarloEstimate(mean, real, imag)

    def _weights(self, half_angle_rad: float) -> np.ndarray:
        angle = float(half_angle_rad)
        if not math.isfinite(angle) or not 0 < angle <= math.pi / 2:
            raise ValueError("aperture half-angle must lie in (0, pi/2]")
        return self.entered_weight * ((self.order >= 0) & (self.cosine_external >= math.cos(angle)))

    def _detector_profile(self, x_m: float, y_m: float, sigma_m: float) -> np.ndarray:
        squared_offset = (self.x_m - x_m)**2 + (self.y_m - y_m)**2
        return np.exp(-squared_offset / (2*sigma_m*sigma_m)) / (2*np.pi*sigma_m*sigma_m)

    def spectrum(self, q_per_m: ArrayLike, omega_per_ns: ArrayLike, *,
                 half_angle_rad: float = np.pi / 2, absorption_derivative: bool = False,
                 absorption_offset_per_m: float = 0.) -> MonteCarloEstimate:
        """Escape spectrum, optionally reweighted to a larger absorption.

        Detected path probability changes by exp(-delta_mu_a * path) when
        only absorption changes. Each accepted history carries
        exp(i omega path/v - i q.x); the derivative multiplies it by -path.
        The result axes are (frequency in rad/ns, horizontal wavevector in
        rad/m, scattering order) and the unweighted spectrum is dimensionless.
        The offset is relative to the medium used
        to trace these histories. It does not change the stored base photon
        balance or generate trajectories for a smaller absorption.

        >>> medium = Medium(1., 0., g=0., group_index=1.)
        >>> samples = sample_halfspace(medium=medium, boundary=HalfSpaceBoundary(),
        ...                            source=SurfacePort.pencil(), photons=2)
        >>> samples.spectrum([[0., 0.]], [0.]).mean.real.ravel().tolist()
        [0.0, 0.0, 0.0]
        """
        q = np.atleast_2d(np.asarray(q_per_m, float))
        omega = np.atleast_1d(np.asarray(omega_per_ns, float))
        if (q.ndim != 2 or q.shape[1] != 2 or not np.isfinite(q).all()
                or omega.ndim != 1 or not np.isfinite(omega).all()):
            raise ValueError("q must contain finite two-vectors and omega a finite vector")
        offset = float(absorption_offset_per_m)
        if not math.isfinite(offset) or offset < 0:
            raise ValueError("absorption_offset_per_m must be finite and nonnegative")
        weight = self._weights(half_angle_rad)*np.exp(-offset*self.path_m)
        if absorption_derivative:
            weight = -weight * self.path_m
        shape = (len(omega), len(q), 3)
        mean, real, imag = np.zeros(shape, complex), np.zeros(shape), np.zeros(shape)
        for f, frequency in enumerate(omega):
            for k, wavevector in enumerate(q):
                phase = (frequency * self.path_m / self.speed_m_per_ns
                         - wavevector[0] * self.x_m - wavevector[1] * self.y_m)
                value = weight * np.exp(1j * phase)
                for order in range(3):
                    estimate = self._estimate(value * (self.order == order))
                    mean[f, k, order] = estimate.mean
                    real[f, k, order], imag[f, k, order] = estimate.stderr_real, estimate.stderr_imag
        return MonteCarloEstimate(mean, real, imag)

    def radial_density(self, radii_m: ArrayLike, *, detector_sigma_m: float,
                       half_angle_rad: float = np.pi / 2) -> MonteCarloEstimate:
        """Gaussian-smoothed escape density in 1/m², by radius and order.

        Detector centres lie along the positive x axis in the surface plane.
        For an azimuthally symmetric source this equals the radial profile.

        >>> medium = Medium(1., 0., g=0., group_index=1.)
        >>> samples = sample_halfspace(medium=medium, boundary=HalfSpaceBoundary(),
        ...                            source=SurfacePort.pencil(), photons=2)
        >>> samples.radial_density([0.], detector_sigma_m=1.).mean.tolist()
        [[0.0, 0.0, 0.0]]
        """
        radius = np.atleast_1d(np.asarray(radii_m, float))
        sigma = float(detector_sigma_m)
        if radius.ndim != 1 or not np.isfinite(radius).all() or np.any(radius < 0) or not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("radii must be finite and nonnegative and detector sigma positive")
        weight = self._weights(half_angle_rad)
        mean = np.zeros((len(radius), 3))
        real = np.zeros_like(mean)
        for i, r in enumerate(radius):
            gaussian = self._detector_profile(r, 0., sigma)
            for order in range(3):
                estimate = self._estimate(weight * gaussian * (self.order == order))
                mean[i, order], real[i, order] = estimate.mean, estimate.stderr_real
        return MonteCarloEstimate(mean, real, np.zeros_like(real))

    def time_bins(self, edges_ns: ArrayLike, *,
                  half_angle_rad: float = np.pi / 2) -> MonteCarloEstimate:
        """Escape probability in each left-closed, right-open time bin, by order.

        >>> medium = Medium(1., 0., g=0., group_index=1.)
        >>> samples = sample_halfspace(medium=medium, boundary=HalfSpaceBoundary(),
        ...                            source=SurfacePort.pencil(), photons=2)
        >>> samples.time_bins([0., 1.]).mean.tolist()
        [[0.0, 0.0, 0.0]]
        """
        edges = np.asarray(edges_ns, float)
        if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError("time edges must be finite and strictly increasing")
        weight = self._weights(half_angle_rad)
        time = self.path_m / self.speed_m_per_ns
        mean, real = np.zeros((len(edges)-1, 3)), np.zeros((len(edges)-1, 3))
        for i in range(len(edges)-1):
            mask = (time >= edges[i]) & (time < edges[i+1])
            for order in range(3):
                estimate = self._estimate(weight * mask * (self.order == order))
                mean[i, order], real[i, order] = estimate.mean, estimate.stderr_real
        return MonteCarloEstimate(mean, real, np.zeros_like(real))

    def photon_balance(self) -> dict[str, float]:
        """Return specular, entered, absorbed, escaped and residual fractions.

        >>> medium = Medium(1., 0., g=0., group_index=1.)
        >>> samples = sample_halfspace(medium=medium, boundary=HalfSpaceBoundary(),
        ...                            source=SurfacePort.pencil(), photons=2)
        >>> samples.photon_balance()["absorbed"]
        1.0
        """
        entered = float(self.entered_weight.mean())
        absorbed = float(np.mean(self.entered_weight * (self.order < 0)))
        escaped = float(np.mean(self.entered_weight * (self.order >= 0)))
        return {"specular": 1-entered, "entered": entered, "absorbed": absorbed,
                "escaped": escaped, "residual": absorbed+escaped-entered}

    def cell_absorption_sensitivity(self, *, detector_xy_m: ArrayLike = (1., 0.),
                                    detector_sigma_m: float, half_angle_rad: float = np.pi / 2,
                                    by_order: bool = False,
                                    omega_per_ns: float = 0.) -> MonteCarloEstimate:
        """Independent path-length derivative averaged over each supplied cell.

        The derivative weights a path by minus its length inside the cell,
        divided by cell volume, times the detector density (units m⁻⁴).

        With ``by_order`` the estimate has shape (cell, order) for detected
        volume orders (0, 1, >=2). A nonzero ``omega_per_ns`` gives the
        derivative of the escape spectrum, weighting each history by
        exp(i omega t) of its total flight time, as in ``spectrum``.

        >>> samples = sample_halfspace(Medium(1., 0., g=0., group_index=1.), HalfSpaceBoundary(), SurfacePort.pencil(),
        ...                            photons=2, sensitivity_cells_m=[[[0., 0., 0.], [1., 1., 1.]]])
        >>> np.allclose(samples.cell_absorption_sensitivity(detector_sigma_m=0.1).mean, 0.)
        True
        """
        xy = np.asarray(detector_xy_m, float)
        sigma = float(detector_sigma_m)
        omega = float(omega_per_ns)
        if xy.shape != (2,) or not np.isfinite(xy).all() or not math.isfinite(sigma) or sigma <= 0:
            raise ValueError("detector position must be finite and its sigma positive")
        if not math.isfinite(omega):
            raise ValueError("omega_per_ns must be finite")
        gaussian = self._detector_profile(xy[0], xy[1], sigma)
        weight = self._weights(half_angle_rad) * gaussian
        if omega:
            weight = weight * np.exp(1j * omega * self.path_m / self.speed_m_per_ns)
        volume = np.prod(self.cells_m[:, 1]-self.cells_m[:, 0], axis=1)
        value = (-self.cell_path_m * weight[:, None] / volume).T
        if not by_order:
            return self._estimate(value)
        masks = np.stack([self.order == order for order in range(3)])
        return self._estimate(value[:, None, :] * masks[None, :, :])


def sample_halfspace(medium: Medium, boundary: HalfSpaceBoundary, source: SurfacePort, *,
                     photons: int = 200000, seed: int = 20261103, max_events: int = 10000,
                     source_sigma_m: float = 0.,
                     sensitivity_cells_m: ArrayLike | None = None) -> HalfSpaceSamples:
    """Trace continuous full-HG histories for a prescribed external ray port.

    The optional Gaussian launch spot has standard deviation in metres.
    Sensitivity cells have shape (cell, lower/upper, xyz) in metres, within
    the water at z ≥ 0. An event cap breach raises RuntimeError.

    >>> samples = sample_halfspace(Medium(1., 0., g=0., group_index=1.), HalfSpaceBoundary(), SurfacePort.pencil(),
    ...                            photons=2)
    >>> samples.photon_balance()["absorbed"] == samples.photon_balance()["entered"]
    True
    >>> samples.spectrum([0., 0.], 0.).mean.shape
    (1, 1, 3)
    >>> float(samples.radial_density([0., 1.], detector_sigma_m=0.1).mean.sum())
    0.0
    >>> samples.time_bins([0., 10.]).mean.shape
    (1, 3)
    """
    for value, name, minimum in ((photons, "photons", 2), (max_events, "max_events", 1)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an unsigned 32-bit integer")
    sigma = float(source_sigma_m)
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("source_sigma_m must be finite and nonnegative")
    cells = np.empty((0, 2, 3)) if sensitivity_cells_m is None else np.asarray(sensitivity_cells_m, float)
    if (cells.ndim != 3 or cells.shape[1:] != (2, 3) or not np.isfinite(cells).all()
            or np.any(cells[:, 0] >= cells[:, 1]) or np.any(cells[:, 0, 2] < 0)):
        raise ValueError("sensitivity cells must have finite lower/upper corners in z>=0")
    result = _histories(medium.absorption_per_m, medium.scattering_per_m, medium.g,
                        boundary.n, source.directions_external, source.flux_weights,
                        int(photons), int(seed), int(max_events), sigma, cells)
    if result.event_limit_count:
        raise RuntimeError(f"{result.event_limit_count} histories exceeded max_events; "
                           "no truncated estimate returned")
    return HalfSpaceSamples(x_m=result.x_m, y_m=result.y_m, path_m=result.path_m,
                            cosine_external=result.cosine_external, order=result.order,
                            entered_weight=result.entered_weight, cell_path_m=result.cell_path_m,
                            speed_m_per_ns=medium.speed_m_per_ns, cells_m=cells)
