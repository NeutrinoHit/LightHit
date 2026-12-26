r"""Independent positive track-length Monte Carlo for an isotropic flash.

Why
---
Measures volume-averaged scalar fluence/current in thin spherical shells.
All recrossings count, so the result differs from a first-entry probability
and carries a shell-width average around the nominal radius. One set of
trajectories tests several absorption coefficients. The walk has no RTE
matrices or Bessel integrals. This experimental module requires Numba.

Notation
--------
=============================  =================================  ========================================
Symbol                         Code                               Meaning
=============================  =================================  ========================================
:math:`\mu_s,\mu_a`            ``scattering_per_m, absorptions``  Scattering and absorption coefficients, 1/m
:math:`x`                      ``position_m``                     Photon position, m
:math:`s`                      ``direction``                      Unit direction of the photon
:math:`d,b^2`                  ``along_m, impact_sq_m2``          Projection :math:`x\cdot s`, m, and squared impact, m^2
:math:`L,a`                    ``path_m, distance_m``             Path before and along a flight, m
:math:`R,R_{\rm in/out}`       ``radius_m, inner_m, outer_m``     Shell centre and boundaries, :math:`R\mp w/2`, m
:math:`w`                      ``widths_m``                       Full shell width, m
:math:`g`                      ``g``                              Mean cosine of the Henyey-Greenstein phase function
:math:`u`                      ``uniform``                        Uniform random number in [0, 1)
:math:`\mu`                    ``cosine``                         Outward radial cosine
order                          ``order_bin``                      Collisions so far: 0, 1 or >= 2
=============================  =================================  ========================================

Method
------
1. Sample flight length :math:`-\log(u)/\mu_s`, truncated at the path cap.
   By rotational symmetry, the initial ray may point along the z axis.
2. On the flight :math:`x+a s`, put :math:`d=x\cdot s` and
   :math:`b^2=|x|^2-d^2`. Solving :math:`|x+a s|^2=R^2` gives the chord
   endpoints :math:`-d\pm\sqrt{R^2-b^2}`. Subtract the inner chord and
   intersect with the flight.
3. Integrate the surviving track length with Gauss-Legendre nodes and
   weight :math:`\exp[-\mu_a(L+a)]`. The radial cosine is
   :math:`(d+a)/\sqrt{b^2+(d+a)^2}`, since the flight coordinate fixes
   both the radial projection and the distance to the origin.
4. Advance and rotate using the Henyey-Greenstein inverse CDF and a uniform azimuth.
5. Divide each tally by photon count times shell volume,
   :math:`4\pi(R_{\rm out}^3-R_{\rm in}^3)/3`. Separate order 0, 1 and >=2.

Order-0 limit
-------------
An unscattered photon from the origin crosses the shell radially. Its
expected fluence per photon, averaged over the shell volume
:math:`V=4\pi(R_{\rm out}^3-R_{\rm in}^3)/3`, is

.. math:: \phi_0=\frac1V\int_{R_{\rm in}}^{R_{\rm out}}
          4\pi r^2\,\frac{e^{-(\mu_a+\mu_s)r}}{4\pi r^2}\,dr
          =\frac1V\int_{R_{\rm in}}^{R_{\rm out}} e^{-(\mu_a+\mu_s)r}\,dr,

and the radial current of order 0 equals it.

See ``docs/experimental.md`` for the relation to the surface estimator.
"""
from dataclasses import dataclass
from enum import IntEnum
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import roots_legendre
try:
    from .._jit import njit
except ImportError as exc:
    raise ImportError("shell_mc requires pip install 'lighthit[accelerate]'") from exc


# Keep log(u) finite if the uniform generator returns zero.
_MIN_UNIFORM = 1e-300
# Below this |g| the numerator of the inverse HG CDF loses digits by subtraction;
# the isotropic form 2u - 1 differs from it by O(g), below double precision here.
_ISOTROPIC_LIMIT = 1e-12
# For |s_z| < 0.9 use e_1 = (-s_y, s_x, 0), of norm sqrt(1 - s_z^2) > 0.43; otherwise
# e_1 = (0, -s_z, s_y), of norm sqrt(s_y^2 + s_z^2) >= |s_z| >= 0.9. Both avoid a
# vanishing e_1 before it is normalized.
_TANGENT_AXIS_SWITCH = 0.9


class Observable(IntEnum):
    """Index of the last axis of a ``shell_estimate`` result."""
    FLUENCE = 0                # 1, per photon, 1/m^2
    CURRENT = 1                # radial cosine, 1/m^2
    SECOND_MOMENT = 2          # radial cosine squared, 1/m^2
    PATH_MOMENT = 3            # cumulative path, 1/m
    CURRENT_PATH_MOMENT = 4    # radial cosine times cumulative path, 1/m


_FLUENCE = int(Observable.FLUENCE)
_CURRENT = int(Observable.CURRENT)
_SECOND_MOMENT = int(Observable.SECOND_MOMENT)
_PATH_MOMENT = int(Observable.PATH_MOMENT)
_CURRENT_PATH_MOMENT = int(Observable.CURRENT_PATH_MOMENT)
_OBSERVABLES = len(Observable)
_MULTIPLE_SCATTERING = 2                      # order bin of two or more collisions
_ORDER_BINS = _MULTIPLE_SCATTERING + 1        # orders 0, 1 and >= 2


class _FlightInterval(NamedTuple):
    entry_m: float
    exit_m: float


class _ShellChords(NamedTuple):
    near: _FlightInterval
    far: _FlightInterval


@dataclass(frozen=True)
class _ShellInputs:
    absorptions_per_m: np.ndarray
    radii_m: np.ndarray
    widths_m: np.ndarray


@njit(cache=True)
def _free_flight_m(scattering_per_m, remaining_m):
    """Sample the exponential free flight and clip it at the path cap."""
    uniform = max(np.random.random(), _MIN_UNIFORM)
    return min(-np.log(uniform) / scattering_per_m, remaining_m)


@njit(cache=True)
def _shell_chords(along_m, impact_sq_m2, inner_m, outer_m, flight_m):
    """Clip the outer chord to the flight and subtract the inner chord."""
    empty = _FlightInterval(0.0, 0.0)
    if impact_sq_m2 >= outer_m * outer_m:
        return _ShellChords(empty, empty)
    half_chord_m = np.sqrt(outer_m * outer_m - impact_sq_m2)
    entry_m = max(0.0, -along_m - half_chord_m)
    exit_m = min(flight_m, -along_m + half_chord_m)
    if exit_m <= entry_m:
        return _ShellChords(empty, empty)
    if impact_sq_m2 < inner_m * inner_m:
        inner_half_chord_m = np.sqrt(inner_m * inner_m - impact_sq_m2)
        return _ShellChords(
            _FlightInterval(entry_m, min(exit_m, -along_m - inner_half_chord_m)),
            _FlightInterval(max(entry_m, -along_m + inner_half_chord_m), exit_m),
        )
    return _ShellChords(_FlightInterval(entry_m, exit_m), empty)


@njit(cache=True)
def _integrate_track(shell_moments, chords, along_m, impact_sq_m2, path_m,
                     absorptions_per_m, order_bin, gauss_nodes, gauss_weights):
    """Integrate absorption-weighted path and radial moments over each chord."""
    for interval in chords:
        width_m = interval.exit_m - interval.entry_m
        if width_m <= 0:
            continue
        for q in range(len(gauss_nodes)):
            distance_m = interval.entry_m + width_m * gauss_nodes[q]
            total_path_m = path_m + distance_m
            projection_m = along_m + distance_m
            cosine = projection_m / np.sqrt(impact_sq_m2 + projection_m**2)
            for i, absorption_per_m in enumerate(absorptions_per_m):
                weight_m = width_m * gauss_weights[q] * np.exp(-absorption_per_m * total_path_m)
                shell_moments[i, order_bin, _FLUENCE] += weight_m
                shell_moments[i, order_bin, _CURRENT] += weight_m * cosine
                shell_moments[i, order_bin, _SECOND_MOMENT] += weight_m * cosine * cosine
                shell_moments[i, order_bin, _PATH_MOMENT] += weight_m * total_path_m
                shell_moments[i, order_bin, _CURRENT_PATH_MOMENT] += weight_m * cosine * total_path_m


@njit(cache=True)
def _scatter_direction(direction, g):
    r"""Rotate by :math:`\mu s+\sqrt{1-\mu^2}(\cos\phi\,e_1+\sin\phi\,e_2)`.

    With uniform :math:`u`, the inverse HG CDF is
    :math:`\mu=(1+g^2-z^2)/(2g)` for :math:`z=(1-g^2)/(1-g+2gu)`.
    The isotropic limit is :math:`\mu=2u-1`. Select a transverse
    :math:`e_1` away from the pole and use :math:`e_2=s\times e_1`.
    """
    uniform = np.random.random()
    if abs(g) < _ISOTROPIC_LIMIT:
        cosine = 2 * uniform - 1
    else:
        z = (1 - g * g) / (1 - g + 2 * g * uniform)
        cosine = (1 + g * g - z * z) / (2 * g)
    cosine = min(1.0, max(-1.0, cosine))
    sine = np.sqrt(max(0.0, 1 - cosine * cosine))
    phi = 2 * np.pi * np.random.random()
    sx, sy, sz = direction
    if abs(sz) < _TANGENT_AXIS_SWITCH:
        e1 = np.array([-sy, sx, 0.0])
    else:
        e1 = np.array([0.0, -sz, sy])
    e1 /= np.sqrt((e1 * e1).sum())
    e2 = np.array([sy * e1[2] - sz * e1[1], sz * e1[0] - sx * e1[2],
                   sx * e1[1] - sy * e1[0]])
    return cosine * direction + sine * (np.cos(phi) * e1 + np.sin(phi) * e2)


@njit(cache=True)
def _shell_volume_m3(radius_m, width_m):
    r"""Volume :math:`4\pi(R_{\rm out}^3-R_{\rm in}^3)/3` of a shell of centre R and width w.

    Example: R = 1.5, w = 1 gives 4 pi (8 - 1) / 3 = 28 pi / 3 m^3.
    """
    return 4 * np.pi / 3 * ((radius_m + width_m / 2)**3 - (radius_m - width_m / 2)**3)


@njit(cache=True)
def _walk(photons, seed, scattering_per_m, g, absorptions_per_m, radii_m, widths_m,
          max_path_m, gauss_nodes, gauss_weights):
    """Trace one batch and normalize its shell track-length tallies."""
    np.random.seed(seed)
    moments = np.zeros((len(absorptions_per_m), len(radii_m), _ORDER_BINS, _OBSERVABLES))
    for _ in range(photons):
        position_m = np.zeros(3)
        direction = np.array([0.0, 0.0, 1.0])
        path_m = 0.0
        order = 0
        while path_m < max_path_m:
            # 1. Free flight.
            flight_m = _free_flight_m(scattering_per_m, max_path_m - path_m)
            x, y, z = position_m
            sx, sy, sz = direction
            along_m = x * sx + y * sy + z * sz
            impact_sq_m2 = max(x**2 + y**2 + z**2 - along_m**2, 0.0)
            for i, radius_m in enumerate(radii_m):
                # 2. Chords inside the shell.
                chords = _shell_chords(
                    along_m=along_m, impact_sq_m2=impact_sq_m2, flight_m=flight_m,
                    inner_m=radius_m - widths_m[i] / 2, outer_m=radius_m + widths_m[i] / 2,
                )
                # 3. Track moments in those chords.
                _integrate_track(
                    shell_moments=moments[:, i, :, :], chords=chords, along_m=along_m,
                    impact_sq_m2=impact_sq_m2, path_m=path_m, absorptions_per_m=absorptions_per_m,
                    order_bin=min(order, _MULTIPLE_SCATTERING),
                    gauss_nodes=gauss_nodes, gauss_weights=gauss_weights,
                )
            # 4. Advance and turn.
            position_m += flight_m * direction
            path_m += flight_m
            if path_m >= max_path_m:
                break
            direction = _scatter_direction(direction, g)
            order += 1
    # 5. Normalize the volume average.
    for i, radius_m in enumerate(radii_m):
        moments[:, i, :, :] /= photons * _shell_volume_m3(radius_m, widths_m[i])
    return moments


def _checked_inputs(*, scattering_per_m, g, absorptions, radii_m, widths_m, max_path_m,
                    photons_per_batch, batches, quadrature_order) -> _ShellInputs:
    """Validate the run parameters and return the shell arrays as float arrays."""
    absorptions_per_m = np.atleast_1d(np.asarray(absorptions, float))
    radii = np.atleast_1d(np.asarray(radii_m, float))
    widths = np.broadcast_to(np.asarray(widths_m, float), radii.shape).copy()
    if not np.isfinite(absorptions_per_m).all() or np.any(absorptions_per_m <= 0):
        raise ValueError(f"absorption coefficients must be finite and positive, got {absorptions_per_m}")
    if not np.isfinite(radii).all() or np.any(radii <= 0):
        raise ValueError(f"shell radii must be finite and positive, got {radii}")
    if not np.isfinite(widths).all() or np.any(widths <= 0) or np.any(widths >= 2 * radii):
        raise ValueError(f"shell widths must be finite and lie in (0, 2 * radius), got {widths}")
    if not np.isfinite(scattering_per_m) or scattering_per_m <= 0:
        raise ValueError(f"scattering_per_m must be finite and positive, got {scattering_per_m}")
    if not -1 < g < 1:
        raise ValueError(f"g must lie in (-1, 1), got {g}")
    outermost_m = np.max(radii + widths / 2)
    if not np.isfinite(max_path_m) or max_path_m <= outermost_m:
        raise ValueError(f"max_path_m must exceed the outer radius {outermost_m} m, got {max_path_m}")
    for name, value in (("photons_per_batch", photons_per_batch), ("batches", batches),
                        ("quadrature_order", quadrature_order)):
        if not isinstance(value, (int, np.integer)) or value < 2:
            raise ValueError(f"{name} must be an integer >= 2, got {value}")
    return _ShellInputs(absorptions_per_m=absorptions_per_m, radii_m=radii, widths_m=widths)


def _unit_interval_rule(quadrature_order):
    """Gauss-Legendre nodes and weights mapped from [-1, 1] to fractions of a chord."""
    nodes, weights = roots_legendre(quadrature_order)
    # t = (x+1)/2 and dt = dx/2 map the rule onto fractions of the chord.
    return (nodes + 1) / 2, weights / 2


def shell_estimate(*, scattering_per_m: float = 0.022, g: float = 0.9,
                   absorptions: ArrayLike = (0.02, 0.07), radii_m: ArrayLike = (20.0, 80.0),
                   widths_m: ArrayLike = 0.5, photons_per_batch: int = 4000,
                   batches: int = 16, max_path_m: float = 1000.0, seed: int = 1731,
                   quadrature_order: int = 8) -> np.ndarray:
    """Return batch estimates. Axes: batch, absorption, radius, order, observable.

    Observables, indexed by :class:`Observable`: (1, radial_cosine,
    radial_cosine**2, path, cosine*path).
    Track length after the path cap is not tallied; its weight is at most
    exp(-mu_a * max_path_m). Check the truncation by repeating the run with a
    larger max_path_m.

    The defaults are illustrative values for a water-like medium (scattering
    0.022/m, g = 0.9, absorption 0.02 and 0.07 /m, shells at 20 and 80 m);
    they are not tied to a measurement.

    The order-0 part obeys the closed form of the module docstring,
    phi_0 = (1/V) integral of exp(-(mu_a+mu_s) r) dr over the shell.

    Parameters
    ----------
    scattering_per_m, absorptions : float, array_like
        Positive scattering coefficient and absorption coefficients, in 1/m.
    g : float
        Mean scattering cosine in (-1, 1).
    radii_m, widths_m : array_like
        Shell centers and full widths in m. A width must be less than twice
        its radius. One width can be broadcast to all shells.
    photons_per_batch, batches : int
        Histories per batch and number of batches. Each is at least two.
    max_path_m : float
        Flight path cap, in m, beyond all shells. Survival weight at the
        cap is exp(-mu_a * max_path_m).
    seed : int
        Random seed for the first batch. Successive batches increment it.
    quadrature_order : int
        Gauss-Legendre nodes on each chord, at least two.

    Returns
    -------
    ndarray
        Shape (batches, absorptions, radii, _ORDER_BINS = 3, _OBSERVABLES = 5). Orders are zero, one
        and two or more collisions. The first three observables are per
        emitted photon in 1/m^2, and the last two in 1/m.

    Example
    -------
    Each unscattered track is radial, so its current equals its fluence.
    >>> batch = shell_estimate(radii_m=[1.], absorptions=[1.], photons_per_batch=2,
    ...                        batches=2, max_path_m=2., quadrature_order=2)
    >>> np.array_equal(batch[..., 0, 0], batch[..., 0, 1])
    True

    Order-0 fluence against its closed form, for mu_a = 0.07/m, mu_s = 0.5/m
    and a shell of centre 2 m and width 1 m. The Monte Carlo value agrees
    with the integral to 1 %:
    >>> mu_a, mu_s = 0.07, 0.5
    >>> batch = shell_estimate(scattering_per_m=mu_s, absorptions=[mu_a], radii_m=[2.],
    ...                        widths_m=1., photons_per_batch=20000, batches=4,
    ...                        max_path_m=60.)
    >>> mc = batch[:, 0, 0, 0, Observable.FLUENCE].mean()
    >>> volume_m3 = 4 * np.pi / 3 * (2.5**3 - 1.5**3)
    >>> exact = (np.exp(-(mu_a + mu_s) * 1.5) - np.exp(-(mu_a + mu_s) * 2.5)) / (mu_a + mu_s) / volume_m3
    >>> bool(abs(mc / exact - 1) < 0.01)
    True
    """
    inputs = _checked_inputs(
        scattering_per_m=scattering_per_m, g=g, absorptions=absorptions, radii_m=radii_m,
        widths_m=widths_m, max_path_m=max_path_m, photons_per_batch=photons_per_batch,
        batches=batches, quadrature_order=quadrature_order,
    )
    gauss_nodes, gauss_weights = _unit_interval_rule(quadrature_order)
    return np.array([
        _walk(photons=photons_per_batch, seed=seed + b, scattering_per_m=scattering_per_m, g=g,
              absorptions_per_m=inputs.absorptions_per_m, radii_m=inputs.radii_m, widths_m=inputs.widths_m,
              max_path_m=max_path_m, gauss_nodes=gauss_nodes, gauss_weights=gauss_weights)
        for b in range(batches)
    ])


class RatioEstimate(NamedTuple):
    """Ratio of batch means and its paired-batch standard error."""
    ratio: np.ndarray
    standard_error: np.ndarray


def ratio_with_standard_error(batch_data: ArrayLike,
                              numerator: int = Observable.CURRENT) -> RatioEstimate:
    r"""Ratio of ensemble means, with paired-batch delta-method standard error.

    For numerator :math:`f_b` and fluence :math:`q_b` in batch :math:`b`,
    :math:`R=\bar f/\bar q` and
    :math:`\mathrm{SE}=s(f_b-Rq_b)/(\sqrt{B}\,\bar q)`.
    The default numerator is radial current. Empty fluence bins give an
    undefined ratio and error.

    Parameters
    ----------
    batch_data : array_like
        Shape (B, ..., 5) with batch first and observable last, as returned
        by :func:`shell_estimate`; B is at least two.
    numerator : int or Observable
        Observable divided by the fluence.

    Returns
    -------
    RatioEstimate
        ``ratio`` and ``standard_error``, each of shape (...).

    Example
    -------
    >>> ratio = ratio_with_standard_error(np.array([[2., 1.], [4., 2.]]))
    >>> float(ratio.ratio), float(ratio.standard_error)
    (0.5, 0.0)
    """
    data = np.asarray(batch_data)
    fluence = data[..., Observable.FLUENCE]
    moment = data[..., numerator]
    mean_fluence = fluence.mean(axis=0)
    mean_moment = moment.mean(axis=0)
    ratio = mean_moment / mean_fluence
    residual = moment - ratio[None, ...] * fluence
    standard_error = residual.std(axis=0, ddof=1) / (np.sqrt(len(fluence)) * mean_fluence)
    return RatioEstimate(ratio, standard_error)
