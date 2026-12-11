"""Radial grid, scattered orders and detector acceptance of the tables.

:class:`CacheGrid` holds the distances and frequencies at which the tables of
:mod:`lighthit.directional` store their moments, :data:`MOMENT_ORDERS` names
the two scattered orders kept on the last axis, and
:func:`acceptance_coefficients` gives the Legendre coefficients

    alpha_l = 2 pi integral A(x) P_l(x) dx

of a detector acceptance ``A``, the weight a detector applies to the
multipole of degree ``l``.
"""
from dataclasses import dataclass
import numpy as np
from scipy.special import eval_legendre, roots_legendre
from .angular import _degree

# Cached orders, in the order of the last moment axis.
MOMENT_ORDERS = ("one_finite_L", "two_or_more")


def _validate_axis(values, name, *, low=None, high=None):
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError(f"{name} must be a nonempty finite 1-D array")
    if len(values) > 1 and np.any(np.diff(values) <= 0):
        raise ValueError(f"{name} must be strictly increasing")
    if low is not None and values[0] < low:
        raise ValueError(f"{name} must not go below {low}")
    if high is not None and values[-1] > high:
        raise ValueError(f"{name} must not exceed {high}")
    return values


def acceptance_coefficients(acceptance, degree, *, quadrature_order=512):
    """Legendre coefficients of a detector acceptance.

    ``acceptance`` maps the cosine between the detector axis and the photon
    arrival direction to a dimensionless efficiency. The returned
    ``alpha_l = 2 pi integral A(x) P_l(x) dx`` are normalized so that a
    perfectly isotropic, fully efficient detector has ``alpha_0 = 4 pi`` and
    no higher coefficient, reproducing the isotropic detector of
    :class:`~lighthit.green.PointGreenSolver`.
    """
    degree = _degree(degree, "degree")
    x, w = roots_legendre(int(quadrature_order))
    values = np.asarray(acceptance(x), dtype=float)
    if values.shape != x.shape or not np.isfinite(values).all():
        raise ValueError("acceptance must map an array of cosines to finite values")
    if np.any(values < 0):
        raise ValueError("acceptance must be nonnegative")
    ell = np.arange(degree + 1)
    return 2 * np.pi * (eval_legendre(ell[:, None], x[None, :]) * (w * values)).sum(axis=1)


def isotropic_acceptance(x):
    """A perfectly isotropic detector of unit efficiency."""
    return np.ones_like(np.asarray(x, dtype=float))


def cosine_acceptance(x):
    """A one-sided cosine response: ``max(x, 0)``, as a bare flat sensor."""
    return np.clip(np.asarray(x, dtype=float), 0.0, None)


def hemispherical_acceptance(x):
    """A smooth forward-weighted response, ``(1+x)/2``, nonzero over the sphere.

    This is a stand-in shape for a hemispherical photomultiplier behind a
    transparent sphere, chosen because it is smooth and has an elementary
    Legendre expansion. It is not a measured curve for any real module.
    """
    return (1.0 + np.asarray(x, dtype=float)) / 2.0


@dataclass(frozen=True)
class CacheGrid:
    """Distances and frequencies at which the numerical moments are stored.

    ``radii_m`` should be geometric rather than uniform: the response varies
    on a relative scale. ``omega_per_ns`` must contain zero for a cached
    charge to be defined.
    """
    radii_m: np.ndarray
    omega_per_ns: np.ndarray

    def __post_init__(self):
        object.__setattr__(self, "radii_m",
                           _validate_axis(self.radii_m, "radii_m",
                                          low=np.nextafter(0, 1)))
        object.__setattr__(self, "omega_per_ns",
                           _validate_axis(self.omega_per_ns, "omega_per_ns", low=0.0))

    @classmethod
    def geometric(cls, r_min_m, r_max_m, n_radii, omega_per_ns):
        if not 0 < r_min_m < r_max_m:
            raise ValueError("Require 0 < r_min_m < r_max_m")
        _degree(n_radii, "n_radii")
        if n_radii < 4:
            raise ValueError("Cubic interpolation needs at least four radii")
        return cls(np.geomspace(r_min_m, r_max_m, n_radii),
                   np.atleast_1d(np.asarray(omega_per_ns, float)))
