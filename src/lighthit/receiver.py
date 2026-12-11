r"""The glass sphere of an optical module (OM), where LightHit counts the light.

Why
---
Every route of LightHit counts the light where it first enters the glass
sphere of an OM. The radius of the sphere is geometry; the effective area and
the efficiencies of the OM are separate detector response
(:class:`lighthit.model.DetectorArray`). :class:`SphereSurface` holds the
radius, one for all OMs or one per OM, and finds where a ray enters the
sphere.

Notation
--------
=====================  ======================  ===============================
symbol                 name in the code        unit
=====================  ======================  ===============================
:math:`R`              ``radius_m``            m
:math:`\mathbf{o}`     ``origin_m``            m, relative to the OM centre
:math:`\hat u`         ``direction``           unit vector
:math:`t`              distance along the ray  m
:math:`p`              ``projection``          :math:`-\mathbf{o}\cdot\hat u`, m
:math:`q`              ``outside``             :math:`|\mathbf{o}|^2 - R^2`, m²
=====================  ======================  ===============================

Method
------
The ray :math:`\mathbf{o} + t\hat u` meets the sphere
:math:`|\mathbf{x}| = R` where

.. math::
    t^2 - 2pt + q = 0, \qquad t_\pm = p \pm \sqrt{p^2 - q} .

1. An origin inside or on the sphere (:math:`q \le 0`) is already at the
   receiver: :math:`t = 0`.
2. Outside, the ray enters the sphere if the roots are real,
   :math:`p^2 \ge q`, and lie ahead, :math:`p > 0` (then both roots are
   positive, since :math:`t_+ t_- = q > 0`). The entry is the nearer root,
   computed without cancellation from :math:`t_- t_+ = q`:

   .. math::
       t_- = \frac{q}{p + \sqrt{p^2 - q}} .

3. Otherwise the ray misses: :math:`t = \infty`.

``docs/receiver-surface.md`` ("Scattered light at the glass surface") describes how
the routes use the first entry.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SphereSurface:
    """Glass sphere of the OMs, with one radius or a radius per OM.

    Attributes
    ----------
    radius_m : float or (N,) array
        Radius :math:`R` of the sphere, m; finite and positive.

    Example
    -------
    >>> SphereSurface(0.216).radii(3).tolist()
    [0.216, 0.216, 0.216]
    """
    radius_m: np.ndarray | float

    def __post_init__(self):
        radius = np.asarray(self.radius_m, float)
        if radius.ndim > 1 or not np.isfinite(radius).all() or np.any(radius <= 0):
            raise ValueError('surface radius_m must be finite and positive')
        object.__setattr__(self, 'radius_m', radius.copy())

    def radii(self, count: int) -> np.ndarray:
        """Radius of each of ``count`` OMs, m, shape ``(count,)``."""
        return np.broadcast_to(self.radius_m, (count,))

    def subset(self, indices) -> SphereSurface:
        """The surface of the OMs ``indices`` (itself if the radius is common)."""
        return self if self.radius_m.ndim == 0 else SphereSurface(self.radius_m[indices])

    def entry_distance(self, origin_m, direction, *, receiver: int = 0) -> np.ndarray:
        r"""Distance :math:`t` along a ray to its first entry into the sphere.

        Steps 1-3 of the module docstring: :math:`t = 0` inside,
        :math:`t_- = q/(p + \sqrt{p^2 - q})` for a ray that enters,
        :math:`\infty` for a ray that misses.

        Parameters
        ----------
        origin_m : (..., 3) array
            Start :math:`\mathbf{o}` of the rays relative to the OM centre, m.
        direction : (..., 3) array
            Unit directions :math:`\hat u`.
        receiver : int
            OM whose radius is used when the radius is given per OM.

        Returns
        -------
        (...) array
            :math:`t`, m.

        Example
        -------
        A ray from 2 m before the centre, one that passes 1 m beside it, and
        one from inside:

        >>> glass = SphereSurface(0.5)
        >>> glass.entry_distance(np.array([[0., 0., -2.], [1., 0., -2.], [0.1, 0., 0.]]),
        ...                      np.array([[0., 0., 1.], [0., 0., 1.], [0., 0., 1.]])).tolist()
        [1.5, inf, 0.0]
        """
        origin = np.asarray(origin_m, float)
        direction = np.asarray(direction, float)
        if origin.shape[-1:] != (3,) or direction.shape[-1:] != (3,):
            raise ValueError('ray origins and directions need three coordinates')
        if not np.isfinite(origin).all() or not np.isfinite(direction).all():
            raise ValueError('ray origins and directions must be finite')
        if not np.allclose(np.linalg.norm(direction, axis=-1), 1., rtol=1e-12, atol=1e-12):
            raise ValueError('ray directions must be unit vectors')
        radius = self.radius_m if self.radius_m.ndim == 0 else self.radius_m[receiver]

        # t^2 - 2 p t + q = 0, p = -o.u, q = |o|^2 - R^2
        projection = -np.sum(origin * direction, axis=-1)
        outside = np.sum(origin * origin, axis=-1) - radius * radius
        discriminant = projection * projection - outside

        # nearer root t_- = q / (p + sqrt(p^2 - q))
        root = np.sqrt(np.maximum(discriminant, 0.))
        denominator = projection + root
        distance = np.divide(outside, denominator, out=np.full_like(outside, np.inf),
                             where=denominator > 0)

        # inside: 0; ahead and real roots: t_-; otherwise a miss
        return np.where(outside <= 0, 0.,
                        np.where((discriminant >= 0) & (projection > 0), distance, np.inf))
