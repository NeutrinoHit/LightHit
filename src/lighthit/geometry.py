r"""Extent of a detector: centre, bounding box and radius, of the array and its clusters.

Why
---
Before a route runs, two geometric questions come up: where to place a test
source (the centre of the array or of one cluster), and over which distances
from a point source the tables must reach so that every OM is covered. Both
need only the OM positions. :func:`describe_geometry` answers the first,
:func:`point_source_radial_range` the second; neither assumes a detector type.

Notation
--------
==========================  ==========================  ======
symbol                      name in the code            unit
==========================  ==========================  ======
:math:`\mathbf{r}_k`        ``positions_m``             m
:math:`\bar{\mathbf r}`     ``centroid_m``              m
:math:`R_b`                 ``bounding_radius_m``       m
:math:`\mathbf{x}_s`        ``position_m`` (source)     m
:math:`d_k`                 ``distance_m``              m
:math:`r_{min}, r_{max}`    ``minimum_range_m``         m
:math:`f`                   ``margin``                  1
==========================  ==========================  ======

Method
------
1. **Region** (:meth:`GeometryRegion.from_positions`). For OMs
   :math:`\mathbf r_1 \dots \mathbf r_K`: the centroid
   :math:`\bar{\mathbf r} = \frac1K\sum_k \mathbf r_k`, the axis-aligned box
   :math:`[\min_k \mathbf r_k, \max_k \mathbf r_k]` and its size, and the
   bounding radius :math:`R_b = \max_k |\mathbf r_k - \bar{\mathbf r}|`.
2. **Clusters** (:func:`describe_geometry`). The same for the OMs of each
   value of the identifier ``cluster_id`` (or ``cluster``) of the detector.
3. **Radial range of a point source** (:func:`point_source_radial_range`).
   With the distances :math:`d_k = |\mathbf r_k - \mathbf x_s|`, the range
   :math:`[r_{min}, \max(r_{max}, f\max_k d_k)]` covers every OM. It depends
   only on the geometry, never on the brightness of the source, so the set of
   OMs a table covers does not change with it. An OM closer than
   :math:`r_{min}` is an error.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from .model import DetectorArray


#: Range of distances from a point source that is covered at least, m: the
#: radial range of the order >=2 tables, ``KernelConfig.radial_range_m``
#: (section 5 of ``docs/computation.md``).
MINIMUM_RANGE_M = (3.0, 300.0)

#: Factor beyond the farthest OM: the farthest OM lies at 1/1.05 of the upper
#: end of the table. The step of the radii of the routes' tables is
#: :math:`\ln(100)/219 = 0.021`, so at least two of their intervals lie beyond
#: the farthest OM (:math:`e^{2 \cdot 0.021} = 1.043`): the cubic spline is
#: least accurate in its two end intervals.
RANGE_MARGIN = 1.05


class RadialRange(NamedTuple):
    """Distances from a point source covered by a table (step 3 of the module docstring)."""

    #: :math:`r_{min}`, m.
    low_m: float
    #: :math:`\max(r_{max}, f \max_k d_k)`, m.
    high_m: float


def _readonly_vector(value) -> np.ndarray:
    """A read-only float copy of ``value``."""
    array = np.asarray(value, float).copy()
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class GeometryRegion:
    r"""Centre and extent of a set of OMs (step 1 of the module docstring).

    Attributes
    ----------
    modules : int
        Number of OMs :math:`K`.
    centroid_m : (3,) array
        :math:`\bar{\mathbf r}`, m.
    bounds_min_m, bounds_max_m : (3,) arrays
        Corners of the axis-aligned bounding box, m.
    size_m : (3,) array
        ``bounds_max_m - bounds_min_m``, m.
    bounding_radius_m : float
        :math:`R_b = \max_k |\mathbf r_k - \bar{\mathbf r}|`, m.

    Example
    -------
    >>> region = GeometryRegion.from_positions([[0., 0., 0.], [0., 0., 10.]])
    >>> region.centroid_m.tolist(), region.bounding_radius_m
    ([0.0, 0.0, 5.0], 5.0)
    """
    modules: int
    centroid_m: np.ndarray
    bounds_min_m: np.ndarray
    bounds_max_m: np.ndarray
    size_m: np.ndarray
    bounding_radius_m: float

    @classmethod
    def from_positions(cls, positions_m: ArrayLike) -> GeometryRegion:
        """The region of the OMs at ``positions_m``, a finite nonempty ``(K, 3)`` array, m.

        Returns
        -------
        GeometryRegion
        """
        positions = np.asarray(positions_m, float)
        if (positions.ndim != 2 or positions.shape[1:] != (3,) or not len(positions)
                or not np.isfinite(positions).all()):
            raise ValueError("positions_m must be a finite nonempty (N,3) array")
        centroid = positions.mean(axis=0)
        low = positions.min(axis=0)
        high = positions.max(axis=0)
        return cls(
            modules=len(positions), centroid_m=_readonly_vector(centroid),
            bounds_min_m=_readonly_vector(low), bounds_max_m=_readonly_vector(high),
            size_m=_readonly_vector(high - low),
            bounding_radius_m=float(np.max(np.linalg.norm(positions - centroid[None, :], axis=1))))

    def as_dict(self) -> dict:
        """The region as plain numbers and lists, for JSON."""
        return {
            "modules": self.modules,
            "centroid_m": self.centroid_m.tolist(),
            "bounds_min_m": self.bounds_min_m.tolist(),
            "bounds_max_m": self.bounds_max_m.tolist(),
            "size_m": self.size_m.tolist(),
            "bounding_radius_m": self.bounding_radius_m,
        }


@dataclass(frozen=True)
class DetectorGeometrySummary:
    """The region of the whole array and of each cluster (step 2 of the module docstring).

    The properties ``centroid_m``, ``bounds_min_m``, ``bounds_max_m``,
    ``size_m`` and ``bounding_radius_m`` are those of the whole array.

    Attributes
    ----------
    array : GeometryRegion
        All OMs.
    clusters : dict[int, GeometryRegion]
        The OMs of each cluster; empty if the detector has no cluster
        identifier.

    Example
    -------
    >>> summary = DetectorGeometrySummary(
    ...     array=GeometryRegion.from_positions([[0., 0., 0.], [2., 0., 0.]]), clusters={})
    >>> summary.centroid_m.tolist(), summary.size_m.tolist(), summary.bounding_radius_m
    ([1.0, 0.0, 0.0], [2.0, 0.0, 0.0], 1.0)
    """
    array: GeometryRegion
    clusters: dict[int, GeometryRegion]

    @property
    def centroid_m(self) -> np.ndarray:
        """Centroid of the whole array, m; returns a (3,) array (example in the class docstring)."""
        return self.array.centroid_m

    @property
    def bounds_min_m(self) -> np.ndarray:
        """Lower corner of the bounding box of the array, m; returns a (3,) array."""
        return self.array.bounds_min_m

    @property
    def bounds_max_m(self) -> np.ndarray:
        """Upper corner of the bounding box of the array, m; returns a (3,) array."""
        return self.array.bounds_max_m

    @property
    def size_m(self) -> np.ndarray:
        """Size of the bounding box of the array, m; returns a (3,) array."""
        return self.array.size_m

    @property
    def bounding_radius_m(self) -> float:
        """Bounding radius of the array about its centroid, m; returns a float."""
        return self.array.bounding_radius_m

    def as_dict(self) -> dict:
        """The summary as plain numbers and lists, cluster keys as strings, for JSON."""
        return {
            "array": self.array.as_dict(),
            "clusters": {str(key): value.as_dict()
                         for key, value in self.clusters.items()},
        }


#: Names under which a detector may carry the numbers of its OMs, the name of
#: the package first. In a Baikal-GVD geometry file a "subcluster" is one string.
IDENTIFIER_NAMES = {
    "cluster_id": ("cluster_id", "cluster"),
    "string_id": ("string_id", "string", "subcluster"),
    "module_id": ("module_id", "module", "channel"),
}


def identifier(detector: DetectorArray, name: str, default: ArrayLike | None = None) -> np.ndarray | None:
    """The numbers ``name`` of the OMs, under any name of :data:`IDENTIFIER_NAMES`.

    Parameters
    ----------
    detector : DetectorArray
        The OMs with their ``identifiers``.
    name : {"cluster_id", "string_id", "module_id"}
        Which numbers.
    default : array-like, optional
        Returned when the detector has none of the names.

    Returns
    -------
    (J,) array or None

    Example
    -------
    >>> from types import SimpleNamespace
    >>> oms = SimpleNamespace(identifiers={"string": [4, 4, 5]})
    >>> identifier(oms, "string_id").tolist(), identifier(oms, "cluster_id") is None
    ([4, 4, 5], True)
    """
    for known in IDENTIFIER_NAMES[name]:
        if known in detector.identifiers:
            return np.asarray(detector.identifiers[known])
    return None if default is None else np.asarray(default)


def describe_geometry(detector: DetectorArray) -> DetectorGeometrySummary:
    """Region of the whole array and of each cluster (steps 1-2 of the module docstring).

    Parameters
    ----------
    detector : DetectorArray
        The OMs. The identifier ``cluster_id``, or else ``cluster``, groups
        them; its values must be integers.

    Returns
    -------
    DetectorGeometrySummary
        The region of all OMs and of each cluster.

    Example
    -------
    >>> oms = DetectorArray(
    ...     positions_m=[[0., 0., 0.], [0., 0., 2.], [10., 0., 0.]],
    ...     orientations=[[0., 0., -1.]] * 3, effective_area_m2=0.15,
    ...     angular_acceptance=lambda c: np.ones_like(c),
    ...     spectral_efficiency=lambda w: np.ones(len(w)),
    ...     identifiers={"cluster": np.array([0, 0, 1])})
    >>> summary = describe_geometry(oms)
    >>> sorted(summary.clusters), summary.clusters[0].centroid_m.tolist()
    ([0, 1], [0.0, 0.0, 1.0])
    """
    # 1. the whole array
    array = GeometryRegion.from_positions(detector.positions_m)

    # 2. cluster of every OM, if the detector has one
    cluster = identifier(detector, "cluster_id")
    clusters = {}
    if cluster is not None:
        numeric = cluster.astype(float)
        if (not np.isfinite(numeric).all()
                or np.any(numeric != np.floor(numeric))):
            raise ValueError("cluster identifiers must be finite integers")
        for value in np.unique(cluster):
            clusters[int(value)] = GeometryRegion.from_positions(
                detector.positions_m[cluster == value])
    return DetectorGeometrySummary(array=array, clusters=clusters)


def point_source_radial_range(detector: DetectorArray, position_m: ArrayLike, *,
                              minimum_range_m: tuple[float, float] = MINIMUM_RANGE_M,
                              margin: float = RANGE_MARGIN) -> RadialRange:
    r"""Distances from a point source that cover every OM (step 3 of the module docstring).

    Parameters
    ----------
    detector : DetectorArray
        The OMs.
    position_m : (3,) array
        Source position :math:`\mathbf x_s`, m.
    minimum_range_m : (float, float)
        :math:`[r_{min}, r_{max}]`, the range covered at least, m
        (:data:`MINIMUM_RANGE_M`).
    margin : float
        :math:`f > 1`, the factor beyond the farthest OM (:data:`RANGE_MARGIN`).

    Returns
    -------
    RadialRange
        ``low_m`` = :math:`r_{min}`, ``high_m`` =
        :math:`\max(r_{max}, f\max_k d_k)`, m.

    Example
    -------
    >>> oms = DetectorArray(
    ...     positions_m=[[0., 0., 0.], [0., 0., 400.]], orientations=[[0., 0., 1.]] * 2,
    ...     effective_area_m2=0.15, angular_acceptance=lambda c: np.ones_like(c),
    ...     spectral_efficiency=lambda w: np.ones(len(w)))
    >>> point_source_radial_range(oms, [0., 0., -10.])
    RadialRange(low_m=3.0, high_m=430.5)
    """
    position = np.asarray(position_m, float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("position_m must be a finite 3-vector")
    r_min_m, r_max_m = map(float, minimum_range_m)
    if (not 0 < r_min_m < r_max_m or not np.isfinite([r_min_m, r_max_m, margin]).all()
            or margin <= 1):
        raise ValueError("require a finite positive radial range and margin > 1")

    # d_k = |r_k - x_s|; no OM closer than r_min
    distance_m = np.linalg.norm(detector.positions_m - position[None, :], axis=1)
    if np.any(distance_m < r_min_m):
        raise ValueError(
            f"point source approaches {int(np.sum(distance_m < r_min_m))} OMs closer "
            f"than radial minimum {r_min_m:g} m")
    return RadialRange(r_min_m, max(r_max_m, float(distance_m.max()) * margin))


__all__ = ["GeometryRegion", "DetectorGeometrySummary", "RadialRange", "describe_geometry",
           "point_source_radial_range", "MINIMUM_RANGE_M", "RANGE_MARGIN"]
