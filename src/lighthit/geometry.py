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
========================  ==========================  ======
symbol                    name in the code            unit
========================  ==========================  ======
:math:`\mathbf{r}_k`      ``positions_m``             m
:math:`\bar{\mathbf r}`   ``centroid_m``              m
:math:`R_b`               ``bounding_radius_m``       m
:math:`\mathbf{x}_s`      ``position_m`` (source)     m
:math:`r_k`               distance OM - source        m
:math:`[r_1, r_2]`        ``minimum_range_m``         m
:math:`f`                 ``margin``                  1
========================  ==========================  ======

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
   With :math:`r_k = |\mathbf r_k - \mathbf x_s|`, the range
   :math:`[r_1, \max(r_2, f\max_k r_k)]` covers every OM. It depends only on
   the geometry, never on the brightness of the source, so the set of OMs a
   table covers does not change with it. An OM closer than :math:`r_1` is
   an error.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import DetectorArray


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
    def from_positions(cls, positions_m) -> GeometryRegion:
        """The region of the OMs at ``positions_m``, a finite nonempty ``(K, 3)`` array, m."""
        positions = np.asarray(positions_m, float)
        if (positions.ndim != 2 or positions.shape[1:] != (3,) or not len(positions)
                or not np.isfinite(positions).all()):
            raise ValueError("positions_m must be a finite nonempty (N,3) array")
        centroid = positions.mean(axis=0)
        low = positions.min(axis=0)
        high = positions.max(axis=0)
        return cls(
            len(positions), _readonly_vector(centroid), _readonly_vector(low),
            _readonly_vector(high), _readonly_vector(high - low),
            float(np.max(np.linalg.norm(positions - centroid[None, :], axis=1))))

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
    """
    array: GeometryRegion
    clusters: dict[int, GeometryRegion]

    @property
    def centroid_m(self) -> np.ndarray:
        return self.array.centroid_m

    @property
    def bounds_min_m(self) -> np.ndarray:
        return self.array.bounds_min_m

    @property
    def bounds_max_m(self) -> np.ndarray:
        return self.array.bounds_max_m

    @property
    def size_m(self) -> np.ndarray:
        return self.array.size_m

    @property
    def bounding_radius_m(self) -> float:
        return self.array.bounding_radius_m

    def as_dict(self) -> dict:
        """The summary as plain numbers and lists, cluster keys as strings, for JSON."""
        return {
            "array": self.array.as_dict(),
            "clusters": {str(key): value.as_dict()
                         for key, value in self.clusters.items()},
        }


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
    """
    # 2. cluster of every OM, if the detector has one
    cluster = None
    for name in ("cluster_id", "cluster"):
        if name in detector.identifiers:
            cluster = np.asarray(detector.identifiers[name])
            break
    clusters = {}
    if cluster is not None:
        numeric = cluster.astype(float)
        if (not np.isfinite(numeric).all()
                or np.any(numeric != np.floor(numeric))):
            raise ValueError("cluster identifiers must be finite integers")
        for value in np.unique(cluster):
            clusters[int(value)] = GeometryRegion.from_positions(
                detector.positions_m[cluster == value])

    # 1. the whole array
    return DetectorGeometrySummary(
        GeometryRegion.from_positions(detector.positions_m), clusters)


def point_source_radial_range(detector: DetectorArray, position_m, *,
                              minimum_range_m=(3.0, 300.0), margin=1.05) -> tuple[float, float]:
    r"""Distances from a point source that cover every OM (step 3 of the module docstring).

    Parameters
    ----------
    detector : DetectorArray
        The OMs.
    position_m : (3,) array
        Source position :math:`\mathbf x_s`, m.
    minimum_range_m : (float, float)
        :math:`[r_1, r_2]`, the range covered at least, m.
    margin : float
        :math:`f > 1`, the factor beyond the farthest OM.

    Returns
    -------
    (float, float)
        :math:`r_1` and :math:`\max(r_2, f\max_k r_k)`, m.

    Example
    -------
    >>> oms = DetectorArray([[0., 0., 0.], [0., 0., 400.]], [[0., 0., 1.]] * 2, 0.15,
    ...                     lambda c: np.ones_like(c), lambda w: np.ones(len(w)))
    >>> point_source_radial_range(oms, [0., 0., -10.])
    (3.0, 430.5)
    """
    position = np.asarray(position_m, float)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise ValueError("position_m must be a finite 3-vector")
    low, high = map(float, minimum_range_m)
    if not 0 < low < high or not np.isfinite([low, high, margin]).all() or margin <= 1:
        raise ValueError("require a finite positive radial range and margin > 1")

    # r_k = |r_k - x_s|; no OM closer than r_1
    radii = np.linalg.norm(detector.positions_m - position[None, :], axis=1)
    if np.any(radii < low):
        raise ValueError(
            f"point source approaches {int(np.sum(radii < low))} OMs closer "
            f"than radial minimum {low:g} m")
    return low, max(high, float(radii.max()) * margin)


__all__ = ["GeometryRegion", "DetectorGeometrySummary", "describe_geometry",
           "point_source_radial_range"]
