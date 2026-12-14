r"""Probe cells around a point source: shells in distance and in polar cosine.

Why
---
The validation of :mod:`lighthit.validation` compares a Monte Carlo of photon
paths with the solution of the transport equation. Neither is compared at a
point: a Monte Carlo has no photons at a point, and the truncated solution
does not resolve one. Both are averaged over the same finite volume, a
*cell*, and the comparison is repeated on smaller cells to see that the
agreement does not depend on the cell size.

A cell measures the scalar fluence averaged over its volume,
:math:`\bar\Phi = (1/V)\times` (total length of the photon paths inside the
cell). It is a probe and absorbs nothing: a photon that crosses it several
times contributes each time. It is neither a glass sphere nor a counter of
first entries.

Notation
--------
The source is at the origin and its axis (the direction of a beam) is
:math:`\hat z`.

=====================  ==========================  ===================================
symbol                 code                        meaning
=====================  ==========================  ===================================
:math:`r`              ``r_min_m``, ``r_max_m``    distance from the source, m
:math:`\mu`            ``mu_min``, ``mu_max``      :math:`\cos\theta`, :math:`\theta`
                                                   the angle to the source axis
:math:`V`              ``volume_m3``               volume of the cell, m^3
=====================  ==========================  ===================================

Method
------
A cell is :math:`r_{min} < r < r_{max}`, :math:`\mu_{min} < \mu < \mu_{max}`,
all azimuths. A directed source in an isotropic medium with a scalar receiver
is symmetric about its axis, so the average over the azimuth loses nothing.
Its volume is

.. math::
    V = \int r^2\,dr\,d\mu\,d\varphi
      = \frac{2\pi}{3}\,(r_{max}^3 - r_{min}^3)\,(\mu_{max} - \mu_{min}) .

The validation and its figures: ``docs/pencil-validation.md``.
"""
from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np


@dataclass(frozen=True)
class AxisymmetricCell:
    r"""The volume :math:`r_{min} < r < r_{max}`, :math:`\mu_{min} < \cos\theta < \mu_{max}`, all azimuths.

    Azimuth covers 2*pi. A directed source and scalar receiver in an isotropic
    medium are axially symmetric, so the azimuth average loses no information.
    Cells are nonabsorbing probes: all visits and recrossings contribute.
    They are neither glass surfaces nor first-entry photon counters.

    Attributes
    ----------
    r_min_m, r_max_m : float
        Distances from the source, m; :math:`0 < r_{min} < r_{max}`.
    mu_min, mu_max : float
        Cosines of the angle to the source axis :math:`\hat z`;
        :math:`-1 \le \mu_{min} < \mu_{max} \le 1`. A cell with
        :math:`\mu_{max} = 1` is a forward cap and contains the axis.
    label : str
        Name of the cell in reports.

    Example
    -------
    >>> cell = AxisymmetricCell(1.0, 2.0, 0.5, 1.0, label="forward")
    >>> cell.r_max_m - cell.r_min_m, cell.mu_max - cell.mu_min
    (1.0, 0.5)
    >>> AxisymmetricCell(2.0, 1.0, 0.5, 1.0)
    Traceback (most recent call last):
        ...
    ValueError: require 0 < r_min < r_max and -1 <= mu_min < mu_max <= 1
    """
    r_min_m: float
    r_max_m: float
    mu_min: float
    mu_max: float
    label: str = ""

    def __post_init__(self):
        values = np.array([self.r_min_m, self.r_max_m, self.mu_min, self.mu_max], float)
        if not np.isfinite(values).all():
            raise ValueError("cell bounds must be finite")
        if not 0 < self.r_min_m < self.r_max_m or not -1 <= self.mu_min < self.mu_max <= 1:
            raise ValueError("require 0 < r_min < r_max and -1 <= mu_min < mu_max <= 1")

    @property
    def volume_m3(self) -> float:
        r"""Volume of the cell, m^3.

        .. math::
            V = \frac{2\pi}{3}\,(r_{max} - r_{min})\,
                (r_{max}^2 + r_{max} r_{min} + r_{min}^2)\,(\mu_{max} - \mu_{min}),

        which is :math:`\frac{2\pi}{3}(r_{max}^3 - r_{min}^3)(\mu_{max} - \mu_{min})`
        with the difference of cubes factored, so that a thin shell loses no
        digits.

        Example
        -------
        The whole shell between 1 m and 2 m:
        :math:`\frac{4\pi}{3}(8 - 1) = 29.3215` m^3.

        >>> round(float(AxisymmetricCell(1.0, 2.0, -1.0, 1.0).volume_m3), 4)
        29.3215
        """
        return 2*np.pi/3*(self.r_max_m-self.r_min_m)*(
            self.r_max_m**2+self.r_max_m*self.r_min_m+self.r_min_m**2)*(self.mu_max-self.mu_min)

    @property
    def centre_m(self) -> np.ndarray:
        r"""Point at the middle radius and the middle cosine of the cell, in the plane :math:`y = 0`.

        .. math::
            r_c = \frac{r_{min} + r_{max}}{2},\quad
            \mu_c = \frac{\mu_{min} + \mu_{max}}{2},\quad
            (r_c\sin\theta_c,\ 0,\ r_c\,\mu_c),\quad
            \sin\theta_c = \sqrt{(1 - \mu_c)(1 + \mu_c)} .

        Representative meridional point; not a replacement for averaging,
        and not the centre of mass of the cell.

        Returns
        -------
        (3,) array
            m; :math:`z` along the source axis.

        Example
        -------
        >>> AxisymmetricCell(1.0, 3.0, 0.2, 1.0).centre_m.round(12)
        array([1.6, 0. , 1.2])
        """
        r = (self.r_min_m+self.r_max_m)/2
        mu = (self.mu_min+self.mu_max)/2
        return np.array([r*np.sqrt((1-mu)*(1+mu)), 0., r*mu])

    def refined(self, factor: float = 0.5) -> AxisymmetricCell:
        r"""A smaller cell: the widths in :math:`r` and in :math:`\mu` multiplied by ``factor``.

        Shrink radial and polar-cosine widths about their centres.
        A forward cap stays attached to mu=1, retaining its ballistic ray.
        A backward cap similarly stays attached to mu=-1. A cell that touches
        both poles is treated as a backward cap.

        Parameters
        ----------
        factor : float
            Ratio of the new widths to the old ones, in :math:`(0, 1]`. The
            default halves the cell, one step of a refinement sequence.

        Returns
        -------
        AxisymmetricCell
            With the same label.

        Example
        -------
        A forward cap keeps :math:`\mu = 1`; a cell away from the poles
        shrinks about its middle:

        >>> cap = AxisymmetricCell(1.0, 3.0, 0.8, 1.0).refined()
        >>> cap.r_min_m, cap.r_max_m, round(cap.mu_min, 12), cap.mu_max
        (1.5, 2.5, 0.9, 1.0)
        >>> side = AxisymmetricCell(1.0, 3.0, -0.2, 0.2).refined()
        >>> side.mu_min, side.mu_max
        (-0.1, 0.1)
        """
        if not np.isfinite(factor) or not 0 < factor <= 1:
            raise ValueError("refinement factor must be in (0,1]")
        r_centre = (self.r_min_m+self.r_max_m)/2
        half_width_r = (self.r_max_m-self.r_min_m)*factor/2
        mu_width = (self.mu_max-self.mu_min)*factor
        mu_centre = (self.mu_min+self.mu_max)/2
        mu_min, mu_max = mu_centre-mu_width/2, mu_centre+mu_width/2
        if self.mu_max == 1.:
            mu_min, mu_max = 1-mu_width, 1.
        if self.mu_min == -1.:
            mu_min, mu_max = -1., -1+mu_width
        return AxisymmetricCell(r_min_m=r_centre-half_width_r, r_max_m=r_centre+half_width_r,
                                mu_min=mu_min, mu_max=mu_max, label=self.label)


class CellBounds(NamedTuple):
    """Cells and their bounds as an array (:func:`cell_arrays`); unpacks as ``cells, bounds``.

    Attributes
    ----------
    cells : tuple of AxisymmetricCell
        The cells, in the given order.
    bounds : (N, 4) array
        Columns ``r_min_m``, ``r_max_m`` (m), ``mu_min``, ``mu_max``.
    """
    cells: tuple
    bounds: np.ndarray


def cell_arrays(cells: Iterable[AxisymmetricCell]) -> CellBounds:
    """The cells as a tuple and their bounds as one array, for compiled loops.

    Parameters
    ----------
    cells : iterable of AxisymmetricCell
        At least one cell.

    Returns
    -------
    CellBounds
        ``(cells, bounds)``; ``bounds`` has shape (N, 4) with the columns
        ``r_min_m``, ``r_max_m``, ``mu_min``, ``mu_max``.

    Raises
    ------
    ValueError
        No cell, or an item that is not an :class:`AxisymmetricCell`.

    Example
    -------
    >>> cells, bounds = cell_arrays([AxisymmetricCell(1.0, 2.0, 0.5, 1.0)])
    >>> bounds
    array([[1. , 2. , 0.5, 1. ]])
    """
    cells = tuple(cells)
    if not cells or any(not isinstance(c, AxisymmetricCell) for c in cells):
        raise ValueError("provide at least one AxisymmetricCell")
    bounds = np.array([[c.r_min_m, c.r_max_m, c.mu_min, c.mu_max] for c in cells], float)
    return CellBounds(cells, bounds)
