r"""The transverse stencil of the axial-slice basis: five points per slice that keep five moments of its light.

Why
---
A slice of the shower axis (:mod:`lighthit.axial_slices`) collects the light
of the chord points within about one slice spacing of it. Putting all this
light on the axis moves every point by its distance :math:`\rho` from the
axis; on the stored Geant4 100 GeV electron the rms of :math:`\rho` is
0.06-0.07 m (:mod:`lighthit.axial_source`, "Why"), and for a hadronic shower
much more. The stencil keeps, per slice and per channel
:math:`(\ell, m, \omega)`, the zeroth, the two first and the two diagonal
second transverse moments of the light exactly with five points. Collapsing
every slice onto its axis instead raised the order :math:`\ge 2` L1 error of
the default route from 0.309 % to 1.11 % on a 100 GeV electron and from
0.044 % to 18.2 % on a 100 GeV pion
(``experiments/ideas/shower-basis-transverse.toml``).

Notation
--------
===================================  =======================  ======================================
symbol                               name in the code         meaning, unit
===================================  =======================  ======================================
:math:`x, y`                         ``x``, ``y``             :math:`\boldsymbol\rho\cdot\hat e_1`,
                                                              :math:`\boldsymbol\rho\cdot\hat e_2`, m
:math:`M_k`, :math:`k = 0..4`        ``m0, mx, my, mxx,       moments of a slice of the weights
                                     myy``                    :math:`1, x, y, x^2, y^2`
:math:`s`                            ``stencil_m``            arm of the stencil, m
:math:`(c_x, c_y)`                   ``centroid_m``           centre of the stencil of a slice, m
:math:`a_0, a_{\pm x}, a_{\pm y}`    ``values``               weights of the five points
:math:`\rho_{thin}`                  ``stencil_threshold_m``  below it a slice keeps one point, m
===================================  =======================  ======================================

Method
------
1. **Moments** (:func:`transverse_moment_factors`, :func:`slice_light_moments`):
   every chord point carries the five weights :math:`1, x, y, x^2, y^2`; the
   light of field 0 summed with its slice weights gives :math:`M_k` of every
   slice.
2. **Thin or wide** (:func:`stencil_layout`): a slice is *thin* and keeps one
   point at the centroid :math:`(M_x/M_0, M_y/M_0)` of the time-free light of
   field 0 when this light lies within :math:`\rho_{thin}`; otherwise it is
   *wide* and gets five points.
   With ``stencil_center="axis"`` the test is the rms distance from the axis,
   :math:`\sqrt{|M_{xx} + M_{yy}|/|M_0|} \le \rho_{thin}`, and a wide slice is
   centred on the axis. With ``"centroid"`` the test is the largest distance
   of a contributing chord point from the centroid, and a wide slice is
   centred on the mean of its points weighted by the absolute slice weights
   (:func:`centroid_stencil_layout`).
3. **Five points** (:func:`five_point_values`): for every channel and
   frequency the weights of the points :math:`(c_x, c_y)`,
   :math:`(c_x \pm s, c_y)`, :math:`(c_x, c_y \pm s)` from the moments about
   the centre (:func:`translate_moments`).
4. **Positions** (:func:`stencil_points`).

The five weights solve

.. math::
    \sum a = M_0, \quad s(a_{+x} - a_{-x}) = M_x, \quad s^2(a_{+x} + a_{-x}) = M_{xx},
    \quad s(a_{+y} - a_{-y}) = M_y, \quad s^2(a_{+y} + a_{-y}) = M_{yy},

five linear equations in five unknowns with the unique solution

.. math::
    a_{\pm x} = \frac12\Bigl(\frac{M_{xx}}{s^2} \pm \frac{M_x}{s}\Bigr), \qquad
    a_{\pm y} = \frac12\Bigl(\frac{M_{yy}}{s^2} \pm \frac{M_y}{s}\Bigr), \qquad
    a_0 = M_0 - \frac{M_{xx} + M_{yy}}{s^2}.

For a kernel :math:`K(x, y)` smooth across the slice, the Taylor series about
the centre shows the error: the terms of order 0, 1 and the diagonal terms of
order 2 are exact; the mixed term :math:`K_{xy} M_{xy}` is dropped, and the
terms of order 3 differ (the stencil has :math:`\sum a\,x^3 = s^2 M_x`
against the true :math:`M_{xxx}`). The error is therefore of second order
in the transverse size, through :math:`M_{xy}`, and of third order without
it. The five moments are kept for every channel and frequency, not only for
the light (``tests/test_transverse_stencil.py``). The weights of the points
may be negative.

A thin slice has one point at the centroid of the time-free light of field
0, which keeps :math:`M_0, M_x, M_y` of that light exactly. Every other
channel, frequency and field keeps only its own :math:`M_0`: its first
moment about the point is not zero, and the error is of first order in
:math:`\rho_{thin}`.

The arm :math:`s` = 0.2 m and :math:`\rho_{thin}` = 0.03 m of the route are
``ShowerBasis.stencil_m`` and ``ShowerBasis.stencil_threshold_m``
(``experiments/ideas/shower-basis-transverse.toml``).

Documentation: docs/shower-route.md, "Axial-slice basis".
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .axial_source import AxisFrame

__all__ = ["CENTRES", "MOMENTS_COLLAPSE", "MOMENTS_STENCIL", "SliceLink", "StencilLayout",
           "StencilPoints", "TransverseMoments", "axis_stencil_layout", "centroid_stencil_layout",
           "five_point_values", "stencil_layout", "stencil_points", "slice_light_moments",
           "transverse_moment_factors", "translate_moments"]

#: Moments of a slice without the stencil (the light only) and with it
#: (:math:`1, x, y, x^2, y^2`).
MOMENTS_COLLAPSE = 1
MOMENTS_STENCIL = 5

#: Centres of the stencil: the axis, or the light of each slice.
CENTRES = ("axis", "centroid")

#: Offsets of the four arms in units of :math:`s`, in the order of the points.
ARMS = ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0))


# ---------------------------------------------------------------------------
# 1. Moments
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SliceLink:
    r"""The slice of every chord point for one axial shift, and the weight of that link.

    Attributes
    ----------
    slice_index : (N,) int array
        :math:`\lfloor (z - z_0)/h \rfloor + r` for the shift :math:`r`.
    weight : (N,) array
        Lagrange weight :math:`w_r(z)` of the link.
    """
    slice_index: np.ndarray
    weight: np.ndarray


def transverse_moment_factors(offset_m: np.ndarray, frame: AxisFrame, moments: int) -> np.ndarray:
    r"""The weights :math:`1` (``moments=1``) or :math:`1, x, y, x^2, y^2` (``moments=5``) of every point.

    :math:`x = \boldsymbol\rho\cdot\hat e_1`, :math:`y = \boldsymbol\rho\cdot\hat e_2`.

    Parameters
    ----------
    offset_m : (N, 3) array
        :math:`\boldsymbol\rho`, the offset across the axis
        (:attr:`lighthit.axial_source.AxisCoordinates.offset_m`), m.
    frame : lighthit.axial_source.AxisFrame
        The frame with :math:`\hat e_1, \hat e_2`.
    moments : int
        :data:`MOMENTS_COLLAPSE` or :data:`MOMENTS_STENCIL`.

    Returns
    -------
    (N, moments) array

    Example
    -------
    >>> from lighthit.axial_source import AxisFrame
    >>> frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
    ...                   first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    >>> transverse_moment_factors(np.array([[0.5, -2.0, 0.0]]), frame, 5).tolist()
    [[1.0, 0.5, -2.0, 0.25, 4.0]]
    """
    count = len(offset_m)
    if moments == MOMENTS_COLLAPSE:
        return np.ones((count, 1))
    x = offset_m @ frame.first
    y = offset_m @ frame.second
    return np.stack([np.ones(count), x, y, x * x, y * y], axis=1)


def slice_light_moments(links: list[list[SliceLink]], factors: list[np.ndarray], *,
                        slices: np.ndarray, moments: int, absolute: bool = False) -> np.ndarray:
    r"""The moments :math:`M_k` of the light of every slice, summed over the chord nodes and the axial links.

    .. math::
        M_{k,r} = \sum_q \sum_i w_r(z_i(s_q))\, Q_i w_q\, f_k(\mathbf x_i(s_q)),

    or with :math:`|w_r|` in place of :math:`w_r` when ``absolute``. The sum
    runs over the time-free layout, so the spatial points of a charge and of
    a spectrum compiled from the same source are the same.

    Parameters
    ----------
    links : list over nodes of lists of SliceLink
        The axial links of every chord node.
    factors : list over nodes of (N, >= moments) arrays
        :math:`Q_i w_q f_k`; the first ``moments`` columns are used (field 0).
    slices : (S,) int array
        The occupied slice indices, sorted.
    moments : int
        Number of moments :math:`k`.
    absolute : bool
        Use :math:`|w_r|`.

    Returns
    -------
    (S, moments) array

    Example
    -------
    Two points of light 1 at :math:`x = \pm 1`, both entirely in slice 0:

    >>> link = SliceLink(slice_index=np.array([0, 0]), weight=np.array([1.0, 1.0]))
    >>> factors = np.array([[1.0, 1.0], [1.0, -1.0]])
    >>> slice_light_moments([[link]], [factors], slices=np.array([0]), moments=2).tolist()
    [[2.0, 0.0]]
    """
    total = np.zeros((len(slices), moments))
    for node_links, factor in zip(links, factors):
        for link in node_links:
            rows = np.searchsorted(slices, link.slice_index)
            weight = np.abs(link.weight) if absolute else link.weight
            for moment in range(moments):
                total[:, moment] += np.bincount(rows, weights=weight * factor[:, moment],
                                                minlength=len(slices))
    return total


# ---------------------------------------------------------------------------
# 2. Thin or wide
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StencilLayout:
    r"""Which slices get five points, where they are centred, and which moments are summed.

    Attributes
    ----------
    wide : (S,) bool array
        The slices with five points.
    centroid_m : (S, 2) array
        :math:`(c_x, c_y)` of every slice: the single point of a thin slice;
        the centre of a wide one (zero, the axis, for ``"axis"``).
    needed : (S, F * moments) bool array
        The (field, moment) sums that a slice needs: all for a wide slice,
        the light :math:`M_0` of every field for a thin one.
    wide_index : (S,) int array
        Position of a wide slice among the wide slices.
    """
    wide: np.ndarray
    centroid_m: np.ndarray
    needed: np.ndarray
    wide_index: np.ndarray

    def point_ids(self, slice_row: int) -> list[int]:
        r"""The points of a slice: its centre, then :math:`+x, -x, +y, -y` of a wide slice.

        The points are numbered slice centres first (one per slice, in slice
        order), then the four arms, each group in the order of the wide slices.

        Parameters
        ----------
        slice_row : int
            Row of the slice in the sorted slices.

        Returns
        -------
        list of int

        Example
        -------
        >>> layout = StencilLayout(wide=np.array([False, True]), centroid_m=np.zeros((2, 2)),
        ...                        needed=np.ones((2, 5), bool), wide_index=np.array([-1, 0]))
        >>> layout.point_ids(1)
        [1, 2, 3, 4, 5]
        """
        ids = [slice_row]
        if self.wide[slice_row]:
            slices = len(self.wide)
            count_wide = int(self.wide.sum())
            ids += [slices + offset * count_wide + int(self.wide_index[slice_row])
                    for offset in range(len(ARMS))]
        return ids


def axis_stencil_layout(light_moments: np.ndarray, *, threshold_m: float, fields: int) -> StencilLayout:
    r"""Thin and wide slices by the rms distance from the axis; wide stencils on the axis (``stencil_center="axis"``).

    .. math::
        \rho_{rms} = \sqrt{|M_{xx} + M_{yy}| / |M_0|}, \qquad
        \text{wide} \iff \rho_{rms} > \rho_{thin},

    and a thin slice keeps one point at :math:`(M_x/M_0, M_y/M_0)`. A slice
    of zero light divides by 1.

    Parameters
    ----------
    light_moments : (S, 5) array
        :math:`M_k` of :func:`slice_light_moments`.
    threshold_m : float
        :math:`\rho_{thin}`, m.
    fields : int
        Number of fields :math:`F`.

    Returns
    -------
    StencilLayout

    Example
    -------
    Light 2 at :math:`x = \pm 0.1` m: :math:`\rho_{rms}` = 0.1 m:

    >>> moments = np.array([[2.0, 0.0, 0.0, 0.02, 0.0]])
    >>> axis_stencil_layout(moments, threshold_m=0.03, fields=1).wide.tolist()
    [True]
    """
    mass = light_moments[:, 0]
    safe = np.where(np.abs(mass) > 0, mass, 1.0)
    spread = np.sqrt(np.abs(light_moments[:, 3] + light_moments[:, 4]) / np.abs(safe))
    wide = spread > threshold_m
    centroid = np.stack([np.where(wide, 0.0, light_moments[:, 1] / safe),
                         np.where(wide, 0.0, light_moments[:, 2] / safe)], axis=1)
    return StencilLayout(wide=wide, centroid_m=centroid,
                         needed=needed_moments(wide, fields=fields, moments=MOMENTS_STENCIL),
                         wide_index=np.cumsum(wide) - 1)


def centroid_stencil_layout(light_moments: np.ndarray, *, links: list[list[SliceLink]],
                            factors: list[np.ndarray], offsets_m: list[np.ndarray],
                            frame: AxisFrame, slices: np.ndarray, emitting: np.ndarray,
                            threshold_m: float, fields: int) -> StencilLayout:
    r"""Thin and wide slices by the support of their light; every stencil on the light of its slice (``stencil_center="centroid"``).

    1. Centre :math:`c = (M_x/M_0, M_y/M_0)`. A slice whose signed light
       cancels exactly (:math:`M_0 = 0`, possible with the negative cubic
       weights) takes the centre of :math:`|w_r|` instead,
       :math:`\bar c = (\bar M_x/\bar M_0, \bar M_y/\bar M_0)` with
       :math:`\bar M_k` the moments of :func:`slice_light_moments` with
       ``absolute=True``.
    2. Support: the largest :math:`|\boldsymbol\rho - c|` over the chord points
       that emit in any field and have a nonzero weight in the slice. A slice
       is wide when it exceeds :math:`\rho_{thin}`. Cancellations of signed
       weights cannot hide a wide support from this test.
    3. A wide slice is centred on :math:`\bar c`: a convex combination of its
       points, so it stays inside the light even when the signed
       :math:`M_0` nearly cancels and :math:`M_x/M_0` runs far out. The
       stencil keeps the moments about any centre (:func:`translate_moments`).

    Parameters
    ----------
    light_moments : (S, 5) array
        :math:`M_k`.
    links, factors
        As in :func:`slice_light_moments`.
    offsets_m : list over nodes of (N, 3) arrays
        :math:`\boldsymbol\rho` of the chord points, m.
    frame : lighthit.axial_source.AxisFrame
        The frame.
    slices : (S,) int array
        The occupied slices.
    emitting : (N,) bool array
        Elements that emit in some field (or carry reference light).
    threshold_m : float
        :math:`\rho_{thin}`, m.
    fields : int
        :math:`F`.

    Returns
    -------
    StencilLayout

    Example
    -------
    Two points at :math:`x = 0` and :math:`x = 1` m in one slice: the support
    from the centroid 0.5 m is 0.5 m, wide; the centre is the mean, 0.5 m:

    >>> from lighthit.axial_source import AxisFrame
    >>> frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
    ...                   first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    >>> offsets = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    >>> factors = transverse_moment_factors(offsets, frame, 5)
    >>> link = SliceLink(slice_index=np.array([0, 0]), weight=np.array([1.0, 1.0]))
    >>> moments = slice_light_moments([[link]], [factors], slices=np.array([0]), moments=5)
    >>> layout = centroid_stencil_layout(moments, links=[[link]], factors=[factors],
    ...     offsets_m=[offsets], frame=frame, slices=np.array([0]),
    ...     emitting=np.array([True, True]), threshold_m=0.03, fields=1)
    >>> layout.wide.tolist(), layout.centroid_m.tolist()
    ([True], [[0.5, 0.0]])
    """
    mass = light_moments[:, 0]
    safe = np.where(np.abs(mass) > 0, mass, 1.0)
    centroid = light_moments[:, 1:3] / safe[:, None]
    absolute = None

    def absolute_centre() -> np.ndarray:
        """Centre of the light with |w_r|, computed once."""
        nonlocal absolute
        if absolute is None:
            absolute = slice_light_moments(links, factors, slices=slices, moments=3, absolute=True)
        denominator = np.where(absolute[:, 0] > 0, absolute[:, 0], 1.)
        return absolute[:, 1:3] / denominator[:, None]

    # 1. the centre of the signed light, or of |w_r| where it cancels exactly
    cancelled = mass == 0
    if np.any(cancelled):
        centroid[cancelled] = absolute_centre()[cancelled]

    # 2. the support: largest distance of a contributing point from the centre
    support_radius2 = np.zeros(len(slices))
    for node_links, offset in zip(links, offsets_m):
        x, y = offset @ frame.first, offset @ frame.second
        for link in node_links:
            rows = np.searchsorted(slices, link.slice_index)
            contributes = (link.weight != 0.) & emitting
            chosen = rows[contributes]
            radius2 = ((x[contributes] - centroid[chosen, 0]) ** 2
                       + (y[contributes] - centroid[chosen, 1]) ** 2)
            np.maximum.at(support_radius2, chosen, radius2)
    wide = support_radius2 > threshold_m ** 2

    # 3. a wide slice on the centre of |w_r|
    if np.any(wide):
        centroid[wide] = absolute_centre()[wide]
    return StencilLayout(wide=wide, centroid_m=centroid,
                         needed=needed_moments(wide, fields=fields, moments=MOMENTS_STENCIL),
                         wide_index=np.cumsum(wide) - 1)


def needed_moments(wide: np.ndarray, *, fields: int, moments: int) -> np.ndarray:
    r"""The (field, moment) sums of every slice: all for a wide slice, :math:`M_0` of every field for a thin one.

    Parameters
    ----------
    wide : (S,) bool array
        The wide slices.
    fields, moments : int
        :math:`F` and the number of moments.

    Returns
    -------
    (S, F * moments) bool array
        Field-major: column :math:`f \cdot` ``moments`` :math:`+ k`.

    Example
    -------
    >>> needed_moments(np.array([False, True]), fields=1, moments=5).astype(int).tolist()
    [[1, 0, 0, 0, 0], [1, 1, 1, 1, 1]]
    """
    needed = np.zeros((len(wide), fields, moments), bool)
    needed[:, :, 0] = True
    needed[wide] = True
    return needed.reshape(len(wide), -1)


def stencil_layout(light_moments: np.ndarray, *, transverse: str, stencil_center: str,
                   links: list[list[SliceLink]], factors: list[np.ndarray],
                   offsets_m: list[np.ndarray], frame: AxisFrame, slices: np.ndarray,
                   emitting: np.ndarray, threshold_m: float, fields: int) -> StencilLayout:
    r"""The layout of step 2 for ``transverse`` and ``stencil_center``.

    ``transverse="collapse"`` puts every slice on the axis with its light
    only: no wide slice, :math:`M_0` of every field.

    Parameters
    ----------
    light_moments : (S, moments) array
        :math:`M_k`.
    transverse : str
        ``"stencil"`` or ``"collapse"``.
    stencil_center : str
        One of :data:`CENTRES`.
    links, factors, offsets_m, frame, slices, emitting, threshold_m, fields
        As in :func:`centroid_stencil_layout`.

    Returns
    -------
    StencilLayout

    Example
    -------
    >>> layout = stencil_layout(np.ones((2, 1)), transverse="collapse", stencil_center="axis",
    ...     links=[], factors=[], offsets_m=[], frame=None, slices=np.arange(2),
    ...     emitting=np.ones(0, bool), threshold_m=0.0, fields=2)
    >>> layout.wide.tolist(), layout.needed.shape
    ([False, False], (2, 2))
    """
    if transverse == "collapse":
        wide = np.zeros(len(slices), bool)
        return StencilLayout(wide=wide, centroid_m=np.zeros((len(slices), 2)),
                             needed=np.ones((len(slices), fields), bool),
                             wide_index=np.cumsum(wide) - 1)
    if stencil_center == "axis":
        return axis_stencil_layout(light_moments, threshold_m=threshold_m, fields=fields)
    return centroid_stencil_layout(light_moments, links=links, factors=factors,
                                   offsets_m=offsets_m, frame=frame, slices=slices,
                                   emitting=emitting, threshold_m=threshold_m, fields=fields)


# ---------------------------------------------------------------------------
# 3. Five points
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TransverseMoments:
    r"""The moments :math:`M_0, M_x, M_y, M_{xx}, M_{yy}` of one slice, per channel and frequency.

    Attributes
    ----------
    m0, mx, my, mxx, myy : arrays of one shape
        :math:`M_0`, :math:`M_x`, :math:`M_y` (m), :math:`M_{xx}`, :math:`M_{yy}` (m\ :sup:`2`),
        times the unit of the light.
    """
    m0: np.ndarray
    mx: np.ndarray
    my: np.ndarray
    mxx: np.ndarray
    myy: np.ndarray


def translate_moments(moments: TransverseMoments, centre_m: np.ndarray) -> TransverseMoments:
    r"""The moments about the centre :math:`(c_x, c_y)` instead of the axis.

    .. math::
        M'_{xx} = M_{xx} - 2c_x M_x + c_x^2 M_0, \qquad M'_x = M_x - c_x M_0,

    and the same in :math:`y`; :math:`M_0` is unchanged.

    Parameters
    ----------
    moments : TransverseMoments
        About the axis.
    centre_m : (2,) array
        :math:`(c_x, c_y)`, m.

    Returns
    -------
    TransverseMoments

    Example
    -------
    One unit of light at :math:`x = 0.3` m, moved to the centre 0.3 m:

    >>> one = np.array(1.0)
    >>> moved = translate_moments(TransverseMoments(m0=one, mx=0.3 * one, my=0 * one,
    ...                                             mxx=0.09 * one, myy=0 * one),
    ...                           np.array([0.3, 0.0]))
    >>> round(float(moved.mx), 12), round(float(moved.mxx), 12)
    (0.0, 0.0)
    """
    centre_x, centre_y = centre_m
    return TransverseMoments(m0=moments.m0,
                             mx=moments.mx - centre_x * moments.m0,
                             my=moments.my - centre_y * moments.m0,
                             mxx=moments.mxx - 2 * centre_x * moments.mx
                             + centre_x * centre_x * moments.m0,
                             myy=moments.myy - 2 * centre_y * moments.my
                             + centre_y * centre_y * moments.m0)


def five_point_values(moments: TransverseMoments, stencil_m: float) -> list[np.ndarray]:
    r"""The weights of the centre and of the arms :math:`+x, -x, +y, -y` (derivation in the module docstring).

    .. math::
        a_0 = M_0 - \frac{M_{xx} + M_{yy}}{s^2}, \qquad
        a_{\pm x} = \frac12\Bigl(\frac{M_{xx}}{s^2} \pm \frac{M_x}{s}\Bigr), \qquad
        a_{\pm y} = \frac12\Bigl(\frac{M_{yy}}{s^2} \pm \frac{M_y}{s}\Bigr).

    Parameters
    ----------
    moments : TransverseMoments
        About the centre of the stencil.
    stencil_m : float
        :math:`s`, m.

    Returns
    -------
    list of 5 arrays
        :math:`a_0, a_{+x}, a_{-x}, a_{+y}, a_{-y}`, in the order of
        :meth:`StencilLayout.point_ids`.

    Example
    -------
    Light 1 at :math:`x = 0.1` m and :math:`s = 0.2` m: :math:`a_0 = 0.75`,
    :math:`a_{+x} = 0.375`, :math:`a_{-x} = -0.125`; the moments
    :math:`\sum a = 1`, :math:`\sum a\,x = 0.1`, :math:`\sum a\,x^2 = 0.01` are kept:

    >>> one = np.array(1.0)
    >>> values = five_point_values(TransverseMoments(m0=one, mx=0.1 * one, my=0 * one,
    ...                                              mxx=0.01 * one, myy=0 * one), 0.2)
    >>> [round(float(v), 12) for v in values]
    [0.75, 0.375, -0.125, 0.0, 0.0]
    """
    s = stencil_m
    return [moments.m0 - (moments.mxx + moments.myy) / s ** 2,
            0.5 * (moments.mxx / s ** 2 + moments.mx / s),
            0.5 * (moments.mxx / s ** 2 - moments.mx / s),
            0.5 * (moments.myy / s ** 2 + moments.my / s),
            0.5 * (moments.myy / s ** 2 - moments.my / s)]


# ---------------------------------------------------------------------------
# 4. Positions
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StencilPoints:
    r"""The points of the basis in the axis frame, in the order of :meth:`StencilLayout.point_ids`.

    Attributes
    ----------
    z_m : (P,) array
        :math:`z` of the slice of every point, m.
    transverse_m : (P, 2) array
        :math:`(x, y)`, m.
    """
    z_m: np.ndarray
    transverse_m: np.ndarray


def stencil_points(z_centres_m: np.ndarray, layout: StencilLayout, *, stencil_m: float,
                   stencil_center: str, transverse: str) -> StencilPoints:
    r"""Positions of the slice centres and of the arms :math:`c \pm s\hat e_1`, :math:`c \pm s\hat e_2` of the wide slices.

    The arms of a wide slice are about its centre :math:`c` for
    ``"centroid"`` and about the axis for ``"axis"``; with
    ``transverse="collapse"`` every point is on the axis.

    Parameters
    ----------
    z_centres_m : (S,) array
        :math:`z_0 + r h` of the slices, m.
    layout : StencilLayout
        Step 2.
    stencil_m : float
        :math:`s`, m.
    stencil_center : str
        One of :data:`CENTRES`.
    transverse : str
        ``"stencil"`` or ``"collapse"``.

    Returns
    -------
    StencilPoints

    Example
    -------
    >>> layout = StencilLayout(wide=np.array([True]), centroid_m=np.array([[0.1, 0.0]]),
    ...                        needed=np.ones((1, 5), bool), wide_index=np.array([0]))
    >>> stencil_points(np.array([2.0]), layout, stencil_m=0.2, stencil_center="centroid",
    ...                transverse="stencil").transverse_m.round(12).tolist()
    [[0.1, 0.0], [0.3, 0.0], [-0.1, 0.0], [0.1, 0.2], [0.1, -0.2]]
    """
    if transverse == "collapse":
        return StencilPoints(z_m=z_centres_m, transverse_m=np.zeros((len(z_centres_m), 2)))
    wide = layout.wide
    count_wide = int(wide.sum())
    offsets = [(stencil_m * along, stencil_m * across) for along, across in ARMS]
    z = np.concatenate([z_centres_m] + [z_centres_m[wide]] * len(ARMS))
    if stencil_center == "centroid":
        transverse_m = np.concatenate([layout.centroid_m]
                                      + [layout.centroid_m[wide] + offset for offset in offsets])
    else:
        transverse_m = np.concatenate([layout.centroid_m]
                                      + [np.tile(offset, (count_wide, 1)) for offset in offsets])
    return StencilPoints(z_m=z, transverse_m=transverse_m)
