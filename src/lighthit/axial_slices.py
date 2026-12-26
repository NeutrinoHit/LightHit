r"""The axial-slice shower basis: the source of a shower as harmonic channels on slices of its axis and a five-point transverse stencil.

Why
---
Order :math:`\ge 2` of a shower is computed with the directional kernel
(:mod:`lighthit.directional`), applied once per source point and OM
(:mod:`lighthit.basis_response`). A 100 GeV electron has about
:math:`2\cdot 10^5` radiating Geant4 steps
(:mod:`lighthit.axial_source`, "Why"); its light lies along its axis, 1.18-1.42 m
rms against 0.06-0.07 m across it. The cloud-in-cell lattice of
:class:`lighthit.axial_source.AxialSource` needs 0.12 m cells in three
dimensions; the basis here puts the light on slices of the axis 0.25 m apart
and on five points per slice. Against the 0.12 m lattice the basis reached
order :math:`\ge 2` L1 0.81 % and total L1 0.18 % on a 100 GeV electron, and
for a shower placed at a new position and direction in the detector it took
46.6 s against 336.0 s (``experiments/ideas/shower-basis-study.toml``,
case ``pose``).

The source is

.. math::
    S(\mathbf x, \hat u, \omega) = \sum_p \sum_{\ell m} A_{p,\ell m}(\omega)\,
    \delta(\mathbf x - \mathbf x_p)\, Y_{\ell m}(\hat u),

on the points :math:`\mathbf x_p`: one per slice, four more on the wide
slices; :math:`Y_{\ell m}` are the real harmonics in the axis frame,
:math:`\ell \le L`, :math:`|m| \le M`. The response of OM :math:`d` is
:math:`N_d(\omega) = \sum_{p,\ell m} A_{p,\ell m}(\omega) K_{d,p,\ell m}(\omega)`
(:mod:`lighthit.basis_response`).

Notation
--------
=====================================  =======================================================================  ================================================
symbol                                 name in the code                                                         meaning, unit
=====================================  =======================================================================  ================================================
:math:`\bar{\mathbf x}, \hat a`        ``frame``                                                                photon-weighted centre and principal axis
                                                                                                                (:class:`lighthit.axial_source.AxisFrame`)
:math:`\hat e_1, \hat e_2`             ``frame.first, .second``                                                 transverse unit vectors
:math:`Q^{(f)}_i`                      ``photons``                                                              light of element :math:`i` in field :math:`f`
:math:`\mu_i,\ \hat u'_i`              ``cone_cosine``, vectors                                                 Cherenkov cosine; direction in the axis frame
:math:`s_q, w_q`                       ``chord.fraction, .weight`` Gauss-Legendre chord rule on :math:`[0, 1]`
:math:`z, x, y`                        ``z_m``, ``x``, ``y``                                                    coordinates of a chord point in the frame, m
:math:`h`                              ``cell_m``                                                               slice spacing, m
:math:`z_0`                            ``z_origin_m``                                                           :math:`z` of slice 0, m
:math:`z_r = z_0 + r h`                ``z_centres_m``                                                          slice :math:`r`, m
:math:`w_r(z)`                         ``axial_weights``                                                        axial Lagrange weight of slice :math:`r`
:math:`\Delta t`                       ``time_step_ns``                                                         tick of the time lattice, ns
:math:`t_{ref}`                        ``reference_ns``                                                         time of tick 0, ns
:math:`u_k(t)`                         ``tick_weights``                                                         time weight of tick :math:`k`
:math:`\kappa`                         ``axial_clock_ns_per_m``                                                 slope of the travelling clock, ns/m
:math:`a`                              ``stencil_m``                                                            arm of the stencil, m
:math:`\rho_{thin}`                    ``stencil_threshold_m``                                                  a slice within it keeps one point, m
:math:`A_{p,\ell m}(\omega)`           ``channels``                                                             channel of point :math:`p`
=====================================  =======================================================================  ================================================

Method
------
The coefficients are moments of the chord points,

.. math::
    A_{r,\ell m}^{(f,j)}(\omega) = \sum_i Q^{(f)}_i \sum_q w_q\, P_\ell(\mu_i)\, Y_{\ell m}(\hat u'_i)\,
        w_r(z_i(s_q))\, f_j(\mathbf x_i(s_q))\, e^{i\omega (t_i(s_q) - t_{ref})},

with :math:`f_j = 1, x, y, x^2, y^2`, for every field :math:`f`; then the
stencil turns the five moments :math:`j` of a slice into the channels of its
five points.

1. **Frame** (:class:`lighthit.axial_source.AxisFrame`): centre and principal
   axis of the light, or of ``geometry_reference``
   (:func:`align_to_geometry_reference`).
2. **Chord points** (:func:`lighthit.axial_source.chord_quadrature`,
   :meth:`lighthit.axial_source.AxisFrame.coordinates`): each chord is
   integrated by :math:`q` Gauss-Legendre points, exact for polynomials of
   degree :math:`2q - 1` along the chord.
3. **Slices and time lattice** (:func:`axial_origin`, :func:`time_lattice`):
   the origin :math:`z_0` and the ticks :math:`t_{ref} + k\Delta t`.
4. **Links** (:func:`lagrange_weights`, :func:`slice_tick_links`,
   :func:`time_rows`): every chord point goes to 2 (linear) or 4 (cubic)
   slices with the weights :math:`w_r(z)` and to 1, 2 or 4 ticks with
   :math:`u_k(t)`; the occupied (slice, tick) pairs are the rows.
5. **Stencil layout** (:mod:`lighthit.transverse_stencil`): the moments of
   the light of every slice; thin slices keep one point at their centroid,
   wide ones get five.
6. **Point selection** (:func:`select_rows`): with ``point_selection``, only
   the rows of the slices with a selected point are summed.
7. **Channels** (:mod:`lighthit.slice_channels`): the sum over the chord
   points into every row, for every field, transverse moment and channel.
8. **Points** (:func:`point_channels`): per slice the Fourier sum over its
   ticks, then the five stencil values from the five moments.
9. **Travelling clock** (:func:`travelling_carrier`), with
   :math:`\kappa \ne 0` only.

Approximations, each with its error order and where it is measured:

* **Axial weights.** A point at :math:`z = z_0 + (b + \xi) h`,
  :math:`0 \le \xi < 1`, goes to the slices :math:`b + r` with the Lagrange
  weights of the nodes :math:`r \in \{0, 1\}` (linear) or
  :math:`\{-1, 0, 1, 2\}` (cubic),

  .. math::
      w_r(\xi) = \prod_{r' \ne r} \frac{\xi - r'}{r - r'} .

  The response :math:`\sum_r w_r K(z_{b+r})` is then the Lagrange interpolant
  of the kernel at :math:`z`: exact for :math:`K` a polynomial of degree 1
  (linear) or 3 (cubic) in :math:`z`; the error is
  :math:`|K''|\,h^2/8` at most (linear, :math:`O(h^2)`) and
  :math:`\tfrac{3}{128} |K''''|\, h^4` at most (cubic, :math:`O(h^4)`, from
  :math:`\max_{0\le\xi\le1}|(\xi+1)\xi(\xi-1)(\xi-2)|/4! = (9/16)/24`).
  The cubic weights can be negative and are kept. Measured on the route:
  linear weights raised order :math:`\ge 2` L1 from 0.309 % to 0.356 %
  (electron) and from 0.044 % to 0.636 % (pion)
  (``experiments/ideas/shower-basis-axial-order.toml``); 0.5 m slices gave
  0.584 % and 0.605 % against the 0.25 m default
  (``experiments/ideas/shower-basis-cell.toml``).
* **Transverse stencil.** Exact in the zeroth, first and diagonal second
  moments of every channel and frequency; the mixed second moment
  :math:`M_{xy}` is dropped, so the error is of second order in the
  transverse size (:mod:`lighthit.transverse_stencil`).
* **Centroid fallback.** A thin slice (light within :math:`\rho_{thin}`,
  ``stencil_threshold_m``) keeps one point at the centroid of the time-free
  light of field 0. That point has the zeroth and first moments of this
  light exactly; every other channel, frequency and field keeps only its
  :math:`M_0`, with an error of first order in :math:`\rho_{thin}`.
* **Time lattice.** :math:`e^{i\omega t}` is the Lagrange interpolant of the
  ticks: nearest tick (``time_deposit="nearest"``, mean of the phase error
  over a tick :math:`(\omega\Delta t)^2/24`, from
  :math:`\langle e^{i\omega\delta}\rangle = \mathrm{sinc}(\omega\Delta t/2)`),
  two ticks (``"linear"``, error at most :math:`(\omega\Delta t)^2/8`) or four
  (``"cubic"``, at most :math:`3(\omega\Delta t)^4/128`). At the route's
  :math:`\Delta t` = 0.02 ns and :math:`\omega \le 1.2` rad/ns the linear
  bound is :math:`7\cdot 10^{-5}`; 0.01 ns gave the same order
  :math:`\ge 2` as 0.02 ns (``experiments/ideas/shower-basis-time-step.toml``),
  and the three deposits gave order :math:`\ge 2` L1 0.3088-0.3091 % on the
  electron and 0.0435-0.0477 % on the pion
  (``experiments/ideas/shower-basis-time-deposit.toml``). At
  :math:`\omega = 0` the time drops out and there is one tick.
* **Travelling clock.** With :math:`\kappa \ne 0` the lattice holds
  :math:`t - \kappa (z - z_0)` and every point gets back
  :math:`e^{i\omega\kappa(z_p - z_0)}`; for a source moving along the axis at
  :math:`1/\kappa` this interpolates a slowly varying amplitude in place of a
  fast phase. The emission times themselves are unchanged.
* **Chord rule**, :math:`q` points, and the cut at :math:`L, M`: as in
  :mod:`lighthit.axial_source`.

The kernel contraction is :mod:`lighthit.basis_response`; the analytic tests
are in ``tests/test_axial_slices.py``, ``tests/test_transverse_stencil.py``.

Documentation: docs/shower-route.md, "Axial-slice basis".
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from .axial_fast import harmonic_layout
from .axial_source import AxialSource, AxisFrame, chord_quadrature
from .slice_channels import NodeLinks, accumulate_channels, fourier_sum
from .transverse_stencil import (CENTRES, MOMENTS_COLLAPSE, MOMENTS_STENCIL, SliceLink,
                                 StencilLayout, TransverseMoments, five_point_values,
                                 slice_light_moments, stencil_layout, stencil_points,
                                 translate_moments, transverse_moment_factors)

if TYPE_CHECKING:
    from .axial_fast import HarmonicLayout
    from .axial_source import AxisCoordinates
    from .g4_source import LightElements
    from .slice_channels import ChannelDeposit

__all__ = ["AlignedFields", "ChordLinks", "LagrangeWeights", "RowSelection", "TimeLattice",
           "TimeRows", "align_to_geometry_reference", "axial_origin", "chord_order",
           "chord_point_factors", "compile_axial_slices", "lagrange_weights", "point_channels",
           "select_rows", "slice_tick_links", "time_lattice", "time_rows", "travelling_carrier"]

#: Kinds of time deposit and the ticks each uses.
TIME_TICKS = {"nearest": 1, "linear": 2, "cubic": 4}

#: Axial orders (linear, cubic) and the slices each uses.
AXIAL_SLICES = {1: 2, 3: 4}

#: Kinds of transverse representation.
TRANSVERSE = ("collapse", "stencil")

#: A chord is integrated by its midpoint (``element_order="auto"``) when it
#: is at most this fraction of the slice spacing :math:`h`. The error of the
#: midpoint rule is :math:`\ell^2 K''/24` for a chord of length :math:`\ell`;
#: that of the linear axial weights is :math:`h^2 K''/8`, so at
#: :math:`\ell = 0.1 h` the midpoint error is 1/300 of it. Against the cubic
#: weights (:math:`3 h^4 K^{(4)}/128`) the comparison depends on the scale
#: :math:`\lambda` of the kernel: the midpoint error is the smaller while
#: :math:`\lambda` is below about :math:`7.5 h`. Values of 0.02 to 0.2
#: move the bins of a :math:`\pi^+` of 300 GeV by less than 4e-9 of their Poisson
#: error (docs/shower-route.md, "What the settings are worth").
MIDPOINT_CHORD_FRACTION = 0.1

#: Chord nodes of ``element_order="auto"`` for longer chords: the two-point
#: Gauss rule, exact for cubics along the chord, as the cubic axial weights.
LONG_CHORD_ORDER = 2

#: Largest dense key space (slices times ticks) of :func:`time_rows`: above
#: it, or above 8 keys per link, the keys are sorted instead
#: (:func:`numpy.unique`). The dense path holds a boolean occupancy array and
#: an int64 prefix sum, :math:`2^{28} \times (1 + 8)` bytes = 2.4 GB at the
#: largest key space. Both only set memory and time, and the
#: route on a :math:`\pi^+` of 300 GeV takes the same time with 2 and 32 keys per link.
DENSE_KEYS = 1 << 28
DENSE_KEYS_PER_LINK = 8

#: Largest difference of a direction component from that of the geometry
#: reference, in :func:`align_to_geometry_reference`. A unit direction
#: normalised a second time (``SpectralLightElements.subset``) moves each
#: component by a few units of round-off (:math:`2.2\times10^{-16}`);
#: :math:`10^{-14}` is about 45 of them, far below any change of a chord.
DIRECTION_ROUNDOFF = 1e-14


# ---------------------------------------------------------------------------
# Settings, and 1. the geometry reference
# ---------------------------------------------------------------------------

def _check_settings(*, cell_m: float, time_step_ns: float, stencil_m: float,
                    stencil_threshold_m: float, axial_order: int, time_deposit: str,
                    transverse: str, stencil_center: str, channel_dtype: np.dtype,
                    axial_clock_ns_per_m: float, geometry_reference_used: bool) -> None:
    """Refuse settings of :func:`compile_axial_slices` outside their ranges."""
    for name, value in (("cell_m", cell_m), ("time_step_ns", time_step_ns),
                        ("stencil_m", stencil_m)):
        if not value > 0:
            raise ValueError(f"{name} must be positive, got {value}")
    if not stencil_threshold_m >= 0:
        raise ValueError(f"stencil_threshold_m must be >= 0, got {stencil_threshold_m}")
    if axial_order not in AXIAL_SLICES:
        raise ValueError("axial_order must be 1 or 3")
    if time_deposit not in TIME_TICKS:
        raise ValueError("time_deposit must be 'linear', 'nearest' or 'cubic'")
    if transverse not in TRANSVERSE:
        raise ValueError("transverse must be 'collapse' or 'stencil'")
    if stencil_center not in CENTRES:
        raise ValueError("stencil_center must be 'axis' or 'centroid'")
    if channel_dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
        raise ValueError("channel_dtype must be complex64 or complex128")
    if not np.isfinite(axial_clock_ns_per_m):
        raise ValueError("axial_clock_ns_per_m must be finite")
    if geometry_reference_used and (stencil_center != "centroid" or transverse != "stencil"):
        raise ValueError("geometry_reference requires stencil_center='centroid' "
                         "and transverse='stencil'")


#: The chords, times and identifiers a field must share with the geometry reference.
GEOMETRY_NAMES = ("start_m", "direction", "length_m", "start_ns", "end_ns", "uid")


def _has_unique_integer_rows(row_index: np.ndarray, count: int) -> bool:
    """Whether ``row_index`` is ``count`` distinct integers."""
    rows = np.asarray(row_index)
    return (rows.shape == (count,) and np.issubdtype(rows.dtype, np.integer)
            and len(np.unique(rows)) == count)


def _checked_reference_photons(reference: LightElements) -> np.ndarray:
    """The photons of the geometry reference, after checking its rows and weights."""
    count = len(reference)
    if not _has_unique_integer_rows(reference.row_index, count):
        raise ValueError("geometry_reference must have unique integer row_index values")
    geometry_photons = np.asarray(reference.photons, float)
    if (geometry_photons.shape != (count,) or not np.isfinite(geometry_photons).all()
            or np.any(geometry_photons < 0.) or not np.any(geometry_photons > 0.)):
        raise ValueError("geometry_reference photon weights must be finite, nonnegative and nonzero")
    return geometry_photons


def _reference_indices(field: LightElements, *, sorted_rows: np.ndarray,
                       order: np.ndarray) -> np.ndarray:
    """The position in the reference of every element of ``field``, found by its ``row_index``."""
    rows = np.asarray(field.row_index)
    if not _has_unique_integer_rows(rows, len(field)):
        raise ValueError("source fields must have unique integer row_index values")
    positions = np.searchsorted(sorted_rows, rows)
    if np.any(positions >= len(sorted_rows)) or not np.array_equal(sorted_rows[positions], rows):
        raise ValueError("source field rows are absent from geometry_reference")
    return order[positions]


def _check_geometry_matches(field: LightElements, reference: LightElements,
                            indices: np.ndarray) -> None:
    """Refuse a field whose chords or clocks differ from those of the reference rows.

    A direction may carry the round-off of a second normalisation by
    ``SpectralLightElements.subset``; every other attribute must be equal.
    """
    for name in GEOMETRY_NAMES:
        actual = np.asarray(getattr(field, name))
        expected = np.asarray(getattr(reference, name))[indices]
        matches = (np.allclose(actual, expected, rtol=0., atol=DIRECTION_ROUNDOFF)
                   if name == "direction" else np.array_equal(actual, expected))
        if not matches:
            raise ValueError(f"source field {name} differs from geometry_reference")


@dataclass(frozen=True)
class AlignedFields:
    r"""Fields on the rows of a geometry reference (step 1).

    Attributes
    ----------
    fields : list of LightElements
        Every field with the chords, times and rows of the reference; rows
        absent from a field have zero photons and the cone cosine 1.
    geometry_photons : (N,) array
        The photons of the reference, the weights of the frame and of the
        stencil layout.
    """
    fields: list
    geometry_photons: np.ndarray


def align_to_geometry_reference(fields: list[LightElements],
                                reference: LightElements) -> AlignedFields:
    r"""Put every field on the rows of ``reference``, so that all wavelength bands share one frame and one set of points.

    The bands of a spectral source drop their elements below threshold at
    their own phase index, so their elements differ. With a common reference
    (the field :math:`c_0` at the largest phase index) every band has the same
    frame, emission clock and points, bit for bit. The fields are matched to
    the reference by their unique ``row_index``; every chord, time and uid
    must equal the reference's (a direction may differ by the round-off of a
    second normalisation, :data:`DIRECTION_ROUNDOFF`). Rows a field lacks get zero photons and a
    finite cone. The reference photons enter only the geometry, never the
    channels.

    Parameters
    ----------
    fields : list of lighthit.g4_source.LightElements
        The fields of one band.
    reference : lighthit.g4_source.LightElements
        The reference: unique integer rows, finite nonnegative photons with
        some positive.

    Returns
    -------
    AlignedFields

    Raises
    ------
    ValueError
        Rows not unique or absent from the reference, a changed chord or
        clock, or an emitting row without reference light.

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> reference = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.5).field(0)
    >>> part = replace(reference, photons=reference.photons[:2], start_m=reference.start_m[:2],
    ...     direction=reference.direction[:2], length_m=reference.length_m[:2],
    ...     cone_cosine=reference.cone_cosine[:2], start_ns=reference.start_ns[:2],
    ...     end_ns=reference.end_ns[:2], row_index=reference.row_index[:2],
    ...     uid=reference.uid[:2])
    >>> aligned = align_to_geometry_reference([part], reference)
    >>> (aligned.fields[0].photons > 0).tolist()
    [True, True, False, False]
    """
    geometry_photons = _checked_reference_photons(reference)
    count = len(reference)
    order = np.argsort(reference.row_index)
    sorted_rows = np.asarray(reference.row_index)[order]
    aligned = []
    for field in fields:
        indices = _reference_indices(field, sorted_rows=sorted_rows, order=order)
        _check_geometry_matches(field, reference, indices)

        # the light on the reference rows, zero elsewhere
        photons = np.zeros(count)
        cone_cosine = np.ones(count)
        photons[indices] = field.photons
        cone_cosine[indices] = field.cone_cosine
        if np.any((photons != 0.) & (geometry_photons == 0.)):
            raise ValueError("geometry_reference must cover every emitting source row")
        aligned.append(replace(field, **{name: getattr(reference, name) for name in GEOMETRY_NAMES},
                               row_index=reference.row_index, photons=photons,
                               cone_cosine=cone_cosine))
    return AlignedFields(fields=aligned, geometry_photons=geometry_photons)


# ---------------------------------------------------------------------------
# 3. Slices and the time lattice
# ---------------------------------------------------------------------------

def axial_origin(frame: AxisFrame, elements: LightElements, *, cell_m: float,
                 axial_order: int) -> float:
    r""":math:`z_0`: one slice (linear) or two (cubic) below the lowest chord midpoint.

    .. math::
        z_0 = \min_i z_i(1/2) - n_{margin}\, h, \qquad
        n_{margin} = 1\ \text{(linear)},\ 2\ \text{(cubic)},

    so that the slices of the chord midpoints and the neighbour :math:`b - 1`
    of the cubic weights have nonnegative indices. A chord node lies off its
    midpoint by :math:`|s_q - 1/2|\,\ell`, :math:`1/(2\sqrt3)\,\ell =
    0.289\,\ell` for the two-point Gauss rule, so a chord longer than
    :math:`h / 0.289 = 3.46\,h` along the axis may reach a negative slice.
    Nothing breaks then: :func:`time_rows` takes the sorted path for negative
    keys (floor division and modulo give the slice and the tick), and the
    slices are found by :func:`numpy.searchsorted`, so a negative index is a
    slice below :math:`z_0` like any other
    (``tests/test_axial_slices.py::test_a_long_chord_reaches_a_negative_slice``).

    Parameters
    ----------
    frame : lighthit.axial_source.AxisFrame
        The frame.
    elements : lighthit.g4_source.LightElements
        The elements.
    cell_m : float
        :math:`h`, m.
    axial_order : int
        1 or 3.

    Returns
    -------
    float
        :math:`z_0`, m.

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> elements = CherenkovTrack([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 4.0).to_elements(
    ...     step_m=1.0).field(0)
    >>> axial_origin(AxisFrame.of(elements), elements, cell_m=0.25, axial_order=3)
    -2.0
    """
    margin_slices = 1 if axial_order == 1 else 2
    return float(frame.coordinates(elements).z_m.min()) - margin_slices * cell_m


@dataclass(frozen=True)
class TimeLattice:
    r"""The emission-time lattice :math:`t_{ref} + k\Delta t`, :math:`0 \le k <` ``ticks``.

    Attributes
    ----------
    reference_ns : float
        :math:`t_{ref}`, ns.
    ticks : int
        Number of ticks; 1 for the charge (:math:`\omega = 0` only).
    clock_ns : list of (N,) arrays
        The times on the lattice of every chord node:
        :math:`t_i(s_q) - \kappa(z_i(s_q) - z_0)`, ns.
    charge_only : bool
        Only :math:`\omega = 0`: the time drops out and every point is on tick 0.
    """
    reference_ns: float
    ticks: int
    clock_ns: list
    charge_only: bool


def time_lattice(coordinates: list[AxisCoordinates], *, start_ns: np.ndarray, z_origin_m: float,
                 time_step_ns: float, time_deposit: str, charge_only: bool,
                 axial_clock_ns_per_m: float) -> TimeLattice:
    r"""The time lattice of the chord points (step 3).

    :math:`t_{ref}` is the earliest start of an element (or, with
    :math:`\kappa \ne 0`, the earliest clock of a chord point), one tick
    earlier for the cubic deposit, whose weights reach the tick :math:`k - 1`.
    The lattice holds every clock with two ticks to spare:
    ``ticks`` :math:`= \lfloor (t_{max} - t_{ref})/\Delta t \rfloor + 3`.

    Parameters
    ----------
    coordinates : list of lighthit.axial_source.AxisCoordinates
        The chord points of every node.
    start_ns : (N,) array
        Start times of the elements, ns.
    z_origin_m : float
        :math:`z_0`, m.
    time_step_ns : float
        :math:`\Delta t`, ns.
    time_deposit : str
        A key of :data:`TIME_TICKS`.
    charge_only : bool
        Only :math:`\omega = 0`.
    axial_clock_ns_per_m : float
        :math:`\kappa`, ns/m.

    Returns
    -------
    TimeLattice

    Example
    -------
    >>> from lighthit.axial_source import AxisCoordinates
    >>> point = AxisCoordinates(z_m=np.zeros(2), offset_m=np.zeros((2, 3)), cosine=np.ones(2),
    ...                         time_ns=np.array([0.0, 0.1]))
    >>> lattice = time_lattice([point], start_ns=np.zeros(2), z_origin_m=0.0, time_step_ns=0.02,
    ...     time_deposit="linear", charge_only=False, axial_clock_ns_per_m=0.0)
    >>> lattice.reference_ns, lattice.ticks
    (0.0, 8)
    """
    clock = ([c.time_ns - axial_clock_ns_per_m * (c.z_m - z_origin_m) for c in coordinates]
             if axial_clock_ns_per_m else [c.time_ns for c in coordinates])
    if axial_clock_ns_per_m:
        earliest_ns = min(float(np.min(t)) for t in clock)
    else:
        earliest_ns = float(np.asarray(start_ns).min())
    # cubic: one tick to the left of the earliest time, so that tick k - 1
    # does not wrap into the preceding slice of the combined key
    cubic = time_deposit == "cubic" and not charge_only
    reference_ns = earliest_ns - time_step_ns if cubic else earliest_ns
    time_max_ns = max(float(np.max(t)) for t in clock)
    # at omega = 0 the emission time drops out: one tick
    ticks = (1 if charge_only
             else int(np.floor((time_max_ns - reference_ns) / time_step_ns)) + 3)
    return TimeLattice(reference_ns=reference_ns, ticks=ticks, clock_ns=clock,
                       charge_only=charge_only)


# ---------------------------------------------------------------------------
# 4. Links
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LagrangeWeights:
    r"""The nodes :math:`r` relative to the base node and the Lagrange weights :math:`w_r(\xi)`.

    Attributes
    ----------
    shifts : tuple of int
        :math:`r`.
    weights : tuple of arrays
        :math:`w_r(\xi)`, one array per shift.
    """
    shifts: tuple
    weights: tuple


def lagrange_weights(fraction: np.ndarray, order: int) -> LagrangeWeights:
    r"""Weights of the Lagrange interpolation of order 1 (nodes 0, 1) or 3 (nodes -1, 0, 1, 2) at :math:`\xi`.

    .. math::
        w_r(\xi) = \prod_{r' \ne r} \frac{\xi - r'}{r - r'}:

    linear :math:`(1 - \xi,\ \xi)`; cubic

    .. math::
        -\frac{\xi(\xi-1)(\xi-2)}{6}, \quad \frac{(\xi+1)(\xi-1)(\xi-2)}{2}, \quad
        -\frac{(\xi+1)\xi(\xi-2)}{2}, \quad \frac{(\xi+1)\xi(\xi-1)}{6}.

    :math:`\sum_r w_r f(r)` is exact for polynomials :math:`f` of degree up to
    the order; the error for a smooth :math:`f` is
    :math:`f''(\eta)\,\xi(\xi-1)/2` (linear) and
    :math:`f''''(\eta)\,(\xi+1)\xi(\xi-1)(\xi-2)/24` (cubic), in units of the
    node spacing (``tests/test_axial_slices.py`` measures the ratios 4 and 16
    on halving the spacing).

    Parameters
    ----------
    fraction : array
        :math:`\xi`, usually in :math:`[0, 1)`.
    order : int
        1 or 3.

    Returns
    -------
    LagrangeWeights

    Raises
    ------
    ValueError
        ``order`` is not 1 or 3.

    Example
    -------
    >>> weights = lagrange_weights(np.array([0.5]), 3)
    >>> weights.shifts, [float(w[0]) for w in weights.weights]
    ((-1, 0, 1, 2), [-0.0625, 0.5625, 0.5625, -0.0625])
    """
    xi = fraction
    if order == 1:
        return LagrangeWeights(shifts=(0, 1), weights=(1 - xi, xi))
    if order != 3:
        raise ValueError(f"Lagrange order must be 1 or 3, got {order}")
    return LagrangeWeights(shifts=(-1, 0, 1, 2),
                           weights=(-xi * (xi - 1) * (xi - 2) / 6,
                                    (xi + 1) * (xi - 1) * (xi - 2) / 2,
                                    -(xi + 1) * xi * (xi - 2) / 2,
                                    (xi + 1) * xi * (xi - 1) / 6))


@dataclass(frozen=True)
class NodeKeys:
    r"""The links of the chord points of one node: (slice, tick) keys, weights and the axial links alone.

    Attributes
    ----------
    keys : (N, K) int array
        :math:`(b + r)\cdot` ``ticks`` :math:`+ k_b + \delta k` of every link.
    weights : (N, K) array
        :math:`w_r(z)\, u_{\delta k}(t)`.
    axial : list of SliceLink
        The slice and weight of every axial shift, without the time.
    """
    keys: np.ndarray
    weights: np.ndarray
    axial: list


def slice_tick_links(point: AxisCoordinates, clock_ns: np.ndarray, *, z_origin_m: float,
                     cell_m: float, axial_order: int, lattice: TimeLattice, time_step_ns: float,
                     time_deposit: str) -> NodeKeys:
    r"""The (slice, tick) links of the chord points of one node (step 4).

    With :math:`\zeta = (z - z_0)/h = b + \xi` and :math:`\tau = (t - t_{ref})/\Delta t`:
    the slices :math:`b + r` with :func:`lagrange_weights` of :math:`\xi`; the
    ticks :math:`\lfloor\tau\rfloor + \delta k` with the cubic or linear
    weights of :math:`\tau - \lfloor\tau\rfloor`, or the nearest tick
    :math:`\mathrm{rint}(\tau)` with weight 1. A link is the key
    :math:`(b + r)\cdot` ``ticks`` :math:`+` tick, slices outer, ticks inner.

    Parameters
    ----------
    point : lighthit.axial_source.AxisCoordinates
        The chord points of the node.
    clock_ns : (N,) array
        Their times on the lattice (:attr:`TimeLattice.clock_ns`), ns.
    z_origin_m, cell_m : float
        :math:`z_0` and :math:`h`, m.
    axial_order : int
        1 or 3.
    lattice : TimeLattice
        Step 3.
    time_step_ns : float
        :math:`\Delta t`, ns.
    time_deposit : str
        A key of :data:`TIME_TICKS`.

    Returns
    -------
    NodeKeys

    Example
    -------
    A point a quarter of the way from slice 2 to slice 3, on tick 0 of a
    charge lattice:

    >>> from lighthit.axial_source import AxisCoordinates
    >>> point = AxisCoordinates(z_m=np.array([0.5625]), offset_m=np.zeros((1, 3)),
    ...                         cosine=np.ones(1), time_ns=np.zeros(1))
    >>> lattice = TimeLattice(reference_ns=0.0, ticks=1, clock_ns=[np.zeros(1)], charge_only=True)
    >>> links = slice_tick_links(point, np.zeros(1), z_origin_m=0.0, cell_m=0.25, axial_order=1,
    ...     lattice=lattice, time_step_ns=0.02, time_deposit="linear")
    >>> links.keys.tolist(), links.weights.tolist()
    ([[2, 3]], [[0.75, 0.25]])
    """
    count = len(point.z_m)
    # at omega = 0 every point is on tick 0, as with the nearest tick
    deposit = "nearest" if lattice.charge_only else time_deposit
    ticks_per_link = TIME_TICKS[deposit]

    # the ticks and their weights
    tick_position = (np.zeros(count) if lattice.charge_only else
                     (np.asarray(clock_ns, float) - lattice.reference_ns) / time_step_ns)
    if deposit == "cubic":
        tick_base = np.floor(tick_position).astype(np.int64)
        tick_weights = lagrange_weights(tick_position - tick_base, 3)
    elif deposit == "linear":
        tick_base = np.floor(tick_position).astype(np.int64)
        tick_weights = lagrange_weights(tick_position - tick_base, 1)
    else:
        tick_base = np.rint(tick_position).astype(np.int64)
        tick_weights = LagrangeWeights(shifts=(0,), weights=(1.0,))

    # the slices and their weights
    slice_position = (point.z_m - z_origin_m) / cell_m
    slice_base = np.floor(slice_position).astype(np.int64)
    axial_weights = lagrange_weights(slice_position - slice_base, axial_order)
    axial = [SliceLink(slice_index=slice_base + shift, weight=weight)
             for shift, weight in zip(axial_weights.shifts, axial_weights.weights)]

    # the key and the weight of every (slice, tick) link
    links = AXIAL_SLICES[axial_order] * ticks_per_link
    keys = np.empty((count, links), np.int64)
    weights = np.empty((count, links))
    j = 0
    for shift, axial_weight in zip(axial_weights.shifts, axial_weights.weights):
        for tick_shift, tick_weight in zip(tick_weights.shifts, tick_weights.weights):
            keys[:, j] = (slice_base + shift) * lattice.ticks + tick_base + tick_shift
            weights[:, j] = axial_weight * tick_weight
            j += 1
    return NodeKeys(keys=keys, weights=weights, axial=axial)


@dataclass(frozen=True)
class TimeRows:
    r"""The occupied (slice, tick) pairs: the rows of the sum.

    Attributes
    ----------
    rows : (N, nodes * K) int array
        Row of every link of every chord point, nodes outer.
    slice_of_row, tick_of_row : (R,) int arrays
        Slice index and tick of every row; the rows are sorted by slice, then tick.
    slices : (S,) int array
        The occupied slice indices, sorted.
    row_start : (S + 1,) int array
        First row of every slice; the last entry is the number of rows.
    """
    rows: np.ndarray
    slice_of_row: np.ndarray
    tick_of_row: np.ndarray
    slices: np.ndarray
    row_start: np.ndarray


def time_rows(keys: np.ndarray, ticks: int) -> TimeRows:
    r"""Number the occupied keys in increasing order (step 4).

    A small key space (at most :data:`DENSE_KEYS` and
    :data:`DENSE_KEYS_PER_LINK` per link) is marked and counted, :math:`O(N)`;
    otherwise the keys are sorted. Both give the same rows.

    Parameters
    ----------
    keys : (N, K) int array
        The keys of :func:`slice_tick_links`, all nodes side by side.
    ticks : int
        :attr:`TimeLattice.ticks`.

    Returns
    -------
    TimeRows

    Example
    -------
    >>> rows = time_rows(np.array([[2, 3], [3, 7]]), ticks=2)
    >>> rows.rows.tolist(), rows.slices.tolist(), rows.row_start.tolist()
    ([[0, 1], [1, 2]], [1, 3], [0, 2, 3])
    """
    count = len(keys)
    span_keys = int(keys.max()) + 1
    if span_keys <= min(DENSE_KEYS, DENSE_KEYS_PER_LINK * keys.size) and int(keys.min()) >= 0:
        # dense key space: occupancy and prefix sum
        occupied = np.zeros(span_keys, bool)
        occupied[keys.ravel()] = True
        unique = np.flatnonzero(occupied)
        position = np.cumsum(occupied) - 1
        rows = position[keys]
    else:
        unique, inverse = np.unique(keys, return_inverse=True)
        rows = inverse.reshape(count, -1).astype(np.int64)
    slice_of_row = unique // ticks
    tick_of_row = unique % ticks
    slices, row_start = np.unique(slice_of_row, return_index=True)
    row_start = np.append(row_start, len(unique)).astype(np.int64)
    return TimeRows(rows=rows, slice_of_row=slice_of_row, tick_of_row=tick_of_row, slices=slices,
                    row_start=row_start)


# ---------------------------------------------------------------------------
# 6. Point selection
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RowSelection:
    r"""The rows that are summed when only some points are wanted.

    Attributes
    ----------
    selected_points : (P,) bool array
        The wanted points, in the order of :meth:`StencilLayout.point_ids`.
    output_row : (P,) int array
        Row of a wanted point in the output, -1 for the others.
    kept : (R,) bool array
        The (slice, tick) rows that are summed.
    new_row : (R,) int array
        Row of a kept row among the kept rows.
    row_start : (S + 1,) int array
        First kept row of every slice.
    tick_of_row : (R_kept,) int array
        Tick of every kept row.
    pruned : bool
        Some rows were dropped.
    """
    selected_points: np.ndarray
    output_row: np.ndarray
    kept: np.ndarray
    new_row: np.ndarray
    row_start: np.ndarray
    tick_of_row: np.ndarray
    pruned: bool


def select_rows(rows: TimeRows, point_layout: StencilLayout, point_selection: np.ndarray | None, *,
                prune: bool) -> RowSelection:
    r"""Keep the rows of the slices that have a wanted point (step 6).

    The layout of all points is kept, so that the wanted points of a
    selection are bit for bit those of the full compilation; only the rows of
    the slices without a wanted point are not summed. On the 1 TeV muon this
    reduced the compiled rows from 72056 to 40522 and the compile time from
    3.94 s to 2.92 s, bit for bit (``experiments/ideas/early-source-selection.toml``).

    Parameters
    ----------
    rows : TimeRows
        Step 4.
    point_layout : StencilLayout
        Step 5.
    point_selection : (P,) bool array or None
        The wanted points; all if None.
    prune : bool
        Drop the rows of unwanted slices.

    Returns
    -------
    RowSelection

    Raises
    ------
    ValueError
        ``point_selection`` not of the length of the point layout.

    Example
    -------
    >>> from lighthit.transverse_stencil import StencilLayout
    >>> rows = time_rows(np.array([[0, 1]]), ticks=1)
    >>> point_layout = StencilLayout(wide=np.zeros(2, bool), centroid_m=np.zeros((2, 2)),
    ...                        needed=np.ones((2, 1), bool), wide_index=np.array([-1, -1]))
    >>> select_rows(rows, point_layout, np.array([False, True]), prune=True).kept.tolist()
    [False, True]
    """
    slices = len(rows.slices)
    wide = point_layout.wide
    count_wide = int(wide.sum())
    points = slices + 4 * count_wide
    selected = (np.ones(points, bool) if point_selection is None
                else np.asarray(point_selection, bool))
    if selected.shape != (points,):
        raise ValueError("point_selection must match the complete spatial point layout")
    output_row = np.full(points, -1, np.int64)
    output_row[selected] = np.arange(int(selected.sum()))
    pruned = point_selection is not None and prune and not np.all(selected)
    kept = np.ones(len(rows.slice_of_row), bool)
    if not pruned:
        return RowSelection(selected_points=selected, output_row=output_row, kept=kept,
                            new_row=np.arange(len(kept)), row_start=rows.row_start,
                            tick_of_row=rows.tick_of_row, pruned=False)

    # a slice is wanted when its centre or an arm of its stencil is
    slice_selected = selected[:slices].copy()
    for offset in range(4 if count_wide else 0):
        slice_selected[wide] |= selected[slices + offset * count_wide:
                                         slices + (offset + 1) * count_wide]
    kept = slice_selected[np.searchsorted(rows.slices, rows.slice_of_row)]
    new_row = np.zeros(len(kept), np.int64)
    new_row[kept] = np.arange(int(kept.sum()))
    retained = np.bincount(np.searchsorted(rows.slices, rows.slice_of_row[kept]), minlength=slices)
    return RowSelection(selected_points=selected, output_row=output_row, kept=kept,
                        new_row=new_row,
                        row_start=np.r_[0, np.cumsum(retained)].astype(np.int64),
                        tick_of_row=rows.tick_of_row[kept], pruned=True)


def node_links(rows: TimeRows, selection: RowSelection, *, node: int, links: int,
               weights: np.ndarray, factors: np.ndarray, vectors: np.ndarray, cone_cosine: np.ndarray,
               emitting: np.ndarray) -> NodeLinks:
    r"""The points of chord node :math:`q` with their rows, for the sum of step 7.

    Without pruning every point with all its links. With pruning only the
    points that emit and have a kept link with a nonzero weight; their links
    to dropped rows get weight 0 and row 0.

    Parameters
    ----------
    rows : TimeRows
        Step 4.
    selection : RowSelection
        Step 6.
    node : int
        :math:`q`.
    links : int
        Links per point and node.
    weights : (N, links) array
        The link weights of the node.
    factors : (N, F * J) array
        :math:`Q^{(f)}_i w_q f_j`.
    vectors : (N, 3) array
        :math:`\hat u'_i`.
    cone_cosine : (N,) array
        :math:`\mu_i`.
    emitting : (N,) bool array
        Elements with light in some field.

    Returns
    -------
    lighthit.slice_channels.NodeLinks

    Example
    -------
    >>> from lighthit.transverse_stencil import StencilLayout
    >>> rows = time_rows(np.array([[0, 1]]), ticks=1)
    >>> point_layout = StencilLayout(wide=np.zeros(2, bool), centroid_m=np.zeros((2, 2)),
    ...                        needed=np.ones((2, 1), bool), wide_index=np.array([-1, -1]))
    >>> selection = select_rows(rows, point_layout, np.array([False, True]), prune=True)
    >>> node = node_links(rows, selection, node=0, links=2, weights=np.array([[0.5, 0.5]]),
    ...     factors=np.ones((1, 1)), vectors=np.array([[0.0, 0.0, 1.0]]),
    ...     cone_cosine=np.zeros(1),
    ...     emitting=np.array([True]))
    >>> node.rows.tolist(), node.weights.tolist()
    ([[0, 0]], [[0.0, 0.5]])
    """
    node_rows = rows.rows[:, node * links:(node + 1) * links]
    if not selection.pruned:
        return NodeLinks(rows=node_rows, group_key=node_rows[:, 0], weights=weights,
                         factors=factors, vectors=vectors, cones=cone_cosine)
    live = selection.kept[node_rows]
    points = np.flatnonzero(np.any(live & (weights != 0.), axis=1) & emitting)
    node_live = live[points]
    return NodeLinks(rows=selection.new_row[node_rows[points]], group_key=node_rows[points, 0],
                     weights=weights[points] * node_live, factors=factors[points],
                     vectors=np.ascontiguousarray(vectors[points]),
                     cones=np.ascontiguousarray(cone_cosine[points]), live=node_live)


# ---------------------------------------------------------------------------
# 8-9. Points and the travelling clock
# ---------------------------------------------------------------------------

def point_channels(deposit: np.ndarray, *, selection: RowSelection, point_layout: StencilLayout,
                   omega_per_ns: np.ndarray, time_step_ns: float, fields: int, moments: int,
                   stencil_m: float, stencil_center: str, channel_dtype: type) -> list[np.ndarray]:
    r"""The channels :math:`A_{p,\ell m}(\omega)` of every wanted point, one table per field (step 8).

    For every slice with a wanted point: the Fourier sum over its ticks
    (:func:`lighthit.slice_channels.fourier_sum`) of the needed (field,
    moment) columns; a thin slice gives its light :math:`M_0` to its one
    point, a wide slice its five moments, moved to the centre of the stencil
    for ``"centroid"`` (:func:`lighthit.transverse_stencil.translate_moments`),
    to the five points (:func:`lighthit.transverse_stencil.five_point_values`).
    The double-precision values are written straight into ``channel_dtype``:
    the same rounding as compiling in complex128 and casting.

    Parameters
    ----------
    deposit : (R_kept, F * J, C) array
        :math:`D` of :func:`lighthit.slice_channels.accumulate_channels`.
    selection : RowSelection
        Step 6.
    point_layout : lighthit.transverse_stencil.StencilLayout
        Step 5.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    time_step_ns : float
        :math:`\Delta t`, ns.
    fields, moments : int
        :math:`F` and :math:`J`.
    stencil_m : float
        :math:`s`, m.
    stencil_center : str
        ``"axis"`` or ``"centroid"``.
    channel_dtype : numpy dtype
        ``complex128`` or ``complex64``.

    Returns
    -------
    list of (P_wanted, C, W) arrays
        One per field.

    Example
    -------
    One thin slice with light 2 on tick 0, one channel:

    >>> from lighthit.transverse_stencil import StencilLayout
    >>> rows = time_rows(np.array([[0]]), ticks=1)
    >>> point_layout = StencilLayout(wide=np.zeros(1, bool), centroid_m=np.zeros((1, 2)),
    ...                        needed=np.ones((1, 1), bool), wide_index=np.array([-1]))
    >>> selection = select_rows(rows, point_layout, None, prune=True)
    >>> point_channels(np.full((1, 1, 1), 2.0), selection=selection, point_layout=point_layout,
    ...     omega_per_ns=np.zeros(1), time_step_ns=0.02, fields=1, moments=1, stencil_m=0.2,
    ...     stencil_center="axis", channel_dtype=np.complex128)[0].tolist()
    [[[(2+0j)]]]
    """
    selected = selection.selected_points
    channels = deposit.shape[2]
    frequencies = len(omega_per_ns)
    tables = [np.zeros((int(selected.sum()), channels, frequencies), channel_dtype)
              for _ in range(fields)]
    times = selection.tick_of_row * time_step_ns
    for slice_row in range(len(point_layout.wide)):
        ids = point_layout.point_ids(slice_row)
        if not np.any(selected[ids]):
            continue

        # Fourier sum over the ticks of the slice, the needed columns only
        span = slice(selection.row_start[slice_row], selection.row_start[slice_row + 1])
        keep = np.flatnonzero(point_layout.needed[slice_row])
        values = fourier_sum(deposit[span][:, keep].reshape(-1, len(keep) * channels),
                             times[span], omega_per_ns).reshape(len(keep), channels, frequencies)

        # one point per slice (collapse, or a thin slice): the M_0 column of
        # every field. Among the needed columns ``keep``, the column of field
        # f with moment j = 0 is at the position of f * J.
        if moments == MOMENTS_COLLAPSE or not point_layout.wide[slice_row]:
            for f in range(fields):
                column = f if moments == MOMENTS_COLLAPSE else list(keep).index(f * moments)
                tables[f][selection.output_row[slice_row]] = values[column]
            continue

        # a wide slice: five moments to five points
        values = values.reshape(fields, moments, channels, frequencies)
        for f in range(fields):
            moments_f = TransverseMoments(m0=values[f, 0], mx=values[f, 1], my=values[f, 2],
                                          mxx=values[f, 3], myy=values[f, 4])
            if stencil_center == "centroid":
                moments_f = translate_moments(moments_f, point_layout.centroid_m[slice_row])
            for point, value in zip(ids, five_point_values(moments_f, stencil_m)):
                if selected[point]:
                    tables[f][selection.output_row[point]] = value
    return tables


def travelling_carrier(z_m: np.ndarray, *, z_origin_m: float, axial_clock_ns_per_m: float,
                       omega_per_ns: np.ndarray) -> np.ndarray:
    r"""The phase :math:`e^{i\omega\kappa(z_p - z_0)}` given back to every point (step 9).

    Parameters
    ----------
    z_m : (P,) array
        :math:`z_p`, m.
    z_origin_m : float
        :math:`z_0`, m.
    axial_clock_ns_per_m : float
        :math:`\kappa`, ns/m.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.

    Returns
    -------
    (P, W) complex array

    Example
    -------
    >>> travelling_carrier(np.array([1.0]), z_origin_m=0.0, axial_clock_ns_per_m=np.pi,
    ...                    omega_per_ns=np.array([1.0])).round(12)
    array([[-1.+0.j]])
    """
    return np.exp(1j * axial_clock_ns_per_m * np.outer(z_m - z_origin_m, omega_per_ns))


# ---------------------------------------------------------------------------
# The basis: input checks and plumbing of :func:`compile_axial_slices`
# ---------------------------------------------------------------------------

def _check_shared_elements(fields: list[LightElements]) -> None:
    """Refuse fields that do not share the chords and the times of field 0.

    The compilation takes the chords, the times and the cone cosine from field
    0 and only the photons from every field, so every other field must carry
    the same chords and times; its cone cosine is not read.
    """
    first = fields[0]
    for other in fields[1:]:
        if len(other) != len(first):
            raise ValueError("fields must share their elements: "
                             f"{len(other)} elements against {len(first)}")
        for name in ("start_m", "direction", "length_m", "start_ns", "end_ns"):
            if not np.array_equal(getattr(other, name), getattr(first, name)):
                raise ValueError(f"fields must share their elements: {name} differs")


def chord_order(elements: LightElements, *, cell_m: float, element_order: int | str) -> int:
    r"""The number :math:`q` of Gauss-Legendre nodes of every chord (step 2).

    An integer is taken as it is. ``"auto"`` gives 1, the midpoint, when the
    longest chord is at most :data:`MIDPOINT_CHORD_FRACTION` of :math:`h`, and
    :data:`LONG_CHORD_ORDER` otherwise.

    Parameters
    ----------
    elements : lighthit.g4_source.LightElements
        The elements; ``length_m`` is read.
    cell_m : float
        :math:`h`, m.
    element_order : int or "auto"
        :math:`q`, or the rule above.

    Returns
    -------
    int
        :math:`q`.

    Raises
    ------
    ValueError
        :math:`q < 1`.

    Example
    -------
    Chords of 0.1 m with 0.25 m slices: 0.1 > 0.1 x 0.25, so two nodes.

    >>> from lighthit.sources import CherenkovTrack
    >>> elements = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(
    ...     step_m=0.1).field(0)
    >>> chord_order(elements, cell_m=0.25, element_order="auto")
    2
    >>> chord_order(elements, cell_m=2.0, element_order="auto")
    1
    """
    if element_order == "auto":
        short = float(np.max(elements.length_m)) <= cell_m * MIDPOINT_CHORD_FRACTION
        return 1 if short else LONG_CHORD_ORDER
    if int(element_order) < 1:
        raise ValueError("element_order must be 'auto' or a positive integer")
    return int(element_order)


def chord_point_factors(photons: np.ndarray, transverse_factors: np.ndarray,
                        chord_weight: float) -> np.ndarray:
    r"""The weights :math:`Q^{(f)}_i\, w_q\, f_j(\mathbf x_i(s_q))` of the chord points of one node.

    Column :math:`f J + j` holds the field :math:`f` and the transverse moment
    :math:`j` (:math:`J` moments per field); :func:`point_channels` reads the
    columns with this order.

    Parameters
    ----------
    photons : (F, N) array
        :math:`Q^{(f)}_i`.
    transverse_factors : (N, J) array
        :math:`f_j` of the chord points of the node
        (:func:`lighthit.transverse_stencil.transverse_moment_factors`).
    chord_weight : float
        :math:`w_q`.

    Returns
    -------
    (N, F * J) array

    Example
    -------
    Two fields with light 1 and 3, moments 1 and x, chord weight 0.5, one
    element at x = 2:

    >>> chord_point_factors(np.array([[1.0], [3.0]]), np.array([[1.0, 2.0]]), 0.5).tolist()
    [[0.5, 1.0, 1.5, 3.0]]
    """
    count = photons.shape[1]
    per_field = photons.T[:, :, None] * transverse_factors[:, None, :]
    return per_field.reshape(count, -1) * chord_weight


@dataclass(frozen=True)
class ChordLinks:
    r"""The chord points of every node linked to slices and ticks (step 4).

    Attributes
    ----------
    node_keys : list of NodeKeys
        The (slice, tick) links of every chord node :math:`q`.
    factors : list of (N, F * J) arrays
        :math:`Q^{(f)}_i w_q f_j` of every node (:func:`chord_point_factors`).
    geometry_factors : list of (N, J) arrays
        The same with the photons of the geometry reference in place of the
        photons of the fields; empty without a geometry reference.
    """
    node_keys: list
    factors: list
    geometry_factors: list


def _link_chord_points(coordinates: list[AxisCoordinates], *, frame: AxisFrame,
                       chord_weights: np.ndarray, photons: np.ndarray,
                       geometry_photons: np.ndarray | None, moments: int, z_origin_m: float,
                       cell_m: float, axial_order: int, lattice: TimeLattice,
                       time_step_ns: float, time_deposit: str) -> ChordLinks:
    """Links and weights of the chord points of every node (step 4)."""
    node_keys, factors, geometry_factors = [], [], []
    for point, clock_ns, chord_weight in zip(coordinates, lattice.clock_ns, chord_weights):
        transverse_factors = transverse_moment_factors(point.offset_m, frame, moments)
        factors.append(chord_point_factors(photons, transverse_factors, chord_weight))
        if geometry_photons is not None:
            geometry_factors.append(chord_point_factors(geometry_photons[None, :],
                                                        transverse_factors, chord_weight))
        node_keys.append(slice_tick_links(point, clock_ns, z_origin_m=z_origin_m, cell_m=cell_m,
                                          axial_order=axial_order, lattice=lattice,
                                          time_step_ns=time_step_ns, time_deposit=time_deposit))
    return ChordLinks(node_keys=node_keys, factors=factors, geometry_factors=geometry_factors)


def _compilation_summary(*, count: int, degree: int, azimuthal_degree: int, cell_m: float,
                         axial_order: int, transverse: str, stencil_m: float,
                         stencil_threshold_m: float, time_step_ns: float, time_deposit: str,
                         axial_clock_ns_per_m: float, element_order: int, stencil_center: str,
                         geometry_reference_used: bool, physical_counts: list[int],
                         moments: int, rows: TimeRows, selection: RowSelection,
                         point_layout: StencilLayout, harmonic: HarmonicLayout,
                         deposit: ChannelDeposit) -> dict:
    """The numbers of one compilation, stored in :attr:`AxialSource.summary`.

    ``cells`` and ``unselected_cells`` count the returned and the dropped
    points; ``slices`` and ``stencil_slices`` the occupied and the wide
    slices; ``time_rows`` and ``unpruned_time_rows`` the summed and all
    (slice, tick) rows; ``early_point_selection`` tells that rows were
    dropped; ``angular_elements_per_node`` and ``threads`` come from
    :func:`lighthit.slice_channels.accumulate_channels`. With ``"centroid"``
    the thin slices are chosen by the radius of the contributing nodes
    (``thin_criterion``). With a geometry reference ``physical_field_elements``
    holds the number of elements of every field before the alignment.
    """
    selected = selection.selected_points
    summary = dict(elements=count, degree=degree, cells=int(selected.sum()),
                   unselected_cells=int((~selected).sum()),
                   slices=len(rows.slices), stencil_slices=int(point_layout.wide.sum()),
                   cell_m=float(cell_m), transverse=transverse, axial_order=int(axial_order),
                   stencil_m=float(stencil_m) if moments > 1 else None,
                   stencil_threshold_m=float(stencil_threshold_m),
                   azimuthal_degree=azimuthal_degree, channels=len(harmonic.kept),
                   time_step_ns=float(time_step_ns), time_deposit=time_deposit,
                   time_rows=len(selection.tick_of_row), unpruned_time_rows=len(rows.slice_of_row),
                   angular_elements_per_node=deposit.points_per_node,
                   early_point_selection=bool(selection.pruned),
                   axial_clock_ns_per_m=float(axial_clock_ns_per_m),
                   element_order=element_order, threads=deposit.blocks,
                   compiler="axial_slices")
    if stencil_center == "centroid":
        summary.update(stencil_center="centroid", thin_criterion="contributing_node_radius")
    if geometry_reference_used:
        summary.update(geometry_reference="fixed photon-weighted chords",
                       physical_field_elements=physical_counts)
    return summary


def _slice_layout(chord_links: ChordLinks, *, coordinates: list[AxisCoordinates],
                  frame: AxisFrame, rows: TimeRows, photons: np.ndarray,
                  geometry_photons: np.ndarray | None, moments: int, transverse: str,
                  stencil_center: str, stencil_threshold_m: float) -> StencilLayout:
    """The stencil layout of the slices from the time-free light of field 0, or of the geometry reference (step 5)."""
    axial_links = [node.axial for node in chord_links.node_keys]
    if geometry_photons is None:
        light_factors = chord_links.factors
        emitting = np.any(photons != 0., axis=0)
    else:
        light_factors = chord_links.geometry_factors
        emitting = geometry_photons > 0.
    light_moments = slice_light_moments(axial_links, light_factors, slices=rows.slices,
                                        moments=moments)
    return stencil_layout(light_moments, transverse=transverse, stencil_center=stencil_center,
                          links=axial_links, factors=light_factors,
                          offsets_m=[point.offset_m for point in coordinates], frame=frame,
                          slices=rows.slices, emitting=emitting, threshold_m=stencil_threshold_m,
                          fields=photons.shape[0])


def _sum_channels(chord_links: ChordLinks, *, rows: TimeRows, selection: RowSelection,
                  frame: AxisFrame, elements: LightElements, photons: np.ndarray, moments: int,
                  harmonic: HarmonicLayout, max_m: int) -> ChannelDeposit:
    """The sum over the chord points into every (slice, tick) row, for every field, moment and channel (step 7)."""
    vectors = np.ascontiguousarray(frame.rotate(elements.direction))
    cone_cosine = np.ascontiguousarray(elements.cone_cosine, dtype=float)
    links = chord_links.node_keys[0].keys.shape[1]
    emits_light = np.any(photons != 0., axis=0)
    nodes = [node_links(rows, selection, node=q, links=links, weights=node.weights,
                        factors=chord_links.factors[q], vectors=vectors,
                        cone_cosine=cone_cosine, emitting=emits_light)
             for q, node in enumerate(chord_links.node_keys)]
    return accumulate_channels(nodes, rows=int(selection.kept.sum()),
                               columns=photons.shape[0] * moments, layout=harmonic, max_m=max_m)


# ---------------------------------------------------------------------------
# The basis
# ---------------------------------------------------------------------------

# Hot function: 400000 synthetic elements, L = 32, |m| <= 4, 65 frequencies,
# 14 threads: 0.40 s (PYTHONPATH=src python scripts/shower_basis/time_axial_slices.py).
def compile_axial_slices(fields: LightElements | list[LightElements], degree: int,
                         omega_per_ns: np.ndarray, *, stencil_threshold_m: float,
                         azimuthal_degree: int = 4, cell_m: float = 0.25, axial_order: int = 3,
                         transverse: str = "stencil", stencil_m: float = 0.2,
                         time_step_ns: float = 0.02, time_deposit: str = "linear",
                         element_order: int | str = "auto", frame: AxisFrame | None = None,
                         point_selection: np.ndarray | None = None,
                         channel_dtype: type = np.complex128, stencil_center: str = "axis",
                         geometry_reference: LightElements | None = None,
                         prune_selected: bool = True,
                         axial_clock_ns_per_m: float = 0.0) -> AxialSource | list[AxialSource]:
    r"""Compile the axial-slice basis of one or more light fields (steps 1-9 of the module docstring).

    Parameters
    ----------
    fields : LightElements or list of LightElements
        One element set, or several that differ only in their photons (the
        two Cherenkov yield fields :math:`c_0, c_2`): same chords and times,
        checked by :func:`_check_shared_elements`; the cone cosine is that of
        the first field.
    degree : int
        :math:`L`.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns. A single :math:`\omega = 0` is the charge:
        one tick.
    azimuthal_degree : int
        :math:`M`, at most :math:`L`. 4 by default, the
        ``KernelConfig.azimuthal_degree`` of the routes.
    cell_m : float
        :math:`h`, m. 0.25 m, the default of ``ShowerBasis.cell_m``: 0.125 m
        changed order :math:`\ge 2` L1 against the reference from 0.309 % to
        0.339 % (electron) for 1.15 times the time, 0.5 m raised it to 0.584 %
        (``experiments/ideas/shower-basis-cell.toml``).
    axial_order : int
        1 (linear, :math:`O(h^2)`) or 3 (cubic, :math:`O(h^4)`), the cubic of
        ``ShowerBasis.axial_order`` by default
        (``experiments/ideas/shower-basis-axial-order.toml``).
    transverse : str
        ``"stencil"`` (five moments, :mod:`lighthit.transverse_stencil`) or
        ``"collapse"`` (every point on the axis).
    stencil_m : float
        :math:`a`, m. 0.2 m, ``ShowerBasis.stencil_m``
        (``experiments/ideas/shower-basis-transverse.toml``).
    stencil_threshold_m : float
        :math:`\rho_{thin}`, m; no default, because the routes choose
        differently: the shower route passes ``ShowerBasis.stencil_threshold_m``
        = 0.03 m, the order :math:`\ge 2` of the muon secondaries
        (:mod:`lighthit.muon.joint_muon`) passes 0, so that every slice with
        any transverse extent gets the stencil.
    time_step_ns : float
        :math:`\Delta t`, ns. 0.02 ns, ``ShowerBasis.time_step_ns``: 0.01 ns
        gave the same order :math:`\ge 2`
        (``experiments/ideas/shower-basis-time-step.toml``).
    time_deposit : str
        ``"nearest"``, ``"linear"`` (default, ``ShowerBasis.time_deposit``) or
        ``"cubic"``; error bounds in the module docstring.
    element_order : int or "auto"
        Chord nodes :math:`q` (:func:`chord_order`). ``"auto"``: the midpoint
        when every chord is at most :data:`MIDPOINT_CHORD_FRACTION` of
        :math:`h`, else :data:`LONG_CHORD_ORDER`.
    frame : lighthit.axial_source.AxisFrame, optional
        :meth:`AxisFrame.of` the first field (or the reference) if omitted.
    point_selection : (P,) bool array, optional
        The wanted points of the full point layout (step 6); the others are
        not returned.
    channel_dtype : numpy dtype
        ``complex128`` (default) or ``complex64`` (the spectral fusion of the
        route, half the memory).
    stencil_center : str
        ``"axis"`` (default) or ``"centroid"`` (step 2 of
        :mod:`lighthit.transverse_stencil`).
    geometry_reference : LightElements, optional
        Common rows and geometry of all bands
        (:func:`align_to_geometry_reference`); needs ``"centroid"`` and the
        stencil.
    prune_selected : bool
        With ``point_selection``, do not sum the rows of unwanted slices.
        True by default: the result is the same, bit for bit
        (``experiments/ideas/early-source-selection.toml``).
    axial_clock_ns_per_m : float
        :math:`\kappa`, ns/m; 0 by default, the emission times as they are.

    Returns
    -------
    AxialSource or list of AxialSource
        One per field (a single one for a single field), with the points
        :math:`z_m`, ``transverse_m`` and the channels
        :math:`A_{p,\ell m}(\omega)` relative to :math:`t_{ref}`; ``summary``
        holds the numbers of the compilation.

    Example
    -------
    A straight track on the axis: thin slices, one point each; the
    isotropic channel holds the light, :math:`\sqrt{4\pi} A_{00} = Q`:

    >>> from lighthit.sources import CherenkovTrack
    >>> elements = CherenkovTrack([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.1).field(0)
    >>> source = compile_axial_slices(elements, 2, [0.0], stencil_threshold_m=0.03,
    ...                               azimuthal_degree=0)
    >>> source.summary["stencil_slices"]
    0
    >>> light = source.channels[:, 0, 0].real.sum() * np.sqrt(4 * np.pi)
    >>> bool(np.isclose(light, elements.photons.sum()))
    True
    """
    single = not isinstance(fields, (list, tuple))
    fields = [fields] if single else list(fields)
    physical_counts = [len(item) for item in fields]
    channel_dtype = np.dtype(channel_dtype)
    _check_settings(cell_m=cell_m, time_step_ns=time_step_ns, stencil_m=stencil_m,
                    stencil_threshold_m=stencil_threshold_m, axial_order=axial_order,
                    time_deposit=time_deposit, transverse=transverse,
                    stencil_center=stencil_center, channel_dtype=channel_dtype,
                    axial_clock_ns_per_m=axial_clock_ns_per_m,
                    geometry_reference_used=geometry_reference is not None)
    omega = np.atleast_1d(np.asarray(omega_per_ns, float))
    charge_only = len(omega) == 1 and omega[0] == 0
    max_m = min(int(degree), int(azimuthal_degree))
    harmonic = harmonic_layout(int(degree), max_m)
    moments = MOMENTS_COLLAPSE if transverse == "collapse" else MOMENTS_STENCIL

    # 1. frame: the fields on the rows of the geometry reference, its centre and axis
    geometry_photons = None
    if geometry_reference is not None:
        aligned = align_to_geometry_reference(fields, geometry_reference)
        fields, geometry_photons = aligned.fields, aligned.geometry_photons
    _check_shared_elements(fields)
    elements = fields[0]
    photons = np.stack([np.asarray(f.photons, float) for f in fields])
    frame = frame or AxisFrame.of(elements if geometry_reference is None else geometry_reference)

    # 2. chord points
    order = chord_order(elements, cell_m=cell_m, element_order=element_order)
    chord = chord_quadrature(order)
    coordinates = [frame.coordinates(elements, fraction) for fraction in chord.fraction]

    # 3. slices and the time lattice
    z_origin = axial_origin(frame, elements, cell_m=cell_m, axial_order=axial_order)
    lattice = time_lattice(coordinates, start_ns=elements.start_ns, z_origin_m=z_origin,
                           time_step_ns=time_step_ns, time_deposit=time_deposit,
                           charge_only=charge_only, axial_clock_ns_per_m=axial_clock_ns_per_m)

    # 4. links of every chord point; its light times 1, x, y, x^2, y^2
    chord_links = _link_chord_points(
        coordinates, frame=frame, chord_weights=chord.weight, photons=photons,
        geometry_photons=geometry_photons, moments=moments, z_origin_m=z_origin, cell_m=cell_m,
        axial_order=axial_order, lattice=lattice, time_step_ns=time_step_ns,
        time_deposit=time_deposit)
    rows = time_rows(np.concatenate([node.keys for node in chord_links.node_keys], axis=1),
                     lattice.ticks)

    # 5. stencil layout of the slices
    point_layout = _slice_layout(
        chord_links, coordinates=coordinates, frame=frame, rows=rows, photons=photons,
        geometry_photons=geometry_photons, moments=moments, transverse=transverse,
        stencil_center=stencil_center, stencil_threshold_m=stencil_threshold_m)

    # 6. the rows of the wanted points
    selection = select_rows(rows, point_layout, point_selection, prune=prune_selected)

    # 7. channels of every row
    deposit = _sum_channels(chord_links, rows=rows, selection=selection, frame=frame,
                            elements=elements, photons=photons, moments=moments,
                            harmonic=harmonic, max_m=max_m)

    # 8. channels of the points
    tables = point_channels(deposit.deposit, selection=selection, point_layout=point_layout,
                            omega_per_ns=omega, time_step_ns=time_step_ns, fields=len(fields),
                            moments=moments, stencil_m=float(stencil_m),
                            stencil_center=stencil_center, channel_dtype=channel_dtype)
    points = stencil_points(z_origin + rows.slices * cell_m, point_layout,
                            stencil_m=float(stencil_m), stencil_center=stencil_center,
                            transverse=transverse)
    selected = selection.selected_points

    # 9. the travelling clock
    if axial_clock_ns_per_m and not charge_only:
        carrier = travelling_carrier(points.z_m[selected], z_origin_m=z_origin,
                                     axial_clock_ns_per_m=axial_clock_ns_per_m,
                                     omega_per_ns=omega)
        for table in tables:
            table *= carrier[:, None, :]

    summary = _compilation_summary(
        count=len(elements), degree=int(degree), azimuthal_degree=int(azimuthal_degree),
        cell_m=cell_m, axial_order=axial_order, transverse=transverse, stencil_m=stencil_m,
        stencil_threshold_m=stencil_threshold_m, time_step_ns=time_step_ns,
        time_deposit=time_deposit, axial_clock_ns_per_m=axial_clock_ns_per_m,
        element_order=order, stencil_center=stencil_center,
        geometry_reference_used=geometry_reference is not None, physical_counts=physical_counts,
        moments=moments, rows=rows, selection=selection, point_layout=point_layout,
        harmonic=harmonic, deposit=deposit)
    sources = [AxialSource(frame=frame, z_m=points.z_m[selected],
                           transverse_m=points.transverse_m[selected], channels=table,
                           kept=harmonic.kept, channel_degree=harmonic.channel_degree,
                           degree=int(degree), azimuthal_degree=int(azimuthal_degree),
                           reference_ns=lattice.reference_ns,
                           summary={**summary, "photons": float(photons[f].sum())})
               for f, table in enumerate(tables)]
    return sources[0] if single else sources
