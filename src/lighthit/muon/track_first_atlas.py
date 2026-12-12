r"""The order-1 atlas of the primary muon: rows of a straight track over distance and OM look.

Why
---
Order 1 of the primary muon at an OM is the sum over its straight pieces
(:mod:`lighthit.muon.primary_polyline`), and the route needs it for every
pair of a piece and an OM; one direct integral
(:mod:`lighthit.muon.muon_integral`) per pair costs a full spectral and
angular quadrature. For a piece with :math:`\beta = 1` its order 1 depends
only on the distance :math:`\rho` of the OM from its line, the look of the
OM, the part of the track it covers and the time: the atlas tabulates the
rows of :mod:`lighthit.muon.track_first_primitive` once per medium and OM
response and answers every piece by interpolation. For one 1 TeV row the
atlas reproduces the direct charge within 0.12-0.68 % and the time bins
within 0.81-2.1 % in L1 at three time shifts
(``experiments/ideas/track-first-atlas.toml``).

Notation
--------
=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`\rho,\ r_j`         distance of the OM centre from the   m
                           line; the radius nodes ``radii_m``
:math:`x = u/\rho`         scaled source position               1
                           (``x_edges``)
:math:`y = \tau/\rho`      scaled canonical time                ns/m
                           (``time_over_rho_edges``)
:math:`\hat n = (n_x, n_y, look of the OM in the frame of the   1
n_z)`                      track: :math:`\hat e_\rho` towards
                           the OM, :math:`\hat e_z` along the
                           track
:math:`f_m(\hat n)`        monomial :math:`n_x^{i_m} n_z^{j_m}`, 1
                           :math:`i_m + j_m \le 3`
                           (``powers``)
:math:`\hat n_k`           the ten looks of the rows            1
                           (:func:`orientation_nodes`)
:math:`M_{km}`             :math:`f_m(\hat n_k)`                1
:math:`Q^m_{L,R}(r_j,x)`   charge prefixes of monomial          pe
                           :math:`m` (``charge_left``,
                           ``charge_right``)
:math:`C^m_{L,R}(r_j,x,y)` time-CDF prefixes (``cdf_left``,     pe
                           ``cdf_right``)
:math:`a_j`                all-time charge of the whole row     pe
                           :math:`j` at the look
:math:`w`                  radial weight                        1
:math:`T_0`                ``radial_time_origin_ns``            ns
:math:`c_0'`               :math:`c_0` per metre of the piece   photons nm/m
=========================  ===================================  ==========

Method
------
1. **Looks** (:func:`orientation_nodes`). The acceptance of an OM is a
   polynomial of degree 3 in the cosine of the arriving photon with
   :math:`\hat n`, so order 1 is a polynomial of degree 3 in
   :math:`(n_x, n_y, n_z)`. The track and the OM are mirror symmetric in
   :math:`\hat e_\perp`, which removes the odd powers of :math:`n_y`, and
   :math:`n_y^2 = 1 - n_x^2 - n_z^2` leaves ten monomials
   :math:`f_m = n_x^i n_z^j`, :math:`i + j \le 3`. Ten looks
   :math:`\hat n_k` are chosen among 73 candidates by a QR
   factorisation with column pivoting of the matrix :math:`f_m`, so that
   :math:`M_{km} = f_m(\hat n_k)` is well conditioned.
2. **Rows** (:func:`build_track_first_atlas`): at every :math:`r_j` the
   rows of :func:`lighthit.muon.track_first_primitive.build_track_first_rows`
   for the ten looks, with :math:`u = r_j x` and :math:`\tau = r_j y`; their
   prefixes become the coefficients of the monomials
   (:func:`monomial_coefficients`),

   .. math::
       Q^m = \sum_k (M^{-1})_{mk}\, Q_{\hat n_k},

   and the same for :math:`C`. At any look the row is then
   :math:`Q(\hat n) = \sum_m f_m(\hat n)\, Q^m`, exact for a cubic acceptance.
3. **Query** (:meth:`TrackFirstQueries.query`) of the source
   :math:`[u_1, u_2]` at :math:`\rho`, look :math:`\hat n`, in the time bins
   :math:`\tau`: :math:`x = u/\rho`, :math:`y = \tau/\rho`; the bracket
   :math:`r_j \le \rho \le r_{j+1}`, :math:`w = (\rho - r_j)/(r_{j+1} - r_j)`.
   At each of the two radii, as in a row,

   .. math::
       q_j = \sum_m f_m\, [Q^m_L(r_j, x_2) - Q^m_L(r_j, x_1)], \qquad
       a_j = \sum_m f_m\, Q^m_L(r_j, x_{end}),

   (or the right prefixes, whichever cancel less), linear in :math:`x`
   inside a cell; the bins from :math:`C` linear in :math:`y` at the aligned
   times :math:`y + T_0(1/\rho - 1/r_j)` (the time :math:`\tau + T_0`
   scales with the radius). Between the radii the shape is mixed linearly
   and the scale geometrically:

   .. math::
       q = A\left((1 - w)\frac{q_j}{a_j} + w\frac{q_{j+1}}{a_{j+1}}\right) c_0',
       \qquad A = a_j^{1 - w} a_{j+1}^{w},

   and the bins likewise. A query outside the radii, the cells or the time
   window raises; a negative charge or bin from the signed monomials raises
   too (more than 256 ulp of :math:`a_j`). The caller then computes that
   piece directly.
4. **Many pieces** (:meth:`TrackFirstQueries.query_many`): the same, in the
   compiled kernel :func:`lighthit.muon._atlas_batch_numba.first_bracket`,
   one radial bracket at a time; a piece the scalar query would refuse is
   marked instead. :meth:`TrackFirstQueries.query_charge_many` gives the
   charges alone, without the time CDFs.
5. **Store** (:class:`TrackFirstAtlasStore`): the atlas of the data bundle
   on disk; the charge prefixes are read at once, the time CDFs of a radius
   when a query needs them (two radii resident), every file checked by its
   SHA-256; the optics checked by :mod:`lighthit.muon.optics_contract`.

The rows hold :math:`\beta = 1`, one clock speed :math:`v`, one area and
one spectral rule; slower pieces take the correction of
:mod:`lighthit.muon.first_charge_beta_atlas`. The interpolations in
:math:`x`, :math:`y` and :math:`\rho` are the approximations; the accuracy
is the measurement of Why. Docs: ``docs/muon-primary.md``.
"""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Callable, NamedTuple

import numpy as np
from scipy.linalg import qr

from .optics_contract import PRIMARY_SPECTRAL_ORDER, contract_matches, track_first_optical_contract
from .track_first_primitive import TrackFirstPrimitive, build_track_first_rows, unit_looks

if TYPE_CHECKING:
    from ..prompt import PromptConfig
    from ..transport import TransportKernel

__all__ = ["MONOMIALS", "NEGATIVE_RECONSTRUCTION_ULPS", "NEGATIVE_RECONSTRUCTION_RTOL", "SOURCE_RANGE_ROUNDOFF",
           "OrientationBasis", "AtlasQuery", "ManyQuery", "SourceCells",
           "RadiusBracket", "RadiusMix", "orientation_nodes", "acceptance_features", "example_atlas",
           "checked_source_range", "source_cells", "radius_bracket", "prefix_difference", "radius_mix",
           "monomial_coefficients",
           "TrackFirstQueries", "TrackFirstAtlas", "build_track_first_atlas", "TrackFirstAtlasStore"]

#: Number of monomials :math:`n_x^i n_z^j`, :math:`i + j \le 3` (step 1).
MONOMIALS = 10

#: A charge or a bin reconstructed from the signed monomials is roundoff
#: while it is above :math:`-N\epsilon a_j` (step 3). Not measured: the
#: smallest :math:`N` that refuses no query of the golden routes needs a
#: scan (``docs/muon-primary.md``, "Numbers to measure").
NEGATIVE_RECONSTRUCTION_ULPS = 256

#: :data:`NEGATIVE_RECONSTRUCTION_ULPS` times :math:`\epsilon`, the relative
#: tolerance of a negative charge or bin against :math:`a_j > 0`.
NEGATIVE_RECONSTRUCTION_RTOL = NEGATIVE_RECONSTRUCTION_ULPS * np.finfo(float).eps

#: Roundoff of a scaled source end :math:`x = u/\rho` against the edges of
#: the atlas, relative to :math:`\max(1, |x_{edge}|)` (step 3). Derivation:
#: :math:`u` is a projection :math:`(\mathbf x - \mathbf p)\cdot\hat v`
#: (3 subtractions, 3 products, 2 sums: at most :math:`8\epsilon/2` of
#: :math:`|\mathbf x - \mathbf p|`), the piece end adds :math:`L` (one sum)
#: and the division by :math:`\rho` one rounding: about :math:`5\epsilon`
#: of :math:`\max(|x|, |\mathbf x - \mathbf p|/\rho)`. A piece of the
#: route has :math:`|\mathbf x - \mathbf p|/\rho` within a few times the
#: largest :math:`|x_{edge}|`, so :math:`64\epsilon` covers the roundoff
#: with a margin of about 10; a range beyond it is no roundoff.
SOURCE_RANGE_ROUNDOFF = 64 * np.finfo(float).eps


#: Candidate looks of :func:`orientation_nodes`: :math:`(n_x, n_z)` at the
#: centre and on circles of these radii, at this many azimuths. Any set
#: whose design matrix has rank 10 works; this one gives a condition number
#: below 32 (``tests/test_track_first_atlas.py``). Not scanned: the set
#: with the smallest condition number needs a scan over radii and azimuths
#: (``docs/muon-primary.md``, "Numbers to measure").
CANDIDATE_RADII = (1.0, 0.6, 0.3)
CANDIDATE_AZIMUTHS = 24


class OrientationBasis(NamedTuple):
    r"""The ten looks of the rows and their monomials (step 1).

    Attributes
    ----------
    looks : (10, 3) array
        :math:`\hat n_k`, unit vectors with :math:`n_y \ge 0`.
    powers : (10, 2) int array
        :math:`(i_m, j_m)` of :math:`f_m = n_x^{i_m} n_z^{j_m}`.
    matrix : (10, 10) array
        :math:`M_{km} = f_m(\hat n_k)`.
    """
    looks: np.ndarray
    powers: np.ndarray
    matrix: np.ndarray


class AtlasQuery(NamedTuple):
    """Order 1 of one piece from the atlas (step 3).

    Attributes
    ----------
    charge_pe : float
        All-time charge, pe.
    bins_pe : (M,) array
        Charge in the query bins, pe.
    """
    charge_pe: float
    bins_pe: np.ndarray


class ManyQuery(NamedTuple):
    """Order 1 of many pieces from the atlas (step 4).

    Attributes
    ----------
    charge_pe : (N,) array
        All-time charges, pe; 0 where ``ok`` is False.
    bins_pe : (N, M) array
        Charges in the bins, pe; 0 where ``ok`` is False.
    ok : (N,) bool array
        False for a piece the scalar query would refuse.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    ok: np.ndarray


class SourceCells(NamedTuple):
    r"""Cells and fractions of the two ends of scaled source ranges (step 3).

    Attributes
    ----------
    cells : (2,) or (N, 2) int array
        :math:`i_k`, with :math:`x_{i_k} \le x_k \le x_{i_k + 1}`.
    fractions : (2,) or (N, 2) array
        :math:`f_k = (x_k - x_{i_k})/(x_{i_k + 1} - x_{i_k})`.
    """
    cells: np.ndarray
    fractions: np.ndarray


class RadiusBracket(NamedTuple):
    r"""Radius nodes :math:`r_j \le \rho \le r_{j+1}` and the weight (step 3).

    Attributes
    ----------
    bracket : int or (N,) int array
        :math:`j`.
    weight : float or (N,) array
        :math:`w = (\rho - r_j)/(r_{j+1} - r_j)`.
    """
    bracket: int | np.ndarray
    weight: float | np.ndarray


class RadiusMix(NamedTuple):
    r"""Scale and shape of a value mixed between two radii (step 3).

    Attributes
    ----------
    amplitude : float or array
        :math:`A = a_j^{1 - w} a_{j+1}^w`.
    shape : float or array
        :math:`(1 - w) q_j/a_j + w q_{j+1}/a_{j+1}`.
    """
    amplitude: float | np.ndarray
    shape: float | np.ndarray


def orientation_nodes() -> OrientationBasis:
    r"""Ten looks :math:`\hat n_k` for which :math:`M_{km} = f_m(\hat n_k)` is well conditioned (step 1).

    The candidates are the centre and :data:`CANDIDATE_AZIMUTHS` points on
    each circle of :data:`CANDIDATE_RADII` in :math:`(n_x, n_z)`, with
    :math:`n_y = \sqrt{1 - n_x^2 - n_z^2}`; the first ten pivots of a QR
    factorisation with column pivoting of :math:`f_m(\text{candidate})^T`
    are kept.

    Returns
    -------
    OrientationBasis

    Example
    -------
    >>> basis = orientation_nodes()
    >>> basis.looks.shape, bool(np.linalg.cond(basis.matrix) < 32)
    ((10, 3), True)
    """
    powers = np.array([(i, degree - i) for degree in range(4) for i in range(degree + 1)])
    angles = np.arange(CANDIDATE_AZIMUTHS) * 2 * np.pi / CANDIDATE_AZIMUTHS
    radius_1, radius_2, radius_3 = CANDIDATE_RADII
    x = np.r_[0., radius_1 * np.cos(angles), radius_2 * np.cos(angles), radius_3 * np.cos(angles)]
    z = np.r_[0., radius_1 * np.sin(angles), radius_2 * np.sin(angles), radius_3 * np.sin(angles)]
    candidates = np.column_stack((x, np.sqrt(np.maximum(0., 1 - x * x - z * z)), z))
    design = x[:, None] ** powers[:, 0] * z[:, None] ** powers[:, 1]
    _, _, pivot = qr(design.T, pivoting=True, mode="economic")
    looks = candidates[pivot[:MONOMIALS]]
    matrix = looks[:, 0, None] ** powers[:, 0] * looks[:, 2, None] ** powers[:, 1]
    return OrientationBasis(looks=looks, powers=powers, matrix=matrix)


def acceptance_features(look: np.ndarray, powers: np.ndarray) -> np.ndarray:
    r"""Monomials :math:`f_m(\hat n) = n_x^{i_m} n_z^{j_m}` of one look or of many (step 3).

    Parameters
    ----------
    look : (3,) or (N, 3) array
        Unit looks :math:`\hat n`.
    powers : (10, 2) int array
        :math:`(i_m, j_m)`.

    Returns
    -------
    (10,) or (N, 10) array

    Example
    -------
    >>> acceptance_features(np.array([0.6, 0.0, 0.8]), orientation_nodes().powers)[:3]
    array([1. , 0.8, 0.6])
    """
    return look[..., 0, None] ** powers[:, 0] * look[..., 2, None] ** powers[:, 1]


def checked_source_range(bounds: np.ndarray, edges: np.ndarray) -> np.ndarray:
    r"""Scaled source ranges :math:`[x_1, x_2]` inside the cells, or ``ValueError`` (step 3).

    A range computed as :math:`(x_k\rho)/\rho` may leave the edges by
    roundoff; up to :data:`SOURCE_RANGE_ROUNDOFF` of the edge it is clipped
    to them, beyond it is refused.

    Parameters
    ----------
    bounds : (..., 2) array
        :math:`[x_1, x_2]`.
    edges : (K + 1,) array
        ``x_edges``.

    Returns
    -------
    (..., 2) array
        The ranges clipped to the edges.

    Example
    -------
    >>> checked_source_range(np.array([-1.0, 2.0 + 1e-15]), np.array([-1.0, 0.0, 2.0]))
    array([-1.,  2.])
    """
    low, high = float(edges[0]), float(edges[-1])
    tolerance = SOURCE_RANGE_ROUNDOFF * np.maximum(1., np.abs([low, high]))
    if (not np.isfinite(bounds).all() or np.any(bounds[..., 0] > bounds[..., 1])
            or np.any(bounds[..., 0] < low - tolerance[0])
            or np.any(bounds[..., 1] > high + tolerance[1])):
        raise ValueError("source interval outside atlas")
    return np.clip(bounds, low, high)


def monomial_coefficients(rows: list[TrackFirstPrimitive], basis: OrientationBasis) -> dict:
    r"""Prefixes of the ten looks as monomial coefficients, :math:`Q^m = \sum_k (M^{-1})_{mk} Q_{\hat n_k}` (step 2).

    Parameters
    ----------
    rows : list of TrackFirstPrimitive
        One row per look :math:`\hat n_k`, in the order of ``basis.looks``.
    basis : OrientationBasis

    Returns
    -------
    dict
        ``charge_left``, ``charge_right`` of shape (K + 1, 10) and
        ``cdf_left``, ``cdf_right`` of shape (K + 1, M + 1, 10).

    Example
    -------
    Rows that do not depend on the look give the constant monomial only:

    >>> basis = orientation_nodes()
    >>> row = TrackFirstPrimitive(u_edges_m=np.array([0.0, 1.0]), tau_edges_ns=np.array([0.0, 1.0]),
    ...                           charge_cells=np.array([2.0]), bins_cells=np.array([[1.0]]),
    ...                           speed_m_per_ns=0.3, metadata={})
    >>> coefficients = monomial_coefficients([row] * 10, basis)
    >>> coefficients["charge_left"][-1].round(12) + 0.0
    array([2., 0., 0., 0., 0., 0., 0., 0., 0., 0.])
    """
    inverse = np.linalg.inv(basis.matrix)
    result = {}
    for name in ("charge_left", "charge_right", "cdf_left", "cdf_right"):
        values = np.stack([getattr(row, name) for row in rows])
        result[name] = np.moveaxis(np.tensordot(inverse, values, axes=(1, 0)), 0, -1)
    return result


def source_cells(edges: np.ndarray, bounds: np.ndarray) -> SourceCells:
    r"""Cells :math:`i_k` and fractions :math:`f_k` of the ends :math:`x_1, x_2` (step 3).

    Parameters
    ----------
    edges : (K + 1,) array
        :math:`x` edges.
    bounds : (2,) or (N, 2) array
        :math:`[x_1, x_2]` inside the edges (:func:`checked_source_range`).

    Returns
    -------
    SourceCells

    Example
    -------
    >>> source_cells(np.array([0.0, 1.0, 3.0]), np.array([0.5, 2.0]))
    SourceCells(cells=array([0, 1]), fractions=array([0.5, 0.5]))
    """
    cells = np.clip(np.searchsorted(edges, bounds, side="right") - 1, 0, len(edges) - 2)
    fractions = (bounds - edges[cells]) / (edges[cells + 1] - edges[cells])
    return SourceCells(cells=cells, fractions=fractions)


def radius_bracket(radii_m: np.ndarray, rho_m: float | np.ndarray) -> RadiusBracket:
    r"""The bracket :math:`r_j \le \rho \le r_{j+1}` and :math:`w = (\rho - r_j)/(r_{j+1} - r_j)` (step 3).

    Parameters
    ----------
    radii_m : (R,) array
        :math:`r_j`, m.
    rho_m : float or (N,) array
        :math:`\rho` within the radii, m.

    Returns
    -------
    RadiusBracket

    Example
    -------
    >>> radius_bracket(np.array([1.0, 2.0, 4.0]), 3.0)
    RadiusBracket(bracket=1, weight=0.5)
    """
    bracket = np.clip(np.searchsorted(radii_m, rho_m, side="right") - 1, 0, len(radii_m) - 2)
    if np.ndim(bracket) == 0:
        bracket = int(bracket)
    weight = (rho_m - radii_m[bracket]) / (radii_m[bracket + 1] - radii_m[bracket])
    return RadiusBracket(bracket=bracket, weight=float(weight) if np.ndim(weight) == 0 else weight)


def prefix_difference(left: np.ndarray, right: np.ndarray, *, radius: int | np.ndarray, ends: SourceCells,
                      features: np.ndarray) -> np.ndarray:
    r"""Prefix difference over :math:`[x_1, x_2]` at one radius, from the left or the right prefixes (step 3).

    At each end :math:`k`, linear in :math:`x` inside the cell and
    contracted with the monomials,

    .. math::
        P(x_k) = \sum_m f_m \big((1 - f_k) P^m_{j, i_k} + f_k P^m_{j, i_k + 1}\big),

    and of the two differences the one that cancels less,

    .. math::
        q_j = \begin{cases} L(x_2) - L(x_1), & |L(x_1)| + |L(x_2)| \le |R(x_1)| + |R(x_2)|, \\
              R(x_1) - R(x_2), & \text{else.} \end{cases}

    Parameters
    ----------
    left, right : arrays
        Prefixes :math:`L, R` indexed ``[j][i]``: of shape (R, K + 1, 10) for
        the charge, (R, K + 1, M + 1, 10) for the time CDFs.
    radius : int or (N,) int array
        :math:`j`; an array only with ``features`` of shape (N, 10).
    ends : SourceCells
        :math:`i_k, f_k` of the two ends, (2,) or (N, 2).
    features : (10,) or (N, 10) array
        :math:`f_m(\hat n)`.

    Returns
    -------
    array
        :math:`q_j`: a scalar or (M + 1,) for one look, (N,) for many.

    Example
    -------
    Prefixes of the constant monomial only, 0, 2, 3 at the edges:

    >>> left = np.zeros((1, 3, 10)); left[0, :, 0] = [0.0, 2.0, 3.0]
    >>> right = np.zeros((1, 3, 10)); right[0, :, 0] = [3.0, 1.0, 0.0]
    >>> ends = SourceCells(cells=np.array([0, 1]), fractions=np.array([0.5, 0.5]))
    >>> float(prefix_difference(left, right, radius=0, ends=ends, features=np.eye(10)[0]))
    1.5
    """
    def at_end(prefix: np.ndarray, k: int) -> np.ndarray:
        """P(x_k), linear in x inside the cell."""
        if features.ndim == 1:
            i = ends.cells[k]
            f = ends.fractions[k]
            return ((1 - f) * prefix[radius][i] + f * prefix[radius][i + 1]) @ features
        i = ends.cells[:, k]
        f = ends.fractions[:, k, None]
        values = (1 - f) * prefix[radius, i] + f * prefix[radius, i + 1]
        return np.einsum("ij,ij->i", values, features)

    left_low, left_high = at_end(left, 0), at_end(left, 1)
    right_low, right_high = at_end(right, 0), at_end(right, 1)
    return np.where(abs(left_low) + abs(left_high) <= abs(right_low) + abs(right_high),
                    left_high - left_low, right_low - right_high)


def radius_mix(weight: float | np.ndarray, value_low: float | np.ndarray, total_low: float | np.ndarray,
               value_high: float | np.ndarray, total_high: float | np.ndarray) -> RadiusMix:
    r"""Scale mixed geometrically and shape linearly between the radii :math:`r_j, r_{j+1}` (step 3).

    .. math::
        A = \exp\big((1 - w)\ln a_j + w \ln a_{j+1}\big), \qquad
        S = (1 - w)\frac{q_j}{a_j} + w\frac{q_{j+1}}{a_{j+1}};

    the value at :math:`\rho` is :math:`A S`.

    Parameters
    ----------
    weight : float or (N,) array
        :math:`w`.
    value_low, value_high : float or arrays
        :math:`q_j, q_{j+1}` (a charge or bins).
    total_low, total_high : float or arrays
        :math:`a_j, a_{j+1} > 0`.

    Returns
    -------
    RadiusMix

    Example
    -------
    >>> mix = radius_mix(0.5, 1.0, 2.0, 4.0, 8.0)
    >>> float(mix.amplitude), float(mix.shape)
    (4.0, 0.5)
    """
    amplitude = np.exp((1 - weight) * np.log(total_low) + weight * np.log(total_high))
    shape = (1 - weight) * value_low / total_low + weight * value_high / total_high
    return RadiusMix(amplitude=amplitude, shape=shape)


class TrackFirstQueries:
    r"""Queries of the atlas, shared by :class:`TrackFirstAtlas` and :class:`TrackFirstAtlasStore` (steps 3-4).

    A subclass provides ``radii_m``, ``x_edges``, ``time_over_rho_edges``,
    ``powers``, ``metadata`` and the prefixes ``charge_left[j]``,
    ``charge_right[j]`` (shape (K + 1, 10)), ``cdf_left[j]``,
    ``cdf_right[j]`` (shape (K + 1, M + 1, 10)) of every radius :math:`j`.
    """

    def query(self, rho_m: float, orientation: np.ndarray, u_low_m: float, u_high_m: float,
              tau_edges_ns: np.ndarray, *, coefficient0_per_m: float = 1.,
              radial_time_origin_ns: float = 0.) -> AtlasQuery:
        r"""Order 1 of the source :math:`[u_1, u_2]` at :math:`\rho` in canonical time bins (step 3).

        Parameters
        ----------
        rho_m : float
            :math:`\rho`, within ``radii_m``, m.
        orientation : (3,) array
            Unit look :math:`\hat n` in the frame of the track.
        u_low_m, u_high_m : float
            :math:`u_1 \le u_2`, m.
        tau_edges_ns : (M' + 1,) array
            Bin edges in :math:`\tau`, ns.
        coefficient0_per_m : float
            :math:`c_0'`, photons nm per m.
        radial_time_origin_ns : float
            :math:`T_0`, ns.

        Returns
        -------
        AtlasQuery

        Example
        -------
        See :class:`TrackFirstAtlas`.
        """
        rho = float(rho_m)
        look = np.asarray(orientation, float)
        density = float(coefficient0_per_m)
        if not np.isfinite(radial_time_origin_ns):
            raise ValueError("finite radial time origin required")
        if (not np.isfinite([rho, density]).all() or density < 0 or rho < self.radii_m[0]
                or rho > self.radii_m[-1] or look.shape != (3,) or not np.isfinite(look).all()
                or not unit_looks(look)):
            raise ValueError("invalid rho/orientation/density or radius outside atlas")
        # x = u/rho, y = tau/rho
        bounds = np.array([u_low_m, u_high_m], float) / rho
        time = np.asarray(tau_edges_ns, float) / rho
        bounds = checked_source_range(bounds, self.x_edges)
        causal = self.metadata.get("causal_zero_before_tau0", False)
        if (time.ndim != 1 or len(time) < 2 or not np.isfinite(time).all() or np.any(np.diff(time) <= 0)
                or (time[0] < self.time_over_rho_edges[0] and not (causal and self.time_over_rho_edges[0] <= 0))
                or time[-1] > self.time_over_rho_edges[-1]):
            raise ValueError("time edges outside atlas")
        features = acceptance_features(look, self.powers)
        ends = source_cells(self.x_edges, bounds)
        bracket = radius_bracket(self.radii_m, rho)

        def at_radius(j: int) -> tuple[float, np.ndarray, float]:
            """q_j, the bins and a_j at the radius node j."""
            q = float(prefix_difference(self.charge_left, self.charge_right, radius=j, ends=ends,
                                        features=features))
            cdf = prefix_difference(self.cdf_left, self.cdf_right, radius=j, ends=ends, features=features)
            # aligned time y + T_0 (1/rho - 1/r_j)
            aligned_time = time + float(radial_time_origin_ns) * (1 / rho - 1 / self.radii_m[j])
            if aligned_time[-1] > self.time_over_rho_edges[-1]:
                raise ValueError("aligned time edges outside atlas")
            if aligned_time[0] < self.time_over_rho_edges[0] and not causal:
                raise ValueError("aligned time edges outside atlas")
            bins = np.diff(np.interp(aligned_time, self.time_over_rho_edges, cdf))
            total = float(self.charge_left[j][-1] @ features)
            if total <= 0:
                raise ValueError("angular reconstruction produced a negative physical response; refine/fallback")
            tolerance = NEGATIVE_RECONSTRUCTION_RTOL * total
            if q < -tolerance or np.min(bins) < -tolerance:
                raise ValueError("angular reconstruction produced a negative physical response; refine/fallback")
            # only roundoff reaches these clips
            return max(q, 0.), np.maximum(bins, 0.), total

        # A = a_j^(1-w) a_{j+1}^w; shapes mixed linearly
        q0, bins0, total0 = at_radius(bracket.bracket)
        q1, bins1, total1 = at_radius(bracket.bracket + 1)
        charge = radius_mix(bracket.weight, q0, total0, q1, total1)
        bins = radius_mix(bracket.weight, bins0, total0, bins1, total1)
        return AtlasQuery(charge_pe=float(charge.amplitude * charge.shape * density),
                          bins_pe=bins.amplitude * bins.shape * density)

    def query_many(self, rho_m: np.ndarray, orientation: np.ndarray, u_low_m: np.ndarray, u_high_m: np.ndarray,
                   edges_ns: np.ndarray, shift_ns: np.ndarray, *, coefficient0_per_m: np.ndarray = 1.,
                   radial_time_origin_ns: float = 0.) -> ManyQuery:
        r""":meth:`query` of N pieces with the time edges ``edges_ns - shift_ns`` (step 4).

        The time CDFs of a radius are read once per radial bracket.

        Parameters
        ----------
        rho_m : (N,) array
            :math:`\rho`, m.
        orientation : (N, 3) array
            Unit looks.
        u_low_m, u_high_m : (N,) arrays or floats
            :math:`u_1, u_2`, m.
        edges_ns : (M + 1,) array
            Common bin edges, ns.
        shift_ns : (N,) array or float
            Shift of every piece: its bins are ``edges_ns - shift_ns`` in :math:`\tau`, ns.
        coefficient0_per_m : (N,) array or float
            :math:`c_0'`, photons nm per m.
        radial_time_origin_ns : float
            :math:`T_0`, ns.

        Returns
        -------
        ManyQuery

        Example
        -------
        See :class:`TrackFirstAtlas`.
        """
        from ._atlas_batch_numba import first_bracket
        rho = np.ascontiguousarray(rho_m, float)
        look = np.ascontiguousarray(orientation, float)
        if rho.ndim != 1 or look.shape != (len(rho), 3):
            raise ValueError("rho[N], orientations[N,3] required")
        n = len(rho)
        edges = np.ascontiguousarray(edges_ns, float)
        if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError("increasing finite time edges required")
        if not np.isfinite(radial_time_origin_ns):
            raise ValueError("finite radial time origin required")
        low = np.ascontiguousarray(np.broadcast_to(np.asarray(u_low_m, float), (n,)))
        high = np.ascontiguousarray(np.broadcast_to(np.asarray(u_high_m, float), (n,)))
        shift = np.ascontiguousarray(np.broadcast_to(np.asarray(shift_ns, float), (n,)))
        density = np.ascontiguousarray(np.broadcast_to(np.asarray(coefficient0_per_m, float), (n,)))
        q = np.zeros(n)
        bins = np.zeros((n, len(edges) - 1))
        ok = np.zeros(n, bool)
        accepted = (np.isfinite(rho) & np.isfinite(density) & (density >= 0) & (rho >= self.radii_m[0])
                    & (rho <= self.radii_m[-1]) & np.isfinite(look).all(1) & np.isfinite(shift))
        accepted[accepted] &= unit_looks(look[accepted])
        bracket = np.clip(np.searchsorted(self.radii_m, rho, side="right") - 1, 0, len(self.radii_m) - 2)
        causal = bool(self.metadata.get("causal_zero_before_tau0", False))
        powers = np.ascontiguousarray(self.powers, np.int64)
        charge_left = np.ascontiguousarray(self.charge_left, float)
        charge_right = np.ascontiguousarray(self.charge_right, float)
        for j in np.unique(bracket[accepted]):
            rows = np.flatnonzero(accepted & (bracket == j))
            part_q = np.zeros(len(rows))
            part_bins = np.zeros((len(rows), len(edges) - 1))
            part_ok = np.zeros(len(rows), bool)
            first_bracket(
                rho=rho[rows], look=look[rows], lo=low[rows], hi=high[rows], shift=shift[rows],
                density=density[rows], edges=edges, x_edges=np.ascontiguousarray(self.x_edges, float),
                t_edges=np.ascontiguousarray(self.time_over_rho_edges, float),
                radii=np.ascontiguousarray(self.radii_m, float), powers=powers, charge_left=charge_left,
                charge_right=charge_right, cdf_left0=np.ascontiguousarray(self.cdf_left[j], float),
                cdf_right0=np.ascontiguousarray(self.cdf_right[j], float),
                cdf_left1=np.ascontiguousarray(self.cdf_left[j + 1], float),
                cdf_right1=np.ascontiguousarray(self.cdf_right[j + 1], float), j0=int(j),
                radial_origin=float(radial_time_origin_ns), causal_zero=causal, q_out=part_q, bins_out=part_bins,
                ok_out=part_ok)
            q[rows] = part_q
            bins[rows] = part_bins
            ok[rows] = part_ok
        return ManyQuery(charge_pe=q, bins_pe=bins, ok=ok)

    def query_charge(self, rho_m: float, orientation: np.ndarray, u_low_m: float, u_high_m: float, *,
                     coefficient0_per_m: float = 1.) -> float:
        r"""All-time charge of the source :math:`[u_1, u_2]` at :math:`\rho`, without the time CDFs (step 3).

        Parameters
        ----------
        rho_m : float
            :math:`\rho`, m.
        orientation : (3,) array
            Unit look.
        u_low_m, u_high_m : float
            :math:`u_1 \le u_2`, m.
        coefficient0_per_m : float
            :math:`c_0'`, photons nm per m.

        Returns
        -------
        float
            :math:`q`, pe.

        Example
        -------
        See :class:`TrackFirstAtlas`.
        """
        rho = float(rho_m)
        look = np.asarray(orientation, float)
        density = float(coefficient0_per_m)
        if (not np.isfinite([rho, density]).all() or density < 0 or rho < self.radii_m[0]
                or rho > self.radii_m[-1] or look.shape != (3,) or not np.isfinite(look).all()
                or not unit_looks(look)):
            raise ValueError("invalid rho/orientation/density or radius outside atlas")
        bounds = np.array([u_low_m, u_high_m], float) / rho
        bounds = checked_source_range(bounds, self.x_edges)
        features = acceptance_features(look, self.powers)
        ends = source_cells(self.x_edges, bounds)
        bracket = radius_bracket(self.radii_m, rho)

        def at_radius(j: int) -> tuple[float, float]:
            """q_j and a_j at the radius node j."""
            q = prefix_difference(self.charge_left, self.charge_right, radius=j, ends=ends, features=features)
            total = float(self.charge_left[j][-1] @ features)
            if total <= 0 or q < -NEGATIVE_RECONSTRUCTION_RTOL * total:
                raise ValueError("angular reconstruction produced a negative physical charge")
            return max(float(q), 0.), total

        q0, total0 = at_radius(bracket.bracket)
        q1, total1 = at_radius(bracket.bracket + 1)
        charge = radius_mix(bracket.weight, q0, total0, q1, total1)
        return float(density * charge.amplitude * charge.shape)

    def query_charge_many(self, rho_m: np.ndarray, orientation: np.ndarray, u_low_m: np.ndarray,
                          u_high_m: np.ndarray, *, coefficient0_per_m: np.ndarray = 1.) -> np.ndarray:
        """:meth:`query_charge` of N pieces at once (step 4).

        Parameters
        ----------
        rho_m : (N,) array
            :math:`\\rho`, m.
        orientation : (N, 3) array
            Unit looks.
        u_low_m, u_high_m : (N,) arrays or floats
            :math:`u_1, u_2`, m.
        coefficient0_per_m : (N,) array or float
            :math:`c_0'`, photons nm per m.

        Returns
        -------
        (N,) array
            Charges, pe.

        Example
        -------
        See :class:`TrackFirstAtlas`.
        """
        rho = np.asarray(rho_m, float)
        look = np.asarray(orientation, float)
        if rho.ndim != 1 or look.shape != (len(rho), 3):
            raise ValueError("rho[N], orientations[N,3] required")
        n = len(rho)
        low = np.broadcast_to(np.asarray(u_low_m, float), (n,))
        high = np.broadcast_to(np.asarray(u_high_m, float), (n,))
        density = np.broadcast_to(np.asarray(coefficient0_per_m, float), (n,))
        if (not np.isfinite(rho).all() or not np.isfinite(look).all() or not np.isfinite(density).all()
                or np.any(density < 0) or np.any(rho < self.radii_m[0]) or np.any(rho > self.radii_m[-1])
                or not np.all(unit_looks(look))):
            raise ValueError("invalid rho/orientation/density or radius outside atlas")
        bounds = np.column_stack((low, high)) / rho[:, None]
        bounds = checked_source_range(bounds, self.x_edges)
        features = acceptance_features(look, self.powers)
        ends = source_cells(self.x_edges, bounds)
        bracket = radius_bracket(self.radii_m, rho)

        def at_radius(j: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """q_j and a_j of every piece at its radius node j."""
            q = prefix_difference(self.charge_left, self.charge_right, radius=j, ends=ends, features=features)
            total = np.einsum("ij,ij->i", self.charge_left[j, -1], features)
            if np.any(total <= 0) or np.any(q < -NEGATIVE_RECONSTRUCTION_RTOL * total):
                raise ValueError("angular reconstruction produced a negative physical charge")
            return np.maximum(q, 0.), total

        q0, total0 = at_radius(bracket.bracket)
        q1, total1 = at_radius(bracket.bracket + 1)
        charge = radius_mix(bracket.weight, q0, total0, q1, total1)
        return density * charge.amplitude * charge.shape


@dataclass(frozen=True)
class TrackFirstAtlas(TrackFirstQueries):
    r"""The order-1 atlas in memory: monomial prefixes over radius, :math:`x` and :math:`y` (step 2).

    Attributes
    ----------
    radii_m : (R,) array
        :math:`r_j`, increasing, positive, m.
    x_edges : (K + 1,) array
        :math:`x` edges.
    time_over_rho_edges : (M + 1,) array
        :math:`y` edges, ns/m.
    powers : (10, 2) int array
        Those of :func:`orientation_nodes`.
    charge_left, charge_right : (R, K + 1, 10) arrays
        :math:`Q^m_{L,R}`, pe.
    cdf_left, cdf_right : (R, K + 1, M + 1, 10) arrays
        :math:`C^m_{L,R}`, pe.
    metadata : dict
        ``beta``, ``speed_m_per_ns`` and how it was built;
        ``causal_zero_before_tau0`` allows edges before the first :math:`y`
        when it is :math:`\le 0` (no light before :math:`\tau = 0`).

    Example
    -------
    A toy atlas whose charge grows linearly in :math:`x` and does not
    depend on the look (:func:`example_atlas`):

    >>> atlas = example_atlas()
    >>> look = np.array([0.0, 0.0, 1.0])
    >>> atlas.query_charge(rho_m=3.0, orientation=look, u_low_m=-3.0, u_high_m=3.0)
    2.0
    >>> atlas.query(rho_m=3.0, orientation=look, u_low_m=-3.0, u_high_m=3.0, tau_edges_ns=np.array([0.0, 3.0, 6.0]))
    AtlasQuery(charge_pe=2.0, bins_pe=array([1., 1.]))
    >>> atlas.query_many(rho_m=np.array([3.0]), orientation=look[None], u_low_m=-3.0, u_high_m=3.0,
    ...                  edges_ns=np.array([0.0, 3.0, 6.0]), shift_ns=0.0).bins_pe
    array([[1., 1.]])
    """
    radii_m: np.ndarray
    x_edges: np.ndarray
    time_over_rho_edges: np.ndarray
    powers: np.ndarray
    charge_left: np.ndarray
    charge_right: np.ndarray
    cdf_left: np.ndarray
    cdf_right: np.ndarray
    metadata: dict

    def __post_init__(self) -> None:
        r, x, t = map(np.asarray, (self.radii_m, self.x_edges, self.time_over_rho_edges))
        for axis in (r, x, t):
            if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
                raise ValueError("atlas axes must be increasing finite vectors")
        if r[0] <= 0:
            raise ValueError("radii must be positive")
        charge_shape = (len(r), len(x), MONOMIALS)
        cdf_shape = (len(r), len(x), len(t), MONOMIALS)
        for name, shape in [("charge_left", charge_shape), ("charge_right", charge_shape),
                            ("cdf_left", cdf_shape), ("cdf_right", cdf_shape)]:
            values = np.asarray(getattr(self, name))
            if values.shape != shape or not np.isfinite(values).all():
                raise ValueError("invalid angular coefficient array " + name)
        if not np.array_equal(self.powers, orientation_nodes().powers):
            raise ValueError("unsupported orientation basis")

    def save(self, path: str | Path) -> None:
        """Write the tables and the metadata into one ``.npz`` file.

        Parameters
        ----------
        path : str or Path

        Returns
        -------
        None

        Example
        -------
        :meth:`load` reads it back (``tests/test_track_first_atlas.py``).
        """
        np.savez_compressed(path, **{key: value for key, value in vars(self).items() if key != "metadata"},
                            metadata=json.dumps(self.metadata))

    @classmethod
    def load(cls, path: str | Path) -> TrackFirstAtlas:
        """Read an atlas written by :meth:`save`.

        Parameters
        ----------
        path : str or Path

        Returns
        -------
        TrackFirstAtlas

        Example
        -------
        See :meth:`save`.
        """
        with np.load(path, allow_pickle=False) as data:
            values = {key: data[key] for key in data.files if key != "metadata"}
            return cls(**values, metadata=json.loads(str(data["metadata"])))


def example_atlas() -> TrackFirstAtlas:
    r"""A toy atlas for the examples: two radii, two cells, two time bins, light only in the constant monomial.

    The charge prefix grows linearly in :math:`x` from 0 to 4 and the time
    CDF linearly in :math:`y`; the response does not depend on the look.

    Returns
    -------
    TrackFirstAtlas

    Example
    -------
    >>> example_atlas().charge_left.shape
    (2, 3, 10)
    """
    powers = orientation_nodes().powers
    x = np.array([-2.0, 0.0, 2.0])
    charge = np.zeros((2, 3, MONOMIALS))
    charge[:, :, 0] = x + 2
    cdf = charge[:, :, None, :] * np.array([0.0, 0.5, 1.0])[None, None, :, None]
    return TrackFirstAtlas(radii_m=np.array([2.0, 4.0]), x_edges=x, time_over_rho_edges=np.array([0.0, 1.0, 2.0]),
                           powers=powers, charge_left=charge, charge_right=charge[:, -1:] - charge,
                           cdf_left=cdf, cdf_right=cdf[:, -1:] - cdf, metadata={"beta": 1.0})


def build_track_first_atlas(kernel: TransportKernel, *, radii_m: np.ndarray, x_edges: np.ndarray,
                            time_over_rho_edges: np.ndarray, beta: float, speed_m_per_ns: float,
                            spectral_order: int = PRIMARY_SPECTRAL_ORDER,
                            prompt_config: PromptConfig | None = None,
                            progress: Callable[[dict], None] | None = None) -> TrackFirstAtlas:
    r"""The atlas of a kernel's optics: ten rows at every radius node, as monomials (steps 1-2).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Medium and OM response; the acceptance of degree :math:`\le 3`.
    radii_m : (R,) array
        :math:`r_j`, m.
    x_edges : (K + 1,) array
        :math:`x` edges; the cells of radius :math:`j` are :math:`r_j x`.
    time_over_rho_edges : (M + 1,) array
        :math:`y` edges, the first :math:`\le 0`, ns/m.
    beta : float
        :math:`\beta` of the rows.
    speed_m_per_ns : float
        :math:`v`, m/ns.
    spectral_order : int
        :math:`p` of the spectral rule.
    prompt_config : lighthit.prompt.PromptConfig, optional
        Settings of order 1 of the rows.
    progress : callable, optional
        Called with a dict per radius (``rho_m``, build times).

    Returns
    -------
    TrackFirstAtlas
        ``metadata`` records the optics, the grid and the build times.

    Notes
    -----
    The data bundle's atlas is built by ``tools/tables/build_track_first_atlas.py``
    with the same rows and :func:`monomial_coefficients`, radius by radius
    into the files of :class:`TrackFirstAtlasStore`.

    Example
    -------
    Two radii, two cells, on the example kernel (a few seconds):

    >>> from lighthit.constants import C_VACUUM_M_PER_NS
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
    >>> kernel.detector.spectral_efficiency.wavelength_knots_nm = np.empty(0)
    >>> atlas = build_track_first_atlas(kernel, radii_m=[3.0, 4.0], x_edges=[-1.0, 0.0, 1.0],
    ...                                 time_over_rho_edges=np.arange(0.0, 21.0, 2.0), beta=1.0,
    ...                                 speed_m_per_ns=C_VACUUM_M_PER_NS)
    >>> atlas.charge_left.shape, atlas.cdf_left.shape
    ((2, 3, 10), (2, 3, 11, 10))
    """
    alpha = np.asarray(kernel.acceptance()["alpha"])
    if len(alpha) > 4:
        raise ValueError("ten-component atlas requires acceptance degree <=3")
    radii = np.asarray(radii_m, float)
    x = np.asarray(x_edges, float)
    t = np.asarray(time_over_rho_edges, float)
    if radii.ndim != 1 or len(radii) < 2 or np.any(np.diff(radii) <= 0) or radii[0] <= 0:
        raise ValueError("increasing radius axis required")

    # 1. the ten looks
    basis = orientation_nodes()
    tables = {name: [] for name in ("charge_left", "charge_right", "cdf_left", "cdf_right")}
    per_radius = []
    began, cpu = perf_counter(), process_time()

    # 2. rows at every radius, as monomial coefficients
    for radius in radii:
        rows = build_track_first_rows(kernel, rho_m=radius, orientations=basis.looks, beta=beta,
                                      speed_m_per_ns=speed_m_per_ns, u_edges_m=radius * x,
                                      tau_edges_ns=radius * t, spectral_order=spectral_order,
                                      prompt_config=prompt_config)
        for name, value in monomial_coefficients(rows, basis).items():
            tables[name].append(value)
        info = dict(rho_m=float(radius), build_cpu_s=rows[0].metadata["build_cpu_s"],
                    build_wall_s=rows[0].metadata["build_wall_s"])
        per_radius.append(info)
        if progress is not None:
            progress(info)
    metadata = dict(
        format_version=1, beta=float(beta), speed_m_per_ns=float(speed_m_per_ns), acceptance_alpha=alpha.tolist(),
        effective_area_m2=float(kernel.detector.effective_area_m2[0]), spectral_order=spectral_order,
        spectral_nodes=rows[0].metadata["spectral_nodes"], orientation_nodes=basis.looks.tolist(),
        orientation_condition_number=float(np.linalg.cond(basis.matrix)),
        radius_interpolation="positive normalized CDF mix with log global amplitude",
        source_and_time_variables=["u/rho", "tau/rho"], build_wall_s=perf_counter() - began,
        build_cpu_s=process_time() - cpu, per_radius=per_radius,
        optical_tables=dict(wavelength_nm=kernel.medium.wavelength_nm.tolist(),
                            absorption_per_m=kernel.medium.absorption_per_m.tolist(),
                            scattering_per_m=kernel.medium.scattering_per_m.tolist(),
                            phase_index=kernel.medium.phase_index.tolist(),
                            group_index=kernel.medium.group_index.tolist(), g=float(kernel.medium.g)),
        certified_accuracy=False)
    metadata["receiver_contract"] = kernel._receiver_contract()
    return TrackFirstAtlas(radii_m=radii, x_edges=x, time_over_rho_edges=t, powers=basis.powers,
                           charge_left=np.array(tables["charge_left"]), charge_right=np.array(tables["charge_right"]),
                           cdf_left=np.array(tables["cdf_left"]), cdf_right=np.array(tables["cdf_right"]),
                           metadata=metadata)


class LazyTimeRows:
    """Time-CDF prefixes of a store, indexed by radius and read on first use (step 5).

    ``rows[j]`` is the (K + 1, M + 1, 10) table ``name`` of radius ``j``.

    Example
    -------
    See :class:`TrackFirstAtlasStore`.
    """

    def __init__(self, store: TrackFirstAtlasStore, name: str) -> None:
        self.store = store
        self.name = name

    def __getitem__(self, j: int) -> np.ndarray:
        """Table ``name`` of the radius ``j``."""
        return self.store.time_row(int(j))[self.name]


class TrackFirstAtlasStore(TrackFirstQueries):
    """The order-1 atlas of the data bundle on disk (step 5).

    The directory holds ``manifest.json`` (``status == "complete"``, the
    grid, ``physics`` with the optics and their fingerprint), one file of
    all charge prefixes and one file of time-CDF prefixes per radius, each
    with its SHA-256. The charge prefixes are read at once, the time rows
    on first use, at most ``max_resident_rows`` at a time (least recently
    used first out); a charge query reads no time row.

    Attributes
    ----------
    directory : Path
    manifest : dict
    metadata : dict
        ``manifest["physics"]``.
    radii_m, x_edges, time_over_rho_edges, powers
        The grid, as in :class:`TrackFirstAtlas`.
    charge_left, charge_right : (R, K + 1, 10) arrays
    cdf_left, cdf_right : LazyTimeRows
    time_row_loads : int
        Number of time rows read so far.

    Example
    -------
    >>> import os
    >>> data = os.environ.get("LIGHTHIT_DATA")
    >>> store = TrackFirstAtlasStore(Path(data) / "tables" / "muon" / "q1-atlas") if data else None
    >>> store is None or store.charge_left.shape[-1] == MONOMIALS
    True
    """

    def __init__(self, directory: str | Path, *, max_resident_rows: int = 2) -> None:
        if max_resident_rows < 2:
            raise ValueError("at least two radial rows must fit")
        self.directory = Path(directory)
        self.manifest = json.loads((self.directory / "manifest.json").read_text())
        if self.manifest.get("status") != "complete":
            raise ValueError("atlas build incomplete")
        self.metadata = self.manifest["physics"]
        self.max_resident_rows = int(max_resident_rows)
        self._rows = OrderedDict()
        self.time_row_loads = 0
        self.radii_m = np.asarray(self.manifest["radii_m"], float)
        self.x_edges = np.asarray(self.manifest["x_edges"], float)
        self.time_over_rho_edges = np.asarray(self.manifest["time_over_rho_edges"], float)
        self.powers = np.asarray(self.manifest["powers"], int)
        path = self.directory / self.manifest["charge_file"]["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != self.manifest["charge_file"]["sha256"]:
            raise ValueError("charge cache checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            self.charge_left = data["charge_left"]
            self.charge_right = data["charge_right"]
        expected = (len(self.radii_m), len(self.x_edges), MONOMIALS)
        if self.charge_left.shape != expected or self.charge_right.shape != expected:
            raise ValueError("invalid charge cache dimensions")
        self.cdf_left = LazyTimeRows(self, "cdf_left")
        self.cdf_right = LazyTimeRows(self, "cdf_right")

    def time_row(self, j: int) -> dict:
        """The time-CDF prefixes of radius ``j``, read and checked on first use.

        Parameters
        ----------
        j : int
            Radius node.

        Returns
        -------
        dict
            ``cdf_left``, ``cdf_right``: (K + 1, M + 1, 10) arrays.

        Example
        -------
        See :class:`TrackFirstAtlasStore`.
        """
        if j in self._rows:
            self._rows.move_to_end(j)
            return self._rows[j]
        record = self.manifest["rows"][j]
        path = self.directory / record["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]:
            raise ValueError("time row checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            row = {key: data[key] for key in ("cdf_left", "cdf_right")}
        expected = (len(self.x_edges), len(self.time_over_rho_edges), MONOMIALS)
        if any(table.shape != expected or not np.isfinite(table).all() for table in row.values()):
            raise ValueError("invalid time row dimensions or nonfinite data")
        self._rows[j] = row
        self.time_row_loads += 1
        while len(self._rows) > self.max_resident_rows:
            self._rows.popitem(last=False)
        return row

    def validate_kernel(self, kernel: TransportKernel) -> bool:
        """Refuse a kernel with other optics, efficiency, acceptance or OM area.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel

        Returns
        -------
        bool
            True; raises ``ValueError`` otherwise.

        Example
        -------
        See :class:`TrackFirstAtlasStore`.
        """
        values, _ = track_first_optical_contract(kernel, spectral_order=self.metadata["spectral_order"])
        if not contract_matches(values, self.metadata, self.metadata.get("optical_fingerprint"), allow_nan=False):
            raise ValueError("optical/QE/acceptance contract does not match atlas")
        if not np.all(np.asarray(kernel.detector.effective_area_m2) == self.metadata["effective_area_m2"]):
            raise ValueError("atlas requires matching area for every supplied OM")
        return True

    @property
    def resident_bytes(self) -> int:
        """Memory of the charge prefixes and the resident time rows, bytes."""
        return (self.charge_left.nbytes + self.charge_right.nbytes
                + sum(table.nbytes for row in self._rows.values() for table in row.values()))
