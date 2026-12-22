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
================================  =======================================  ==========
symbol                            name in the code                         unit
================================  =======================================  ==========
:math:`\rho,\ r_j`                distance of the OM centre from the       m
                                  line; the radius nodes ``radii_m``
:math:`u`                         position of the emitter before           m
                                  the foot of the perpendicular from
                                  the OM, at :math:`(0, 0, -u)`
                                  (``u_low_m``, ``u_high_m``)
:math:`\tau`                      canonical time: the emitter at           ns
                                  :math:`u` emits at :math:`-u/v`
                                  (``tau_edges_ns``)
:math:`\beta, v`                  speed of the piece in units of c         1, m/ns
                                  (1 in the rows), emission clock
                                  speed (``speed_m_per_ns``)
:math:`\hat e_\perp`              :math:`\hat e_z \times \hat e_\rho`,     1
                                  normal to the plane of track and OM
:math:`x = u/\rho`                scaled source position                   1
                                  (``x_edges``)
:math:`y = \tau/\rho`             scaled canonical time                    ns/m
                                  (``time_over_rho_edges``)
:math:`\hat n = (n_x, n_y, n_z)`  look of the OM in the frame of the       1
                                  track: :math:`\hat e_\rho` towards
                                  the OM, :math:`\hat e_z` along the
                                  track
:math:`f_m(\hat n)`               monomial :math:`n_x^{i_m} n_z^{j_m}`, 1
                                  :math:`i_m + j_m \le 3`
                                  (``powers``)
:math:`\hat n_k`                  the ten looks of the rows                1
                                  (:func:`orientation_nodes`)
:math:`M_{km}`                    :math:`f_m(\hat n_k)`                    1
:math:`Q^m_{L,R}(r_j,x)`          charge prefixes of monomial              pe
                                  :math:`m` (``charge_left``,
                                  ``charge_right``)
:math:`C^m_{L,R}(r_j,x,y)`        time-CDF prefixes (``cdf_left``,         pe
                                  ``cdf_right``)
:math:`x_K`                       the last :math:`x` edge: the end of      1
                                  the tabulated track (``x_edges[-1]``)
:math:`a_j`                       all-time charge of the whole row         pe
                                  :math:`j` at the look
:math:`s_k`                       fraction of the end :math:`x_k` in       1
                                  its cell (``fractions``)
:math:`w`                         radial weight                            1
:math:`T_0`                       ``radial_time_origin_ns``                ns
:math:`c_0'`                      ``coefficient0_per_m``: source           photons nm/m
                                  coefficient :math:`c_0` per metre
================================  =======================================  ==========

:math:`c_0` is the coefficient of the photon-nm yield of the source piece, as
in :mod:`lighthit.muon.track_first_primitive`. The rows are computed for
:math:`c_0' = 1` (one photon-nm per metre); the charge is linear in
:math:`c_0'`, so a query multiplies by it.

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
   :math:`\tau`, in four steps:

   3a. the scaled ends and edges :math:`x = u/\rho`, :math:`y = \tau/\rho`;
   3b. the monomials :math:`f_m(\hat n)` (:func:`acceptance_features`), the
   cells :math:`i_k` and fractions :math:`s_k` of the ends
   (:func:`source_cells`), the bracket
   :math:`r_j \le \rho \le r_{j+1}`, :math:`w = (\rho - r_j)/(r_{j+1} - r_j)`
   (:func:`radius_bracket`);
   3c. at each of the two radii, as in a row (:func:`charge_at_radius`),

   .. math::
       q_j = \sum_m f_m\, [Q^m_L(r_j, x_2) - Q^m_L(r_j, x_1)], \qquad
       a_j = \sum_m f_m\, Q^m_L(r_j, x_K),

   (or the right prefixes, whichever cancel less), linear in :math:`x`
   inside a cell; the bins from :math:`C` linear in :math:`y` at the aligned
   times :math:`y + T_0(1/\rho - 1/r_j)` (the time :math:`\tau + T_0`
   scales with the radius);
   3d. between the radii the shape is mixed linearly and the scale
   geometrically (:func:`radius_mix`):

   .. math::
       q = A\left((1 - w)\frac{q_j}{a_j} + w\frac{q_{j+1}}{a_{j+1}}\right) c_0',
       \qquad A = a_j^{1 - w} a_{j+1}^{w},

   and the bins likewise. A query outside the radii, the cells or the time
   window raises; a negative charge or bin from the signed monomials raises
   too (more than :data:`NEGATIVE_RECONSTRUCTION_ULPS` ulp of :math:`a_j`).
   The caller then computes that piece directly.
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
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Callable, ClassVar, NamedTuple

import numpy as np
from scipy.linalg import qr

from ..phase_functions import phase_record
from .optics_contract import PRIMARY_SPECTRAL_ORDER, contract_matches, track_first_optical_contract
from .track_first_primitive import TrackFirstPrimitive, build_track_first_rows, unit_looks

if TYPE_CHECKING:
    from ..prompt import PromptConfig
    from ..transport import TransportKernel

__all__ = ["MONOMIALS", "NEGATIVE_RECONSTRUCTION_ULPS", "NEGATIVE_RECONSTRUCTION_RTOL", "SOURCE_RANGE_ROUNDOFF",
           "OrientationBasis", "AtlasQuery", "ManyQuery", "SourceCells",
           "RadiusBracket", "RadiusMix", "RadiusCharge", "RadiusNode", "MonomialPrefixes", "TimeRow",
           "orientation_nodes", "acceptance_features", "example_atlas",
           "checked_source_range", "source_cells", "radius_bracket", "prefix_difference", "charge_at_radius",
           "radius_mix", "monomial_coefficients", "write_atlas_store",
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

_INVALID_PIECE = "invalid rho, orientation or c_0 per metre, or radius outside atlas"


class OrientationBasis(NamedTuple):
    r"""The ten looks of the rows and their monomials (step 1).

    A named tuple, not a dataclass: callers unpack it as
    ``looks, powers, matrix = orientation_nodes()``.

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

    A named tuple: callers unpack it as ``charge, bins = atlas.query(...)``.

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

    A named tuple: callers unpack it as ``charge, bins, ok = atlas.query_many(...)``.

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


@dataclass(frozen=True)
class SourceCells:
    r"""Cells and fractions of the two ends of scaled source ranges (step 3).

    Attributes
    ----------
    cells : (2,) or (N, 2) int array
        :math:`i_k`, with :math:`x_{i_k} \le x_k \le x_{i_k + 1}`.
    fractions : (2,) or (N, 2) array
        :math:`s_k = (x_k - x_{i_k})/(x_{i_k + 1} - x_{i_k})`.
    """
    cells: np.ndarray
    fractions: np.ndarray


@dataclass(frozen=True)
class RadiusBracket:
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


@dataclass(frozen=True)
class RadiusMix:
    r"""Scale and shape of a value mixed between two radii (step 3).

    Attributes
    ----------
    amplitude : float or array
        :math:`A = a_j^{1 - w} a_{j+1}^w`.
    shape : float or array
        :math:`S = (1 - w) q_j/a_j + w q_{j+1}/a_{j+1}`.
    """
    amplitude: float | np.ndarray
    shape: float | np.ndarray


@dataclass(frozen=True)
class RadiusCharge:
    r"""The charge of the source at one radius node (step 3).

    Attributes
    ----------
    charge_pe : float or (N,) array
        :math:`q_j`, pe, at one photon-nm per metre; roundoff below zero
        clipped to 0.
    total_pe : float or (N,) array
        :math:`a_j`, pe, the all-time charge of the whole row at the look.
    """
    charge_pe: float | np.ndarray
    total_pe: float | np.ndarray


@dataclass(frozen=True)
class RadiusNode:
    r"""The charge and the time bins of the source at one radius node (step 3).

    Attributes
    ----------
    charge_pe : float
        :math:`q_j`, pe.
    bins_pe : (M,) array
        The charge in the query bins at the aligned times, pe; roundoff
        below zero clipped to 0.
    total_pe : float
        :math:`a_j`, pe.
    """
    charge_pe: float
    bins_pe: np.ndarray
    total_pe: float


@dataclass(frozen=True)
class MonomialPrefixes(Mapping):
    r"""The four prefix tables of one radius as monomial coefficients (step 2).

    Also a read-only mapping from the four names to the arrays, so that
    ``dict(prefixes)``, ``prefixes["cdf_left"]`` and ``np.savez(**prefixes)``
    work for the builder tools that read the result as a dict.

    Attributes
    ----------
    charge_left, charge_right : (K + 1, 10) arrays
        :math:`Q^m_{L,R}(r_j, x)`, pe.
    cdf_left, cdf_right : (K + 1, M + 1, 10) arrays
        :math:`C^m_{L,R}(r_j, x, y)`, pe.
    """
    charge_left: np.ndarray
    charge_right: np.ndarray
    cdf_left: np.ndarray
    cdf_right: np.ndarray

    NAMES: ClassVar[tuple[str, ...]] = ("charge_left", "charge_right", "cdf_left", "cdf_right")

    def __getitem__(self, name: str) -> np.ndarray:
        if name not in self.NAMES:
            raise KeyError(name)
        return getattr(self, name)

    def __iter__(self) -> Iterator[str]:
        return iter(self.NAMES)

    def __len__(self) -> int:
        return len(self.NAMES)


@dataclass(frozen=True)
class TimeRow:
    """The time-CDF prefixes of one radius of a store (step 5).

    Attributes
    ----------
    cdf_left, cdf_right : (K + 1, M + 1, 10) arrays
        :math:`C^m_{L,R}(r_j, x, y)`, pe.
    """
    cdf_left: np.ndarray
    cdf_right: np.ndarray


def acceptance_features(look: np.ndarray, powers: np.ndarray) -> np.ndarray:
    r"""Monomials :math:`f_m(\hat n) = n_x^{i_m} n_z^{j_m}` of one look or of many (steps 1, 3).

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
    The look :math:`(0.6, 0, 0.8)` gives :math:`f = 1,\ n_z,\ n_x, \dots`
    (:math:`i + j = 0`, then 1):

    >>> acceptance_features(np.array([0.6, 0.0, 0.8]), orientation_nodes().powers)[:3]
    array([1. , 0.8, 0.6])
    """
    return look[..., 0, None] ** powers[:, 0] * look[..., 2, None] ** powers[:, 1]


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
    azimuths = np.arange(CANDIDATE_AZIMUTHS) * 2 * np.pi / CANDIDATE_AZIMUTHS
    n_x = np.concatenate([[0.], *[radius * np.cos(azimuths) for radius in CANDIDATE_RADII]])
    n_z = np.concatenate([[0.], *[radius * np.sin(azimuths) for radius in CANDIDATE_RADII]])
    n_y = np.sqrt(np.maximum(0., 1 - n_x * n_x - n_z * n_z))
    candidates = np.column_stack((n_x, n_y, n_z))
    design = acceptance_features(candidates, powers)
    _, _, pivot = qr(design.T, pivoting=True, mode="economic")
    looks = candidates[pivot[:MONOMIALS]]
    matrix = acceptance_features(looks, powers)
    return OrientationBasis(looks=looks, powers=powers, matrix=matrix)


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


def monomial_coefficients(rows: list[TrackFirstPrimitive], basis: OrientationBasis) -> MonomialPrefixes:
    r"""Prefixes of the ten looks as monomial coefficients, :math:`Q^m = \sum_k (M^{-1})_{mk} Q_{\hat n_k}` (step 2).

    The same inversion is applied to the four prefix tables: the charge and
    the time CDF, each from the left and from the right.

    Parameters
    ----------
    rows : list of TrackFirstPrimitive
        One row per look :math:`\hat n_k`, in the order of ``basis.looks``.
    basis : OrientationBasis

    Returns
    -------
    MonomialPrefixes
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
    >>> coefficients.charge_left[-1].round(12) + 0.0
    array([2., 0., 0., 0., 0., 0., 0., 0., 0., 0.])
    """
    inverse = np.linalg.inv(basis.matrix)
    tables = {}
    for name in MonomialPrefixes.NAMES:
        per_look = np.stack([getattr(row, name) for row in rows])
        tables[name] = np.moveaxis(np.tensordot(inverse, per_look, axes=(1, 0)), 0, -1)
    return MonomialPrefixes(**tables)


def source_cells(edges: np.ndarray, bounds: np.ndarray) -> SourceCells:
    r"""Cells :math:`i_k` and fractions :math:`s_k` of the ends :math:`x_1, x_2` (step 3).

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
    The end 0.5 is the middle of the cell [0, 1], the end 2.0 the middle of [1, 3]:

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
    :math:`\rho = 3` is in the middle of the nodes 2 and 4:

    >>> radius_bracket(np.array([1.0, 2.0, 4.0]), 3.0)
    RadiusBracket(bracket=1, weight=0.5)
    """
    bracket = np.clip(np.searchsorted(radii_m, rho_m, side="right") - 1, 0, len(radii_m) - 2)
    if np.ndim(bracket) == 0:
        bracket = int(bracket)
    weight = (rho_m - radii_m[bracket]) / (radii_m[bracket + 1] - radii_m[bracket])
    return RadiusBracket(bracket=bracket, weight=float(weight) if np.ndim(weight) == 0 else weight)


def _prefix_at_end(prefix: np.ndarray, *, radius: int | np.ndarray, ends: SourceCells, features: np.ndarray,
                   k: int) -> np.ndarray:
    r""":math:`P(x_k) = \sum_m f_m\big((1 - s_k) P^m_{j, i_k} + s_k P^m_{j, i_k + 1}\big)`, linear in :math:`x` inside the cell."""
    if features.ndim == 1:
        i = ends.cells[k]
        s = ends.fractions[k]
        return ((1 - s) * prefix[radius][i] + s * prefix[radius][i + 1]) @ features
    i = ends.cells[:, k]
    s = ends.fractions[:, k, None]
    values = (1 - s) * prefix[radius, i] + s * prefix[radius, i + 1]
    return np.einsum("ij,ij->i", values, features)


def prefix_difference(left: np.ndarray, right: np.ndarray, *, radius: int | np.ndarray, ends: SourceCells,
                      features: np.ndarray) -> np.ndarray:
    r"""Prefix difference over :math:`[x_1, x_2]` at one radius, from the left or the right prefixes (step 3).

    At each end :math:`k`, linear in :math:`x` inside the cell and
    contracted with the monomials,

    .. math::
        P(x_k) = \sum_m f_m \big((1 - s_k) P^m_{j, i_k} + s_k P^m_{j, i_k + 1}\big),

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
        :math:`i_k, s_k` of the two ends, (2,) or (N, 2).
    features : (10,) or (N, 10) array
        :math:`f_m(\hat n)`.

    Returns
    -------
    array
        :math:`q_j`: a scalar or (M + 1,) for one look, (N,) for many.

    Example
    -------
    Prefixes of the constant monomial only, 0, 2, 3 at the edges (left) and
    3, 1, 0 (right); the ends are the middles of the two cells. The left
    prefixes at the ends are 1 and 2.5, the right ones 2 and 0.5. The right
    ones cancel less (:math:`2 + 0.5 = 2.5 < 1 + 2.5 = 3.5`), so
    :math:`q_j = R(x_1) - R(x_2) = 2 - 0.5 = 1.5`, equal to
    :math:`L(x_2) - L(x_1)`:

    >>> left = np.zeros((1, 3, 10)); left[0, :, 0] = [0.0, 2.0, 3.0]
    >>> right = np.zeros((1, 3, 10)); right[0, :, 0] = [3.0, 1.0, 0.0]
    >>> ends = SourceCells(cells=np.array([0, 1]), fractions=np.array([0.5, 0.5]))
    >>> float(prefix_difference(left, right, radius=0, ends=ends, features=np.eye(10)[0]))
    1.5
    """
    left_low = _prefix_at_end(left, radius=radius, ends=ends, features=features, k=0)
    left_high = _prefix_at_end(left, radius=radius, ends=ends, features=features, k=1)
    right_low = _prefix_at_end(right, radius=radius, ends=ends, features=features, k=0)
    right_high = _prefix_at_end(right, radius=radius, ends=ends, features=features, k=1)
    return np.where(abs(left_low) + abs(left_high) <= abs(right_low) + abs(right_high),
                    left_high - left_low, right_low - right_high)


def _negative_response_message() -> str:
    return ("negative physical response: order 1 reconstructed from the ten looks is below "
            f"-{NEGATIVE_RECONSTRUCTION_ULPS} eps a_j (or a_j <= 0) at a radius node; "
            "compute this piece directly")


def charge_at_radius(charge_left: np.ndarray, charge_right: np.ndarray, *, radius: int | np.ndarray,
                     ends: SourceCells, features: np.ndarray) -> RadiusCharge:
    r"""The charge :math:`q_j` of the source and the row total :math:`a_j` at one radius node (step 3).

    .. math::
        q_j = \text{prefix\_difference}(Q_L, Q_R), \qquad
        a_j = \sum_m f_m\, Q^m_L(r_j, x_K).

    The monomials are signed, so a reconstructed charge may be a few
    roundoff below zero; :math:`q_j \ge -N\epsilon a_j` with
    :math:`N` = :data:`NEGATIVE_RECONSTRUCTION_ULPS` is clipped to 0, a more
    negative :math:`q_j` or :math:`a_j \le 0` is refused with
    ``ValueError`` and the piece must be computed directly.

    Parameters
    ----------
    charge_left, charge_right : (R, K + 1, 10) arrays
        :math:`Q^m_{L,R}`, pe.
    radius : int or (N,) int array
        :math:`j`; an array only with ``features`` of shape (N, 10).
    ends : SourceCells
        :math:`i_k, s_k` of the two ends, (2,) or (N, 2).
    features : (10,) or (N, 10) array
        :math:`f_m(\hat n)`.

    Returns
    -------
    RadiusCharge

    Example
    -------
    The constant monomial only, charge prefix 0, 2, 3 at the edges: from the
    middle of the first cell (1) to the end of the second cell (3) the
    charge is 2, the whole row is :math:`a_j = 3`:

    >>> left = np.zeros((1, 3, 10)); left[0, :, 0] = [0.0, 2.0, 3.0]
    >>> right = np.zeros((1, 3, 10)); right[0, :, 0] = [3.0, 1.0, 0.0]
    >>> ends = SourceCells(cells=np.array([0, 1]), fractions=np.array([0.5, 1.0]))
    >>> charge_at_radius(left, right, radius=0, ends=ends, features=np.eye(10)[0])
    RadiusCharge(charge_pe=2.0, total_pe=3.0)
    """
    charge = prefix_difference(charge_left, charge_right, radius=radius, ends=ends, features=features)
    if features.ndim == 1:
        total = float(charge_left[radius][-1] @ features)
        charge = float(charge)
    else:
        total = np.einsum("ij,ij->i", charge_left[radius, -1], features)
    if np.any(total <= 0) or np.any(charge < -NEGATIVE_RECONSTRUCTION_RTOL * total):
        raise ValueError(_negative_response_message())
    # only roundoff reaches this clip
    clipped = max(charge, 0.) if features.ndim == 1 else np.maximum(charge, 0.)
    return RadiusCharge(charge_pe=clipped, total_pe=total)


def radius_mix(*, weight: float | np.ndarray, value_low: float | np.ndarray, total_low: float | np.ndarray,
               value_high: float | np.ndarray, total_high: float | np.ndarray) -> RadiusMix:
    r"""Scale mixed geometrically and shape linearly between the radii :math:`r_j, r_{j+1}` (step 3).

    .. math::
        A = \exp\big((1 - w)\ln a_j + w \ln a_{j+1}\big), \qquad
        S = (1 - w)\frac{q_j}{a_j} + w\frac{q_{j+1}}{a_{j+1}};

    the value at :math:`\rho` is :math:`A S`. The weight :math:`w` is linear
    in :math:`\rho`, so :math:`\ln A` is linear in :math:`\rho` and :math:`A`
    is exact for :math:`a(\rho) \propto e^{-\rho/L}` (attenuation
    dominated). For a power law :math:`\rho^{-p}` it is not exact, whatever
    the node spacing: at :math:`r = 1, 2` and :math:`\rho = 1.5` it gives
    :math:`2^{-p/2}` against :math:`1.5^{-p}`; it would be exact with the
    weight taken in :math:`\ln\rho`. The error between the nodes is part of
    the radial interpolation error measured in Why.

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
    In the middle (:math:`w = 1/2`), :math:`A = \sqrt{2 \cdot 8} = 4` and
    :math:`S = (1/2)(1/2) + (1/2)(4/8) = 1/2`:

    >>> mix = radius_mix(weight=0.5, value_low=1.0, total_low=2.0,
    ...                  value_high=4.0, total_high=8.0)
    >>> float(mix.amplitude), float(mix.shape)
    (4.0, 0.5)
    """
    amplitude = np.exp((1 - weight) * np.log(total_low) + weight * np.log(total_high))
    shape = (1 - weight) * value_low / total_low + weight * value_high / total_high
    return RadiusMix(amplitude=amplitude, shape=shape)


@dataclass(frozen=True)
class PreparedPieces:
    """N pieces of :meth:`TrackFirstQueries.query_many` as contiguous arrays, with the accepted ones marked (step 4).

    Attributes
    ----------
    rho_m : (N,) array
        :math:`\\rho`, m.
    look : (N, 3) array
        Unit looks.
    u_low_m, u_high_m : (N,) arrays
        :math:`u_1, u_2`, m.
    shift_ns : (N,) array
        Time shift of every piece, ns.
    c0_per_m : (N,) array
        :math:`c_0'`.
    accepted : (N,) bool array
        True where the input is finite, :math:`c_0' \\ge 0`, the radius is
        inside the atlas and the look is a unit vector; the others are
        returned as refused.
    bracket : (N,) int array
        :math:`j` of every piece.
    """
    rho_m: np.ndarray
    look: np.ndarray
    u_low_m: np.ndarray
    u_high_m: np.ndarray
    shift_ns: np.ndarray
    c0_per_m: np.ndarray
    accepted: np.ndarray
    bracket: np.ndarray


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

        The four steps 3a-3d of the module docstring, one line each.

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
        self._check_radial_time_origin(radial_time_origin_ns)
        rho, look, c0_per_m = self._checked_piece(rho_m, orientation, coefficient0_per_m)
        # 3a. x = u/rho, y = tau/rho
        x_ends = checked_source_range(np.array([u_low_m, u_high_m], float) / rho, self.x_edges)
        y_edges = self._checked_time_edges(np.asarray(tau_edges_ns, float) / rho)
        # 3b. f_m(n), the cells i_k and fractions s_k of the ends, the bracket j and the weight w
        features = acceptance_features(look, self.powers)
        ends = source_cells(self.x_edges, x_ends)
        bracket = radius_bracket(self.radii_m, rho)
        # 3c. q_j, the bins and a_j at r_j and r_{j+1}
        node_low, node_high = (
            self._time_node(j, ends=ends, features=features, y_edges=y_edges, rho_m=rho,
                            radial_time_origin_ns=radial_time_origin_ns)
            for j in (bracket.bracket, bracket.bracket + 1))
        # 3d. A, S between the radii; the value is A S c_0'
        charge = radius_mix(weight=bracket.weight, value_low=node_low.charge_pe, total_low=node_low.total_pe,
                            value_high=node_high.charge_pe, total_high=node_high.total_pe)
        bins = radius_mix(weight=bracket.weight, value_low=node_low.bins_pe, total_low=node_low.total_pe,
                          value_high=node_high.bins_pe, total_high=node_high.total_pe)
        return AtlasQuery(charge_pe=float(charge.amplitude * charge.shape * c0_per_m),
                          bins_pe=bins.amplitude * bins.shape * c0_per_m)

    def query_many(self, rho_m: np.ndarray, orientation: np.ndarray, u_low_m: np.ndarray, u_high_m: np.ndarray,
                   edges_ns: np.ndarray, shift_ns: np.ndarray, *, coefficient0_per_m: np.ndarray = 1.,
                   radial_time_origin_ns: float = 0.) -> ManyQuery:
        r""":meth:`query` of N pieces with the time edges ``edges_ns - shift_ns`` (step 4).

        The time CDFs of a radius are read once per radial bracket: one call
        of the compiled kernel :func:`lighthit.muon._atlas_batch_numba.first_bracket`
        for all the pieces of the bracket.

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
        # imported here: the kernel module imports the constants of this module
        from ._atlas_batch_numba import first_bracket
        pieces = self._prepared_pieces(rho_m=rho_m, orientation=orientation, u_low_m=u_low_m, u_high_m=u_high_m,
                                       shift_ns=shift_ns, coefficient0_per_m=coefficient0_per_m)
        edges = self._checked_bin_edges(edges_ns)
        self._check_radial_time_origin(radial_time_origin_ns)
        causal = self._causal()
        grid = dict(
            x_edges=np.ascontiguousarray(self.x_edges, float),
            t_edges=np.ascontiguousarray(self.time_over_rho_edges, float),
            radii=np.ascontiguousarray(self.radii_m, float),
            powers=np.ascontiguousarray(self.powers, np.int64),
            charge_left=np.ascontiguousarray(self.charge_left, float),
            charge_right=np.ascontiguousarray(self.charge_right, float))
        n_pieces = len(pieces.rho_m)
        charge_pe = np.zeros(n_pieces)
        bins_pe = np.zeros((n_pieces, len(edges) - 1))
        ok = np.zeros(n_pieces, bool)
        for j in np.unique(pieces.bracket[pieces.accepted]):
            rows = np.flatnonzero(pieces.accepted & (pieces.bracket == j))
            part_charge = np.zeros(len(rows))
            part_bins = np.zeros((len(rows), len(edges) - 1))
            part_ok = np.zeros(len(rows), bool)
            first_bracket(
                rho=pieces.rho_m[rows], look=pieces.look[rows], lo=pieces.u_low_m[rows],
                hi=pieces.u_high_m[rows], shift=pieces.shift_ns[rows], density=pieces.c0_per_m[rows],
                edges=edges, **grid,
                cdf_left0=np.ascontiguousarray(self.cdf_left[j], float),
                cdf_right0=np.ascontiguousarray(self.cdf_right[j], float),
                cdf_left1=np.ascontiguousarray(self.cdf_left[j + 1], float),
                cdf_right1=np.ascontiguousarray(self.cdf_right[j + 1], float), j0=int(j),
                radial_origin=float(radial_time_origin_ns), causal_zero=causal,
                q_out=part_charge, bins_out=part_bins, ok_out=part_ok)
            charge_pe[rows] = part_charge
            bins_pe[rows] = part_bins
            ok[rows] = part_ok
        return ManyQuery(charge_pe=charge_pe, bins_pe=bins_pe, ok=ok)

    def query_charge(self, rho_m: float, orientation: np.ndarray, u_low_m: float, u_high_m: float, *,
                     coefficient0_per_m: float = 1.) -> float:
        r"""All-time charge of the source :math:`[u_1, u_2]` at :math:`\rho`, without the time CDFs (step 3).

        Steps 3a-3d of :meth:`query` for the charge alone, so that no time
        row of a store is read.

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
        rho, look, c0_per_m = self._checked_piece(rho_m, orientation, coefficient0_per_m)
        x_ends = checked_source_range(np.array([u_low_m, u_high_m], float) / rho, self.x_edges)
        mix = self._charge_mix(rho_m=rho, x_ends=x_ends, features=acceptance_features(look, self.powers))
        return float(c0_per_m * mix.amplitude * mix.shape)

    def query_charge_many(self, rho_m: np.ndarray, orientation: np.ndarray, u_low_m: np.ndarray,
                          u_high_m: np.ndarray, *, coefficient0_per_m: np.ndarray = 1.) -> np.ndarray:
        r""":meth:`query_charge` of N pieces at once (step 4).

        Unlike :meth:`query_many` a piece the scalar query would refuse
        raises ``ValueError`` for the whole call.

        Parameters
        ----------
        rho_m : (N,) array
            :math:`\rho`, m.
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
        n_pieces = len(rho)
        u_low = np.broadcast_to(np.asarray(u_low_m, float), (n_pieces,))
        u_high = np.broadcast_to(np.asarray(u_high_m, float), (n_pieces,))
        c0_per_m = np.broadcast_to(np.asarray(coefficient0_per_m, float), (n_pieces,))
        self._check_pieces(rho=rho, look=look, c0_per_m=c0_per_m)
        x_ends = checked_source_range(np.column_stack((u_low, u_high)) / rho[:, None], self.x_edges)
        mix = self._charge_mix(rho_m=rho, x_ends=x_ends, features=acceptance_features(look, self.powers))
        return c0_per_m * mix.amplitude * mix.shape

    # ------------------------------------------------------------------
    # Steps of the query, shared by the three charge queries

    def _charge_mix(self, *, rho_m: float | np.ndarray, x_ends: np.ndarray, features: np.ndarray) -> RadiusMix:
        r"""Steps 3b-3d for the charge: the cells and the bracket, :math:`q_j, a_j` at both radii, :math:`A` and :math:`S`."""
        ends = source_cells(self.x_edges, x_ends)
        bracket = radius_bracket(self.radii_m, rho_m)
        node_low, node_high = (
            charge_at_radius(self.charge_left, self.charge_right, radius=j, ends=ends, features=features)
            for j in (bracket.bracket, bracket.bracket + 1))
        return radius_mix(weight=bracket.weight, value_low=node_low.charge_pe, total_low=node_low.total_pe,
                          value_high=node_high.charge_pe, total_high=node_high.total_pe)

    def _time_node(self, j: int, *, ends: SourceCells, features: np.ndarray, y_edges: np.ndarray, rho_m: float,
                   radial_time_origin_ns: float) -> RadiusNode:
        r"""Step 3c at the radius node :math:`j`: :math:`q_j`, the bins and :math:`a_j`.

        The bins are the differences of :math:`C` (as :func:`prefix_difference`)
        interpolated linearly in :math:`y` at the aligned times
        :math:`y + T_0(1/\rho - 1/r_j)`. The time :math:`\tau + T_0` scales
        with the radius, :math:`(\tau + T_0)/\rho = (\tau_j + T_0)/r_j`, hence
        :math:`y_j = \tau_j/r_j = y + T_0(1/\rho - 1/r_j)`.
        """
        aligned_y = y_edges + float(radial_time_origin_ns) * (1 / rho_m - 1 / self.radii_m[j])
        self._check_aligned_time_edges(aligned_y)
        node = charge_at_radius(self.charge_left, self.charge_right, radius=j, ends=ends, features=features)
        cdf = prefix_difference(self.cdf_left, self.cdf_right, radius=j, ends=ends, features=features)
        bins = np.diff(np.interp(aligned_y, self.time_over_rho_edges, cdf))
        if np.min(bins) < -NEGATIVE_RECONSTRUCTION_RTOL * node.total_pe:
            raise ValueError(_negative_response_message())
        # only roundoff reaches this clip
        return RadiusNode(charge_pe=node.charge_pe, bins_pe=np.maximum(bins, 0.), total_pe=node.total_pe)

    # ------------------------------------------------------------------
    # Input checks

    def _check_pieces(self, *, rho: np.ndarray, look: np.ndarray, c0_per_m: np.ndarray) -> None:
        r"""Refuse non-finite input, :math:`c_0' < 0`, :math:`\rho` outside the radii or a look that is not a unit vector."""
        if (not np.isfinite(rho).all() or not np.isfinite(look).all() or not np.isfinite(c0_per_m).all()
                or np.any(c0_per_m < 0) or np.any(rho < self.radii_m[0]) or np.any(rho > self.radii_m[-1])
                or not np.all(unit_looks(look))):
            raise ValueError(_INVALID_PIECE)

    def _checked_piece(self, rho_m: float, orientation: np.ndarray,
                       coefficient0_per_m: float) -> tuple[float, np.ndarray, float]:
        r"""The checked :math:`\rho`, :math:`\hat n` and :math:`c_0'` of one piece."""
        rho = float(rho_m)
        look = np.asarray(orientation, float)
        c0_per_m = float(coefficient0_per_m)
        if look.shape != (3,):
            raise ValueError(_INVALID_PIECE)
        self._check_pieces(rho=np.array([rho]), look=look[None, :], c0_per_m=np.array([c0_per_m]))
        return rho, look, c0_per_m

    @staticmethod
    def _check_radial_time_origin(radial_time_origin_ns: float) -> None:
        if not np.isfinite(radial_time_origin_ns):
            raise ValueError("finite radial time origin required")

    @staticmethod
    def _checked_bin_edges(edges_ns: np.ndarray) -> np.ndarray:
        edges = np.ascontiguousarray(edges_ns, float)
        if edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all() or np.any(np.diff(edges) <= 0):
            raise ValueError("increasing finite time edges required")
        return edges

    def _causal(self) -> bool:
        """Whether the atlas has no light before :math:`\\tau = 0` (``causal_zero_before_tau0``)."""
        return bool(self.metadata.get("causal_zero_before_tau0", False))

    def _checked_time_edges(self, y_edges: np.ndarray) -> np.ndarray:
        r"""The scaled time edges :math:`y`, if increasing and inside the atlas, or ``ValueError``.

        Edges before the first :math:`y` are allowed only for a causal atlas
        whose first :math:`y` is :math:`\le 0` (no light before
        :math:`\tau = 0`).
        """
        first_y, last_y = self.time_over_rho_edges[0], self.time_over_rho_edges[-1]
        if (y_edges.ndim != 1 or len(y_edges) < 2 or not np.isfinite(y_edges).all() or np.any(np.diff(y_edges) <= 0)
                or not self._time_start_allowed(y_edges[0])
                or y_edges[-1] > last_y):
            raise ValueError("time edges outside atlas")
        return y_edges

    def _check_aligned_time_edges(self, aligned_y: np.ndarray) -> None:
        r"""The aligned times :math:`y + T_0(1/\rho - 1/r_j)` must end inside the atlas.

        Before the first :math:`y` they may start only where the query edges
        may (:meth:`_checked_time_edges`): a causal atlas whose first :math:`y`
        is :math:`\le 0`. Above 0 the light between :math:`\tau = 0` and the
        first :math:`y` is not stored, and :math:`C(y_0)` would drop it silently.
        """
        if aligned_y[-1] > self.time_over_rho_edges[-1] or not self._time_start_allowed(aligned_y[0]):
            raise ValueError("aligned time edges outside atlas")

    def _time_start_allowed(self, first_edge: float) -> bool:
        r"""Whether a time grid may start at ``first_edge`` (:math:`y`, ns/m).

        True at or after the first :math:`y` of the atlas. Before it only for
        a causal atlas whose first :math:`y` is :math:`\le 0`: there the light
        before the first :math:`y` is zero, so :math:`C` is 0 below it.
        """
        first_y = self.time_over_rho_edges[0]
        return bool(first_edge >= first_y or (self._causal() and first_y <= 0))

    def _prepared_pieces(self, *, rho_m: np.ndarray, orientation: np.ndarray, u_low_m: np.ndarray,
                         u_high_m: np.ndarray, shift_ns: np.ndarray,
                         coefficient0_per_m: np.ndarray) -> PreparedPieces:
        r"""The N pieces of :meth:`query_many` as contiguous arrays, and the mask of those the atlas can answer."""
        rho = np.ascontiguousarray(rho_m, float)
        look = np.ascontiguousarray(orientation, float)
        if rho.ndim != 1 or look.shape != (len(rho), 3):
            raise ValueError("rho[N], orientations[N,3] required")
        n_pieces = len(rho)

        def per_piece(values: np.ndarray) -> np.ndarray:
            return np.ascontiguousarray(np.broadcast_to(np.asarray(values, float), (n_pieces,)))

        u_low, u_high, shift = per_piece(u_low_m), per_piece(u_high_m), per_piece(shift_ns)
        c0_per_m = per_piece(coefficient0_per_m)
        accepted = (np.isfinite(rho) & np.isfinite(c0_per_m) & (c0_per_m >= 0) & (rho >= self.radii_m[0])
                    & (rho <= self.radii_m[-1]) & np.isfinite(look).all(1) & np.isfinite(shift))
        accepted[accepted] &= unit_looks(look[accepted])
        bracket = np.clip(np.searchsorted(self.radii_m, rho, side="right") - 1, 0, len(self.radii_m) - 2)  # as radius_bracket
        return PreparedPieces(rho_m=rho, look=look, u_low_m=u_low, u_high_m=u_high, shift_ns=shift,
                              c0_per_m=c0_per_m, accepted=accepted, bracket=bracket)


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
    depend on the look (:func:`example_atlas`); the source :math:`[-3, 3]`
    at :math:`\rho = 3` is :math:`x \in [-1, 1]`, half of the track
    :math:`x \in [-2, 2]` whose charge is 4, so the charge is 2, one in each
    time bin:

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
        radii, x_edges, y_edges = map(np.asarray, (self.radii_m, self.x_edges, self.time_over_rho_edges))
        for axis in (radii, x_edges, y_edges):
            if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
                raise ValueError("atlas axes must be increasing finite vectors")
        if radii[0] <= 0:
            raise ValueError("radii must be positive")
        charge_shape = (len(radii), len(x_edges), MONOMIALS)
        cdf_shape = (len(radii), len(x_edges), len(y_edges), MONOMIALS)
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


class _BuildClock:
    """CPU and wall time since its creation, for the metadata of a build."""

    def __init__(self) -> None:
        self._wall_start = perf_counter()
        self._cpu_start = process_time()

    def wall_s(self) -> float:
        return perf_counter() - self._wall_start

    def cpu_s(self) -> float:
        return process_time() - self._cpu_start


def _checked_acceptance_alpha(kernel: TransportKernel) -> np.ndarray:
    """The acceptance coefficients of the kernel; the ten monomials hold a polynomial of degree 3 at most."""
    alpha = np.asarray(kernel.acceptance()["alpha"])
    if len(alpha) > 4:
        raise ValueError("ten-component atlas requires acceptance degree <=3")
    return alpha


def _checked_radii(radii_m: np.ndarray) -> np.ndarray:
    radii = np.asarray(radii_m, float)
    if radii.ndim != 1 or len(radii) < 2 or np.any(np.diff(radii) <= 0) or radii[0] <= 0:
        raise ValueError("increasing radius axis required")
    return radii


def _radius_record(radius: float, rows: list[TrackFirstPrimitive]) -> dict:
    """``rho_m`` and the build times of one radius, for the metadata and the progress callback."""
    return dict(rho_m=float(radius), build_cpu_s=rows[0].metadata["build_cpu_s"],
                build_wall_s=rows[0].metadata["build_wall_s"])


def _atlas_metadata(kernel: TransportKernel, basis: OrientationBasis, *, alpha: np.ndarray, beta: float,
                    speed_m_per_ns: float, spectral_order: int, spectral_nodes: int, per_radius: list[dict],
                    clock: _BuildClock) -> dict:
    """What an atlas records about its optics, grid and build: the contract a store is checked against."""
    medium = kernel.medium
    return dict(
        format_version=1, beta=float(beta), speed_m_per_ns=float(speed_m_per_ns), acceptance_alpha=alpha.tolist(),
        effective_area_m2=float(kernel.detector.effective_area_m2[0]), spectral_order=spectral_order,
        spectral_nodes=spectral_nodes, orientation_nodes=basis.looks.tolist(),
        orientation_condition_number=float(np.linalg.cond(basis.matrix)),
        radius_interpolation="positive normalized CDF mix with log global amplitude",
        source_and_time_variables=["u/rho", "tau/rho"], build_wall_s=clock.wall_s(),
        build_cpu_s=clock.cpu_s(), per_radius=per_radius,
        optical_tables=dict(wavelength_nm=medium.wavelength_nm.tolist(),
                            absorption_per_m=medium.absorption_per_m.tolist(),
                            scattering_per_m=medium.scattering_per_m.tolist(),
                            phase_index=medium.phase_index.tolist(),
                            group_index=medium.group_index.tolist(),
                            **phase_record(medium.phase_function)),
        certified_accuracy=False, receiver_contract=kernel.receiver_contract())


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
    Two radii, two cells, on the example kernel (a few seconds). The
    efficiency of the example kernel is given no wavelength knots, so the
    spectral rule samples only its own nodes and the rows are built in
    seconds; the atlas then holds one charge row per radius over the
    three :math:`x` edges, and one time row over eleven :math:`y` edges:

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
    alpha = _checked_acceptance_alpha(kernel)
    radii = _checked_radii(radii_m)
    x = np.asarray(x_edges, float)
    y_edges = np.asarray(time_over_rho_edges, float)
    clock = _BuildClock()

    # 1. the ten looks
    basis = orientation_nodes()

    # 2. rows at every radius, as monomial coefficients
    prefixes = []
    per_radius = []
    for j, radius in enumerate(radii):
        rows = build_track_first_rows(kernel, rho_m=radius, orientations=basis.looks, beta=beta,
                                      speed_m_per_ns=speed_m_per_ns, u_edges_m=radius * x,
                                      tau_edges_ns=radius * y_edges, spectral_order=spectral_order,
                                      prompt_config=prompt_config)
        prefixes.append(monomial_coefficients(rows, basis))
        record = _radius_record(radius, rows)
        per_radius.append(record)
        if j == 0:
            spectral_nodes = rows[0].metadata["spectral_nodes"]
        if progress is not None:
            progress(record)
    metadata = _atlas_metadata(kernel, basis, alpha=alpha, beta=beta, speed_m_per_ns=speed_m_per_ns,
                               spectral_order=spectral_order, spectral_nodes=spectral_nodes,
                               per_radius=per_radius, clock=clock)
    return TrackFirstAtlas(
        radii_m=radii, x_edges=x, time_over_rho_edges=y_edges, powers=basis.powers,
        charge_left=np.array([row.charge_left for row in prefixes]),
        charge_right=np.array([row.charge_right for row in prefixes]),
        cdf_left=np.array([row.cdf_left for row in prefixes]),
        cdf_right=np.array([row.cdf_right for row in prefixes]), metadata=metadata)


def _sha256_of_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_atlas_store(atlas: TrackFirstAtlas, directory: str | Path) -> Path:
    """Write an in-memory atlas as the directory a :class:`TrackFirstAtlasStore` reads (step 5).

    The files are ``charges.npz`` (the charge prefixes of all radii),
    ``row-<j>.npz`` (the time-CDF prefixes of radius ``j``) and
    ``manifest.json`` with the grid, ``atlas.metadata`` as ``physics`` and
    the SHA-256 of every file. The directory must exist.

    Parameters
    ----------
    atlas : TrackFirstAtlas
    directory : str or Path

    Returns
    -------
    Path
        ``directory``, to pass to :class:`TrackFirstAtlasStore`.

    Example
    -------
    The store answers as the atlas does:

    >>> import tempfile
    >>> atlas = example_atlas()
    >>> look = np.array([0.0, 0.0, 1.0])
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     store = TrackFirstAtlasStore(write_atlas_store(atlas, directory))
    ...     store.query_charge(rho_m=3.0, orientation=look, u_low_m=-3.0, u_high_m=3.0)
    2.0
    """
    directory = Path(directory)
    charge_path = directory / "charges.npz"
    np.savez_compressed(charge_path, charge_left=atlas.charge_left, charge_right=atlas.charge_right)
    records = []
    for j in range(len(atlas.radii_m)):
        path = directory / f"row-{j}.npz"
        np.savez_compressed(path, cdf_left=atlas.cdf_left[j], cdf_right=atlas.cdf_right[j])
        records.append(dict(rho_m=float(atlas.radii_m[j]), file=path.name, sha256=_sha256_of_file(path)))
    manifest = dict(status="complete", physics=atlas.metadata, radii_m=atlas.radii_m.tolist(),
                    x_edges=atlas.x_edges.tolist(), time_over_rho_edges=atlas.time_over_rho_edges.tolist(),
                    powers=atlas.powers.tolist(), rows=records,
                    charge_file=dict(file=charge_path.name, sha256=_sha256_of_file(charge_path)))
    (directory / "manifest.json").write_text(json.dumps(manifest))
    return directory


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
        return getattr(self.store.time_row(int(j)), self.name)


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
    A store written from the toy atlas (:func:`write_atlas_store`) returns
    the same :class:`AtlasQuery` as the atlas in memory; the first time
    query reads the two time rows of the bracket:

    >>> import tempfile
    >>> atlas = example_atlas()
    >>> piece = dict(rho_m=3.0, orientation=np.array([0.0, 0.0, 1.0]), u_low_m=-3.0, u_high_m=3.0,
    ...              tau_edges_ns=np.array([0.0, 3.0, 6.0]))
    >>> with tempfile.TemporaryDirectory() as directory:
    ...     store = TrackFirstAtlasStore(write_atlas_store(atlas, directory))
    ...     answer = store.query(**piece)
    ...     answer
    AtlasQuery(charge_pe=2.0, bins_pe=array([1., 1.]))
    >>> store.time_row_loads
    2
    >>> bool(np.array_equal(answer.bins_pe, atlas.query(**piece).bins_pe))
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
        if _sha256_of_file(path) != self.manifest["charge_file"]["sha256"]:
            raise ValueError("charge cache checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            self.charge_left = data["charge_left"]
            self.charge_right = data["charge_right"]
        expected = (len(self.radii_m), len(self.x_edges), MONOMIALS)
        if self.charge_left.shape != expected or self.charge_right.shape != expected:
            raise ValueError("invalid charge cache dimensions")
        self.cdf_left = LazyTimeRows(self, "cdf_left")
        self.cdf_right = LazyTimeRows(self, "cdf_right")

    def time_row(self, j: int) -> TimeRow:
        """The time-CDF prefixes of radius ``j``, read and checked on first use.

        Parameters
        ----------
        j : int
            Radius node.

        Returns
        -------
        TimeRow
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
        if _sha256_of_file(path) != record["sha256"]:
            raise ValueError("time row checksum mismatch")
        with np.load(path, allow_pickle=False) as data:
            row = TimeRow(cdf_left=data["cdf_left"], cdf_right=data["cdf_right"])
        expected = (len(self.x_edges), len(self.time_over_rho_edges), MONOMIALS)
        if any(table.shape != expected or not np.isfinite(table).all() for table in (row.cdf_left, row.cdf_right)):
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
                + sum(row.cdf_left.nbytes + row.cdf_right.nbytes for row in self._rows.values()))
