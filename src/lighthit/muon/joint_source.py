r"""Joint source of orders :math:`\ge 2` of a secondary packet: cells with exact Cherenkov moments.

Why
---
Orders :math:`\ge 2` of a secondary packet of a muon
(:mod:`lighthit.muon.muon_packets`) are computed with the point Green
function of the transport equation (:mod:`lighthit.muon.point_ge2_blas`):
a point at :math:`\mathbf x` that emits at :math:`t` with the angular
moments :math:`a_{\ell m}` of its light. The steps of a packet give two
points each (the nodes of their chords), too many to apply one by one; the
joint source sums them into sparse cells of axial position :math:`z`,
particle cosine :math:`\mu`, residual clock :math:`\tau` and transverse
position :math:`(x, y)`, one point per cell (in the notebook
``notebooks/muon_secondaries.ipynb`` the 4698 chord nodes of the largest
shower packet, 2349 steps, become 99 cells on the grid of the route). The
direction of the photons is not sampled: the moments
of the Cherenkov cone of a step at every wavelength are known in closed form,
with the step's own velocity and threshold.

Notation
--------
====================================================  =====================================  ======
symbol                                                name in the code                       unit
====================================================  =====================================  ======
:math:`i`                                             a step of the packet                   --
:math:`\mathbf x_i,\ \hat u_i,\ \ell_i,\ t_i,\ t'_i`  ``start_m``, ``direction``,            m, ns
                                                      ``length_m``, ``start_ns``,
                                                      ``end_ns``
:math:`c_{0,i},\ c_{2,i}`                             ``coefficient0``, ``coefficient2``     ph nm
:math:`b`                                             a wavelength band, ``band``            --
:math:`\lambda_b,\ n_b`                               ``wavelength_nm``, ``phase_index``     nm, 1
:math:`q,\ s_q,\ w_q`                                 Gauss-Legendre node on the chord,      1
                                                      its position and weight on
                                                      :math:`[0, 1]`
:math:`\mathbf c,\ R`                                 centre and rows                        m, 1
                                                      :math:`(\hat e_1, \hat e_2, \hat a)`
                                                      of the frame (``frame``)
:math:`\boldsymbol\xi`                                :math:`R(\mathbf x - \mathbf c)`,      m
                                                      position in the frame,
                                                      ``local_m``
:math:`\hat u'`                                       :math:`R\hat u`, direction in the      1
                                                      frame
:math:`t_{ref}`                                       ``reference_ns``                       ns
:math:`\tau`                                          :math:`t - t_{ref} - \xi_z/c`,         ns
                                                      clock after the front
:math:`\Delta`                                        the cell steps ``z_step_m``,           m, 1,
                                                      ``mu_step``, ``tau_step_ns``,          ns
                                                      ``transverse_step_m``
:math:`L,\ M`                                         ``degree``, ``azimuthal_degree``       1
:math:`Y_{\ell m}`                                    real orthonormal harmonics             1
:math:`\beta_i`                                       velocity of step :math:`i`,            1
                                                      ``beta``
:math:`x_{b,i}`                                       cone cosine :math:`1/(\beta_i n_b)`    1
                                                      (``cones``)
:math:`P_\ell`                                        Legendre polynomial                    1
:math:`Q`                                             ``chord_order``                        1
:math:`g_{iq},\ G_k`                                  centroid weights of a node and of      ph nm
                                                      a cell, ``coefficient0_weight``
:math:`N_{bk}`                                        light of cell :math:`k` in band        ph/nm
                                                      :math:`b`, ``photons_per_nm``
:math:`S_{b,iq}`                                      light of chord node :math:`q` of       ph/nm
                                                      step :math:`i` in band :math:`b`
:math:`A_{bk,\ell m}`                                 its angular moments, ``angular``       ph/nm
====================================================  =====================================  ======

Method
------
:func:`compile_joint_source` reads as these steps.

1. **Emitting steps** (:func:`emitting_steps`): :math:`\beta_i n_{max} > 1`
   and :math:`c_{0,i} > 0`; the frame of the packet
   (:class:`lighthit.axial_source.AxisFrame`) when none is given.
2. **Chord nodes** (:func:`chord_nodes`): the Gauss-Legendre nodes of order
   :math:`Q` (``chord_order``) on every chord,

   .. math::
       \mathbf x_{iq} = \mathbf x_i + s_q \ell_i\hat u_i, \qquad
       t_{iq} = t_i + s_q (t'_i - t_i), \qquad
       \tau_{iq} = t_{iq} - t_{ref} - \xi_{iq,z}/c .

   A step emits uniformly along its chord; :math:`Q = 2` integrates
   polynomials of degree 3 in :math:`s` exactly, so the light, the
   centroid and the covariance of a step are exact.
3. **Cells** (:func:`joint_cells`): the nearest integers of
   :math:`(\xi_z/\Delta_z,\ \hat u'_z/\Delta_\mu,\ \tau/\Delta_\tau,\
   \xi_x/\Delta_\perp,\ \xi_y/\Delta_\perp)`; the occupied cells only. An
   infinite :math:`\Delta_\perp` puts every node in one transverse cell.
   Since :math:`\lvert\hat u'_z\rvert \le 1`, any :math:`\Delta_\mu > 2`
   gives :math:`\lvert\hat u'_z/\Delta_\mu\rvert < 1/2` and one cosine
   cell, key 0; the route takes :math:`\Delta_\mu = \infty`.
4. **Centroids** (:func:`cell_centroids`): with the positive weights
   :math:`g_{iq} = c_{0,i} w_q`, the same at every wavelength,

   .. math::
       G_k = \sum_{iq \in k} g_{iq}, \qquad
       \bar{\boldsymbol\xi}_k = \frac{1}{G_k}\sum_{iq \in k} g_{iq}\boldsymbol\xi_{iq},
       \qquad \bar t_k = \frac{1}{G_k}\sum_{iq \in k} g_{iq} t_{iq},

   and the covariance of :math:`\boldsymbol\xi` and the variance of
   :math:`\tau` in the cell (recorded and left unused).
5. **Cone moments** (:func:`cone_moments`): the light of chord node
   :math:`iq` in band :math:`b` and its cone cosine,

   .. math::
       S_{b,iq} = w_q\,\frac{\max(0,\ c_{0,i} + c_{2,i}/n_b^2)}{\lambda_b^2}\,
                  [\beta_i n_b > 1], \qquad x_{b,i} = \frac{1}{\beta_i n_b},

   and

   .. math::
       N_{bk} = \sum_{iq \in k} S_{b,iq}, \qquad
       A_{bk,\ell m} = \sum_{iq \in k} S_{b,iq}\, P_\ell(x_{b,i})\, Y_{\ell m}(\hat u'_{iq}) ,

   :math:`\ell \le L`, :math:`\lvert m\rvert \le \min(L, M)`. The photons
   of a cone of cosine :math:`x` about :math:`\hat u` are uniform in azimuth,
   :math:`f(\hat\omega) = \delta(\hat\omega\cdot\hat u - x)/(2\pi)`, and the
   Funk-Hecke theorem gives

   .. math::
       \int f(\hat\omega)\, Y_{\ell m}(\hat\omega)\, d\hat\omega
       = 2\pi\, Y_{\ell m}(\hat u) \int_{-1}^{1} \frac{\delta(s - x)}{2\pi} P_\ell(s)\, ds
       = P_\ell(x)\, Y_{\ell m}(\hat u) .

   :math:`Y_{\ell m}(\hat u')` is computed once per node
   (:func:`direction_harmonics`), :math:`P_\ell(x_{b,i})` by the Bonnet
   recurrence per node and band (:func:`accumulate_cone_moments`).
6. **Points**: :math:`\mathbf c + R^T\bar{\boldsymbol\xi}_k` and
   :math:`\bar t_k` of every cell (:class:`JointSource`).

Exact: the light of every node and band with its own threshold, and its
angular moments up to :math:`L, M` at the node's own direction and cone; the
:math:`\mu` cells are labels and never replace a direction. Binned: the
position and the clock of every node are moved to the centroid of its cell;
this is the approximation of the source, and the cell steps set its size.
No source tail is clipped. The within-cell covariance of position, direction
and time is not applied, and the azimuth of the photons about a step is
integrated exactly, never assumed symmetric.

Limits: :math:`\Delta \to 0` gives one node per cell and the exact sum of
point sources (no binning error); :math:`\Delta \to \infty` gives one cell
at the light centroid of the packet; a packet with no emitting step gives
zero cells and needs an explicit frame. ``tests/test_joint_source.py`` checks
the cell labels (``test_a_cell_is_the_nearest_integer_of_every_coordinate_over_its_step``),
the conservation of light by the cells and the empty source.
Docs: ``docs/muon-secondaries.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .._jit import njit, prange

from ..axial_fast import HarmonicLayout, harmonic_layout, real_harmonics_kept_into
from ..axial_source import AxisFrame
from ..constants import C_VACUUM_M_PER_NS
from ..sources import SpectralLightElements

__all__ = ["JointSource", "JointSourceSummary", "ChordNodes", "JointCells", "CellCentroids", "ConeMoments", "emitting_steps",
           "chord_nodes", "joint_cells", "cell_centroids", "cone_moments", "direction_harmonics",
           "accumulate_cone_moments", "compile_joint_source", "payload_bytes", "CHORD_ORDER", "FRAME_ROUNDOFF",
           "MAX_PAYLOAD_BYTES", "MAX_CELL_QUOTIENT", "FLOAT_BYTES"]

#: :math:`Q` of the chord nodes: the smallest Gauss-Legendre order that
#: integrates the light (degree 0), the centroid (degree 1) and the
#: covariance (degree 2) of a step that emits uniformly along its chord
#: exactly; order :math:`Q` is exact up to degree :math:`2Q - 1 = 3`.
CHORD_ORDER = 2

#: Tolerance of the checks that the frame is orthonormal and right-handed:
#: a frame made by :class:`lighthit.axial_source.AxisFrame` from unit
#: vectors and cross products carries a few units of :math:`2^{-52}` in
#: :math:`R R^T` and :math:`\det R`; :math:`10^{-12}` is about 4500 of
#: them (:math:`2^{-52} \approx 2.2\cdot 10^{-16}`), so a frame from
#: :class:`~lighthit.axial_source.AxisFrame` always passes and a frame off
#: by more than round-off is refused.
FRAME_ROUNDOFF = 1e-12

#: Largest ``|coordinate / cell step|`` of :func:`joint_cells`. The key of a
#: node is :math:`\lfloor q + 1/2 \rfloor` with :math:`q` the quotient. Below
#: :math:`2^{52}` the spacing of float64 is at most 1/2, so :math:`q + 1/2` is
#: exact and the key is exact and fits in int64; from :math:`2^{52}` on the
#: sum :math:`q + 1/2` is rounded and the key may be off by one.
MAX_CELL_QUOTIENT = 2.0 ** 52

#: Bytes of a float64 or an int64, the unit of the size of the cells.
FLOAT_BYTES = np.dtype(np.float64).itemsize

#: Default ``max_payload_bytes`` of :func:`compile_joint_source`: 512 MiB, six
#: times the largest payload of a 10 TeV muon, 87 MiB for a shower of 43,672
#: steps (``python scripts/muon_secondaries_settings.py --payload --energy
#: 10000``). It guards the memory and changes no result.
MAX_PAYLOAD_BYTES = 512 * 2 ** 20


class SourceTooLarge(ValueError):
    """The cells of a joint source would take more memory than ``max_payload_bytes``."""


# ---------------------------------------------------------------------------
# Kernels of step 5
# ---------------------------------------------------------------------------

# 0.94 ms for the 4698 nodes of a 2349-step packet, L = 32, M = 4 (one thread, 2026-12-12, loaded
# machine): NUMBA_NUM_THREADS=1 python scripts/time_joint_source.py
@njit(cache=True, nogil=True, parallel=True)
def direction_harmonics(vectors: np.ndarray, starts: np.ndarray, recurrence_a: np.ndarray,
                        recurrence_b: np.ndarray, max_m: int) -> np.ndarray:
    r""":math:`Y_{\ell m}(\hat u')` of every node, in the kept layout (step 5).

    Wavelength-independent, so computed once per node.

    Parameters
    ----------
    vectors : (P, 3) array
        :math:`\hat u'` of the nodes.
    starts : (L + 2,) int array
        ``HarmonicLayout.degree_start``.
    recurrence_a, recurrence_b : (L + 1, M + 1) arrays
        ``HarmonicLayout.recurrence_a``, ``recurrence_b``.
    max_m : int
        :math:`\min(L, M)`.

    Returns
    -------
    (P, C) array
        :math:`Y_{\ell m}` of :func:`lighthit.axial_fast.real_harmonics_kept_into`.

    Example
    -------
    For :math:`\hat u' = \hat z`, :math:`L = 1`, :math:`M = 0` the row is
    :math:`(Y_{00}, Y_{10}) = (1/\sqrt{4\pi},\ \sqrt{3/(4\pi)})`;
    ``tests/test_joint_source.py`` compares the general case with
    :func:`lighthit.axial_source.real_spherical_harmonics`.

    >>> layout = harmonic_layout(1, 0)
    >>> row = direction_harmonics(vectors=np.array([[0.0, 0.0, 1.0]]), starts=layout.degree_start,
    ...                           recurrence_a=layout.recurrence_a, recurrence_b=layout.recurrence_b, max_m=0)
    >>> row.round(6).tolist()
    [[0.282095, 0.488603]]
    """
    out = np.empty((len(vectors), starts[-1]))
    for row in prange(len(vectors)):
        real_harmonics_kept_into(x=vectors[row, 0], y=vectors[row, 1], z=vectors[row, 2],
                                 degree=len(starts) - 2, max_m=max_m, out=out[row],
                                 recurrence_a=recurrence_a, recurrence_b=recurrence_b)
    return out


# 21.5 ms for 4698 nodes into 98 cells at 32 bands, L = 32, M = 4 (one thread, 2026-12-12, loaded
# machine): NUMBA_NUM_THREADS=1 python scripts/time_joint_source.py
@njit(cache=True, nogil=True, parallel=True)
def accumulate_cone_moments(harmonics: np.ndarray, cones: np.ndarray, light: np.ndarray, cell: np.ndarray,
                            starts: np.ndarray, angular: np.ndarray, photons: np.ndarray) -> None:
    r"""Add :math:`S_{b,iq} P_\ell(x_{b,i}) Y_{\ell m}(\hat u'_{iq})` of every node to its cell (step 5).

    .. math::
        N_{bk} \mathrel{+}= S_{b,iq}, \qquad
        A_{bk,\ell m} \mathrel{+}= \big(Y_{\ell m}(\hat u'_{iq})\, P_\ell(x_{b,i})\big)\, S_{b,iq},

    with :math:`P_0 = 1`, :math:`P_1 = x` and the Bonnet recurrence
    :math:`\ell P_\ell = (2\ell - 1)\, x\, P_{\ell-1} - (\ell - 1) P_{\ell-2}`.
    The bands run in parallel; inside a band the nodes are added in their
    order, so the sums do not depend on the threads.

    Parameters
    ----------
    harmonics : (P, C) array
        :func:`direction_harmonics` of the nodes.
    cones : (B, P) array
        :math:`x_{b,i}` (any value where the light is 0).
    light : (B, P) array
        :math:`S_{b,iq}`, ph/nm.
    cell : (P,) int array
        Cell :math:`k` of every node.
    starts : (L + 2,) int array
        First channel of every degree.
    angular : (B, K, C) array
        :math:`A_{bk,\ell m}`, updated in place.
    photons : (B, K) array
        :math:`N_{bk}`, updated in place.

    Returns
    -------
    None

    Example
    -------
    One node of weight 1 at :math:`x = 1/2` in the :math:`\ell \le 2`,
    :math:`m = 0` layout, direction :math:`\hat z`: the moments are
    :math:`P_\ell(1/2) Y_{\ell 0}(\hat z)`, with :math:`P_2(1/2) =
    (3/4 - 1)/2 = -1/8` and :math:`Y_{20}(\hat z) = \sqrt{5/(4\pi)}`, so
    the last channel is :math:`-0.125 \cdot 0.630783 = -0.078848`.
    ``tests/test_joint_source.py`` compares the general case with a numpy sum.

    >>> layout = harmonic_layout(2, 0)
    >>> harmonics = direction_harmonics(vectors=np.array([[0.0, 0.0, 1.0]]), starts=layout.degree_start,
    ...                                 recurrence_a=layout.recurrence_a, recurrence_b=layout.recurrence_b, max_m=0)
    >>> angular, photons = np.zeros((1, 1, 3)), np.zeros((1, 1))
    >>> accumulate_cone_moments(harmonics=harmonics, cones=np.array([[0.5]]), light=np.array([[1.0]]),
    ...                         cell=np.array([0]), starts=layout.degree_start, angular=angular, photons=photons)
    >>> photons.tolist(), angular.round(6).tolist()
    ([[1.0]], [[[0.282095, 0.244301, -0.078848]]])
    """
    for band in prange(len(cones)):
        for row in range(len(cell)):
            target = cell[row]
            weight = light[band, row]
            photons[band, target] += weight
            if weight == 0.:
                continue
            previous = 1.
            current = cones[band, row]
            for ell in range(len(starts) - 1):
                if ell == 0:
                    value = 1.
                elif ell == 1:
                    value = current
                else:
                    value = ((2 * ell - 1) * cones[band, row] * current - (ell - 1) * previous) / ell
                    previous = current
                    current = value
                for channel in range(starts[ell], starts[ell + 1]):
                    angular[band, target, channel] += (harmonics[row, channel] * value) * weight


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class JointSourceSummary:
    r"""Metadata of a :class:`JointSource`: sizes of the compilation and spreads of its cells.

    Attributes
    ----------
    source_rows, emitting_rows : int
        Steps of the packet, and those that emit (step 1).
    quadrature_points : int
        Chord nodes, :math:`Q` per emitting step (step 2).
    occupied_cells : int
        :math:`K` (step 3).
    point_compression_ratio : float
        ``quadrature_points / max(occupied_cells, 1)``.
    z_step_m, mu_step, tau_step_ns, transverse_step_m : float
        :math:`\Delta_z`, m, :math:`\Delta_\mu`, :math:`\Delta_\tau`, ns,
        :math:`\Delta_\perp`, m.
    transverse_rms_max_m : float
        :math:`\max_k \sqrt{\mathrm{Cov}_k(\xi_x, \xi_x) + \mathrm{Cov}_k(\xi_y, \xi_y)}`, m;
        0 without cells.
    residual_rms_max_ns : float
        :math:`\max_k \sqrt{\mathrm{Var}_k(\tau)}`, ns; 0 without cells.
    azimuth_symmetry_assumed : bool
        Always False: the azimuth of the cone is integrated, not assumed.
    spectral_beta_threshold_exact : bool
        Always True: every band has its own threshold :math:`\beta_i n_b > 1`.
    payload_bytes : int
        Size of the cells, :func:`payload_bytes`.
    """
    source_rows: int
    emitting_rows: int
    quadrature_points: int
    occupied_cells: int
    point_compression_ratio: float
    z_step_m: float
    mu_step: float
    tau_step_ns: float
    transverse_step_m: float
    transverse_rms_max_m: float
    residual_rms_max_ns: float
    azimuth_symmetry_assumed: bool
    spectral_beta_threshold_exact: bool
    payload_bytes: int

    def __getitem__(self, name: str):
        """Field by name, so that ``summary['occupied_cells']`` keeps working."""
        try:
            return getattr(self, name)
        except AttributeError:
            raise KeyError(name) from None


@dataclass(frozen=True)
class JointSource:
    r"""Occupied cells of a packet with their point, clock and angular moments per band (step 6).

    Attributes
    ----------
    frame : lighthit.axial_source.AxisFrame
        The frame of the cells.
    keys : (K, 5) int array
        Cell of :math:`(\xi_z, \hat u'_z, \tau, \xi_x, \xi_y)`, sorted.
    points_m : (K, 3) array
        :math:`\mathbf c + R^T\bar{\boldsymbol\xi}_k`, m.
    times_ns : (K,) array
        :math:`\bar t_k`, ns.
    angular : (B, K, C) array
        :math:`A_{bk,\ell m}`, ph/nm, channels of ``kept``.
    photons_per_nm : (B, K) array
        :math:`N_{bk}`, ph/nm.
    local_covariance_m2 : (K, 3, 3) array
        Covariance of :math:`\boldsymbol\xi` in the cell, m\ :sup:`2`.
    residual_variance_ns2 : (K,) array
        Variance of :math:`\tau` in the cell, ns\ :sup:`2`.
    coefficient0_weight : (K,) array
        :math:`G_k`, ph nm.
    wavelength_nm, phase_index : (B,) arrays
        :math:`\lambda_b`, :math:`n_b`.
    kept : (C,) int array
        Flat harmonic index :math:`\ell^2 + \ell + m` of every channel.
    degree, azimuthal_degree : int
        :math:`L` and :math:`\min(L, M)`.
    reference_ns : float
        :math:`t_{ref}`, ns.
    summary : JointSourceSummary
        Counts, cell steps and the largest spreads of the cells; also read
        by name as ``summary['occupied_cells']``.
    """
    frame: AxisFrame
    keys: np.ndarray
    points_m: np.ndarray
    times_ns: np.ndarray
    angular: np.ndarray
    photons_per_nm: np.ndarray
    local_covariance_m2: np.ndarray
    residual_variance_ns2: np.ndarray
    coefficient0_weight: np.ndarray
    wavelength_nm: np.ndarray
    phase_index: np.ndarray
    kept: np.ndarray
    degree: int
    azimuthal_degree: int
    reference_ns: float
    summary: JointSourceSummary


@dataclass(frozen=True)
class ChordNodes:
    r"""The Gauss-Legendre nodes of the emitting chords in the frame (step 2).

    Attributes
    ----------
    rows : (P,) int array
        Step of every node; the :math:`Q` nodes of a step follow each other.
    weight : (P,) array
        :math:`w_q`.
    local_m : (P, 3) array
        :math:`\boldsymbol\xi_{iq}`, m.
    clock_ns : (P,) array
        :math:`t_{iq}`, ns.
    tau_ns : (P,) array
        :math:`\tau_{iq}`, ns.
    direction : (P, 3) array
        :math:`\hat u'_i`, C-contiguous.
    """
    rows: np.ndarray
    weight: np.ndarray
    local_m: np.ndarray
    clock_ns: np.ndarray
    tau_ns: np.ndarray
    direction: np.ndarray


@dataclass(frozen=True)
class JointCells:
    """The occupied cells (step 3).

    Attributes
    ----------
    keys : (K, 5) int array
        The cells, sorted.
    cell : (P,) int array
        Cell of every node.
    """
    keys: np.ndarray
    cell: np.ndarray


@dataclass(frozen=True)
class CellCentroids:
    r"""Weights, centroids and spreads of the cells (step 4).

    Attributes
    ----------
    weight : (K,) array
        :math:`G_k`, ph nm.
    local_m : (K, 3) array
        :math:`\bar{\boldsymbol\xi}_k`, m.
    clock_ns : (K,) array
        :math:`\bar t_k`, ns.
    covariance_m2 : (K, 3, 3) array
        Covariance of :math:`\boldsymbol\xi`, m\ :sup:`2`.
    tau_variance_ns2 : (K,) array
        Variance of :math:`\tau`, ns\ :sup:`2`.
    """
    weight: np.ndarray
    local_m: np.ndarray
    clock_ns: np.ndarray
    covariance_m2: np.ndarray
    tau_variance_ns2: np.ndarray


@dataclass(frozen=True)
class ConeMoments:
    r"""Light and angular moments of the cells (step 5).

    Attributes
    ----------
    angular : (B, K, C) array
        :math:`A_{bk,\ell m}`, ph/nm.
    photons_per_nm : (B, K) array
        :math:`N_{bk}`, ph/nm.
    """
    angular: np.ndarray
    photons_per_nm: np.ndarray


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------

def emitting_steps(source: SpectralLightElements, phase_index: np.ndarray) -> np.ndarray:
    r"""The steps with light at some node: :math:`\beta_i n_{max} > 1` and :math:`c_{0,i} > 0` (step 1).

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
        The steps of the packet.
    phase_index : (B,) array
        :math:`n_b`.

    Returns
    -------
    (N,) bool array
        True where step :math:`i` emits in at least one band.

    Example
    -------
    The last two steps of the example event have :math:`\beta = 0.9`, and
    :math:`0.9 \cdot 1.1 = 0.99 \le 1`: they are below the threshold in
    every band, while the first nine (:math:`\beta \ge 0.95`,
    :math:`0.95 \cdot 1.1 = 1.045 > 1`) emit:

    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> emitting_steps(event, np.array([1.1, 1.0])).tolist()
    [True, True, True, True, True, True, True, True, True, False, False]
    >>> event.beta[8:].tolist()
    [0.95, 0.9, 0.9]
    """
    return (np.asarray(source.beta) * np.max(phase_index) > 1) & (np.asarray(source.coefficient0) > 0)


def chord_nodes(source: SpectralLightElements, rows: np.ndarray, *, frame: AxisFrame, reference_ns: float,
                chord_order: int) -> ChordNodes:
    r"""The Gauss-Legendre nodes of the chords ``rows`` in the frame (step 2).

    .. math::
        \mathbf x_{iq} = \mathbf x_i + s_q \ell_i\hat u_i, \quad
        t_{iq} = t_i + s_q (t'_i - t_i), \quad
        \boldsymbol\xi_{iq} = R(\mathbf x_{iq} - \mathbf c), \quad
        \tau_{iq} = t_{iq} - t_{ref} - \xi_{iq,z}/c ,

    :math:`s_q = (1 + y_q)/2`, :math:`w_q = v_q/2` from the Gauss-Legendre
    nodes :math:`y_q` and weights :math:`v_q` on :math:`[-1, 1]`.

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
        The steps of the packet.
    rows : (N_e,) int array
        The emitting steps.
    frame : lighthit.axial_source.AxisFrame
        :math:`\mathbf c, R`.
    reference_ns : float
        :math:`t_{ref}`, ns.
    chord_order : int
        :math:`Q`.

    Returns
    -------
    ChordNodes

    Example
    -------
    Step 0 of the example event: 2 m along the axis from the origin,
    emitting from 0 to :math:`2/c`. The nodes sit at
    :math:`s_q \ell = (1 \mp 1/\sqrt 3)` m = 0.4226, 1.5774 m, each with
    weight 1/2, and :math:`\tau = 0` on the front:

    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> frame = AxisFrame(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    >>> nodes = chord_nodes(event, np.array([0]), frame=frame, reference_ns=0.0, chord_order=2)
    >>> nodes.local_m[:, 2].round(4).tolist(), nodes.weight.tolist(), bool(np.allclose(nodes.tau_ns, 0.0))
    ([0.4226, 1.5774], [0.5, 0.5], True)
    """
    nodes, weights = np.polynomial.legendre.leggauss(chord_order)
    nodes, weights = (nodes + 1) / 2, weights / 2
    node_rows = np.repeat(rows, chord_order)
    fractions = np.tile(nodes, len(rows))
    points = (source.start_m[node_rows]
              + (fractions * source.length_m[node_rows])[:, None] * source.direction[node_rows])
    local = frame.rotate(points - frame.centre_m)
    clocks = (source.start_ns[node_rows] + fractions
              * (source.end_ns[node_rows] - source.start_ns[node_rows]))
    return ChordNodes(rows=node_rows, weight=np.tile(weights, len(rows)), local_m=local, clock_ns=clocks,
                      tau_ns=clocks - reference_ns - local[:, 2] / C_VACUUM_M_PER_NS,
                      direction=np.ascontiguousarray(frame.rotate(source.direction[node_rows])))


def joint_cells(nodes: ChordNodes, cell_steps: np.ndarray) -> JointCells:
    r"""The occupied cells of the nodes (step 3).

    .. math::
        k = \Big\lfloor \frac{(\xi_z,\ \hat u'_z,\ \tau,\ \xi_x,\ \xi_y)}
                             {(\Delta_z,\ \Delta_\mu,\ \Delta_\tau,\ \Delta_\perp,\ \Delta_\perp)}
            + \frac12 \Big\rfloor .

    Parameters
    ----------
    nodes : ChordNodes
        Step 2.
    cell_steps : (5,) array
        :math:`\Delta_z, \Delta_\mu, \Delta_\tau, \Delta_\perp, \Delta_\perp`.

    Returns
    -------
    JointCells

    Notes
    -----
    Raises ``ValueError`` when a quotient exceeds :data:`MAX_CELL_QUOTIENT`
    (:math:`2^{52}`), where the nearest integer is no longer exact.

    Example
    -------
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> frame = AxisFrame(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    >>> nodes = chord_nodes(event, np.arange(5), frame=frame, reference_ns=0.0, chord_order=2)
    >>> cells = joint_cells(nodes, cell_steps=np.array([2.0, np.inf, 0.5, np.inf, np.inf]))
    >>> cells.keys[:, 0].tolist(), cells.cell.tolist()
    ([0, 1, 2, 3, 4, 5], [0, 1, 1, 2, 2, 3, 3, 4, 4, 5])
    """
    labels = np.stack((nodes.local_m[:, 2], nodes.direction[:, 2], nodes.tau_ns, nodes.local_m[:, 0],
                       nodes.local_m[:, 1]), axis=1)
    quotient = labels / cell_steps
    if np.any(np.abs(quotient) > MAX_CELL_QUOTIENT):
        raise ValueError('bin coordinates exceed integer capacity')
    keys, cell = np.unique(np.floor(quotient + 0.5).astype(np.int64), axis=0, return_inverse=True)
    return JointCells(keys=keys, cell=cell)


def cell_centroids(source: SpectralLightElements, nodes: ChordNodes, cells: JointCells) -> CellCentroids:
    r"""Weight, centroid and spreads of every cell, weights :math:`g_{iq} = c_{0,i} w_q` (step 4).

    .. math::
        G_k = \sum_{iq \in k} g_{iq}, \qquad
        \bar{\boldsymbol\xi}_k = \frac{\sum_{iq \in k} g_{iq}\boldsymbol\xi_{iq}}{G_k}, \qquad
        \bar t_k = \frac{\sum_{iq \in k} g_{iq} t_{iq}}{G_k},

    the covariance :math:`\sum g (\boldsymbol\xi - \bar{\boldsymbol\xi})
    (\boldsymbol\xi - \bar{\boldsymbol\xi})^T / G_k` and the variance of
    :math:`\tau`.

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
        The steps of the packet.
    nodes : ChordNodes
        Step 2.
    cells : JointCells
        Step 3.

    Returns
    -------
    CellCentroids

    Example
    -------
    The two nodes of one step share a cell; its centroid is the midpoint:

    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> frame = AxisFrame(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    >>> nodes = chord_nodes(event, np.array([0]), frame=frame, reference_ns=0.0, chord_order=2)
    >>> centroids = cell_centroids(event, nodes, joint_cells(nodes, cell_steps=np.array([4.0, np.inf, 1.0, np.inf, np.inf])))
    >>> centroids.local_m.round(12).tolist(), round(float(centroids.covariance_m2[0, 2, 2]), 6)
    ([[0.0, 0.0, 1.0]], 0.333333)
    """
    count = len(cells.keys)
    weight = source.coefficient0[nodes.rows] * nodes.weight
    total = np.bincount(cells.cell, weights=weight, minlength=count)
    local_mean = np.zeros((count, 3))
    clock_mean = np.zeros(count)
    covariance = np.zeros((count, 3, 3))
    tau_variance = np.zeros(count)
    if count == 0:
        return CellCentroids(weight=total, local_m=local_mean, clock_ns=clock_mean, covariance_m2=covariance,
                             tau_variance_ns2=tau_variance)

    def cell_mean(values: np.ndarray) -> np.ndarray:
        """Weighted mean of ``values`` over the nodes of every cell."""
        return np.bincount(cells.cell, weights=weight * values, minlength=count) / total

    for component in range(3):
        local_mean[:, component] = cell_mean(nodes.local_m[:, component])
    clock_mean = cell_mean(nodes.clock_ns)
    tau_mean = cell_mean(nodes.tau_ns)
    offset = nodes.local_m - local_mean[cells.cell]
    for first in range(3):
        for second in range(first, 3):
            value = cell_mean(offset[:, first] * offset[:, second])
            # the covariance matrix is symmetric
            covariance[:, first, second] = value
            covariance[:, second, first] = value
    tau_variance = cell_mean((nodes.tau_ns - tau_mean[cells.cell]) ** 2)
    return CellCentroids(weight=total, local_m=local_mean, clock_ns=clock_mean, covariance_m2=covariance,
                         tau_variance_ns2=tau_variance)


@njit(cache=True, nogil=True)
def _cone_light(beta, c0, c2, weight, wavelength_nm, phase_index):
    """Compute cos(theta) = 1/(beta n) and photons per nm for each band and chord node.

    The coefficients c0 and c2 are in photon nm. The chord weights, beta and
    phase index are dimensionless. Below threshold the light is zero.

    >>> one = np.ones(1)
    >>> _cone_light(one, one, -one, one, 2 * one, 2 * one)[1].tolist()
    [[0.1875]]
    """
    cones = np.empty((len(phase_index), len(beta)))
    light = np.empty_like(cones)
    for b in range(len(phase_index)):
        n = phase_index[b]
        for j in range(len(beta)):
            active = beta[j] * n > 1
            cones[b, j] = 1 / (beta[j] * n) if active else 1.
            strength = max(0., c0[j] + c2[j] / n ** 2) if active else 0.
            light[b, j] = strength * (weight[j] / wavelength_nm[b] ** 2)
    return cones, light


def cone_moments(source: SpectralLightElements, nodes: ChordNodes, cells: JointCells, *,
                 wavelength_nm: np.ndarray, phase_index: np.ndarray, layout: HarmonicLayout, max_m: int,
                 chunk: int) -> ConeMoments:
    r"""Light :math:`N_{bk}` and moments :math:`A_{bk,\ell m}` of the cells (step 5).

    .. math::
        S_{b,iq} = w_q\,\frac{\max(0,\ c_{0,i} + c_{2,i}/n_b^2)}{\lambda_b^2}\,[\beta_i n_b > 1],
        \qquad
        A_{bk,\ell m} = \sum_{iq \in k} S_{b,iq}\, P_\ell\Big(\frac{1}{\beta_i n_b}\Big)\,
                        Y_{\ell m}(\hat u'_{iq}) .

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
        The steps of the packet.
    nodes : ChordNodes
        Step 2.
    cells : JointCells
        Step 3.
    wavelength_nm, phase_index : (B,) arrays
        :math:`\lambda_b`, :math:`n_b`.
    layout : lighthit.axial_fast.HarmonicLayout
        Channels of :math:`\ell \le L`, :math:`\lvert m\rvert \le M`.
    max_m : int
        :math:`\min(L, M)`.
    chunk : int
        Nodes per block of harmonics: memory only, the sums are added in
        the order of the nodes in any case.

    Returns
    -------
    ConeMoments

    Notes
    -----
    :math:`\beta`, :math:`c_0`, :math:`c_2` and the node weights of a block
    are taken once per block, outside the loop over bands. With
    :func:`compile_joint_source` on the 2349-step packet at 32 bands the
    call takes 36-38 ms at chunk 4096 and 44-48 ms at chunk 512
    (``NUMBA_NUM_THREADS=1 python scripts/time_joint_source.py --chunk 512 4096``,
    measured 2026-12-13).

    Example
    -------
    One step of the muon of the example event, 2 m at :math:`\beta = 1`,
    :math:`n = 1.35`, 400 nm: its light is
    :math:`N = K\ell(1 - 1/n^2)/\lambda^2` (Frank-Tamm,
    :data:`lighthit.constants.FRANK_TAMM_PREFACTOR_NM_PER_M`); the moment
    at :math:`\ell = 0` is :math:`Y_{00} = 1/\sqrt{4\pi}` times :math:`N`,
    at :math:`\ell = 1`, :math:`m = 0` along :math:`\hat a` it is
    :math:`\sqrt{3/(4\pi)}\,x\,N` with :math:`x = 1/n`:

    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> frame = AxisFrame(np.zeros(3), np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]))
    >>> nodes = chord_nodes(event, np.array([0]), frame=frame, reference_ns=0.0, chord_order=2)
    >>> cells = joint_cells(nodes, cell_steps=np.array([4.0, np.inf, 1.0, np.inf, np.inf]))
    >>> moments = cone_moments(event, nodes, cells, wavelength_nm=np.array([400.0]), phase_index=np.array([1.35]),
    ...                        layout=harmonic_layout(1, 0), max_m=0, chunk=64)
    >>> from lighthit.constants import FRANK_TAMM_PREFACTOR_NM_PER_M
    >>> light = moments.photons_per_nm[0, 0]
    >>> bool(np.isclose(light, FRANK_TAMM_PREFACTOR_NM_PER_M * 2.0 * (1 - 1 / 1.35 ** 2) / 400.0 ** 2, rtol=1e-14))
    True
    >>> [round(float(a / light), 6) for a in moments.angular[0, 0]]
    [0.282095, 0.361928]
    """
    bands = len(wavelength_nm)
    count = len(cells.keys)
    starts = layout.degree_start
    angular = np.zeros((bands, count, len(layout.kept)))
    photons = np.zeros((bands, count))
    for lo in range(0, len(nodes.rows), chunk):
        hi = min(lo + chunk, len(nodes.rows))
        take = nodes.rows[lo:hi]
        harmonics = direction_harmonics(vectors=np.ascontiguousarray(nodes.direction[lo:hi]), starts=starts,
                                        recurrence_a=layout.recurrence_a, recurrence_b=layout.recurrence_b,
                                        max_m=max_m)
        cones, light = _cone_light(source.beta[take], source.coefficient0[take], source.coefficient2[take],
                                   nodes.weight[lo:hi], wavelength_nm, phase_index)
        accumulate_cone_moments(harmonics=harmonics, cones=cones, light=light,
                                cell=np.ascontiguousarray(cells.cell[lo:hi]), starts=starts, angular=angular,
                                photons=photons)
    return ConeMoments(angular=angular, photons_per_nm=photons)


def _positive(value: float, name: str, *, allow_inf: bool = False) -> float:
    """``value`` as a positive float (infinite if ``allow_inf``), or a ValueError naming it."""
    value = float(value)
    if value <= 0 or np.isnan(value) or (not allow_inf and not np.isfinite(value)):
        raise ValueError(f'{name} must be positive and finite')
    return value


def _cell_steps(*, z_step_m: float, mu_step: float, tau_step_ns: float, transverse_step_m: float) -> np.ndarray:
    r"""The (5,) array :math:`(\Delta_z, \Delta_\mu, \Delta_\tau, \Delta_\perp, \Delta_\perp)` of the cell steps."""
    transverse = _positive(transverse_step_m, 'transverse_step_m', allow_inf=True)
    return np.array([_positive(z_step_m, 'z_step_m'),
                     _positive(mu_step, 'mu_step', allow_inf=True),
                     _positive(tau_step_ns, 'tau_step_ns'),
                     transverse,
                     transverse])


def _check_settings(*, degree: int, azimuthal_degree: int, chord_order: int, chunk: int,
                    max_payload_bytes: int) -> None:
    """Raise ``ValueError`` unless every integer setting is an integer above its lower bound."""
    for value, name, lower in [(degree, 'degree', 0), (azimuthal_degree, 'azimuthal_degree', 0),
                               (chord_order, 'chord_order', 1), (chunk, 'chunk', 1),
                               (max_payload_bytes, 'max_payload_bytes', 1)]:
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < lower:
            raise ValueError(f'{name} must be an integer >= {lower}')


def _spectral_nodes(wavelength_nm: np.ndarray, phase_index: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r""":math:`\lambda_b`, :math:`n_b` as float vectors of the same length, positive and finite."""
    wavelengths = np.atleast_1d(np.asarray(wavelength_nm, float))
    phase = np.atleast_1d(np.asarray(phase_index, float))
    if (wavelengths.ndim != 1 or not len(wavelengths) or phase.shape != wavelengths.shape
            or not np.isfinite(wavelengths).all() or not np.isfinite(phase).all()
            or np.any(wavelengths <= 0) or np.any(phase <= 0)):
        raise ValueError('positive finite wavelength and phase-index vectors required')
    return wavelengths, phase


def _reference_time(source: SpectralLightElements, reference_ns: float | None) -> float:
    """:math:`t_{ref}`: ``reference_ns``, or the earliest start time of the steps."""
    reference = float(np.min(source.start_ns) if reference_ns is None else reference_ns)
    if not np.isfinite(reference):
        raise ValueError('reference_ns must be finite')
    return reference


def _frame_basis(frame: AxisFrame) -> np.ndarray:
    r"""Rows :math:`(\hat e_1, \hat e_2, \hat a)` of ``frame``; ``ValueError`` unless right-handed orthonormal."""
    basis = np.stack((frame.first, frame.second, frame.axis))
    if (np.asarray(frame.centre_m).shape != (3,) or not np.isfinite(frame.centre_m).all()
            or not np.isfinite(basis).all() or not np.allclose(basis @ basis.T, np.eye(3), atol=FRAME_ROUNDOFF)
            or not np.isclose(np.linalg.det(basis), 1., atol=FRAME_ROUNDOFF)):
        raise ValueError('frame must be a finite right-handed orthonormal basis')
    return basis


def payload_bytes(*, count: int, bands: int, channels: int) -> int:
    r"""Size of ``count`` cells of :class:`JointSource`, bytes.

    Per cell, in float64 or int64 (:data:`FLOAT_BYTES`): ``angular``
    :math:`B C`, ``photons_per_nm`` :math:`B`, ``keys`` 5, ``points_m`` 3,
    ``times_ns`` 1, ``local_covariance_m2`` 9, ``residual_variance_ns2`` 1 and
    ``coefficient0_weight`` 1:

    .. math::
        8\,K\,\big(B(C + 1) + 20\big).

    Example
    -------
    One cell, 2 bands, 3 channels: :math:`8 (2 \cdot 4 + 20) = 224`.

    >>> payload_bytes(count=1, bands=2, channels=3)
    224
    """
    return count * FLOAT_BYTES * (bands * (channels + 1) + 5 + 3 + 1 + 9 + 1 + 1)


def _summary(*, source: SpectralLightElements, rows: np.ndarray, nodes: ChordNodes, cells: JointCells,
             centroids: CellCentroids, cell_steps: np.ndarray, payload: int) -> JointSourceSummary:
    """The metadata of the compilation."""
    count = len(cells.keys)
    covariance = centroids.covariance_m2
    transverse_rms_max_m = float(np.sqrt(np.max(covariance[:, 0, 0] + covariance[:, 1, 1]))) if count else 0.
    residual_rms_max_ns = float(np.sqrt(centroids.tau_variance_ns2.max())) if count else 0.
    return JointSourceSummary(
        source_rows=int(len(source)), emitting_rows=int(len(rows)), quadrature_points=int(len(nodes.rows)),
        occupied_cells=int(count), point_compression_ratio=float(len(nodes.rows) / max(count, 1)),
        z_step_m=float(cell_steps[0]), mu_step=float(cell_steps[1]), tau_step_ns=float(cell_steps[2]),
        transverse_step_m=float(cell_steps[3]), transverse_rms_max_m=transverse_rms_max_m,
        residual_rms_max_ns=residual_rms_max_ns, azimuth_symmetry_assumed=False,
        spectral_beta_threshold_exact=True, payload_bytes=int(payload))


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def compile_joint_source(source: SpectralLightElements, wavelength_nm: np.ndarray, phase_index: np.ndarray, *,
                         z_step_m: float, mu_step: float, tau_step_ns: float, transverse_step_m: float,
                         degree: int, azimuthal_degree: int, chord_order: int = CHORD_ORDER,
                         frame: AxisFrame | None = None, reference_ns: float | None = None, chunk: int = 4096,
                         max_payload_bytes: int = MAX_PAYLOAD_BYTES) -> JointSource:
    r"""Joint source of the steps of a packet (steps 1-6 of the module docstring).

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
        The steps of the packet.
    wavelength_nm, phase_index : (B,) arrays
        :math:`\lambda_b`, :math:`n_b`, positive.
    z_step_m, mu_step, tau_step_ns : float
        :math:`\Delta_z`, m, :math:`\Delta_\mu`, :math:`\Delta_\tau`, ns;
        the route's are ``JointMuonConfig.ge2_z_step_m``, ``inf`` (one
        cosine cell) and ``ge2_tau_step_ns``.
    transverse_step_m : float
        :math:`\Delta_\perp`, m; ``inf``: one transverse cell.
    degree, azimuthal_degree : int
        :math:`L` and :math:`M` of the moments, those of the tables of
        order :math:`\ge 2`.
    chord_order : int
        :math:`Q`, :data:`CHORD_ORDER`.
    frame : lighthit.axial_source.AxisFrame, optional
        The frame; :meth:`lighthit.axial_source.AxisFrame.of` of the
        emitting steps at :math:`n_{max}` by default (required for a dark
        packet).
    reference_ns : float, optional
        :math:`t_{ref}`, ns; the earliest start time of the steps by default.
    chunk : int
        Nodes per block of step 5 (the sums do not depend on it; 4096
        nodes and :math:`L = 32`, :math:`M = 4` are blocks of 9 MB).
        Measured on a 2349-step packet at 32 bands: 54.8 ms at 512, 44.6 ms
        at 4096, no faster above (``NUMBA_NUM_THREADS=1 python
        scripts/time_joint_source.py``, 2026-12-12).
    max_payload_bytes : int
        Largest size of the cells, bytes; above it :class:`SourceTooLarge`
        is raised and the route takes the axial basis for that
        packet. :data:`MAX_PAYLOAD_BYTES`.

    Returns
    -------
    JointSource

    Notes
    -----
    The size of the cells is given by :func:`payload_bytes`.

    Example
    -------
    The shower of the example event at one wavelength:

    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> shower = event.subset(event.uid >= 5)
    >>> joint = compile_joint_source(shower, [400.0], [1.35], z_step_m=0.5, mu_step=np.inf, tau_step_ns=0.5,
    ...                              transverse_step_m=np.inf, degree=4, azimuthal_degree=2)
    >>> joint.summary.occupied_cells, joint.summary['emitting_rows']
    (3, 3)
    >>> joint.angular.shape, bool(np.isclose(joint.photons_per_nm.sum(), np.sum(
    ...     (shower.coefficient0 + shower.coefficient2 / 1.35 ** 2) / 400.0 ** 2)))
    ((1, 3, 19), True)
    """
    cell_steps = _cell_steps(z_step_m=z_step_m, mu_step=mu_step, tau_step_ns=tau_step_ns,
                             transverse_step_m=transverse_step_m)
    _check_settings(degree=degree, azimuthal_degree=azimuthal_degree, chord_order=chord_order, chunk=chunk,
                    max_payload_bytes=max_payload_bytes)
    wavelengths, phase = _spectral_nodes(wavelength_nm, phase_index)
    reference = _reference_time(source, reference_ns)
    max_m = min(degree, azimuthal_degree)
    layout = harmonic_layout(degree, max_m)

    # 1. emitting steps and the frame
    emitting = emitting_steps(source, phase)
    rows = np.flatnonzero(emitting)
    if frame is None:
        if not len(rows):
            raise ValueError('an explicit frame is required for an empty/dark source')
        frame = AxisFrame.of(source.subset(emitting).field(0, phase_index=float(phase.max())))
    basis = _frame_basis(frame)

    # 2. chord nodes
    nodes = chord_nodes(source, rows, frame=frame, reference_ns=reference, chord_order=chord_order)

    # 3. occupied cells, within the payload
    cells = joint_cells(nodes, cell_steps)
    payload = payload_bytes(count=len(cells.keys), bands=len(wavelengths), channels=len(layout.kept))
    if payload > max_payload_bytes:
        raise SourceTooLarge(f'joint source payload {payload} exceeds max_payload_bytes={max_payload_bytes}; '
                             'use coarser cell steps or the axial-slice basis for this packet')

    # 4. centroids
    centroids = cell_centroids(source, nodes, cells)

    # 5. cone moments
    moments = cone_moments(source, nodes, cells, wavelength_nm=wavelengths, phase_index=phase, layout=layout,
                           max_m=max_m, chunk=chunk)

    # 6. points of the cells
    points_m = frame.centre_m + centroids.local_m @ basis
    summary = _summary(source=source, rows=rows, nodes=nodes, cells=cells, centroids=centroids,
                       cell_steps=cell_steps, payload=payload)
    return JointSource(frame=frame, keys=cells.keys, points_m=points_m, times_ns=centroids.clock_ns,
                       angular=moments.angular, photons_per_nm=moments.photons_per_nm,
                       local_covariance_m2=centroids.covariance_m2,
                       residual_variance_ns2=centroids.tau_variance_ns2,
                       coefficient0_weight=centroids.weight, wavelength_nm=wavelengths, phase_index=phase,
                       kept=layout.kept, degree=degree, azimuthal_degree=max_m, reference_ns=reference,
                       summary=summary)
