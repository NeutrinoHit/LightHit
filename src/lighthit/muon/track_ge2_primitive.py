r"""Order :math:`\ge 2` of a straight piece of the primary muon at one OM: the point response and its primitive.

Why
---
The light scattered two and more times (order :math:`\ge 2`) that an OM
counts from a straight piece of the primary is an integral over the piece of
the response to a point of the cone that moves with the muon. The directional
tables of the RTE (``docs/directional-tables.md``) give that point response
at any distance; a piece of the route may be hundreds of metres long and the
route has thousands of (piece, OM) pairs per muon. This module computes the
point response of the spectral cone of a muon (:func:`cone_point_evaluator`)
and its integral along the track from the first panel edge to any point,
the *primitive* (:class:`SegmentPrimitive`): the response of any piece is
then a difference of two primitives. Rows of ten OM looks
(:func:`build_track_ge2_orientation_row`) are the rows of the disk atlas of
:mod:`lighthit.muon.track_ge2_atlas`.

Notation
--------
==========================================  ====================================  ============
symbol                                      name in the code                      unit
==========================================  ====================================  ============
:math:`\rho`                                distance of the OM from the line      m
                                            (``impact_m``)
:math:`u`                                   axial position of the OM minus that   m
                                            of the emitter (``u_m``); the
                                            emitter is at :math:`(0, 0, -u)`
                                            in the frame of the OM
:math:`r = \sqrt{\rho^2 + u^2}`             distance of the emitter from the      m
                                            OM
:math:`\kappa`                              emission clock, ns per metre of       ns/m
                                            track (``clock_ns_per_m``),
                                            :math:`1/(\beta c)`
:math:`t_c`                                 time of the muon at the closest       ns
                                            point (``closest_time_ns``)
:math:`\omega`                              frequency (``omega_per_ns``)          rad/ns
:math:`\hat n`                              look of the OM in the frame of the    1
                                            track: :math:`\hat e_x` towards the
                                            OM, :math:`\hat e_z` along the track
:math:`b,\ \lambda_b, \ w_b,\ \eta_b`       wavelength node, its wavelength and   nm, nm, 1
                                            weight, OM efficiency
:math:`n_b`                                 phase index                           1
:math:`A`                                   effective area of the OM              m^2
:math:`h_{b\ell}`                           axial harmonics of the cone per       1/nm^2
                                            unit :math:`c_0` (``harmonics``)
:math:`t_{b,\ell\lambda |\mu|}(r, \omega)`  order :math:`\ge 2` directional       1/m^2
                                            table of node :math:`b`
:math:`\alpha_\lambda`                      Legendre coefficients of the          1
                                            acceptance
:math:`g(u, \omega)`                        point response: spectrum at the OM    1/nm
                                            per unit :math:`c_0` of a point at
                                            :math:`u`, relative to its emission
:math:`f_m(\hat n)`                         the ten monomials                     1
                                            :math:`n_x^i n_z^j`, :math:`i + j
                                            \le 3` (:func:`look_polynomials`)
:math:`[u_k, u_{k+1}]`                      panel :math:`k` of the track          m
                                            (``edges_m``)
:math:`P(u, \omega)`                        primitive (:meth:`SegmentPrimitive.   m/nm
                                            primitive`)
:math:`c_0'`                                :math:`c_0` per metre of the piece    photons nm/m
                                            (``coefficient0_per_m``)
==========================================  ====================================  ============

Method
------
1. **Cone** (:func:`cone_harmonics`). A point of the track with velocity
   :math:`\beta` emits at node :math:`b` the yield
   :math:`c_0(1 - 1/(\beta n_b)^2)/\lambda_b^2` per nm on the cone
   :math:`\cos\theta_c = 1/(\beta n_b)` about the track. The ring
   :math:`\delta(\cos\theta - \cos\theta_c)/2\pi` has the axial harmonics
   :math:`Y_{\ell 0}(\theta_c)`, so

   .. math::
       h_{b\ell} = \sqrt{\frac{2\ell + 1}{4\pi}}\,
           P_\ell\Big(\frac{1}{\beta n_b}\Big)\,
           \frac{1 - 1/(\beta n_b)^2}{\lambda_b^2},
       \qquad h_{b\ell} = 0 \ \text{for}\ \beta n_b \le 1 .

2. **Point response** (:func:`cone_point_evaluator`). The OM at
   :math:`(\rho, 0, u)` from the emitter, :math:`\hat r = (\rho, 0, u)/r`.
   In the frame whose polar axis is :math:`\hat r` the axial source has the
   harmonics :math:`h_{b\ell} R_{\ell\mu}`, with
   :math:`R_{\ell 0} = d^\ell_{00}(\gamma)`,
   :math:`R_{\ell\mu} = \sqrt 2 (-1)^\mu d^\ell_{\mu 0}(\gamma)` and
   :math:`\cos\gamma = u/r` (the real rotation of :mod:`lighthit.rotation`),
   and the look :math:`\hat n` rotated into it is :math:`\hat n'`. The
   response (``docs/directional-tables.md``, equation (*)) is

   .. math::
       g(u, \omega) = A \sum_b w_b \eta_b \sum_{\ell, \lambda, \mu}
           \alpha_\lambda\, t_{b,\ell\lambda|\mu|}(r, \omega)\,
           Y_{\lambda\mu}(\hat n')\, R_{\ell\mu}\, h_{b\ell},

   with the radial spline of the pack (:mod:`lighthit.ge2_kernel_store`)
   for :math:`t` inside the radial window :math:`[r_{min}, r_{max}]` of the
   tables. A point outside the window contributes nothing to the
   integral: the light of points beyond :math:`r_{max}` is not computed,
   and every result says so through its window. Points closer than :math:`r_{min}` are
   refused, or with ``near_field=True`` take the table at :math:`r_{min}`
   along the same directions (:mod:`lighthit.near_field`).
3. **Emission clock.** The emitter at :math:`u` passes at
   :math:`t_c - \kappa u`, so the spectrum of a piece relative to
   :math:`t_c` is

   .. math::
       S(\omega) = c_0' e^{i\omega t_c}\int_{u_e}^{u_s}
           g(u, \omega)\, e^{-i\omega\kappa u}\, du,

   with :math:`u_s \ge u_e` the start and the end of the piece (the track
   coordinate grows as :math:`u` falls). Units: :math:`g` is
   :math:`A\,w_b\,t\,h` = m^2 nm (1/m^2) (1/nm^2) = 1/nm, so
   :math:`\int g\,du` is m/nm and :math:`c_0'` [photons nm/m] times it is
   photons.
4. **Primitive** (:class:`SegmentPrimitive`). On every panel
   :math:`g\,e^{-i\omega\kappa u}` is sampled at :math:`p` Gauss-Legendre
   nodes and interpolated by a Legendre series of degree :math:`p - 1`
   (:func:`legendre_panel_primitive`):

   .. math::
       g\,e^{-i\omega\kappa u} \approx \sum_{n<p} a_{kn} P_n(\xi), \qquad
       \xi = \frac{2(u - u_k)}{u_{k+1} - u_k} - 1,

   integrated exactly. With :math:`G_k(\xi)` its integral from
   :math:`\xi = -1` and the prefix :math:`\Pi_k = \sum_{k' < k} G_{k'}(1)`,

   .. math::
       P(u) = \Pi_k + G_k(\xi(u)), \qquad
       S(\omega) = c_0' e^{i\omega t_c}\,[P(u_s) - P(u_e)] .

   An end beyond the first or the last edge is clamped to it: the row ends
   at the radial window.
5. **Looks** (:func:`look_polynomials`, :func:`orientation_basis_looks`).
   The acceptance is a polynomial of degree :math:`\le 3` in the arrival
   cosine, so :math:`g` is a polynomial of degree 3 in :math:`\hat n`; the
   mirror symmetry :math:`n_y \to -n_y` of the track and the OM and
   :math:`n_y^2 = 1 - n_x^2 - n_z^2` leave the ten monomials
   :math:`f_m = n_x^i n_z^j`. Ten looks :math:`\hat n_k` are chosen by a
   pivoted QR among candidates, and
   :math:`g^m = \sum_k (M^{-1})_{mk} g(\hat n_k)`,
   :math:`M_{km} = f_m(\hat n_k)`, gives the response of any look,
   :math:`g(\hat n) = \sum_m f_m(\hat n)\, g^m`, exactly.
6. **Row** (:func:`build_track_ge2_orientation_row`): the primitives of the
   ten :math:`g^m` on the panels of :func:`track_ge2_axial_edges`, one
   :class:`SegmentPrimitive` with :math:`10 W` columns (monomial major).
   The edges follow two rules. With :math:`u = \rho\sinh\psi` the panels
   have equal steps in :math:`\psi` of at most ``asinh_step`` (a panel
   subtends at most that angle at the OM); each is then split into parts of
   at most ``max_panel_m``, which bounds the flight phase
   :math:`\omega\kappa\,du` across a panel.

The errors are those of the tables (angular degree, wavelength nodes,
frequencies, radial spline) and of the Legendre interpolation on the panels;
the Legendre series is exact for a polynomial of degree :math:`p - 1` per
panel (``tests/test_track_ge2_primitive.py``). Docs: ``docs/muon-ge2.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from .._jit import njit
from numpy.polynomial.legendre import leggauss, legint, legval, legvander
from scipy.linalg import qr
from scipy.special import eval_legendre

from .._directional_numba import real_harmonics_full_into, wigner_d_into, wigner_start_norms
from ..constants import C_VACUUM_M_PER_NS

__all__ = ["MONOMIALS", "CANDIDATE_COSINES", "CANDIDATE_AZIMUTHS", "RADIAL_ROUNDOFF", "PANEL_ORDER", "MAX_PANEL_M",
           "ASINH_STEP",
           "PanelPrimitive", "SegmentPrimitive", "legendre_panel_primitive", "panel_points", "cone_harmonics",
           "ConePointResponse", "cone_point_evaluator", "cone_many_looks", "cone_angular_rows",
           "cone_band_values", "cone_points", "look_polynomials",
           "orientation_basis_looks", "track_ge2_axial_edges", "build_track_ge2_orientation_row",
           "uniform_ge2_bundle"]

#: Number of monomials :math:`n_x^i n_z^j`, :math:`i + j \le 3` (step 5).
MONOMIALS = 10

#: Candidate looks of :func:`orientation_basis_looks`: this many cosines
#: :math:`n_z` from -1 to 1 times :data:`CANDIDATE_AZIMUTHS` azimuths from 0
#: to :math:`\pi`. Any set whose monomial matrix has rank 10 works; the looks
#: of the data bundle's atlas come from this one (condition number of
#: :math:`M` 26.96, ``tests/test_track_ge2_primitive.py``). Sets with half, twice
#: and four times the cosines and azimuths give 24.3, 24.1 and 26.6
#: (``python scripts/muon_bound_settings.py``): it multiplies a round-off of
#: 1e-16, so a denser set gains nothing.
CANDIDATE_COSINES = 21
CANDIDATE_AZIMUTHS = 25

#: Relative roundoff of a distance :math:`\sqrt{\rho^2 + u^2}` against
#: :math:`r_{min}`: ``np.hypot`` is within one ulp, at most
#: :math:`\epsilon r`, and the product :math:`r_{min}(1 - \cdot)` rounds
#: once more; a point at :math:`r_{min}` passes with :math:`2\epsilon`.
RADIAL_ROUNDOFF = 2 * np.finfo(float).eps

#: Gauss-Legendre order :math:`p` of the panels of :class:`SegmentPrimitive`
#: by default: exact for a Legendre series of degree 7 per panel. The data
#: bundle's atlas uses 10 (``tools/tables/build_track_ge2_atlas.py
#: --order``). At 3 to 200 m from the track the largest error of a piece is
#: 4.5e-2, 6.8e-3, 8e-4 and 2.3e-4 of its charge at any frequency for the
#: orders 6, 8, 10 and 12, and below 5e-7 in the charge from order 8 on
#: (``python scripts/atlas_settings.py ge2``; ``docs/muon-ge2.md``).
PANEL_ORDER = 8

#: Longest panel of :func:`track_ge2_axial_edges`, m, and the largest step
#: of the angle variable :math:`\psi` (step 6): the settings of the data bundle's
#: atlas. The angle step rules near the track, the longest panel far from it:
#: twice the step raises the largest error of the spectrum from 8e-4 to 1.6e-2
#: at 10 m, panels of 8 m from 5e-4 to 5.8e-2 at 200 m
#: (``python scripts/atlas_settings.py ge2``; ``docs/muon-ge2.md``).
MAX_PANEL_M = 4.0
ASINH_STEP = 0.15


# ---------------------------------------------------------------------------
# Steps 3-4: the primitive along the track
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PanelPrimitive:
    r"""Integrated Legendre series of the panels and their prefixes (step 4).

    Attributes
    ----------
    integrated_coefficients : (K, p + 1, C) complex array
        Legendre coefficients of :math:`G_k(\xi)`, the integral from
        :math:`\xi = -1`, in m; ``C`` columns (frequencies, or monomials
        times frequencies).
    prefix : (K + 1, C) complex array
        :math:`\Pi_k`, the integral over the panels before :math:`k`.
    """
    integrated_coefficients: np.ndarray
    prefix: np.ndarray


def panel_points(edges_m: np.ndarray, order: int) -> np.ndarray:
    r"""Gauss-Legendre points of every panel, panel by panel (step 4).

    .. math::
        u_{ki} = u_k + h_k (\xi_i + 1), \qquad h_k = \frac{u_{k+1} - u_k}{2},

    :math:`\xi_i` the nodes of order :math:`p` on :math:`[-1, 1]`.

    Parameters
    ----------
    edges_m : (K + 1,) array
        Increasing panel edges :math:`u_k`, m.
    order : int
        :math:`p`.

    Returns
    -------
    (K p,) array
        :math:`u_{ki}`, m.

    Example
    -------
    >>> panel_points(np.array([0.0, 2.0]), 2).round(4).tolist()
    [0.4226, 1.5774]
    """
    nodes, _ = leggauss(order)
    edges = np.asarray(edges_m, float)
    half = np.diff(edges) / 2
    return (edges[:-1, None] + half[:, None] * (nodes[None, :] + 1)).ravel()


def legendre_panel_primitive(values: np.ndarray, edges_m: np.ndarray, order: int) -> PanelPrimitive:
    r"""Legendre series of samples on every panel, integrated, and the panel prefixes (step 4).

    On panel :math:`k` the samples :math:`v(\xi_i)` at the :math:`p` nodes
    give the interpolating series :math:`\sum_{n<p} a_{kn} P_n(\xi)`,
    :math:`a = V^{-1} v` with the Vandermonde matrix
    :math:`V_{in} = P_n(\xi_i)`. Its integral

    .. math::
        G_k(\xi) = h_k \int_{-1}^{\xi} \sum_n a_{kn} P_n(\xi')\, d\xi'

    is a Legendre series of degree :math:`p` (:func:`numpy.polynomial.legendre.legint`,
    shifted so that :math:`G_k(-1) = 0`), and
    :math:`\Pi_{k+1} = \Pi_k + G_k(1)`, :math:`\Pi_0 = 0`.

    Parameters
    ----------
    values : (K, p, C) complex array
        Samples at :func:`panel_points`, panel by panel.
    edges_m : (K + 1,) array
        Panel edges, m.
    order : int
        :math:`p`.

    Returns
    -------
    PanelPrimitive

    Example
    -------
    The integral of 1 over two panels of 1 m:

    >>> edges = np.array([0.0, 1.0, 2.0])
    >>> primitive = legendre_panel_primitive(np.ones((2, 3, 1), complex), edges, 3)
    >>> primitive.prefix[:, 0].real.tolist()
    [0.0, 1.0, 2.0]
    """
    nodes, _ = leggauss(order)
    half = np.diff(np.asarray(edges_m, float)) / 2
    # a_{kn} = sum_i (V^{-1})_{ni} v(xi_i) on every panel k
    coefficients = np.einsum('ab,pbf->paf', np.linalg.inv(legvander(nodes, order - 1)), values)
    # G_k(xi) = h_k int_{-1}^{xi}: integrate, then remove the value at xi = -1
    integrated = np.stack([legint(c, axis=0) for c in coefficients]) * half[:, None, None]
    integrated[:, 0, :] -= np.stack([legval(-1, c) for c in integrated])
    # Pi_{k+1} = Pi_k + G_k(1)
    panel_integral = np.stack([legval(1, c) for c in integrated])
    prefix = np.vstack([np.zeros((1, values.shape[2]), complex), np.cumsum(panel_integral, axis=0)])
    return PanelPrimitive(integrated_coefficients=integrated, prefix=prefix)


def _primitive_of_samples(values: np.ndarray, u_m: np.ndarray, edges_m: np.ndarray, omega_per_ns: np.ndarray, *,
                          order: int, clock_ns_per_m: float) -> PanelPrimitive:
    r"""Primitive of :math:`g\,e^{-i\omega\kappa u}` from the samples :math:`g` at :func:`panel_points` (steps 3-4).

    ``values`` is (N, C) with ``C`` columns whose frequencies are
    ``omega_per_ns`` (C,); it is changed in place by the clock factor.
    """
    values *= np.exp(-1j * u_m[:, None] * clock_ns_per_m * omega_per_ns)
    return legendre_panel_primitive(values.reshape(len(edges_m) - 1, order, values.shape[1]), edges_m, order)


def _check_panels(edges: np.ndarray, omega: np.ndarray, order: int, clock_ns_per_m: float) -> None:
    """Refuse edges, frequencies, order or clock slope outside the domain of :meth:`SegmentPrimitive.build`."""
    if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0) or not np.isfinite(edges).all():
        raise ValueError('edges must be finite and increasing')
    if (omega.ndim != 1 or not len(omega) or omega[0] != 0 or not np.isfinite(omega).all()
            or np.any(np.diff(omega) <= 0)):
        raise ValueError('omega must start at zero and increase')
    if not isinstance(order, int) or order < 2 or clock_ns_per_m <= 0 or not np.isfinite(clock_ns_per_m):
        raise ValueError('invalid quadrature order or clock slope')


@dataclass
class SegmentPrimitive:
    r"""The primitive :math:`P(u, \omega)` of a point response along a track (steps 3-4).

    Attributes
    ----------
    edges_m : (K + 1,) array
        Panel edges :math:`u_k`, m.
    integrated_coefficients : (K, p + 1, C) complex array
        Legendre coefficients of :math:`G_k`, as in :class:`PanelPrimitive`.
    prefix : (K + 1, C) complex array
        :math:`\Pi_k`.
    omega_per_ns : (C,) array
        :math:`\omega` of every column, rad/ns; a row of ten monomials
        repeats the frequencies ten times.
    clock_ns_per_m : float
        :math:`\kappa`, ns/m.
    """
    edges_m: np.ndarray
    integrated_coefficients: np.ndarray
    prefix: np.ndarray
    omega_per_ns: np.ndarray
    clock_ns_per_m: float

    @classmethod
    def build(cls, evaluator: Callable[[np.ndarray], np.ndarray], edges_m: np.ndarray,
              omega_per_ns: np.ndarray, *, order: int = PANEL_ORDER,
              clock_ns_per_m: float = 1 / C_VACUUM_M_PER_NS) -> SegmentPrimitive:
        r"""The primitive of a point response :math:`g(u, \omega)` with the emission clock (steps 3-4).

        The samples are :math:`g(u_{ki}, \omega)\, e^{-i\omega\kappa u_{ki}}`
        (the emitter at :math:`u` passes at :math:`t_c - \kappa u`), then
        :func:`legendre_panel_primitive`.

        Parameters
        ----------
        evaluator : callable
            :math:`g`: maps the points ``u`` (N,) to (N, W) complex, finite.
        edges_m : (K + 1,) array
            Finite increasing panel edges, m.
        omega_per_ns : (W,) array
            Increasing frequencies from 0, rad/ns.
        order : int
            :math:`p \ge 2`.
        clock_ns_per_m : float
            :math:`\kappa > 0`, ns/m; :math:`1/c` by default (:math:`\beta = 1`).

        Returns
        -------
        SegmentPrimitive

        Example
        -------
        A constant response at :math:`\omega = 0`: the primitive is the length.

        >>> row = SegmentPrimitive.build(lambda u: np.ones((len(u), 1)), [-2.0, 0.0, 3.0], [0.0])
        >>> round(float(row.primitive(1.5)[0].real), 12)
        3.5
        """
        edges = np.asarray(edges_m, float)
        omega = np.asarray(omega_per_ns, float)
        _check_panels(edges, omega, order, clock_ns_per_m)
        u = panel_points(edges, order)
        response = np.array(evaluator(u), complex, copy=True)
        if response.shape != (len(u), len(omega)) or not np.isfinite(response).all():
            raise ValueError('point evaluator must return finite (points, frequencies)')
        panels = _primitive_of_samples(response, u, edges, omega, order=order, clock_ns_per_m=clock_ns_per_m)
        return cls(edges_m=edges, integrated_coefficients=panels.integrated_coefficients, prefix=panels.prefix,
                   omega_per_ns=omega, clock_ns_per_m=float(clock_ns_per_m))

    def primitive(self, u_m: float | np.ndarray) -> np.ndarray:
        r""":math:`P(u) = \Pi_k + G_k(\xi(u))`, with :math:`u` clamped to the edges (step 4).

        Parameters
        ----------
        u_m : float or array
            Finite :math:`u`, m.

        Returns
        -------
        (..., C) complex array
            :math:`P(u)` per column, m/nm for a point response per unit
            :math:`c_0`.

        Example
        -------
        >>> row = SegmentPrimitive.build(lambda u: np.ones((len(u), 1)), [0.0, 1.0], [0.0])
        >>> (row.primitive([-1.0, 0.25, 9.0])[:, 0].real.round(12) + 0.0).tolist()
        [0.0, 0.25, 1.0]
        """
        u = np.asarray(u_m, float)
        if not np.isfinite(u).all():
            raise ValueError('nonfinite endpoint')
        flat = np.clip(u.ravel(), self.edges_m[0], self.edges_m[-1])
        panel = np.clip(np.searchsorted(self.edges_m, flat, side='right') - 1, 0, len(self.edges_m) - 2)
        xi = 2 * (flat - self.edges_m[panel]) / (self.edges_m[panel + 1] - self.edges_m[panel]) - 1
        # legval with tensor=False broadcasts the columns and the ends
        coefficients = self.integrated_coefficients[panel].transpose(1, 2, 0)
        value = legval(xi[None, :], coefficients, tensor=False).T + self.prefix[panel]
        return value.reshape(u.shape + (len(self.omega_per_ns),))

    def segment(self, u_start_m: float | np.ndarray, u_end_m: float | np.ndarray, *,
                closest_time_ns: float | np.ndarray = 0., coefficient0_per_m: float | np.ndarray = 1.) -> np.ndarray:
        r"""Spectrum of a piece, :math:`S = c_0' e^{i\omega t_c}[P(u_s) - P(u_e)]` (step 4).

        Parameters
        ----------
        u_start_m, u_end_m : float or array
            :math:`u_s \ge u_e`, m; clamped to the edges, and the light of
            the part of a piece beyond the radial window is not computed.
        closest_time_ns : float or array
            :math:`t_c`, ns.
        coefficient0_per_m : float or array
            :math:`c_0'`.

        Returns
        -------
        (..., C) complex array
            :math:`S(\omega)`.

        Example
        -------
        >>> row = SegmentPrimitive.build(lambda u: np.ones((len(u), 1)), [-1.0, 1.0], [0.0])
        >>> round(float(row.segment(0.5, -0.25, coefficient0_per_m=2.0)[0].real), 12)
        1.5
        """
        start, end = np.broadcast_arrays(np.asarray(u_start_m, float), np.asarray(u_end_m, float))
        if np.any(start < end):
            raise ValueError('u_start must not be below u_end')
        value = self.primitive(start) - self.primitive(end)
        return (value * np.asarray(coefficient0_per_m)[..., None]
                * np.exp(1j * np.asarray(closest_time_ns)[..., None] * self.omega_per_ns))


# ---------------------------------------------------------------------------
# Steps 1-2: the cone and the point response
# ---------------------------------------------------------------------------

def cone_harmonics(wavelength_nm: np.ndarray, phase_index: np.ndarray, *, beta: float, degree: int) -> np.ndarray:
    r"""Axial harmonics :math:`h_{b\ell}` of the cone of a point with velocity :math:`\beta`, per unit :math:`c_0` (step 1).

    .. math::
        h_{b\ell} = \sqrt{\frac{2\ell + 1}{4\pi}}\, P_\ell\Big(\frac{1}{\beta n_b}\Big)\,
            \frac{1 - 1/(\beta n_b)^2}{\lambda_b^2}, \qquad 0 \ \text{for}\ \beta n_b \le 1 .

    Parameters
    ----------
    wavelength_nm, phase_index : (B,) arrays
        :math:`\lambda_b`, nm, and :math:`n_b`.
    beta : float
        :math:`\beta`.
    degree : int
        Highest :math:`\ell`.

    Returns
    -------
    (B, degree + 1) array
        :math:`h_{b\ell}`, 1/nm^2.

    Example
    -------
    :math:`\ell = 0` is the yield over :math:`\sqrt{4\pi}`; below the threshold nothing:

    >>> h = cone_harmonics(np.array([400.0, 400.0]), np.array([1.5, 0.9]), beta=1.0, degree=1)
    >>> bool(np.isclose(h[0, 0] * np.sqrt(4 * np.pi), (1 - 1 / 1.5**2) / 400.0**2)), h[1].tolist()
    (True, [0.0, 0.0])
    """
    ell = np.arange(degree + 1)
    harmonics = np.empty((len(wavelength_nm), degree + 1))
    for node, (wavelength_nm_b, n_phase) in enumerate(zip(wavelength_nm, phase_index)):
        if beta * n_phase <= 1:
            harmonics[node] = np.zeros(degree + 1)
            continue
        # yield (1 - 1/(beta n)^2)/lambda^2 on the cone cos(theta_c) = 1/(beta n)
        coefficient = (1 - 1 / (beta * n_phase) ** 2) / wavelength_nm_b ** 2
        harmonics[node] = np.sqrt((2 * ell + 1) / (4 * np.pi)) * eval_legendre(ell, 1 / (beta * n_phase)) * coefficient
    return harmonics


@dataclass(frozen=True)
class ConePointResponse:
    r"""The point response :math:`g(u, \omega)` of a cone at one distance from the line (step 2).

    Call it with the positions :math:`u` (N,): it returns (N, W) for one
    look, (looks, N, W) for several.

    Attributes
    ----------
    bundle : dict
        Order :math:`\ge 2` pack bundle (:mod:`lighthit.ge2_kernel_store`).
    impact_m : float
        :math:`\rho`, m.
    looks : (K, 3) array
        Unit looks :math:`\hat n` in the frame of the track.
    single_look : bool
        A single look was given (the result has no look axis).
    harmonics : (B, L + 1) array
        :math:`h_{b\ell}`, 1/nm^2.
    weights : (B,) array
        :math:`w_b \eta_b A`, nm m^2.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`.
    backend : str
        ``"fused-looks"`` (:func:`cone_many_looks`) or ``"generic"``
        (:func:`lighthit.basis_response.response_per_band`, the reference).
    near_field : bool
        Points closer than :math:`r_{min}` take the table at :math:`r_{min}`.
    radial_window_m : (float, float)
        :math:`(r_{min}, r_{max})` of the tables, m.
    start_norm : array
        :func:`lighthit._directional_numba.wigner_start_norms` of :math:`L_A`.
    """
    bundle: dict
    impact_m: float
    looks: np.ndarray
    single_look: bool
    harmonics: np.ndarray
    weights: np.ndarray
    alpha: np.ndarray
    backend: str
    near_field: bool
    radial_window_m: tuple[float, float]
    start_norm: np.ndarray

    def __call__(self, u: np.ndarray) -> np.ndarray:
        r""":math:`g(u, \omega)` at the points ``u`` (step 2).

        Parameters
        ----------
        u : (N,) array
            :math:`u`, m.

        Returns
        -------
        (N, W) or (K, N, W) complex array
            :math:`g`, 1/nm per unit :math:`c_0`.
        """
        bundle = self.bundle
        low, high = self.radial_window_m
        impact = self.impact_m
        u = np.asarray(u, float)
        if not self.near_field and impact < low and np.any(np.hypot(impact, u) < low * (1 - RADIAL_ROUNDOFF)):
            raise ValueError('track point closer than the validated radial minimum')
        if self.backend == 'fused-looks':
            result = cone_many_looks(
                impact=float(impact), u=u, looks=self.looks, harmonics=self.harmonics, weights=self.weights,
                alpha=np.asarray(self.alpha, float), pair_lambda=bundle['pair_lambda'], pair_mu=bundle['pair_mu'],
                log_r=bundle['log_r'], coefficients=bundle['coefficients'], absorption=bundle['absorption'],
                velocity=bundle['speed'], omega=bundle['omega'], flight=bundle['phase'] == 'flight',
                start_norm=self.start_norm,
                max_out=int(bundle['acceptance_degree']), radial_low=float(low), radial_high=float(high),
                clamp_low=0. if self.near_field else float(low))
            return result[0] if self.single_look else result
        return self._generic(u)

    def _generic(self, u: np.ndarray) -> np.ndarray:
        """The same response through the axial-source route of :mod:`lighthit.basis_response`."""
        from ..axial_source import AxialSource, AxisFrame, channel_index
        from ..basis_response import response_per_band
        bundle = self.bundle
        degree = int(bundle['degree'])
        omega = bundle['omega']
        looks = self.looks
        frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0., 0., 1.]), first=np.array([1., 0., 0.]),
                          second=np.array([0., 1., 0.]))
        channels = channel_index(degree, 0)
        sources = [AxialSource(frame=frame, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)),
                               channels=np.broadcast_to(h[None, :, None], (1, degree + 1, len(omega)))
                               .astype(complex).copy(),
                               kept=channels.flat_index, channel_degree=channels.degree, degree=degree,
                               azimuthal_degree=0, reference_ns=0., summary={})
                   for h in self.harmonics]
        receivers = np.column_stack([np.full(len(u), self.impact_m), np.zeros(len(u)), u])
        scale = np.broadcast_to(self.weights[:, None], (len(self.weights), len(u) * len(looks))).copy()
        result = response_per_band(bundle, sources, receivers_m=np.tile(receivers, (len(looks), 1)),
                                   look_directions=np.repeat(looks, len(u), axis=0), alpha=self.alpha,
                                   out_scale=scale, radial_window_m=self.radial_window_m,
                                   channel_dtype=np.complex128).T.reshape(len(looks), len(u), len(omega))
        return result[0] if self.single_look else result


def cone_point_evaluator(bundle: dict, *, impact_m: float, look: np.ndarray, alpha: np.ndarray,
                         wavelength_nm: np.ndarray, wavelength_weight_nm: np.ndarray, phase_index: np.ndarray,
                         efficiency: np.ndarray, beta: float = 1., effective_area_m2: float = 1.,
                         backend: str = 'generic', source_harmonics: np.ndarray | None = None,
                         near_field: bool = False) -> ConePointResponse:
    r"""The point response :math:`g(u, \omega)` of the cone of a muon at distance :math:`\rho` (steps 1-2).

    Parameters
    ----------
    bundle : dict
        Order :math:`\ge 2` pack bundle of the kernel's wavelength nodes.
    impact_m : float
        :math:`0 < \rho < r_{max}`, m. Below :math:`r_{min}` only points
        with :math:`r \ge r_{min}` are evaluated (a short piece far along
        its own line), unless ``near_field``.
    look : (3,) or (K, 3) array
        Unit looks :math:`\hat n` in the frame of the track.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`.
    wavelength_nm, wavelength_weight_nm, phase_index, efficiency : (B,) arrays
        :math:`\lambda_b`, :math:`w_b` (nm), :math:`n_b`, :math:`\eta_b`.
    beta : float
        :math:`0 < \beta \le 1`.
    effective_area_m2 : float
        :math:`A`, m^2; 1 gives the response per m^2.
    backend : str
        ``"generic"`` (the reference) or ``"fused-looks"``.
    source_harmonics : (B, L + 1) array, optional
        Replaces :math:`h_{b\ell}` (with the :math:`\lambda^{-2}`): signed
        linear modes, such as the :math:`\beta` modes of
        :mod:`lighthit.muon.ge2_beta_response`; the caller owns their
        normalisation.
    near_field : bool
        Points closer than :math:`r_{min}` take the table at
        :math:`r_{min}` (``fused-looks`` only).

    Returns
    -------
    ConePointResponse

    Example
    -------
    On the closed-form bundle of :func:`uniform_ge2_bundle` (no absorption,
    one node of 400 nm, :math:`n = 1.5`, an isotropic OM of 1 m^2): at
    :math:`\omega = 0` and :math:`u = 0`,
    :math:`g = \alpha_0 (1 - 1/n^2)/(4\pi\lambda^2)/(4\pi\rho^2)`.

    >>> bundle = uniform_ge2_bundle(absorption_per_m=np.array([0.0]), speed_m_per_ns=np.array([0.2]),
    ...                             omega_per_ns=np.array([0.0]))
    >>> evaluate = cone_point_evaluator(
    ...     bundle, impact_m=10.0, look=np.array([0.0, 0.0, 1.0]), alpha=np.array([4 * np.pi, 0, 0, 0]),
    ...     wavelength_nm=[400.0], wavelength_weight_nm=[1.0], phase_index=[1.5], efficiency=[1.0],
    ...     backend="fused-looks")
    >>> closed_form = 4 * np.pi * (1 - 1 / 1.5**2) / (4 * np.pi * 400.0**2) / (4 * np.pi * 10.0**2)
    >>> bool(np.isclose(evaluate(np.array([0.0]))[0, 0].real, closed_form, rtol=1e-12))
    True
    """
    # radial window of the tables
    radial_window_m = tuple(np.exp(bundle['log_r'][[0, -1]]))
    wavelengths = np.asarray(wavelength_nm, float)
    # w_b eta_b A
    weights = np.asarray(wavelength_weight_nm, float) * np.asarray(efficiency, float) * effective_area_m2
    looks = _check_cone_inputs(bundle, impact_m=impact_m, look=look, wavelengths=wavelengths,
                               phase_index=phase_index, weights=weights, beta=beta, backend=backend,
                               near_field=near_field)
    # step 1: the harmonics h_bl of the cone, or the supplied modes
    degree = int(bundle['degree'])
    if source_harmonics is None:
        harmonics = cone_harmonics(wavelengths, np.asarray(phase_index, float), beta=beta, degree=degree)
    else:
        harmonics = _checked_source_harmonics(source_harmonics, n_nodes=len(wavelengths), degree=degree)
    # step 2: the point response
    return ConePointResponse(bundle=bundle, impact_m=impact_m, looks=looks, single_look=np.ndim(look) == 1,
                             harmonics=harmonics, weights=weights, alpha=alpha, backend=backend,
                             near_field=near_field, radial_window_m=radial_window_m,
                             start_norm=wigner_start_norms(int(bundle['acceptance_degree'])))


def _check_cone_inputs(bundle: dict, *, impact_m: float, look: np.ndarray, wavelengths: np.ndarray,
                       phase_index: np.ndarray, weights: np.ndarray, beta: float,
                       backend: str, near_field: bool) -> np.ndarray:
    """Refuse inputs of :func:`cone_point_evaluator` outside its domain; return the looks as (K, 3)."""
    if not 0 < impact_m < np.exp(bundle['log_r'][-1]):
        raise ValueError('impact must lie in validated radial interval')
    looks = np.atleast_2d(np.asarray(look, float))
    if looks.shape[1:] != (3,) or not np.allclose(np.linalg.norm(looks, axis=1), 1.):
        raise ValueError('looks must be unit vectors')
    if (len(wavelengths) != len(bundle['absorption']) or np.shape(phase_index) != wavelengths.shape
            or weights.shape != wavelengths.shape):
        raise ValueError('spectral arrays do not match cache')
    if not np.isfinite(beta) or not 0 < beta <= 1:
        raise ValueError('beta must be in (0,1]')
    if backend not in ('generic', 'fused-looks'):
        raise ValueError('unknown cone backend')
    if near_field and backend != 'fused-looks':
        raise ValueError('near_field requires the fused-looks backend')
    return looks


def _checked_source_harmonics(source_harmonics: np.ndarray, *, n_nodes: int, degree: int) -> np.ndarray:
    """A copy of the supplied modes :math:`h_{b\\ell}`, refused unless finite and (nodes, degree + 1)."""
    harmonics = np.asarray(source_harmonics, float)
    if harmonics.shape != (n_nodes, degree + 1) or not np.isfinite(harmonics).all():
        raise ValueError('source harmonics must be finite wavelength-by-degree coefficients')
    return harmonics.copy()


# 8.2 ms for 1,000 points at the ten basis looks, 64 frequencies, two wavelength nodes
# (one thread, 2026-12-12, loaded machine): `NUMBA_NUM_THREADS=1 LIGHTHIT_DATA=... python scripts/time_atlas_batch.py`.
@njit(cache=True, nogil=True)
def cone_many_looks(impact: float, u: np.ndarray, looks: np.ndarray, harmonics: np.ndarray,
                    weights: np.ndarray, alpha: np.ndarray, pair_lambda: np.ndarray, pair_mu: np.ndarray,
                    log_r: np.ndarray, coefficients: np.ndarray, absorption: np.ndarray, velocity: np.ndarray,
                    omega: np.ndarray, flight: bool, start_norm: np.ndarray, max_out: int,
                    radial_low: float, radial_high: float, clamp_low: float) -> np.ndarray:
    r"""Point response :math:`g(u, \omega)` of every point for every look (step 2, compiled).

    For every point the source part is contracted once,

    .. math::
        G_{P}(\omega) = \sum_b w_b\eta_b A\, s_b(r)\, e^{i\omega r/v_b}
            \sum_\ell h_{b\ell} R_{\ell\mu}\, c_{b,\ell P}(\tau, \omega),

    :math:`P = (\lambda, \mu)`; the flight factor :math:`e^{i\omega r/v_b}` is
    present when ``flight`` is true (the pack divides the flight phase out of
    its tables) and 1 otherwise; :math:`s_b(r) = e^{-\mu_{a,b} r}/(4\pi r^2)`
    and :math:`c` the cubic of the pack in :math:`\tau = \ln r - \ln r_j`;
    then for every look :math:`g = \sum_P \alpha_\lambda Y_{\lambda\mu}(\hat n') G_P`.
    Points with :math:`r < ` ``clamp_low`` or :math:`r > r_{max}` are left
    out; points with ``clamp_low`` :math:`\le r < r_{min}` take the spline
    and :math:`s_b` at :math:`r_{min}` and the flight phase at :math:`r`
    (``clamp_low = radial_low`` disables this near-field clamp).

    The source part :math:`G_P` is contracted once per point; only the
    detector harmonics :math:`Y_{\lambda\mu}(\hat n')` depend on the look,
    so :math:`K` looks cost :math:`K` small sums.

    Parameters
    ----------
    impact : float
        :math:`\rho`, m.
    u : (N,) array
        :math:`u`, m.
    looks : (K, 3) array
        :math:`\hat n`.
    harmonics : (B, L + 1) array
        :math:`h_{b\ell}`.
    weights : (B,) array
        :math:`w_b\eta_b A`.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`.
    pair_lambda, pair_mu, log_r, coefficients, absorption, velocity, omega
        The pack bundle (:mod:`lighthit.ge2_kernel_store`): ``absorption``
        :math:`\mu_{a,b}` in 1/m, ``velocity`` :math:`v_b` in m/ns, ``omega``
        in rad/ns, ``log_r`` the logarithm of the radial nodes in m.
    flight : bool
        The pack divides out the flight phase.
    start_norm : array
        :func:`lighthit._directional_numba.wigner_start_norms` of ``max_out``.
    max_out : int
        :math:`L_A`.
    radial_low, radial_high, clamp_low : float
        :math:`r_{min}`, :math:`r_{max}` and the clamp radius, m.

    Returns
    -------
    (K, N, W) complex array
        :math:`g`, 1/nm per unit :math:`c_0`.
    """
    degree = harmonics.shape[1] - 1
    frequencies = len(omega)
    pairs = len(pair_lambda)
    bands = len(weights)
    result = np.zeros((len(looks), len(u), frequencies), np.complex128)
    wigner = np.empty((degree + 1, 2 * max_out + 1, 1), np.float64)
    detector = np.empty((max_out + 1) ** 2, np.float64)
    response = np.empty((pairs, frequencies), np.complex128)
    band_factor = np.empty((bands, frequencies), np.complex128)
    for point in range(len(u)):
        radius_m = np.hypot(impact, u[point])
        if radius_m < clamp_low or radius_m > radial_high or radius_m == 0.:
            continue
        # rotation of the track axis to r_hat: cos(gamma) = u/r
        cosine = u[point] / radius_m
        sine = impact / radius_m
        wigner_d_into(degree=degree, max_out=max_out, max_in=0, cosine=cosine, start_norm=start_norm,
                      jmax=max_out, out=wigner)
        # radial interval of the spline, at r_min for a clamped point
        spline_radius_m = max(radius_m, radial_low)
        j = min(max(np.searchsorted(log_r, np.log(spline_radius_m), side='right') - 1, 0), len(log_r) - 2)
        tau = np.log(spline_radius_m) - log_r[j]
        # w_b eta_b A s_b(r) e^{i omega r / v_b} (the phase only when flight)
        for node in range(bands):
            band_amplitude = weights[node] * np.exp(-absorption[node] * spline_radius_m) / (4 * np.pi * spline_radius_m * spline_radius_m)
            for f in range(frequencies):
                angle = omega[f] * radius_m / velocity[node] if flight else 0.
                band_factor[node, f] = band_amplitude * (np.cos(angle) + 1j * np.sin(angle))
        # G_P = sum_b sum_l h_bl R_lmu c_blP(tau) (scale and phase)
        response[:] = 0.
        for ell in range(degree + 1):
            for p in range(pairs):
                mu = pair_mu[p]
                if mu > ell:
                    continue
                rotation = wigner[ell, max_out, 0] if mu == 0 else np.sqrt(2.) * ((-1.) ** mu) * wigner[ell, max_out + mu, 0]
                for node in range(bands):
                    h = harmonics[node, ell] * rotation
                    for f in range(frequencies):
                        radial = ((coefficients[node, j, ell, p, 0, f] * tau + coefficients[node, j, ell, p, 1, f]) * tau
                                  + coefficients[node, j, ell, p, 2, f]) * tau + coefficients[node, j, ell, p, 3, f]
                        response[p, f] += h * radial * band_factor[node, f]
        # g = sum_P alpha_lambda Y_lambda,mu(n') G_P for every look
        for look in range(len(looks)):
            look_x = looks[look, 0]
            look_y = looks[look, 1]
            look_z = looks[look, 2]
            real_harmonics_full_into(x=cosine * look_x - sine * look_z, y=look_y, z=sine * look_x + cosine * look_z, degree=max_out,
                                     out=detector)
            for p in range(pairs):
                degree_out = pair_lambda[p]
                mu = pair_mu[p]
                factor = alpha[degree_out] * detector[degree_out * degree_out + degree_out + mu]
                for f in range(frequencies):
                    result[look, point, f] += factor * response[p, f]
    return result


@njit(cache=True, nogil=True)
def cone_angular_rows(impact: np.ndarray, u: np.ndarray, looks: np.ndarray, alpha: np.ndarray,
                      pair_lambda: np.ndarray, pair_mu: np.ndarray, start_norm: np.ndarray,
                      degree: int, max_out: int) -> np.ndarray:
    r"""The angular factors of :math:`g` at every point, each with its own line and look (step 2).

    .. math::
        A_{\ell P} = R_{\ell\mu}(u/r)\, \alpha_\lambda Y_{\lambda\mu}(\hat n'),
        \qquad P = (\lambda, \mu),

    are the factors of :func:`cone_many_looks` that depend neither on the
    wavelength nor on the frequency.

    Parameters
    ----------
    impact, u : (N,) arrays
        :math:`\rho` and :math:`u` of every point, m; :math:`r > 0`.
    looks : (N, 3) array
        :math:`\hat n` of every point, in the frame of its line.
    alpha, pair_lambda, pair_mu, start_norm, max_out
        As in :func:`cone_many_looks`.
    degree : int
        :math:`L`.

    Returns
    -------
    (N, L + 1, pairs) array
        :math:`A_{\ell P}`, zero for :math:`\mu > \ell`.

    Example
    -------
    Degree 0 and an isotropic OM: :math:`A = \alpha_0/\sqrt{4\pi}` in any direction.

    >>> rows = cone_angular_rows(np.array([3.0]), np.array([-4.0]), np.array([[0.0, 0.0, 1.0]]),
    ...                          alpha=np.array([4 * np.pi]), pair_lambda=np.array([0]), pair_mu=np.array([0]),
    ...                          start_norm=wigner_start_norms(0), degree=0, max_out=0)
    >>> bool(np.isclose(rows[0, 0, 0], np.sqrt(4 * np.pi)))
    True
    """
    rows = np.zeros((len(u), degree + 1, len(pair_lambda)))
    wigner = np.empty((degree + 1, 2 * max_out + 1, 1), np.float64)
    detector = np.empty((max_out + 1) ** 2, np.float64)
    for point in range(len(u)):
        radius_m = np.hypot(impact[point], u[point])
        cosine = u[point] / radius_m
        sine = impact[point] / radius_m
        wigner_d_into(degree=degree, max_out=max_out, max_in=0, cosine=cosine, start_norm=start_norm,
                      jmax=max_out, out=wigner)
        look_x, look_y, look_z = looks[point, 0], looks[point, 1], looks[point, 2]
        real_harmonics_full_into(x=cosine * look_x - sine * look_z, y=look_y, z=sine * look_x + cosine * look_z,
                                 degree=max_out, out=detector)
        for p in range(len(pair_lambda)):
            degree_out, mu = pair_lambda[p], pair_mu[p]
            factor = alpha[degree_out] * detector[degree_out * degree_out + degree_out + mu]
            if mu > 0:
                factor *= np.sqrt(2.) * ((-1.) ** mu)
            for ell in range(mu, degree + 1):
                rows[point, ell, p] = factor * wigner[ell, max_out + mu, 0]
    return rows


def cone_band_values(angular: np.ndarray, harmonics: np.ndarray, *, interval: np.ndarray, tau: np.ndarray,
                     plane: np.ndarray) -> np.ndarray:
    r"""One wavelength of :math:`g`, without the scale and the flight phase (step 2 as matrix products).

    .. math::
        v_q(\omega) = \sum_{\ell P k} h_{q\ell}\, A_{q,\ell P}\, \tau_q^{3-k}\,
        c_{j\ell Pk}(\omega) ,

    the sum of :func:`cone_many_looks` for one band, taken for all points of
    a radial interval :math:`j` in one product with its coefficient matrix.

    Parameters
    ----------
    angular : (N, L + 1, pairs) array
        :func:`cone_angular_rows`.
    harmonics : (N, L + 1) array
        :math:`h_\ell` of the band at every point.
    interval : (N,) int array
        Radial interval :math:`j`.
    tau : (N,) array
        :math:`\ln r - \ln r_j`.
    plane : (intervals, L + 1, pairs, 4, W) complex array
        Spline coefficients of the band.

    Returns
    -------
    (N, W) complex array

    Example
    -------
    One constant coefficient 2i, :math:`h = 3` and :math:`A = 1`:

    >>> plane = np.zeros((1, 1, 1, 4, 1), complex)
    >>> plane[0, 0, 0, 3, 0] = 2j
    >>> cone_band_values(np.ones((1, 1, 1)), np.array([[3.0]]), interval=np.zeros(1, int), tau=np.zeros(1),
    ...                  plane=plane).tolist()
    [[6j]]
    """
    weights = (angular * harmonics[:, :, None]).reshape(len(angular), -1)
    frequencies = plane.shape[-1]
    values = np.empty((len(angular), frequencies), complex)
    for j in np.unique(interval):
        rows = np.flatnonzero(interval == j)
        # A point on the knot needs only the constant term.
        powers = (3,) if not tau[rows].any() else range(4)
        part = np.zeros((len(rows), 2 * frequencies))
        for k in powers:
            matrix = np.array(plane[j, :, :, k], np.complex128).view(float).reshape(weights.shape[1], -1)
            part += (weights[rows] * tau[rows, None] ** (3 - k)) @ matrix
        values[rows] = part.view(complex)
    return values


def cone_points(bundle: dict, *, impact_m: np.ndarray, u_m: np.ndarray, looks: np.ndarray, harmonics: np.ndarray,
                weight: float, alpha: np.ndarray, band: int = 0) -> np.ndarray:
    r"""The amplitude of :math:`g` of one band at points of many lines at once (step 2 as matrix products).

    The sum of :func:`cone_many_looks` without its flight phase; each point
    has its own line, look and cone. Points beyond :math:`r_{max}` give zero.

    Parameters
    ----------
    bundle : dict
        Order :math:`\ge 2` pack bundle.
    impact_m, u_m : (N,) arrays
        :math:`\rho` and :math:`u`, m.
    looks : (N, 3) array
        :math:`\hat n` in the frame of the line of every point.
    harmonics : (N, L + 1) array
        :math:`h_\ell` of the band, 1/nm^2.
    weight : float
        :math:`w_b\eta_b A`, nm m^2.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`.
    band : int
        Index of the band in the bundle.

    Returns
    -------
    (N, W) complex array

    Raises
    ------
    ValueError
        If a point lies closer than :math:`r_{min}`.

    Example
    -------
    The closed form of :func:`cone_point_evaluator` on :func:`uniform_ge2_bundle`:

    >>> bundle = uniform_ge2_bundle(absorption_per_m=np.array([0.0]), speed_m_per_ns=np.array([0.2]),
    ...                             omega_per_ns=np.array([0.0]))
    >>> h = cone_harmonics(np.array([400.0]), np.array([1.5]), beta=1.0, degree=int(bundle['degree']))
    >>> g = cone_points(bundle, impact_m=np.array([10.0]), u_m=np.zeros(1), looks=np.array([[0.0, 0.0, 1.0]]),
    ...                 harmonics=h, weight=1.0, alpha=np.array([4 * np.pi, 0, 0, 0]))
    >>> closed_form = 4 * np.pi * (1 - 1 / 1.5**2) / (4 * np.pi * 400.0**2) / (4 * np.pi * 10.0**2)
    >>> bool(np.isclose(g[0, 0].real, closed_form, rtol=1e-12))
    True
    """
    log_r = np.asarray(bundle['log_r'], float)
    low, high = np.exp(log_r[[0, -1]])
    radius_m = np.hypot(impact_m, u_m)
    if np.any(radius_m < low * (1 - RADIAL_ROUNDOFF)):
        raise ValueError('track point closer than the validated radial minimum')
    supported = (radius_m >= low) & (radius_m <= high)
    log_radius = np.log(radius_m)
    interval = np.clip(np.searchsorted(log_r, log_radius, side='right') - 1, 0, len(log_r) - 2)
    max_out = int(bundle['acceptance_degree'])
    angular = cone_angular_rows(
        np.asarray(impact_m, float), np.asarray(u_m, float), np.ascontiguousarray(looks, float),
        alpha=np.asarray(alpha, float), pair_lambda=bundle['pair_lambda'], pair_mu=bundle['pair_mu'],
        start_norm=wigner_start_norms(max_out), degree=int(bundle['degree']), max_out=max_out)
    values = cone_band_values(angular, harmonics, interval=interval, tau=log_radius - log_r[interval],
                              plane=bundle['coefficients'][band])
    scale = weight * np.exp(-bundle['absorption'][band] * radius_m) / (4 * np.pi * radius_m ** 2)
    return values * (scale * supported)[:, None]


# ---------------------------------------------------------------------------
# Steps 5-6: the ten looks and a row
# ---------------------------------------------------------------------------

def look_polynomials(look: np.ndarray) -> np.ndarray:
    r"""The ten monomials :math:`f_m(\hat n) = n_x^i n_z^j`, :math:`i + j \le 3` (step 5).

    Order: :math:`1, n_x, n_z, n_x^2, n_x n_z, n_z^2, n_x^3, n_x^2 n_z,
    n_x n_z^2, n_z^3`.

    Parameters
    ----------
    look : (..., 3) array
        Looks in the frame of the track.

    Returns
    -------
    (..., 10) array
        :math:`f_m`.

    Example
    -------
    >>> look_polynomials(np.array([0.6, 0.0, 0.8])).round(3).tolist()
    [1.0, 0.6, 0.8, 0.36, 0.48, 0.64, 0.216, 0.288, 0.384, 0.512]
    """
    look = np.asarray(look, float)
    x, z = look[..., 0], look[..., 2]
    return np.stack([np.ones_like(x), x, z, x * x, x * z, z * z, x ** 3, x * x * z, x * z * z, z ** 3], axis=-1)


def orientation_basis_looks() -> np.ndarray:
    r"""The ten looks :math:`\hat n_k` of the rows, by a pivoted QR of the monomials of candidates (step 5).

    The candidates are :data:`CANDIDATE_COSINES` values of :math:`n_z` from
    -1 to 1 times :data:`CANDIDATE_AZIMUTHS` azimuths from 0 to :math:`\pi`
    (:math:`n_y \ge 0`); the QR of :math:`f_m` with column pivoting picks the
    ten columns of largest independent norm, so that
    :math:`M_{km} = f_m(\hat n_k)` is well conditioned.

    Returns
    -------
    (10, 3) array
        Unit looks.

    Example
    -------
    >>> looks = orientation_basis_looks()
    >>> looks.shape, bool(np.allclose(np.linalg.norm(looks, axis=1), 1.0))
    ((10, 3), True)
    """
    cosines = np.linspace(-1, 1, CANDIDATE_COSINES)
    azimuths = np.linspace(0, np.pi, CANDIDATE_AZIMUTHS)
    z, azimuth = np.meshgrid(cosines, azimuths, indexing='ij')
    sine = np.sqrt(np.maximum(0, 1 - z * z))
    candidates = np.column_stack([(sine * np.cos(azimuth)).ravel(), (sine * np.sin(azimuth)).ravel(), z.ravel()])
    _, _, pivots = qr(look_polynomials(candidates).T, pivoting=True, mode='economic')
    return candidates[pivots[:MONOMIALS]]


def track_ge2_axial_edges(impact_m: float, radial_high_m: float, *, max_panel_m: float = MAX_PANEL_M,
                          asinh_step: float = ASINH_STEP) -> np.ndarray:
    r"""Panel edges of a row at distance :math:`\rho` over the radial window (step 6).

    With :math:`u = \rho\sinh\psi` the panels are equal in
    :math:`\psi \in [-\Xi, \Xi]`, :math:`\Xi = \operatorname{asinh}(\sqrt{r_{max}^2 - \rho^2}/\rho)`,
    at most ``asinh_step`` wide: a panel :math:`du = \rho\cosh\psi\, d\psi = r\, d\psi`
    subtends at most :math:`d\psi` radians at the OM, so the panels near the
    OM, where the angle to the cone changes fastest, are short. Each is then
    split into equal parts of at most ``max_panel_m``, which bounds the change
    of the flight phase across a panel far from the OM.

    Parameters
    ----------
    impact_m : float
        :math:`\rho < r_{max}`, m.
    radial_high_m : float
        :math:`r_{max}`, m; the window of the route's tables
        (``KernelConfig.radial_range_m``).
    max_panel_m : float
        Longest panel, m.
    asinh_step : float
        Largest step in :math:`\psi`, rad (the variable ``asinh_step`` of the settings).

    Returns
    -------
    (K + 1,) array
        Increasing edges from :math:`-\sqrt{r_{max}^2 - \rho^2}` to :math:`+\sqrt{r_{max}^2 - \rho^2}`, m.

    Example
    -------
    >>> edges = track_ge2_axial_edges(30.0, 50.0)
    >>> round(float(edges[-1]), 12), bool(np.diff(edges).max() <= 4.0)
    (40.0, True)
    """
    rho = float(impact_m)
    reach = np.sqrt(max(0., radial_high_m ** 2 - rho ** 2))
    if reach <= 0:
        raise ValueError('impact must be below radial cutoff')
    stop = np.arcsinh(reach / rho)
    adaptive = rho * np.sinh(np.linspace(-stop, stop, max(2, int(np.ceil(2 * stop / asinh_step)) + 1)))
    # split every panel into parts of at most max_panel_m
    edges = [adaptive[0]]
    for left, right in zip(adaptive[:-1], adaptive[1:]):
        edges.extend(np.linspace(left, right, max(1, int(np.ceil((right - left) / max_panel_m))) + 1)[1:])
    return np.asarray(edges)


def build_track_ge2_orientation_row(evaluator: Callable[[np.ndarray], np.ndarray], edges_m: np.ndarray,
                                    omega_per_ns: np.ndarray, *, order: int = PANEL_ORDER,
                                    clock_ns_per_m: float = 1 / C_VACUUM_M_PER_NS) -> SegmentPrimitive:
    r"""The primitives of the ten monomial responses :math:`g^m` in one row (step 6).

    .. math::
        g^m(u, \omega) = \sum_k (M^{-1})_{mk}\, g(u, \omega; \hat n_k),

    then the samples :math:`g^m e^{-i\omega\kappa u}` and
    :func:`legendre_panel_primitive`; column :math:`m W + w` is monomial
    :math:`m` at frequency :math:`\omega_w`.

    Parameters
    ----------
    evaluator : callable
        Maps ``u`` (N,) to (10, N, W): :math:`g` at the looks of
        :func:`orientation_basis_looks`, in their order.
    edges_m : (K + 1,) array
        Panel edges, m.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    order : int
        :math:`p`.
    clock_ns_per_m : float
        :math:`\kappa`, ns/m.

    Returns
    -------
    SegmentPrimitive
        With ``omega_per_ns`` the frequencies repeated ten times.

    Example
    -------
    A response equal to :math:`f_1 = n_x` at every point: the row of
    monomial 1 is the length, the others vanish.

    >>> looks = orientation_basis_looks()
    >>> evaluate = lambda u: np.broadcast_to(looks[:, 0, None, None], (10, len(u), 1))
    >>> row = build_track_ge2_orientation_row(evaluate, np.array([0.0, 2.0]), np.array([0.0]))
    >>> (row.prefix[-1].real.round(12) + 0.0).tolist()
    [0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    """
    edges = np.asarray(edges_m, float)
    omega = np.asarray(omega_per_ns, float)
    _check_panels(edges, omega, order, clock_ns_per_m)
    u = panel_points(edges, order)
    values = np.asarray(evaluator(u), complex)
    if values.shape != (MONOMIALS, len(u), len(omega)):
        raise ValueError('invalid orientation evaluator shape')
    # g^m = sum_k (M^-1)_mk g(n_k), then the columns (m, w) -> m W + w
    inverse = np.linalg.inv(look_polynomials(orientation_basis_looks()))
    monomial_response = np.einsum('ab,bpf->paf', inverse, values).reshape(len(u), MONOMIALS * len(omega))
    omega_columns = np.tile(omega, MONOMIALS)
    panels = _primitive_of_samples(monomial_response, u, edges, omega_columns, order=order,
                                   clock_ns_per_m=clock_ns_per_m)
    return SegmentPrimitive(edges_m=edges, integrated_coefficients=panels.integrated_coefficients,
                            prefix=panels.prefix, omega_per_ns=omega_columns, clock_ns_per_m=float(clock_ns_per_m))


def uniform_ge2_bundle(*, absorption_per_m: np.ndarray, speed_m_per_ns: np.ndarray, omega_per_ns: np.ndarray,
                       degree: int = 2, acceptance_degree: int = 3,
                       radial_window_m: tuple[float, float] = (2.0, 40.0)) -> dict:
    r"""A pack bundle whose order :math:`\ge 2` table is the free spreading of an isotropic channel (for examples and tests).

    Only :math:`t_{b,000}(r, \omega) = s_b(r)\, e^{i\omega r/v_b}`,
    :math:`s_b = e^{-\mu_{a,b} r}/(4\pi r^2)`, is nonzero: the spline of
    every interval is the constant 1. With :math:`Y_{00} = 1/\sqrt{4\pi}`
    and :math:`R_{00} = 1`, the point response of step 2 is

    .. math::
        g(u, \omega) = \sum_b w_b\eta_b A\, \alpha_0\,
            \frac{h_{b0}}{\sqrt{4\pi}}\, s_b(r)\, e^{i\omega r/v_b},

    whatever the look: a closed form to check the evaluator and the
    primitive against.

    Parameters
    ----------
    absorption_per_m, speed_m_per_ns : (B,) arrays
        :math:`\mu_{a,b}` (1/m) and :math:`v_b` (m/ns).
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    degree, acceptance_degree : int
        :math:`L_s` and :math:`L_A` of the bundle.
    radial_window_m : (float, float)
        :math:`(r_{min}, r_{max})`, m; the default is an example window.

    Returns
    -------
    dict
        The bundle (:mod:`lighthit.ge2_kernel_store`), phase ``"flight"``.

    Example
    -------
    >>> bundle = uniform_ge2_bundle(absorption_per_m=np.array([0.0]), speed_m_per_ns=np.array([0.2]),
    ...                             omega_per_ns=np.array([0.0, 0.1]))
    >>> bundle["coefficients"].shape
    (1, 1, 3, 10, 4, 2)
    """
    pairs = [(degree_out, mu) for degree_out in range(acceptance_degree + 1) for mu in range(degree_out + 1)]
    absorption = np.asarray(absorption_per_m, float)
    omega = np.asarray(omega_per_ns, float)
    coefficients = np.zeros((len(absorption), 1, degree + 1, len(pairs), 4, len(omega)), complex)
    # the constant term of the cubic of (l, lambda, mu) = (0, 0, 0)
    coefficients[:, :, 0, 0, 3, :] = 1.
    return dict(degree=degree, acceptance_degree=acceptance_degree, omega=omega,
                pair_lambda=np.array([p[0] for p in pairs]), pair_mu=np.array([p[1] for p in pairs]),
                log_r=np.log(np.asarray(radial_window_m, float)), coefficients=coefficients, absorption=absorption,
                speed=np.asarray(speed_m_per_ns, float), phase='flight')
