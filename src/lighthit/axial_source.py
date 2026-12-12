r"""The axial source: the light of an event in cells of its axis frame, by angular channel.

Why
---
Order :math:`\ge 2` (light scattered at least twice) is computed with kernels
that depend on the vector from a source point to an OM, on the emission
direction and on the readout frequency :math:`\omega`
(:mod:`lighthit.directional`). An event of 100 GeV has tens of thousands of
radiating elements or more: 42,194 steps for the NTSim 100 GeV electron
(docs/accuracy.md, "Default event routes: four particle checks"), 32,883 for
the 100 GeV muon (docs/route-speed.md), about 220,000 for a stored Geant4
100 GeV electron (``experiments/ideas/shower-source-structure.toml``).
Applying the kernel to each of them costs elements times OMs. The transport
is linear in the source, so the elements are summed into cells of a lattice
in the frame of the event's axis, and each cell keeps the angular
distribution of its light as coefficients of real spherical harmonics: the
*channels*. The kernel is then applied once per cell and channel.

The axis frame is chosen because a shower is a needle. On the stored Geant4
100 GeV electron (events 8 and 9) the light spreads 1.18-1.42 m (rms) along
the axis against 0.06-0.07 m across it, and the emission time behind a front
moving along the axis at :math:`c` has its 99 % quantile at 0.26-0.29 ns
(``experiments/ideas/shower-source-structure.toml``,
``scripts/probe_shower_axis.py``). :func:`source_summary` reports the rms
distance from the axis and this quantile for every compiled event.

:class:`AxialSource` is the form in which every order :math:`\ge 2` source
reaches the kernel. The default shower route builds it with axial slices and a
transverse stencil (:func:`lighthit._shower_basis.compile_axial_slices`); the
``representation="cells"`` of :func:`lighthit.shower_basis.transport_hybrid_basis`
builds it by a cloud-in-cell deposit on a lattice with
:func:`lighthit.axial_fast.compile_axial_source_fast`, whose plain numpy
reference is :meth:`AxialSource.of`.

Notation
--------
=================================  ======================  =====================================================
symbol                             name in the code        meaning, unit
=================================  ======================  =====================================================
:math:`\bar{\mathbf{x}}`           ``centre_m``            photon-weighted centre of the event, m
:math:`\hat a`                     ``axis``                principal axis of the light, along the light
:math:`\hat e_1, \hat e_2`         ``first``, ``second``   transverse unit vectors, :math:`\hat e_2 = \hat a\times\hat e_1`
:math:`Q_i`                        ``photons``             photons of element :math:`i`
:math:`\hat u_i`                   ``direction``           direction of the chord of element :math:`i`
:math:`\hat u'_i`                  ``local_directions``    the same in the axis frame, :math:`(\hat u\cdot\hat e_1, \hat u\cdot\hat e_2, \hat u\cdot\hat a)`
:math:`\mu_i`                      ``cone_cosine``         cosine of the Cherenkov angle, :math:`1/(\beta n)`
:math:`h_i`                        ``length_m``            chord length, m
:math:`t_i(s)`                     ``time_ns``             emission time at the fraction :math:`s` of the chord, ns
:math:`t_{ref}`                    ``reference_ns``        earliest start time of the elements, ns
:math:`s_q, w_q`                   ``fraction, weight``    Gauss-Legendre nodes and weights on :math:`[0, 1]`
:math:`z, \rho_1, \rho_2`          ``z_m, transverse_m``   coordinates in the axis frame, m; ``transverse_m`` is :math:`(\rho_1, \rho_2)`
:math:`\boldsymbol{\rho}`          ``offset_m``            offset across the axis, :math:`\rho_1\hat e_1 + \rho_2\hat e_2`, m
:math:`\Delta_z, \Delta_\rho`      ``cell_m, across_m``    cell size along and across the axis, m
:math:`\mathbf{X}_j`               ``centre_m``            lattice node :math:`j`, m
:math:`W_j(\mathbf{x})`            ``weight``              deposit weight of a point on node :math:`j`
:math:`Y_{\ell m}`                 ``harmonics``           real orthonormal spherical harmonic
:math:`L, M`                       ``degree``,             highest degree and highest :math:`|m|` kept
                                   ``azimuthal_degree``
:math:`A_{j,\ell m}(\omega)`       ``channels``            channel :math:`(\ell, m)` of cell :math:`j`
:math:`\omega`                     ``omega_per_ns``        angular frequency of the readout, rad/ns
=================================  ======================  =====================================================

Method
------
An element emits its :math:`Q_i` photons uniformly along its chord
:math:`\mathbf{x}_i(s) = \mathbf{x}_i + s\,h_i\hat u_i`, :math:`s \in [0, 1]`,
at the time :math:`t_i(s)`, on the cone :math:`\hat k\cdot\hat u_i = \mu_i`.
Its angular distribution and its expansion in real harmonics are
(:func:`cone_harmonics`)

.. math::
    \frac{\delta(\hat k\cdot\hat u - \mu)}{2\pi}
    = \sum_{\ell} \frac{2\ell+1}{4\pi} P_\ell(\mu) P_\ell(\hat k\cdot\hat u)
    = \sum_{\ell m} P_\ell(\mu)\, Y_{\ell m}(\hat u)\, Y_{\ell m}(\hat k).

1. **Frame** (:class:`AxisFrame`): centre, principal axis and transverse pair
   of the light.
2. **Chord points** (:func:`chord_quadrature`, :meth:`AxisFrame.coordinates`):
   every chord is integrated by :math:`s_q, w_q`; each point has its frame
   coordinates and its own emission time :math:`t_i(s_q)`.
3. **Deposit** (:func:`deposit_on_lattice`): every point is spread over the
   lattice nodes, nearest or linear (cloud in cell). The occupied nodes are
   the cells :math:`\mathbf{X}_j`.
4. **Channels** (:func:`channel_index`, :func:`cone_harmonics`): the
   coefficients :math:`P_\ell(\mu_i) Y_{\ell m}(\hat u'_i)` for
   :math:`\ell \le L`, :math:`|m| \le M`.
5. **Sum** (:func:`cell_channels`):

   .. math::
       A_{j,\ell m}(\omega) = \sum_i Q_i \sum_q w_q\, W_j(\mathbf{x}_i(s_q))\,
       P_\ell(\mu_i)\, Y_{\ell m}(\hat u'_i)\, e^{i\omega (t_i(s_q) - t_{ref})}.

The response is then
:math:`N(\omega) = e^{i\omega t_{ref}} \sum_j \sum_{\ell m} A_{j,\ell m}(\omega)\,
K_{\ell m}(\mathbf{X}_j, \omega)` with the kernel :math:`K` of
:mod:`lighthit.directional`.

Approximations.

* The deposit moves the propagation of every point to the cells around it.
  The linear deposit keeps the light and its first spatial moment
  (:func:`lattice_corners`), so the error of a smooth kernel is of second
  order in the cell size.
* The emission time is that of each element, sampled at the chord nodes
  :math:`t_i(s_q)`; the angular distribution of each element is expanded
  exactly up to the degree :math:`L`.
* The expansion is cut at the degree :math:`L`. Raising the source degree to
  128 (and the scattering degree to 96) changed the brightest OM of the
  100 GeV electron at 20-50 m by about -1.4 to -1.6 % in the three node bands
  (docs/accuracy.md, "Independent follow-up of order >=2 at 20-50 m").
* Keeping :math:`|m| \le M < L` drops the azimuthal structure of the emission
  directions about the axis above :math:`M`; :math:`M = 0` is exactly the
  average over that azimuth (``tests/test_axial_source.py``).
* The chord rule of :math:`q` points integrates along the chord exactly for
  polynomials of degree :math:`2q - 1` in :math:`s`.

Documentation: docs/shower-route.md, "Axial source".
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from typing import TYPE_CHECKING

import numpy as np
from scipy.sparse import coo_matrix
from scipy.special import eval_legendre, sph_harm_y_all

from .constants import C_VACUUM_M_PER_NS
from .sources import PARALLEL_COSINE

if TYPE_CHECKING:
    from .g4_source import LightElements

__all__ = ["AngularChannels", "AxialGrid", "AxialSource", "AxisCoordinates", "AxisFrame",
           "ChordQuadrature", "LatticeCorners", "LatticeDeposit", "block_size", "cell_channels",
           "channel_index", "chord_quadrature", "cone_harmonics", "deposit_on_lattice",
           "lattice_corners", "real_spherical_harmonics", "source_summary"]

#: Largest eigenvalue of the covariance of the emission points, m^2, below
#: which they are one point: a variance of (1e-12 m)^2. The round-off of
#: coordinates of hundreds of metres, about 1e-14 m, stays far below it.
POINT_VARIANCE_M2 = 1e-24

#: Length of the light-weighted mean direction below which the directions
#: cancel and the principal direction is taken instead. The mean of unit
#: vectors with weights summing to 1 has a length up to 1; its round-off is
#: about 1e-16 times the logarithm of the number of terms (pairwise sums), so
#: 1e-12 separates a cancellation from any real mean direction.
CANCELLED_DIRECTION = 1e-12

#: Added to the z range of the midpoints before it is cut into ``bins``
#: slabs, m: keeps the slab positive when all midpoints share one z.
SLAB_PADDING_M = 1e-9

#: Kinds of deposit of :class:`AxialGrid`.
DEPOSITS = ("linear", "nearest")

#: Fewest and most elements in a block of :func:`cell_channels`. 20000 was
#: the fixed block before the memory budget (5.8 GB of payload at the 277
#: channels and 65 frequencies of the shower route); 256 keeps the per-block work (the cell
#: search and the sparse product) from dominating at a small budget. The
#: blocks set the order of the additions, so these bounds fix the last bits
#: of the table.
SMALLEST_BLOCK = 256
LARGEST_BLOCK = 20000


# ---------------------------------------------------------------------------
# Angular channels: real spherical harmonics and the cone
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AngularChannels:
    r"""The channels :math:`(\ell, m)` kept for :math:`\ell \le L`, :math:`|m| \le M`.

    Attributes
    ----------
    flat_index : (C,) int array
        Position :math:`\ell^2 + \ell + m` of each kept channel in the full
        list of :math:`(L+1)^2` harmonics.
    degree : (C,) int array
        :math:`\ell` of each kept channel.
    """
    flat_index: np.ndarray
    degree: np.ndarray


def channel_index(degree: int, azimuthal_degree: int) -> AngularChannels:
    r"""The kept channels in the order :math:`\ell = 0 \dots L`, then :math:`m = -\min(\ell, M) \dots \min(\ell, M)`.

    The full list of :math:`(L+1)^2` harmonics puts :math:`(\ell, m)` at
    :math:`\ell^2 + \ell + m`. With :math:`|m| \le M` there are

    .. math::
        C = \sum_{\ell=0}^{L} \bigl(2\min(\ell, M) + 1\bigr)

    channels: :math:`L + 1` for :math:`M = 0`, :math:`(L+1)^2` for :math:`M \ge L`.

    Parameters
    ----------
    degree : int
        :math:`L`.
    azimuthal_degree : int
        :math:`M`.

    Returns
    -------
    AngularChannels

    Example
    -------
    >>> channel_index(2, 1)
    AngularChannels(flat_index=array([0, 1, 2, 3, 5, 6, 7]), degree=array([0, 1, 1, 1, 2, 2, 2]))
    """
    flat_index, degrees = [], []
    for l in range(degree + 1):
        limit = min(l, int(azimuthal_degree))
        for m in range(-limit, limit + 1):
            flat_index.append(l * l + l + m)
            degrees.append(l)
    return AngularChannels(flat_index=np.array(flat_index, dtype=np.int64),
                           degree=np.array(degrees, dtype=np.int64))


def real_spherical_harmonics(degree: int, vectors: np.ndarray,
                             azimuthal_degree: int | None = None) -> np.ndarray:
    r"""Real orthonormal spherical harmonics :math:`Y_{\ell m}` of directions, up to degree :math:`L`.

    With :math:`\hat v = (\sin\theta\cos\varphi, \sin\theta\sin\varphi, \cos\theta)`,

    .. math::
        Y_{\ell m} = \begin{cases}
            \sqrt2\, N_{\ell m} P_\ell^{m}(\cos\theta) \cos m\varphi, & m > 0,\\
            N_{\ell 0} P_\ell(\cos\theta), & m = 0,\\
            \sqrt2\, N_{\ell |m|} P_\ell^{|m|}(\cos\theta) \sin |m|\varphi, & m < 0,
        \end{cases}
        \qquad N_{\ell m} = \sqrt{\frac{2\ell+1}{4\pi}\frac{(\ell-m)!}{(\ell+m)!}},

    with :math:`P_\ell^m` without the Condon-Shortley phase, so that
    :math:`\int Y_{\ell m} Y_{\ell' m'}\, d\Omega = \delta_{\ell\ell'}\delta_{mm'}`.
    From the complex harmonics of scipy (which carry the phase
    :math:`(-1)^m`): :math:`Y_{\ell m} = \sqrt2 (-1)^m\, \mathrm{Re}\, Y_\ell^m`
    for :math:`m > 0` and :math:`\sqrt2 (-1)^m\, \mathrm{Im}\, Y_\ell^{|m|}`
    for :math:`m < 0`.

    Parameters
    ----------
    degree : int
        :math:`L`.
    vectors : (..., 3) array
        Directions; they need not be unit vectors.
    azimuthal_degree : int, optional
        :math:`M`: only :math:`|m| \le M` are computed, in the order of
        :func:`channel_index`. All orders if omitted.

    Returns
    -------
    (..., C) array
        :math:`Y_{\ell m}` of the channels of :func:`channel_index`;
        :math:`C = (L+1)^2` without ``azimuthal_degree``.

    Notes
    -----
    The orders above :math:`M` are not computed, which matters for a high
    degree: at :math:`L = 32` there are 1089 harmonics, 159 of them with
    :math:`|m| \le 2`. The same by recurrence, in Numba:
    :func:`lighthit._directional_numba.real_harmonics_kept_into`.

    Example
    -------
    At :math:`\theta = \pi/4`, :math:`\varphi = \pi/2`:
    :math:`Y_{1,-1} = Y_{10} = \sqrt{3/(4\pi)}/\sqrt2` and :math:`Y_{11} = 0`:

    >>> real_spherical_harmonics(1, np.array([[0.0, 1.0, 1.0]])).round(6)
    array([[0.282095, 0.345494, 0.345494, 0.      ]])
    """
    unit = np.asarray(vectors, float)
    unit = unit / np.linalg.norm(unit, axis=-1, keepdims=True)
    theta = np.arccos(np.clip(unit[..., 2], -1.0, 1.0))
    phi = np.arctan2(unit[..., 1], unit[..., 0])
    limit = degree if azimuthal_degree is None else min(int(azimuthal_degree), degree)

    # complex Y_l^m for 0 <= m <= limit in one call; table[l, m]
    table = sph_harm_y_all(degree, limit, theta, phi)
    orders = [(l, m) for l in range(degree + 1)
              for m in range(-min(l, limit), min(l, limit) + 1)]
    out = np.empty(unit.shape[:-1] + (len(orders),), float)
    for index, (l, m) in enumerate(orders):
        value = table[l, abs(m)]
        if m == 0:
            out[..., index] = value.real
        elif m > 0:
            out[..., index] = np.sqrt(2) * (-1) ** m * value.real
        else:
            out[..., index] = np.sqrt(2) * (-1) ** m * value.imag
    return out


def cone_harmonics(degree: int, *, local_directions: np.ndarray, cone_cosine: np.ndarray,
                   azimuthal_degree: int) -> np.ndarray:
    r"""Harmonic coefficients :math:`P_\ell(\mu_i)\, Y_{\ell m}(\hat u'_i)` of Cherenkov cones.

    The cone of photons about :math:`\hat u` at :math:`\hat k\cdot\hat u = \mu`,
    normalised to one photon, is :math:`f(\hat k) = \delta(\hat k\cdot\hat u - \mu)/(2\pi)`.
    Its Legendre coefficients in :math:`x = \hat k\cdot\hat u` are

    .. math::
        f_\ell = \frac{2\ell+1}{2}\int_{-1}^{1} \frac{\delta(x - \mu)}{2\pi} P_\ell(x)\, dx
               = \frac{2\ell+1}{4\pi} P_\ell(\mu),

    and the addition theorem
    :math:`P_\ell(\hat k\cdot\hat u) = \frac{4\pi}{2\ell+1}\sum_m Y_{\ell m}(\hat k) Y_{\ell m}(\hat u)`
    gives :math:`f(\hat k) = \sum_{\ell m} P_\ell(\mu) Y_{\ell m}(\hat u) Y_{\ell m}(\hat k)`.

    Parameters
    ----------
    degree : int
        :math:`L`.
    local_directions : (N, 3) array
        :math:`\hat u'_i` in the axis frame (:meth:`AxisFrame.rotate`).
    cone_cosine : (N,) array
        :math:`\mu_i`.
    azimuthal_degree : int
        :math:`M`.

    Returns
    -------
    (N, C) array
        The coefficients of the channels of :func:`channel_index`.

    Example
    -------
    A cone at 90 degrees about :math:`\hat z` (:math:`\mu = 0`): the channel
    :math:`(0, 0)` is :math:`1/\sqrt{4\pi}`, :math:`P_1(0) = 0` and
    :math:`P_2(0) Y_{20}(\hat z) = -\tfrac12\sqrt{5/(4\pi)}`:

    >>> cone_harmonics(2, local_directions=np.array([[0.0, 0.0, 1.0]]),
    ...                cone_cosine=np.array([0.0]), azimuthal_degree=0).round(6)
    array([[ 0.282095,  0.      , -0.315392]])
    """
    channels = channel_index(degree, azimuthal_degree)
    harmonics = real_spherical_harmonics(degree, local_directions, azimuthal_degree)
    cone = eval_legendre(channels.degree[None, :], np.asarray(cone_cosine)[:, None])
    return cone * harmonics


# ---------------------------------------------------------------------------
# 1. Frame
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AxisCoordinates:
    r"""Points of the chords in the axis frame (step 2).

    Attributes
    ----------
    z_m : (N,) array
        :math:`z = (\mathbf{x} - \bar{\mathbf{x}})\cdot\hat a`, m.
    offset_m : (N, 3) array
        :math:`\mathbf{x} - \bar{\mathbf{x}} - z\hat a`, the offset across the
        axis as a vector in detector coordinates, m; its components along
        :math:`\hat e_1, \hat e_2` are :math:`\rho_1, \rho_2`.
    cosine : (N,) array
        :math:`\hat u\cdot\hat a`.
    time_ns : (N,) array
        Emission time at the point, ns.
    """
    z_m: np.ndarray
    offset_m: np.ndarray
    cosine: np.ndarray
    time_ns: np.ndarray


@dataclass(frozen=True)
class AxisFrame:
    r"""The frame of the event's axis.

    Attributes
    ----------
    centre_m : (3,) array
        :math:`\bar{\mathbf{x}}`, m.
    axis : (3,) array
        :math:`\hat a`.
    first, second : (3,) arrays
        :math:`\hat e_1, \hat e_2`; :math:`(\hat e_1, \hat e_2, \hat a)` is right-handed.
    """
    centre_m: np.ndarray
    axis: np.ndarray
    first: np.ndarray
    second: np.ndarray

    @classmethod
    def of(cls, elements: LightElements) -> AxisFrame:
        r"""The photon-weighted centre and principal axis of the chord midpoints.

        With :math:`p_i = Q_i/\sum Q` and the midpoints :math:`\mathbf{x}_i`,

        .. math::
            \bar{\mathbf{x}} = \sum_i p_i \mathbf{x}_i, \qquad
            C = \sum_i p_i (\mathbf{x}_i - \bar{\mathbf{x}})(\mathbf{x}_i - \bar{\mathbf{x}})^T,

        and :math:`\hat a` is the eigenvector of the largest eigenvalue of
        :math:`C`. Points that coincide (largest eigenvalue at most
        :data:`POINT_VARIANCE_M2`, for example one element) take the mean
        direction :math:`\sum_i p_i \hat u_i`, or, if it vanishes, the
        principal eigenvector of :math:`\sum_i p_i \hat u_i \hat u_i^T`. The
        sign makes :math:`\sum_i p_i\, \hat u_i\cdot\hat a \ge 0`, so that
        :math:`z` grows along the light. Then
        :math:`\hat e_1 = \hat a\times\hat h/|\hat a\times\hat h|`,
        :math:`\hat e_2 = \hat a\times\hat e_1`, with :math:`\hat h = \hat z`,
        or :math:`\hat x` when :math:`|a_z| >` :data:`lighthit.sources.PARALLEL_COSINE`.

        Parameters
        ----------
        elements : lighthit.g4_source.LightElements
            The elements; their photons are the weights.

        Returns
        -------
        AxisFrame

        Example
        -------
        >>> from lighthit.sources import CherenkovTrack
        >>> track = CherenkovTrack([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 4.0)
        >>> frame = AxisFrame.of(track.to_elements(step_m=0.5).field(0))
        >>> frame.axis.tolist(), frame.first.tolist()
        ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0])
        """
        # centre and covariance of the light
        points = elements.midpoints_m
        weights = np.asarray(elements.photons, float)
        share = weights / weights.sum()
        centre = (share[:, None] * points).sum(axis=0)
        offset = points - centre
        covariance = np.einsum("i,ij,ik->jk", share, offset, offset)
        values, vectors = np.linalg.eigh(covariance)

        # the principal axis, or the direction of the light for one point
        if np.max(np.abs(values)) <= POINT_VARIANCE_M2:
            axis = np.sum(share[:, None] * elements.direction, axis=0)
            if np.linalg.norm(axis) <= CANCELLED_DIRECTION:
                _, angular_vectors = np.linalg.eigh(np.einsum(
                    "i,ij,ik->jk", share, elements.direction, elements.direction))
                axis = angular_vectors[:, -1]
        else:
            axis = vectors[:, int(np.argmax(values))]
        axis = axis / np.linalg.norm(axis)

        # the sign of an eigenvector is free: point the axis along the light
        if float((share * (elements.direction @ axis)).sum()) < 0:
            axis = -axis

        # the transverse pair
        helper = np.array([0.0, 0.0, 1.0])
        if abs(float(axis @ helper)) > PARALLEL_COSINE:
            helper = np.array([1.0, 0.0, 0.0])
        first = np.cross(axis, helper)
        first /= np.linalg.norm(first)
        return cls(centre_m=centre, axis=axis, first=first, second=np.cross(axis, first))

    def rotate(self, vectors: np.ndarray) -> np.ndarray:
        r"""Components :math:`(\mathbf{v}\cdot\hat e_1, \mathbf{v}\cdot\hat e_2, \mathbf{v}\cdot\hat a)` of vectors.

        Parameters
        ----------
        vectors : (..., 3) array
            Vectors in detector coordinates.

        Returns
        -------
        (..., 3) array
            The same in the axis frame, the axis as the third component.

        Example
        -------
        >>> frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
        ...                   first=np.array([0.0, 1.0, 0.0]), second=np.array([-1.0, 0.0, 0.0]))
        >>> frame.rotate(np.array([1.0, 2.0, 3.0])).tolist()
        [2.0, -1.0, 3.0]
        """
        vectors = np.asarray(vectors, float)
        return np.stack((vectors @ self.first, vectors @ self.second,
                         vectors @ self.axis), axis=-1)

    def coordinates(self, elements: LightElements, fraction: float = 0.5) -> AxisCoordinates:
        r"""The point at the fraction :math:`s` of every chord, in the axis frame.

        .. math::
            \mathbf{x}_i(s) = \mathbf{x}_i + s\,h_i\hat u_i, \qquad
            t_i(s) = t_i^{start} + s\,(t_i^{end} - t_i^{start}).

        Parameters
        ----------
        elements : lighthit.g4_source.LightElements
            The elements.
        fraction : float
            :math:`s`; the midpoint by default.

        Returns
        -------
        AxisCoordinates

        Example
        -------
        >>> from lighthit.sources import CherenkovTrack
        >>> track = CherenkovTrack([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 4.0)
        >>> elements = track.to_elements(step_m=2.0).field(0)
        >>> AxisFrame.of(elements).coordinates(elements, 0.0).z_m.tolist()
        [-2.0, 0.0]
        """
        points = (elements.start_m
                  + (fraction * elements.length_m)[:, None] * elements.direction)
        offset = points - self.centre_m
        z = offset @ self.axis
        transverse = offset - z[:, None] * self.axis
        cosine = elements.direction @ self.axis
        time = (np.asarray(elements.start_ns, float)
                + fraction * (np.asarray(elements.end_ns, float)
                              - np.asarray(elements.start_ns, float)))
        return AxisCoordinates(z_m=z, offset_m=transverse, cosine=cosine, time_ns=time)


# ---------------------------------------------------------------------------
# 2-3. Chord points and their deposit on the lattice
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AxialGrid:
    r"""Settings of the lattice of :meth:`AxialSource.of`.

    Attributes
    ----------
    cell_m : float or None
        :math:`\Delta_z`, m. The arrival phase across a cell is
        :math:`\omega\Delta_z n_g/c` (:math:`n_g` the group index), at least
        :math:`\omega\Delta_z/c` = 0.48 rad for the route's
        ``KernelConfig.cell_m`` = 0.12 m at its highest frequency, 1.2 rad/ns;
        the linear deposit keeps the first moment, so the error is of second
        order in this phase. The 0.12 m cells are the reference against which
        the 0.25 m axial slices of the default shower route were measured
        (order :math:`\ge 2` L1 0.81 %,
        ``experiments/ideas/shower-basis-study.toml``). ``None``: ``bins``
        slabs over the :math:`z` range of the midpoints.
    across_m : float or None
        :math:`\Delta_\rho`, m; :math:`\Delta_z` if ``None``. With both
        ``None`` there are no transverse cells (as ``axial_only``).
    bins : int
        Number of slabs when ``cell_m`` is ``None``. 512: a choice for a
        call without a cell size, which no route makes; a 10 m shower then
        has slabs of 2 cm.
    deposit : str
        ``"linear"`` (cloud in cell, keeps the light and its first moment) or
        ``"nearest"`` (keeps the light only). Linear by default because the
        error of a smooth kernel is then of second order in the cell.
    element_order : int
        Order :math:`q` of the Gauss-Legendre rule along each chord. 2 by
        default: it is the order the routes call it with
        (:mod:`lighthit.shower_basis`), exact for cubics in :math:`s`.
    axial_only : bool
        Every point is moved onto the axis: one lattice dimension, cells on
        the axis. Exact in position for a source on the axis (a straight
        track); for a shower it moves each point by its distance
        :math:`\rho` from the axis, a phase :math:`\omega\rho/v`.
    """
    cell_m: float | None = None
    across_m: float | None = None
    bins: int = 512
    deposit: str = "linear"
    element_order: int = 2
    axial_only: bool = False

    def __post_init__(self):
        if self.deposit not in DEPOSITS:
            raise ValueError("deposit must be 'linear' or 'nearest'")
        if not isinstance(self.element_order, (int, np.integer)) or self.element_order < 1:
            raise ValueError("the chord quadrature order must be a positive integer")
        if not isinstance(self.axial_only, (bool, np.bool_)):
            raise ValueError("axial_only must be boolean")

    @property
    def flat(self) -> bool:
        """True when the points are moved onto the axis (one lattice dimension).

        Returns
        -------
        bool

        Example
        -------
        >>> AxialGrid().flat, AxialGrid(cell_m=0.1).flat
        (True, False)
        """
        return bool(self.axial_only) or (self.cell_m is None and self.across_m is None)


@dataclass(frozen=True)
class ChordQuadrature:
    r"""Gauss-Legendre nodes :math:`s_q` and weights :math:`w_q` on :math:`[0, 1]`, :math:`\sum_q w_q = 1`.

    Attributes
    ----------
    fraction : (q,) array
        :math:`s_q`.
    weight : (q,) array
        :math:`w_q`.
    """
    fraction: np.ndarray
    weight: np.ndarray


def chord_quadrature(order: int) -> ChordQuadrature:
    r"""Gauss-Legendre rule of ``order`` points on the chord fraction :math:`s \in [0, 1]`.

    The nodes :math:`x_q` and weights :math:`v_q` on :math:`[-1, 1]` map to
    :math:`s_q = (x_q + 1)/2`, :math:`w_q = v_q/2`; the rule is exact for
    polynomials of degree :math:`2q - 1` in :math:`s`.

    Parameters
    ----------
    order : int
        :math:`q`; values below 1 give 1.

    Returns
    -------
    ChordQuadrature

    Example
    -------
    >>> chord_quadrature(2).fraction.round(6).tolist()
    [0.211325, 0.788675]
    """
    nodes, node_weights = np.polynomial.legendre.leggauss(max(1, int(order)))
    return ChordQuadrature(fraction=(nodes + 1) / 2, weight=node_weights / 2)


@dataclass(frozen=True)
class LatticeCorners:
    r"""The lattice nodes that receive a set of points, and their weights.

    Attributes
    ----------
    key : (K, N, 3) int array
        Node of corner :math:`k` of point :math:`i`, in cells.
    weight : (K, N) array
        :math:`w_q W_k` of corner :math:`k` of point :math:`i`.
    """
    key: np.ndarray
    weight: np.ndarray


def lattice_corners(lattice: np.ndarray, *, deposit: str, axes: tuple[int, ...],
                    node_weight: float) -> LatticeCorners:
    r"""Lattice nodes that receive a point and their weights.

    A point at the lattice coordinates :math:`\xi` (in cells, a node at every
    integer) with :math:`b = \lfloor\xi\rfloor`, :math:`f = \xi - b`:

    * nearest: the node :math:`\mathrm{rint}(\xi)` with weight 1;
    * linear (cloud in cell): the :math:`2^d` corners :math:`b + \sigma`,
      :math:`\sigma_a \in \{0, 1\}`, over the :math:`d` lattice ``axes``, with
      :math:`W_\sigma = \prod_a (f_a\ \text{if}\ \sigma_a = 1\ \text{else}\ 1 - f_a)`.
      Then :math:`\sum_\sigma W_\sigma = 1` and
      :math:`\sum_\sigma W_\sigma (b + \sigma) = \xi`: the light and its first
      moment are kept.

    All weights are multiplied by the chord weight ``node_weight``.

    Parameters
    ----------
    lattice : (N, 3) array
        :math:`\xi`.
    deposit : str
        ``"linear"`` or ``"nearest"``.
    axes : tuple of int
        Lattice dimensions in use: ``(0,)`` on the axis, ``(0, 1, 2)`` in 3-D.
    node_weight : float
        :math:`w_q`.

    Returns
    -------
    LatticeCorners
        One corner for ``"nearest"``, :math:`2^d` for ``"linear"``.

    Example
    -------
    >>> corners = lattice_corners(np.array([[2.25, 0.0, 0.0]]), deposit="linear",
    ...                           axes=(0,), node_weight=1.0)
    >>> corners.key[:, 0, 0].tolist(), corners.weight[:, 0].tolist()
    ([2, 3], [0.75, 0.25])
    """
    count = len(lattice)
    if deposit == "nearest":
        return LatticeCorners(key=np.rint(lattice).astype(np.int64)[None],
                              weight=np.full((1, count), float(node_weight)))
    base = np.floor(lattice).astype(np.int64)
    remainder = lattice - base
    keys, weights = [], []
    for step in product(*[(0, 1) if a in axes else (0,) for a in range(3)]):
        shift = np.array(step, dtype=np.int64)
        weight = np.full(count, float(node_weight))
        for a in axes:
            weight = weight * (remainder[:, a] if shift[a] else 1 - remainder[:, a])
        keys.append(base + shift[None, :])
        weights.append(weight)
    return LatticeCorners(key=np.array(keys), weight=np.array(weights))


@dataclass(frozen=True)
class LatticeDeposit:
    r"""Every chord point on its cells (steps 2-3).

    Point :math:`(q, i)` goes to the cells ``cell[q, c, i]`` with the
    weights ``weight[q, c, i]`` :math:`= w_q W_j`, one ``c`` per corner of
    :func:`lattice_corners`.

    Attributes
    ----------
    cell : (Q, K, N) int array
        Index of the receiving cell.
    weight : (Q, K, N) array
        :math:`w_q W_j(\mathbf{x}_i(s_q))`.
    time_ns : (Q, N) array
        :math:`t_i(s_q)`, ns.
    centre_m : (C, 3) array
        :math:`(z, \rho_1, \rho_2)` of the cell centres :math:`\mathbf{X}_j` in
        the frame, m; the transverse pair is 0 on the axis.
    along_m : float
        :math:`\Delta_z`, m.
    across_m : float
        :math:`\Delta_\rho`, m; ``inf`` on the axis.
    """
    cell: np.ndarray
    weight: np.ndarray
    time_ns: np.ndarray
    centre_m: np.ndarray
    along_m: float
    across_m: float


def deposit_on_lattice(elements: LightElements, frame: AxisFrame,
                       grid: AxialGrid) -> LatticeDeposit:
    r"""The chord points of the elements, deposited on the lattice of the axis frame.

    The lattice has the spacing :math:`(\Delta_z, \Delta_\rho, \Delta_\rho)`
    and the origin one cell below the smallest midpoint coordinate in each
    direction; a point :math:`(z, \rho_1, \rho_2)` has the lattice
    coordinates :math:`\xi = ((z - z_0)/\Delta_z, (\rho_1 - \rho_{1,0})/\Delta_\rho,
    (\rho_2 - \rho_{2,0})/\Delta_\rho)`. On the axis (``grid.flat``) only
    :math:`\xi_0` is used. Only occupied nodes become cells, so a needle costs
    the cells it touches, and nothing is clipped: an element far from the
    axis gets its own cells.

    Parameters
    ----------
    elements : lighthit.g4_source.LightElements
        The elements.
    frame : AxisFrame
        The frame.
    grid : AxialGrid
        Cell sizes, deposit and chord order.

    Returns
    -------
    LatticeDeposit

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 4.0)
    >>> elements = track.to_elements(step_m=1.0).field(0)
    >>> deposit = deposit_on_lattice(elements, AxisFrame.of(elements),
    ...                              AxialGrid(cell_m=1.0, axial_only=True))
    >>> deposit.centre_m[:, 0].tolist()
    [-2.5, -1.5, -0.5, 0.5, 1.5, 2.5]
    >>> float(deposit.weight.sum(axis=(0, 1))[0])
    1.0
    """
    quadrature = chord_quadrature(grid.element_order)
    midpoint = frame.coordinates(elements)
    local_transverse = np.stack((midpoint.offset_m @ frame.first,
                                 midpoint.offset_m @ frame.second), axis=-1)
    z = midpoint.z_m

    # cell sizes
    if grid.cell_m is None:
        along = (z.max() - z.min() + SLAB_PADDING_M) / int(max(1, grid.bins))
    else:
        along = float(grid.cell_m)
    flat = grid.flat
    across = np.inf if flat else (along if grid.across_m is None
                                  else float(grid.across_m))
    if not np.isfinite(along) or along <= 0 or (not flat and (not np.isfinite(across)
                                                             or across <= 0)):
        raise ValueError("grid spacing must be finite and positive")

    # the lattice: a node at every integer, the origin one cell below the midpoints
    spacing = np.array([along, 1.0 if flat else across, 1.0 if flat else across])
    origin = np.array([z.min() - along,
                       0.0 if flat else local_transverse[:, 0].min() - across,
                       0.0 if flat else local_transverse[:, 1].min() - across])
    axes = (0,) if flat else (0, 1, 2)

    # the corners of every chord point; the keys of all of them find the cells
    corners, times = [], []
    for fraction, node_weight in zip(quadrature.fraction, quadrature.weight):
        point = frame.coordinates(elements, fraction)
        zeros = np.zeros(len(point.z_m))
        position = np.stack((point.z_m,
                             zeros if flat else point.offset_m @ frame.first,
                             zeros if flat else point.offset_m @ frame.second), axis=-1)
        corners.append(lattice_corners((position - origin) / spacing, deposit=grid.deposit,
                                       axes=axes, node_weight=node_weight))
        times.append(point.time_ns)
    keys = np.concatenate([node.key.reshape(-1, 3) for node in corners], axis=0)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    centres = origin[None, :] + unique * spacing[None, :]

    nodes, per_node = len(corners), len(corners[0].key)
    return LatticeDeposit(
        cell=inverse.reshape(nodes, per_node, len(elements)),
        weight=np.array([node.weight for node in corners]),
        time_ns=np.array(times),
        centre_m=centres, along_m=float(along), across_m=float(across))


# ---------------------------------------------------------------------------
# 4-5. The channels of the cells
# ---------------------------------------------------------------------------

def cell_channels(elements: LightElements, frame: AxisFrame, deposit: LatticeDeposit, *,
                  degree: int, azimuthal_degree: int, omega_per_ns: np.ndarray,
                  reference_ns: float, budget_bytes: int) -> np.ndarray:
    r"""The channels :math:`A_{j,\ell m}(\omega)` of the cells, summed over the elements.

    .. math::
        A_{j,\ell m}(\omega) = \sum_i Q_i \sum_q w_q W_j(\mathbf{x}_i(s_q))\,
        P_\ell(\mu_i) Y_{\ell m}(\hat u'_i)\, e^{i\omega (t_i(s_q) - t_{ref})}.

    The phase is that of the element's own emission time at the chord point,
    never one rebuilt from the cell: a cell given the front phase
    :math:`\omega z_j/c` of its own centre would move the emission by
    :math:`(z_j - z_i)/c`, :math:`\omega/c = 2.0` rad per metre at
    0.6 rad/ns. The sum over :math:`i` and :math:`q` is one sparse product
    per block of elements.

    Parameters
    ----------
    elements : lighthit.g4_source.LightElements
        The elements.
    frame : AxisFrame
        The frame of the directions :math:`\hat u'`.
    deposit : LatticeDeposit
        Cells and weights of the chord points.
    degree, azimuthal_degree : int
        :math:`L, M`.
    omega_per_ns : (F,) array
        :math:`\omega`, rad/ns.
    reference_ns : float
        :math:`t_{ref}`, ns.
    budget_bytes : int
        Largest size of the block payload (elements x channels x
        frequencies, complex), bytes; the block is kept within
        :data:`SMALLEST_BLOCK` and :data:`LARGEST_BLOCK` elements
        (:func:`block_size`). The blocks change the order of the additions
        and nothing else.

    Returns
    -------
    (C, channels, F) complex array

    Example
    -------
    One element of 3 photons on the axis: the channel (0, 0) holds
    :math:`3/\sqrt{4\pi}`:

    >>> from lighthit.sources import CherenkovTrack
    >>> elements = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.1).to_elements(
    ...     step_m=0.1).field(0)
    >>> frame = AxisFrame.of(elements)
    >>> deposit = deposit_on_lattice(elements, frame, AxialGrid(cell_m=0.1))
    >>> table = cell_channels(elements, frame, deposit, degree=1, azimuthal_degree=0,
    ...                       omega_per_ns=np.array([0.0]), reference_ns=0.0,
    ...                       budget_bytes=2 ** 20)
    >>> bool(np.isclose(table[:, 0, 0].sum().real * np.sqrt(4 * np.pi), elements.photons[0]))
    True
    """
    omega = np.asarray(omega_per_ns, float)
    photons = np.asarray(elements.photons, float)
    channels = len(channel_index(degree, azimuthal_degree).flat_index)
    table = np.zeros((len(deposit.centre_m), channels, len(omega)), complex)
    nodes, corners, count = deposit.cell.shape
    block = block_size(channels * len(omega), budget_bytes)
    # node by node, then block by block: this order of the additions is the
    # one of the earlier code, so that the table is the same to the last bit
    for q in range(nodes):
        for begin in range(0, count, block):
            piece = slice(begin, begin + block)
            size = len(photons[piece])

            # 4. P_l(mu_i) Y_lm(u'_i) of the block
            angular = cone_harmonics(degree,
                                     local_directions=frame.rotate(elements.direction[piece]),
                                     cone_cosine=elements.cone_cosine[piece],
                                     azimuthal_degree=azimuthal_degree)

            # 5. the element's own phase, then Q_i w_q W_j onto the cells it touches
            phase = np.exp(1j * omega[None, :]
                           * (deposit.time_ns[q, piece] - reference_ns)[:, None])
            payload = (angular[:, :, None] * phase[:, None, :]).reshape(size, -1)
            rows = deposit.cell[q, :, piece].reshape(-1)
            columns = np.tile(np.arange(size), corners)
            data = (photons[piece][None, :] * deposit.weight[q, :, piece]).reshape(-1)
            # np.add.at is unbuffered and slower for the same sum; the product
            # is built over the touched cells only, so that no second copy of
            # the whole table is made per block
            touched, local_rows = np.unique(rows, return_inverse=True)
            spread = coo_matrix((data, (local_rows, columns)),
                                shape=(len(touched), size)).tocsr()
            table[touched] += (spread @ payload).reshape(len(touched), channels, len(omega))
    return table


def block_size(coefficients: int, budget_bytes: int) -> int:
    r"""Elements per block of :func:`cell_channels`: the payload within ``budget_bytes``.

    The payload of a block is elements x coefficients complex numbers of 16
    bytes. The block is kept within :data:`SMALLEST_BLOCK` and
    :data:`LARGEST_BLOCK` elements.

    Parameters
    ----------
    coefficients : int
        Channels x frequencies.
    budget_bytes : int
        Largest payload, bytes.

    Returns
    -------
    int

    Example
    -------
    277 channels and 65 frequencies in 192 MiB:

    >>> block_size(277 * 65, 192 * 2 ** 20)
    698
    """
    per_element = max(int(coefficients) * 16, 1)
    return int(np.clip(int(budget_bytes) // per_element, SMALLEST_BLOCK, LARGEST_BLOCK))


# ---------------------------------------------------------------------------
# The source
# ---------------------------------------------------------------------------

def source_summary(elements: LightElements, frame: AxisFrame, deposit: LatticeDeposit, *,
                   degree: int, azimuthal_degree: int, grid: AxialGrid,
                   reference_ns: float) -> dict:
    r"""Numbers that describe the event and its cells; reported, never used as bounds.

    The residual emission time of an element is
    :math:`\tau_i = t_i^{start} - t_{ref} - (z_i - z_{min})/c`: the time behind
    a front that moves along the axis at :math:`c`.

    Parameters
    ----------
    elements : lighthit.g4_source.LightElements
        The elements.
    frame : AxisFrame
        The frame.
    deposit : LatticeDeposit
        The cells.
    degree, azimuthal_degree : int
        :math:`L, M`.
    grid : AxialGrid
        The settings.
    reference_ns : float
        :math:`t_{ref}`, ns.

    Returns
    -------
    dict
        ``elements``, ``photons``, ``cells``, ``channels``, the cell sizes,
        the :math:`z` range, the light-weighted rms and 99 % quantile of the
        distance from the axis and of :math:`\tau`, the frame.

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> elements = CherenkovTrack([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.5).field(0)
    >>> frame, grid = AxisFrame.of(elements), AxialGrid(cell_m=0.5)
    >>> summary = source_summary(elements, frame, deposit_on_lattice(elements, frame, grid),
    ...                          degree=2, azimuthal_degree=0, grid=grid, reference_ns=0.0)
    >>> summary["channels"], summary["z_range_m"]
    (3, [-0.75, 0.75])
    """
    photons = np.asarray(elements.photons, float)
    share = photons / photons.sum()
    midpoint = frame.coordinates(elements)
    z = midpoint.z_m
    radius = np.linalg.norm(midpoint.offset_m, axis=1)
    tau = (np.asarray(elements.start_ns, float) - reference_ns
           - (z - z.min()) / C_VACUUM_M_PER_NS)
    channels = len(channel_index(degree, azimuthal_degree).flat_index)
    return {
        "elements": len(elements), "photons": float(photons.sum()),
        "degree": int(degree), "cells": int(len(deposit.centre_m)),
        "cell_m": float(deposit.along_m),
        "across_m": None if not np.isfinite(deposit.across_m) else float(deposit.across_m),
        "azimuthal_degree": int(azimuthal_degree), "channels": channels,
        "channels_if_full": (degree + 1) ** 2,
        "z_range_m": [float(z.min()), float(z.max())],
        "radius_rms_m": float(np.sqrt((share * radius ** 2).sum())),
        "radius_q99_m": weighted_quantile(radius, share, 0.99),
        "residual_time_rms_ns": float(np.sqrt((share * tau ** 2).sum()
                                              - (share * tau).sum() ** 2)),
        "residual_time_q99_ns": weighted_quantile(tau, share, 0.99),
        "axis": frame.axis.tolist(), "centre_m": frame.centre_m.tolist(),
        "deposit": grid.deposit, "element_order": int(grid.element_order),
        "axial_only": bool(grid.axial_only)}


def weighted_quantile(values: np.ndarray, share: np.ndarray, quantile: float) -> float:
    r"""Quantile of ``values`` under the weights ``share`` (summing to 1).

    The value at which the cumulative weight of the sorted values reaches
    ``quantile``, interpolated linearly between the values.

    Parameters
    ----------
    values : (N,) array
    share : (N,) array
        Nonnegative weights with sum 1.
    quantile : float
        In [0, 1].

    Returns
    -------
    float

    Example
    -------
    >>> weighted_quantile(np.array([1.0, 2.0, 3.0]), np.array([0.25, 0.5, 0.25]), 0.75)
    2.0
    """
    order = np.argsort(values)
    return float(np.interp(quantile, np.cumsum(share[order]), values[order]))


@dataclass(frozen=True)
class AxialSource:
    r"""The channels :math:`A_{j,\ell m}(\omega)` of the cells of an event, with its frame.

    Attributes
    ----------
    frame : AxisFrame
        The axis frame.
    z_m : (C,) array
        :math:`z` of the cell centres, m.
    transverse_m : (C, 2) array
        :math:`(\rho_1, \rho_2)` of the cell centres along
        :math:`\hat e_1, \hat e_2`, m.
    channels : (C, channels, F) complex array
        :math:`A_{j,\ell m}(\omega)`.
    kept : (channels,) int array
        Flat harmonic position :math:`\ell^2 + \ell + m` of each channel.
    channel_degree : (channels,) int array
        :math:`\ell` of each channel.
    degree : int
        :math:`L`.
    azimuthal_degree : int
        :math:`M`.
    reference_ns : float
        :math:`t_{ref}`: the phases are :math:`e^{i\omega(t - t_{ref})}`, ns.
    summary : dict
        Numbers of the compilation (:func:`source_summary`).
    """
    frame: AxisFrame
    z_m: np.ndarray
    transverse_m: np.ndarray
    channels: np.ndarray
    kept: np.ndarray
    channel_degree: np.ndarray
    degree: int
    azimuthal_degree: int
    reference_ns: float
    summary: dict

    def points_m(self) -> np.ndarray:
        r"""Cell centres :math:`\bar{\mathbf{x}} + z\hat a + \rho_1\hat e_1 + \rho_2\hat e_2` in detector coordinates.

        Returns
        -------
        (C, 3) array
            m.

        Example
        -------
        >>> frame = AxisFrame(centre_m=np.array([1.0, 0.0, 0.0]), axis=np.array([0.0, 0.0, 1.0]),
        ...                   first=np.array([0.0, 1.0, 0.0]), second=np.array([-1.0, 0.0, 0.0]))
        >>> source = AxialSource(frame=frame, z_m=np.array([2.0]),
        ...                      transverse_m=np.array([[0.5, 0.0]]),
        ...                      channels=np.zeros((1, 1, 1), complex), kept=np.array([0]),
        ...                      channel_degree=np.array([0]), degree=0, azimuthal_degree=0,
        ...                      reference_ns=0.0, summary={})
        >>> source.points_m().tolist()
        [[1.0, 0.5, 2.0]]
        """
        return (self.frame.centre_m[None, :]
                + self.z_m[:, None] * self.frame.axis[None, :]
                + self.transverse_m[:, 0:1] * self.frame.first[None, :]
                + self.transverse_m[:, 1:2] * self.frame.second[None, :])

    @classmethod
    def of(cls, elements: LightElements, degree: int, omega_per_ns: np.ndarray, *,
           azimuthal_degree: int = 0, cell_m: float | None = None, bins: int = 512,
           across_m: float | None = None, deposit: str = "linear",
           element_order: int = 2, frame: AxisFrame | None = None,
           axial_only: bool = False, budget_bytes: int = 192 * 2 ** 20) -> AxialSource:
        r"""Deposit an event on the cells of its axis frame and sum its channels (steps 1-5).

        Parameters
        ----------
        elements : lighthit.g4_source.LightElements
            The elements, one photon count each.
        degree : int
            :math:`L`.
        omega_per_ns : (F,) array
            :math:`\omega`, rad/ns.
        azimuthal_degree : int
            :math:`M`. 0 by default: the average over the azimuth about the
            axis, the smallest source; the routes pass
            ``KernelConfig.azimuthal_degree``.
        cell_m, bins, across_m, deposit, element_order, axial_only
            The lattice, :class:`AxialGrid`.
        frame : AxisFrame, optional
            :meth:`AxisFrame.of` the elements if omitted.
        budget_bytes : int
            Largest block payload of :func:`cell_channels`, bytes. 192 MiB: a
            memory choice; at the 277 channels and 65 frequencies of the
            shower route (docs/route-speed.md) it is a block of 698 elements
            (:func:`block_size`).

        Returns
        -------
        AxialSource

        Example
        -------
        >>> from lighthit.sources import CherenkovTrack
        >>> track = CherenkovTrack([0.0, 0.0, -2.0], [0.0, 0.0, 1.0], 4.0, beta=0.99)
        >>> elements = track.to_elements(step_m=0.25).field(0)
        >>> source = AxialSource.of(elements, 2, [0.0], cell_m=0.25)
        >>> light = source.channels[:, 0, 0].sum().real * np.sqrt(4 * np.pi)
        >>> bool(np.isclose(light, elements.photons.sum()))
        True
        """
        omega = np.atleast_1d(np.asarray(omega_per_ns, float))
        grid = AxialGrid(cell_m=cell_m, across_m=across_m, bins=bins, deposit=deposit,
                         element_order=element_order, axial_only=axial_only)

        # 1. frame
        frame = frame or AxisFrame.of(elements)

        # 2-3. chord points deposited on the lattice
        cells = deposit_on_lattice(elements, frame, grid)

        # 4-5. channels of the cells, phases from the earliest start
        reference = float(np.asarray(elements.start_ns).min())
        table = cell_channels(elements, frame, cells, degree=degree,
                              azimuthal_degree=azimuthal_degree, omega_per_ns=omega,
                              reference_ns=reference, budget_bytes=budget_bytes)

        channels = channel_index(degree, azimuthal_degree)
        summary = source_summary(elements, frame, cells, degree=degree,
                                 azimuthal_degree=azimuthal_degree, grid=grid,
                                 reference_ns=reference)
        summary["coefficients"] = int(table.size)
        return cls(frame=frame, z_m=cells.centre_m[:, 0], transverse_m=cells.centre_m[:, 1:],
                   channels=table, kept=channels.flat_index, channel_degree=channels.degree,
                   degree=int(degree), azimuthal_degree=int(azimuthal_degree),
                   reference_ns=reference, summary=summary)
