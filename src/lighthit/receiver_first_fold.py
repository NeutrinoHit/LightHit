r"""Fold of a first-entry profile with the water, the spectrum and the angular response of the OM.

Why
---
A profile of :mod:`lighthit.receiver_first` holds only geometry: the
cumulative direction moments :math:`F_{ij}(S)` of the first entries of a
pencil scattered once. The water enters through :math:`\mu_s` and
:math:`e^{-\mu_t S}` at every wavelength, the clock through the group
velocity :math:`v`, the OM through its spectral efficiency (in the weights
of the wavelengths) and its angular acceptance (a cubic polynomial in the
cosine to its axis). This module folds them, in time bins referred to the
emission of the pencil, and bounds the light beyond the table extent.

Notation
--------
.. list-table::
   :header-rows: 1

   * - Symbol
     - Name in the code
     - Unit
   * - :math:`b`
     - Band (wavelength node)
     - 1
   * - :math:`\mu_{t,b}`
     - ``extinction_per_m``
     - 1/m
   * - :math:`\mu_{s,b}`
     - ``scattering_per_m``
     - 1/m
   * - :math:`v_b = c/n_{g,b}`
     - ``speed_m_per_ns``
     - m/ns
   * - :math:`w_{b,f}`
     - ``spectral_weights``
     - See below
   * - :math:`S,\ S_{max}`
     - ``path_m``, ``path_extent_m``
     - m
   * - :math:`R,\ D`
     - ``receiver_radius_m``, ``distance_m``
     - m
   * - :math:`g`
     - ``profile.g``, HG asymmetry
     - 1
   * - :math:`p_{max}`
     - ``phase_max``
     - 1/sr
   * - :math:`F_{ij}(S)`
     - ``profile.cumulative_m_inv``
     - m\ :sup:`-1`
   * - :math:`Q_{f,ij}`
     - ``charge``
     - m\ :sup:`-2` per photon
   * - :math:`C_{f,ij}(t)`
     - ``cumulative``
     - m\ :sup:`-2` per photon
   * - :math:`A(\eta) = \sum_n a_n\eta^n`
     - ``polynomial``
     - 1
   * - :math:`\eta = \hat\ell\cdot\hat d`
     - Cosine to ``look``
     - 1
   * - :math:`c_{ij}`
     - Acceptance moment weights
     - 1
   * - :math:`T_f`
     - ``tail_bound``
     - m\ :sup:`-2` per photon

The two source fields :math:`f = 0, 1` are the two terms of the Cherenkov
spectrum, :math:`dN/d\lambda \propto c_0/\lambda^2 + c_2/(\lambda^2 n^2)`:
:math:`w_{b,0}` is the quadrature weight of band :math:`b` times the
spectral efficiency of the OM over :math:`\lambda_b^2`, and :math:`w_{b,1}`
the same over :math:`\lambda_b^2 n_b^2`; the caller makes them from its
wavelength nodes, as the prompt route of :mod:`lighthit.prompt` does. The
source coefficients
:math:`c_0, c_2`, the photon yield and the effective area stay with the
caller.

Method
------
1. **Density in the path** (:func:`path_density`): :math:`dF/dS` from the
   monotone cubic (PCHIP) interpolant of :math:`F(S)`, at
   Gauss-Legendre nodes in every interval of the profile.
2. **Charge** (:func:`attenuated_prefix`): for every band

   .. math::
       Q_{f,ij} = \sum_b w_{b,f}\,\mu_{s,b}
       \int_{S_0}^{S_{max}} e^{-\mu_{t,b} S}\, \frac{dF_{ij}}{dS}\, dS .

3. **Time** (:func:`attenuated_at_paths`): the light that arrived by the
   time :math:`t` after the emission has the path :math:`S \le v_b t`, so

   .. math::
       C_{f,ij}(t) = \sum_b w_{b,f}\,\mu_{s,b}
       \int_{S_0}^{\min(v_b t,\, S_{max})} e^{-\mu_{t,b} S}\,
       \frac{dF_{ij}}{dS}\, dS ;

   the bins are its differences (:attr:`FoldedFirstEntry.bins`).
4. **Tail bound** (:func:`tail_bound`): the light beyond :math:`S_{max}`.
5. **Angular response** (:func:`acceptance_moment_weights`): the moments
   are contracted with the weights of a cubic acceptance and of the
   direction of the OM axis; the caller does it once per OM.

Approximations: the PCHIP derivative of the stored profile; time measured
from the emission of the pencil, without the transit time of the OM.
As attenuation vanishes, the path integral tends to
:math:`F(S_{max}) - F(S_0)`; a band with :math:`\mu_s=0` contributes no
light. For a linear profile with slope :math:`F'`, the integral at
positive extinction is
:math:`F'(e^{-\mu_t S_0} - e^{-\mu_t S_{max}})/\mu_t`.
The time integral vanishes at :math:`v_b t \le S_0` and reaches the
band's all-time integral at :math:`v_b t \ge S_{max}`.
See ``docs/receiver-first-entry.md``.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator, PPoly
from scipy.special import roots_legendre

from .phase_functions import HenyeyGreenstein
from .receiver_first import MOMENT_POWERS, FirstEntryProfile

#: The two spectral terms :math:`c_0/\lambda^2` and :math:`c_2/(\lambda^2 n^2)`.
SOURCE_FIELDS = 2

#: Maximum degree of the angular acceptance.
ACCEPTANCE_DEGREE = 3

#: Absolute tolerance on the norm of an input look.
UNIT_VECTOR_TOLERANCE = 1e-12


def acceptance_moment_weights(look: np.ndarray, polynomial: np.ndarray) -> np.ndarray:
    r"""Step 5: weights :math:`c_{ij}` with :math:`\langle A(\hat\ell\cdot\hat d)\rangle = \sum c_{ij} \langle d_x^i d_z^j\rangle`.

    The acceptance :math:`A(\eta) = a_0 + a_1\eta + a_2\eta^2 + a_3\eta^3`
    of the cosine :math:`\eta = \ell_x d_x + \ell_y d_y + \ell_z d_z`
    between the photon direction and the look :math:`\hat\ell` is expanded
    in :math:`d_x, d_y, d_z`. The profile is symmetric in :math:`y \to -y`,
    so odd powers of :math:`d_y` drop, and
    :math:`d_y^2 = 1 - d_x^2 - d_z^2` turns the even ones into the stored
    moments:

    .. math::
        \eta^2 &\to \ell_y^2 + (\ell_x^2 - \ell_y^2) d_x^2 + 2\ell_x\ell_z d_x d_z
        + (\ell_z^2 - \ell_y^2) d_z^2, \\
        \eta^3 &\to 3\ell_y^2(\ell_x d_x + \ell_z d_z)
        + \ell_x(\ell_x^2 - 3\ell_y^2) d_x^3 + 3\ell_z(\ell_x^2 - \ell_y^2) d_x^2 d_z \\
        &\quad + 3\ell_x(\ell_z^2 - \ell_y^2) d_x d_z^2 + \ell_z(\ell_z^2 - 3\ell_y^2) d_z^3 .

    Collecting terms of :math:`A` gives the following coefficients, in
    the order of the stored moments:

    .. math::
        c_{00} &= a_0 + a_2\ell_y^2, \\
        c_{10} &= a_1\ell_x + 3a_3\ell_x\ell_y^2, \\
        c_{01} &= a_1\ell_z + 3a_3\ell_z\ell_y^2, \\
        c_{20} &= a_2(\ell_x^2 - \ell_y^2), \\
        c_{11} &= 2a_2\ell_x\ell_z, \\
        c_{02} &= a_2(\ell_z^2 - \ell_y^2), \\
        c_{30} &= a_3(\ell_x^3 - 3\ell_x\ell_y^2), \\
        c_{21} &= 3a_3\ell_z(\ell_x^2 - \ell_y^2), \\
        c_{12} &= 3a_3\ell_x(\ell_z^2 - \ell_y^2), \\
        c_{03} &= a_3(\ell_z^3 - 3\ell_z\ell_y^2).

    Parameters
    ----------
    look : (3,) array
        Unit vector :math:`\hat\ell` of the accepted photon direction in
        the pencil frame (:math:`z` along the pencil, :math:`x` to the
        sphere centre). For an OM that looks along :math:`\hat a`, a photon
        entering head-on travels along :math:`-\hat a`.
    polynomial : (n,) array, n <= 4
        :math:`a_0, \dots, a_{n-1}`.

    Returns
    -------
    (10,) array
        :math:`c_{ij}` in the order of
        :data:`lighthit.receiver_first.MOMENT_POWERS`.

    Example
    -------
    A flat response weighs only the moment :math:`1`; :math:`A = \eta`
    along :math:`z` only :math:`d_z`:

    >>> acceptance_moment_weights(look=[0.0, 0.0, 1.0], polynomial=[1.0]).tolist()
    [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    >>> acceptance_moment_weights(look=[0.0, 0.0, 1.0], polynomial=[0.0, 1.0])[:3].tolist()
    [0.0, 0.0, 1.0]
    """
    ell_x, ell_y, ell_z = _checked_look(look)
    a0, a1, a2, a3 = _cubic_coefficients(polynomial)
    ell_y2 = ell_y * ell_y
    return np.array([
        a0 + a2 * ell_y2,                              # 1
        a1 * ell_x + 3 * a3 * ell_x * ell_y2,          # d_x
        a1 * ell_z + 3 * a3 * ell_z * ell_y2,          # d_z
        a2 * (ell_x * ell_x - ell_y2),                 # d_x^2
        2 * a2 * ell_x * ell_z,                        # d_x d_z
        a2 * (ell_z * ell_z - ell_y2),                 # d_z^2
        a3 * (ell_x * ell_x * ell_x - 3 * ell_x * ell_y2),  # d_x^3
        3 * a3 * ell_z * (ell_x * ell_x - ell_y2),      # d_x^2 d_z
        3 * a3 * ell_x * (ell_z * ell_z - ell_y2),      # d_x d_z^2
        a3 * (ell_z * ell_z * ell_z - 3 * ell_z * ell_y2),  # d_z^3
    ])


def _checked_look(look: np.ndarray) -> np.ndarray:
    """Read one finite unit look with an absolute tolerance on its norm."""
    look = np.asarray(look, float)
    if (look.shape != (3,) or not np.isfinite(look).all()
            or not np.isclose(np.linalg.norm(look), 1., rtol=0, atol=UNIT_VECTOR_TOLERANCE)):
        raise ValueError('one finite unit receiver look required')
    return look


def _cubic_coefficients(polynomial: np.ndarray) -> np.ndarray:
    """Read coefficients in ascending powers and pad through the cubic term."""
    polynomial = np.asarray(polynomial, float)
    count = ACCEPTANCE_DEGREE + 1
    if (polynomial.ndim != 1 or not 1 <= len(polynomial) <= count
            or not np.isfinite(polynomial).all()):
        raise ValueError('finite monomial acceptance of degree <=3 required')
    return np.pad(polynomial, (0, count - len(polynomial)))


@dataclass(frozen=True)
class FoldedFirstEntry:
    r"""Charge and cumulative light of one profile, by source field and moment.

    Attributes
    ----------
    time_edges_ns : (T,) array
        Times after the emission, ns.
    charge : (2, 10) array
        :math:`Q_{f,ij}` up to the table extent, m\ :sup:`-2` per photon
        and unit source coefficient.
    cumulative : (T, 2, 10) array
        :math:`C_{f,ij}(t)` at ``time_edges_ns``.
    tail_bound : (2,) array
        Bound of the absolute light beyond the extent, for each field and
        for each of the ten moments separately. It bounds the omitted
        light in both the all-time charge and the time cumulative.
        After the contraction with acceptance weights multiply it by
        :math:`\sum |c_{ij}|`.
    path_extent_m : float
        :math:`S_{max}`, m.
    quadrature_order : int
        Gauss-Legendre nodes per path interval.
    """
    time_edges_ns: np.ndarray
    charge: np.ndarray
    cumulative: np.ndarray
    tail_bound: np.ndarray
    path_extent_m: float
    quadrature_order: int

    @property
    def bins(self) -> np.ndarray:
        """Light in each time bin, ``(T - 1, 2, 10)``."""
        return np.diff(self.cumulative, axis=0)


@dataclass(frozen=True)
class PathDensity:
    r"""Step 1: :math:`dF/dS` at the Gauss nodes of every interval of the profile.

    Attributes
    ----------
    path_m : (P,) array
        Path grid :math:`S_n` of the profile, m.
    nodes_m : (P - 1, q) array
        Gauss-Legendre nodes in every interval, m.
    half_width_m : (P - 1,) array
        Half-widths :math:`(S_{n+1} - S_n)/2`, m.
    gauss_nodes, gauss_weights : (q,) arrays
        The rule on :math:`[-1, 1]`.
    density : (P - 1, q, 10) array
        :math:`dF_{ij}/dS` at the nodes, m\ :sup:`-2`.
    derivative : scipy.interpolate.PPoly
        :math:`dF/dS` as a function of :math:`S`, for partial intervals.
    """
    path_m: np.ndarray
    nodes_m: np.ndarray
    half_width_m: np.ndarray
    gauss_nodes: np.ndarray
    gauss_weights: np.ndarray
    density: np.ndarray
    derivative: PPoly


@dataclass(frozen=True)
class _BandOptics:
    """Band extinction, scattering, group speeds and the two spectral weights."""

    extinction_per_m: np.ndarray
    scattering_per_m: np.ndarray
    speed_m_per_ns: np.ndarray
    spectral_weights: np.ndarray


def fold_first_entry(profile: FirstEntryProfile, *, extinction_per_m: np.ndarray,
                     scattering_per_m: np.ndarray, speed_m_per_ns: np.ndarray,
                     spectral_weights: np.ndarray, time_edges_ns: np.ndarray = (),
                     quadrature_order: int = 8) -> FoldedFirstEntry:
    r"""Charge, cumulative light in time and the tail bound of one profile (steps 1-4).

    Parameters
    ----------
    profile : FirstEntryProfile
        The geometry, :mod:`lighthit.receiver_first`.
    extinction_per_m, scattering_per_m : (B,) arrays
        :math:`\mu_t > 0` and :math:`0 \le \mu_s \le \mu_t` of every band, 1/m.
    speed_m_per_ns : (B,) array
        Group velocity :math:`v_b > 0`, m/ns.
    spectral_weights : (B, 2) array
        :math:`w_{b,f} \ge 0` (module docstring), without area or photon
        yield.
    time_edges_ns : (T,) array
        Increasing times after the emission, ns; none for the charge only.
    quadrature_order : int
        Gauss-Legendre nodes per interval; a higher order checks the fold
        apart from the quadratures of the profile. 16 against the default 8
        changes the charge by :math:`10^{-16}` in relative terms on the
        synthetic check (``python scripts/glass_entry_settings.py fold``).

    Returns
    -------
    FoldedFirstEntry

    Example
    -------
    The charge of the moment :math:`1` is the attenuated integral of the
    profile:

    >>> from lighthit.receiver import SphereSurface
    >>> from lighthit.receiver_first import first_entry_profile
    >>> profile = first_entry_profile(SphereSurface(0.2), distance_m=1.2, direction_cosine=0.0,
    ...                               g=0.9, max_path_m=10.0, path_nodes=16)
    >>> folded = fold_first_entry(profile, extinction_per_m=[0.1], scattering_per_m=[0.02],
    ...                           speed_m_per_ns=[0.22], spectral_weights=[[1.0, 0.0]],
    ...                           time_edges_ns=[0.0, 5.0, 50.0])
    >>> folded.charge.shape, folded.cumulative.shape
    ((2, 10), (3, 2, 10))
    >>> prefix = attenuated_prefix(path_density(profile, quadrature_order=8), extinction_per_m=0.1)
    >>> bool(folded.charge[0, 0] == 0.02 * prefix[-1, 0]), bool(folded.cumulative[-1, 0, 0] == folded.charge[0, 0])
    (True, True)

    For a linear profile with :math:`dF_{00}/dS=1` from 1 to 2 m, the
    integral through path :math:`S` is :math:`e^{-1}-e^{-S}` when
    :math:`\mu_t=1` per metre. The second source field has zero weight.

    >>> line = FirstEntryProfile(
    ...     path_m=np.array([1.0, 2.0]), cumulative_m_inv=np.outer([0.0, 1.0], np.ones(len(MOMENT_POWERS))),
    ...     receiver_radius_m=1.0, distance_m=2.0, direction_cosine=0.0, g=0.0)
    >>> linear = fold_first_entry(profile=line, extinction_per_m=[1.0], scattering_per_m=[0.5],
    ...                           speed_m_per_ns=[0.25], spectral_weights=[[1.0, 0.0]],
    ...                           time_edges_ns=[0.0, 6.0, 8.0])
    >>> expected = 0.5 * (np.exp(-1.0) - np.exp(-np.array([1.0, 1.5, 2.0])))
    >>> np.round(linear.cumulative[:, 0, 0], 12).tolist() == np.round(expected, 12).tolist()
    True
    >>> linear.charge[:, 0].round(12).tolist()
    [0.116272078967, 0.0]
    """
    optics = _checked_band_optics(
        extinction_per_m=extinction_per_m, scattering_per_m=scattering_per_m,
        speed_m_per_ns=speed_m_per_ns, spectral_weights=spectral_weights,
    )
    times_ns = _checked_time_edges(time_edges_ns)
    _check_quadrature_order(quadrature_order)

    # 1. dF/dS at the Gauss nodes.
    density = path_density(profile, quadrature_order=quadrature_order)
    charge = np.zeros((SOURCE_FIELDS, len(MOMENT_POWERS)))
    cumulative = np.zeros((len(times_ns), SOURCE_FIELDS, len(MOMENT_POWERS)))
    for b, mu_t_per_m in enumerate(optics.extinction_per_m):
        mu_s_per_m = optics.scattering_per_m[b]
        # 2. Attenuated profile at the path nodes. Its end gives the charge.
        prefix = attenuated_prefix(density, extinction_per_m=mu_t_per_m)
        band_weight = optics.spectral_weights[b, :, None] * mu_s_per_m
        charge += band_weight * prefix[-1]
        # 3. Light that arrived by each time edge.
        if len(times_ns):
            path_m = times_ns * optics.speed_m_per_ns[b]
            integral = attenuated_at_paths(
                density=density, prefix=prefix, extinction_per_m=mu_t_per_m, path_m=path_m,
            )
            cumulative += mu_s_per_m * integral[:, None, :] * optics.spectral_weights[b, None, :, None]
    # 4. Light beyond the table extent.
    tail = tail_bound(
        profile=profile, extinction_per_m=optics.extinction_per_m,
        scattering_per_m=optics.scattering_per_m, spectral_weights=optics.spectral_weights,
    )
    return FoldedFirstEntry(
        time_edges_ns=times_ns.copy(), charge=charge, cumulative=cumulative,
        tail_bound=tail, path_extent_m=float(density.path_m[-1]), quadrature_order=int(quadrature_order),
    )


def _checked_band_optics(
    *, extinction_per_m: np.ndarray, scattering_per_m: np.ndarray,
    speed_m_per_ns: np.ndarray, spectral_weights: np.ndarray,
) -> _BandOptics:
    """Read the spectral arrays and check the shape and range of every column."""
    mu_t_per_m = np.asarray(extinction_per_m, float)
    mu_s_per_m = np.asarray(scattering_per_m, float)
    speed_m_per_ns = np.asarray(speed_m_per_ns, float)
    spectral_weights = np.asarray(spectral_weights, float)
    if mu_t_per_m.ndim != 1 or not len(mu_t_per_m) or not np.isfinite(mu_t_per_m).all():
        raise ValueError('extinction_per_m must be a nonempty one-dimensional array of finite values')
    if np.any(mu_t_per_m <= 0):
        raise ValueError('extinction_per_m must be positive in every band')
    if mu_s_per_m.shape != mu_t_per_m.shape or not np.isfinite(mu_s_per_m).all():
        raise ValueError('scattering_per_m must give one finite value per band')
    if np.any(mu_s_per_m < 0) or np.any(mu_s_per_m > mu_t_per_m):
        raise ValueError('scattering_per_m must be between zero and extinction_per_m in every band')
    if speed_m_per_ns.shape != mu_t_per_m.shape or not np.isfinite(speed_m_per_ns).all():
        raise ValueError('speed_m_per_ns must give one finite value per band')
    if np.any(speed_m_per_ns <= 0):
        raise ValueError('speed_m_per_ns must be positive in every band')
    if spectral_weights.shape != (len(mu_t_per_m), SOURCE_FIELDS) or not np.isfinite(spectral_weights).all():
        raise ValueError('spectral_weights must give two finite weights per band')
    if np.any(spectral_weights < 0):
        raise ValueError('spectral_weights must be nonnegative')
    return _BandOptics(
        extinction_per_m=mu_t_per_m, scattering_per_m=mu_s_per_m,
        speed_m_per_ns=speed_m_per_ns, spectral_weights=spectral_weights,
    )


def _checked_time_edges(time_edges_ns: np.ndarray) -> np.ndarray:
    """Read no edges or at least one time bin with strictly increasing finite edges."""
    times_ns = np.asarray(time_edges_ns, float)
    if times_ns.ndim != 1 or not np.isfinite(times_ns).all():
        raise ValueError('time_edges_ns must be a one-dimensional array of finite times')
    if len(times_ns) and (len(times_ns) < 2 or np.any(np.diff(times_ns) <= 0)):
        raise ValueError('time_edges_ns must be empty or have at least two strictly increasing edges')
    return times_ns


def _check_quadrature_order(quadrature_order: int) -> None:
    """Check the fold's minimum of two nodes per path interval."""
    is_integer = isinstance(quadrature_order, (int, np.integer)) and not isinstance(quadrature_order, (bool, np.bool_))
    if not is_integer or quadrature_order < 2:
        raise ValueError('quadrature_order must be an integer >=2')


def path_density(profile: FirstEntryProfile, *, quadrature_order: int) -> PathDensity:
    r"""Step 1: :math:`dF/dS` of the PCHIP interpolant at Gauss-Legendre nodes of every interval.

    The interval :math:`[S_n, S_{n+1}]` gets the nodes
    :math:`\bar S_n + h_n x_q`, :math:`h_n = (S_{n+1} - S_n)/2`. PCHIP keeps
    the interpolant monotone where :math:`F` is, so the density is not
    negative where the profile does not decrease.

    Parameters
    ----------
    profile : FirstEntryProfile
    quadrature_order : int
        Nodes per interval.

    Returns
    -------
    PathDensity

    Example
    -------
    >>> from lighthit.receiver_first import FirstEntryProfile
    >>> line = FirstEntryProfile(
    ...     path_m=np.array([1.0, 2.0, 4.0]),
    ...     cumulative_m_inv=np.outer([0.0, 1.0, 3.0], np.ones(len(MOMENT_POWERS))),
    ...     receiver_radius_m=1.0, distance_m=2.0, direction_cosine=0.0, g=0.0)
    >>> density = path_density(line, quadrature_order=2)
    >>> density.density.shape, np.round(density.density[:, :, 0], 12).tolist()
    ((2, 2, 10), [[1.0, 1.0], [1.0, 1.0]])
    """
    path_m = np.asarray(profile.path_m, float)
    derivative = PchipInterpolator(path_m, profile.cumulative_m_inv, axis=0).derivative()
    gauss_nodes, gauss_weights = roots_legendre(quadrature_order)
    half_width_m = np.diff(path_m) / 2
    midpoint_m = (path_m[1:] + path_m[:-1])[:, None] / 2
    nodes_m = midpoint_m + half_width_m[:, None] * gauss_nodes
    return PathDensity(
        path_m=path_m, nodes_m=nodes_m, half_width_m=half_width_m, gauss_nodes=gauss_nodes,
        gauss_weights=gauss_weights, density=derivative(nodes_m), derivative=derivative,
    )


def attenuated_prefix(density: PathDensity, *, extinction_per_m: float) -> np.ndarray:
    r"""Step 2: :math:`\int_{S_0}^{S_n} e^{-\mu_t S}\,dF_{ij}` at every node :math:`S_n` of the profile.

    .. math::
        \int_{S_n}^{S_{n+1}} e^{-\mu_t S}\,\frac{dF}{dS}\,dS
        \approx h_n \sum_q w_q\, e^{-\mu_t S_{nq}}\, \frac{dF}{dS}(S_{nq}),

    summed from the first node.
    At zero extinction this integrates the piecewise quadratic PCHIP
    derivative exactly in exact arithmetic for two or more Gauss nodes.

    Parameters
    ----------
    density : PathDensity
        Step 1.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.

    Returns
    -------
    (P, 10) array
        Zero at the first node; the last row times :math:`\mu_s` is the
        charge of the band.

    Example
    -------
    >>> from lighthit.receiver_first import FirstEntryProfile
    >>> line = FirstEntryProfile(
    ...     path_m=np.array([1.0, 2.0]), cumulative_m_inv=np.outer([0.0, 1.0], np.ones(len(MOMENT_POWERS))),
    ...     receiver_radius_m=1.0, distance_m=2.0, direction_cosine=0.0, g=0.0)
    >>> prefix = attenuated_prefix(path_density(line, quadrature_order=8), extinction_per_m=1.0)
    >>> round(float(prefix[-1, 0]), 12), round(float(np.exp(-1) - np.exp(-2)), 12)
    (0.232544157935, 0.232544157935)
    >>> clear_prefix = attenuated_prefix(path_density(line, quadrature_order=2), extinction_per_m=0.0)
    >>> clear_prefix[:, 0].tolist()
    [0.0, 1.0]
    """
    increments = _attenuated_integral(
        half_width_m=density.half_width_m, gauss_weights=density.gauss_weights,
        nodes_m=density.nodes_m, derivative_at_nodes=density.density, extinction_per_m=extinction_per_m,
    )
    return np.concatenate((np.zeros((1, len(MOMENT_POWERS))), np.cumsum(increments, axis=0)))


def attenuated_at_paths(density: PathDensity, prefix: np.ndarray, *, extinction_per_m: float,
                        path_m: np.ndarray) -> np.ndarray:
    r"""Step 3: :math:`\int_{S_0}^{S} e^{-\mu_t S'}\,dF_{ij}` at arbitrary paths :math:`S`.

    :math:`S` is clipped to the profile; the whole intervals below it come
    from ``prefix``, the partial one :math:`[S_n, S]` from a Gauss-Legendre
    rule of the same order on it.
    With :math:`S_* = \mathrm{clip}(S,S_0,S_{max})`, the partial interval
    uses :math:`h = (S_* - S_n)/2` and nodes :math:`(S_* + S_n)/2 + h x_q`.
    Its integral vanishes at the first node, and at the last node it
    covers the final interval in full.

    Parameters
    ----------
    density : PathDensity
        Step 1.
    prefix : (P, 10) array
        Step 2 with the same :math:`\mu_t`.
    extinction_per_m : float
        :math:`\mu_t`, 1/m.
    path_m : (T,) array
        :math:`S = v t`, m.

    Returns
    -------
    (T, 10) array

    Example
    -------
    >>> from lighthit.receiver_first import FirstEntryProfile
    >>> line = FirstEntryProfile(
    ...     path_m=np.array([1.0, 2.0]), cumulative_m_inv=np.outer([0.0, 1.0], np.ones(len(MOMENT_POWERS))),
    ...     receiver_radius_m=1.0, distance_m=2.0, direction_cosine=0.0, g=0.0)
    >>> density = path_density(line, quadrature_order=8)
    >>> prefix = attenuated_prefix(density, extinction_per_m=1.0)
    >>> value = attenuated_at_paths(
    ...     density=density, prefix=prefix, extinction_per_m=1.0, path_m=np.array([0.5, 1.5, 9.0]))
    >>> np.round(value[:, 0], 12).tolist()
    [0.0, 0.144749281023, 0.232544157935]
    """
    grid_m = density.path_m
    stop_m = np.clip(path_m, grid_m[0], grid_m[-1])
    n = np.clip(np.searchsorted(grid_m, stop_m, side='right') - 1, 0, len(grid_m) - 2)
    half_width_m = (stop_m - grid_m[n]) / 2
    midpoint_m = (stop_m + grid_m[n])[:, None] / 2
    nodes_m = midpoint_m + half_width_m[:, None] * density.gauss_nodes
    partial = _attenuated_integral(
        half_width_m=half_width_m, gauss_weights=density.gauss_weights, nodes_m=nodes_m,
        derivative_at_nodes=density.derivative(nodes_m), extinction_per_m=extinction_per_m,
    )
    return prefix[n] + partial


def _attenuated_integral(
    *, half_width_m: np.ndarray, gauss_weights: np.ndarray, nodes_m: np.ndarray,
    derivative_at_nodes: np.ndarray, extinction_per_m: float,
) -> np.ndarray:
    r"""Integrate each interval as :math:`h\sum_q w_q e^{-\mu_t S_q} F'(S_q)`."""
    attenuated_weights = half_width_m[:, None] * gauss_weights * np.exp(-extinction_per_m * nodes_m)
    return np.einsum('nq,nqm->nm', attenuated_weights, derivative_at_nodes)


def tail_bound(profile: FirstEntryProfile, *, extinction_per_m: np.ndarray,
               scattering_per_m: np.ndarray, spectral_weights: np.ndarray) -> np.ndarray:
    r"""Step 4: bound of the light of each field beyond the table extent :math:`S_{max}`.

    For every moment, :math:`|d_x^i d_z^j| \le 1` and

    .. math::
        \int_{S > S_{max}} e^{-\mu_t S}\,|dF_{ij}| \le e^{-\mu_t S_{max}}\, F_{00}(\infty)
        \le e^{-\mu_t S_{max}}\, \frac{2\pi\, p_{max}}{R},

    because the visible cap of the sphere from a distance :math:`D` has the
    solid angle :math:`2\pi(1 - \sqrt{1 - R^2/D^2}) \le 2\pi R^2/D^2`, so
    per collection area :math:`\pi R^2` at most :math:`2/D^2`, and along
    the pencil up to its entry :math:`\int d\ell/D^2 \le \pi/R`;
    :math:`p_{max}` bounds the phase function on such paths
    (:func:`lighthit.receiver_first_rows.tail_phase_bound`; for HG it is the
    largest value, :math:`(1+|g|)/(4\pi(1-|g|)^2)`). The bound is

    .. math::
        T_f = \sum_b w_{b,f}\, \mu_{s,b}\, e^{-\mu_{t,b} S_{max}}\, \frac{2\pi p_{max}}{R},

    and zero for a pencil that hits the sphere if :math:`S_{max}` reaches
    the tangent path, after which it has no order 1.
    In units of :math:`R`, the impact parameter is
    :math:`b=(D/R)\sqrt{(1-c)(1+c)}`, with :math:`c=\cos\theta`.
    A forward pencil hits for :math:`b\le 1`. After its first flight
    :math:`s` (in radii), the longest visible second flight is tangent
    to the glass. The total path is at most
    :math:`s+\sqrt{((D/R)c-s)^2+b^2-1}`. For :math:`b\le 1` this bound
    is nonincreasing up to the pencil's entry, so its maximum is the tangent
    path from the source, :math:`\sqrt{(D/R-1)(D/R+1)}`.

    Parameters
    ----------
    profile : FirstEntryProfile
    extinction_per_m, scattering_per_m : (B,) arrays
        1/m.
    spectral_weights : (B, 2) array

    Returns
    -------
    (2,) array
        :math:`T_f`, m\ :sup:`-2` per photon.

    Example
    -------
    >>> from lighthit.receiver_first import FirstEntryProfile
    >>> far = FirstEntryProfile(
    ...     path_m=np.array([1.0, 2.0]), cumulative_m_inv=np.zeros((2, len(MOMENT_POWERS))),
    ...     receiver_radius_m=1.0, distance_m=2.0, direction_cosine=0.0, g=0.0)
    >>> bound = tail_bound(profile=far, extinction_per_m=[1.0], scattering_per_m=[0.5],
    ...                    spectral_weights=[[1.0, 0.0]])
    >>> np.round(bound / (0.5 * np.exp(-2.0) / 2), 12).tolist()
    [1.0, 0.0]

    With the pencil pointing at the centre, the path extent of 2 m covers
    the tangent path of :math:`\sqrt{3}` m.

    >>> hitting = FirstEntryProfile(
    ...     path_m=far.path_m, cumulative_m_inv=far.cumulative_m_inv,
    ...     receiver_radius_m=1.0, distance_m=2.0, direction_cosine=1.0, g=0.0)
    >>> tail_bound(profile=hitting, extinction_per_m=[1.0], scattering_per_m=[0.5],
    ...            spectral_weights=[[1.0, 0.0]]).tolist()
    [0.0, 0.0]
    """
    mu_t_per_m = np.asarray(extinction_per_m, float)
    mu_s_per_m = np.asarray(scattering_per_m, float)
    weights = np.asarray(spectral_weights, float)
    path_extent_m = np.asarray(profile.path_m, float)[-1]

    # imported here: the rows import this module
    from .receiver_first_rows import tail_phase_bound
    phase = profile.phase_function or HenyeyGreenstein(profile.g)
    phase_max = tail_phase_bound(phase, path_extent_m / (profile.distance_m + profile.receiver_radius_m))
    geometry_bound = 2 * np.pi * phase_max / profile.receiver_radius_m
    tail_survival = np.exp(-mu_t_per_m[:, None] * path_extent_m)
    tail = np.sum(weights * mu_s_per_m[:, None] * tail_survival * geometry_bound, axis=0)
    if _covers_hitting_pencil(profile, path_extent_m):
        tail[:] = 0.
    return tail


def _covers_hitting_pencil(profile: FirstEntryProfile, path_extent_m: float) -> bool:
    """Check the forward hit and coverage of the tangent path in glass radii."""
    radius_m = profile.receiver_radius_m
    distance_over_radius = profile.distance_m / radius_m
    cos_pencil = profile.direction_cosine
    if cos_pencil > 0:
        impact_over_radius = distance_over_radius * np.sqrt((1 - cos_pencil) * (1 + cos_pencil))
        if impact_over_radius <= 1:
            tangent_over_radius = np.sqrt((distance_over_radius - 1) * (distance_over_radius + 1))
            return path_extent_m / radius_m >= tangent_over_radius
    return False
