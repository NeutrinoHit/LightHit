r"""Order :math:`\ge 2` of the muon's secondary point sources: the point operator, one (point, OM) pair at a time.

Why
---
The secondaries of a muon (delta electrons, small showers) are point sources
whose light has an angular distribution, given by real harmonic coefficients
per wavelength band. Their order :math:`\ge 2` at an OM is the point
operator below: for every (point, OM) pair the coefficients are rotated
into the frame of the direction from the point to the OM, contracted with
the acceptance of the OM and with the radial table of order :math:`\ge 2`,
and summed with the attenuation and the phase of the emission time. This
module is the definition, a scalar loop with Horner's rule for the radial
cubic. :mod:`lighthit.muon.point_ge2_blas` evaluates the same operator by
matrix products and differs only in the order of the additions
(``tests/test_point_ge2_blas.py``, relative :math:`10^{-12}`);
``tests/test_point_ge2.py`` checks this module against the complex-field
route :func:`lighthit.basis_response.response_per_band`. Every point, every
harmonic up to the degrees of the table and of the source, every wavelength
band and every frequency is kept; no new basis is introduced.

Notation
--------
As in :mod:`lighthit.muon.point_ge2_blas`:

=========================================  =====================================  ===========
symbol                                     name in the code                       unit
=========================================  =====================================  ===========
:math:`\mathbf x_p,\ t_p`                  point position, emission time          m, ns
                                           (``points_m``, ``times_ns``)
:math:`S_{b,p,\ell m}`                     real angular coefficients of point     1
                                           :math:`p` in band :math:`b`,
                                           :math:`\ell \le L`, :math:`|m| \le M`
                                           (``angular``, kept layout)
:math:`\mathbf r_j,\ \hat n_j`             OM position and axis (``receivers``,   m, 1
                                           ``looks``)
:math:`\mathbf r,\ r`                      :math:`\mathbf r_j - \mathbf x_p` in   m
                                           the frame of the table, its length
:math:`\theta,\ \varphi`                   polar angles of :math:`\hat r`         rad
:math:`d^\ell_{m\nu}(\theta)`              Wigner small d (``wigner``)            1
:math:`E^\ell_{\nu m}`                     real rotation rows                     1
                                           (``rotation_rows``)
:math:`S'_{\ell\nu}`                       coefficients in the frame of           1
                                           :math:`\hat r` (``rotated``)
:math:`\hat a`                             OM axis in the frame of                1
                                           :math:`\hat r` (``axis_1..3``)
:math:`Y_{\lambda\mu}(\hat a)`             real harmonics of :math:`\hat a`       1
                                           (``detector``)
:math:`\alpha_\lambda`                     Legendre coefficients of the           1
                                           acceptance, :math:`\lambda \le L_A`
:math:`\kappa = (\lambda, \mu)`            detector pair, :math:`0 \le \mu        1
                                           \le \lambda` (``pair_lambda``,
                                           ``pair_mu``)
:math:`i,\ \tau`                           interval of the radial grid and        1
                                           :math:`\tau = \ln r - \ln r_i`
:math:`c^{(q)}_{b i \ell \kappa}(\omega)`  coefficient of                         1
                                           :math:`\tau^{3-q}` (``coefficients``)
:math:`s_{bj}`                             OM factor of band :math:`b`            m\ :sup:`2`
                                           (``out_scale``)
:math:`\mu_{a,b},\ v_b`                    absorption, light speed                1/m, m/ns
:math:`\omega`                             frequencies (``omega``)                rad/ns
:math:`t_0`                                earliest emission time                 ns
                                           (``t_reference_ns``)
=========================================  =====================================  ===========

Layouts. The source channel :math:`(\ell, m)` is at :math:`s_\ell +
\min(\ell, M) + m` of ``angular`` with :math:`s_\ell = \sum_{\ell' < \ell}
(2\min(\ell', M) + 1)` (:func:`lighthit.axial_fast.harmonic_layout`); the
detector harmonic :math:`(\lambda, \mu)` is at :math:`\lambda^2 + \lambda +
\mu` of ``detector``.

Method
------
The operator, at OM :math:`j` and frequency :math:`\omega`:

.. math::
    G_j(\omega) = e^{i\omega t_0} \sum_{p,b} s_{bj}\,
    \frac{e^{-\mu_{a,b} r}}{4\pi r^2}\, e^{i\omega (t_p - t_0 + r/v_b)}
    \sum_{\ell,\kappa} W_{b p j,\ell\kappa}\,
    \Big(\big((c^{(0)}\tau + c^{(1)})\tau + c^{(2)}\big)\tau + c^{(3)}\Big)_{b i\ell\kappa}(\omega),

the factor :math:`e^{i\omega r/v_b}` only for tables of phase ``'flight'``
(their coefficients have it removed), and the angular weight of the pair
:math:`\kappa = (\lambda, \mu)`

.. math::
    W_{\ell\kappa} = \alpha_\lambda\big(Y_{\lambda\mu}(\hat a)\,S'_{\ell\mu}
    + Y_{\lambda,-\mu}(\hat a)\,S'_{\ell,-\mu}\big), \qquad
    S'_{\ell\nu} = \sum_m E^\ell_{\nu m}(\theta, \varphi)\,S_{\ell m},

the second term absent at :math:`\mu = 0`.

1. **Inputs and frame** (:func:`checked_point_inputs`,
   :func:`points_in_table_frame`): points, OMs and OM axes are rotated into
   the frame of the table (``frame``) about its centre, and the clocks are
   counted from :math:`t_0 = \min_p t_p`. The kernel then forms
   :math:`\omega(t_p - t_0)` instead of :math:`\omega t_p`: the clocks may
   carry a large common offset (``tests/test_point_ge2.py`` shifts them by
   :math:`10^6` ns), and the round-off of :math:`\cos\omega t` grows with
   :math:`\omega t`; the factor :math:`e^{i\omega t_0}` is applied once, at
   the end.
2. **Pair** (:func:`lighthit._directional_numba.pair_geometry`,
   :func:`azimuth_multiples_into`): :math:`r`, :math:`\cos\theta`,
   :math:`\sin\theta`, :math:`\cos\varphi`, :math:`\sin\varphi` of
   :math:`\mathbf r`, and :math:`\cos n\varphi`, :math:`\sin n\varphi`,
   :math:`n \le M`. Pairs with :math:`r` outside ``radial_window_m`` and
   pairs dark in every band (:func:`active_bands_into`) are skipped.
3. **OM axis** (:func:`lighthit._directional_numba.axis_in_pair_frame`,
   :func:`~lighthit._directional_numba.real_harmonics_full_into`):
   :math:`\hat a = (\hat n\cdot\hat e_1, \hat n\cdot\hat e_2, \hat n\cdot\hat e_3)`
   with :math:`\hat e_1 = (\cos\theta\cos\varphi, \cos\theta\sin\varphi, -\sin\theta)`,
   :math:`\hat e_2 = (-\sin\varphi, \cos\varphi, 0)`, :math:`\hat e_3 = \hat r`,
   and :math:`Y_{\lambda\mu}(\hat a)`, :math:`\lambda \le L_A`.
4. **Rotation** (:func:`~lighthit._directional_numba.wigner_d_into`,
   :func:`~lighthit._directional_numba.real_rotation_rows_into`,
   :func:`rotate_channels_into`): with :math:`d_{ab} = d^\ell_{ab}(\theta)`
   and :math:`p, n > 0` the rows of
   :func:`lighthit.rotation.rotation_rows_explicit` are

   .. math::
       E_{0,0} &= d_{00}, \quad
       E_{0,\pm n} = \sqrt2\,(-1)^n d_{n0}\,\{\cos n\varphi,\ \sin n\varphi\},
       \quad E_{+p,0} = \sqrt2\,(-1)^p d_{0p}, \quad E_{-p,0} = 0, \\
       C_{pn} &= (-1)^p d_{np} + d_{n,-p}, \qquad S_{pn} = (-1)^p d_{np} - d_{n,-p}, \\
       E_{+p,+n} &= (-1)^n C_{pn}\cos n\varphi, \quad
       E_{+p,-n} = (-1)^n C_{pn}\sin n\varphi, \\
       E_{-p,+n} &= -(-1)^n S_{pn}\sin n\varphi, \quad
       E_{-p,-n} = (-1)^n S_{pn}\cos n\varphi ,

   tested there against the complex definition; then
   :math:`S'_{\ell\nu} = \sum_m E^\ell_{\nu m} S_{\ell m}` for
   :math:`|\nu| \le \min(\ell, L_A)`.
5. **Angular weight** (:func:`angular_weight`): :math:`W_{\ell\kappa}`
   above.
6. **Radial table** (:func:`~lighthit._directional_numba.radial_interval`,
   :func:`radial_cubic`): the interval :math:`i` of the grid of
   :math:`\ln r` that holds :math:`r`, :math:`\tau = \ln r - \ln r_i`, and the
   cubic by Horner's rule.
7. **Scale and phase** (:func:`scale_and_phase_into`):
   :math:`s_{bj} e^{-\mu_{a,b} r}/(4\pi r^2)\,e^{i\omega(t_p - t_0 + r/v_b)}`.
8. **Sum**: :math:`\sum_{\ell\kappa} W R` per band
   (:func:`add_degree_response`), times step 7, summed over bands and
   points (:func:`_apply_points`); at the end the factor
   :math:`e^{i\omega t_0}` (:func:`restore_clock`).

Limits and special points. On the polar axis of the frame
(:math:`\sin\theta = 0`) :math:`\varphi = 0`, the limit of the formulas. The
radial window lies inside the grid of the table, so :math:`r > 0` and
:math:`\tau` stays in its interval; pairs at the window edges are kept. For
an isotropic source (:math:`L = 0`, :math:`S_{00}`) seen by an isotropic OM
(:math:`L_A = 0`) with the constant coefficient :math:`c^{(3)} = 1`,
:math:`G = s\,\alpha_0 S_{00}/\sqrt{4\pi}\; e^{-\mu_a r}/(4\pi r^2)\,
e^{i\omega(t_p + r/v)}` (example of :func:`apply_point_spectral`).
Documentation: ``docs/muon-preview.md`` (order :math:`\ge 2` of the full
solve).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from .._jit import njit, prange
from numpy.typing import ArrayLike

from .._directional_numba import (axis_in_pair_frame, pair_geometry, radial_interval,
                                  real_harmonics_full_into, real_rotation_rows_into,
                                  wigner_d_into)
from ..axial_fast import harmonic_layout
from ..axial_source import AxisFrame
from .point_ge2_blas import (OperatorLayout, PointSystem, apply_point_spectral_blas,
                             checked_window, operator_layout)


@dataclass(frozen=True)
class PointInputs:
    """The inputs of :func:`apply_point_spectral` as checked float arrays (step 1).

    Attributes
    ----------
    points_m : (N, 3) array
        :math:`\\mathbf x_p`, m.
    angular : (bands, N, channels) array
        :math:`S_{b,p,\\ell m}`, kept layout.
    times_ns : (N,) array
        :math:`t_p`, ns.
    receivers_m : (R, 3) array
        :math:`\\mathbf r_j`, m.
    looks : (R, 3) array
        :math:`\\hat n_j`.
    out_scale : (bands, R) array
        :math:`s_{bj}`, m\\ :sup:`2`.
    """
    points_m: np.ndarray
    angular: np.ndarray
    times_ns: np.ndarray
    receivers_m: np.ndarray
    looks: np.ndarray
    out_scale: np.ndarray


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def apply_point_spectral(bundle: dict, frame: AxisFrame, points_m: ArrayLike, angular: ArrayLike,
                         times_ns: ArrayLike, receivers_m: ArrayLike, looks: ArrayLike,
                         alpha: ArrayLike, out_scale: ArrayLike, *, azimuthal_degree: int = 4,
                         radial_window_m: tuple[float, float] = (3., 300.),
                         backend: str = 'scalar', blas_precision: str = 'float64') -> np.ndarray:
    r"""Order :math:`\ge 2` spectrum :math:`G_j(\omega)` of real angular point sources at OMs (steps 1-8).

    All wavelength bands of a point are emitted at the same time
    :math:`t_p`. The frame, the degrees :math:`L`, :math:`M`, :math:`L_A` and
    the radial table are those of the arguments; nothing is truncated
    further.

    Parameters
    ----------
    bundle : dict
        Table of order :math:`\ge 2`: ``degree`` (:math:`L`),
        ``acceptance_degree`` (:math:`L_A`), ``omega`` (rad/ns), ``log_r``
        (:math:`\ln r_i`, :math:`r` in m), ``pair_lambda``, ``pair_mu``,
        ``coefficients`` (band, interval, :math:`\ell`, pair, :math:`q`,
        frequency) complex, ``absorption`` (1/m), ``speed`` (m/ns), ``phase``
        (``'flight'``, or absolute).
    frame : AxisFrame
        Frame of the table: ``centre_m`` and ``rotate``.
    points_m : (N, 3) array_like
        :math:`\mathbf x_p`, m.
    angular : (bands, N, channels) array_like
        Real :math:`S_{b,p,\ell m}` in the kept layout of :math:`L` and
        ``azimuthal_degree``.
    times_ns : (N,) array_like
        :math:`t_p`, ns.
    receivers_m, looks : (R, 3) array_like
        OM positions (m) and axes.
    alpha : (>= L_A + 1,) array_like
        :math:`\alpha_\lambda`.
    out_scale : (bands, R) array_like
        :math:`s_{bj}`, m\ :sup:`2`.
    azimuthal_degree : int
        :math:`M` of ``angular``; the default 4 is that of
        :attr:`lighthit.transport.KernelConfig.azimuthal_degree`.
    radial_window_m : (float, float)
        Pairs with :math:`r` outside are skipped; inside the grid of the
        table. The default is :attr:`lighthit.transport.KernelConfig.radial_range_m`.
    backend : str
        ``'scalar'`` (this module) or ``'blas'``
        (:func:`lighthit.muon.point_ge2_blas.apply_point_spectral_blas`).
    blas_precision : str
        ``precision`` of the BLAS backend.

    Returns
    -------
    (frequencies, R) complex array
        :math:`G_j(\omega)`, photoelectrons per unit of the spectrum.

    Example
    -------
    One isotropic point at the origin, :math:`S_{00} = \sqrt{4\pi}`, and one
    isotropic OM at :math:`r = 2` m with :math:`\alpha_0 = 1`,
    :math:`s = 4\pi` m\ :sup:`2`, :math:`c^{(3)} = 1`, :math:`\mu_a = 0`:
    :math:`G = 4\pi/(4\pi r^2)\,e^{i\omega r/v} = e^{i\omega r/v}/4`. With
    :math:`v = 0.2` m/ns, :math:`r/v = 10` ns, and :math:`\omega = \pi/10`
    rad/ns turns the phase by :math:`\pi`:

    >>> coefficients = np.zeros((1, 1, 1, 1, 4, 2), complex)
    >>> coefficients[..., 3, :] = 1.0
    >>> bundle = dict(degree=0, acceptance_degree=0, omega=np.array([0.0, np.pi / 10]),
    ...               log_r=np.log([1.0, 4.0]), pair_lambda=np.array([0]), pair_mu=np.array([0]),
    ...               coefficients=coefficients, absorption=np.zeros(1), speed=np.array([0.2]),
    ...               phase='flight')
    >>> frame = AxisFrame(centre_m=np.zeros(3), axis=np.array([0.0, 0.0, 1.0]),
    ...                   first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    >>> spectrum = apply_point_spectral(bundle, frame, points_m=np.zeros((1, 3)),
    ...     angular=np.full((1, 1, 1), np.sqrt(4 * np.pi)), times_ns=np.zeros(1),
    ...     receivers_m=np.array([[0.0, 0.0, 2.0]]), looks=np.array([[0.0, 0.0, 1.0]]),
    ...     alpha=np.ones(1), out_scale=np.full((1, 1), 4 * np.pi), radial_window_m=(1.0, 4.0))
    >>> spectrum.round(12).tolist()
    [[(0.25+0j)], [(-0.25+0j)]]
    """
    if backend == 'blas':
        return apply_point_spectral_blas(
            bundle, frame, points_m, angular, times_ns, receivers_m, looks, alpha, out_scale,
            azimuthal_degree=azimuthal_degree, radial_window_m=radial_window_m,
            precision=blas_precision)
    if backend != 'scalar':
        raise ValueError('point backend must be scalar or blas')

    # 1. checked inputs; the window and the degrees of the table
    inputs = checked_point_inputs(bundle, points_m=points_m, angular=angular, times_ns=times_ns,
                                  receivers_m=receivers_m, looks=looks, out_scale=out_scale,
                                  azimuthal_degree=azimuthal_degree)
    if not len(inputs.points_m):
        return np.zeros((len(bundle['omega']), len(inputs.receivers_m)), complex)
    low_m, high_m = checked_window(bundle, radial_window_m)
    layout = operator_layout(bundle, azimuthal_degree=azimuthal_degree, alpha=alpha)
    # 1. frame of the table, clocks from t_0
    t_reference_ns = float(inputs.times_ns.min())
    system = points_in_table_frame(frame, inputs, t_reference_ns=t_reference_ns)
    # 2-8. every (point, OM) pair
    spectrum = point_operator(system, layout=layout, bundle=bundle, low_m=low_m, high_m=high_m)
    # 8. back to the clock of the event
    return restore_clock(spectrum, omega_per_ns=bundle['omega'], t_reference_ns=t_reference_ns)


# ---------------------------------------------------------------------------
# Step 1: inputs and frame
# ---------------------------------------------------------------------------

def checked_point_inputs(bundle: dict, *, points_m: ArrayLike, angular: ArrayLike,
                         times_ns: ArrayLike, receivers_m: ArrayLike, looks: ArrayLike,
                         out_scale: ArrayLike, azimuthal_degree: int) -> PointInputs:
    r"""The inputs as float arrays, refused unless real, finite and of matching shapes (step 1).

    Parameters
    ----------
    bundle : dict
        ``degree``, ``absorption`` (one entry per band).
    points_m, angular, times_ns, receivers_m, looks, out_scale : array_like
        As in :func:`apply_point_spectral`.
    azimuthal_degree : int
        :math:`M \ge 0`.

    Returns
    -------
    PointInputs

    Example
    -------
    One point, one OM, one band, :math:`L = 1`, :math:`M = 0`: two channels
    :math:`(0, 0)` and :math:`(1, 0)`:

    >>> inputs = checked_point_inputs(dict(degree=1, absorption=[0.1]), points_m=[[0.0, 0.0, 0.0]],
    ...     angular=[[[1.0, 0.5]]], times_ns=[0.0], receivers_m=[0.0, 0.0, 5.0],
    ...     looks=[0.0, 0.0, 1.0], out_scale=[[1.0]], azimuthal_degree=0)
    >>> inputs.angular.shape, inputs.receivers_m.shape
    ((1, 1, 2), (1, 3))
    """
    if np.iscomplexobj(angular):
        raise ValueError('point angular coefficients must be real')
    if (not isinstance(azimuthal_degree, (int, np.integer))
            or isinstance(azimuthal_degree, (bool, np.bool_)) or azimuthal_degree < 0):
        raise ValueError('azimuthal_degree must be a nonnegative integer')
    inputs = PointInputs(points_m=np.asarray(points_m, float),
                         angular=np.ascontiguousarray(angular, dtype=float),
                         times_ns=np.asarray(times_ns, float),
                         receivers_m=np.atleast_2d(np.asarray(receivers_m, float)),
                         looks=np.atleast_2d(np.asarray(looks, float)),
                         out_scale=np.ascontiguousarray(out_scale, dtype=float))
    if (inputs.times_ns.ndim != 1 or inputs.points_m.ndim != 2 or inputs.points_m.shape[1] != 3
            or inputs.receivers_m.ndim != 2 or inputs.receivers_m.shape[1] != 3):
        raise ValueError('points and receivers require three coordinates; clocks must be one-dimensional')
    degree = int(bundle['degree'])
    channels = int(harmonic_layout(degree, min(degree, int(azimuthal_degree))).degree_start[-1])
    bands = len(bundle['absorption'])
    if (inputs.angular.shape != (bands, len(inputs.points_m), channels)
            or inputs.points_m.shape != (len(inputs.times_ns), 3)
            or inputs.looks.shape != inputs.receivers_m.shape
            or inputs.out_scale.shape != (bands, len(inputs.receivers_m))):
        raise ValueError('incompatible point/spectral/angular/detector shapes')
    if not all(np.isfinite(array).all() for array in [inputs.angular, inputs.points_m, inputs.times_ns,
                                                       inputs.receivers_m, inputs.looks,
                                                       inputs.out_scale]):
        raise ValueError('point contraction requires finite values')
    return inputs


def points_in_table_frame(frame: AxisFrame, inputs: PointInputs, *, t_reference_ns: float) -> PointSystem:
    r"""Points, OMs and OM axes in the frame of the table, clocks :math:`t_p - t_0` (step 1).

    Positions are taken about ``frame.centre_m`` and rotated by
    :meth:`lighthit.axial_source.AxisFrame.rotate`; a point is emitting in a
    band when one of its channels there is nonzero.

    Parameters
    ----------
    frame : AxisFrame
    inputs : PointInputs
    t_reference_ns : float
        :math:`t_0`, ns.

    Returns
    -------
    lighthit.muon.point_ge2_blas.PointSystem

    Example
    -------
    >>> frame = AxisFrame(centre_m=np.array([0.0, 0.0, 1.0]), axis=np.array([0.0, 0.0, 1.0]),
    ...                   first=np.array([1.0, 0.0, 0.0]), second=np.array([0.0, 1.0, 0.0]))
    >>> inputs = PointInputs(points_m=np.zeros((1, 3)), angular=np.ones((1, 1, 1)),
    ...     times_ns=np.array([5.0]), receivers_m=np.array([[0.0, 0.0, 3.0]]),
    ...     looks=np.array([[0.0, 0.0, 1.0]]), out_scale=np.ones((1, 1)))
    >>> system = points_in_table_frame(frame, inputs, t_reference_ns=5.0)
    >>> system.points.tolist(), system.receivers.tolist(), system.times_ns.tolist()
    ([[0.0, 0.0, -1.0]], [[0.0, 0.0, 2.0]], [0.0])
    """
    centre = np.asarray(frame.centre_m)
    return PointSystem(points=np.ascontiguousarray(frame.rotate(inputs.points_m - centre)),
                       receivers=np.ascontiguousarray(frame.rotate(inputs.receivers_m - centre)),
                       looks=np.ascontiguousarray(frame.rotate(inputs.looks)),
                       angular=inputs.angular,
                       times_ns=np.ascontiguousarray(inputs.times_ns - t_reference_ns),
                       out_scale=inputs.out_scale,
                       emitting=np.ascontiguousarray(np.any(inputs.angular != 0, axis=2)))


def point_operator(system: PointSystem, *, layout: OperatorLayout, bundle: dict, low_m: float,
                   high_m: float) -> np.ndarray:
    r""":math:`e^{-i\omega t_0} G_j(\omega)` of the points in the frame of the table (steps 2-8).

    Parameters
    ----------
    system : lighthit.muon.point_ge2_blas.PointSystem
        :func:`points_in_table_frame`.
    layout : lighthit.muon.point_ge2_blas.OperatorLayout
        Degrees, channel starts, :math:`\alpha_\lambda`, pairs and Wigner norms.
    bundle : dict
        ``log_r``, ``coefficients``, ``absorption``, ``speed``, ``omega``,
        ``phase``.
    low_m, high_m : float
        Radial window, m.

    Returns
    -------
    (R, frequencies) complex array

    Example
    -------
    See :func:`apply_point_spectral`.
    """
    return _apply_points(
        points=system.points, receivers=system.receivers, looks=system.looks, angular=system.angular,
        times_ns=system.times_ns, emitting=system.emitting, out_scale=system.out_scale,
        starts=layout.starts, degree=layout.degree, max_m=layout.max_m, max_out=layout.max_out,
        alpha=layout.alpha, pair_lambda=layout.pair_lambda, pair_mu=layout.pair_mu,
        log_r=np.asarray(bundle['log_r']), coefficients=np.asarray(bundle['coefficients']),
        absorption_per_m=np.asarray(bundle['absorption']), speed_m_per_ns=np.asarray(bundle['speed']),
        omega_per_ns=np.asarray(bundle['omega']), flight=bundle['phase'] == 'flight',
        start_norm=layout.start_norm, jmax=layout.jmax, low_m=low_m, high_m=high_m)


def restore_clock(spectrum: np.ndarray, *, omega_per_ns: ArrayLike, t_reference_ns: float) -> np.ndarray:
    r"""The spectrum on the clock of the event: transposed and times :math:`e^{i\omega t_0}` (step 8).

    Parameters
    ----------
    spectrum : (R, frequencies) complex array
        :func:`point_operator`.
    omega_per_ns : (frequencies,) array_like
        rad/ns.
    t_reference_ns : float
        :math:`t_0`, ns.

    Returns
    -------
    (frequencies, R) complex array

    Example
    -------
    :math:`\omega t_0 = \pi/2` turns 1 into :math:`i`:

    >>> restore_clock(np.ones((1, 1), complex), omega_per_ns=[np.pi / 2], t_reference_ns=1.0).round(12)
    array([[0.+1.j]])
    """
    return spectrum.T * np.exp(1j * np.asarray(omega_per_ns) * t_reference_ns)[:, None]


# ---------------------------------------------------------------------------
# Steps 2-8: the kernel of one (point, OM) pair
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def active_bands_into(active_bands: np.ndarray, emitting: np.ndarray, out_scale: np.ndarray,
                      point: int, receiver: int) -> bool:
    r"""Mark the bands in which the point emits and the OM sees (step 2); True if any.

    Parameters
    ----------
    active_bands : (bands,) bool array
        Overwritten.
    emitting : (bands, N) bool array
        Point emits in the band.
    out_scale : (bands, R) array
        :math:`s_{bj}`; zero for a band the OM does not see.
    point, receiver : int

    Returns
    -------
    bool

    Example
    -------
    >>> active = np.empty(2, np.bool_)
    >>> active_bands_into(active, np.array([[True], [True]]), np.array([[0.0], [1.0]]), 0, 0)
    True
    >>> active.tolist()
    [False, True]
    """
    any_active = False
    for band in range(len(active_bands)):
        active_bands[band] = emitting[band, point] and out_scale[band, receiver] != 0.
        any_active |= active_bands[band]
    return any_active


@njit(cache=True, nogil=True, inline="always")
def azimuth_multiples_into(cosines: np.ndarray, sines: np.ndarray, dx: float, dy: float) -> None:
    r"""Fill :math:`\cos n\varphi`, :math:`\sin n\varphi`, :math:`n = 0..M`, with :math:`\varphi = \operatorname{atan2}(d_y, d_x)` (step 2).

    Parameters
    ----------
    cosines, sines : (M + 1,) arrays
        Overwritten.
    dx, dy : float
        Transverse components of :math:`\mathbf r`, m; :math:`\varphi = 0`
        on the polar axis.

    Returns
    -------
    None

    Example
    -------
    At :math:`\varphi = \pi/2`, :math:`\cos 2\varphi = -1`:

    >>> cosines, sines = np.empty(3), np.empty(3)
    >>> azimuth_multiples_into(cosines, sines, 0.0, 1.0)
    >>> cosines.round(12).tolist(), sines.round(12).tolist()
    ([1.0, 0.0, -1.0], [0.0, 1.0, 0.0])
    """
    phi = np.arctan2(dy, dx)
    for n in range(len(cosines)):
        cosines[n] = np.cos(n * phi)
        sines[n] = np.sin(n * phi)


@njit(cache=True, nogil=True, inline="always")
def scale_and_phase_into(scale_phase: np.ndarray, active_bands: np.ndarray, out_scale: np.ndarray,
                         receiver: int, radius_m: float, emission_ns: float,
                         absorption_per_m: np.ndarray, speed_m_per_ns: np.ndarray,
                         omega_per_ns: np.ndarray, flight: bool) -> None:
    r"""Fill ``scale_phase[b, w]`` with :math:`s_{bj} e^{-\mu_{a,b} r}/(4\pi r^2)\,e^{i\omega_w(t_p - t_0 + r/v_b)}` (step 7).

    Without ``flight`` the phase is :math:`e^{i\omega_w(t_p - t_0)}`: the
    table then holds the flight phase itself.

    Parameters
    ----------
    scale_phase : (bands, W) complex array
        Overwritten in the active bands.
    active_bands : (bands,) bool array
    out_scale : (bands, R) array
        :math:`s_{bj}`, m\ :sup:`2`.
    receiver : int
        :math:`j`.
    radius_m : float
        :math:`r`, m.
    emission_ns : float
        :math:`t_p - t_0`, ns.
    absorption_per_m, speed_m_per_ns : (bands,) arrays
        :math:`\mu_{a,b}` (1/m), :math:`v_b` (m/ns).
    omega_per_ns : (W,) array
        rad/ns.
    flight : bool

    Returns
    -------
    None

    Example
    -------
    :math:`s = 4\pi`, :math:`r = 1`, no absorption, :math:`\omega r/v = \pi`:

    >>> out = np.empty((1, 1), complex)
    >>> scale_and_phase_into(out, np.array([True]), np.full((1, 1), 4 * np.pi), 0, 1.0, 0.0,
    ...                      np.zeros(1), np.ones(1), np.array([np.pi]), True)
    >>> out.round(12).tolist()
    [[(-1+0j)]]
    """
    for band in range(len(active_bands)):
        if not active_bands[band]:
            continue
        # s exp(-mu_a r) / (4 pi r^2)
        scale = (out_scale[band, receiver] * np.exp(-absorption_per_m[band] * radius_m)
                 / (4 * np.pi * radius_m * radius_m))
        # arrival at the OM on the clock of the table
        arrival_ns = emission_ns + radius_m / speed_m_per_ns[band] if flight else emission_ns
        for w in range(len(omega_per_ns)):
            angle = omega_per_ns[w] * arrival_ns
            scale_phase[band, w] = scale * (np.cos(angle) + 1j * np.sin(angle))


@njit(cache=True, nogil=True, inline="always")
def rotate_channels_into(rotated: np.ndarray, rotation_rows: np.ndarray, angular: np.ndarray,
                         point: int, ell: int, centre: int, max_m: int, max_out: int,
                         active_bands: np.ndarray) -> None:
    r"""Fill ``rotated[b, nu + max_out]`` with :math:`S'_{\ell\nu} = \sum_m E^\ell_{\nu m} S_{\ell m}`, :math:`|\nu| \le \min(\ell, L_A)` (step 4).

    Parameters
    ----------
    rotated : (bands, 2 L_A + 1) array
        Overwritten in the active bands.
    rotation_rows : (2 L_A + 1, 2 M + 1) array
        :math:`E^\ell_{\nu m}` at ``[nu + max_out, m + max_m]``.
    angular : (bands, N, channels) array
        :math:`S_{b,p,\ell m}`.
    point, ell : int
        :math:`p`, :math:`\ell`.
    centre : int
        Channel of :math:`(\ell, 0)`, :math:`s_\ell + \min(\ell, M)`.
    max_m, max_out : int
        :math:`M`, :math:`L_A`.
    active_bands : (bands,) bool array

    Returns
    -------
    None

    Example
    -------
    The identity rows of :math:`\ell = 1` keep the channels:

    >>> rotated = np.empty((1, 3))
    >>> rotate_channels_into(rotated, np.eye(3), np.array([[[9.0, 1.0, 2.0, 3.0]]]), 0, 1, 2, 1, 1,
    ...                      np.array([True]))
    >>> rotated.tolist()
    [[1.0, 2.0, 3.0]]
    """
    top_nu = min(ell, max_out)
    top_m = min(ell, max_m)
    for band in range(len(active_bands)):
        if not active_bands[band]:
            continue
        for a in range(rotated.shape[1]):
            rotated[band, a] = 0.0
    for a in range(max_out - top_nu, max_out + top_nu + 1):
        for b in range(max_m - top_m, max_m + top_m + 1):
            factor = rotation_rows[a, b]
            if factor == 0.0:
                continue
            column = centre + (b - max_m)
            for band in range(len(active_bands)):
                if not active_bands[band]:
                    continue
                rotated[band, a] += factor * angular[band, point, column]


@njit(cache=True, nogil=True, inline="always")
def angular_weight(detector: np.ndarray, alpha: np.ndarray, rotated: np.ndarray, band: int,
                   detector_degree: int, mu: int, max_out: int) -> float:
    r""":math:`W_{\ell\kappa} = \alpha_\lambda(Y_{\lambda\mu} S'_{\ell\mu} + Y_{\lambda,-\mu} S'_{\ell,-\mu})`, the second term absent at :math:`\mu = 0` (step 5).

    Parameters
    ----------
    detector : ((L_A + 1)^2,) array
        :math:`Y_{\lambda\mu}(\hat a)` at :math:`\lambda^2 + \lambda + \mu`.
    alpha : (L_A + 1,) array
        :math:`\alpha_\lambda`.
    rotated : (bands, 2 L_A + 1) array
        :math:`S'_{\ell\nu}` at ``[b, nu + max_out]``.
    band, detector_degree, mu, max_out : int
        :math:`b`, :math:`\lambda`, :math:`\mu \ge 0`, :math:`L_A`.

    Returns
    -------
    float

    Example
    -------
    :math:`\lambda = \mu = 1`: :math:`2\,(Y_{11} S'_{1} + Y_{1,-1} S'_{-1}) = 2\,(4 \cdot 6 + 3 \cdot 5) = 78`:

    >>> angular_weight(np.array([0.0, 3.0, 0.0, 4.0]), np.array([1.0, 2.0]),
    ...                np.array([[5.0, 0.0, 6.0]]), 0, 1, 1, 1)
    78.0
    """
    detector_centre = detector_degree * detector_degree + detector_degree
    positive = alpha[detector_degree] * detector[detector_centre + mu]
    negative = alpha[detector_degree] * detector[detector_centre - mu] if mu else 0.0
    return positive * rotated[band, max_out + mu] + negative * rotated[band, max_out - mu]


@njit(cache=True, nogil=True, inline="always")
def radial_cubic(coefficients: np.ndarray, band: int, interval: int, ell: int, pair: int,
                 frequency: int, tau: float) -> complex:
    r"""The radial table :math:`((c^{(0)}\tau + c^{(1)})\tau + c^{(2)})\tau + c^{(3)}` by Horner's rule (step 6).

    ``coefficients[b, i, l, kappa, q, w]`` is :math:`c^{(q)}`, the
    coefficient of :math:`\tau^{3-q}`.

    Parameters
    ----------
    coefficients : (bands, intervals, L + 1, K, 4, W) complex array
    band, interval, ell, pair, frequency : int
    tau : float
        :math:`\tau = \ln r - \ln r_i`.

    Returns
    -------
    complex

    Example
    -------
    :math:`\tau^3 + 2\tau^2 + 3\tau + 4` at :math:`\tau = 2` is :math:`8 + 8 + 6 + 4 = 26`:

    >>> pack = np.array([1, 2, 3, 4], complex).reshape(1, 1, 1, 1, 4, 1)
    >>> radial_cubic(pack, 0, 0, 0, 0, 0, 2.0)
    (26+0j)
    """
    c0 = coefficients[band, interval, ell, pair, 0, frequency]
    c1 = coefficients[band, interval, ell, pair, 1, frequency]
    c2 = coefficients[band, interval, ell, pair, 2, frequency]
    c3 = coefficients[band, interval, ell, pair, 3, frequency]
    return ((c0 * tau + c1) * tau + c2) * tau + c3


@njit(cache=True, nogil=True, inline="always")
def add_degree_response(response: np.ndarray, rotated: np.ndarray, detector: np.ndarray,
                        alpha: np.ndarray, pair_lambda: np.ndarray, pair_mu: np.ndarray,
                        coefficients: np.ndarray, interval: int, tau: float, ell: int, max_out: int,
                        active_bands: np.ndarray) -> None:
    r"""Add :math:`\sum_\kappa W_{\ell\kappa} R_{\ell\kappa}(\tau, \omega)` of one degree :math:`\ell` to ``response[b, w]`` (steps 5-6, 8).

    Pairs with :math:`\mu > \min(\ell, L_A)` have no rotated channel; pairs
    of zero weight are skipped.

    Parameters
    ----------
    response : (bands, W) complex array
        Added to in the active bands.
    rotated : (bands, 2 L_A + 1) array
        :math:`S'_{\ell\nu}` of :func:`rotate_channels_into`.
    detector : ((L_A + 1)^2,) array
        :math:`Y_{\lambda\mu}(\hat a)`.
    alpha : (L_A + 1,) array
    pair_lambda, pair_mu : (K,) int arrays
    coefficients : (bands, intervals, L + 1, K, 4, W) complex array
    interval : int
        :math:`i`.
    tau : float
    ell, max_out : int
        :math:`\ell`, :math:`L_A`.
    active_bands : (bands,) bool array

    Returns
    -------
    None

    Example
    -------
    One pair :math:`(0, 0)`: :math:`W = \alpha_0 Y_{00} S'_{00} = 2 \cdot 3 \cdot 5 = 30`
    times the constant coefficient 1:

    >>> response = np.zeros((1, 1), complex)
    >>> pack = np.array([0, 0, 0, 1], complex).reshape(1, 1, 1, 1, 4, 1)
    >>> add_degree_response(response, np.array([[5.0]]), np.array([3.0]), np.array([2.0]),
    ...                     np.array([0]), np.array([0]), pack, 0, 0.5, 0, 0, np.array([True]))
    >>> response.tolist()
    [[(30+0j)]]
    """
    top_nu = min(ell, max_out)
    for band in range(len(active_bands)):
        if not active_bands[band]:
            continue
        for pair in range(len(pair_lambda)):
            mu = pair_mu[pair]
            if mu > top_nu:
                continue
            weight = angular_weight(detector, alpha, rotated, band, pair_lambda[pair], mu, max_out)
            if weight == 0.0:
                continue
            for w in range(response.shape[1]):
                response[band, w] += weight * radial_cubic(coefficients, band, interval, ell, pair, w, tau)


@njit(cache=True, nogil=True, parallel=True)
def _apply_points(points, receivers, looks, angular, times_ns, emitting, out_scale, starts, degree,
                  max_m, max_out, alpha, pair_lambda, pair_mu, log_r, coefficients,
                  absorption_per_m, speed_m_per_ns, omega_per_ns, flight, start_norm, jmax,
                  low_m, high_m):
    r""":math:`e^{-i\omega t_0} G_j(\omega)` for every OM, OMs in parallel (steps 2-8).

    Parameters
    ----------
    points, receivers, looks : (N, 3), (R, 3), (R, 3) arrays
        In the frame of the table, m.
    angular : (bands, N, channels) array
        :math:`S_{b,p,\ell m}`.
    times_ns : (N,) array
        :math:`t_p - t_0`, ns.
    emitting : (bands, N) bool array
    out_scale : (bands, R) array
        :math:`s_{bj}`, m\ :sup:`2`.
    starts : (L + 2,) int array
        :math:`s_\ell`.
    degree, max_m, max_out : int
        :math:`L`, :math:`M`, :math:`L_A`.
    alpha : (L_A + 1,) array
    pair_lambda, pair_mu : (K,) int arrays
    log_r : (I + 1,) array
        :math:`\ln r_i`.
    coefficients : (bands, I, L + 1, K, 4, W) complex array
    absorption_per_m, speed_m_per_ns : (bands,) arrays
    omega_per_ns : (W,) array
    flight : bool
    start_norm : 2-D array
        :func:`lighthit._directional_numba.wigner_start_norms` of ``jmax``.
    jmax : int
        :math:`\max(M, L_A)`.
    low_m, high_m : float
        Radial window, m.

    Returns
    -------
    (R, W) complex array
    """
    bands = coefficients.shape[0]
    frequencies = len(omega_per_ns)
    width = 2 * max_out + 1
    result = np.zeros((len(receivers), frequencies), np.complex128)
    for receiver in prange(len(receivers)):
        # scratch of one OM
        wigner = np.empty((degree + 1, width, max_m + 1), np.float64)
        detector = np.empty((max_out + 1) * (max_out + 1), np.float64)
        rotation_rows = np.empty((width, 2 * max_m + 1), np.float64)
        rotated = np.empty((bands, width), np.float64)
        cosines = np.empty(max_m + 1, np.float64)
        sines = np.empty(max_m + 1, np.float64)
        scale_phase = np.empty((bands, frequencies), np.complex128)
        response = np.empty((bands, frequencies), np.complex128)
        active_bands = np.empty(bands, np.bool_)
        for point in range(len(points)):
            # 2. the pair: window, bands, r, theta, phi
            dx = receivers[receiver, 0] - points[point, 0]
            dy = receivers[receiver, 1] - points[point, 1]
            dz = receivers[receiver, 2] - points[point, 2]
            radius = np.sqrt(dx * dx + dy * dy + dz * dz)
            if radius < low_m or radius > high_m:
                continue
            if not active_bands_into(active_bands, emitting, out_scale, point, receiver):
                continue
            radius, cos_theta, sin_theta, cos_phi, sin_phi = pair_geometry(dx, dy, dz)
            azimuth_multiples_into(cosines, sines, dx, dy)
            # 3. OM axis in the frame of r, its harmonics Y(a)
            axis_1, axis_2, axis_3 = axis_in_pair_frame(
                looks[receiver, 0], looks[receiver, 1], looks[receiver, 2], cos_theta, sin_theta,
                cos_phi, sin_phi)
            real_harmonics_full_into(axis_1, axis_2, axis_3, max_out, detector)
            # 4. Wigner d of theta
            wigner_d_into(degree, max_out, max_m, cos_theta, start_norm, jmax, wigner)
            # 6. interval and offset of the radial table
            interval, tau = radial_interval(log_r, radius)
            # 7. scale and phase
            scale_and_phase_into(scale_phase, active_bands, out_scale, receiver, radius,
                                 times_ns[point], absorption_per_m, speed_m_per_ns, omega_per_ns,
                                 flight)
            # 4-6. sum over degrees and detector pairs
            response[:, :] = 0.0
            for ell in range(degree + 1):
                real_rotation_rows_into(rotation_rows, wigner, ell, max_out, max_m, cosines, sines)
                rotate_channels_into(rotated, rotation_rows, angular, point, ell,
                                     starts[ell] + min(ell, max_m), max_m, max_out, active_bands)
                add_degree_response(response, rotated, detector, alpha, pair_lambda, pair_mu,
                                    coefficients, interval, tau, ell, max_out, active_bands)
            # 8. times scale and phase, summed over bands
            for band in range(bands):
                if active_bands[band]:
                    for w in range(frequencies):
                        result[receiver, w] += response[band, w] * scale_phase[band, w]
    return result
