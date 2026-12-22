r"""Light scattered exactly once, from a point flash to a point detector.

Why
---
The angular system (:mod:`lighthit.angular`) truncates the Henyey-Greenstein
(HG) phase function at degree :math:`L`. For :math:`g = 0.9` the coefficients
:math:`g^\ell` fall slowly (:math:`0.9^{96} \approx 4\times10^{-5}`), so the
light scattered once, which keeps the sharp forward peak of the phase
function, is badly described by a truncated series. Here it is computed in
coordinate space with the full HG function: a closed formula for the rate in
time and one-dimensional adaptive quadratures for the spectrum and the time
bins. :mod:`lighthit.green` and :mod:`lighthit.readout` take order 1 from here.

Notation
--------
=====================  ===========================  ==========================
symbol                 name in the code             unit
=====================  ===========================  ==========================
:math:`r`              ``radius_m``                 m
:math:`\hat s_0`       direction of the photon      1
:math:`c`              ``cosine``,                  1
                       :math:`\hat r\cdot\hat s_0`
:math:`t`              ``time_ns``, from emission   ns
:math:`S`              ``path_m``, :math:`S = vt`   m
:math:`a,\ b`          flights before and after     m
                       the scattering
:math:`\cos\theta_s`   ``scattering_cosine``        1
:math:`y,\ Y`          spheroid coordinate, its     1
                       largest value
:math:`\mu_s,\mu_t,g`  medium                       1/m, 1/m, 1
:math:`v`              ``speed_m_per_ns``           m/ns
=====================  ===========================  ==========================

Method
------
The fluence of one photon at the point :math:`\mathbf r`, per unit time
(m\ :sup:`-2` ns\ :sup:`-1`), from paths with one scattering:

1. **Directed photon** (:func:`path_rate_numpy`, ``cosine`` finite). The photon
   scatters at :math:`a\hat s_0` and flies :math:`b = |\mathbf r - a\hat s_0|`
   to the detector, :math:`a + b = S`. From
   :math:`b^2 = r^2 - 2arc + a^2 = (S - a)^2`:

   .. math::
       a = \frac{S^2 - r^2}{2(S - rc)}, \qquad
       \cos\theta_s = \frac{rc - a}{b}, \qquad
       \frac{da}{dS} = \frac{b}{S - rc} .

   The probability to scatter in :math:`da` into the solid angle
   :math:`1/b^2` of the detector, and to survive both flights, gives

   .. math::
       \frac{d\Phi_1}{dt} = \frac{\mu_s v\, p(\cos\theta_s)\, e^{-\mu_t S}}
       {b\,(S - rc)} .

2. **Isotropic flash** (``cosine`` = NaN). The scattering points of one
   :math:`S` lie on a prolate spheroid with foci at the source and the
   detector. In spheroidal coordinates :math:`a + b = r\sigma`,
   :math:`a - b = r\tau`, :math:`d^3x = \tfrac{r^3}{8}(\sigma^2 - \tau^2)\,
   d\sigma\, d\tau\, d\varphi` and :math:`ab = \tfrac{r^2}{4}(\sigma^2-\tau^2)`,
   so

   .. math::
       \frac{d\Phi_1}{dt} = \frac{\mu_s e^{-\mu_t S}}{4\pi}\int
       \frac{p(\cos\theta_s)}{a^2 b^2}\, \delta\!\left(t - \frac{S}{v}\right) d^3x
       = \frac{2\mu_s v\, e^{-\mu_t S}}{rS}\, Y \langle p\rangle,

   with :math:`\tau = \sigma\tanh y`, :math:`Y = \operatorname{artanh}(r/S)
   = \tfrac12\ln\frac{S+r}{S-r}`, and the mean of :math:`p` over
   :math:`y \in [0, Y]`. The law of cosines gives the scattering angle on the
   spheroid,

   .. math::
       \cos\theta_s = \frac{r^2 - a^2 - b^2}{2ab} = 1 - 2\delta\cosh^2 y,
       \qquad \delta = \frac{S^2 - r^2}{S^2},

   and :math:`a = \tfrac S2(1 + \tanh y)`. The mean is a 48-point
   Gauss-Legendre rule in :math:`y/Y` (:func:`spheroid_rule`); for
   :math:`g = 0`, :math:`\langle p\rangle = 1/4\pi` and the rate is
   :math:`\mu_s v\, e^{-\mu_t S}\ln\frac{S+r}{S-r}/(4\pi r S)`. The rate is
   infinite at the front :math:`S = r` (an integrable logarithm).
3. **Spectrum** (:func:`single_spectrum`): :math:`\int \frac{d\Phi_1}{dt}
   e^{i\omega t}\, dt` by adaptive quadrature in the excess path :math:`S - r`
   up to :math:`36/\mu_t`.
4. **Time bins** (:func:`single_bins`): the rate integrated over each bin,
   or against the Gaussian resolution of the readout.

Approximations: point source and point, isotropic, fully efficient detector
of unit cross-section; infinite homogeneous medium. Derivations and figures:
``docs/green-function.md``.
"""
from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike
from scipy.integrate import quad, quad_vec
from scipy.special import ndtr, roots_legendre

from .phase_functions import HenyeyGreenstein, KernelPhase, PhaseFunction, hg_phase  # noqa: F401 (public name here)

if TYPE_CHECKING:
    from .medium import Medium

#: Gauss-Legendre nodes of the spheroid mean :math:`\langle p\rangle` of an
#: isotropic flash. Against 200 nodes the rate changes by less than
#: :math:`10^{-13}` relative for :math:`g \le 0.95` (:math:`10^{-12}` for
#: :math:`g = 0.99`) at :math:`S - r` from :math:`10^{-6}` to 500 m and
#: :math:`r = 20` m (``tests/test_single.py::test_spheroid_rule_is_converged``).
SPHEROID_NODES = 48

#: The quadratures run up to the excess path :math:`36/\mu_t`; the light
#: beyond it is below :math:`e^{-36} \approx 2\times10^{-16}` of the
#: ballistic attenuation :math:`e^{-\mu_t r}`.
EXCESS_PATH_EXTINCTIONS = 36

#: Relative tolerance of :func:`single_spectrum`; its absolute tolerance is
#: :data:`SPECTRUM_ABSOLUTE` times the ballistic scale
#: :math:`e^{-\mu_t r}/4\pi r^2`. The tests reproduce independent integrals to
#: :math:`10^{-9}` with them (``tests/test_single.py``).
SPECTRUM_RELATIVE = 2e-10
SPECTRUM_ABSOLUTE = 1e-11

#: Relative and absolute (in the ballistic scale) tolerances of
#: :func:`single_bins`; the bins add up to the charge of
#: :func:`single_spectrum` within :math:`10^{-8}` (``tests/test_single.py``).
BINS_RELATIVE = 1e-9
BINS_ABSOLUTE = 1e-10

#: Relative tolerance of both quadratures for a phase function read from its
#: table: the lookup is accurate to about :math:`10^{-6}`
#: (``tests/test_phase_functions.py``), a smaller tolerance follows its noise.
TABLE_RELATIVE = 1e-7

#: Largest number of subintervals of the adaptive quadratures of one bin and
#: of a whole spectrum.
BIN_SUBINTERVALS = 200
SPECTRUM_SUBINTERVALS = 10000

#: A Gaussian readout is integrated up to this many :math:`\sigma` past the
#: last bin edge: :math:`\Phi(-10) \approx 8\times10^{-24}`.
SMEARING_SIGMAS = 10

#: Floor of the absolute tolerances (a zero tolerance would never be met).
TINY = 1e-300


class SingleSpectrum(NamedTuple):
    r"""The spectrum of order 1 at one point (step 3).

    Attributes
    ----------
    spectrum : (W,) complex array
        :math:`\Phi_1(\omega)`, m\ :sup:`-2`.
    error : float
        Error estimate of the quadrature, m\ :sup:`-2`.
    """
    spectrum: np.ndarray
    error: float


def unscattered_fluence(radius_m: ArrayLike, medium: Medium, *,
                        photons: float = 1.0) -> np.ndarray:
    r"""Fluence of the light that is not scattered, :math:`N_\gamma e^{-\mu_t r}/(4\pi r^2)`, m\ :sup:`-2`.

    Order 0 of an isotropic flash of :math:`N_\gamma` photons; per photon it
    is also the scale of the absolute tolerance of :func:`single_spectrum`.
    Computed as :math:`(N_\gamma e^{-\mu_t r})/(4\pi r r)` in this order, so
    the readout and the solver keep the last bit of the earlier releases.

    Parameters
    ----------
    radius_m : float or array
        :math:`r > 0`, m.
    medium : lighthit.medium.Medium
    photons : float
        :math:`N_\gamma \ge 0`.

    Returns
    -------
    float or array

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> fluence = unscattered_fluence(1.0, synthetic_medium())
    >>> bool(np.isclose(fluence, np.exp(-0.092) / (4 * np.pi)))
    True
    """
    return photons * np.exp(-medium.extinction_per_m * radius_m) / (4 * np.pi * radius_m * radius_m)


@lru_cache(maxsize=4)
def spheroid_rule(order: int = SPHEROID_NODES) -> tuple[np.ndarray, np.ndarray]:
    r"""Gauss-Legendre nodes and weights on :math:`[0, 1]` for the spheroid mean of step 2.

    Parameters
    ----------
    order : int
        Number of nodes.

    Returns
    -------
    nodes, weights : (order,) arrays
        The weights add up to 1.

    Example
    -------
    >>> nodes, weights = spheroid_rule(2)
    >>> np.round(nodes, 6), float(weights.sum())
    (array([0.211325, 0.788675]), 1.0)
    """
    x, w = roots_legendre(order)
    return (x + 1) / 2, w / 2


def path_rate_numpy(path_m: ArrayLike, radius_m: float, cosine: float, speed_m_per_ns: float,
                    scattering_per_m: float, extinction_per_m: float, g: float,
                    nodes: np.ndarray, weights: np.ndarray,
                    phase_function: PhaseFunction | None = None) -> np.ndarray:
    r"""Rate of order 1, :math:`d\Phi_1/dt` (m\ :sup:`-2` ns\ :sup:`-1`), at the total paths :math:`S` (steps 1-2).

    Directed photon (``cosine`` finite):

    .. math::
        \frac{\mu_s v\, p(\cos\theta_s)\, e^{-\mu_t S}}{b\,(S - rc)},\quad
        a = \frac{S^2 - r^2}{2(S - rc)},\ b = S - a,\
        \cos\theta_s = \frac{rc - a}{b} .

    Isotropic flash (``cosine`` NaN):

    .. math::
        \frac{2\mu_s v\, e^{-\mu_t S}\, Y\langle p\rangle}{rS},\quad
        Y = \tfrac12\ln\!\Big(1 + \frac{2r}{S - r}\Big),\
        \langle p\rangle = \sum_i w_i\, p(1 - 2\delta\cosh^2(Y x_i)) .

    Zero for :math:`S \le r` (before the light front). The positional
    signature is that of the compiled
    :func:`lighthit.single_fast.single_scattering_path_rate`, so the two are
    interchangeable in the quadratures.

    Parameters
    ----------
    path_m : float or (P,) array
        :math:`S`, m.
    radius_m : float
        :math:`r`, m.
    cosine : float
        :math:`c = \hat r\cdot\hat s_0`, or NaN for an isotropic flash.
    speed_m_per_ns : float
        :math:`v`, m/ns.
    scattering_per_m, extinction_per_m : float
        :math:`\mu_s`, :math:`\mu_t`, 1/m.
    g : float
        HG anisotropy; not read with a ``phase_function``.
    nodes, weights : arrays
        :func:`spheroid_rule`.
    phase_function : lighthit.phase_functions.PhaseFunction, optional
        The function in place of HG.

    Returns
    -------
    array of the shape of ``path_m``

    Example
    -------
    Isotropic scattering, :math:`g = 0`, against the closed form of step 2:

    >>> nodes, weights = spheroid_rule()
    >>> S, r = 25.0, 20.0
    >>> rate = path_rate_numpy(S, radius_m=r, cosine=np.nan, speed_m_per_ns=0.2,
    ...                        scattering_per_m=0.02, extinction_per_m=0.09, g=0.0,
    ...                        nodes=nodes, weights=weights)
    >>> closed = 0.02 * 0.2 * np.exp(-0.09 * S) * np.log((S + r) / (S - r)) / (4 * np.pi * r * S)
    >>> bool(np.isclose(rate, closed, rtol=1e-14))
    True
    """
    path_m = np.asarray(path_m, dtype=float)
    if phase_function is None:
        phase_function = HenyeyGreenstein(g)
    rate = np.zeros(path_m.shape)
    after_front = path_m > radius_m
    path = path_m[after_front]
    attenuation = np.exp(-extinction_per_m * path)
    if not np.isnan(cosine):
        # 1. directed photon
        a = (path - radius_m) * (path + radius_m) / (2 * (path - radius_m * cosine))
        b = path - a
        scattering_cosine = (radius_m * cosine - a) / b
        rate[after_front] = (scattering_per_m * speed_m_per_ns * phase_function(scattering_cosine)
                             * attenuation / (b * (path - radius_m * cosine)))
        return rate

    # 2. isotropic flash: mean of p over the spheroid coordinate y in [0, Y]
    Y = 0.5 * np.log1p(2 * radius_m / (path - radius_m))
    if phase_function == HenyeyGreenstein(0.0):
        average = np.full_like(path, 1 / (4 * np.pi))
    else:
        delta = (path - radius_m) * (path + radius_m) / path**2
        angle = 1 - 2 * delta[:, None] * np.cosh(Y[:, None] * nodes)**2
        average = phase_function(angle) @ weights
    rate[after_front] = (2 * speed_m_per_ns * scattering_per_m * attenuation * Y * average
                         / (radius_m * path))
    return rate


def _path_rate_numpy_scalar(path_m, radius_m, cosine, speed_m_per_ns, scattering_per_m,
                            extinction_per_m, g, nodes, weights, phase_function=None):
    """:func:`path_rate_numpy` at one path, as a float (the NumPy quadrature backend)."""
    return float(path_rate_numpy(path_m, radius_m=radius_m, cosine=cosine,
                                 speed_m_per_ns=speed_m_per_ns,
                                 scattering_per_m=scattering_per_m,
                                 extinction_per_m=extinction_per_m, g=g, nodes=nodes,
                                 weights=weights, phase_function=phase_function))


def _phase_arguments(medium: Medium, backend: str) -> KernelPhase:
    """``g`` of the rate kernels and, for a function other than HG, their last argument.

    The compiled kernel takes the table of the function, the NumPy kernel the
    function itself; both take None for HG.
    """
    if medium.g is not None:
        return KernelPhase(medium.g, None)
    if backend == "numpy":
        return KernelPhase(medium.phase_function.mean_cosine, medium.phase_function)
    return medium.phase_function.kernel()


def _check_single_backend(backend):
    if backend not in ("auto", "numpy", "numba"):
        raise ValueError("single_backend must be 'auto', 'numpy' or 'numba'")
    return backend


@lru_cache(maxsize=3)
def _path_rate_backend(backend="auto"):
    """The scalar rate kernel and the name of its backend; imports Numba only when asked."""
    backend = _check_single_backend(backend)
    if backend == "numpy":
        return _path_rate_numpy_scalar, "numpy"
    try:
        from .single_fast import single_scattering_path_rate
    except ModuleNotFoundError as exc:
        if exc.name != "numba":
            raise
        if backend == "numba":
            raise ImportError(
                "The numba single-scattering backend requires the optional "
                "accelerate extra: python -m pip install 'lighthit[accelerate]'"
            ) from exc
        return _path_rate_numpy_scalar, "numpy"
    return single_scattering_path_rate, "numba"


def single_quadrature_backend(backend: str = "auto") -> str:
    """The backend of the order-1 quadratures that ``backend`` resolves to.

    Parameters
    ----------
    backend : {"auto", "numpy", "numba"}
        ``auto`` takes Numba when it is installed.

    Returns
    -------
    str
        ``"numpy"`` or ``"numba"``.

    Example
    -------
    >>> single_quadrature_backend("numpy")
    'numpy'
    """
    return _path_rate_backend(backend)[1]


def _quadrature_geometry(radius_m, cosine):
    """The checked radius and the cosine, NaN for an isotropic flash."""
    radius = float(radius_m)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("Finite radius_m > 0 required")
    if cosine is None:
        return radius, np.nan
    cosine = float(cosine)
    if not np.isfinite(cosine) or not -1 <= cosine < 1:
        raise ValueError("Directed point receiver requires -1 <= cosine < 1")
    return radius, cosine


def single_scattering_rate(time_ns: ArrayLike, radius_m: float, cosine: float | None,
                           medium: Medium) -> np.ndarray:
    r"""Fluence rate of order 1, :math:`d\Phi_1/dt` in m\ :sup:`-2` ns\ :sup:`-1`, with the full HG function (steps 1-2).

    Parameters
    ----------
    time_ns : array
        Times after the emission, ns.
    radius_m : float
        Distance :math:`r > 0` of the detector, m.
    cosine : float or None
        :math:`\hat r\cdot\hat s_0` of a directed photon, :math:`-1 \le c < 1`;
        ``None`` for an isotropic flash.
    medium : lighthit.medium.Medium

    Returns
    -------
    array of the shape of ``time_ns``
        Zero before the front :math:`t = r/v`; for an isotropic flash
        :math:`+\infty` exactly at the front.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> water = synthetic_medium()
    >>> front_ns = 20.0 / water.speed_m_per_ns
    >>> single_scattering_rate([front_ns - 1, front_ns], radius_m=20.0, cosine=None, medium=water)
    array([ 0., inf])
    """
    t = np.asarray(time_ns, dtype=float)
    if not np.isfinite(t).all() or not np.isfinite(radius_m) or radius_m <= 0:
        raise ValueError("Finite times and radius_m > 0 required")
    if cosine is not None and not (-1 <= cosine < 1):
        raise ValueError("Directed point receiver requires -1 <= cosine < 1")
    if medium.scattering_per_m == 0:
        return np.zeros(t.shape, dtype=float)
    r = float(radius_m)
    path_m = medium.speed_m_per_ns * t
    nodes, weights = spheroid_rule()
    rate = path_rate_numpy(path_m, radius_m=r, cosine=np.nan if cosine is None else cosine,
                           speed_m_per_ns=medium.speed_m_per_ns,
                           scattering_per_m=medium.scattering_per_m,
                           extinction_per_m=medium.extinction_per_m, g=medium.g,
                           nodes=nodes, weights=weights, phase_function=medium.phase_function)
    if cosine is None:
        rate[path_m == r] = np.inf
    return rate


def single_spectrum(omega_per_ns: ArrayLike, radius_m: float, cosine: float | None,
                    medium: Medium, *,
                    backend: str = "auto") -> SingleSpectrum:
    r"""Spectrum of order 1, :math:`\Phi_1(\omega) = \int \frac{d\Phi_1}{dt} e^{i\omega t} dt` in m\ :sup:`-2` (step 3).

    One adaptive quadrature (:func:`scipy.integrate.quad_vec`) over the
    excess path :math:`S - r \in [0, 36/\mu_t]` for all frequencies at once,

    .. math::
        \Phi_1(\omega) = \int_0^{36/\mu_t} \frac{1}{v}\,\frac{d\Phi_1}{dt}
        \Big|_{S = r + x}\, e^{i\omega (r + x)/v}\, dx .

    The light beyond the cut is below :math:`e^{-36}` of the ballistic scale
    and is not in the returned error estimate.

    Parameters
    ----------
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns.
    radius_m : float
        :math:`r > 0`, m.
    cosine : float or None
        As in :func:`single_scattering_rate`.
    medium : lighthit.medium.Medium
    backend : {"auto", "numpy", "numba"}
        Kernel of the rate (:func:`single_quadrature_backend`).

    Returns
    -------
    SingleSpectrum

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> spectrum, error = single_spectrum([0.0], radius_m=20.0, cosine=0.5,
    ...                                   medium=synthetic_medium())
    >>> float(spectrum[0].real) > 0, error < 1e-12
    (True, True)
    """
    omega_per_ns = np.asarray(omega_per_ns, float)
    if omega_per_ns.ndim != 1 or not len(omega_per_ns) or not np.isfinite(omega_per_ns).all():
        raise ValueError("omega_per_ns must be a finite nonempty 1-D array")
    path_rate, resolved_backend = _path_rate_backend(backend)
    if medium.scattering_per_m == 0:
        return SingleSpectrum(np.zeros_like(omega_per_ns, complex), 0.0)
    v = medium.speed_m_per_ns
    r, cosine_value = _quadrature_geometry(radius_m, cosine)
    cutoff_m = EXCESS_PATH_EXTINCTIONS / medium.extinction_per_m
    scale = unscattered_fluence(r, medium)
    nodes, weights = spheroid_rule()
    g, table = _phase_arguments(medium, resolved_backend)

    # the integrand in the excess path; the kernels are called with positional
    # arguments, the fastest call of a compiled dispatcher
    if resolved_backend == "numba":
        from .single_fast import single_spectrum_integrand

        def integrand(excess_m):
            return single_spectrum_integrand(
                r + excess_m, r, cosine_value, v, medium.scattering_per_m,
                medium.extinction_per_m, g, nodes, weights, omega_per_ns, table)
    else:
        def integrand(excess_m):
            path = r + excess_m
            # the quadrature may evaluate the front, where the isotropic rate
            # is +inf; one point has zero measure
            if path <= r:
                return np.zeros_like(omega_per_ns, dtype=complex)
            t = path / v
            value = path_rate(path, r, cosine_value, v,
                              medium.scattering_per_m, medium.extinction_per_m,
                              g, nodes, weights, table) / v
            return value * np.exp(1j * omega_per_ns * t)

    result, error = quad_vec(integrand, 0, cutoff_m,
                             epsabs=max(scale * SPECTRUM_ABSOLUTE, TINY),
                             epsrel=SPECTRUM_RELATIVE if table is None else TABLE_RELATIVE, limit=SPECTRUM_SUBINTERVALS)
    return SingleSpectrum(result, float(error))


def single_bins(edges_ns: ArrayLike, radius_m: float, cosine: float | None, medium: Medium,
                sigma_ns: float = 0.0, *, backend: str = "auto") -> np.ndarray:
    r"""Order 1 integrated over time bins, with no frequency cutoff (step 4).

    Without smearing, every bin is :math:`\int_{t_j}^{t_{j+1}} \frac{d\Phi_1}{dt}\,dt`
    from the front on. With a Gaussian readout of width :math:`\sigma` it is

    .. math::
        \int \frac{d\Phi_1}{dt}\,\Big[\Phi\Big(\frac{t_{j+1} - t}{\sigma}\Big)
        - \Phi\Big(\frac{t_j - t}{\sigma}\Big)\Big]\, dt,

    :math:`\Phi` the normal cumulative distribution, for all bins in one
    adaptive quadrature from the front up to
    :math:`\min(t_{front} + 36/(\mu_t v),\ t_{last} + 10\sigma)`.

    Parameters
    ----------
    edges_ns : (B + 1,) array
        Bin edges after the emission, increasing, ns.
    radius_m : float
        :math:`r > 0`, m.
    cosine : float or None
        As in :func:`single_scattering_rate`.
    medium : lighthit.medium.Medium
    sigma_ns : float
        :math:`\sigma \ge 0` of the readout, ns.
    backend : {"auto", "numpy", "numba"}
        Kernel of the rate.

    Returns
    -------
    (B,) array
        m\ :sup:`-2` per bin.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> front_ns = 20.0 / synthetic_medium().speed_m_per_ns
    >>> bins = single_bins([0.0, front_ns, front_ns + 50.0], radius_m=20.0, cosine=0.5,
    ...                    medium=synthetic_medium())
    >>> float(bins[0]), bool(bins[1] > 0)
    (0.0, True)
    """
    edges_ns = np.asarray(edges_ns, float)
    if (edges_ns.ndim != 1 or len(edges_ns) < 2 or not np.isfinite(edges_ns).all()
            or np.any(np.diff(edges_ns) <= 0)):
        raise ValueError("edges_ns must be finite and strictly increasing")
    if not np.isfinite(sigma_ns) or sigma_ns < 0:
        raise ValueError("sigma_ns must be nonnegative")
    path_rate, resolved_backend = _path_rate_backend(backend)
    if medium.scattering_per_m == 0:
        return np.zeros(len(edges_ns) - 1)
    radius_m, cosine_value = _quadrature_geometry(radius_m, cosine)
    speed = medium.speed_m_per_ns
    front = radius_m / speed
    # radius_m**2 (in place of unscattered_fluence, which squares as r * r) keeps
    # the last bit of epsabs, and so the quadrature, of the earlier releases
    scale = np.exp(-medium.extinction_per_m * radius_m) / (4 * np.pi * radius_m**2)
    epsabs = max(scale * BINS_ABSOLUTE, TINY)
    nodes, weights = spheroid_rule()
    g, table = _phase_arguments(medium, resolved_backend)
    epsrel = BINS_RELATIVE if table is None else TABLE_RELATIVE

    # the kernel is called with positional arguments (fastest compiled dispatch)
    def rate(t):
        return path_rate(speed * t, radius_m, cosine_value, speed,
                         medium.scattering_per_m, medium.extinction_per_m,
                         g, nodes, weights, table)

    # without smearing: each bin from the front on
    if sigma_ns == 0:
        result = np.zeros(len(edges_ns) - 1)
        for j, (lo, hi) in enumerate(zip(edges_ns[:-1], edges_ns[1:], strict=True)):
            if hi > front:
                result[j] = quad(rate, max(lo, front), hi, epsabs=epsabs,
                                 epsrel=epsrel, limit=BIN_SUBINTERVALS)[0]
        return result

    # Gaussian readout: all bins in one quadrature over the arrival time
    upper = min(front + EXCESS_PATH_EXTINCTIONS / (medium.extinction_per_m * speed),
                edges_ns[-1] + SMEARING_SIGMAS * sigma_ns)
    if upper <= front:
        return np.zeros(len(edges_ns) - 1)

    def integrand(t):
        weight = ndtr((edges_ns[1:] - t) / sigma_ns) - ndtr((edges_ns[:-1] - t) / sigma_ns)
        return rate(t) * weight

    result, _ = quad_vec(integrand, front, upper, epsabs=epsabs, epsrel=epsrel,
                         limit=SPECTRUM_SUBINTERVALS)
    return result

