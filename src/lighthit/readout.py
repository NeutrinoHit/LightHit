r"""From spectra in frequency to the light in time bins.

Why
---
The scattered light of order :math:`\ge 2` is computed as a spectrum
:math:`U(\omega)` on a finite grid of frequencies (:mod:`lighthit.green`, the
tables of the routes). A detector counts photons in time bins, with the time
resolution of its readout. This module turns spectra into bins: every route
of LightHit reads its order :math:`\ge 2` out through :func:`inverse_bins` or
:func:`readout_bins`. Orders 0 and 1 of the point solver are integrated in
physical time instead (:func:`time_bins`), so their sharp front is exact.

Notation
--------
=============================  =============================  =========================
symbol                         name in the code               unit
=============================  =============================  =========================
:math:`\omega_i`               ``omega_per_ns``               rad/ns, from 0
:math:`w_i`                    ``weight_per_ns``              rad/ns
                               (:func:`frequency_weights`)
:math:`U(\omega)`              ``spectrum``                   light per unit
                                                              (photons, m\ :sup:`-2`, pe)
:math:`t_j,\ t_{j+1}`          ``edges_ns``                   ns
:math:`\Delta_j,\ \bar t_j`    ``width_ns``, ``centre_ns``    ns
:math:`\sigma`                 ``sigma_ns``                   ns
=============================  =============================  =========================

Method
------
1. **Inverse transform.** With :math:`U(\omega) = \int u(t)\, e^{+i\omega t}dt`
   and :math:`u` real, :math:`U(-\omega) = \overline{U(\omega)}`, so

   .. math::
       u(t) = \frac{1}{2\pi}\int_{-\infty}^{\infty} U(\omega)\, e^{-i\omega t}\,d\omega
       = \frac{1}{\pi}\,\mathrm{Re}\int_0^\infty U(\omega)\, e^{-i\omega t}\, d\omega .

2. **Exact bin integral.** The time integral over a bin is done exactly,

   .. math::
       \int_{t_j}^{t_{j+1}} e^{-i\omega t}\, dt
       = \Delta_j\, \frac{\sin(\omega\Delta_j/2)}{\omega\Delta_j/2}\, e^{-i\omega \bar t_j} .

3. **Time resolution.** A Gaussian readout of width :math:`\sigma` convolves
   :math:`u` with a normal density, i.e. multiplies :math:`U` by
   :math:`e^{-\sigma^2\omega^2/2}`.
4. **Quadrature in** :math:`\omega` (:func:`frequency_weights`): the
   trapezoid rule on the grid, :math:`[0, \omega_{max}]`. Together
   (:func:`bin_kernel`, :func:`inverse_bins`):

   .. math::
       u_j = \mathrm{Re}\sum_i \frac{w_i}{\pi}\, e^{-\sigma^2\omega_i^2/2}\,
       \Delta_j\,\mathrm{sinc}\Big(\frac{\omega_i\Delta_j}{2\pi}\Big)
       e^{-i\omega_i\bar t_j}\, U(\omega_i),
       \qquad \mathrm{sinc}(x) = \frac{\sin\pi x}{\pi x} .

   The cut at :math:`\omega_{max}` and the quadrature can leave signed
   ringing in the bins; it is neither clipped nor renormalised.
5. **Period of the grid** (:func:`readout_bins`): a sum over frequencies
   spaced by :math:`\delta\omega` repeats in time every
   :math:`2\pi/\delta\omega`. A coarse table grid is first interpolated onto
   a finer readout grid with the same cut (cubic splines of the real and
   imaginary parts); a window longer than the period gets a warning.
6. **Point solver** (:func:`time_bins`): order :math:`\ge 2` by steps 1-4;
   order 1 by :func:`lighthit.single.single_bins` in physical time; order 0
   of an isotropic flash is the delta :math:`e^{-\mu_t r}/(4\pi r^2)` at the
   front :math:`t_e + r/v`, in its bin or spread by the normal
   distribution.

Derivations and figures: ``docs/green-function.md``.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from scipy.interpolate import CubicSpline
from scipy.special import ndtr

from .single import single_bins, unscattered_fluence

if TYPE_CHECKING:
    from .green import GreenResult

#: Relative slack of the comparison of a time window with the period of the
#: frequency grid (a window of exactly one period is allowed).
PERIOD_SLACK = 1e-9

#: Absolute tolerance, rad/ns, of "the readout grid ends at the cut of the table".
CUT_TOLERANCE = 1e-12


#: Highest frequency of the tables and of the readout of the routes, rad/ns.
#: Doubling it from 0.6 to 1.2 changed the bins of the synthetic water by 4.2 %.
OMEGA_MAX_PER_NS = 1.2
#: Nodes of the uniform readout grid of the routes.
READOUT_NODES = 321

#: Window of the time bins, ns from the time origin of an OM. The part before
#: the origin shows the light that a wrong clock would put there.
READOUT_WINDOW_NS = (-60.0, 740.0)
#: Default width of a time bin, ns.
READOUT_BIN_NS = 5.0
#: Rounding allowed when the window is divided into whole bins, in bins.
WHOLE_BINS_ATOL = 1e-6


def window_edges_ns(bin_ns: float = READOUT_BIN_NS, window_ns: tuple[float, float] = READOUT_WINDOW_NS) -> np.ndarray:
    r"""Edges of equal time bins from the start of the window to its end or just beyond it.

    .. math::
        t_j = t_{start} + j\,\Delta t, \qquad j = 0, \dots, \lceil (t_{end} - t_{start})/\Delta t \rceil

    Parameters
    ----------
    bin_ns : float
        Width :math:`\Delta t` of a bin, ns.
    window_ns : (float, float)
        Start and end of the window, ns.

    Returns
    -------
    (B + 1,) array
        ns.

    Example
    -------
    >>> edges_ns = window_edges_ns()
    >>> len(edges_ns) - 1, edges_ns[[0, 1, -1]].tolist()
    (160, [-60.0, -55.0, 740.0])

    A width that does not divide the window covers all of it:

    >>> window_edges_ns(3.0, window_ns=(0.0, 10.0)).tolist()
    [0.0, 3.0, 6.0, 9.0, 12.0]
    """
    start_ns, end_ns = window_ns
    if not (np.isfinite(bin_ns) and 0 < bin_ns <= end_ns - start_ns):
        raise ValueError(f"bin_ns is the width of a time bin: it must be positive and at most "
                         f"{end_ns - start_ns:g} ns, the length of the readout window; got {bin_ns}")
    bins = int(np.ceil((end_ns - start_ns) / bin_ns - WHOLE_BINS_ATOL))
    return start_ns + bin_ns * np.arange(bins + 1)


def frequency_weights(omega_per_ns: ArrayLike) -> np.ndarray:
    r"""Trapezoid weights :math:`w_i` of :math:`\int_0^{\omega_{max}} d\omega` on a grid from 0 (step 4).

    .. math::
        w_0 = \tfrac12\delta_1, \quad w_i = \tfrac12(\delta_i + \delta_{i+1}),
        \quad w_{last} = \tfrac12\delta_{last}, \qquad \delta_i = \omega_i - \omega_{i-1} .

    Parameters
    ----------
    omega_per_ns : (W,) array
        :math:`\omega_0 = 0 < \omega_1 < \dots`, rad/ns; at least two.

    Returns
    -------
    (W,) array
        rad/ns; they add up to :math:`\omega_{max}`.

    Example
    -------
    >>> frequency_weights([0.0, 0.1, 0.3])
    array([0.05, 0.15, 0.1 ])
    """
    omega_per_ns = np.asarray(omega_per_ns, float)
    if (omega_per_ns.ndim != 1 or len(omega_per_ns) < 2 or not np.isfinite(omega_per_ns).all()
            or omega_per_ns[0] != 0 or np.any(np.diff(omega_per_ns) <= 0)):
        raise ValueError("Time inversion requires at least two increasing frequencies starting at zero")
    step = np.diff(omega_per_ns)
    return np.r_[step[0] / 2, (step[:-1] + step[1:]) / 2, step[-1] / 2]


def bin_kernel(omega_per_ns: ArrayLike, edges_ns: ArrayLike, sigma_ns: float = 0.0) -> np.ndarray:
    r"""Matrix from a half-axis spectrum to time bins (steps 1-4).

    .. math::
        K_{ji} = \Delta_j\,\mathrm{sinc}\Big(\frac{\omega_i\Delta_j}{2\pi}\Big)
        e^{-i\omega_i\bar t_j}\; \frac{w_i\, e^{-\sigma^2\omega_i^2/2}}{\pi},
        \qquad u_j = \mathrm{Re}\sum_i K_{ji}\, U(\omega_i) .

    Parameters
    ----------
    omega_per_ns : (W,) array
        Grid from 0, rad/ns.
    edges_ns : (B + 1,) array
        Increasing bin edges, ns.
    sigma_ns : float
        :math:`\sigma \ge 0`, ns.

    Returns
    -------
    (B, W) complex array
        :math:`K_{ji}`, dimensionless: the bin width :math:`\Delta_j` (ns)
        times the frequency weight :math:`w_i/\pi` (rad/ns), so that
        :math:`u_j` has the unit of :math:`U` (pe for a spectrum in pe).

    Example
    -------
    A constant spectrum :math:`U = 1` is a delta at :math:`t = 0`; read out
    with :math:`\sigma = 0.2` ns the bins get
    :math:`\Phi(2.5) - \Phi(-2.5) = 0.9876` and :math:`\Phi(7.5) - \Phi(2.5) = 0.0062`:

    >>> kernel = bin_kernel(np.linspace(0.0, 40.0, 4001), [-0.5, 0.5, 1.5], 0.2)
    >>> np.round((kernel @ np.ones(4001)).real, 4)
    array([0.9876, 0.0062])
    """
    omega_per_ns = np.asarray(omega_per_ns, float)
    edges = np.asarray(edges_ns, float)
    weight_per_ns = frequency_weights(omega_per_ns)
    width_ns = np.diff(edges)
    centre_ns = (edges[:-1] + edges[1:]) / 2
    return (width_ns[:, None] * np.sinc(width_ns[:, None] * omega_per_ns / (2 * np.pi))
            * np.exp(-1j * centre_ns[:, None] * omega_per_ns)
            * (weight_per_ns * np.exp(-0.5 * (omega_per_ns * sigma_ns)**2) / np.pi))


def inverse_bins(omega_per_ns: ArrayLike, spectrum: ArrayLike, edges_ns: ArrayLike,
                 sigma_ns: float = 0.0) -> np.ndarray:
    r"""Light per time bin from spectra on a frequency grid from 0 (steps 1-4).

    :math:`u_j = \mathrm{Re}\sum_i K_{ji}\, U(\omega_i)` with the kernel of
    :func:`bin_kernel`. Values are neither clipped nor renormalised.

    Parameters
    ----------
    omega_per_ns : (W,) array
        Grid from 0, rad/ns.
    spectrum : (W, D) complex array
        :math:`U(\omega)` of ``D`` observations.
    edges_ns : (B + 1,) array
        Increasing bin edges, ns.
    sigma_ns : float
        Gaussian time resolution :math:`\sigma \ge 0`, ns.

    Returns
    -------
    (D, B) array
        The light of every bin, in the unit of :math:`U`.

    Example
    -------
    A flash at :math:`t_0 = 12` ns, :math:`U = e^{i\omega t_0}`, read out with
    :math:`\sigma = 2` ns:

    >>> omega = np.linspace(0.0, 5.0, 2001)
    >>> bins = inverse_bins(omega, np.exp(12j * omega)[:, None], [8.0, 12.0, 16.0], sigma_ns=2.0)
    >>> np.round(bins, 4)
    array([[0.4772, 0.4772]])
    """
    omega_per_ns = np.asarray(omega_per_ns, float)
    edges = np.asarray(edges_ns, float)
    spectrum = np.asarray(spectrum, complex)
    if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
            or np.any(np.diff(edges) <= 0)):
        raise ValueError("Time edges must be finite and strictly increasing")
    if not np.isfinite(sigma_ns) or sigma_ns < 0:
        raise ValueError("sigma_ns must be finite and nonnegative")
    if (spectrum.ndim != 2 or spectrum.shape[0] != len(omega_per_ns)
            or not np.isfinite(spectrum).all()):
        raise ValueError("spectrum must have shape (frequency, observation)")
    return (bin_kernel(omega_per_ns, edges, sigma_ns) @ spectrum).real.T


def readout_bins(omega_per_ns: ArrayLike, spectrum: ArrayLike, edges_ns: ArrayLike,
                 readout_omega_per_ns: ArrayLike | None = None) -> np.ndarray:
    r"""Light per time bin from spectra on a table grid, through a finer readout grid (step 5).

    A sum over frequencies spaced by :math:`\delta\omega` repeats in time every
    :math:`2\pi/\delta\omega`. When ``readout_omega_per_ns`` is given (a finer grid
    with the same cut :math:`\omega_{max}`), :math:`U` is first interpolated
    onto it by cubic splines of its real and imaginary parts, as the routes do
    for order :math:`\ge 2`. A time window longer than the period of the grid
    actually used would hold several copies of the waveform; a
    ``RuntimeWarning`` reports it.

    Parameters
    ----------
    omega_per_ns : (W,) array
        Table grid from 0, rad/ns.
    spectrum : (W, D) complex array
        :math:`U` on the table grid, relative to the time origin of the bins.
    edges_ns : (B + 1,) array
        Bin edges, ns.
    readout_omega_per_ns : (W',) array, optional
        Readout grid from 0 with the same cut; ignored if it is the table grid
        or ends elsewhere.

    Returns
    -------
    (D, B) array

    Example
    -------
    The pulse :math:`e^{-t/\tau}/\tau` (:math:`\tau` = 20 ns,
    :math:`U = 1/(1 - i\omega\tau)`) on a grid of period 335 ns, read out in
    a 300 ns window:

    >>> omega = np.linspace(0.0, 1.2, 65)
    >>> bins = readout_bins(omega, (1 / (1 - 20j * omega))[:, None], np.arange(-20.0, 281.0, 20.0),
    ...                     readout_omega_per_ns=np.linspace(0.0, 1.2, 321))
    >>> round(float(bins.sum()), 2)
    1.0
    """
    omega_per_ns = np.asarray(omega_per_ns, float)
    spectrum = np.asarray(spectrum, complex)
    grid = omega_per_ns

    # 1. the spline of the table onto the readout grid
    if readout_omega_per_ns is not None and len(omega_per_ns) > 1:
        readout = np.asarray(readout_omega_per_ns, float)
        same = len(readout) == len(omega_per_ns) and np.allclose(readout, omega_per_ns)
        if not same and np.isclose(readout[-1], omega_per_ns[-1], rtol=0, atol=CUT_TOLERANCE):
            spectrum = (CubicSpline(omega_per_ns, spectrum.real, axis=0)(readout)
                        + 1j * CubicSpline(omega_per_ns, spectrum.imag, axis=0)(readout))
            grid = readout

    # 2. the window against the period 2 pi / d omega of the grid used
    edges = np.asarray(edges_ns, float)
    period = 2 * np.pi / float(np.max(np.diff(grid))) if len(grid) > 1 else np.inf
    if edges[-1] - edges[0] > period * (1 + PERIOD_SLACK):
        warnings.warn(f"time window of {edges[-1] - edges[0]:g} ns is longer than the "
                      f"{period:g} ns period of the frequency grid; the bins hold repeated "
                      "copies of the waveform (set KernelConfig.readout_omega_per_ns)",
                      RuntimeWarning, stacklevel=2)

    # 3. the bins
    return inverse_bins(grid, spectrum, edges)


def table_frequencies(nodes: int = 65, *, omega_max_per_ns: float = OMEGA_MAX_PER_NS,
                      readout_nodes: int = READOUT_NODES) -> np.ndarray:
    r"""Frequencies of the order :math:`\ge 2` tables: dense at small :math:`\omega`, a subset of the readout grid.

    The spline of step 5 loses light that arrives a time :math:`T` after the
    origin where the step of the table grid approaches :math:`\pi/T`. Late
    light is smooth, its spectrum lives at small :math:`\omega`, so the nodes
    follow

    .. math::
        \omega_k = \omega_{max}\Bigl(\frac{k}{N - 1}\Bigr)^2,

    each moved to the readout node :math:`i_k`, with :math:`i_k > i_{k-1}`.
    At these nodes the spline is exact.

    Half the sum of absolute differences of the 5 ns bins over the charge,
    65 nodes against the full readout grid, for flashes, showers of 10 m and
    tracks of 500 m at 5 to 120 m (synthetic water, 2026-12-22): equal steps
    0.009 to 0.30, this grid below 5e-5. A second shower 40 m further on the
    same clock, the worst case: 0.33 and 0.05.

    Parameters
    ----------
    nodes : int
        :math:`N`, from 2 to ``readout_nodes``.
    omega_max_per_ns : float
        :math:`\omega_{max}`, rad/ns.
    readout_nodes : int
        Nodes of the uniform readout grid.

    Returns
    -------
    (N,) array
        rad/ns, increasing from 0.

    Example
    -------
    >>> grid = table_frequencies()
    >>> len(grid), float(grid[0]), float(grid[-1])
    (65, 0.0, 1.2)
    >>> steps = np.diff(grid)
    >>> round(float(steps[0]), 5), round(float(steps.max()), 5)
    (0.00375, 0.0375)
    """
    if not 2 <= nodes <= readout_nodes:
        raise ValueError(f"nodes must lie in 2..{readout_nodes}")
    position = np.rint((readout_nodes - 1) * np.linspace(0.0, 1.0, nodes) ** 2).astype(int)
    for k in range(1, nodes):
        position[k] = max(position[k], position[k - 1] + 1)
    return np.linspace(0.0, omega_max_per_ns, readout_nodes)[position]


#: Readout grid of the shower and muon routes, rad/ns: uniform, period 1676 ns.
READOUT_PER_NS = np.linspace(0.0, OMEGA_MAX_PER_NS, READOUT_NODES)
#: Frequencies on which the tables of the routes are built, rad/ns.
FREQUENCIES_PER_NS = table_frequencies()
#: Frequencies of bundles whose manifest declares none (built before 2026-12-22):
#: equal steps of 0.01875 rad/ns, period 335 ns.
UNIFORM_FREQUENCIES_PER_NS = np.linspace(0.0, OMEGA_MAX_PER_NS, 65)


@dataclass
class TimeProfile:
    r"""Time bins of the three orders of a point solve (step 6).

    Attributes
    ----------
    edges_ns : (B + 1,) array
        Bin edges in the time of the source, ns.
    components : (D, B, 3) array
        Orders 0, 1 and :math:`\ge 2` per bin, m\ :sup:`-2`.
    sigma_ns : float
        Gaussian time resolution, ns.
    elapsed_s : float
        Time of the readout, s.
    diagnostics : dict
        Per detector, relative to the charge :math:`|G(\omega=0)|`: the
        negative mass ``negative_mass_fraction``, the light inside the window
        ``window_charge_fraction`` and the absolute light before the front
        ``prefront_absolute_mass_fraction``; two notes.

    Example
    -------
    >>> from lighthit.green import PointGreenSolver, SolverSettings
    >>> from lighthit.medium import synthetic_medium
    >>> result = PointGreenSolver(synthetic_medium(), SolverSettings.quick()).solve(
    ...     [0.0, 0.1], [[10.0, 0.0, 0.0], [0.0, 20.0, 0.0]], direction=None)
    >>> profile = result.readout([0.0, 40.0, 80.0, 120.0])
    >>> profile.values_per_m2.shape, profile.rate_per_m2_ns.shape, profile.centers_ns.tolist()
    ((2, 3), (2, 3), [20.0, 60.0, 100.0])
    """
    edges_ns: np.ndarray
    components: np.ndarray
    sigma_ns: float
    elapsed_s: float
    diagnostics: dict

    @property
    def values_per_m2(self) -> np.ndarray:
        """Sum of the orders per bin, ``(D, B)``, m^-2."""
        return self.components.sum(axis=-1)

    @property
    def rate_per_m2_ns(self) -> np.ndarray:
        """Sum of the orders divided by the bin widths, ``(D, B)``, m^-2 ns^-1."""
        return self.values_per_m2 / np.diff(self.edges_ns)

    @property
    def centers_ns(self) -> np.ndarray:
        """Bin centres, ``(B,)``, ns."""
        return (self.edges_ns[:-1] + self.edges_ns[1:]) / 2


def ballistic_bins(edges_ns: np.ndarray, *, front_ns: float, light: float,
                   sigma_ns: float = 0.0) -> np.ndarray:
    r"""A delta of the given light at the time ``front_ns`` in time bins (step 6, order 0).

    Without smearing the delta falls into the half-open bin
    :math:`[t_j, t_{j+1})` that holds it (none if it is outside the window);
    with a Gaussian readout bin :math:`j` gets
    :math:`\Phi((t_{j+1} - t_f)/\sigma) - \Phi((t_j - t_f)/\sigma)`.

    Parameters
    ----------
    edges_ns : (B + 1,) array
        Bin edges, ns.
    front_ns : float
        Time :math:`t_f` of the delta, ns.
    light : float
        Its light, m\ :sup:`-2`.
    sigma_ns : float
        :math:`\sigma`, ns.

    Returns
    -------
    (B,) array

    Example
    -------
    >>> ballistic_bins(np.array([0.0, 1.0, 2.0]), front_ns=1.0, light=3.0)
    array([0., 3.])
    """
    bins = np.zeros(len(edges_ns) - 1)
    if sigma_ns:
        bins[:] = light * (ndtr((edges_ns[1:] - front_ns) / sigma_ns)
                           - ndtr((edges_ns[:-1] - front_ns) / sigma_ns))
        return bins
    index = np.searchsorted(edges_ns, front_ns, side="right") - 1
    if 0 <= index < len(edges_ns) - 1:
        bins[index] = light
    return bins


def time_bins(result: GreenResult, edges_ns: ArrayLike, sigma_ns: float = 0.0) -> TimeProfile:
    r"""Time bins of the three orders of a :class:`lighthit.green.GreenResult` (step 6).

    Order :math:`\ge 2`: :func:`inverse_bins` of its spectrum. Order 1:
    :func:`lighthit.single.single_bins` times :math:`N_\gamma`, in physical
    time with no frequency cut. Order 0 of an isotropic flash:
    :func:`ballistic_bins` of :math:`N_\gamma e^{-\mu_t r}/(4\pi r^2)` at the
    front :math:`t_e + r/v` (a directed photon has none off its ray).

    Parameters
    ----------
    result : lighthit.green.GreenResult
        Spectra with :math:`\omega = 0` among the frequencies.
    edges_ns : (B + 1,) array
        Bin edges in the time of the source, ns.
    sigma_ns : float
        Gaussian time resolution, ns.

    Returns
    -------
    TimeProfile

    Example
    -------
    >>> from lighthit.green import PointGreenSolver, SolverSettings
    >>> from lighthit.medium import synthetic_medium
    >>> result = PointGreenSolver(synthetic_medium(), SolverSettings.quick()).solve(
    ...     np.linspace(0.0, 0.3, 7), [10.0, 0.0, 0.0], direction=None)
    >>> profile = time_bins(result, np.arange(0.0, 400.0, 5.0), 2.0)
    >>> profile.components.shape
    (1, 79, 3)
    """
    start = perf_counter()
    edges = np.asarray(edges_ns, float)

    # order >= 2 from its spectrum
    multiple = inverse_bins(result.omega_per_ns, result.components[:, :, 2], edges,
                            sigma_ns=sigma_ns)
    parts = np.zeros((*multiple.shape, 3))
    parts[:, :, 2] = multiple

    # orders 1 and 0 in physical time
    for d, radius in enumerate(result.radii_m):
        cosine = None if result.cosines is None else float(result.cosines[d])
        if result.photons:
            parts[d, :, 1] = result.photons * single_bins(
                edges - result.emission_time_ns, radius_m=radius, cosine=cosine,
                medium=result.medium, sigma_ns=sigma_ns, backend=result.single_backend)
        if result.direction is None:
            light = unscattered_fluence(radius, result.medium, photons=result.photons)
            parts[d, :, 0] = ballistic_bins(edges, front_ns=result.front_time_ns[d],
                                            light=light, sigma_ns=sigma_ns)

    diagnostics = readout_diagnostics(parts.sum(axis=-1), edges_ns=edges,
                                      charge_per_m2=result.charge_per_m2,
                                      front_time_ns=result.front_time_ns, sigma_ns=sigma_ns)
    return TimeProfile(edges_ns=edges.copy(), components=parts, sigma_ns=float(sigma_ns),
                       elapsed_s=perf_counter() - start, diagnostics=diagnostics)


def readout_diagnostics(bins: np.ndarray, *, edges_ns: np.ndarray, charge_per_m2: np.ndarray,
                        front_time_ns: np.ndarray, sigma_ns: float) -> dict:
    r"""Checks of the bins against the charge and causality (step 6).

    Per detector, divided by :math:`|Q|` (:math:`Q = G(\omega = 0)`, or 1 if
    it is zero): the negative mass :math:`\sum_j \max(-u_j, 0)`, the light in
    the window :math:`\sum_j u_j`, and the absolute light of the bins that end
    before the front, :math:`\sum_{t_{j+1} \le t_f} |u_j|`.

    Parameters
    ----------
    bins : (D, B) array
        Sum of the orders, m\ :sup:`-2`.
    edges_ns : (B + 1,) array
        Bin edges, ns.
    charge_per_m2 : (D,) array
        :math:`Q`, m\ :sup:`-2`.
    front_time_ns : (D,) array
        :math:`t_f`, ns.
    sigma_ns : float
        Gaussian time resolution, ns; selects the note on the light before
        the front.

    Returns
    -------
    dict
        Lists of floats per detector, and two notes.

    Example
    -------
    >>> checks = readout_diagnostics(np.array([[0.0, 1.0, -0.1]]), edges_ns=np.arange(4.0),
    ...                              charge_per_m2=np.array([1.0]), front_time_ns=np.array([1.0]),
    ...                              sigma_ns=0.0)
    >>> checks["negative_mass_fraction"], checks["window_charge_fraction"]
    ([0.1], [0.9])
    """
    denominator = np.where(np.abs(charge_per_m2) > 0, np.abs(charge_per_m2), 1)
    before = edges_ns[1:][None, :] <= front_time_ns[:, None]
    return {
        "negative_mass_fraction": (np.maximum(-bins, 0).sum(axis=1) / denominator).tolist(),
        "window_charge_fraction": (bins.sum(axis=1) / denominator).tolist(),
        "prefront_absolute_mass_fraction": ((np.abs(bins) * before).sum(axis=1)
                                            / denominator).tolist(),
        "prefront_note": ("Gaussian readout produces a physical prefront tail" if sigma_ns else
                          "Exact unsmeared signal is causal; nonzero prefront mass is numerical"),
        "low_orders": "0 and 1 integrated in physical time; only >=2 Fourier-inverted",
    }
