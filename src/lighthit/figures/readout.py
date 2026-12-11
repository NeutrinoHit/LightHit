r"""Figures of the steps of :mod:`lighthit.readout` on a pulse with known bins.

The pulse is :math:`u(t) = e^{-t/\tau}/\tau` for :math:`t > 0`, with the
spectrum :math:`U(\omega) = 1/(1 - i\omega\tau)` and, read out with a
Gaussian of width :math:`\sigma`, the exact cumulative light

.. math::
    F(t) = \Phi\Big(\frac t\sigma\Big) - e^{-t/\tau + \sigma^2/2\tau^2}\,
    \Phi\Big(\frac t\sigma - \frac\sigma\tau\Big)

(:func:`pulse_cumulative`; :math:`F(t) = 1 - e^{-t/\tau}` for
:math:`\sigma = 0`).

==============================  ================================================
step                            figure
==============================  ================================================
3-4. quadrature, resolution     :func:`resolution_weights`: :math:`w_i` and
                                :math:`w_i e^{-\sigma^2\omega_i^2/2}`
1-4. bins of a known pulse      :func:`known_pulse`: :func:`~lighthit.readout.inverse_bins`
                                against the exact bins, with and without
                                :math:`\sigma`
5. period of the grid           :func:`grid_period`: the table grid repeats the
                                pulse; the readout grid does not
==============================  ================================================

Step 6 (the orders of a point solve) is drawn by
:func:`lighthit.figures.green.time_response`.
"""
from __future__ import annotations

import warnings
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import ndtr

from .. import readout
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def pulse_spectrum(omega_per_ns: np.ndarray, tau_ns: float) -> np.ndarray:
    r"""Spectrum :math:`U(\omega) = 1/(1 - i\omega\tau)` of the pulse :math:`e^{-t/\tau}/\tau`.

    Parameters
    ----------
    omega_per_ns : (W,) array
        rad/ns.
    tau_ns : float
        Decay time :math:`\tau`, ns.

    Returns
    -------
    (W, 1) complex array

    Example
    -------
    >>> pulse_spectrum(np.array([0.0]), 10.0)
    array([[1.+0.j]])
    """
    return (1 / (1 - 1j * np.asarray(omega_per_ns) * tau_ns))[:, None]


def pulse_cumulative(time_ns: np.ndarray, tau_ns: float, sigma_ns: float = 0.0) -> np.ndarray:
    r"""Exact cumulative light :math:`F(t)` of the pulse read out with :math:`\sigma` (module docstring).

    Parameters
    ----------
    time_ns : array
        ns.
    tau_ns : float
        :math:`\tau`, ns.
    sigma_ns : float
        :math:`\sigma \ge 0`, ns.

    Returns
    -------
    array

    Example
    -------
    >>> np.round(pulse_cumulative(np.array([-1.0, 10.0]), 10.0), 6)
    array([0.      , 0.632121])
    """
    time_ns = np.asarray(time_ns, float)
    if sigma_ns == 0:
        return np.where(time_ns > 0, 1 - np.exp(-np.clip(time_ns, 0, None) / tau_ns), 0.0)
    return (ndtr(time_ns / sigma_ns) - np.exp(-time_ns / tau_ns + sigma_ns**2 / (2 * tau_ns**2))
            * ndtr(time_ns / sigma_ns - sigma_ns / tau_ns))


def resolution_weights(omega_per_ns: np.ndarray, *,
                       sigma_ns: tuple[float, ...] = (0.0, 1.0, 3.0),
                       ax: "Axes | None" = None) -> "Figure":
    r"""Steps 3-4: trapezoid weights :math:`w_i` times the resolution factor :math:`e^{-\sigma^2\omega^2/2}`.

    Parameters
    ----------
    omega_per_ns : (W,) array
        Grid from 0, rad/ns.
    sigma_ns : sequence of float
        Time resolutions drawn, ns.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(resolution_weights(np.linspace(0.0, 1.2, 65)).axes)
    1
    """
    figure, ax = new_axes(ax)
    weights = readout.frequency_weights(omega_per_ns)
    for sigma in sigma_ns:
        ax.plot(omega_per_ns, weights * np.exp(-0.5 * (omega_per_ns * sigma)**2),
                marker=".", markersize=3, label=rf"$\sigma$ = {sigma:g} ns")
    ax.set_xlabel(r"angular frequency $\omega$, rad/ns")
    ax.set_ylabel(r"$w_i\, e^{-\sigma^2\omega_i^2/2}$, rad/ns")
    ax.set_title("Weights of the inverse transform")
    ax.legend()
    return figure


def known_pulse(omega_per_ns: np.ndarray, edges_ns: np.ndarray, *, tau_ns: float = 10.0,
                sigma_ns: float = 2.0, ax: "Axes | None" = None) -> "Figure":
    r"""Steps 1-4: bins of the pulse from its spectrum against the exact bins.

    Without resolution the cut at :math:`\omega_{max}` leaves signed
    ringing at the sharp start of the pulse; with :math:`\sigma` it is gone.

    Parameters
    ----------
    omega_per_ns : (W,) array
        Grid from 0, rad/ns.
    edges_ns : (B + 1,) array
        Bin edges, ns.
    tau_ns : float
        :math:`\tau`, ns.
    sigma_ns : float
        :math:`\sigma` of the smeared curve, ns.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(known_pulse(np.linspace(0.0, 1.2, 321), np.arange(-20.0, 80.0, 2.0)).axes)
    1
    """
    figure, ax = new_axes(ax)
    centres_ns = (edges_ns[:-1] + edges_ns[1:]) / 2
    width_ns = np.diff(edges_ns)
    spectrum = pulse_spectrum(omega_per_ns, tau_ns)
    for sigma, colour in ((0.0, "C0"), (sigma_ns, "C1")):
        bins = readout.inverse_bins(omega_per_ns, spectrum, edges_ns, sigma_ns=sigma)[0]
        exact = np.diff(pulse_cumulative(edges_ns, tau_ns, sigma))
        ax.step(centres_ns, bins / width_ns, where="mid", color=colour,
                label=rf"from the spectrum, $\sigma$ = {sigma:g} ns")
        ax.plot(centres_ns, exact / width_ns, "o", markersize=3, color=colour,
                label=rf"exact, $\sigma$ = {sigma:g} ns")
    ax.axhline(0.0, color="0.5", linewidth=0.5)
    ax.set_xlabel("time, ns")
    ax.set_ylabel("light per ns, 1/ns")
    ax.set_title(rf"Pulse $e^{{-t/\tau}}/\tau$, $\tau$ = {tau_ns:g} ns, "
                 rf"$\omega_{{max}}$ = {omega_per_ns[-1]:g} rad/ns")
    ax.legend(fontsize="small")
    return figure


def grid_period(omega_per_ns: np.ndarray, readout_omega_per_ns: np.ndarray,
                edges_ns: np.ndarray, *, tau_ns: float = 40.0,
                ax: "Axes | None" = None) -> "Figure":
    r"""Step 5: a coarse grid repeats the pulse every :math:`2\pi/\delta\omega`; the readout grid does not.

    Parameters
    ----------
    omega_per_ns : (W,) array
        Table grid from 0, rad/ns.
    readout_omega_per_ns : (W',) array
        Finer grid with the same cut, rad/ns.
    edges_ns : (B + 1,) array
        Bin edges, a window longer than the period of the table grid, ns.
    tau_ns : float
        :math:`\tau`, ns.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> figure = grid_period(np.linspace(0.0, 1.2, 65), np.linspace(0.0, 1.2, 321),
    ...                      np.arange(-60.0, 745.0, 5.0))
    >>> len(figure.axes)
    1
    """
    figure, ax = new_axes(ax)
    centres_ns = (edges_ns[:-1] + edges_ns[1:]) / 2
    width_ns = np.diff(edges_ns)
    spectrum = pulse_spectrum(omega_per_ns, tau_ns)
    period_ns = 2 * np.pi / np.max(np.diff(omega_per_ns))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        table = readout.readout_bins(omega_per_ns, spectrum, edges_ns)[0]
    spline = readout.readout_bins(omega_per_ns, spectrum, edges_ns,
                                  readout_omega_per_ns=readout_omega_per_ns)[0]
    exact = np.diff(pulse_cumulative(edges_ns, tau_ns))
    ax.step(centres_ns, table / width_ns, where="mid",
            label=f"table grid, {len(omega_per_ns)} frequencies, period {period_ns:.0f} ns")
    ax.step(centres_ns, spline / width_ns, where="mid",
            label=f"spline onto {len(readout_omega_per_ns)} frequencies")
    ax.plot(centres_ns, exact / width_ns, color="0.3", linewidth=0.8, label="exact")
    ax.set_xlabel("time, ns")
    ax.set_ylabel("light per ns, 1/ns")
    ax.set_title("Period of the frequency grid")
    ax.legend(fontsize="small")
    return figure
