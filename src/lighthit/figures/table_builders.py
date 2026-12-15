r"""Draw intermediate results of receiver table preparation on synthetic inputs.

Why
---
Preparing the receiver tables has three intermediate results, each with a
figure:

- the frequency blocks of the directional solve of
  :mod:`lighthit.directional`: the frequency grid precedes the solves, one
  block at a time (:func:`frequency_blocks`);
- the arrival moments of order 1 (light scattered exactly once) along a muon
  track, from :mod:`lighthit.muon._surface_preview`: they precede the folding
  with the acceptance (:func:`stationary_moments`);
- the charge of an optical module for all look directions, certified not
  negative over the unit disk of looks with the Bernstein coefficients of
  :mod:`lighthit.muon._preview_positivity`, before a stationary preview cell
  can be used (:func:`orientation_charge`).

The charge is a cubic polynomial of the look components :math:`(x, z)`
in the track frame. With :math:`u = (x + 1)/2`, :math:`v = (z + 1)/2` and
:math:`B_k(u) = \binom 3k u^k (1 - u)^{3-k}` it is

.. math::
    Q(x, z) = \sum_{k,l=0}^{3} b_{kl}\,B_k(u)\,B_l(v),

where :math:`b_{kl}` are the Bernstein coefficients, index :math:`4k + l`,
of :func:`lighthit.muon._preview_positivity.observer_bernstein_map`.

Notation
--------
==========================  ===================  ============================================
symbol                      code                 meaning
==========================  ===================  ============================================
:math:`\omega`              ``omega``            angular frequency, ns\ :sup:`-1`
:math:`Q`                   ``charge``           charge of the optical module, in the unit
                                                 of the arrival moments times the acceptance
:math:`x,\ z`               ``look_axis``        transverse and longitudinal components of
                                                 the look direction, dimensionless
:math:`u,\ v`               ``u``                :math:`(x + 1)/2`, :math:`(z + 1)/2`; one
                                                 array serves both axes (shared grid)
:math:`B_k(u)`              ``basis[:, k]``      Bernstein basis of degree ``degree``
:math:`b_{kl}`              ``coefficients``     Bernstein coefficients, index :math:`4k + l`
:math:`\langle u_x\rangle`  ``moments``          arrival moments; here :math:`u_x, u_z`
                                                 are components of the arrival direction
==========================  ===================  ============================================
"""
from __future__ import annotations

from math import comb, isqrt
from typing import TYPE_CHECKING

import numpy as np

from ..muon._preview_positivity import observer_bernstein_map, positive_on_disk
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def frequency_blocks(omega: np.ndarray, *, block_size: int, ax: Axes | None = None) -> Figure:
    r"""Draw the contiguous frequency slices solved for one wavelength.

    Parameters
    ----------
    omega : array
        Angular frequencies in inverse nanoseconds.
    block_size : int
        Maximum number of frequencies solved in one block.
    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.figure.Figure
        One row of points per frequency block.

    Examples
    --------
    >>> figure = frequency_blocks(np.arange(5.), block_size=2)
    >>> len(figure.axes[0].collections)
    3
    """
    figure, ax = new_axes(ax)
    starts = range(0, len(omega), block_size)
    for block, first in enumerate(starts):
        frequencies = omega[first:first + block_size]
        ax.scatter(frequencies, np.full(len(frequencies), block))
    ax.set(xlabel=r"Angular frequency $\omega$ [ns$^{-1}$]", ylabel="Block index",
           yticks=np.arange(len(starts)), title="Directional solve by frequency block")
    return figure


def stationary_moments(z: np.ndarray, moments: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Draw the mass and in-plane dipole components of order-1 arrivals by emission position.

    Order 1 means light scattered exactly once. The moments are stationary,
    that is time-integrated (:math:`\omega = 0`), and have the unit of the
    arrival moments of the surface preview; the figure does not rescale them.

    Parameters
    ----------
    z : array
        Emission positions along the track, in metres.
    moments : (N, 10) array
        One row per position, the ten columns of the arrival moments
        :math:`\langle 1\rangle, \langle u_x\rangle, \langle u_z\rangle,
        \langle u_x^2\rangle, \langle u_x u_z\rangle, \langle u_z^2\rangle,
        \langle u_x^3\rangle, \langle u_x^2 u_z\rangle, \langle u_x u_z^2\rangle,
        \langle u_z^3\rangle`: mass, dipole (transverse, longitudinal), three
        second moments and four third moments, 1 + 2 + 3 + 4 = 10. They fix a
        charge cubic in the look direction. The figure draws the first three
        columns.
    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.figure.Figure
        The first three moment components in the track frame.

    Examples
    --------
    >>> figure = stationary_moments(np.arange(2.), np.ones((2, 10)))
    >>> len(figure.axes[0].lines)
    3
    """
    figure, ax = new_axes(ax)
    for column, label in enumerate((r"$\langle 1\rangle$", r"$\langle u_x\rangle$",
                                    r"$\langle u_z\rangle$")):
        ax.plot(z, moments[:, column], label=label)
    ax.set(xlabel="Position along track [m]", ylabel="Stationary arrival moment (time-integrated)",
           title="First-scattered arrivals")
    ax.legend()
    return figure


def bernstein_basis(u: np.ndarray, *, degree: int) -> np.ndarray:
    r"""Bernstein polynomials :math:`B_k(u) = \binom nk u^k (1 - u)^{n-k}`, :math:`n` = ``degree``.

    Parameters
    ----------
    u : (K,) array
        Points of the unit interval.
    degree : int
        Degree :math:`n`.

    Returns
    -------
    (K, n + 1) array
        ``basis[a, k]`` = :math:`B_k(u_a)`; the rows sum to 1.

    Examples
    --------
    At :math:`u = 1/2` the cubic basis is :math:`(1, 3, 3, 1)/8`:

    >>> bernstein_basis(np.array([0.5]), degree=3)
    array([[0.125, 0.375, 0.375, 0.125]])
    """
    return np.stack([comb(degree, k) * u**k * (1. - u)**(degree - k) for k in range(degree + 1)],
                    axis=1)


def charge_on_looks(coefficients: np.ndarray, look_axis: np.ndarray) -> np.ndarray:
    r"""Charge :math:`Q(x, z) = \sum_{kl} b_{kl} B_k(u) B_l(v)` on the grid of looks.

    The moments up to third order make :math:`Q` a cubic in :math:`(x, z)`:
    :math:`(3 + 1)^2 = 16` tensor-product coefficients. The degree is read
    from their number, :math:`n = \sqrt{\text{size}} - 1`.

    Parameters
    ----------
    coefficients : (16,) array
        Bernstein coefficients :math:`b_{kl}`, index :math:`4k + l`.
    look_axis : (K,) array
        Look components :math:`x` and :math:`z` in :math:`[-1, 1]`; the same
        grid on both axes.

    Returns
    -------
    (K, K) array
        ``charge[a, c]`` = :math:`Q(x_a, z_c)`.

    Examples
    --------
    All :math:`b_{kl} = 1` is the constant charge 1 (the basis sums to 1):

    >>> charge_on_looks(np.ones(16), np.linspace(-1., 1., 3)).tolist()
    [[1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]
    """
    degree = isqrt(coefficients.size) - 1
    u = (look_axis + 1.) / 2.
    basis = bernstein_basis(u, degree=degree)
    return basis @ coefficients.reshape(degree + 1, degree + 1) @ basis.T


def orientation_charge(moments: np.ndarray, *, acceptance: np.ndarray,
                       look_axis: np.ndarray, ax: Axes | None = None) -> Figure:
    r"""Draw the cubic charge and label the all-orientations positivity result.

    The charge is :math:`Q(x, z) = \sum_{k,l=0}^{3} b_{kl} B_k(u) B_l(v)`
    with :math:`B_k(u) = \binom 3k u^k (1 - u)^{3-k}`, :math:`u = (x + 1)/2`,
    :math:`v = (z + 1)/2` and the Bernstein coefficients :math:`b_{kl}` (index :math:`4k + l`) of
    :func:`lighthit.muon._preview_positivity.observer_bernstein_map`. The
    index :math:`k` belongs to the transverse look component :math:`x` and
    :math:`l` to the longitudinal component :math:`z`. The status is
    "certified" when all :math:`b_{kl} \ge 0` proves :math:`Q \ge 0`
    (the Bernstein test of :func:`positive_on_disk` also subdivides, but a
    negative coefficient alone does not refute positivity). Otherwise the
    status is "not certified": the test found a negative value or could not
    decide, and the preview cell is replaced by the positive Monte Carlo
    reference of :mod:`lighthit.muon._surface_preview_mc`.

    Parameters
    ----------
    moments : (10,) array
        Arrival moments at one emission cell, in the column order of
        :func:`stationary_moments`.
    acceptance : array
        Angular acceptance coefficients in ascending powers of the arrival
        direction's cosine to the receiver look.
    look_axis : (K,) array
        Transverse and longitudinal components of the unit look direction in
        the track frame, dimensionless, in :math:`[-1, 1]`; the same grid is
        used on both axes. Points with :math:`x^2 + z^2 > 1` are not
        directions and are masked.
    ax : matplotlib.axes.Axes, optional
        Existing axes.

    Returns
    -------
    matplotlib.figure.Figure
        Charge on the physical look disk and the Bernstein certificate status.

    Examples
    --------
    >>> moments = np.zeros(10)
    >>> moments[0] = 1.
    >>> figure = orientation_charge(moments, acceptance=np.ones(1), look_axis=np.linspace(-1, 1, 5))
    >>> figure.axes[0].get_title()
    'Charge over receiver looks (certified)'
    """
    coefficients = observer_bernstein_map(acceptance).moments @ moments
    charge = charge_on_looks(coefficients, look_axis)
    outside = look_axis[:, None]**2 + look_axis[None, :]**2 > 1.
    figure, ax = new_axes(ax)
    image = ax.pcolormesh(look_axis, look_axis, np.ma.array(charge.T, mask=outside))
    figure.colorbar(image, ax=ax, label="Charge")
    status = "certified" if positive_on_disk(coefficients) else "not certified"
    ax.set(xlabel="Transverse look component", ylabel="Longitudinal look component",
           aspect="equal", title=f"Charge over receiver looks ({status})")
    return figure
