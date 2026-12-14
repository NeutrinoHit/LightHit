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
"""
from __future__ import annotations

from math import comb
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
    r"""Draw the mass and in-plane dipole components of Q1 arrivals by emission position.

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
    for column, label in enumerate((r"$M_0$", r"$M_x$", r"$M_z$")):
        ax.plot(z, moments[:, column], label=label)
    ax.set(xlabel="Position along track [m]", ylabel="Stationary arrival moment",
           title="First-scattered arrivals")
    ax.legend()
    return figure


def orientation_charge(moments: np.ndarray, *, acceptance: np.ndarray,
                       look_axis: np.ndarray, ax: Axes | None = None) -> Figure:
    r"""Draw the cubic charge and label the all-orientations positivity result.

    The charge is :math:`Q(x, z) = \sum_{k,l=0}^{3} b_{kl} B_k(u_x) B_l(u_z)`
    with :math:`B_k(u) = \binom 3k u^k (1 - u)^{3-k}`, :math:`u = (x + 1)/2`
    and the Bernstein coefficients :math:`b_{kl}` (index :math:`4k + l`) of
    :func:`lighthit.muon._preview_positivity.observer_bernstein_map`. The
    index :math:`k` belongs to the transverse look component :math:`x` and
    :math:`l` to the longitudinal component :math:`z`. The status is
    "certified" when all :math:`b_{kl} \ge 0` proves :math:`Q \ge 0`.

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
    maps = observer_bernstein_map(acceptance)
    coefficients = maps.moments @ moments
    # u = (x + 1)/2 maps the look coordinate to the unit Bernstein interval.
    u = (look_axis + 1.) / 2.
    # basis[a, k] = B_k(u_a); the cubic acceptance gives degree 3 and
    # (degree + 1)^2 = 16 coefficients b_kl in a (4, 4) tensor-product grid.
    degree = 3
    basis = np.stack([comb(degree, k) * u**k * (1. - u)**(degree - k) for k in range(degree + 1)],
                     axis=1)
    charge = basis @ coefficients.reshape(degree + 1, degree + 1) @ basis.T
    outside = look_axis[:, None]**2 + look_axis[None, :]**2 > 1.
    figure, ax = new_axes(ax)
    image = ax.pcolormesh(look_axis, look_axis, np.ma.array(charge.T, mask=outside))
    figure.colorbar(image, ax=ax, label="Charge")
    status = "certified" if positive_on_disk(coefficients) else "positive reference required"
    ax.set(xlabel="Transverse look component", ylabel="Longitudinal look component",
           aspect="equal", title=f"Charge over receiver looks ({status})")
    return figure
