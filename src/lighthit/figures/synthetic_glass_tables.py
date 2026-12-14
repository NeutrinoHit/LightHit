r"""Figures of the steps of :mod:`lighthit.examples.glass_tables` and :mod:`lighthit.receiver_first_adaptive`.

Why
---
The order-1 tables store, for each source-to-OM distance and angular row, a
cumulative first-entry profile :math:`F(u)` of the charge that has reached the
glass by the transformed time :math:`u`. It rises to its asymptotic charge
:math:`F(u \to \infty)`, the last sample of the row. Two figures show the
tables:

- :func:`cumulative_rows`: the first and the last angular row of one
  branch, each divided by its asymptotic charge, show how the profile changes
  across the branch (``docs/figures/synthetic_glass_tables/01``, ``03``,
  ``04``);
- :func:`adaptive_profile`: the coarse time knots of the adaptive atlas
  lie on the reference profile (``docs/figures/synthetic_glass_tables/02``).

The coordinate :math:`u = \operatorname{asinh}((t - t_f)/w)` is the sinh time
grid of :mod:`lighthit.receiver_time`; ``docs/synthetic-demo.md`` shows the
figures.
"""

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike


def asymptotic_charge(row: ArrayLike) -> float:
    """Charge :math:`F(u \\to \\infty)` of a cumulative profile: its last sample.

    A row that carries no light (last sample not positive) gives 1, so
    that it is drawn as zeros instead of being divided by zero.

    Example
    -------
    >>> asymptotic_charge([0.0, 1.0, 4.0]), asymptotic_charge([0.0, 0.0])
    (4.0, 1.0)
    """
    last = np.asarray(row)[-1]
    return float(last) if last > 0 else 1.0


def cumulative_rows(grid: ArrayLike, first: ArrayLike, last: ArrayLike, *,
                    coordinate: str, title: str) -> Figure:
    """Compare cumulative profiles near the two ends of one angular branch.

    Each row is divided by its last sample, the asymptotic charge
    :math:`F(u \\to \\infty)`, so the curve shows the fraction of the row
    charge that has arrived by :math:`u`. A row without light is drawn as
    zeros (see :func:`asymptotic_charge`).

    Parameters
    ----------
    grid : (T,) array
        Stored coordinate at the profile knots.
    first, last : (T,) array
        Samples of the first and last angular rows, normalized by their last
        sample for display.
    coordinate, title : str
        Horizontal axis label and figure title.

    Returns
    -------
    matplotlib.figure.Figure
        Two profiles against the stored coordinate.

    Example
    -------
    >>> len(cumulative_rows([0, 1], [0, 2], [0, 1], coordinate="u", title="Rows").axes)
    1
    """
    figure, axes = plt.subplots(layout="constrained")
    for row, name in ((first, "first angular row"), (last, "last angular row")):
        row = np.asarray(row)
        axes.plot(grid, row / asymptotic_charge(row), label=name)
    axes.set(xlabel=coordinate, ylabel="Fraction of asymptotic row charge", title=title)
    axes.legend()
    return figure


def adaptive_profile(reference_grid: ArrayLike, reference_row: ArrayLike, *,
                     adaptive_grid: ArrayLike, adaptive_row: ArrayLike) -> Figure:
    """Show the adaptive time knots on the reference cumulative profile.

    Both rows are divided by the asymptotic charge of the reference row, so a
    knot at height 1 has the full charge (see :func:`asymptotic_charge`).

    Parameters
    ----------
    reference_grid : (T,) array
        Transformed time :math:`u` at the reference knots.
    reference_row : (T,) array
        Cumulative first-entry profile at those knots; its last sample is
        the asymptotic charge.
    adaptive_grid : (K,) array
        Transformed time :math:`u` at the adaptive knots; the same
        coordinate as ``reference_grid``.
    adaptive_row : (K,) array
        The same cumulative profile at the adaptive knots.

    Returns
    -------
    matplotlib.figure.Figure
        Reference profile and adaptive knots.

    Example
    -------
    The reference reaches 2, so the knot at 2 lies at height 1:

    >>> figure = adaptive_profile([0, 0.5, 1], [0, 1, 2],
    ...                           adaptive_grid=[0, 1], adaptive_row=[0, 2])
    >>> len(figure.axes[0].lines)
    2
    >>> figure.axes[0].lines[1].get_ydata().tolist()
    [0.0, 1.0]
    """
    scale = asymptotic_charge(reference_row)
    figure, axes = plt.subplots(layout="constrained")
    axes.plot(reference_grid, np.asarray(reference_row) / scale, label="reference profile")
    axes.plot(adaptive_grid, np.asarray(adaptive_row) / scale,
              marker=".", linestyle="none", label="adaptive knots")
    axes.set(xlabel="Transformed time u", ylabel="Fraction of asymptotic reference charge",
             title="Adaptive time grid")
    axes.legend()
    return figure
