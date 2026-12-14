r"""Figure of :mod:`lighthit.compact`: the error of a reduced table codec.

A codec of :func:`lighthit.compact.encode` is accepted when, on every row
:math:`r` of the table,

.. math::
    |y_{rt}| \le \tau, \qquad
    y_{rt} = \frac{\hat x_{rt} - x_{rt}}{s_r}, \qquad
    s_r = \max_t |x_{rt}| ,

where :math:`x` is the original table, :math:`\hat x` the decoded one and
:math:`\tau` the tolerance. A row that is zero everywhere has no scale and is
drawn with :math:`s_r = 1`, as the codec treats it. The figure shows
:math:`y_{rt}` against :math:`x_{rt}/s_r` for every sample; the rows are
cumulative time profiles (CDFs) or other coded tables. Its input is the pair
of arrays that :func:`lighthit.compact.encode` and
:func:`lighthit.compact.decode_rows` give for one array.
"""

from matplotlib.figure import Figure
import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import ArrayLike


def encoding_error(original: ArrayLike, restored: ArrayLike, *, tolerance: float) -> Figure:
    r"""Plot the scaled error :math:`y = (\hat x - x)/s` against :math:`x/s`.

    Parameters
    ----------
    original, restored : (R, T) array
        Rows of the original table :math:`x` and of the decoded table
        :math:`\hat x`, with time along the last axis.
    tolerance : float
        Maximum permitted absolute scaled error :math:`\tau`, dimensionless.

    Returns
    -------
    matplotlib.figure.Figure
        Scatter of :math:`y` against :math:`x/s`, and the limits
        :math:`\pm\tau`.

    Example
    -------
    A row :math:`[0, 2, 4]` decoded as :math:`[0, 2, 4.4]` has scale
    :math:`s = 4`, so the scaled errors are :math:`[0, 0, 0.1]`:

    >>> figure = encoding_error([[0., 2., 4.]], [[0., 2., 4.4]], tolerance=0.2)
    >>> points = figure.axes[0].collections[0].get_offsets()
    >>> points[:, 0].tolist(), points[:, 1].round(3).tolist()
    ([0.0, 0.5, 1.0], [0.0, 0.0, 0.1])
    """
    original = np.asarray(original)
    restored = np.asarray(restored)
    scale = np.max(np.abs(original), axis=1, keepdims=True)
    scale = np.where(scale > 0, scale, 1.)
    scaled_value = original / scale
    scaled_error = (restored - original) / scale

    figure, axes = plt.subplots(layout="constrained")
    axes.scatter(scaled_value.ravel(), scaled_error.ravel(), s=6, alpha=0.35)
    axes.axhline(tolerance, color="tab:red", linestyle=":", label="requested bound")
    axes.axhline(-tolerance, color="tab:red", linestyle=":")
    axes.set(xlabel="Original value / row scale", ylabel="(Decoded − original) / row scale",
             title="Reduced table reconstruction")
    axes.legend()
    return figure
