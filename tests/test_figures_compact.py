"""The codec and glass table plots accept small synthetic inputs."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from lighthit.figures import compact, synthetic_glass_tables


def test_encoding_error_uses_the_row_scale():
    full = np.array([[0., 1., 2.], [0., 2., 4.]])
    restored = full + np.array([[0., 0.25, 0.], [0., 0.5, 0.]])
    figure = compact.encoding_error(full, restored, tolerance=0.125)
    np.testing.assert_allclose(figure.axes[0].collections[0].get_offsets()[[1, 4]],
                               [[0.5, 0.125], [0.5, 0.125]])
    plt.close(figure)


def test_glass_profiles_are_normalized():
    figure = synthetic_glass_tables.cumulative_rows(
        [0., 1.], [0., 2.], [0., 4.], coordinate="Path", title="CDF")
    for profile in figure.axes[0].lines:
        np.testing.assert_array_equal(profile.get_ydata(), [0., 1.])
    plt.close(figure)


def test_adaptive_profile_uses_reference_charge_for_both_grids():
    figure = synthetic_glass_tables.adaptive_profile(
        [0., 0.5, 1.], [0., 2., 4.], adaptive_grid=[0., 1.], adaptive_row=[0., 3.])
    reference, adaptive = figure.axes[0].lines
    np.testing.assert_array_equal(reference.get_ydata(), [0., 0.5, 1.])
    np.testing.assert_array_equal(adaptive.get_ydata(), [0., 0.75])
    plt.close(figure)


def test_zero_row_is_drawn_with_scale_one():
    figure = compact.encoding_error([[0., 0.]], [[0., 0.5]], tolerance=1.)
    np.testing.assert_allclose(figure.axes[0].collections[0].get_offsets(), [[0., 0.], [0., 0.5]])
    plt.close(figure)


def test_row_without_light_is_drawn_as_zeros():
    figure = synthetic_glass_tables.cumulative_rows(
        [0., 1.], [0., 0.], [0., 4.], coordinate="Path", title="CDF")
    empty, lit = figure.axes[0].lines
    np.testing.assert_array_equal(empty.get_ydata(), [0., 0.])
    np.testing.assert_array_equal(lit.get_ydata(), [0., 1.])
    assert synthetic_glass_tables.asymptotic_charge([0., 0.]) == 1.0
    plt.close(figure)
