"""Draw receiver builder intermediate quantities with synthetic inputs."""
import numpy as np
import pytest

pytest.importorskip("matplotlib")

from matplotlib.backends.backend_agg import FigureCanvasAgg

from lighthit.figures import table_builders


def test_frequency_blocks():
    figure = table_builders.frequency_blocks(np.arange(5.), block_size=2)
    FigureCanvasAgg(figure).draw()
    assert [len(block.get_offsets()) for block in figure.axes[0].collections] == [2, 2, 1]


def test_moment_columns():
    z = np.arange(3.)
    moments = np.arange(30.).reshape(3, 10)
    figure = table_builders.stationary_moments(z, moments)
    FigureCanvasAgg(figure).draw()
    for column, line in enumerate(figure.axes[0].lines):
        np.testing.assert_array_equal(line.get_ydata(), moments[:, column])


def test_orientation_charge():
    arrival = np.zeros(10)
    arrival[[0, 2, 5, 9]] = 1.
    axis = np.linspace(-1., 1., 9)
    figure = table_builders.orientation_charge(
        arrival, acceptance=np.array([1., .5]), look_axis=axis,
    )
    FigureCanvasAgg(figure).draw()
    assert "(certified)" in figure.axes[0].get_title()
    mesh = figure.axes[0].collections[0].get_array().reshape(len(axis), len(axis))
    np.testing.assert_allclose(mesh[:, len(axis)//2], 1. + axis/2.)


def test_orientation_charge_transverse_dipole_follows_the_x_component():
    arrival = np.zeros(10)
    arrival[[0, 1, 3, 6]] = 1.
    axis = np.linspace(-1., 1., 9)
    figure = table_builders.orientation_charge(
        arrival, acceptance=np.array([1., .5]), look_axis=axis,
    )
    FigureCanvasAgg(figure).draw()
    mesh = figure.axes[0].collections[0].get_array().reshape(len(axis), len(axis))
    np.testing.assert_allclose(mesh[len(axis)//2, :], 1. + axis/2.)
