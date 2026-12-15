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


def test_charge_on_looks_reproduces_linear_function():
    # b_kl of Q = x: coefficients -1, -1/3, 1/3, 1 along k, constant along l.
    coefficients = np.repeat(np.array([-1., -1/3, 1/3, 1.]), 4)
    axis = np.linspace(-1., 1., 5)
    charge = table_builders.charge_on_looks(coefficients, axis)
    np.testing.assert_allclose(charge, np.repeat(axis[:, None], 5, axis=1), atol=1e-14)


def test_bernstein_basis_sums_to_one():
    basis = table_builders.bernstein_basis(np.linspace(0., 1., 7), degree=3)
    np.testing.assert_allclose(basis.sum(axis=1), 1.)
