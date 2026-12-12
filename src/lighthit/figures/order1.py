r"""Figures of order 1 through pencil groups.

One function per step of the order-1 route (:mod:`lighthit._prompt_numba`,
:mod:`lighthit._receiver_first_groups`, :mod:`lighthit._receiver_first_lookup`;
the method in full: ``docs/order1.md``):

==========================  ==================================================
step                        figure
==========================  ==================================================
pencils                     :func:`pencils_of_elements`: the pencils of the
                            elements, coloured by light
order-1 integral            :func:`scattering_points`: where along one
                            pencil the light that reaches the OM scatters
                            (:func:`order1_density`), and when it arrives
groups                      :func:`pencil_groups`: the groups of one OM in
                            the plane (:math:`r`, :math:`\theta`)
time bins                   :func:`time_profile`: the order-1 time profile of
                            the groups and of the single pencils
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._prompt_numba import Pencils
from .._receiver_first_groups import PencilGroups
from ..medium import Medium
from ..single import hg_phase
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def pencils_of_elements(pencils: Pencils, *, ax: Axes | None = None) -> Figure:
    r"""Pencils: the mean emission points in the plane (:math:`x`, :math:`z`), coloured by the light :math:`w_0`.

    Parameters
    ----------
    pencils : lighthit._prompt_numba.Pencils
        The pencils.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> one = Pencils(position=np.zeros((2, 3)), direction=np.tile([0.0, 0.0, 1.0], (2, 1)), w0=np.ones(2),
    ...     w2=np.zeros(2), time=np.zeros(2), major=np.tile([1.0, 0.0, 0.0], (2, 1)), var_major=np.zeros(2),
    ...     var_minor=np.zeros(2), pos_cov=np.zeros((2, 6)))
    >>> len(pencils_of_elements(one).axes)
    2
    """
    figure, ax = new_axes(ax)
    points = ax.scatter(pencils.position[:, 0], pencils.position[:, 2], c=pencils.w0, s=3, cmap="viridis",
                        norm="log")
    figure.colorbar(points, ax=ax, label=r"light $w_0$ of a pencil")
    ax.set_xlabel(r"$x$, m")
    ax.set_ylabel(r"$z$, m")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"{len(pencils.w0)} pencils of the elements")
    return figure


def order1_density(along_m: np.ndarray, r_m: float, theta: float, medium: Medium, *,
                   radius_m: float) -> np.ndarray:
    r"""Light per metre of a unit pencil that scatters once at :math:`s` and enters a small glass.

    .. math::
        \frac{dN}{ds} = \mu_s\, e^{-\mu_t (s + \rho)}\, p(\cos\chi)\,
        \frac{\pi R^2}{\rho^2}, \qquad
        \rho = \sqrt{r^2 + s^2 - 2rs\cos\theta}, \quad
        \cos\chi = \frac{r\cos\theta - s}{\rho},

    for a glass small against :math:`\rho` (it then takes :math:`\pi R^2`
    times the fluence). ``tests/test_figures_order1.py`` checks its integral
    against :func:`lighthit.single.single_scattering_rate`.

    Parameters
    ----------
    along_m : array
        Scattering points :math:`s` along the pencil, m.
    r_m, theta : float
        Distance :math:`r` (m) of the OM centre and angle :math:`\theta` (rad)
        of the pencil to its direction.
    medium : lighthit.medium.Medium
        Water.
    radius_m : float
        Glass radius :math:`R`, m.

    Returns
    -------
    array of the shape of ``along_m``
        :math:`dN/ds`, photons per m.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> density = order1_density(np.array([1.0]), 2.0, 0.0, synthetic_medium(), radius_m=0.1)
    >>> float(density[0]) > 0
    True
    """
    along_m = np.asarray(along_m, dtype=float)
    rho_m = np.sqrt(r_m * r_m + along_m * along_m - 2.0 * r_m * along_m * np.cos(theta))
    cos_chi = (r_m * np.cos(theta) - along_m) / rho_m
    return (medium.scattering_per_m * np.exp(-medium.extinction_per_m * (along_m + rho_m))
            * hg_phase(cos_chi, medium.g) * np.pi * radius_m ** 2 / rho_m ** 2)


def scattering_points(r_m: float, theta: float, medium: Medium, *, radius_m: float,
                      ax: Axes | None = None) -> Figure:
    r"""Order-1 integral: the light that reaches the glass per metre of the pencil, and its arrival time.

    A unit pencil leaves the origin at the angle :math:`\theta` to the
    direction of an OM at the distance :math:`r`; scattered at :math:`s`, at
    the distance :math:`\rho` from the OM, its light :math:`dN/ds`
    (:func:`order1_density`) arrives at :math:`t = (s + \rho)/v`.

    Parameters
    ----------
    r_m : float
        Distance :math:`r` of the OM centre, m.
    theta : float
        Angle :math:`\theta` of the pencil to the OM direction, rad.
    medium : lighthit.medium.Medium
        Water.
    radius_m : float
        Glass radius :math:`R`, m.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> len(scattering_points(3.0, 0.5, synthetic_medium(), radius_m=0.216).axes)
    2
    """
    figure, ax = new_axes(ax)
    # points up to 4 r: beyond, e^{-mu_t s} and 1/rho^2 leave little light
    along_m = np.linspace(0.0, 4.0 * r_m, 2000)[1:]
    rho_m = np.sqrt(r_m * r_m + along_m * along_m - 2.0 * r_m * along_m * np.cos(theta))
    density = order1_density(along_m, r_m, theta, medium, radius_m=radius_m)
    ax.plot(along_m, density, color="tab:blue")
    ax.set_yscale("log")
    ax.set_xlabel(r"scattering point $s$ along the pencil, m")
    ax.set_ylabel(r"$dN/ds$, photons per m", color="tab:blue")
    time = ax.twinx()
    time.plot(along_m, (along_m + rho_m) / medium.speed_m_per_ns, color="tab:orange")
    time.set_ylabel(r"arrival $t = (s + \rho)/v$, ns", color="tab:orange")
    ax.set_title(rf"Scattering points of one pencil, $r$ = {r_m:g} m, $\theta$ = {theta:g}")
    return figure


def pencil_groups(groups: PencilGroups, *, ax: Axes | None = None) -> Figure:
    r"""Groups: the groups of one OM in the plane (:math:`r`, :math:`\theta`).

    The area of a point is proportional to the light :math:`|v_1 w|` of the
    group (moment 1 of field 0), the colour is its clock :math:`\tau`.

    Parameters
    ----------
    groups : lighthit._receiver_first_groups.PencilGroups
        The groups.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> one = PencilGroups(radii=np.array([3.0]), angles=np.array([0.5]), clocks=np.zeros(1),
    ...     spreads=np.zeros(1), moments=np.ones((1, 2, 10)), shape_samples=0, inside=0, outside=0)
    >>> len(pencil_groups(one).axes)
    2
    """
    figure, ax = new_axes(ax)
    light = np.abs(groups.moments[:, 0, 0])
    size = 2.0 + 60.0 * light / max(light.max(initial=0.0), 1e-300)
    points = ax.scatter(groups.radii, groups.angles, s=size, c=groups.clocks, cmap="plasma", alpha=0.7)
    figure.colorbar(points, ax=ax, label=r"clock $\tau$ of a group, ns")
    ax.set_xlabel(r"distance $r$ to the OM, m")
    ax.set_ylabel(r"angle $\theta$ to the OM direction, rad")
    ax.set_title(f"{len(groups.radii)} pencil groups seen from one OM")
    return figure


def time_profile(edges_ns: np.ndarray, bins: np.ndarray, reference: np.ndarray | None = None, *,
                 ax: Axes | None = None) -> Figure:
    """Time bins: the order-1 light per ns of the groups, and of the single pencils if given.

    Parameters
    ----------
    edges_ns : (E,) array
        Bin edges, ns.
    bins : (E - 1,) array
        Order-1 light of the groups in the bins.
    reference : (E - 1,) array, optional
        The same of the single pencils.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(time_profile(np.array([0.0, 1.0, 2.0]), np.array([1.0, 0.5])).axes)
    1
    """
    figure, ax = new_axes(ax)
    width = np.diff(edges_ns)
    ax.stairs(bins / width, edges_ns, color="tab:blue", label="pencil groups")
    if reference is not None:
        ax.stairs(reference / width, edges_ns, color="black", linestyle=":", label="single pencils")
        ax.legend(loc="upper right")
    ax.set_yscale("log")
    ax.set_xlabel("time, ns")
    ax.set_ylabel("order-1 light per ns")
    ax.set_title("Order-1 time profile at one OM")
    return figure
