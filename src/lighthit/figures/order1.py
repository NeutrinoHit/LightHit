r"""Figures of order 1 through pencil groups.

One function per step of the order-1 route (:mod:`lighthit._prompt_numba`,
:mod:`lighthit._receiver_first_groups`, :mod:`lighthit._receiver_first_lookup`;
the method in full: ``docs/order1.md``):

Why
---
The order-1 light of a pencil reaches an OM after one scattering. The route
groups pencils that the OM sees alike and sums the time response of the
groups. The figures show the pencils, the integral over the scattering point
that each pencil stands for, the groups of one OM, and the time profile of the
groups against that of the single pencils.

Notation
--------
===========================  =====================  =====  =================================================
symbol                       code                   unit   meaning
===========================  =====================  =====  =================================================
:math:`r`                    ``r_m``, ``radii``     m      distance of the pencil start to the OM centre
:math:`\theta`               ``theta``, ``angles``  rad    angle of the pencil to the OM direction
:math:`s`                    ``along_m``            m      scattering point along the pencil
:math:`\rho`                 ``rho_m``              m      distance of the scattering point to the OM centre
:math:`\chi`                 ``cos_chi``            --     scattering angle (cosine)
:math:`w_0`                  ``w0``                 --     light of a pencil, photons
:math:`t_e`                  ``clocks``             ns     emission clock of a group
:math:`v`                    ``speed_m_per_ns``     m/ns   speed of light in the water
:math:`R`                    ``radius_m``           m      glass radius of the OM
===========================  =====================  =====  =================================================

Method
------
==========================  ==================================================
step                        figure
==========================  ==================================================
1. pencils                     :func:`pencils_of_elements`: the pencils of the
                            elements, coloured by light
2. order-1 integral        :func:`scattering_points`: where along one
                            pencil the light that reaches the OM scatters
                            (:func:`order1_density`), and when it arrives
3. groups                  :func:`pencil_groups`: the groups of one OM in
                            the plane (:math:`r`, :math:`\theta`)
4. time bins               :func:`time_profile`: the order-1 time profile of
                            the groups and of the single pencils
==========================  ==================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from .._receiver_first_groups import PencilGroups
from ..medium import Medium
from ..phase_functions import hg_phase
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


#: Reach of the plot of :func:`scattering_points` in units of :math:`r`. A display range
#: only: beyond :math:`s = 4r` the factors :math:`e^{-\mu_t(s+\rho)}` and :math:`1/\rho^2`
#: leave little light, and no result depends on it.
PLOT_REACH_IN_R = 4.0

#: Points of the plot of :func:`scattering_points`; the first, :math:`s = 0`, is dropped
#: because the density is drawn on a logarithmic axis.
PLOT_POINTS = 2000

#: Area, in points squared, of the smallest and of the range up to the largest marker of :func:`pencil_groups`.
SMALLEST_MARKER_PT2 = 2.0
MARKER_RANGE_PT2 = 60.0


def pencils_of_elements(position: np.ndarray, w0: np.ndarray, *, ax: Axes | None = None) -> Figure:
    r"""Pencils: the mean emission points in the plane (:math:`x`, :math:`z`), coloured by the light :math:`w_0`.

    Parameters
    ----------
    position : (P, 3) array
        Mean emission points of the pencils, m (``"position"`` of
        :func:`lighthit.prompt_pencils.compress`).
    w0 : (P,) array
        Light :math:`w_0` of the pencils, photons.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> len(pencils_of_elements(position=np.zeros((2, 3)), w0=np.ones(2)).axes)
    2
    """
    figure, ax = new_axes(ax)
    points = ax.scatter(position[:, 0], position[:, 2], c=w0, s=3, cmap="viridis", norm="log")
    figure.colorbar(points, ax=ax, label=r"light $w_0$ of a pencil")
    ax.set_xlabel(r"$x$, m")
    ax.set_ylabel(r"$z$, m")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"{len(w0)} pencils of the elements")
    return figure


def distance_to_om_m(along_m: np.ndarray, r_m: float, theta: float) -> np.ndarray:
    r"""Distance :math:`\rho` from the scattering point :math:`s` of a pencil to the OM centre.

    Law of cosines in the triangle pencil start, scattering point, OM centre:

    .. math::
        \rho = \sqrt{r^2 + s^2 - 2 r s \cos\theta}.

    Parameters
    ----------
    along_m : array
        Scattering points :math:`s` along the pencil, m.
    r_m : float
        Distance :math:`r` of the OM centre, m.
    theta : float
        Angle :math:`\theta` of the pencil to the OM direction, rad.

    Returns
    -------
    array of the shape of ``along_m``
        :math:`\rho`, m.

    Example
    -------
    The scattering point at the OM direction, :math:`\theta = 0`, at
    :math:`s = 1` m of :math:`r = 3` m is 2 m from the OM; at a right angle
    it is :math:`\sqrt{3^2 + 4^2} = 5` m for :math:`s = 4` m:

    >>> [float(x) for x in distance_to_om_m(np.array([1.0]), 3.0, 0.0)]
    [2.0]
    >>> [round(float(x), 12) for x in distance_to_om_m(np.array([4.0]), 3.0, np.pi / 2)]
    [5.0]
    """
    return np.sqrt(r_m * r_m + along_m * along_m - 2.0 * r_m * along_m * np.cos(theta))


def order1_density(along_m: np.ndarray, r_m: float, theta: float, medium: Medium, *,
                   radius_m: float) -> np.ndarray:
    r"""Light per metre of a unit pencil that scatters once at :math:`s` and enters a small glass.

    :math:`p` is the Henyey-Greenstein phase function per steradian,
    :math:`\int_{4\pi} p\,d\Omega = 1` (:func:`lighthit.phase_functions.hg_phase`), and
    :math:`\chi` is the scattering angle at :math:`s`; the glass subtends the
    solid angle :math:`\pi R^2/\rho^2`.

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
    For :math:`\theta = 0`, :math:`r = 2` m and :math:`s = 1` m the OM is straight
    ahead: :math:`\rho = 1` m and :math:`\cos\chi = 1`, so
    :math:`dN/ds = \mu_s e^{-2\mu_t}\,p(1)\,\pi R^2`:

    >>> from lighthit.medium import synthetic_medium
    >>> water = synthetic_medium()
    >>> density = order1_density(np.array([1.0]), 2.0, 0.0, water, radius_m=0.1)
    >>> expected = (water.scattering_per_m * np.exp(-2 * water.extinction_per_m)
    ...             * hg_phase(1.0, water.g) * np.pi * 0.1 ** 2)
    >>> bool(np.isclose(density[0], expected, rtol=1e-12))
    True
    """
    along_m = np.asarray(along_m, dtype=float)
    rho_m = distance_to_om_m(along_m, r_m, theta)
    cos_chi = (r_m * np.cos(theta) - along_m) / rho_m
    return (medium.scattering_per_m * np.exp(-medium.extinction_per_m * (along_m + rho_m))
            * medium.phase_function(cos_chi) * np.pi * radius_m ** 2 / rho_m ** 2)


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
        Axes to draw into; a new figure is made when ``None``.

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
    along_m = np.linspace(0.0, PLOT_REACH_IN_R * r_m, PLOT_POINTS)[1:]
    rho_m = distance_to_om_m(along_m, r_m, theta)
    density = order1_density(along_m, r_m, theta, medium, radius_m=radius_m)
    ax.plot(along_m, density, color="tab:blue")
    ax.set_yscale("log")
    ax.set_xlabel(r"scattering point $s$ along the pencil, m")
    ax.set_ylabel(r"$dN/ds$, photons per m", color="tab:blue")
    time_ax = ax.twinx()
    time_ax.plot(along_m, (along_m + rho_m) / medium.speed_m_per_ns, color="tab:orange")
    time_ax.set_ylabel(r"arrival $t = (s + \rho)/v$, ns", color="tab:orange")
    ax.set_title(rf"Scattering points of one pencil, $r$ = {r_m:g} m, $\theta$ = {theta:g}")
    return figure


def pencil_groups(groups: PencilGroups, *, ax: Axes | None = None) -> Figure:
    r"""Groups: the groups of one OM in the plane (:math:`r`, :math:`\theta`).

    The area of a point is proportional to the light :math:`|\sum w\,v_1|` of
    the group: ``groups.moments`` has the axes (group, field, monomial), field
    0 is the light :math:`w_0` and monomial 0 is :math:`v_1`, so the light is
    ``moments[:, 0, 0]``. The colour is the emission clock :math:`t_e`.

    Parameters
    ----------
    groups : lighthit._receiver_first_groups.PencilGroups
        The groups.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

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
    brightest = light.max(initial=0.0)
    relative_light = light / brightest if brightest > 0.0 else np.zeros_like(light)
    size = SMALLEST_MARKER_PT2 + MARKER_RANGE_PT2 * relative_light
    points = ax.scatter(groups.radii, groups.angles, s=size, c=groups.clocks, cmap="plasma", alpha=0.7)
    figure.colorbar(points, ax=ax, label=r"emission clock $t_e$ of a group, ns")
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
        Order-1 light of the groups in the bins, photons.
    reference : (E - 1,) array, optional
        The same of the single pencils, photons.
    ax : matplotlib axes, optional
        Axes to draw into; a new figure is made when ``None``.

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    Bins of 1 and 0.5 photons in bins 2 ns wide are 0.5 and 0.25 per ns:

    >>> figure = time_profile(np.array([0.0, 2.0, 4.0]), np.array([1.0, 0.5]))
    >>> [float(y) for y in figure.axes[0].patches[0].get_data().values]
    [0.5, 0.25]
    """
    figure, ax = new_axes(ax)
    width_ns = np.diff(edges_ns)
    ax.stairs(bins / width_ns, edges_ns, color="tab:blue", label="pencil groups")
    if reference is not None:
        ax.stairs(reference / width_ns, edges_ns, color="black", linestyle=":", label="single pencils")
        ax.legend(loc="upper right")
    ax.set_yscale("log")
    ax.set_xlabel("time, ns")
    ax.set_ylabel("order-1 light per ns")
    ax.set_title("Order-1 time profile at one OM")
    return figure
