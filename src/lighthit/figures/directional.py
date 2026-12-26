r"""Figures of the directional tables: :mod:`lighthit.directional`.

One function per step that has an intermediate result:

======================================  =============================================
step                                    figure
======================================  =============================================
1. couplings                            :func:`coupling_table`: the triples
                                        :math:`(\lambda, \ell, J)` and
                                        :math:`c(\lambda, \ell, J, 0)`
4. fold of :math:`\pm\nu`               :func:`folded_rows`:
                                        :math:`|g_{\lambda\ell J}(k)|`
5. the table                            :func:`table_against_distance`:
                                        :math:`|t_{\ell\lambda|\mu|}(r)| / s(r)`
6. interpolation                        :func:`interpolation_error`: the spline
                                        against a table built at other radii
7. response                             :func:`response_against_direction`: the
                                        signed light at OMs around a directed
                                        source
======================================  =============================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from ..directional import reference_amplitude
from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..directional import CouplingTable, DirectionalCache

#: Labels of the two scattered orders of a table.
ORDER_LABELS = {0: "order 1", 1: r"order $\geq 2$"}
#: Decades of the logarithmic part of the signed axis of
#: :func:`response_against_direction`: values above :math:`10^{-4}` of the
#: largest lie on the logarithmic part, smaller ones and a change of sign on
#: the linear part around 0. A definition of the picture: the interpolation
#: error of a table on 48 radii is 3e-3 of the largest value
#: (``docs/directional-tables.md``), so what lies lower is no signal.
SYMLOG_DECADES = 4
#: Distances labelled on a logarithmic axis, m.
DISTANCE_TICKS_M = (1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300)


def distance_axis(ax: "Axes", radii_m: np.ndarray) -> None:
    """Logarithmic distance axis labelled in plain metres at :data:`DISTANCE_TICKS_M`.

    Parameters
    ----------
    ax : matplotlib axes
    radii_m : array
        Distances drawn, m.

    Returns
    -------
    None

    Example
    -------
    >>> figure, ax = new_axes(None)
    >>> distance_axis(ax, np.array([3.0, 60.0]))
    >>> [round(t) for t in ax.get_xticks()]
    [3, 5, 10, 20, 30, 50]
    """
    from matplotlib.ticker import NullFormatter

    ax.set_xscale("log")
    low, high = float(np.min(radii_m)), float(np.max(radii_m))
    ticks = [t for t in DISTANCE_TICKS_M if low <= t <= high]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.xaxis.set_minor_formatter(NullFormatter())


def coupling_table(table: "CouplingTable", *, ax: "Axes | None" = None) -> "Figure":
    r"""Step 1: the triples :math:`(\lambda, \ell, J)` kept, coloured by :math:`c(\lambda, \ell, J, 0)`.

    Each OM degree :math:`\lambda` is a band of :math:`J` from
    :math:`\ell - \lambda` to :math:`\ell + \lambda` in steps of 2: the
    triples with :math:`\ell + \lambda + J` odd are absent.

    Parameters
    ----------
    table : lighthit.directional.CouplingTable
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.directional import CouplingTable
    >>> len(coupling_table(CouplingTable.build(source_degree=6, acceptance_degree=3)).axes)
    2
    """
    figure, ax = new_axes(ax)
    shift = 0.18 * (table.triple_lambda - table.acceptance_degree / 2)
    points = ax.scatter(table.triple_l + shift, table.triple_J, c=table.nu_weight[:, 0],
                        cmap="coolwarm", vmin=-1, vmax=1, s=14)
    figure.colorbar(points, ax=ax, label=r"$c(\lambda, \ell, J, 0)$")
    ax.set_xlabel(r"source degree $\ell$ (shifted by $\lambda$)")
    ax.set_ylabel(r"plane-wave degree $J$")
    ax.set_title(rf"Couplings, $L_A = {table.acceptance_degree}$: {table.triples} triples")
    return figure


def folded_rows(g: np.ndarray, k_per_m: np.ndarray, table: "CouplingTable", *,
                triples: tuple[int, ...] = (0, 1, 2, 3), order: int = 1,
                ax: "Axes | None" = None) -> "Figure":
    r"""Step 4: :math:`|g_{\lambda\ell J}(k)|` of a few triples, one scattered order.

    Parameters
    ----------
    g : (K, T, 2) complex array
        :func:`lighthit.directional.fold_azimuthal_blocks`.
    k_per_m : (K,) array
        Wave numbers, 1/m.
    table : lighthit.directional.CouplingTable
    triples : sequence of int
        Indices of the triples drawn.
    order : int
        0 for order 1, 1 for order :math:`\ge 2`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.directional import CouplingTable
    >>> table = CouplingTable.build(source_degree=2, acceptance_degree=1)
    >>> g = np.ones((5, table.triples, 2), complex)
    >>> len(folded_rows(g, np.linspace(0.1, 1.0, 5), table).axes)
    1
    """
    figure, ax = new_axes(ax)
    for t in triples:
        label = (rf"$(\lambda, \ell, J) = ({table.triple_lambda[t]}, {table.triple_l[t]}, "
                 rf"{table.triple_J[t]})$")
        ax.plot(k_per_m, np.abs(g[:, t, order]), label=label)
    ax.set_yscale("log")
    ax.set_xlabel(r"wave number $k$, 1/m")
    ax.set_ylabel(r"$|g_{\lambda\ell J}(k)|$, m")
    ax.set_title(f"Rows folded over the azimuthal blocks, {ORDER_LABELS[order]}")
    ax.legend(fontsize="small")
    return figure


def table_against_distance(cache: "DirectionalCache", *,
                           channels: tuple[tuple[int, int, int], ...] = ((0, 0, 0), (1, 0, 0),
                                                                         (1, 1, 1), (2, 2, 0)),
                           order: int = 1, omega_index: int = 0,
                           ax: "Axes | None" = None) -> "Figure":
    r"""Step 5: :math:`|t_{\ell\lambda|\mu|}(r)| / s(r)` at the radii of the table, the function the spline sees.

    :math:`s(r) = e^{-\mu_a r}/(4\pi r^2)`
    (:func:`lighthit.directional.reference_amplitude`); what is left is the
    effect of scattering and of the directions.

    Parameters
    ----------
    cache : lighthit.directional.DirectionalCache
    channels : sequence of (l, lambda, mu)
        The channels drawn; those outside the table are skipped.
    order : int
        0 for order 1, 1 for order :math:`\ge 2`.
    omega_index : int
        Frequency of the table.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.cache import CacheGrid
    >>> from lighthit.directional import DirectionalCache
    >>> from lighthit.green import SolverSettings
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
    ...                           k_panel_per_m=0.25, k_order=4)
    >>> cache = DirectionalCache.build(synthetic_medium(), settings,
    ...                                CacheGrid.geometric(2.0, 20.0, n_radii=6, omega_per_ns=[0.0]),
    ...                                acceptance_degree=2)
    >>> len(table_against_distance(cache).axes)
    1
    """
    figure, ax = new_axes(ax)
    radii = cache.grid.radii_m
    scale = reference_amplitude(radii, cache.medium.absorption_per_m)
    pairs = list(zip(cache.table.pair_lambda.tolist(), cache.table.pair_mu.tolist()))
    for l, lam, mu in channels:
        if l > cache.degree or (lam, mu) not in pairs:
            continue
        values = cache.coefficients[omega_index, :, l, pairs.index((lam, mu)), order]
        ax.plot(radii, np.abs(values) / scale, marker=".",
                label=rf"$(\ell, \lambda, |\mu|) = ({l}, {lam}, {mu})$")
    distance_axis(ax, radii)
    ax.set_yscale("log")
    ax.set_xlabel(r"distance $r$, m")
    ax.set_ylabel(r"$|t_{\ell\lambda|\mu|}(r)|\ /\ s(r)$")
    omega = cache.grid.omega_per_ns[omega_index]
    ax.set_title(rf"Table, {ORDER_LABELS[order]}, $\omega = {omega:g}$ rad/ns")
    ax.legend(fontsize="small")
    return figure


def interpolation_error(cache: "DirectionalCache", reference: "DirectionalCache", *,
                        order: int = 1, ax: "Axes | None" = None) -> "Figure":
    r"""Step 6: relative error of the spline of ``cache`` at the radii of ``reference``.

    The error of one radius is the largest over channels and frequencies of
    :math:`|t_{spline} - t_{reference}|` divided by the largest
    :math:`|t_{reference}|` of the same channel and frequency.

    Parameters
    ----------
    cache : lighthit.directional.DirectionalCache
        The table interpolated.
    reference : lighthit.directional.DirectionalCache
        The same physics and settings built at other radii inside the range
        of ``cache`` (for example the midpoints in :math:`\ln r`).
    order : int
        0 for order 1, 1 for order :math:`\ge 2`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.cache import CacheGrid
    >>> from lighthit.directional import DirectionalCache
    >>> from lighthit.green import SolverSettings
    >>> from lighthit.medium import synthetic_medium
    >>> settings = SolverSettings(scattering_degree=4, spatial_degree=4, k_max_per_m=1.0,
    ...                           k_panel_per_m=0.25, k_order=4)
    >>> radii = np.geomspace(2.0, 20.0, 7)
    >>> cache, reference = (DirectionalCache.build(
    ...     synthetic_medium(), settings, CacheGrid(r, [0.0]), acceptance_degree=0)
    ...     for r in (radii, np.sqrt(radii[1:] * radii[:-1])))
    >>> len(interpolation_error(cache, reference).axes)
    1
    """
    figure, ax = new_axes(ax)
    radii = reference.grid.radii_m
    spline = cache.coefficients_at(radii)[..., order]
    exact = reference.coefficients[..., order]
    size = np.max(np.abs(exact), axis=1, keepdims=True)
    relative = np.abs(spline - exact) / np.where(size > 0, size, 1.0)
    error = relative.max(axis=(0, 2, 3))
    step = np.diff(np.log(cache.grid.radii_m)).mean()
    ax.plot(radii, error, marker="o", label=rf"$h = \Delta\ln r = {step:.3f}$")
    distance_axis(ax, radii)
    ax.set_yscale("log")
    ax.set_xlabel(r"distance $r$, m")
    ax.set_ylabel("relative error of the spline")
    ax.set_title(f"Interpolation in ln r, {ORDER_LABELS[order]}")
    ax.legend(fontsize="small")
    return figure


def response_against_direction(angle_deg: np.ndarray, responses: dict[str, np.ndarray], *,
                               order: int = 1, omega_index: int = 0,
                               ax: "Axes | None" = None) -> "Figure":
    r"""Step 7: the light at OMs placed at the angle :math:`\theta` from the source direction, at one distance.

    The real part is drawn with its sign, so that a negative response (the
    ringing of a truncated source) shows; at :math:`\omega = 0` the response
    is real.

    Parameters
    ----------
    angle_deg : (D,) array
        :math:`\theta` of the OMs, degrees.
    responses : dict of str to (W, D, 2) complex arrays
        :func:`lighthit.directional.directional_response` for each kind of
        OM, by label.
    order : int
        0 for order 1, 1 for order :math:`\ge 2`.
    omega_index : int
        Frequency drawn; at :math:`\omega = 0` the charge.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> angles = np.linspace(0.0, 180.0, 5)
    >>> len(response_against_direction(angles, {"isotropic": np.ones((1, 5, 2))}).axes)
    1
    """
    figure, ax = new_axes(ax)
    largest = 0.0
    for label, response in responses.items():
        signed = response[omega_index, :, order].real
        largest = max(largest, float(np.max(np.abs(signed))))
        ax.plot(angle_deg, signed, label=label)
    # signed values: logarithmic above SYMLOG_DECADES decades below the largest, linear through 0
    ax.set_yscale("symlog", linthresh=largest * 10.0 ** -SYMLOG_DECADES if largest else 1.0)
    ax.axhline(0.0, color="0.5", linewidth=0.6)
    ax.set_xlabel(r"angle $\theta$ between the source direction and $\hat r$, deg")
    ax.set_ylabel(r"$\mathrm{Re}\,R$, photons/m$^2$")
    ax.set_title(f"Response against direction, {ORDER_LABELS[order]}")
    ax.legend(fontsize="small")
    return figure
