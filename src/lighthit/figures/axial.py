r"""Figures of the steps of :mod:`lighthit.axial_source` and :mod:`lighthit.band_fold`.

One function per step with an intermediate result, with the step numbers of
the module docstrings:

==============================  ===================================================
step                            figure
==============================  ===================================================
axial source 1-2                :func:`light_around_axis`: light of the chord
                                midpoints in the plane (:math:`z`, :math:`\rho`)
axial source 2-3                :func:`axial_light_profile`: light per metre
                                along the axis, of the elements and of the cells
axial source 3                  :func:`cell_map`: the occupied cells, coloured
                                by their light
axial source 4                  :func:`direction_moments`: Legendre moments of
                                the emission about the axis, :math:`m = 0`
axial source 5                  :func:`phase_coherence`: :math:`|\sum_j A_{j,00}(\omega)|`
                                against :math:`\omega`
band fold 1                     :func:`spectral_columns`: :math:`F_\ell(\lambda; \beta)`
band fold 2-3                   :func:`fold_residual`: :math:`\max_\ell \rho_\ell(\beta)`
band fold 2                     :func:`fold_interpolation`: :math:`T_\ell[\lambda, j]`
band fold 4                     :func:`folded_kernel`: the folded kernels, exact
                                and refitted, against :math:`r`
==============================  ===================================================
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from . import new_axes

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

    from ..axial_source import AxialSource, AxisCoordinates
    from ..band_fold import BandFold, CherenkovColumns

#: Bins of the two-dimensional histogram of :func:`light_around_axis`, per axis.
HISTOGRAM_BINS = 120


def light_around_axis(coordinates: AxisCoordinates, photons: np.ndarray, *,
                      ax: Axes | None = None) -> Figure:
    r"""Steps 1-2: the light of the chord midpoints around the axis, in (:math:`z`, :math:`\rho`).

    :math:`\rho = |\mathbf{x} - \bar{\mathbf{x}} - z\hat a|` is the distance
    from the axis; the colour is the light per bin, on a logarithmic scale.

    Parameters
    ----------
    coordinates : lighthit.axial_source.AxisCoordinates
        The midpoints in the axis frame (:meth:`AxisFrame.coordinates`).
    photons : (N,) array
        :math:`Q_i`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.axial_source import AxisCoordinates
    >>> points = AxisCoordinates(z_m=np.array([0.0, 1.0]),
    ...                          offset_m=np.array([[0.1, 0, 0], [0, 0.2, 0]]),
    ...                          cosine=np.ones(2), time_ns=np.zeros(2))
    >>> len(light_around_axis(points, np.ones(2)).axes)
    2
    """
    figure, ax = new_axes(ax)
    radius_m = np.linalg.norm(coordinates.offset_m, axis=1)
    _, _, _, image = ax.hist2d(coordinates.z_m, radius_m, bins=HISTOGRAM_BINS,
                               weights=photons, cmin=np.finfo(float).tiny, norm="log",
                               cmap="viridis")
    figure.colorbar(image, ax=ax, label=r"light $\sum Q$ per bin")
    ax.set_xlabel(r"$z$ along the axis, m")
    ax.set_ylabel(r"$\rho$ from the axis, m")
    ax.set_title("Light around the axis")
    return figure


def axial_light_profile(coordinates: AxisCoordinates, photons: np.ndarray, source: AxialSource, *,
                        ax: Axes | None = None) -> Figure:
    r"""Steps 2-3: light per metre along the axis, of the elements and of the cells.

    The light of a cell is :math:`\sqrt{4\pi}\,A_{j,00}(0)` (the channel
    :math:`Y_{00} = 1/\sqrt{4\pi}`); the cells of one :math:`z` are summed and
    divided by :math:`\Delta_z`. The elements are binned in the same
    :math:`\Delta_z`.

    Parameters
    ----------
    coordinates : lighthit.axial_source.AxisCoordinates
        The midpoints in the axis frame.
    photons : (N,) array
        :math:`Q_i`.
    source : lighthit.axial_source.AxialSource
        The cells; its first frequency must be 0.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.axial_source import AxialSource
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.1).field(0)
    >>> source = AxialSource.of(track, 0, [0.0], cell_m=0.25)
    >>> figure = axial_light_profile(source.frame.coordinates(track), track.photons, source)
    >>> len(figure.axes)
    1
    """
    figure, ax = new_axes(ax)
    cell_m = float(source.summary["cell_m"])
    light = np.sqrt(4 * np.pi) * source.channels[:, 0, 0].real
    z_cell, row = np.unique(source.z_m, return_inverse=True)
    ax.step(z_cell, np.bincount(row, light) / cell_m, where="mid", label="cells")
    edges = np.arange(coordinates.z_m.min() - cell_m, coordinates.z_m.max() + 2 * cell_m, cell_m)
    per_bin, _ = np.histogram(coordinates.z_m, bins=edges, weights=photons)
    ax.step(0.5 * (edges[1:] + edges[:-1]), per_bin / cell_m, where="mid",
            linestyle="--", label="elements")
    ax.set_xlabel(r"$z$ along the axis, m")
    ax.set_ylabel(r"light per metre, $dQ/dz$, 1/m")
    ax.set_title(f"Light along the axis, cells of {cell_m:g} m")
    ax.legend()
    return figure


def cell_map(source: AxialSource, *, ax: Axes | None = None) -> Figure:
    r"""Step 3: the occupied cells in (:math:`z`, :math:`\rho`), coloured by their light.

    Parameters
    ----------
    source : lighthit.axial_source.AxialSource
        The cells; its first frequency must be 0.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.axial_source import AxialSource
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.1).field(0)
    >>> len(cell_map(AxialSource.of(track, 0, [0.0], cell_m=0.25)).axes)
    2
    """
    figure, ax = new_axes(ax)
    light = np.sqrt(4 * np.pi) * source.channels[:, 0, 0].real
    radius_m = np.linalg.norm(source.transverse_m, axis=1)
    positive = light > 0
    points = ax.scatter(source.z_m[positive], radius_m[positive], c=light[positive], s=4,
                        norm="log", cmap="viridis")
    figure.colorbar(points, ax=ax, label=r"light of the cell $\sqrt{4\pi}A_{j,00}$")
    ax.set_xlabel(r"$z$ of the cell, m")
    ax.set_ylabel(r"$\rho$ of the cell, m")
    ax.set_title(f"{len(source.z_m)} occupied cells")
    return figure


def direction_moments(source: AxialSource, *, ax: Axes | None = None) -> Figure:
    r"""Step 4: Legendre moments of the emission directions about the axis.

    The channels :math:`m = 0` summed over the cells give

    .. math::
        M_\ell = \sqrt{\frac{4\pi}{2\ell+1}} \sum_j A_{j,\ell 0}(0)
               = \sum_i Q_i\, P_\ell(\mu_i)\, P_\ell(\hat u_i\cdot\hat a),

    the moments of the light about the axis; drawn as :math:`M_\ell/M_0`.

    Parameters
    ----------
    source : lighthit.axial_source.AxialSource
        The cells; its first frequency must be 0.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.axial_source import AxialSource
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.5).field(0)
    >>> len(direction_moments(AxialSource.of(track, 6, [0.0], cell_m=0.5)).axes)
    1
    """
    figure, ax = new_axes(ax)
    ell = np.arange(source.degree + 1)
    zonal = source.kept == ell[:, None] ** 2 + ell[:, None]          # (l, channels)
    summed = source.channels[:, :, 0].real.sum(axis=0)
    moments = np.sqrt(4 * np.pi / (2 * ell + 1)) * (zonal @ summed)
    ax.plot(ell, moments / moments[0], "o-")
    ax.axhline(0.0, color="0.6", linewidth=0.8)
    ax.set_xlabel(r"degree $\ell$")
    ax.set_ylabel(r"$M_\ell / M_0$")
    ax.set_title("Legendre moments of the emission about the axis")
    return figure


def phase_coherence(source: AxialSource, omega_per_ns: np.ndarray, *,
                    ax: Axes | None = None) -> Figure:
    r"""Step 5: :math:`|\sum_j A_{j,00}(\omega)| / \sum_j A_{j,00}(0)` against :math:`\omega`.

    The Fourier transform of the emission times of the light: it falls from 1
    as :math:`\omega` resolves the duration of the emission.

    Parameters
    ----------
    source : lighthit.axial_source.AxialSource
        The cells; its first frequency must be 0.
    omega_per_ns : (F,) array
        The frequencies of the source, rad/ns.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.axial_source import AxialSource
    >>> from lighthit.sources import CherenkovTrack
    >>> track = CherenkovTrack([0.0, 0.0, -1.0], [0.0, 0.0, 1.0], 2.0).to_elements(
    ...     step_m=0.5).field(0)
    >>> omega = np.array([0.0, 0.5])
    >>> len(phase_coherence(AxialSource.of(track, 0, omega, cell_m=0.5), omega).axes)
    1
    """
    figure, ax = new_axes(ax)
    omega = np.asarray(omega_per_ns, float)
    total = source.channels[:, 0, :].sum(axis=0)
    ax.plot(omega, np.abs(total) / total[0].real, "o-")
    ax.set_xlabel(r"$\omega$, rad/ns")
    ax.set_ylabel(r"$|\sum_j A_{j,00}(\omega)| / \sum_j A_{j,00}(0)$")
    ax.set_title("Coherence of the emission times")
    return figure


def spectral_columns(columns: CherenkovColumns, *, degree: int, beta: tuple[float, ...],
                     ax: Axes | None = None) -> Figure:
    r"""Band fold step 1: :math:`F_\ell(\lambda; \beta)` against :math:`\lambda` for a few :math:`\beta`.

    Each curve is divided by its largest absolute value, so that the shapes
    compare: the fold works because they barely change with :math:`\beta`.

    Parameters
    ----------
    columns : lighthit.band_fold.CherenkovColumns
        The columns.
    degree : int
        :math:`\ell`.
    beta : tuple of float
        :math:`\beta` of the curves; the nearest grid values are drawn.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.band_fold import cherenkov_columns
    >>> columns = cherenkov_columns(np.array([400.0, 450.0, 500.0]), scale=np.ones(3),
    ...                             phase_index=np.array([1.345, 1.34, 1.335]), degree=4)
    >>> len(spectral_columns(columns, degree=2, beta=(1.0, 0.9)).axes)
    1
    """
    figure, ax = new_axes(ax)
    for value in beta:
        index = int(np.argmin(np.abs(columns.beta - value)))
        curve = columns.values[degree, :, index]
        scale = np.max(np.abs(curve))
        ax.plot(columns.wavelength_nm, curve / (scale if scale > 0 else 1.0), "o-",
                label=rf"$\beta = {columns.beta[index]:.3f}$")
    ax.set_xlabel(r"wavelength $\lambda$, nm")
    ax.set_ylabel(rf"$F_{{{degree}}}(\lambda; \beta)$ / max")
    ax.set_title(rf"Cherenkov columns of degree $\ell = {degree}$")
    ax.legend()
    return figure


def fold_residual(fold: BandFold, *, ax: Axes | None = None) -> Figure:
    r"""Band fold steps 2-3: the worst residual :math:`\max_\ell \rho_\ell(\beta)` against :math:`\beta`.

    Parameters
    ----------
    fold : lighthit.band_fold.BandFold
        The fold.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.band_fold import BandFold
    >>> fold = BandFold.fit(wavelength_nm=np.array([400.0, 450.0, 500.0]), scale=np.ones(3),
    ...                     phase_index=np.array([1.345, 1.34, 1.335]), degree=4, rank=2)
    >>> len(fold_residual(fold).axes)
    1
    """
    figure, ax = new_axes(ax)
    order = np.argsort(fold.residual_beta)
    ax.semilogy(fold.residual_beta[order], fold.residual[order])
    ax.axvline(fold.beta_design_min, color="tab:red",
               label=rf"$\beta_{{design}} = {fold.beta_design_min:g}$")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$\max_\ell \rho_\ell(\beta)$")
    ax.set_title(f"Residual of the fold from bands {list(fold.bands)}")
    ax.legend()
    return figure


def fold_interpolation(fold: BandFold, wavelength_nm: np.ndarray, *, degree: int,
                       ax: Axes | None = None) -> Figure:
    r"""Band fold step 2: the weights :math:`T_\ell[\lambda, j]` of every node band :math:`j` against :math:`\lambda`.

    At its own wavelength a node band has weight 1 and the others 0.

    Parameters
    ----------
    fold : lighthit.band_fold.BandFold
        The fold.
    wavelength_nm : (bands,) array
        :math:`\lambda` of the bands, nm.
    degree : int
        :math:`\ell`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.band_fold import BandFold
    >>> wavelength = np.array([400.0, 450.0, 500.0])
    >>> fold = BandFold.fit(wavelength_nm=wavelength, scale=np.ones(3),
    ...                     phase_index=np.array([1.345, 1.34, 1.335]), degree=4, rank=2)
    >>> len(fold_interpolation(fold, wavelength, degree=2).axes)
    1
    """
    figure, ax = new_axes(ax)
    wavelength = np.asarray(wavelength_nm, float)
    for column, band in enumerate(fold.bands):
        line, = ax.plot(wavelength, fold.interpolation[degree, :, column], "o-",
                        label=rf"node $\lambda_j = {wavelength[band]:.1f}$ nm")
        ax.axvline(wavelength[band], color=line.get_color(), linewidth=0.8, linestyle=":")
    ax.set_xlabel(r"wavelength $\lambda$, nm")
    ax.set_ylabel(rf"$T_{{{degree}}}[\lambda, j]$")
    ax.set_title(rf"Interpolation from the node bands, $\ell = {degree}$")
    ax.legend()
    return figure


#: Points per radial interval at which :func:`folded_kernel` draws the kernels.
KERNEL_POINTS = 60


def folded_kernel(bundle: dict, fold: BandFold, folded: dict, *, degree: int,
                  ax: Axes | None = None) -> Figure:
    r"""Band fold step 4: the folded kernel of every node band, exact and refitted, against :math:`r`.

    Relative to the common attenuation and flight phase, the exact fold of node
    band :math:`j` is :math:`\sum_\lambda T_\ell[\lambda, j]\, e^{-(\mu_{a,\lambda} -
    \mu_{a,ref}) r} e^{i\omega r(1/v_\lambda - 1/v_{ref})} S_{\lambda\ell}(x)`
    (solid); :func:`lighthit.band_fold.fold_bundle` stores it as a cubic per
    part of a radial interval (dashed). Real part, first angular pair and
    first frequency.

    Parameters
    ----------
    bundle : dict
        The bundle of all bands (``coefficients``, ``log_r``, ``omega``,
        ``absorption``, ``speed``).
    fold : lighthit.band_fold.BandFold
        The fold.
    folded : dict
        :func:`lighthit.band_fold.fold_bundle` of ``bundle`` and ``fold``.
    degree : int
        :math:`\ell`.
    ax : matplotlib axes, optional

    Returns
    -------
    matplotlib.figure.Figure

    Example
    -------
    >>> from lighthit.band_fold import BandFold, fold_bundle
    >>> fold = BandFold.fit(wavelength_nm=np.array([400.0, 500.0]), scale=np.ones(2),
    ...                     phase_index=np.array([1.34, 1.33]), degree=0, rank=1)
    >>> coefficients = np.zeros((2, 1, 1, 1, 4, 1), complex)
    >>> coefficients[..., 3, :] = 1.0
    >>> bundle = dict(coefficients=coefficients, log_r=np.log([2.0, 20.0]), omega=np.zeros(1),
    ...               absorption=np.array([0.05, 0.06]), speed=np.full(2, 0.22),
    ...               phase="flight", degree=0, acceptance_degree=0,
    ...               pair_lambda=np.zeros(1, int), pair_mu=np.zeros(1, int))
    >>> len(folded_kernel(bundle, fold, fold_bundle(bundle, fold), degree=0).axes)
    1
    """
    figure, ax = new_axes(ax)
    log_r = np.asarray(bundle["log_r"], float)
    absorption = np.asarray(bundle["absorption"], float)
    speed = np.asarray(bundle["speed"], float)
    omega = float(np.asarray(bundle["omega"])[0])
    absorption_ref, speed_ref = float(absorption.min()), float(np.mean(speed))
    at = np.concatenate([np.linspace(log_r[k], log_r[k + 1], KERNEL_POINTS, endpoint=False)
                         for k in range(len(log_r) - 1)] + [log_r[-1:]])
    radius_m = np.exp(at)

    # the kernel of every band relative to the common factor, then its exact fold
    interval = np.clip(np.searchsorted(log_r, at, side="right") - 1, 0, len(log_r) - 2)
    cubic = np.asarray(bundle["coefficients"])[:, :, degree, 0, :, 0][:, interval]  # (lambda, r, 4)
    x = at - log_r[interval]
    values = ((cubic[..., 0] * x + cubic[..., 1]) * x + cubic[..., 2]) * x + cubic[..., 3]
    values = values * (np.exp(-(absorption[:, None] - absorption_ref) * radius_m[None, :])
                       * np.exp(1j * omega * radius_m[None, :]
                                * (1.0 / speed[:, None] - 1.0 / speed_ref)))
    exact = fold.interpolation[degree].T @ values                    # (j, r)

    # the stored cubic of every part
    parts = np.asarray(folded["log_r"], float)
    part = np.clip(np.searchsorted(parts, at, side="right") - 1, 0, len(parts) - 2)
    stored = np.asarray(folded["coefficients"])[:, :, degree, 0, :, 0][:, part]   # (j, r, 4)
    x = at - parts[part]
    refit = ((stored[..., 0] * x + stored[..., 1]) * x + stored[..., 2]) * x + stored[..., 3]

    for column, band in enumerate(fold.bands):
        line, = ax.plot(radius_m, exact[column].real, label=f"node band {band}")
        ax.plot(radius_m, refit[column].real, "--", color=line.get_color())
    for edge in np.exp(log_r):
        ax.axvline(edge, color="0.8", linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel(r"distance $r$, m")
    ax.set_ylabel(rf"Re $\tilde K_{{j,{degree}}}(r)$, relative")
    ax.set_title(f"Folded kernels: exact (solid) and refitted cubic (dashed), $\\ell = {degree}$")
    ax.legend()
    return figure
