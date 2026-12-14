r"""Order 0 of a light source at point OMs: the closed form of the cone root on every wavelength node.

Why
---
Step 4 of :func:`lighthit.prompt.transport_prompt`. An element emits on its
Cherenkov cone; a point OM sees the unscattered light of an element only
from the one point of its chord whose cone passes through the OM (the cone
root), so order 0 needs no integral: :mod:`lighthit.ballistic` gives it in
closed form, with the acceptance at the true arrival direction. This module
sums it over the wavelength nodes of the kernel. The shower and muon routes
take order 0 from the OM glass instead (:mod:`lighthit.direct_ring`) and
call the prompt orders with ``ballistic_method="external"``.

Notation
--------
=========================  ==============================================  =============================
symbol                     name in the code                                unit
=========================  ==============================================  =============================
:math:`\lambda_b,\ w_b`    ``wavelength_nm``, ``weight_nm``                nm, nm
:math:`\eta_b,\ n_b`       ``efficiency``, ``phase_index``                 1, 1
:math:`c_0,\ c_2`          ``coefficient0``, ``coefficient2`` (signed)     photons nm
:math:`c_0,\ -c_2`         ``field0.photons``, ``field2.photons``          photons nm
:math:`s_0,\ s_2`          ``inverse_wavelength_sq_per_nm2``,              nm\ :sup:`-2`
                           ``inverse_wavelength_index_sq_per_nm2``
:math:`\beta`              speed of the particle over c                    1
:math:`N_\lambda`          ``photons_per_nm`` of an element at             1/nm
                           :math:`\lambda_b`
:math:`L_e`                length of the element                           m
:math:`\theta_c`           Cherenkov angle,                                rad
                           :math:`\cos\theta_c = 1/(\beta n)`
:math:`d_\perp`            distance of the OM from the line                m
                           of the element
:math:`d_*`                flight from the cone root to the OM             m
:math:`\mu_t`              extinction                                      1/m
:math:`A(x)`               acceptance at the arrival cosine                1
:math:`\alpha_\ell`        ``alpha``, Legendre coefficients of :math:`A`   1
:math:`A_{OM}`             collection area of the OM                       m\ :sup:`2`
:math:`\Phi_{0,b}`         ``fluence`` of order 0 per nm                   m\ :sup:`-2` nm\ :sup:`-1`
:math:`q_0`                ``charge_pe``, order 0 of an OM                 pe
=========================  ==============================================  =============================

Method
------
1. **Photons of a node** (:func:`ballistic_fields`): the photons per nm of
   an element at :math:`\lambda_b`,

   .. math::
       N_\lambda = \frac{c_0}{\lambda_b^2} + \frac{c_2}{\lambda_b^2 n_b^2}
       \quad\text{(elements)}, \qquad
       N_\lambda = \frac{c_0}{\lambda_b^2}\Big(1 - \frac{1}{\beta^2 n_b^2}\Big)
       \quad\text{(a track)},

   on the cone at :math:`n_b` for a spectral cone (the elements with
   :math:`\beta n_b > 1`) or at the reference index for a frozen one.
   The signed coefficient is :math:`c_2 = -c_0/\beta^2` for one track
   element. Because field 2 carries :math:`-c_2`, the code evaluates
   :math:`s_0 c_0 - s_2(-c_2)`, with :math:`s_0 = 1/\lambda_b^2` and
   :math:`s_2 = 1/(\lambda_b^2 n_b^2)`.
2. **Cone root** (:func:`lighthit.ballistic.ballistic_directional`): an OM
   at the distance :math:`d_\perp` from the line of the element is reached
   from the cone root by the flight :math:`d_* = d_\perp/\sin\theta_c`, and

   .. math::
       \Phi_{0,b} = \frac{N_\lambda}{L_e}\,
       \frac{e^{-\mu_t d_*}}{2\pi d_\perp\sin\theta_c}\, A(\hat s\cdot\hat n),

   The axial distance from the root to the OM projection on the track
   is :math:`d_\perp\cot\theta_c`. A chord interval :math:`da`
   produces a ring of circumference :math:`2\pi d_\perp` and width
   :math:`da\sin\theta_c` measured across the rays. Dividing its emitted
   photons by this area gives the geometric factor. The root must satisfy
   :math:`0 \le a_* < L_e`. The on-axis point limit diverges. Both
   backends floor :math:`d_\perp^2` at the numerical bound
   :data:`lighthit.ballistic.TINY`. The acceptance convention is
   :math:`A(x) = \sum_\ell \alpha_\ell (2\ell+1)P_\ell(x)/(4\pi)`.
3. **Sum over the nodes** (:func:`order0_per_band`, :func:`order0_charge`,
   :func:`order0_bins`):

   .. math::
       q_0 = \sum_b (w_b\, A_{OM}\,\eta_b)\,\Phi_{0,b},

   at all times or in the time bins from the clock origin of the OM.
   The quadrature is over wavelength. Each cone root is evaluated in
   closed form.

The OM is a point and the light is counted at its centre. See
``docs/prompt.md``, “Order 0”. ``tests/test_prompt_order0.py``
checks step 2 against the closed form of a track, the zero off the element
and the spectral cone.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from importlib.util import find_spec
from typing import TYPE_CHECKING, Callable, Iterator

import numpy as np

from .ballistic import BallisticResponse, ballistic_directional
from .sources import CherenkovTrack

if TYPE_CHECKING:
    from .g4_source import LightElements
    from .prompt import PromptConfig, PromptOMs, PromptSource
    from .sources import SpectralLightElements
    from .transport import TransportKernel

__all__ = ["BandLight", "Order0Band", "ballistic_backend", "ballistic_fields", "order0_per_band",
           "order0_charge", "order0_bins"]


def ballistic_backend() -> Callable:
    """The closed form of the cone root: :func:`lighthit.ballistic_fast.ballistic_directional_fast`, or the numpy one.

    Returns
    -------
    callable
        With the signature of :func:`lighthit.ballistic.ballistic_directional`.

    Example
    -------
    >>> ballistic_backend().__name__ in {"ballistic_directional_fast", "ballistic_directional"}
    True
    """
    if find_spec("numba") is not None:
        try:
            from .ballistic_fast import ballistic_directional_fast
            return ballistic_directional_fast
        except ImportError:  # pragma: no cover
            pass
    return ballistic_directional  # pragma: no cover


@dataclass(frozen=True)
class BandLight:
    r"""The light of the elements on one wavelength node (step 1).

    Attributes
    ----------
    elements : lighthit.g4_source.LightElements
        The emitting elements; ``photons`` is :math:`N_\lambda`, 1/nm.
    cone_cosine : (N,) array
        :math:`\cos\theta_c` of every element.
    """
    elements: LightElements
    cone_cosine: np.ndarray


@dataclass(frozen=True)
class _SpectralNodes:
    """Wavelength nodes (nm) and their dimensionless phase indices."""

    wavelength_nm: np.ndarray
    phase_index: np.ndarray


def ballistic_fields(prepared: PromptSource, tables: dict) -> Callable[[int], BandLight | None]:
    r"""The photons per nm of every element and its cone on one wavelength node (step 1).

    .. math::
        N_\lambda = \frac{c_0}{\lambda_b^2} + \frac{c_2}{\lambda_b^2 n_b^2}
        \quad\text{(elements)}, \qquad
        N_\lambda = \frac{c_0}{\lambda_b^2}\Big(1 - \frac{1}{\beta^2 n_b^2}\Big)
        \quad\text{(a track)},

    Here :math:`c_2 < 0` for a radiating track element, so the bracket
    is field 0 minus field 2 over :math:`n_b^2`
    (:meth:`lighthit.sources.SpectralLightElements.field`). A spectral cone
    keeps the elements with :math:`\beta n_b > 1` and opens at :math:`n_b`;
    at equality the cone closes. A frozen cone opens at the reference index.

    Parameters
    ----------
    prepared : lighthit.prompt.PromptSource
        Emitting elements, their speeds in units of :math:`c`, and the
        choice of cone model.
    tables : dict
        :func:`lighthit.prompt.spectral_tables` with ``wavelength_nm`` (nm)
        and dimensionless ``phase_index``, both of shape (B,).

    Returns
    -------
    callable
        ``light(b)``: the :class:`BandLight` of node ``b``, or None when no
        element emits there.

    Example
    -------
    The 10 m track has 40 elements of 0.25 m. Its frozen cone has
    :math:`\cos\theta_c = 1/(\beta n_{ref}) = 1/1.35` for :math:`\beta = 1`
    and the track's default reference index.

    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> tables = prompt.spectral_tables(kernel)
    >>> oms = prompt.PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prompt.prepare_source(kernel, track, prompt.PromptConfig(), tables=tables,
    ...                                  positions_m=oms.positions_m)
    >>> light = ballistic_fields(prepared, tables)(0)
    >>> len(light.elements.photons), round(float(light.cone_cosine[0]), 4)
    (40, 0.7407)
    """
    nodes = _SpectralNodes(wavelength_nm=tables["wavelength_nm"], phase_index=tables["phase_index"])
    elements = prepared.elements
    if prepared.spectral_cone:
        return partial(_spectral_cone_light, elements=elements, nodes=nodes)
    field0 = elements.field(0)
    if isinstance(prepared.source, CherenkovTrack):
        beta = float(prepared.source.beta)
        frank_tamm_per_nm2 = _track_spectrum(beta=beta, nodes=nodes)
        return partial(_track_light, field0=field0, frank_tamm_per_nm2=frank_tamm_per_nm2)
    return partial(_frozen_cone_light, field0=field0, field2=elements.field(2), nodes=nodes)


def _spectral_cone_light(band: int, *, elements: SpectralLightElements,
                         nodes: _SpectralNodes) -> BandLight | None:
    r"""Evaluate a cone at :math:`n_b` using :math:`s_2 = s_0/n_b^2`."""
    phase_index = float(nodes.phase_index[band])
    above_threshold = elements.beta * phase_index > 1
    if not np.any(above_threshold):
        return None
    emitting = elements if np.all(above_threshold) else elements.subset(above_threshold)
    field0 = emitting.field(0, phase_index=phase_index)
    field2 = emitting.field(2, phase_index=phase_index)

    inverse_wavelength_sq_per_nm2 = 1.0 / nodes.wavelength_nm[band] ** 2
    inverse_wavelength_index_sq_per_nm2 = inverse_wavelength_sq_per_nm2 / phase_index ** 2
    return _combine_fields(
        field0=field0, field2=field2,
        inverse_wavelength_sq_per_nm2=inverse_wavelength_sq_per_nm2,
        inverse_wavelength_index_sq_per_nm2=inverse_wavelength_index_sq_per_nm2,
    )


def _track_spectrum(*, beta: float, nodes: _SpectralNodes) -> np.ndarray:
    r"""Frank–Tamm factor :math:`\lambda_b^{-2}(1 - 1/(\beta^2 n_b^2))`."""
    return (1.0 / nodes.wavelength_nm ** 2
            * (1.0 - 1.0 / (beta ** 2 * nodes.phase_index ** 2)))


def _track_light(band: int, *, field0: LightElements, frank_tamm_per_nm2: np.ndarray) -> BandLight:
    """Scale the track's field 0 by the Frank–Tamm factor at the node."""
    photons_per_nm = frank_tamm_per_nm2[band] * field0.photons
    return _band_light(field0, photons_per_nm)


def _frozen_cone_light(band: int, *, field0: LightElements, field2: LightElements,
                       nodes: _SpectralNodes) -> BandLight:
    r"""Keep the reference cone and evaluate :math:`s_2 = 1/(\lambda_b^2 n_b^2)`."""
    wavelength_nm = nodes.wavelength_nm[band]
    phase_index = nodes.phase_index[band]
    inverse_wavelength_sq_per_nm2 = 1.0 / wavelength_nm ** 2
    inverse_wavelength_index_sq_per_nm2 = 1.0 / (wavelength_nm ** 2 * phase_index ** 2)
    return _combine_fields(
        field0=field0, field2=field2,
        inverse_wavelength_sq_per_nm2=inverse_wavelength_sq_per_nm2,
        inverse_wavelength_index_sq_per_nm2=inverse_wavelength_index_sq_per_nm2,
    )


def _combine_fields(*, field0: LightElements, field2: LightElements,
                    inverse_wavelength_sq_per_nm2: float,
                    inverse_wavelength_index_sq_per_nm2: float) -> BandLight:
    r"""Combine the two nonnegative fields as :math:`s_0 c_0 - s_2(-c_2)`."""
    photons_per_nm = (inverse_wavelength_sq_per_nm2 * field0.photons
                      - inverse_wavelength_index_sq_per_nm2 * field2.photons)
    return _band_light(field0, photons_per_nm)


def _band_light(field0: LightElements, photons_per_nm: np.ndarray) -> BandLight:
    """Attach the spectral photon density to the geometry of field 0."""
    elements = replace(field0, photons=np.ascontiguousarray(photons_per_nm))
    return BandLight(elements=elements, cone_cosine=field0.cone_cosine)


@dataclass(frozen=True)
class Order0Band:
    r"""Order 0 of one wavelength node at the OMs of a call (step 3).

    Attributes
    ----------
    scale_m2_nm : (I,) array
        :math:`w_b\,\eta_b\,A_{OM}`, m\ :sup:`2` nm.
    fluence : (I,) array
        :math:`\Phi_{0,b}`, m\ :sup:`-2` nm\ :sup:`-1`.
    bins : (I, E - 1) array or None
        :math:`\Phi_{0,b}` per time bin, m\ :sup:`-2` nm\ :sup:`-1`.
        None when the bins are omitted.
    """
    scale_m2_nm: np.ndarray
    fluence: np.ndarray
    bins: np.ndarray | None


def order0_per_band(kernel: TransportKernel, prepared: PromptSource, *, tables: dict, oms: PromptOMs,
                    indices: np.ndarray, alpha: np.ndarray, binned: bool) -> Iterator[Order0Band]:
    r"""Order 0 of the OMs ``indices`` node by node (steps 2-3).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        The medium of every node.
    prepared : lighthit.prompt.PromptSource
        The emitting elements and the OM clock origins (ns).
    tables : dict
        :func:`lighthit.prompt.spectral_tables` with ``wavelength_nm`` and
        ``weight_nm`` (nm), dimensionless ``phase_index`` and ``efficiency``.
        Each has shape (B,).
    oms : lighthit.prompt.PromptOMs
        OM centres (N, 3) in m, look unit vectors (N, 3), areas (N,) in
        m\ :sup:`2`, and relative bin edges (E,) in ns.
    indices : (I,) int array
        The OMs.
    alpha : (L + 1,) array
        Legendre coefficients of the acceptance.
    binned : bool
        Also the bins from the clock origin of every OM.

    Yields
    ------
    Order0Band
        One per node at which some element emits.

    Example
    -------
    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
    >>> tables = prompt.spectral_tables(kernel)
    >>> oms = prompt.PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prompt.prepare_source(kernel, track, prompt.PromptConfig(), tables=tables,
    ...                                  positions_m=oms.positions_m)
    >>> bands = list(order0_per_band(kernel, prepared, tables=tables, oms=oms, indices=np.array([0]),
    ...                              alpha=kernel.acceptance()["alpha"], binned=False))
    >>> len(bands), bands[0].bins is None
    (32, True)
    >>> from lighthit.direct_ring import EXAMPLE_OM
    >>> expected_scale_m2_nm = tables["weight_nm"][0] * EXAMPLE_OM["area_m2"] * EXAMPLE_OM["efficiency"]
    >>> bool(bands[0].scale_m2_nm[0] == expected_scale_m2_nm)
    True
    """
    ballistic = ballistic_backend()
    light = ballistic_fields(prepared, tables)
    om_indices = indices
    for band in range(len(tables["wavelength_nm"])):
        # 1. Photons per nm and the cone of this node.
        emitting = light(band)
        if emitting is None:
            continue

        # 2. Fluence at the cone root, at all times and optionally per bin.
        response = _cone_root_fluence(
            ballistic=ballistic, kernel=kernel, wavelength_nm=float(tables["wavelength_nm"][band]),
            emitting=emitting, oms=oms, om_indices=om_indices, alpha=alpha,
            origins_ns=prepared.origins_ns if binned else None,
        )

        # 3. Weight w_b A_OM eta_b to convert the fluence of the node to pe.
        scale_m2_nm = tables["weight_nm"][band] * oms.areas_m2[om_indices] * tables["efficiency"][band]
        yield Order0Band(scale_m2_nm=scale_m2_nm, fluence=response.charge, bins=response.bins)


def _cone_root_fluence(*, ballistic: Callable, kernel: TransportKernel, wavelength_nm: float,
                       emitting: BandLight, oms: PromptOMs, om_indices: np.ndarray, alpha: np.ndarray,
                       origins_ns: np.ndarray | None) -> BallisticResponse:
    """Pass one emitting node and the selected OMs to the cone-root backend."""
    medium = kernel.medium.band(wavelength_nm)
    return ballistic(
        elements=emitting.elements, cone_cosine=emitting.cone_cosine, medium=medium,
        receivers=oms.positions_m[om_indices], look_directions=oms.looks[om_indices], alpha=alpha,
        time_origin_ns=origins_ns[om_indices] if origins_ns is not None else None,
        relative_edges_ns=oms.edges_ns if origins_ns is not None else None,
    )


def order0_charge(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                  oms: PromptOMs, work: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    r"""Order 0 of the OMs ``work`` at all times, pe (step 3).

    .. math::
        q_0 = \sum_b (w_b\, A_{OM}\,\eta_b)\,\Phi_{0,b} .

    Computed only with ``ballistic_method="quadrature"``. The quadrature is
    over wavelength and each cone root is evaluated in closed form.
    With ``"external"`` the caller supplies order 0, for example from
    :mod:`lighthit.direct_ring`, and this function returns zeros. An empty
    selection also returns zeros.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        The optical medium sampled on the wavelength quadrature.
    prepared : lighthit.prompt.PromptSource
        Emitting elements and their cone model.
    config : lighthit.prompt.PromptConfig
        ``ballistic_method``.
    tables : dict
        Wavelengths, weights, efficiency and phase index as in :func:`order0_per_band`.
    oms : lighthit.prompt.PromptOMs
        OM centres, look directions, collection areas and bin edges.
    work : (W,) int array
        OMs to compute.
    alpha : (L + 1,) array
        Legendre coefficients of the acceptance.

    Returns
    -------
    (N,) array
        :math:`q_0`, pe; 0 outside ``work``.

    Notes
    -----
    ``tests/test_prompt_order0.py`` checks it against the closed form of a
    track.

    Example
    -------
    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> tables = prompt.spectral_tables(kernel)
    >>> oms = prompt.PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> settings = prompt.PromptConfig()
    >>> prepared = prompt.prepare_source(kernel, track, settings, tables=tables, positions_m=oms.positions_m)
    >>> charge = order0_charge(kernel, prepared, settings, tables=tables, oms=oms, work=np.array([0]),
    ...                        alpha=kernel.acceptance()["alpha"])
    >>> bool(charge[0] > 0), float(charge[1])
    (True, 0.0)

    For one node of weight 1 nm at the lower endpoint of the synthetic
    water, the transverse distance is 3 m and :math:`A(x) = 1`. Compute
    the fluence using the Frank–Tamm photon density per metre and the
    cone-root formula in step 2, then multiply by area and efficiency.

    >>> from lighthit.constants import FRANK_TAMM_PREFACTOR_NM_PER_M
    >>> from lighthit.direct_ring import EXAMPLE_OM, EXAMPLE_WATER
    >>> from lighthit.model import WavelengthQuadrature
    >>> wavelength_nm = EXAMPLE_WATER["wavelength_nm"][0]
    >>> kernel.wavelength = WavelengthQuadrature(wavelength_nm=np.array([wavelength_nm]),
    ...                                         weight_nm=np.ones(1))
    >>> tables = prompt.spectral_tables(kernel)
    >>> n_phase = EXAMPLE_WATER["phase_index"][0]
    >>> sin_theta_c = np.sqrt(1 - 1 / n_phase**2)
    >>> d_perp_m = 3.0
    >>> d_star_m = d_perp_m / sin_theta_c
    >>> extinction_per_m = EXAMPLE_WATER["absorption_per_m"][0] + EXAMPLE_WATER["scattering_per_m"][0]
    >>> photons_per_m_nm = FRANK_TAMM_PREFACTOR_NM_PER_M * sin_theta_c**2 / wavelength_nm**2
    >>> fluence = photons_per_m_nm * np.exp(-extinction_per_m * d_star_m) / (2 * np.pi * d_perp_m * sin_theta_c)
    >>> expected_pe = EXAMPLE_OM["area_m2"] * EXAMPLE_OM["efficiency"] * fluence
    >>> charge = order0_charge(kernel=kernel, prepared=prepared, config=settings, tables=tables,
    ...                        oms=oms, work=np.array([0]), alpha=np.array([4 * np.pi]))
    >>> round(float(charge[0] / expected_pe), 12)
    1.0
    """
    charge_pe = np.zeros(len(oms.positions_m))
    om_indices = work
    if config.ballistic_method != "quadrature" or not len(om_indices):
        return charge_pe

    # 1-2. Photons and cone-root fluence at each emitting wavelength.
    bands = order0_per_band(kernel=kernel, prepared=prepared, tables=tables, oms=oms,
                            indices=om_indices, alpha=alpha, binned=False)
    # 3. Sum each node's contribution to the all-time charge.
    for band in bands:
        charge_pe[om_indices] += band.scale_m2_nm * band.fluence
    return charge_pe


def order0_bins(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                oms: PromptOMs, indices: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Order 0 of the OMs ``indices`` in the time bins, pe (step 3).

    The sum of :func:`order0_charge`, binned from the clock origin of every
    OM. Only light inside the window enters the bins. Computed only with
    ``ballistic_method="quadrature"``. All other methods and an empty
    selection return zeros.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        The optical medium sampled on the wavelength quadrature.
    prepared : lighthit.prompt.PromptSource
        Emitting elements, their cone model and the OM clock origins (ns).
    config : lighthit.prompt.PromptConfig
        ``ballistic_method``.
    tables : dict
        Wavelengths, weights, efficiency and phase index as in :func:`order0_per_band`.
    oms : lighthit.prompt.PromptOMs
        OM centres, look directions, collection areas and bin edges.
    indices : (I,) int array
        OMs to bin.
    alpha : (L + 1,) array
        Legendre coefficients of the acceptance.

    Returns
    -------
    (N, E - 1) array
        pe; 0 outside ``indices``.

    Example
    -------
    The window of the kernel holds the whole order 0 of the near OM:

    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> tables = prompt.spectral_tables(kernel)
    >>> oms = prompt.PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> settings = prompt.PromptConfig()
    >>> prepared = prompt.prepare_source(kernel, track, settings, tables=tables, positions_m=oms.positions_m)
    >>> alpha = kernel.acceptance()["alpha"]
    >>> bins = order0_bins(kernel, prepared, settings, tables=tables, oms=oms, indices=np.array([0]), alpha=alpha)
    >>> charge = order0_charge(kernel, prepared, settings, tables=tables, oms=oms, work=np.array([0]), alpha=alpha)
    >>> bool(np.isclose(bins[0].sum(), charge[0], rtol=1e-9))
    True
    """
    bins_pe = np.zeros((len(oms.positions_m), len(oms.edges_ns) - 1))
    om_indices = indices
    if config.ballistic_method != "quadrature" or not len(om_indices):
        return bins_pe

    # 1-2. Photons and cone-root fluence per bin at each emitting wavelength.
    bands = order0_per_band(kernel=kernel, prepared=prepared, tables=tables, oms=oms,
                            indices=om_indices, alpha=alpha, binned=True)
    # 3. Sum each node's contribution to the charge in every bin.
    for band in bands:
        bins_pe[om_indices] += band.scale_m2_nm[:, None] * band.bins
    return bins_pe
