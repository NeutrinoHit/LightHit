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
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`\lambda_b,\ w_b`    wavelength node, its weight          nm, nm
:math:`\eta_b,\ n_b`       spectral efficiency, phase index     1, 1
:math:`c_0,\ c_2`          Cherenkov coefficients of an         photons nm
                           element
:math:`\beta`              speed of the particle over c         1
:math:`N_\lambda`          photons per nm of an element at      1/nm
                           :math:`\lambda_b`
:math:`L_e`                length of the element                m
:math:`\theta_c`           Cherenkov angle,                     rad
                           :math:`\cos\theta_c = 1/(\beta n)`
:math:`d_\perp`            distance of the OM from the line     m
                           of the element
:math:`d_*`                flight from the cone root to the OM  m
:math:`\mu_t`              extinction                           1/m
:math:`A(x)`               acceptance at the arrival cosine     1
:math:`A_{OM}`             collection area of the OM            m\ :sup:`2`
:math:`\Phi_{0,b}`         fluence of order 0 per nm            m\ :sup:`-2` nm\ :sup:`-1`
:math:`q_0`                order 0 of an OM                     pe
=========================  ===================================  ==================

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
2. **Cone root** (:func:`lighthit.ballistic.ballistic_directional`): an OM
   at the distance :math:`d_\perp` from the line of the element is reached
   from the cone root by the flight :math:`d_* = d_\perp/\sin\theta_c`, and

   .. math::
       \Phi_{0,b} = \frac{N_\lambda}{L_e}\,
       \frac{e^{-\mu_t d_*}}{2\pi d_\perp\sin\theta_c}\, A(\hat s\cdot\hat n),

   zero when the root lies off the element.
3. **Sum over the nodes** (:func:`order0_per_band`, :func:`order0_charge`,
   :func:`order0_bins`):

   .. math::
       q_0 = A_{OM} \sum_b w_b\,\eta_b\,\Phi_{0,b},

   at all times or in the time bins from the clock origin of the OM.

The OM is a point: the light is counted at its centre. ``tests/test_prompt_order0.py``
checks step 2 against the closed form of a track, the zero off the element
and the spectral cone.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from importlib.util import find_spec
from typing import TYPE_CHECKING, Callable, Iterator

import numpy as np

from .ballistic import ballistic_directional
from .sources import CherenkovTrack

if TYPE_CHECKING:
    from .g4_source import LightElements
    from .prompt import PromptConfig, PromptOMs, PromptSource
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
    >>> ballistic_backend().__name__
    'ballistic_directional_fast'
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


def ballistic_fields(prepared: PromptSource, tables: dict) -> Callable[[int], BandLight | None]:
    r"""The photons per nm of every element and its cone on one wavelength node (step 1).

    .. math::
        N_\lambda = \frac{c_0}{\lambda_b^2} + \frac{c_2}{\lambda_b^2 n_b^2}
        \quad\text{(elements)}, \qquad
        N_\lambda = \frac{c_0}{\lambda_b^2}\Big(1 - \frac{1}{\beta^2 n_b^2}\Big)
        \quad\text{(a track)},

    (field 0 minus field 2 over :math:`n_b^2`,
    :meth:`lighthit.sources.SpectralLightElements.field`). A spectral cone
    keeps the elements with :math:`\beta n_b > 1` and opens at :math:`n_b`;
    a frozen cone opens at the reference index.

    Parameters
    ----------
    prepared : lighthit.prompt.PromptSource
    tables : dict
        :func:`lighthit.prompt.spectral_tables`.

    Returns
    -------
    callable
        ``light(b)``: the :class:`BandLight` of node ``b``, or None when no
        element emits there.

    Example
    -------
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
    elements = prepared.elements
    if prepared.spectral_cone:
        def spectral(band: int) -> BandLight | None:
            phase = float(tables["phase_index"][band])
            emitting = elements.beta * phase > 1
            if not np.any(emitting):
                return None
            subset = elements if np.all(emitting) else elements.subset(emitting)
            field0 = subset.field(0, phase_index=phase)
            field2 = subset.field(2, phase_index=phase)
            s0 = 1.0 / tables["wavelength_nm"][band] ** 2
            s2 = s0 / phase ** 2
            return BandLight(elements=replace(field0, photons=np.ascontiguousarray(s0 * field0.photons
                                                                                   - s2 * field2.photons)),
                             cone_cosine=field0.cone_cosine)
        return spectral
    field0 = elements.field(0)
    field2 = elements.field(2)
    if isinstance(prepared.source, CherenkovTrack):
        beta = float(prepared.source.beta)
        factor = (1.0 / tables["wavelength_nm"] ** 2
                  * (1.0 - 1.0 / (beta ** 2 * tables["phase_index"] ** 2)))

        def track(band: int) -> BandLight:
            return BandLight(elements=replace(field0, photons=np.ascontiguousarray(factor[band] * field0.photons)),
                             cone_cosine=field0.cone_cosine)
        return track

    def frozen(band: int) -> BandLight:
        s0 = 1.0 / tables["wavelength_nm"][band] ** 2
        s2 = 1.0 / (tables["wavelength_nm"][band] ** 2 * tables["phase_index"][band] ** 2)
        return BandLight(elements=replace(field0, photons=np.ascontiguousarray(s0 * field0.photons
                                                                               - s2 * field2.photons)),
                         cone_cosine=field0.cone_cosine)
    return frozen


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
        :math:`\Phi_{0,b}` per time bin, when asked for.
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
        The elements and the clock origins.
    tables : dict
        :func:`lighthit.prompt.spectral_tables`.
    oms : lighthit.prompt.PromptOMs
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
    """
    ballistic = ballistic_backend()
    light = ballistic_fields(prepared, tables)
    for band in range(len(tables["wavelength_nm"])):
        scale_m2_nm = tables["weight_nm"][band] * oms.areas_m2[indices] * tables["efficiency"][band]
        emitting = light(band)
        if emitting is None:
            continue
        medium = kernel.medium.band(float(tables["wavelength_nm"][band]))
        fluence, bins = ballistic(elements=emitting.elements, receivers=oms.positions_m[indices],
                                  look_directions=oms.looks[indices], medium=medium,
                                  cone_cosine=emitting.cone_cosine, alpha=alpha,
                                  time_origin_ns=prepared.origins_ns[indices] if binned else None,
                                  relative_edges_ns=oms.edges_ns if binned else None)
        yield Order0Band(scale_m2_nm=scale_m2_nm, fluence=fluence, bins=bins)


def order0_charge(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                  oms: PromptOMs, work: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    r"""Order 0 of the OMs ``work`` at all times, pe (step 3).

    .. math::
        q_0 = A_{OM} \sum_b w_b\,\eta_b\, \Phi_{0,b} .

    Zero with ``ballistic_method="external"``.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : lighthit.prompt.PromptSource
    config : lighthit.prompt.PromptConfig
        ``ballistic_method``.
    tables : dict
        :func:`lighthit.prompt.spectral_tables`.
    oms : lighthit.prompt.PromptOMs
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
    """
    charge = np.zeros(len(oms.positions_m))
    if config.ballistic_method != "quadrature" or not len(work):
        return charge
    for band in order0_per_band(kernel, prepared, tables=tables, oms=oms, indices=work, alpha=alpha,
                                binned=False):
        charge[work] += band.scale_m2_nm * band.fluence
    return charge


def order0_bins(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                oms: PromptOMs, indices: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Order 0 of the OMs ``indices`` in the time bins, pe (step 3).

    The sum of :func:`order0_charge`, binned from the clock origin of every
    OM; light outside the window stays out of the bins.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : lighthit.prompt.PromptSource
    config : lighthit.prompt.PromptConfig
        ``ballistic_method``.
    tables : dict
        :func:`lighthit.prompt.spectral_tables`.
    oms : lighthit.prompt.PromptOMs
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
    bins = np.zeros((len(oms.positions_m), len(oms.edges_ns) - 1))
    if config.ballistic_method != "quadrature" or not len(indices):
        return bins
    for band in order0_per_band(kernel, prepared, tables=tables, oms=oms, indices=indices, alpha=alpha,
                                binned=True):
        bins[indices] += band.scale_m2_nm[:, None] * band.bins
    return bins
