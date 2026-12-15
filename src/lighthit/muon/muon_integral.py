r"""Order 1 of straight pieces at chosen OMs, one wavelength node at a time.

Why
---
The order-1 atlas of the primary (:mod:`lighthit.muon.track_first_atlas`)
covers pieces with :math:`\beta = 1` within its radii. The other pieces of
the primary (a slow tail, an OM too near or too far) and the cells of the
atlas itself need order 1 computed directly. :func:`order1_integrals` does
this with the order-1 driver of :mod:`lighthit.prompt` on a given set of
elements at every OM of a kernel, with no selection of OMs, no order 0 and
no threshold: the caller has chosen the OMs and adds the other orders.

Notation
--------
As in :mod:`lighthit.prompt`:

=========================  ========================================  ===========
symbol                     name in the code                          unit
=========================  ========================================  ===========
:math:`b,\ B`              ``b``, ``len(n_phase_b)``:                1
                           wavelength node, their number
:math:`n_b`                ``n_phase``: phase index at node          1
                           :math:`b`
:math:`\mu_{s,b}`          ``tables["mus"]``: scattering at          1/m
                           node :math:`b`
:math:`s_{0,b},\ s_{2,b}`  ``tables["s0w"]``, ``["s2w"]``:           1/nm
                           :math:`w_b\eta_b/\lambda_b^2` and
                           :math:`w_b\eta_b/(\lambda_b^2 n_b^2)`
                           (quadrature weight, OM efficiency;
                           :func:`lighthit.prompt.spectral_tables`)
:math:`\beta_e`            ``elements.beta``: velocity of            1
                           element :math:`e`
:math:`E_b`                ``elements_with_open_cone``:              --
                           elements with :math:`\beta_e n_b>1`
:math:`q_{1,b},\ h_{1,b}`  order 1 and its time bins of the          pe
                           elements :math:`E_b` at node
                           :math:`b`
:math:`\alpha_\ell`        ``alpha``: Legendre coefficients          1
                           of the OM acceptance
:math:`\hat l_j`           ``looks``: look of OM :math:`j`,          1
                           the inward normal :math:`-` its
                           ``orientation``
:math:`A_j`                ``areas_m2``: collection area             m\ :sup:`2`
:math:`\epsilon`           ``batch_charge_tolerance_pe``             pe
=========================  ========================================  ===========

Method
------
1. **Optics** (:func:`lighthit.prompt.spectral_tables`,
   :func:`lighthit.prompt.acceptance_polynomial`) of the kernel's
   wavelength nodes; OM centres, looks (inward normals), areas and the bin
   edges of the kernel.
2. **One node at a time**. A spectral cone opens at :math:`n_b`, so the
   elements of node :math:`b` are :math:`E_b`, with the cone frozen at
   :math:`\cos\theta_c = 1/(\beta_e n_b)` (a cone frozen at the reference
   index keeps that index at every node). A node with
   :math:`\mu_{s,b} = 0`, with :math:`s_{0,b} = s_{2,b} = 0` or with
   :math:`E_b` empty is skipped.
3. **Order 1 of the node** (:func:`lighthit.prompt.order1` with the tables
   of node :math:`b` only, the ``segment`` or ``grouped`` algorithm, no
   screen) at every OM, with :math:`\epsilon/B` per node so that the nodes
   together keep :math:`\epsilon`.
4. **Sum**:

   .. math::
       q_1 = \sum_b q_{1,b}, \qquad h_1 = \sum_b h_{1,b} .

This is step 5 of :func:`lighthit.prompt.transport_prompt` for a spectral
cone with the segment algorithm (one unit per node,
:func:`lighthit.prompt_units.band_units`), without its selection of OMs;
``tests/test_muon_integral.py`` checks that both give the same order 1.
With the grouped algorithm the time budget of a band reads the charge of
earlier calls stored on the kernel (``docs/known-issues.md``). Docs:
``docs/muon-primary.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..sources import SpectralLightElements

if TYPE_CHECKING:
    from ..prompt import PromptConfig
    from ..transport import TransportKernel

__all__ = ["Order1Integrals", "order1_integrals", "node_is_dark", "elements_with_open_cone"]


class Order1Integrals(NamedTuple):
    r"""Order 1 of a set of elements at every OM of a kernel (step 4).

    Attributes
    ----------
    charge_pe : (J,) array
        :math:`q_1` of every OM, pe.
    bins_pe : (J, E - 1) array
        :math:`h_1`, pe per bin of ``kernel.config.relative_time_edges_ns``.
    metadata : dict
        ``elapsed_seconds``, ``elements`` and ``wavelengths``: the metadata
        of every node that was computed.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict


@dataclass(frozen=True)
class KernelOptics:
    """Optics, OMs and bins of a kernel as :func:`lighthit.prompt.order1` takes them (step 1).

    Attributes
    ----------
    tables : dict
        :func:`lighthit.prompt.spectral_tables`.
    polynomial : (K,) array
        :func:`lighthit.prompt.acceptance_polynomial` of ``alpha``.
    positions_m : (J, 3) array
        OM centres, m.
    looks : (J, 3) array
        Looks: the inward normals, the negative of ``detector.orientations``
        (which point outward).
    areas_m2 : (J,) array
        Collection areas.
    origins_ns : (J,) array
        Clock origin of every OM, ns.
    edges_ns : (E,) array
        Time bin edges relative to the origins, ns.
    """
    tables: dict
    polynomial: np.ndarray
    positions_m: np.ndarray
    looks: np.ndarray
    areas_m2: np.ndarray
    origins_ns: np.ndarray
    edges_ns: np.ndarray


def node_is_dark(tables: dict, b: int) -> bool:
    r"""True if node ``b`` gives zero order 1: :math:`\mu_{s,b} = 0` or :math:`s_{0,b} = s_{2,b} = 0`.

    Example
    -------
    >>> tables = dict(mus=np.array([0.02, 0.0]), s0w=np.ones(2), s2w=np.ones(2))
    >>> node_is_dark(tables, 0), node_is_dark(tables, 1)
    (False, True)
    """
    return bool(tables["mus"][b] == 0 or (tables["s0w"][b] == 0 and tables["s2w"][b] == 0))


def elements_with_open_cone(elements: SpectralLightElements, n_phase: float) -> SpectralLightElements | None:
    r"""The elements :math:`E_b = \{e : \beta_e n_b > 1\}` with the cone frozen at :math:`n_b` (step 2).

    The cone of an element at node :math:`b` has
    :math:`\cos\theta_c = 1/(\beta_e n_b)`; the returned elements carry
    ``cone_model="frozen"`` and ``reference_phase_index`` :math:`= n_b`.

    Returns
    -------
    SpectralLightElements or None
        ``None`` if every cone is closed.

    Example
    -------
    >>> from lighthit.direct_ring import example_step
    >>> elements_with_open_cone(example_step(beta=0.5), 1.34) is None
    True
    >>> frozen = elements_with_open_cone(example_step(beta=0.9), 1.34)
    >>> frozen.cone_model, frozen.reference_phase_index
    ('frozen', 1.34)
    """
    open_cone = elements.beta * n_phase > 1
    if not np.any(open_cone):
        return None
    source = elements if np.all(open_cone) else elements.subset(open_cone)
    return replace(source, reference_phase_index=float(n_phase), cone_model="frozen")


def _order1_config(config: PromptConfig | None) -> PromptConfig:
    """The settings of the call: segment or grouped, without screen."""
    from .. import prompt
    config = config or prompt.PromptConfig(element_method="segment", screen=False)
    if config.element_method not in ("segment", "grouped"):
        raise ValueError(f"element_method must be 'segment' or 'grouped', got {config.element_method!r}")
    return replace(config, screen=False)


def _kernel_optics(kernel: TransportKernel, time_origin_ns: np.ndarray) -> KernelOptics:
    """The optics, OMs and bins of ``kernel`` (step 1); one finite time origin per OM."""
    from .. import prompt
    detector = kernel.detector
    positions_m = np.ascontiguousarray(detector.positions_m, float)
    origins_ns = np.asarray(time_origin_ns, float)
    if origins_ns.shape != (len(positions_m),) or not np.isfinite(origins_ns).all():
        raise ValueError("provide one finite time origin per receiver")
    alpha = np.ascontiguousarray(kernel.acceptance()["alpha"], float)
    return KernelOptics(
        tables=prompt.spectral_tables(kernel), polynomial=prompt.acceptance_polynomial(alpha),
        positions_m=positions_m,
        looks=np.ascontiguousarray(-detector.orientations, float),
        areas_m2=np.asarray(detector.effective_area_m2, float), origins_ns=origins_ns,
        edges_ns=np.asarray(kernel.config.relative_time_edges_ns, float))


def _cone_phase_index(tables: dict, elements: SpectralLightElements) -> np.ndarray:
    """:math:`n_b` of the cone at every node: the node's own (spectral) or the reference index (frozen)."""
    if elements.cone_model == "spectral":
        return tables["phase_index"]
    return np.full_like(tables["phase_index"], elements.reference_phase_index)


def order1_integrals(kernel: TransportKernel, elements: SpectralLightElements, *,
                     time_origin_ns: np.ndarray, config: PromptConfig | None = None) -> Order1Integrals:
    r"""Order 1 of ``elements`` at every OM of ``kernel``, summed over the wavelength nodes (steps 1-4).

    .. math::
        q_1 = \sum_b q_{1,b}(E_b), \qquad E_b = \{e : \beta_e n_b > 1\} .

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Medium, OMs, wavelength nodes and the glass tables of order 1.
    elements : lighthit.sources.SpectralLightElements
        The pieces; ``cone_model="spectral"`` opens the cone at every
        :math:`n_b`, ``"frozen"`` keeps the reference index.
    time_origin_ns : (J,) array
        Clock origin of every OM, ns; the bins are relative to it.
    config : lighthit.prompt.PromptConfig, optional
        Settings of order 1; ``element_method`` must be ``"segment"`` or
        ``"grouped"``; the screen is switched off. The segment algorithm
        without screen if omitted.

    Returns
    -------
    Order1Integrals
        :math:`q_1`, :math:`h_1` and the metadata.

    Notes
    -----
    Raises ``ValueError`` if a piece comes closer to an OM than the
    ``min_distance_m`` of the order-1 tables: the near field is the
    caller's (:mod:`lighthit.near_field`). Limits: elements below the
    Cherenkov threshold at every node, or a medium without scattering, give
    exactly zero (tests/test_muon_integral.py). The charge of the example
    is that of the synthetic water and glass of ``example_glass_kernel``.

    Example
    -------
    A muon of 20 m passing 3 m from an OM:

    >>> import lighthit as lh
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
    >>> muon = lh.CherenkovTrack([0.0, 0.0, -10.0], [0.0, 0.0, 1.0], 20.0, cone_model="spectral")
    >>> result = order1_integrals(kernel, muon.to_elements(step_m=20.0), time_origin_ns=np.zeros(1))
    >>> round(float(result.charge_pe[0]), 3), bool(np.isclose(result.bins_pe.sum(), result.charge_pe[0], rtol=0.01))
    (8.923, True)
    """
    from .. import prompt

    # 1. optics, OMs and bins of the kernel
    config = _order1_config(config)
    optics = _kernel_optics(kernel, time_origin_ns)
    n_oms = len(optics.positions_m)
    n_bins = len(optics.edges_ns) - 1
    charge_pe = np.zeros(n_oms)
    bins_pe = np.zeros((n_oms, n_bins))
    began = perf_counter()
    per_node = []

    # 2. one wavelength node at a time, the cone frozen at n_b; epsilon/B per node
    n_phase_b = _cone_phase_index(optics.tables, elements)
    config = replace(config, batch_charge_tolerance_pe=config.batch_charge_tolerance_pe / len(n_phase_b))
    for b, n_phase in enumerate(n_phase_b):
        if node_is_dark(optics.tables, b):
            continue
        source = elements_with_open_cone(elements, n_phase)
        if source is None:
            continue

        # 3. order 1 of node b at every OM: no order 0 here (the caller adds
        #    it, so the order-0 charge the driver reads for its budget is
        #    zero), and no selection (work = every OM).
        result = prompt.order1(
            algorithm=config.element_method, kernel=kernel, elements=source,
            segments=prompt.Segments.of_elements(source), positions_m=optics.positions_m,
            looks=optics.looks, areas_m2=optics.areas_m2, origins_ns=optics.origins_ns,
            work=np.arange(n_oms), tables={key: value[b:b + 1] for key, value in optics.tables.items()},
            polynomial=optics.polynomial, edges_ns=optics.edges_ns, config=config,
            order0_charge=np.zeros(n_oms))
        if result.metadata.get("order1_segments_too_close", 0):
            raise ValueError("a piece comes closer to an OM than min_distance_m of the order-1 tables; "
                             "the near field is computed by lighthit.near_field")

        # 4. q_1 = sum_b q_{1,b}, h_1 = sum_b h_{1,b}
        charge_pe += result.charge
        bins_pe += result.bins
        per_node.append(result.metadata)
    return Order1Integrals(charge_pe=charge_pe, bins_pe=bins_pe,
                           metadata={"elapsed_seconds": perf_counter() - began, "elements": len(elements),
                                     "wavelengths": per_node})
