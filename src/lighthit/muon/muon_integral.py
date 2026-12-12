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

=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`b,\ B`              wavelength node, their number        1
:math:`n_b`                phase index at node :math:`b`        1
:math:`\mu_{s,b}`          scattering at node :math:`b`         1/m
:math:`s_{0,b},\ s_{2,b}`  ``s0w``, ``s2w`` of                  1/nm
                           :func:`lighthit.prompt.spectral_tables`
:math:`\beta_e`            velocity of element :math:`e`        1
:math:`E_b`                elements with :math:`\beta_e n_b>1`  --
:math:`q_{1,b},\ B_{1,b}`  order 1 and its time bins of the     pe
                           elements :math:`E_b` at node
                           :math:`b`
:math:`\epsilon`           ``batch_charge_tolerance_pe``        pe
=========================  ===================================  ==========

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
       q_1 = \sum_b q_{1,b}, \qquad B_1 = \sum_b B_{1,b} .

This is step 5 of :func:`lighthit.prompt.transport_prompt` for a spectral
cone with the segment algorithm (one unit per node,
:func:`lighthit.prompt_units.band_units`), without its selection of OMs;
``tests/test_muon_integral.py`` checks that both give the same order 1.
With the grouped algorithm the time budget of a band reads the charge of
earlier calls stored on the kernel (``docs/known-issues.md``). Docs:
``docs/muon-primary.md``.
"""
from __future__ import annotations

from dataclasses import replace
from time import perf_counter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..sources import SpectralLightElements

if TYPE_CHECKING:
    from ..prompt import PromptConfig
    from ..transport import TransportKernel

__all__ = ["Order1Integrals", "order1_integrals"]


class Order1Integrals(NamedTuple):
    r"""Order 1 of a set of elements at every OM of a kernel (step 4).

    Attributes
    ----------
    charge_pe : (J,) array
        :math:`q_1` of every OM, pe.
    bins_pe : (J, E - 1) array
        :math:`B_1`, pe per bin of ``kernel.config.relative_time_edges_ns``.
    metadata : dict
        ``elapsed_seconds``, ``elements`` and ``wavelengths``: the metadata
        of every node that was computed.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    metadata: dict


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
        :math:`q_1`, :math:`B_1` and the metadata.

    Notes
    -----
    Raises ``ValueError`` if a piece comes closer to an OM than the
    ``min_distance_m`` of the order-1 tables: the near field is the
    caller's (:mod:`lighthit.near_field`).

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
    config = config or prompt.PromptConfig(element_method="segment", screen=False)
    if config.element_method not in ("segment", "grouped"):
        raise ValueError("choose an explicit element method")
    config = replace(config, screen=False)
    tables = prompt.spectral_tables(kernel)
    alpha = np.ascontiguousarray(kernel.acceptance()["alpha"], float)
    polynomial = prompt.acceptance_polynomial(alpha)
    detector = kernel.detector
    positions_m = np.ascontiguousarray(detector.positions_m, float)
    origins_ns = np.asarray(time_origin_ns, float)
    if origins_ns.shape != (len(positions_m),) or not np.isfinite(origins_ns).all():
        raise ValueError("provide one finite time origin per receiver")
    looks = np.ascontiguousarray(-detector.orientations, float)
    areas_m2 = np.asarray(detector.effective_area_m2, float)
    edges_ns = np.asarray(kernel.config.relative_time_edges_ns, float)
    charge_pe, bins_pe = np.zeros(len(positions_m)), np.zeros((len(positions_m), len(edges_ns) - 1))
    began = perf_counter()
    per_node = []

    # 2. one wavelength node at a time, the cone frozen at n_b; epsilon/B per node
    phases = (tables["phase_index"] if elements.cone_model == "spectral" else
              np.full_like(tables["phase_index"], elements.reference_phase_index))
    config = replace(config, batch_charge_tolerance_pe=config.batch_charge_tolerance_pe / len(phases))
    for b, phase in enumerate(phases):
        if tables["mus"][b] == 0 or (tables["s0w"][b] == 0 and tables["s2w"][b] == 0):
            continue
        above = elements.beta * phase > 1
        if not np.any(above):
            continue
        source = elements if np.all(above) else elements.subset(above)
        source = replace(source, reference_phase_index=float(phase), cone_model="frozen")

        # 3. order 1 of node b at every OM
        result = prompt.order1(
            algorithm=config.element_method, kernel=kernel, elements=source,
            segments=prompt.Segments.of_elements(source), positions_m=positions_m, looks=looks,
            areas_m2=areas_m2, origins_ns=origins_ns, work=np.arange(len(positions_m)),
            tables={key: value[b:b + 1] for key, value in tables.items()}, polynomial=polynomial,
            edges_ns=edges_ns, config=config, order0_charge=np.zeros(len(positions_m)))
        if result.metadata.get("order1_segments_too_close", 0):
            raise ValueError("a fitted segment comes inside min_distance_m of an OM")

        # 4. q_1 = sum_b q_{1,b}
        charge_pe += result.charge
        bins_pe += result.bins
        per_node.append(result.metadata)
    return Order1Integrals(charge_pe=charge_pe, bins_pe=bins_pe,
                           metadata={"elapsed_seconds": perf_counter() - began, "elements": len(elements),
                                     "wavelengths": per_node})
