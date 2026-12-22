"""What one calculation of order 1 takes: a unit of light with one cone and the OMs that receive it.

Why
---
Order 1 has two algorithms, :func:`lighthit.receiver_prompt.grouped_order1`
and :func:`lighthit.receiver_segment.segment_order1`. Both take a unit of
light and the OMs, so a route picks the algorithm once and calls it in its
loop over the units.

Notation
--------
The water optics ``tables`` and the acceptance :math:`p_0 \\dots p_3` are
those of :func:`lighthit.prompt.spectral_tables` and
:func:`lighthit.prompt.acceptance_polynomial`.

Method
------
1. A route splits its source into units (:class:`LightUnit`): elements with
   one frozen cone, on some of the wavelength nodes.
2. It gives the OMs once (:class:`OMGeometry`), with their clocks and bins.
3. The algorithm returns :class:`lighthit.receiver_segment.Order1Result`,
   and the route adds the units.

See ``docs/prompt.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .prompt import PromptConfig, Segments
    from .sources import SpectralLightElements


@dataclass(frozen=True)
class LightUnit:
    """Elements with one frozen cone and the wavelength nodes on which their light is computed.

    Attributes
    ----------
    elements : lighthit.sources.SpectralLightElements or None
        The light elements. The segment algorithm reads only ``segments``.
    segments : lighthit.prompt.Segments
        Their straight segments with the cone, the clock and the photons per metre.
    tables : dict
        Water optics of the nodes: ``mut``, ``mus`` (1/m), ``speed`` (m/ns),
        ``s0w``, ``s2w`` (1/nm), each of shape (B,).
    config : lighthit.prompt.PromptConfig
        Settings of the pencils, the groups and the quadrature.
    """
    elements: SpectralLightElements | None
    segments: Segments
    tables: dict
    config: PromptConfig


@dataclass(frozen=True)
class OMGeometry:
    r"""The OMs, their clocks and time bins.

    Attributes
    ----------
    positions_m : (N, 3) array
        Centres, m.
    looks : (N, 3) array
        Unit vectors along which an OM looks at the arriving light.
    areas_m2 : (N,) array
        Collection areas, m\ :sup:`2`.
    origins_ns : (N,) array
        Clock origins, ns.
    edges_ns : (E,) array
        Bin edges from the clock origins, ns.
    polynomial : (<=4,) array
        Acceptance :math:`a(c) = \sum_k p_k c^k` of the cosine :math:`c` of
        the arriving photon to the look.
    """
    positions_m: np.ndarray
    looks: np.ndarray
    areas_m2: np.ndarray
    origins_ns: np.ndarray
    edges_ns: np.ndarray
    polynomial: np.ndarray

    def __len__(self) -> int:
        """The number of OMs, N.

        Example
        -------
        >>> len(OMGeometry(np.zeros((2, 3)), np.zeros((2, 3)), np.ones(2), np.zeros(2), np.arange(3.0), np.ones(1)))
        2
        """
        return len(self.positions_m)
