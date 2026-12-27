r"""Order 1 of chords of a muon at one optical module (OM), integrated without a table.

Why
---
Chords outside the finite-track tables need their own integral over the track.
A reduced set of wavelength nodes makes it cheaper. That set is validated for
the cones of one particle above a speed, and separately for the charge and for
the time profile, so the chords are split between the two sets.

Notation
--------
=========================  ===================  ================================================
symbol                     name in the code     meaning, unit
=========================  ===================  ================================================
:math:`q_1`                ``charge_pe``        all-time charge of order 1, pe
:math:`h_1`                ``bins_pe``          its charge per time bin, pe
:math:`\beta_{min}`        ``beta_min``         smallest speed of the reduced set
:math:`t_{OM}`             ``origin_ns``        time zero of the OM, ns
=========================  ===================  ================================================

Method
------
1. **Wavelength nodes** (:meth:`DirectOrder1.spectral_groups`): the chords of
   one particle with :math:`\beta \ge \beta_{min}` take the reduced nodes, the
   others the full ones.
2. **Charge** (:meth:`DirectOrder1.charge_pe`) without time:
   :func:`lighthit.muon.first_charge_only.first_scattering_charge_only`.
3. **Charge and time bins** (:meth:`DirectOrder1.profile`):
   :func:`lighthit.muon.muon_integral.order1_integrals`.

See docs/muon-primary-transport.md, "Direct rules".
"""
from __future__ import annotations

from collections.abc import Iterator
from copy import copy
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ..prompt import PromptConfig
from .first_charge_only import first_scattering_charge_only
from .kernel_subset import subset_kernel
from .muon_integral import order1_integrals
from .optics_contract import primary_spectral_quadrature
from .track_pieces import of_one_particle

if TYPE_CHECKING:
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel
    from .response_cubature import ResponseCubature
    from .track_first_atlas import TrackFirstAtlasStore


class Order1Profile(NamedTuple):
    """All-time order 1 at one OM and its part in every time bin, pe."""
    charge_pe: float
    bins_pe: np.ndarray


class DirectOrder1:
    """Order-1 integrals over chords, on the full or the reduced wavelength nodes.

    Attributes
    ----------
    full : TransportKernel
        The kernel with the wavelength nodes of the primary tables.
    reduced : TransportKernel or None
        The kernel with the reduced nodes.
    beta_min : float
        Smallest speed at which the reduced nodes give the charge.
    time_validation : dict or None
        Validation of the reduced nodes for time profiles.
    """

    def __init__(self, kernel: TransportKernel, store: TrackFirstAtlasStore,
                 cubature: ResponseCubature | None = None) -> None:
        """Attach the wavelength nodes; ``cubature`` holds the reduced ones."""
        self.config = PromptConfig(element_method='segment', screen=False)
        self.full = copy(kernel)
        self.full.wavelength = primary_spectral_quadrature(
            kernel.medium, kernel.detector, wavelength_range_nm=kernel.config.wavelength_range_nm)
        self.reduced = None
        self.beta_min = np.inf
        self.time_validation = None
        if cubature is not None:
            cubature.validate_optics(kernel, recorded_contract=store.metadata)
            self.reduced = copy(self.full)
            self.reduced.wavelength = cubature.quadrature
            self.beta_min = cubature.metadata['beta_min']
            self.time_validation = cubature.metadata.get('first_entry_waveform_validation')

    @property
    def reduced_profiles(self) -> bool:
        """Whether the reduced nodes may be used for time profiles."""
        return self.reduced is not None and bool(self.time_validation and self.time_validation.get('passed', False))

    def spectral_groups(self, chords: SpectralLightElements, *,
                        timed: bool) -> Iterator[tuple[TransportKernel, SpectralLightElements]]:
        """The chords with the kernel of their wavelength nodes (step 1); ``timed`` for time profiles."""
        if self.reduced is None or (timed and not self.reduced_profiles):
            yield self.full, chords
            return
        beta_min = max(self.beta_min, min(self.time_validation['betas'])) if timed else self.beta_min
        eligible = (chords.beta >= beta_min) & of_one_particle(chords)
        for kernel, selected in ((self.reduced, eligible), (self.full, ~eligible)):
            if selected.any():
                yield kernel, chords.subset(selected)

    def charge_pe(self, om: int, chords: SpectralLightElements) -> float:
        """All-time order 1 of the chords at the OM ``om``, pe (step 2)."""
        total_pe = 0.
        for kernel, group in self.spectral_groups(chords, timed=False):
            charge_pe, _ = first_scattering_charge_only(subset_kernel(kernel, [om]), group, config=self.config)
            total_pe += charge_pe[0]
        return total_pe

    def profile(self, om: int, chords: SpectralLightElements, origin_ns: float) -> Order1Profile:
        """Order 1 of the chords at the OM ``om`` and its time bins from ``origin_ns`` (step 3)."""
        total_pe = 0.
        bins_pe = np.zeros(len(self.full.config.relative_time_edges_ns) - 1)
        for kernel, group in self.spectral_groups(chords, timed=True):
            charge_pe, group_bins_pe, _ = order1_integrals(
                subset_kernel(kernel, [om]), group, time_origin_ns=np.array([origin_ns]), config=self.config)
            total_pe += charge_pe[0]
            bins_pe += group_bins_pe[0]
        return Order1Profile(total_pe, bins_pe)
