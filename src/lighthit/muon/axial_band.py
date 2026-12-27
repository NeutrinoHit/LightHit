r"""Orders :math:`\ge 2` of one packet from its axial slices, wavelength node by node.

Why
---
A packet whose point source would exceed the memory limit needs a source whose
size does not grow with the number of cells. The axial basis
(:mod:`lighthit.axial_slices`) describes the packet by slices along its axis.
The same response serves the setting ``ge2_backend='basis'``, an independent
check of the point sources.

Notation
--------
=================================  ===================  ==========================================
symbol                             name in the code     meaning, unit
=================================  ===================  ==========================================
:math:`b`                          band index           wavelength node
:math:`\lambda_b,\ n_b`            ``wavelength_nm``,   node, nm, and phase index there
                                   ``phase_index``
:math:`c_0,\ c_2`                  ``coefficient0``,    photon coefficients of a step, nm
                                   ``coefficient2``
:math:`N_b`                        ``photons``          photons per nm of a step at the node
:math:`W_{bd}`                     ``optics.scale``     weight, efficiency and area of the OM
=================================  ===================  ==========================================

Method
------
1. **Photons of the node** (:func:`band_photon_field`): Frank-Tamm gives
   :math:`d^2N/(dx\,d\lambda) \propto (1 - 1/(\beta^2 n^2))/\lambda^2`, so

   .. math:: N_b = \bigl(c_0 - (-c_2)/n_b^2\bigr)/\lambda_b^2 ,

   for the steps with :math:`\beta n_b > 1`.
2. **Slices and response** (:func:`axial_band_spectra`): the photons of the
   node become axial slices, and the response of that node alone, weighted by
   :math:`W_{bd}`, gives its part of the spectrum. The caller adds the nodes in
   order.

See docs/muon-secondaries.md.
"""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np

from ..constants import C_VACUUM_M_PER_NS
from .packet_points import SecondaryOptics, packet_frame, radiates

if TYPE_CHECKING:
    from ..g4_source import LightElements
    from ..sources import SpectralLightElements
    from .settings import JointMuonConfig

AXIAL_BASIS_TIME_STEP_NS = .1
r"""Time grid of the axial slices, ns.

The cubic deposit turns a frequency :math:`\omega` into itself within
:math:`\tfrac{3}{128}(\omega h)^4`: 4.9e-6 at the highest frequency of the
tables, 1.2 rad/ns. The point sources take ``JointMuonConfig.ge2_tau_step_ns`` = 0.5 ns.
"""


def band_photon_field(part: SpectralLightElements, *, phase_index: float, wavelength_nm: float) -> LightElements:
    r"""Photons per nm of the radiating steps at one wavelength node (step 1).

    A step stores :math:`c_0 \ge 0` and
    :math:`c_2 = -c_0\langle\beta^{-2}\rangle \le 0`. Field 0 of the elements
    holds :math:`c_0` photons, field 2 holds :math:`-c_2`; the cone geometry is
    that of field 0 at the phase index of the node.

    Limits: at :math:`\beta = 1` the photons are
    :math:`c_0(1 - 1/n^2)/\lambda^2`; as :math:`\beta n \to 1` from above,
    :math:`-c_2 = c_0/\beta^2 \to c_0 n^2` and :math:`N \to 0`.

    Parameters
    ----------
    part : SpectralLightElements
        Steps of the packet, at least one of which radiates at the node.
    phase_index : float
        :math:`n_b`.
    wavelength_nm : float
        :math:`\lambda_b`, nm.

    Returns
    -------
    LightElements
        The radiating steps with ``photons`` :math:`N_b`, 1/nm.

    Example
    -------
    The first step of the example event has :math:`\beta = 1`. At
    :math:`n = 1.35` and :math:`\lambda = 400` nm its photons are
    :math:`c_0 (1 - 1/1.35^2)/400^2`.

    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, _ = example_muon_event()
    >>> first = event.subset(np.arange(len(event)) == 0)
    >>> field = band_photon_field(first, phase_index=1.35, wavelength_nm=400.)
    >>> expected = event.coefficient0[0] * (1 - 1 / 1.35**2) / 400.**2
    >>> bool(np.isclose(field.photons[0], expected, rtol=1e-12))
    True
    """
    emitting = part.subset(radiates(part.beta, phase_index))
    field_c0 = emitting.field(0, phase_index=float(phase_index))
    field_minus_c2 = emitting.field(2, phase_index=float(phase_index))
    photons = (field_c0.photons - field_minus_c2.photons / phase_index**2) / wavelength_nm**2
    return replace(field_c0, photons=np.ascontiguousarray(photons))


def axial_band_spectra(part: SpectralLightElements, oms: np.ndarray, optics: SecondaryOptics, *,
                       omega_per_ns: np.ndarray, config: JointMuonConfig) -> Iterator[np.ndarray]:
    r"""Spectra of a packet at the OMs, one for every node at which it radiates (step 2).

    Parameters
    ----------
    part : SpectralLightElements
        Steps of the packet.
    oms : (R,) int array
        Rows of the OMs in ``optics``.
    optics : SecondaryOptics
        OMs, water and point kernels.
    omega_per_ns : (F,) array
        Frequencies, rad/ns.
    config : JointMuonConfig
        Slice length ``ge2_z_step_m``.

    Yields
    ------
    (F, R) complex array
        Absolute-time spectrum of orders :math:`\ge 2` of one node, pe.
    """
    from ..axial_slices import compile_axial_slices
    from ..basis_response import response_two_fields

    frame = packet_frame(part, optics)
    geometry = part.field(0, phase_index=float(optics.phase_index.max()))
    bundle = optics.bundle
    for band, (wavelength_nm, phase_index) in enumerate(zip(optics.wavelength_nm, optics.phase_index)):
        if not radiates(part.beta, phase_index).any():
            continue

        # The photons of the node, put into slices along the axis.
        slices = compile_axial_slices(
            fields=band_photon_field(part, phase_index=phase_index, wavelength_nm=wavelength_nm),
            degree=int(bundle['degree']), omega_per_ns=omega_per_ns, azimuthal_degree=optics.azimuthal_degree,
            cell_m=config.ge2_z_step_m, time_step_ns=AXIAL_BASIS_TIME_STEP_NS, time_deposit='cubic', frame=frame,
            geometry_reference=geometry, stencil_center='centroid', stencil_threshold_m=0.0,
            axial_clock_ns_per_m=1 / C_VACUUM_M_PER_NS)

        # The response of the node. The second field has weight 0: N_b already holds the c_2 term.
        one = slice(band, band + 1)
        node_kernels = dict(bundle, coefficients=bundle['coefficients'][one], absorption=bundle['absorption'][one],
                            speed=bundle['speed'][one])
        yield response_two_fields(
            bundle=node_kernels, first_source=slices, second_source=slices, receivers_m=optics.positions_m[oms],
            look_directions=optics.looks[oms], alpha=optics.alpha, first_scale=np.ones(1), second_scale=np.zeros(1),
            out_scale=optics.scale[one, oms], radial_window_m=optics.radial_window_m)
