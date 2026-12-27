r"""Point source of one secondary packet and the optical modules (OMs) it shines on.

Why
---
Orders :math:`\ge 2` of a secondary packet are computed from its steps
binned into cells of position, time and direction: a few points replace
thousands of steps. The full calculation (:mod:`lighthit.muon.secondary_ge2`)
and the estimate that decides which packets may be omitted
(:mod:`lighthit.muon.ge2_omission`) use the same points and the same OMs. Both
are made here.

Notation
--------
======================  =======================  =================================================
symbol                  name in the code         meaning, unit
======================  =======================  =================================================
:math:`d`               OM index                 selected OM
:math:`b`               wavelength node          node of the spectral quadrature
:math:`t_d`             ``origins_ns``           time zero of the OM, ns
:math:`W_{bd}`          ``scale``                quadrature weight times efficiency times area,
                                                 nm m\ :sup:`2`
:math:`n_b`             ``phase_index``          phase index of the medium at the node
:math:`\beta`           ``beta``                 velocity of a step divided by :math:`c`
======================  =======================  =================================================

Method
------
1. **OMs and optics** (:func:`secondary_optics`): positions, viewing
   directions, acceptance, point kernels and

   .. math:: W_{bd} = w_b\,\varepsilon(\lambda_b)\,A_d .

2. **Radiating steps** (:func:`radiates`): a step shines at node :math:`b`
   when :math:`\beta n_b > 1`.
3. **Axis** (:func:`packet_frame`): centre and axis of the light of the packet
   at the largest phase index.
4. **Points** (:func:`packet_points`): the cells of
   :func:`lighthit.muon.joint_source.compile_joint_source` in that frame. A
   packet whose cells would exceed the memory limit has no points; the caller
   takes the axial response (:mod:`lighthit.muon.axial_band`).

See docs/muon-secondaries.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from ..axial_source import AxisFrame
    from ..ge2_kernel_store import Ge2KernelStore
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel
    from .joint_source import JointSource
    from .settings import JointMuonConfig


@dataclass(frozen=True)
class SecondaryOptics:
    """Optics of the water and the selected OMs, common to all secondary packets.

    Attributes
    ----------
    ids : (D,) int array
        Detector indices of the selected OMs.
    origins_ns : (D,) array
        Time zero :math:`t_d` of each OM, ns.
    positions_m, looks : (D, 3) arrays
        OM centres, m, and unit directions that the OMs look along.
    alpha : array
        Coefficients of the angular acceptance of the OM.
    wavelength_nm, phase_index : (W,) arrays
        Wavelength nodes, nm, and the phase index :math:`n_b` there.
    scale : (W, D) array
        :math:`W_{bd}`.
    bundle : dict
        Point kernels at every node: frequencies, angular degree, coefficients.
    azimuthal_degree : int
        Largest azimuthal order of the point kernels.
    radial_window_m : (float, float)
        Distances that the point kernels cover, m.
    """

    ids: np.ndarray
    origins_ns: np.ndarray
    positions_m: np.ndarray
    looks: np.ndarray
    alpha: np.ndarray
    wavelength_nm: np.ndarray
    phase_index: np.ndarray
    scale: np.ndarray
    bundle: dict
    azimuthal_degree: int
    radial_window_m: tuple[float, float]


def secondary_optics(kernel: TransportKernel, receiver_indices: ArrayLike, time_origin_ns: ArrayLike, *,
                     ge2_store: Ge2KernelStore) -> SecondaryOptics:
    r"""Positions, directions and weights :math:`W_{bd}` of the selected OMs (step 1).

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector and wavelength quadrature.
    receiver_indices : (D,) int array
        Selected OMs.
    time_origin_ns : (D,) array
        Their time zeros, ns.
    ge2_store : Ge2KernelStore
        Point kernels of orders :math:`\ge 2`.

    Returns
    -------
    SecondaryOptics

    Example
    -------
    >>> from types import SimpleNamespace
    >>> from lighthit.direct_ring import example_kernel
    >>> store = SimpleNamespace(bundle=lambda kernel, indices: {})
    >>> optics = secondary_optics(example_kernel([[3., 0., 0.], [9., 0., 0.]]), [1], [0.], ge2_store=store)
    >>> optics.positions_m.tolist()
    [[9.0, 0.0, 0.0]]
    """
    ids = np.asarray(receiver_indices, np.int64)
    origins_ns = np.asarray(time_origin_ns, float)
    if ids.ndim != 1 or origins_ns.shape != ids.shape or not np.isfinite(origins_ns).all():
        raise ValueError('one finite local time origin per selected receiver required')
    detector, wave = kernel.detector, kernel.wavelength

    # An OM accepts light that travels against its orientation: it looks along the opposite direction.
    looks = np.ascontiguousarray(-detector.orientations[ids])

    # W_bd = w_b eps(lambda_b) A_d
    area_m2 = np.asarray(detector.effective_area_m2)[ids]
    efficiency = np.asarray(detector.spectral_weight(wave.wavelength_nm))
    scale = wave.weight_nm[:, None] * efficiency[:, None] * area_m2[None, :]

    every_frequency = np.arange(len(kernel.config.omega_per_ns))
    return SecondaryOptics(
        ids=ids, origins_ns=origins_ns, positions_m=np.ascontiguousarray(detector.positions_m[ids]), looks=looks,
        alpha=np.ascontiguousarray(kernel.acceptance()['alpha'], float), wavelength_nm=wave.wavelength_nm,
        phase_index=kernel.medium.sample(wave.wavelength_nm)['phase_index'], scale=scale,
        bundle=ge2_store.bundle(kernel, every_frequency), azimuthal_degree=kernel.config.azimuthal_degree,
        radial_window_m=kernel.config.radial_range_m)


def radiates(beta: np.ndarray, phase_index: np.ndarray | float) -> np.ndarray:
    r"""Which steps emit Cherenkov light: :math:`\beta n > 1` (step 2).

    Example
    -------
    A step at :math:`\beta = 0.8` radiates in water (:math:`n = 1.35`,
    :math:`\beta n = 1.08`) and not at :math:`n = 1.2` (:math:`\beta n = 0.96`).

    >>> radiates(np.array([.8]), 1.35), radiates(np.array([.8]), 1.2)
    (array([ True]), array([False]))
    """
    return np.asarray(beta) * np.asarray(phase_index) > 1


def packet_frame(part: SpectralLightElements, optics: SecondaryOptics) -> AxisFrame:
    """Centre and axis of the light of a packet at the largest phase index (step 3)."""
    from ..axial_source import AxisFrame

    return AxisFrame.of(part.field(0, phase_index=float(optics.phase_index.max())))


def packet_points(part: SpectralLightElements, optics: SecondaryOptics, *, frame: AxisFrame,
                  config: JointMuonConfig, bands: list[int] | None = None) -> JointSource | None:
    r"""The cells of a packet as point sources, or None above the memory limit (step 4).

    One direction cell (``mu_step = inf``) holds all directions of a point: the
    harmonic coefficients up to the degree of the kernels carry its angular
    distribution.

    Parameters
    ----------
    part : SpectralLightElements
        Steps of the packet.
    optics : SecondaryOptics
        Step 1.
    frame : AxisFrame
        Step 3.
    config : JointMuonConfig
        Cell lengths ``ge2_*_step_*``.
    bands : list of int, optional
        Wavelength nodes; every node by default.

    Returns
    -------
    JointSource or None
        Points, m, emission times, ns, and angular coefficients. None when the
        cells exceed :data:`lighthit.muon.joint_source.MAX_PAYLOAD_BYTES`.
    """
    from . import joint_source

    nodes = slice(None) if bands is None else bands
    try:
        return joint_source.compile_joint_source(
            source=part, wavelength_nm=np.asarray(optics.wavelength_nm)[nodes],
            phase_index=np.asarray(optics.phase_index)[nodes], z_step_m=config.ge2_z_step_m, mu_step=np.inf,
            tau_step_ns=config.ge2_tau_step_ns, transverse_step_m=config.ge2_transverse_step_m,
            degree=int(optics.bundle['degree']), azimuthal_degree=optics.azimuthal_degree, frame=frame)
    except joint_source.SourceTooLarge:
        return None
