r"""Scattered light of the muon's secondaries on the selected optical modules (OMs).

Why
---
Delta electrons, bremsstrahlung showers, pairs and hadronic families leave the
muon at many points, each with its own axis and clock. Their order 1 is a sum
of single rays in physical time; their orders :math:`\ge 2` come from the
frequency tables of the transport equation. Both start from the same partition
of the steps into packets and end on the same clock of each OM.

Notation
--------
======================  =========================  ===============================================
symbol                  name in the code           meaning, unit
======================  =========================  ===============================================
:math:`d`               OM index                   selected OM
:math:`t_d`             ``time_origin_ns``         time zero of the OM, ns
:math:`q_{1,d}`         ``first_charge_pe``        order-1 charge, pe
:math:`S_d(\omega)`     ``spectrum_ge2_pe``        absolute-time spectrum of orders
                                                   :math:`\ge 2`, pe
:math:`Q_{\ge2,d}`      ``ge2_charge_pe``          all-time charge of orders :math:`\ge 2`, pe
:math:`\omega`          ``omega_per_ns``           angular frequency, rad/ns
======================  =========================  ===============================================

Method
------
1. **Packets** (:func:`lighthit.muon.muon_packets.partition_muon`): the steps
   of the secondaries by family, and the optics of the selected OMs
   (:func:`lighthit.muon.packet_points.secondary_optics`).
2. **Order 1** (:func:`secondary_order1`): one grouped solve per packet, or in
   axial mode per bright shower and per piece of the muon, with the halo of
   soft electrons as one line (:mod:`lighthit.muon.halo_line`).
3. **Weak pairs** (:func:`lighthit.muon.ge2_omission.omission_plan`): the
   packet-OM pairs of orders :math:`\ge 2` that a budget leaves out.
4. **Orders >=2** (:func:`lighthit.muon.secondary_ge2.secondary_ge2`):
   :math:`S_d(\omega)` as the sum of the packets' point sources. The charge is
   the spectrum at zero frequency, :math:`Q_{\ge2,d} = S_d(0)`, which needs
   ``omega_per_ns[0] = 0``.
5. **Clock of the OM** (:func:`spectrum_bins`): the spectrum
   :math:`S_d(\omega)\,e^{-i\omega t_d}` gives the charge in the relative time
   bins.

See docs/muon-secondaries.md.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .ge2_omission import OmissionPlan, omission_plan
from .packet_points import SecondaryOptics, secondary_optics
from .prepared_fold import PreparedFold, prepared_fold
from .secondary_first import SecondaryFirst, evaluate_secondary_first
from .secondary_ge2 import SecondaryGe2, secondary_ge2
from .secondary_parts import secondary_receivers
from .settings import JointMuonConfig
from .step_time import timed

if TYPE_CHECKING:
    from ..ge2_kernel_store import Ge2KernelStore
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel
    from .halo_line import HaloLine
    from .line_light import LineOptics
    from .muon_packets import SourcePacket


@dataclass(frozen=True)
class SecondaryLight:
    r"""Order 1 and orders >=2 of the secondaries at the selected OMs.

    Attributes
    ----------
    first_charge_pe : (D,) array
        :math:`q_{1,d}`, pe.
    first_bins_pe : (D, B) array
        Order-1 charge in the relative time bins, pe.
    ge2_charge_pe : (D,) array
        :math:`Q_{\ge2,d} = S_d(0)`, pe.
    ge2_bins_pe : (D, B) array
        Charge of orders :math:`\ge 2` in the relative time bins, pe.
    metadata : dict
        Packets, settings, omitted pairs and seconds.
    spectrum_ge2_pe : (F, D) array
        :math:`S_d(\omega)`, pe.
    """

    first_charge_pe: np.ndarray
    first_bins_pe: np.ndarray
    ge2_charge_pe: np.ndarray
    ge2_bins_pe: np.ndarray
    metadata: dict
    spectrum_ge2_pe: np.ndarray


@timed(wall='wall_s', cpu='cpu_s')
def secondary_joint_transport(
    kernel: TransportKernel, source: SpectralLightElements, ancestry: dict,
    receiver_indices: ArrayLike, *, time_origin_ns: ArrayLike, ge2_store: Ge2KernelStore,
    config: JointMuonConfig | None = None, progress: Callable | None = None,
    ge2_fold_directory: str | Path | None = None,
) -> SecondaryLight:
    r"""Transport every secondary family and read it on the OM clocks.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector and readout.
    source : SpectralLightElements
        All event steps, including the primary that defines the axial frame.
    ancestry : dict
        Family roots and the family of every step.
    receiver_indices, time_origin_ns : (D,) arrays
        Selected OMs and their time zeros, ns.
    ge2_store : Ge2KernelStore
        Point kernels of orders :math:`\ge 2`.
    config : JointMuonConfig, optional
        Defaults to order 1 per packet and point sources for orders :math:`\ge 2`.
    progress : callable, optional
        Receives stage names and work counts.
    ge2_fold_directory : str or Path, optional
        Prepared band fold of the point kernels.

    Returns
    -------
    SecondaryLight

    Example
    -------
    A primary-only event has zero secondary charge, even on selected OMs.

    >>> from dataclasses import replace
    >>> from types import SimpleNamespace
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> event, ancestry = example_muon_event()
    >>> primary = event.uid == 1
    >>> ancestry = dict(ancestry, element_family=ancestry['element_family'][primary])
    >>> kernel = example_kernel([[3., 0., 0.]])
    >>> kernel.config = replace(kernel.config, omega_per_ns=np.array([0., .1]))
    >>> store = SimpleNamespace(bundle=lambda kernel, indices: {})
    >>> result = secondary_joint_transport(
    ...     kernel=kernel, source=event.subset(primary), ancestry=ancestry,
    ...     receiver_indices=[0], time_origin_ns=[0.], ge2_store=store,
    ...     config=JointMuonConfig(primary_uid=1, ge2_skip_epsilon=0.))
    >>> result.ge2_charge_pe.tolist()
    [0.0]
    """
    from .muon_packets import partition_muon

    config = config or JointMuonConfig()
    progress = progress or no_progress
    require_zero_frequency(kernel)

    # 1. The packets of the secondaries and the optics of the selected OMs.
    packets = partition_muon(source, ancestry, primary_uid=config.primary_uid, config=config.packet_config)
    optics = secondary_optics(kernel, receiver_indices, time_origin_ns, ge2_store=ge2_store)

    # 2. Order 1 in physical time, on the clocks of the OMs.
    first = secondary_order1(kernel, source, packets, optics=optics, config=config, progress=progress)

    # 3. Weak packet-OM pairs of orders >=2, within a budget on the predicted charge.
    plan = OmissionPlan()
    if config.ge2_skip_epsilon > 0:
        plan = omission_plan(kernel, source, packets, optics=optics, ge2_store=ge2_store, config=config)

    # 4. Spectrum of orders >=2; its zero frequency is the charge.
    fold = usable_fold(kernel, ge2_fold_directory, optics.bundle, config=config)
    multiple = secondary_ge2(kernel, source, packets, optics=optics, fold=fold, plan=plan, config=config,
                             progress=progress)

    # 5. The same light in the time bins of the OMs.
    ge2_bins_pe = spectrum_bins(kernel, multiple.spectrum_pe, optics.origins_ns)

    return SecondaryLight(first_charge_pe=first.charge_pe, first_bins_pe=first.bins_pe,
                          ge2_charge_pe=multiple.spectrum_pe[0].real, ge2_bins_pe=ge2_bins_pe,
                          spectrum_ge2_pe=multiple.spectrum_pe,
                          metadata=secondary_record(config, first=first, plan=plan, fold=fold, multiple=multiple))


def no_progress(stage: str, counts: dict) -> None:
    """The progress callback of a call without one: it reports nothing."""


def require_zero_frequency(kernel: TransportKernel) -> None:
    r"""Refuse a frequency grid whose first node is not zero.

    The all-time charge of orders :math:`\ge 2` is the first row of the
    spectrum, :math:`Q_{\ge 2,d} = S_d(\omega = 0)`.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> require_zero_frequency(SimpleNamespace(config=SimpleNamespace(omega_per_ns=np.array([0., .1]))))
    >>> require_zero_frequency(SimpleNamespace(config=SimpleNamespace(omega_per_ns=np.array([.1, .2]))))
    Traceback (most recent call last):
    ...
    ValueError: omega_per_ns[0] must be 0: Q_{>=2} = S(omega = 0)
    """
    if kernel.config.omega_per_ns[0] != 0:
        raise ValueError('omega_per_ns[0] must be 0: Q_{>=2} = S(omega = 0)')


def secondary_order1(kernel: TransportKernel, source: SpectralLightElements, packets: list[SourcePacket], *,
                     optics: SecondaryOptics, config: JointMuonConfig, progress: Callable) -> SecondaryFirst:
    """Order 1 of the secondaries, per packet or along the muon (step 2).

    With ``first_source='packets'`` every packet has its own grouped solve and
    weak packet-OM pairs are left out under a certified bound. With ``'axial'``
    the showers and general packets from ``first_axial_family_GeV`` keep their
    own solve, the families below ``first_halo_GeV`` shine as one line, and all
    other steps are grouped into pieces of ``first_axial_m`` along the muon.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector and time bins.
    source : SpectralLightElements
        All steps of the event.
    packets : list of SourcePacket
        Step 1.
    optics : SecondaryOptics
        Selected OMs (``ids``, ``origins_ns``).
    config : JointMuonConfig
        The ``first_*`` settings and ``prompt_radius_m``.
    progress : callable
        Receives stage names and work counts.

    Returns
    -------
    SecondaryFirst
    """
    from .halo_line import compile_halo_line, halo_steps
    from .line_light import LineOptics
    from .muon_packets import axial_packets

    # The sources of the grouped solves, and the steps of the line.
    skip_epsilon = config.first_skip_epsilon
    halo = np.empty(0, int)
    if config.first_source == 'axial':
        skip_epsilon = 0.
        halo = halo_steps(packets, config.first_halo_GeV)
        packets = axial_packets(source, packets, primary_uid=config.primary_uid, length_m=config.first_axial_m,
                                family_GeV=config.first_axial_family_GeV, left_out=halo)

    first = evaluate_secondary_first(
        kernel=kernel, full_source=source, packets=packets, receiver_indices=optics.ids,
        time_origin_ns=optics.origins_ns, radius_m=config.prompt_radius_m, progress=progress,
        skip_epsilon=skip_epsilon, skip_seed_fraction=config.first_skip_seed_fraction,
        fuse_bands=config.first_fuse_bands, config=config.first_prompt)
    first.metadata['first_source'] = config.first_source
    if not len(halo):
        return first

    # The halo of soft electrons as one line; None when none of its steps radiates.
    line_optics = LineOptics.of(kernel)
    line = compile_halo_line(source, halo, primary_uid=config.primary_uid, tables=line_optics.tables)
    if line is None:
        return first
    light = halo_order1(kernel, line, line_optics, optics=optics, config=config)
    first.metadata['halo_line'] = dict(light.metadata, elements=len(halo))
    return first._replace(charge_pe=first.charge_pe + light.charge_pe, bins_pe=first.bins_pe + light.bins_pe)


@timed(wall='wall_s', cpu='cpu_s')
def halo_order1(kernel: TransportKernel, line: HaloLine, line_optics: LineOptics, *, optics: SecondaryOptics,
                config: JointMuonConfig) -> SecondaryFirst:
    """Order 1 of the soft electromagnetic families as one line along the muon (step 2)."""
    from .halo_line import line_order1

    receivers = secondary_receivers(kernel, optics.ids, optics.origins_ns)
    light = line_order1(line, receivers, line_optics, reach_m=config.prompt_radius_m)
    return SecondaryFirst(light.charge_pe, light.bins_pe, metadata=dict(
        energy_GeV=config.first_halo_GeV, charge_pe=float(light.charge_pe.sum())))


def usable_fold(kernel: TransportKernel, directory: str | Path | None, bundle: dict, *,
                config: JointMuonConfig) -> PreparedFold:
    """The prepared band fold when the settings ask for it and it fits the kernels (step 4).

    Only queues of point sources in the precision of the stored kernels use a
    fold.

    Example
    -------
    >>> usable_fold(None, None, {}, config=JointMuonConfig(ge2_fold=False)).reason is None
    True
    >>> usable_fold(None, None, {}, config=JointMuonConfig(ge2_fold=True)).reason
    'no prepared band fold'
    """
    if not (config.ge2_fold and config.ge2_backend == 'joint' and config.ge2_batch_points):
        return PreparedFold()
    fold = prepared_fold(kernel, directory, bundle)
    if fold.bundle is not None and config.ge2_blas_precision == 'float32':
        if np.asarray(fold.bundle['coefficients']).dtype != np.complex64:
            return PreparedFold(reason='folded coefficients are not complex64')
    return fold


def spectrum_bins(kernel: TransportKernel, spectrum_pe: np.ndarray, origins_ns: np.ndarray) -> np.ndarray:
    r"""Charge of orders :math:`\ge 2` in the relative time bins of every OM (step 5).

    :math:`S_d(\omega)\,e^{-i\omega t_d}` is the spectrum on the clock of the
    OM. When the readout frequencies differ from those of the tables it is
    resampled by a cubic spline in :math:`\omega`;
    :func:`lighthit.readout.inverse_bins` integrates it over the bins.

    Parameters
    ----------
    kernel : TransportKernel
        Frequencies, readout frequencies and time edges.
    spectrum_pe : (F, D) complex array
        :math:`S_d(\omega)`, pe.
    origins_ns : (D,) array
        :math:`t_d`, ns.

    Returns
    -------
    (D, B) array
        pe.
    """
    from scipy.interpolate import CubicSpline

    from ..readout import inverse_bins

    omega_per_ns = kernel.config.omega_per_ns
    readout_per_ns = kernel.config.readout_omega_per_ns
    readout_per_ns = omega_per_ns if readout_per_ns is None else np.asarray(readout_per_ns)
    relative = spectrum_pe * np.exp(-1j * omega_per_ns[:, None] * origins_ns[None, :])
    if not np.array_equal(readout_per_ns, omega_per_ns):
        relative = CubicSpline(omega_per_ns, relative, axis=0)(readout_per_ns)
    return inverse_bins(readout_per_ns, relative, np.asarray(kernel.config.relative_time_edges_ns))


def secondary_record(config: JointMuonConfig, *, first: SecondaryFirst, plan: OmissionPlan, fold: PreparedFold,
                     multiple: SecondaryGe2) -> dict:
    """Metadata of the secondaries: packets, settings, fold and omitted pairs."""
    fold_record = dict(unused=fold.reason)
    if fold.fold is not None:
        fold_record = dict(bands=list(fold.fold.bands), points=multiple.folded.applied_points,
                           tolerance=config.ge2_fold_tolerance)
    record = dict(
        packets=multiple.packets, orders=[1, '>=2'], scope='all secondary families on supplied receivers',
        waveform_scope=('orders >=2 are sampled on the frequency grid of the RTE tables and inverted on the '
                        'readout bins; order 1 is computed directly in physical time'),
        prompt_radius_m=config.prompt_radius_m, first_metadata=first.metadata,
        ge2_batched_apply_cpu_s=multiple.full.seconds['apply_cpu_s'] + multiple.folded.seconds['apply_cpu_s'],
        ge2_batch_points=config.ge2_batch_points, ge2_blas_precision=config.ge2_blas_precision, ge2_fold=fold_record)
    if plan.metadata:
        record['ge2_skip'] = plan.metadata
    return record
