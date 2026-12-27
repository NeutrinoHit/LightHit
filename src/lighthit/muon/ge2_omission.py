r"""Which packets of orders :math:`\ge 2` may be left out at which optical modules (OMs).

Why
---
Most secondary packets give an OM far less light than its Poisson error, yet
each costs the same work as the bright ones. A cheap prediction of the charge
of every packet at every OM shows which packets can be omitted while the sum of
the omitted predictions stays within a set fraction of the predicted charge.
The prediction is an estimate: the budget holds for the predicted charge, and
the statement is recorded with the result. Omitting nothing changes the bins of
muons of 300 GeV and 1 TeV by 7.9e-5 of their Poisson error
(``JointMuonConfig.ge2_skip_epsilon``).

Notation
--------
============================  ==========================  =========================================
symbol                        name in the code            meaning, unit
============================  ==========================  =========================================
:math:`p,\ d`                 packet, OM
:math:`\widehat Q_{pd}`       ``predicted_pe``            predicted charge, pe
:math:`A_{b,k,\ell m}`        ``points.angular``          angular coefficients of point :math:`k`
:math:`\mathbf x_k`           ``points.points_m``         points of the packet, m
:math:`w_k`                   ``weight``                  light of a point,
                                                          :math:`\sum_b|A_{b,k,00}|`
:math:`\delta r`              ``spread_m``                largest distance of a point from the
                                                          centroid, m
:math:`r`                     ``distance_m``              distance of the OM from the centroid, m
:math:`r_{lo},\ r_{hi}`       ``radial_window_m``         distances covered by the point kernels, m
:math:`\epsilon`              ``ge2_skip_epsilon``        omitted fraction of the predicted charge
:math:`s`                     ``ge2_skip_safety``         safety factor of the prediction
:math:`f`                     ``ge2_skip_near_factor``    smallest :math:`r/\delta r` of a candidate
============================  ==========================  =========================================

Method
------
1. **Centroids** (:func:`packet_centroid`): the points of a packet collapse to
   :math:`\mathbf x_c = \sum_k w_k\mathbf x_k/\sum_k w_k`, with the sum of
   their angular coefficients.
2. **Candidates** (:func:`far_oms`): the centroid stands for the packet when

   .. math:: r \ge f\,\delta r

   and the packet lies wholly inside the radial window
   (:math:`r - \delta r \ge r_{lo}`, :math:`r + \delta r \le r_{hi}`) or wholly
   beyond it (:math:`r - \delta r > r_{hi}`). Other pairs are always computed.
3. **Prediction** (:func:`predicted_charge_pe`): the point kernels at zero
   frequency give the all-time charge of the centroids,
   :math:`\widehat Q_{pd} = S_{pd}(\omega = 0)`.
4. **Budget** (:func:`lighthit.muon._ge2_omission_numba.cheapest_omission`): at
   each OM the pairs that save the most work per charge are omitted, as long as

   .. math:: s\sum_{p\;\mathrm{omitted}} |\widehat Q_{pd}|
             \le \epsilon\,\Bigl|\sum_p\widehat Q_{pd}\Bigr| .

See docs/muon-secondaries.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

from ._ge2_omission_numba import PredictedPairs, cheapest_omission
from .packet_points import SecondaryOptics, packet_frame, packet_points, radiates
from .step_time import timed

if TYPE_CHECKING:
    from ..axial_source import AxisFrame
    from ..ge2_kernel_store import Ge2KernelStore
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel
    from .joint_source import JointSource
    from .muon_packets import SourcePacket
    from .point_ge2_blas import PointSource
    from .settings import JointMuonConfig

CENTROID_PAIR_BLOCK = 128
"""Packet-OM pairs per product of the prediction.

A performance setting: the block keeps per-packet float64 sums. Blocks of 32 and
512 take the same time for muons of 300 GeV and 1 TeV.
"""

STATEMENT = ('prediction-based omission, not a certificate: one centroid point per packet '
             'with summed angular coefficients at omega=0')
"""What the budget guarantees, recorded with every plan."""


@dataclass(frozen=True)
class OmissionPlan:
    """The packet-OM pairs that stay in the calculation.

    Attributes
    ----------
    keep : dict of int to (D,) bool array
        For each predicted packet, by its number, the OMs that keep it. A
        packet that is not listed is kept at every OM.
    metadata : dict
        Budget, omitted and total predicted charge per OM; empty when nothing
        may be omitted.
    """

    keep: dict[int, np.ndarray] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)

    def kept(self, number: int, oms: np.ndarray) -> np.ndarray:
        """The OMs among ``oms`` that keep packet ``number``.

        Example
        -------
        >>> plan = OmissionPlan(keep={3: np.array([True, False, True])})
        >>> plan.kept(3, np.array([1, 2])).tolist(), plan.kept(4, np.array([1, 2])).tolist()
        ([2], [1, 2])
        """
        if number not in self.keep:
            return oms
        return oms[self.keep[number][oms]]


class PacketCentroid(NamedTuple):
    """One packet collapsed to a point."""

    number: int               #: number of the packet
    source: PointSource       #: the point, with the OMs within reach of the packet
    candidate: np.ndarray     #: OMs at which the packet may be omitted, (D,), bool
    cost: float               #: points of the full source, the work saved by an omission


@timed(cpu='predict_cpu_s')
def omission_plan(kernel: TransportKernel, source: SpectralLightElements, packets: list[SourcePacket], *,
                  optics: SecondaryOptics, ge2_store: Ge2KernelStore, config: JointMuonConfig) -> OmissionPlan:
    r"""Choose the packet-OM pairs that the budget :math:`\epsilon` leaves out.

    Parameters
    ----------
    kernel : TransportKernel
        Frequency grid of the point kernels.
    source : SpectralLightElements
        All steps of the event.
    packets : list of SourcePacket
        Partition of the event; the primary is not predicted.
    optics : SecondaryOptics
        Selected OMs.
    ge2_store : Ge2KernelStore
        Point kernels at zero frequency.
    config : JointMuonConfig
        ``ge2_skip_epsilon``, ``ge2_skip_safety``, ``ge2_skip_near_factor``
        and the cells of the point sources.

    Returns
    -------
    OmissionPlan
    """
    # 1-2. One centroid per radiating packet, and the OMs far enough from it.
    centroids = packet_centroids(source, packets, optics=optics, config=config)

    # 3. The all-time charge of every centroid at every OM.
    stationary = dict(ge2_store.bundle(kernel, np.array([0])))
    predicted_pe = predicted_charge_pe(centroids, optics, stationary=stationary)

    # 4. The budget of each OM, spent on the pairs that save the most work.
    oms = len(optics.ids)
    pairs = PredictedPairs(
        charge_pe=predicted_pe,
        candidate=np.array([row.candidate for row in centroids], bool).reshape(len(centroids), oms),
        cost=np.array([row.cost for row in centroids], float))
    total_pe = predicted_pe.sum(0)
    chosen = cheapest_omission(pairs, budget_pe=config.ge2_skip_epsilon * abs(total_pe),
                               safety=float(config.ge2_skip_safety))

    keep = {row.number: ~chosen.omitted[p] for p, row in enumerate(centroids)}
    return OmissionPlan(keep=keep, metadata=dict(
        epsilon=config.ge2_skip_epsilon, safety=config.ge2_skip_safety, near_factor=config.ge2_skip_near_factor,
        predicted_packets=len(centroids), skipped_pairs=int(chosen.omitted.sum()),
        predicted_omitted_charge_pe=chosen.charge_pe.tolist(), predicted_total_charge_pe=total_pe.tolist(),
        statement=STATEMENT))


def packet_centroids(source: SpectralLightElements, packets: list[SourcePacket], *, optics: SecondaryOptics,
                     config: JointMuonConfig) -> list[PacketCentroid]:
    """Centroids of the radiating secondary packets within reach of an OM (step 1).

    A packet whose point source exceeds the memory limit has no centroid and is
    computed at every OM.

    Parameters
    ----------
    source : SpectralLightElements
        All steps of the event.
    packets : list of SourcePacket
        Partition of the event.
    optics : SecondaryOptics
        Selected OMs.
    config : JointMuonConfig
        Cells of the point sources and the near factor.

    Returns
    -------
    list of PacketCentroid
        In the order of the packets.
    """
    from .muon_packets import support_sphere

    centroids = []
    reach_m = float(optics.radial_window_m[1])
    for number, packet in enumerate(packets):
        if packet.kind == 'primary':
            continue
        part = packet.source(source)
        oms = np.flatnonzero(support_sphere(part).distance_m(optics.positions_m) <= reach_m)
        if not len(oms) or not radiates(part.beta, optics.phase_index.max()).any():
            continue
        frame = packet_frame(part, optics)
        points = packet_points(part, optics, frame=frame, config=config)
        if points is None:
            continue
        centroid = packet_centroid(number, points, oms, frame=frame, optics=optics,
                                   near_factor=config.ge2_skip_near_factor)
        if centroid is not None:
            centroids.append(centroid)
    return centroids


def packet_centroid(number: int, points: JointSource, oms: np.ndarray, *, frame: AxisFrame,
                    optics: SecondaryOptics, near_factor: float) -> PacketCentroid | None:
    r"""Collapse the points of a packet to :math:`\mathbf x_c` (step 1), None when they carry no light.

    .. math::
        w_k = \sum_b |A_{b,k,00}|, \qquad
        \mathbf x_c = \frac{\sum_k w_k\mathbf x_k}{\sum_k w_k}, \qquad
        A_{b,c,\ell m} = \sum_k A_{b,k,\ell m} .

    Parameters
    ----------
    number : int
        Number of the packet.
    points : JointSource
        Its point source.
    oms : (R,) int array
        OMs within reach of the packet.
    frame : AxisFrame
        Frame of the angular coefficients.
    optics : SecondaryOptics
        Positions of the OMs and the radial window.
    near_factor : float
        :math:`f`.

    Returns
    -------
    PacketCentroid or None
    """
    from .point_ge2_blas import PointSource

    weight = np.abs(points.angular[:, :, 0]).sum(0)
    if not weight.sum() > 0:
        return None
    centroid_m = (weight[:, None] * points.points_m).sum(0) / weight.sum()
    spread_m = float(np.linalg.norm(points.points_m - centroid_m, axis=1).max())
    distance_m = np.linalg.norm(optics.positions_m[oms] - centroid_m, axis=1)

    far = far_oms(distance_m, spread_m=spread_m, near_factor=near_factor, radial_window_m=optics.radial_window_m)
    candidate = np.zeros(len(optics.positions_m), bool)
    candidate[oms[far]] = True

    point = PointSource(frame=frame, points_m=centroid_m[None, :], angular=points.angular.sum(axis=1, keepdims=True),
                        times_ns=np.zeros(1), targets=oms)
    return PacketCentroid(number=number, source=point, candidate=candidate, cost=float(len(points.times_ns)))


def far_oms(distance_m: np.ndarray, *, spread_m: float, near_factor: float,
            radial_window_m: tuple[float, float]) -> np.ndarray:
    r"""OMs at which the centroid stands for the packet (step 2).

    The pair is a candidate when :math:`r \ge f\,\delta r` and the packet lies
    wholly inside the radial window or wholly beyond it.

    Example
    -------
    Points spread by :math:`\delta r = 1` m, window 0 to 100 m, :math:`f = 3`:
    the OM at 2 m is too near (:math:`2 < 3`), the OM at 10 m is inside, the
    window edge cuts the packet at 100 m, the OM at 200 m is beyond the window.

    >>> far_oms(np.array([2., 10., 100., 200.]), spread_m=1., near_factor=3., radial_window_m=(0., 100.))
    array([False,  True, False,  True])
    """
    low_m, high_m = radial_window_m
    inside = (distance_m - spread_m >= low_m) & (distance_m + spread_m <= high_m)
    beyond = distance_m - spread_m > high_m
    return (inside | beyond) & (distance_m >= near_factor * spread_m)


def predicted_charge_pe(centroids: list[PacketCentroid], optics: SecondaryOptics, *,
                        stationary: dict) -> np.ndarray:
    r"""All-time charge :math:`\widehat Q_{pd} = S_{pd}(\omega = 0)` of the centroids (step 3).

    Parameters
    ----------
    centroids : list of PacketCentroid
        Step 1.
    optics : SecondaryOptics
        Selected OMs.
    stationary : dict
        Point kernels at :math:`\omega = 0`.

    Returns
    -------
    (P, D) array
        pe.
    """
    from .point_ge2_blas import apply_point_spectral_blas_multi

    if not centroids:
        return np.zeros((0, len(optics.positions_m)))
    spectra = apply_point_spectral_blas_multi(
        bundle=stationary, items=[row.source for row in centroids], receivers_m=optics.positions_m, looks=optics.looks,
        alpha=optics.alpha, out_scale=optics.scale, azimuthal_degree=optics.azimuthal_degree,
        radial_window_m=optics.radial_window_m, block_size=CENTROID_PAIR_BLOCK, precision='float64', per_item=True)
    return spectra[:, 0, :].real
