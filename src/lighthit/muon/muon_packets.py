r"""Packets of a muon event: its steps grouped by ancestry, every step exactly once.

Why
---
A muon of 200 GeV crossing 110 m of water leaves 22 954 charged steps in
Geant4 (the muon of ``notebooks/muon_secondaries.ipynb``, which prints
these numbers; the command is in ``docs/muon-secondaries.md``), and most of them
are not the muon's own: 4289 are its steps, 18 665 belong to 3872 families
of secondaries (delta electrons, the showers of its bremsstrahlung photons
and pairs, hadronic and decay products). Here they become 42 packets: the
primary, 19 quasi-showers and 22 groups of soft electrons. Order 1 and order
:math:`\ge 2` of the secondaries are computed per group of steps: a group
must be compact in space and time, so that its support sphere selects the
OMs it can reach (:mod:`lighthit.muon.secondary_first`) and its emission
cells stay close (:mod:`lighthit.muon.joint_source`). This module forms the
groups, the *packets*, from the ancestry of the steps: a packet is a set of
original steps, with their own positions, directions, velocities, clocks
and light. Nothing is replaced: a packet is neither an isotropic flash nor a
mean shower.

Notation
--------
=========================  =====================================  ======
symbol                     name in the code                       unit
=========================  =====================================  ======
:math:`i`                  a step of the event                    --
:math:`c_{0,i}`            ``coefficient0``                       ph nm
:math:`\hat u_i`           ``direction``                          1
:math:`\mathbf m_i`        midpoint of the step, ``midpoints_m``  m
:math:`t_i`                midpoint time,                         ns
                           :math:`(t_{start} + t_{end})/2`
:math:`\hat a`             axis of the muon, ``MuonAxis.axis``    1
:math:`\mathbf x_0,\ t_0`  start and start time of the muon's     m, ns
                           first step, ``MuonAxis.origin_m``,
                           ``MuonAxis.start_ns``
:math:`z_i`                :math:`(\mathbf m_i - \mathbf x_0)     m
                           \cdot\hat a`
:math:`f`                  family: the daughter of the muon a     --
                           step descends from
                           (``element_family``)
:math:`\mathbf x_f,\ t_f`  start and start time of the root       m, ns
                           :math:`f`
:math:`E_f`                total energy of the root               GeV
:math:`d_i`                delay of a step after the light cone   ns
                           of its root
:math:`E_s`                ``shower_energy_GeV``                  GeV
:math:`\Delta t_p`         ``prompt_delay_ns``                    ns
:math:`\Delta t_l`         ``late_cell_ns``                       ns
:math:`\Delta z`           ``soft_cell_m``                        m
=========================  =====================================  ======

Method
------
:func:`partition_muon` reads as these steps.

1. **Axis** (:func:`muon_axis`): the light-weighted mean direction of the
   muon's own steps and the start of its first step,

   .. math::
       \hat a = \frac{\sum_{i \in \mu} c_{0,i}\,\hat u_i}
                     {\lvert\sum_{i \in \mu} c_{0,i}\,\hat u_i\rvert},
       \qquad z_i = (\mathbf m_i - \mathbf x_0)\cdot\hat a .

   The muon's own steps are packet ``"primary"``.
2. **Families**: every other step is taken with its family :math:`f`; a
   family that is not in the ancestry table (or :math:`f < 0`) is one packet
   ``"unknown"``.
3. **Delays** (:func:`family_delays`): the time of a step after the light
   cone of its root,

   .. math::
       d_i = t_i - t_f - \frac{\lvert\mathbf m_i - \mathbf x_f\rvert}{c} .

   Light of a step with :math:`d_i > \Delta t_p` (a decay, a neutron capture,
   a slow hadron) does not belong to the prompt shower of the family: these
   steps form packets ``"late"`` of the family, one per cell
   :math:`\lfloor d_i/\Delta t_l\rfloor`. Delayed light is kept, never
   discarded.
4. **Kind of a family** (:func:`family_kind`): a root that is an electron,
   a positron or a photon (:math:`\lvert\mathrm{pdg}\rvert = 11` or 22) and not
   made by a nuclear process is electromagnetic. An electromagnetic family
   with :math:`E_f \ge E_s` is a compact quasi-shower, one packet
   ``"shower"``; a softer one is a delta electron (or a soft photon) and goes
   to step 5; any other family (hadrons, muons, nuclear products) is one
   packet ``"general"``.
5. **Soft groups** (:func:`soft_groups`): the prompt steps of the soft
   families are grouped along the muon by the cell of their position and of
   their delay after the front of the muon,

   .. math::
       \Big(\Big\lfloor\frac{z_i}{\Delta z}\Big\rfloor,\
            \Big\lfloor\frac{t_i - t_0 - z_i/c}{\Delta t_l}\Big\rfloor\Big),

   one packet ``"soft"`` per occupied cell. The delay keeps a delayed step
   out of the front of the halo that moves with the muon. A family is born
   late (:func:`born_after_front`) when its root starts more than
   :math:`\Delta t_p` after the front,

   .. math::
       t_f - t_0 - \frac{(\mathbf x_f - \mathbf x_0)\cdot\hat a}{c} > \Delta t_p ,

   as the electron of a stopped muon does, microseconds later. Its steps form
   soft packets of their own, marked ``born_late``: they belong to the event,
   but not to the halo that moves with the muon.
6. **Check**: every step of the event is in exactly one packet.

The grouping changes no source value; the accuracy of a packet's light is
that of the solver applied to it. The four scales :math:`E_s, \Delta t_p,
\Delta t_l, \Delta z` (:class:`PacketConfig`) are settings, not
measurements: ``docs/muon-secondaries.md``, "Numbers to measure".

For order 1 the route regroups the packets (:func:`axial_packets`): the
shower and general packets whose root has at least ``family_GeV`` stay, all
other secondary steps are cut into pieces of ``length_m`` along the axis
(:func:`axial_pieces`). Docs: ``docs/muon-secondaries.md``.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..constants import C_VACUUM_M_PER_NS, FRANK_TAMM_PREFACTOR_NM_PER_M
from ..sources import SpectralLightElements

__all__ = ["PacketConfig", "SourcePacket", "MuonAxis", "SupportSphere", "muon_axis", "family_delays",
           "born_after_front", "family_kind", "soft_groups", "partition_muon", "axial_pieces", "axial_packets",
           "support_sphere", "example_muon_event"]

#: Smallest norm of the light-weighted mean direction
#: :math:`\sum_i c_{0,i}\hat u_i / \sum_i c_{0,i}` of the muon's steps,
#: a number between 0 and 1. For steps within an angle :math:`\alpha` of
#: their mean it is at least :math:`\cos\alpha`
#: (:math:`1 - 10^{-5}` at :math:`\alpha` = 4.5 mrad). The value only refuses
#: steps that cancel, where the axis would be round-off; it is not a
#: measurement.
SMALLEST_AXIS_NORM = 1e-12


@dataclass(frozen=True)
class PacketConfig:
    """Scales of the partition of a muon event (steps 3-5 of the module docstring).

    None of them is measured yet (``docs/muon-secondaries.md``, "Numbers to
    measure"); the values are those of the route since it was introduced.
    Each is measured on order 1 of a Geant4 muon by
    ``python scripts/muon_secondaries_settings.py --vary <field> --values ...``
    (``--energy 0.3`` for the two delays: a stopping muon and its decay).
    """
    #: :math:`E_s`, GeV: an electromagnetic family whose root has at least
    #: this total energy is one quasi-shower packet; below it its steps join
    #: the soft groups. The same value as ``soft_family_GeV`` of
    #: :class:`lighthit.streamed.StreamPlan`, so that the soft halo of a
    #: streamed muon is the soft groups of this partition.
    shower_energy_GeV: float = 0.1
    #: :math:`\Delta z`, m: length of a soft group along the muon.
    soft_cell_m: float = 5.0
    #: :math:`\Delta t_p`, ns: a step later than this after the light cone of
    #: its root goes to a late packet; a family whose root is born later than
    #: this after the front of the muon is ``born_late``.
    prompt_delay_ns: float = 10.0
    #: :math:`\Delta t_l`, ns: width of a late packet in delay and of a soft
    #: group in time after the front.
    late_cell_ns: float = 20.0

    def __post_init__(self):
        scales = (self.shower_energy_GeV, self.soft_cell_m, self.prompt_delay_ns, self.late_cell_ns)
        if not np.isfinite(scales).all() or min(scales) <= 0:
            raise ValueError("partition scales must be finite and positive")


@dataclass(frozen=True)
class SourcePacket:
    """The steps of one packet, with its kind and family.

    Attributes
    ----------
    kind : str
        ``"primary"``, ``"shower"``, ``"general"``, ``"late"``, ``"soft"``,
        ``"unknown"`` (:func:`partition_muon`) or ``"axial"``
        (:func:`axial_pieces`).
    indices : (K,) int array
        The steps of the packet in the event.
    family_uid : int or None
        Its family :math:`f` (the muon's uid for the primary); None for soft
        and axial packets, which mix families.
    root_energy_GeV : float or None
        :math:`E_f` of shower, general and late packets, GeV.
    born_late : bool
        The roots of its families start more than :math:`\\Delta t_p` after
        the front of the muon (step 5).
    """
    kind: str
    indices: np.ndarray
    family_uid: int | None = None
    root_energy_GeV: float | None = None
    born_late: bool = False

    def source(self, elements: SpectralLightElements) -> SpectralLightElements:
        """The steps of the packet, in their order in the event.

        Parameters
        ----------
        elements : lighthit.sources.SpectralLightElements
            All steps of the event.

        Returns
        -------
        lighthit.sources.SpectralLightElements
            The steps ``sorted(indices)``, with their direction spread
            (``direction_kappa``) when the event has one.

        Example
        -------
        >>> event, _ = example_muon_event()
        >>> SourcePacket("shower", np.array([6, 5])).source(event).row_index.tolist()
        [5, 6]
        """
        indices = np.sort(self.indices)
        names = ("start_m", "direction", "length_m", "coefficient0", "coefficient2",
                 "beta", "start_ns", "end_ns", "row_index", "uid")
        if elements.direction_kappa is not None:
            names += ("direction_kappa",)
        return replace(elements, **{name: getattr(elements, name)[indices] for name in names})


@dataclass(frozen=True)
class MuonAxis:
    r"""Axis of the muon (step 1).

    Attributes
    ----------
    axis : (3,) array
        :math:`\hat a`, unit.
    origin_m : (3,) array
        :math:`\mathbf x_0`, start of the muon's first step, m.
    start_ns : float
        :math:`t_0`, its start time, ns.
    primary : (N,) bool array
        The muon's own steps among the steps of the event.
    """
    axis: np.ndarray
    origin_m: np.ndarray
    start_ns: float
    primary: np.ndarray

    def z_m(self, points_m: np.ndarray) -> np.ndarray:
        r""":math:`z = (\mathbf p - \mathbf x_0)\cdot\hat a` of points ``(K, 3)``, m."""
        return (points_m - self.origin_m) @ self.axis


@dataclass(frozen=True)
class SupportSphere:
    r"""The sphere of the box around the chords of a set of steps.

    Attributes
    ----------
    centre_m : (3,) array
        Centre of the axis-aligned box of the starts and ends of the chords, m.
    radius_m : float
        Largest distance of a start or end from the centre, m.
    """
    centre_m: np.ndarray
    radius_m: float

    def distance_m(self, positions_m: np.ndarray) -> np.ndarray:
        """Distance of points ``(J, 3)`` from the sphere (negative inside), m."""
        return np.linalg.norm(positions_m - self.centre_m, axis=1) - self.radius_m


def support_sphere(elements: SpectralLightElements) -> SupportSphere:
    r"""Support sphere of a set of steps: every point of every chord lies inside.

    With :math:`\mathbf e_i = \mathbf x_i + \ell_i\hat u_i` the end of chord
    :math:`i`, the centre is the middle of the box of all starts and ends and
    the radius the largest :math:`\lvert\mathbf x_i - \mathbf c\rvert,
    \lvert\mathbf e_i - \mathbf c\rvert`. A chord is the segment between its
    two ends, which lie in the (convex) ball, so the chord does too.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        At least one step.

    Returns
    -------
    SupportSphere

    Example
    -------
    >>> event, _ = example_muon_event()
    >>> sphere = support_sphere(event.subset(event.uid == 1))
    >>> sphere.centre_m.tolist(), round(float(sphere.radius_m), 3)
    ([0.0, 0.0, 5.0], 5.0)
    """
    ends = elements.start_m + elements.length_m[:, None] * elements.direction
    centre = .5 * (np.minimum(elements.start_m.min(0), ends.min(0))
                   + np.maximum(elements.start_m.max(0), ends.max(0)))
    radius = max(np.linalg.norm(elements.start_m - centre, axis=1).max(),
                 np.linalg.norm(ends - centre, axis=1).max())
    return SupportSphere(centre_m=centre, radius_m=radius)


# ---------------------------------------------------------------------------
# Steps of the partition
# ---------------------------------------------------------------------------

def muon_axis(elements: SpectralLightElements, primary_uid: int) -> MuonAxis:
    r"""Axis of the muon from its own steps (step 1).

    .. math::
        \hat a = \frac{\sum_{i \in \mu} c_{0,i}\,\hat u_i}
                      {\lvert\sum_{i \in \mu} c_{0,i}\,\hat u_i\rvert} ,

    :math:`\mathbf x_0, t_0` the start of the first step of the muon in the
    order of the event.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        All steps of the event.
    primary_uid : int
        ``uid`` of the muon's own steps.

    Returns
    -------
    MuonAxis

    Notes
    -----
    Raises ``ValueError`` when the muon has no step, no light or no mean
    direction (:data:`SMALLEST_AXIS_NORM`).

    Example
    -------
    >>> event, _ = example_muon_event()
    >>> muon = muon_axis(event, 1)
    >>> muon.axis.tolist(), muon.origin_m.tolist(), int(muon.primary.sum())
    ([0.0, 0.0, 1.0], [0.0, 0.0, 0.0], 5)
    """
    primary = np.asarray(elements.uid) == primary_uid
    if not np.any(primary):
        raise ValueError("the selected primary does not emit in this source")
    first = int(np.flatnonzero(primary)[0])
    if elements.coefficient0[primary].sum() <= 0:
        raise ValueError("the selected primary must have positive light yield")
    axis = np.average(elements.direction[primary], axis=0, weights=elements.coefficient0[primary])
    if np.linalg.norm(axis) < SMALLEST_AXIS_NORM:
        raise ValueError("the selected primary has no well-defined mean direction")
    axis /= np.linalg.norm(axis)
    return MuonAxis(axis=axis, origin_m=elements.start_m[first], start_ns=float(elements.start_ns[first]),
                    primary=primary)


def family_delays(midpoints_m: np.ndarray, midpoint_ns: np.ndarray, *, root_start_m: np.ndarray,
                  root_start_ns: float) -> np.ndarray:
    r"""Delay of steps after the light cone of their root (step 3).

    .. math::
        d_i = t_i - t_f - \frac{\lvert\mathbf m_i - \mathbf x_f\rvert}{c} .

    Light from a step reached by a signal from the root at the speed of
    light in vacuum has :math:`d_i \ge 0`; a prompt shower has :math:`d_i` of
    a few ns, a decay or a neutron capture much more.

    Parameters
    ----------
    midpoints_m : (K, 3) array
        :math:`\mathbf m_i`, m.
    midpoint_ns : (K,) array
        :math:`t_i`, ns.
    root_start_m : (3,) array
        :math:`\mathbf x_f`, m.
    root_start_ns : float
        :math:`t_f`, ns.

    Returns
    -------
    (K,) array
        :math:`d_i`, ns.

    Example
    -------
    A step 3 m from its root, 20 ns after it:

    >>> d = family_delays(np.array([[0.0, 0.0, 3.0]]), np.array([20.0]),
    ...                   root_start_m=np.zeros(3), root_start_ns=0.0)
    >>> round(float(d[0]), 3)
    9.993
    """
    distance = np.linalg.norm(midpoints_m - root_start_m, axis=1)
    return midpoint_ns - float(root_start_ns) - distance / C_VACUUM_M_PER_NS


def born_after_front(muon: MuonAxis, *, root_start_m: np.ndarray, root_start_ns: float) -> float:
    r"""Birth of a root after the front of the muon (step 5).

    .. math::
        t_f - t_0 - \frac{(\mathbf x_f - \mathbf x_0)\cdot\hat a}{c} .

    Parameters
    ----------
    muon : MuonAxis
        :math:`\hat a, \mathbf x_0, t_0`.
    root_start_m : (3,) array
        :math:`\mathbf x_f`, m.
    root_start_ns : float
        :math:`t_f`, ns.

    Returns
    -------
    float
        Delay of the birth, ns; about 0 for a delta electron of a fast muon.

    Example
    -------
    An electron from the decay of a muon that stopped after 3 m, 2000 ns later:

    >>> muon = MuonAxis(axis=np.array([0.0, 0.0, 1.0]), origin_m=np.zeros(3), start_ns=0.0, primary=np.zeros(0, bool))
    >>> stop_ns = 3.0 / C_VACUUM_M_PER_NS
    >>> delay = born_after_front(muon, root_start_m=np.array([0.0, 0.0, 3.0]), root_start_ns=stop_ns + 2000.0)
    >>> round(delay, 6)
    2000.0
    """
    front_ns = muon.start_ns + float(muon.z_m(np.asarray(root_start_m, float))) / C_VACUUM_M_PER_NS
    return float(root_start_ns) - front_ns


def family_kind(*, pdgid: int, energy_GeV: float, creator: str, config: PacketConfig) -> str:
    r"""Kind of the prompt packet of a family from its root (step 4).

    Electromagnetic: :math:`\lvert\mathrm{pdg}\rvert \in \{11, 22\}` and a
    creator process whose name holds no ``"nucl"``.

    Parameters
    ----------
    pdgid : int
        PDG code of the root.
    energy_GeV : float
        :math:`E_f`, total energy of the root, GeV.
    creator : str
        Geant4 process that made the root (``""`` if not known).
    config : PacketConfig
        :math:`E_s`.

    Returns
    -------
    str
        ``"shower"`` (electromagnetic, :math:`E_f \ge E_s`), ``"soft"``
        (electromagnetic, below) or ``"general"``.

    Example
    -------
    >>> roots = [(11, 2.0, "muIoni"), (11, 0.01, "muIoni"), (22, 2.0, "nCapture"), (2112, 2.0, "")]
    >>> [family_kind(pdgid=p, energy_GeV=e, creator=c, config=PacketConfig()) for p, e, c in roots]
    ['shower', 'soft', 'shower', 'general']
    """
    electromagnetic = (abs(pdgid) == 11 or pdgid == 22) and "nucl" not in creator.lower()
    if electromagnetic and energy_GeV >= config.shower_energy_GeV:
        return "shower"
    return "soft" if electromagnetic else "general"


def soft_groups(soft: np.ndarray, *, z_m: np.ndarray, midpoint_ns: np.ndarray, muon: MuonAxis,
                config: PacketConfig, born_late: bool = False) -> list[SourcePacket]:
    r"""The soft steps in cells along the muon and after its front (step 5).

    .. math::
        \Big(\Big\lfloor\frac{z_i}{\Delta z}\Big\rfloor,\
             \Big\lfloor\frac{t_i - (t_0 + z_i/c)}{\Delta t_l}\Big\rfloor\Big) ,

    :math:`t_0 + z_i/c` the time of the front of the muon at :math:`z_i`.

    Parameters
    ----------
    soft : (K,) int array
        The soft steps in the event.
    z_m : (K,) array
        Their :math:`z_i`, m.
    midpoint_ns : (K,) array
        Their :math:`t_i`, ns.
    muon : MuonAxis
        :math:`t_0`.
    config : PacketConfig
        :math:`\Delta z, \Delta t_l`.
    born_late : bool
        Mark of the packets.

    Returns
    -------
    list of SourcePacket
        One ``"soft"`` packet per occupied cell, cells in increasing
        :math:`(z, t)` order, steps in the order of ``soft``.

    Example
    -------
    Two steps in the first 5 m, one at 7 m:

    >>> muon = MuonAxis(axis=np.array([0.0, 0.0, 1.0]), origin_m=np.zeros(3), start_ns=0.0, primary=np.zeros(0, bool))
    >>> z = np.array([1.0, 7.0, 2.0])
    >>> groups = soft_groups(np.array([10, 11, 12]), z_m=z, midpoint_ns=z / C_VACUUM_M_PER_NS, muon=muon,
    ...                      config=PacketConfig())
    >>> [g.indices.tolist() for g in groups]
    [[10, 12], [11]]
    """
    front_ns = muon.start_ns + z_m / C_VACUUM_M_PER_NS
    keys = np.stack((np.floor(z_m / config.soft_cell_m),
                     np.floor((midpoint_ns - front_ns) / config.late_cell_ns)), axis=1).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    return [SourcePacket("soft", soft[inverse == group], born_late=born_late)
            for group in range(int(inverse.max()) + 1)]


# ---------------------------------------------------------------------------
# The partition
# ---------------------------------------------------------------------------

def partition_muon(elements: SpectralLightElements, ancestry: dict, *, primary_uid: int = 0,
                   config: PacketConfig = PacketConfig()) -> list[SourcePacket]:
    r"""Packets of a muon event, every step in exactly one (steps 1-6 of the module docstring).

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        All steps of the event: the muon's own (``uid == primary_uid``) and
        those of its secondaries.
    ancestry : dict
        The roots of the families, arrays ``uid``, ``pdgid``, ``energy_GeV``
        (total), ``start_m`` (R, 3), ``start_ns`` and optionally ``creator``
        (:func:`lighthit.streamed.particle_ancestry`), and ``element_family``
        (N,): the family of every step.
    primary_uid : int
        ``uid`` of the muon's steps; 0 is the muon of the data bundle's
        events, lighthit-g4 numbers its first primary 1.
    config : PacketConfig
        The scales of the partition.

    Returns
    -------
    list of SourcePacket
        The primary first, then per family in increasing ``family_uid``
        its late packets (increasing delay) and its prompt packet (unknown,
        shower or general), then the soft groups, those born late last.

    Example
    -------
    The example event: a muon of 5 steps, a shower family of 3 steps with a
    late step, two soft electrons:

    >>> event, ancestry = example_muon_event()
    >>> packets = partition_muon(event, ancestry, primary_uid=1)
    >>> [(p.kind, p.indices.tolist()) for p in packets]
    [('primary', [0, 1, 2, 3, 4]), ('late', [8]), ('shower', [5, 6, 7]), ('soft', [9]), ('soft', [10])]
    """
    family = np.asarray(ancestry["element_family"], np.int64)
    if family.shape != (len(elements),):
        raise ValueError("element_family must align with the complete source")

    # 1. axis of the muon; its steps are the primary packet
    muon = muon_axis(elements, primary_uid)
    packets = [SourcePacket("primary", np.flatnonzero(muon.primary), int(primary_uid))]
    midpoints = elements.midpoints_m
    z = muon.z_m(midpoints)
    midpoint_ns = .5 * (elements.start_ns + elements.end_ns)

    # 2. the other steps family by family
    root_row = {int(uid): row for row, uid in enumerate(ancestry["uid"])}
    creators = np.asarray(ancestry.get("creator", np.full(len(root_row), "")))
    secondary = np.flatnonzero(~muon.primary)
    order = secondary[np.argsort(family[secondary], kind="stable")]
    families, starts = np.unique(family[order], return_index=True)
    ends = np.r_[starts[1:], len(order)]
    soft = {False: [], True: []}    # steps of the soft families by "born late"
    for family_uid, lo, hi in zip(families, starts, ends):
        indices = order[lo:hi]
        if family_uid < 0 or int(family_uid) not in root_row:
            packets.append(SourcePacket("unknown", indices, int(family_uid)))
            continue
        row = root_row[int(family_uid)]
        energy = float(ancestry["energy_GeV"][row])
        root = dict(root_start_m=ancestry["start_m"][row], root_start_ns=float(ancestry["start_ns"][row]))
        born_late = born_after_front(muon, **root) > config.prompt_delay_ns    # used in step 5

        # 3. late steps: one packet per cell of the delay d_i > Delta t_p
        delay = family_delays(midpoints[indices], midpoint_ns[indices], **root)
        late = delay > config.prompt_delay_ns
        late_cell = np.floor(delay[late] / config.late_cell_ns).astype(np.int64)
        for cell in np.unique(late_cell):
            packets.append(SourcePacket("late", indices[late][late_cell == cell], int(family_uid), energy,
                                        born_late=born_late))
        indices = indices[~late]
        if not len(indices):
            continue

        # 4. the prompt steps: a quasi-shower, the soft halo or a general family
        kind = family_kind(pdgid=int(ancestry["pdgid"][row]), energy_GeV=energy, creator=str(creators[row]),
                           config=config)
        if kind == "soft":
            soft[born_late].extend(indices.tolist())
        else:
            packets.append(SourcePacket(kind, indices, int(family_uid), energy, born_late=born_late))

    # 5. soft groups along the muon: the halo that moves with it, then the families born late
    for born_late, steps in soft.items():
        steps = np.asarray(steps, np.int64)
        if len(steps):
            packets += soft_groups(steps, z_m=z[steps], midpoint_ns=midpoint_ns[steps], muon=muon, config=config,
                                   born_late=born_late)

    # 6. every step exactly once
    flattened = np.concatenate([packet.indices for packet in packets])
    if not np.array_equal(np.sort(flattened), np.arange(len(elements))):
        raise ValueError("packet partition lost or duplicated source elements")
    return packets


# ---------------------------------------------------------------------------
# Regrouping for order 1
# ---------------------------------------------------------------------------

def axial_pieces(elements: SpectralLightElements, primary_uid: int, length_m: float,
                 indices: np.ndarray | None = None) -> list[SourcePacket]:
    r"""Steps cut along the muon into pieces of ``length_m``.

    A step belongs to the piece :math:`k = \lfloor z_i/L\rfloor` of its
    midpoint, :math:`z_i` along the axis of :func:`muon_axis`.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        All steps of the event.
    primary_uid : int
        ``uid`` of the muon's steps.
    length_m : float
        :math:`L`, m.
    indices : (K,) int array, optional
        The steps to cut, none of the muon's; all other steps by default.

    Returns
    -------
    list of SourcePacket
        Pieces ``"axial"`` in increasing :math:`k`, each with its steps in
        the order of the event.

    Example
    -------
    >>> event, _ = example_muon_event()
    >>> [p.indices.tolist() for p in axial_pieces(event, 1, 5.0)]
    [[5, 6, 7, 9], [8, 10]]
    """
    if not np.isfinite(length_m) or length_m <= 0:
        raise ValueError("length_m must be finite and positive")
    muon = muon_axis(elements, primary_uid)
    secondary = (np.flatnonzero(~muon.primary) if indices is None
                 else np.sort(np.asarray(indices, np.int64)))
    if np.any(muon.primary[secondary]):
        raise ValueError("axial pieces hold no primary steps")
    if not len(secondary):
        return []
    z = muon.z_m(elements.midpoints_m[secondary])
    piece = np.floor(z / float(length_m)).astype(np.int64)
    return [SourcePacket("axial", secondary[piece == k]) for k in np.unique(piece)]


def axial_packets(elements: SpectralLightElements, packets: list[SourcePacket], *, primary_uid: int,
                  length_m: float, family_GeV: float, left_out: np.ndarray | None = None) -> list[SourcePacket]:
    r"""Packets of the order 1 of the route (``first_source='axial'``).

    The primary, and the shower and general packets whose root has
    :math:`E_f \ge` ``family_GeV``, stay as they are; every other secondary
    step goes to the :func:`axial_pieces` of ``length_m``.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        All steps of the event.
    packets : list of SourcePacket
        :func:`partition_muon`.
    primary_uid : int
        ``uid`` of the muon's steps.
    length_m : float
        Length of a piece, m.
    family_GeV : float
        Smallest root energy of a packet that stays, GeV (``inf``: none).
    left_out : (K,) int array, optional
        Steps of softer families that the caller transports otherwise (the
        halo line, :mod:`lighthit.muon.halo_line`); no piece holds them.

    Returns
    -------
    list of SourcePacket
        The packets that stay, in their order, then the pieces.

    Example
    -------
    >>> event, ancestry = example_muon_event()
    >>> packets = partition_muon(event, ancestry, primary_uid=1)
    >>> route = axial_packets(event, packets, primary_uid=1, length_m=5.0, family_GeV=1.0)
    >>> [(p.kind, p.indices.tolist()) for p in route]
    [('primary', [0, 1, 2, 3, 4]), ('shower', [5, 6, 7]), ('axial', [9]), ('axial', [8, 10])]
    >>> route = axial_packets(event, packets, primary_uid=1, length_m=5.0, family_GeV=1.0, left_out=[9, 10])
    >>> [(p.kind, p.indices.tolist()) for p in route]
    [('primary', [0, 1, 2, 3, 4]), ('shower', [5, 6, 7]), ('axial', [8])]
    """
    kept = [p for p in packets if p.kind == "primary"
            or (p.kind in ("shower", "general") and p.root_energy_GeV is not None
                and p.root_energy_GeV >= family_GeV)]
    taken = np.zeros(len(elements), bool)
    for packet in kept:
        taken[packet.indices] = True
    if left_out is not None:
        if np.any(taken[left_out]):
            raise ValueError("the steps left out belong to packets that stay")
        taken[left_out] = True
    rest = np.flatnonzero(~taken)
    return kept + axial_pieces(elements, primary_uid, length_m, rest)


def example_muon_event() -> tuple[SpectralLightElements, dict]:
    r"""A small muon event for the examples and tests: steps and ancestry.

    A muon (``uid`` 1) of five steps of 2 m along :math:`+z` from the origin
    at :math:`\beta = 1`; a shower family (root ``uid`` 2, an electron of
    5 GeV made at :math:`z = 1` m) of three steps near :math:`z = 1`-2 m and
    one step 100 ns late at :math:`z = 6` m; two soft electrons (roots 3
    and 4, 50 MeV) at :math:`z = 1.5` and 8 m.

    Returns
    -------
    elements : lighthit.sources.SpectralLightElements
        Eleven steps, ``cone_model="spectral"``.
    ancestry : dict
        Roots 2, 3, 4 and ``element_family``.

    Example
    -------
    >>> event, ancestry = example_muon_event()
    >>> len(event), ancestry["element_family"].tolist()
    (11, [1, 1, 1, 1, 1, 2, 2, 2, 2, 3, 4])
    """
    c = C_VACUUM_M_PER_NS
    muon_z = np.arange(5) * 2.0
    start = np.vstack([np.column_stack((np.zeros(5), np.zeros(5), muon_z)),
                       [[0.0, 0.1, 1.0], [0.0, 0.2, 1.4], [0.1, 0.2, 1.8], [0.2, 0.0, 6.0],
                        [0.3, 0.0, 1.5], [0.0, 0.3, 8.0]]])
    direction = np.vstack([np.tile([0.0, 0.0, 1.0], (5, 1)),
                           [[0.0, 0.2, 1.0], [0.1, 0.2, 1.0], [0.2, 0.1, 1.0], [1.0, 0.0, 0.0],
                            [1.0, 0.0, 0.2], [0.0, 1.0, 0.2]]])
    length = np.r_[np.full(5, 2.0), [0.4, 0.4, 0.3, 0.05, 0.02, 0.02]]
    beta = np.r_[np.ones(5), [1.0, 0.999, 0.99, 0.95, 0.9, 0.9]]
    start_ns = np.r_[muon_z / c, [1.0 / c, 1.4 / c, 1.8 / c, 6.0 / c + 100.0, 1.5 / c, 8.0 / c]]
    end_ns = start_ns + length / (beta * c)
    # Frank-Tamm light of a unit charge: C_0 = K L, C_2 = -K L / beta^2
    coefficient0 = FRANK_TAMM_PREFACTOR_NM_PER_M * length
    elements = SpectralLightElements(
        start_m=start, direction=direction, length_m=length, coefficient0=coefficient0,
        coefficient2=-coefficient0 / beta ** 2, beta=beta, start_ns=start_ns, end_ns=end_ns,
        row_index=np.arange(11), uid=np.array([1] * 5 + [2, 5, 6, 7, 3, 4]), cone_model="spectral")
    ancestry = dict(uid=np.array([2, 3, 4]), family_uid=np.array([2, 3, 4]), pdgid=np.array([11, 11, 11]),
                    energy_GeV=np.array([5.0, 0.05, 0.05]),
                    start_m=np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.5], [0.0, 0.0, 8.0]]),
                    start_ns=np.array([1.0 / c, 1.5 / c, 8.0 / c]),
                    creator=np.array(["muIoni", "muIoni", "muIoni"]),
                    element_family=np.array([1] * 5 + [2, 2, 2, 2, 3, 4]))
    return elements, ancestry
