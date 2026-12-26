r"""Scattered-light preview of a muon event: an estimate of orders 1 and :math:`\ge 2` at every OM that chooses the OMs of the full solve.

Why
---
The full scattered light of a muon (orders 1 and :math:`\ge 2` of the muon
and of its secondaries) is expensive: on the golden 1 TeV muon the 1364 OMs
that the selection leaves out take 511 s to solve, and 32 of the 1440 OMs
reach the threshold. The preview groups the light elements of the event and
looks every group up in the positive fluence atlas
(:mod:`lighthit.muon.positive_fluence`): one lookup per (group, OM). On that
muon it groups 293729 elements into 46731 groups (measured by
``scripts/muon_preview/selection.py``). The result is an
estimate with a sampling spread, not a bound: the selection
(:mod:`lighthit.muon.adaptive_screen`) uses it with a margin, and the OMs
where it is uncertain are forced into the full solve.

Notation
--------
==============================  =======================================  ==================
symbol                          name in the code                         unit
==============================  =======================================  ==================
:math:`C_0,\ C_2`               Cherenkov coefficients of an             photons nm
                                element (``coefficient0``,
                                ``coefficient2``)
:math:`\mathbf x_g,\ \hat u_g`  position and axis of group               m, 1
                                :math:`g`
:math:`\beta_g`                 velocity of the group,                   1
                                :math:`\sqrt{-\sum C_0/\sum C_2}`
:math:`\rho,\ z`                OM position about the group axis         m
:math:`D_o,\ \sigma_o`          atlas of order :math:`o \in \{1,         m\ :sup:`-2`
                                \ge 2\}` and its spread                  nm\ :sup:`-1`
                                (:mod:`lighthit.muon.positive_fluence`,
                                step 4)
:math:`R_g`                     extent of group :math:`g`                m
:math:`r_{min}`                 near end of the order                    m
                                :math:`\ge 2` tables,
                                ``KernelConfig.radial_range_m[0]``
:math:`S_j`                     effective area of OM :math:`j`           m\ :sup:`2`
:math:`A_{max}`                 largest value of the acceptance          1
:math:`Q_{j,o},\ \sigma_{j,o}`  preview charge and spread                pe
:math:`T`                       activity threshold                       pe
                                ``threshold_pe``
==============================  =======================================  ==================

Method
------
1. **Groups** (:func:`group_elements`): the elements are keyed by their
   spatial cell (``cell_m``), the cell of each direction component
   (``direction_step``), the velocity class (``beta_edges``) and whether
   they belong to the primary. Per group

   .. math::
       \mathbf x_g = \frac{\sum C_0 \mathbf x}{\sum C_0}, \qquad
       \hat u_g \propto \sum C_0 \hat u, \qquad
       \beta_g = \sqrt{-\frac{\sum C_0}{\sum C_2}},

   so that the light :math:`\sum C_0 + \sum C_2/n^2` of the group equals
   that of its members at every index :math:`n`.
2. **Lookup** (:func:`screen_points`, :func:`query_groups`): for every
   group and OM, :math:`z = (\mathbf r_j - \mathbf x_g)\cdot\hat u_g`,
   :math:`\rho = \sqrt{|\mathbf r_j - \mathbf x_g|^2 - z^2}`;

   .. math::
       F_{j,o} = \sum_g C_{0,g}\,D_o(\beta_g, \rho, z), \qquad
       \Sigma_{j,o} = \sum_g C_{0,g}\,\sigma_o(\beta_g, \rho, z),

   bilinear in :math:`(\rho, \beta)`, the cell in :math:`z`. The spreads
   add linearly: groups that look up the same cell are not independent.
3. **Charge** (:func:`acceptance_maximum`, :func:`scattered_charge`):
   :math:`Q_{j,o} = S_j A_{max} F_{j,o}`, :math:`\sigma_{j,o} = S_j A_{max}
   \Sigma_{j,o}`; the largest acceptance makes the estimate independent of
   the OM orientation. With a second, selection-only atlas (``proposal``)
   the larger of the two estimates and of the two spreads is kept
   (:func:`larger_estimate`).
4. **Forced OMs** (:func:`forced_oms`): an OM goes into the full solve whatever its estimate if
   a member of a group may come closer to it than :math:`r_{min}`. The
   members of group :math:`g` lie within :math:`R_g` of :math:`\mathbf x_g`
   (the largest distance of a member midpoint plus half its length; in a
   cell of side ``CELL_M`` up to :math:`\sqrt3\,` ``CELL_M`` plus half a
   step), so the condition is

   .. math::
       \min_g \big(|\mathbf r_j - \mathbf x_g| - R_g\big) < r_{min}:

   closer than :math:`r_{min}` the route treats the light by its near-field
   passes (``docs/muon-route.md``, Near passes), and at such distances a
   group cannot be treated as a point source of the atlas. An OM is also forced if its spread is large,
   :math:`\sum_o \sigma_{j,o} >` ``UNCERTAIN_FRACTION`` :math:`\sum_o Q_{j,o}`,
   and the estimate can reach a fraction of the threshold,
   :math:`Q_{j,0} + \sum_o (Q_{j,o} +` ``SPREAD_MULTIPLE``
   :math:`\sigma_{j,o}) \ge` ``REACH_FRACTION`` :math:`T`, with the direct
   charge :math:`Q_{j,0} = 0` in the preview (:func:`forced_oms`).
5. **Output charge** (:func:`lighthit.muon.angular_preview.query_angular_groups`):
   the same groups with the OM acceptance in its real orientation; the
   route keeps it for the OMs that the selection leaves out. It is skipped
   (``angular_scattered_pe`` is None) when the atlas carries no
   arrival-direction moments or the threshold is 0.

Order 0 is not previewed: the route replaces column 0 by the exact direct
light before the selection. Measurements of the selection on the golden
muons: ``scripts/muon_preview/selection.py``; documentation:
``docs/muon-preview.md``.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from .._jit import njit, prange

from ..phase_functions import phase_from_options, same_phase_function
from .angular_preview import acceptance_legendre, query_angular_groups
from .positive_fluence import PositiveFluenceAtlas, linear_bracket

if TYPE_CHECKING:
    from pathlib import Path

    from ..sources import SpectralLightElements
    from ..transport import TransportKernel

#: Side of the spatial cells of the groups, m. Cells of 2 and 8 m select the
#: same OMs on muons of 300 GeV and 1 TeV in the same time (docs/muon-preview.md,
#: "Selection"; so do all the values quoted for the constants below).
#: A group spans at most :math:`\sqrt3` ``CELL_M`` = 6.9 m, which is why the
#: forced rule of step 4 keeps the group radius :math:`R_g` and not a point.
CELL_M = 4.0
#: Width of the cells of each direction component, 1 (four cells on
#: [-1, 1]). 0.25 and 0.75 select the same OMs; it fixes :data:`SHORTEST_AXIS`.
DIRECTION_STEP = 0.5
#: Edges of the velocity classes of the groups: the beta nodes of the atlas
#: builder (``tools/tables/build_positive_fluence.py``) from 0.76 up. Reading
#: all nodes of the atlas (from 0.735) would split more groups (a count of
#: 47579 groups against 48578 was recorded for the golden 1 TeV muon; it is
#: not the 46731 of the module docstring, which is the count of the current
#: edges, and the 47579 is not reproduced by a stored script).
BETA_EDGES = (.76, .8, .9, .97, 1.)
#: An OM whose spread exceeds this fraction of its estimate is uncertain
#: (step 4). 0.125 and 0.5 select the same OMs.
UNCERTAIN_FRACTION = .25
#: Multiple of the spread added to the estimate of an uncertain OM (step 4).
#: 0, 2 and 8 select the same OMs.
SPREAD_MULTIPLE = 4
#: Fraction of the threshold that an OM must be able to reach to matter: here
#: an uncertain OM is forced, in :mod:`lighthit.muon.adaptive_screen` a solved
#: OM tells about the preview's error. 1/16, 1/4 and 1/2 select the
#: same OMs, and no OM above the threshold is missed.
REACH_FRACTION = 1 / 8
#: Relative tolerance of the optical tables of an atlas against the kernel's
#: (docs/computation.md, "Wavelength quadrature"). The atlases of the glass
#: bundle agree with the kernel to at most 3 epsilon for the water tables and
#: 220 epsilon (4.9e-14) for ``s0w`` and ``s2w``
#: (:func:`check_atlas_optics`). The tolerance lies four orders above that.
#: A relative change of 1e-9 of a coefficient :math:`\mu \le 0.35` /m changes
#: the light at 300 m by at most :math:`\mu r \times 10^{-9} = 10^{-7}`.
OPTICS_RTOL = 1e-9
#: Relative tolerance of :math:`C_2 = -C_0/\beta^2` on the elements: between
#: the stored :math:`\beta` and :math:`C_2` lie at most seven roundings
#: (:math:`\beta = \langle\beta^{-2}\rangle^{-1/2}`: square root and
#: reciprocal; here the square, the quotient and the product
#: :math:`C_0\langle\beta^{-2}\rangle`), each :math:`\le \epsilon`.
#: Measured on the golden muons: at most 2.3 epsilon.
CHERENKOV_RTOL = 8 * np.finfo(float).eps
#: Shortest summed direction of a group. The members of a group have unit
#: directions in one cube of side :math:`h` = ``DIRECTION_STEP``, so any two
#: differ by at most :math:`h\sqrt3` and :math:`\hat u\cdot\hat v \ge
#: 1 - 3h^2/2`; the light-weighted mean then has the length
#: :math:`|\sum C_0 \hat u|/\sum C_0 \ge \sqrt{1 - 3h^2/2}` (0.79 at
#: :math:`h = 0.5`). A shorter axis is an error of the grouping.
SHORTEST_AXIS = np.sqrt(1 - 1.5 * DIRECTION_STEP ** 2)


def shortest_axis(direction_step: float) -> float:
    r"""Shortest summed direction :math:`\sqrt{1 - 3h^2/2}` of a group for the cell width :math:`h` (step 1).

    The derivation is at :data:`SHORTEST_AXIS`. For :math:`h > \sqrt{2/3}` the
    bound is 0: the cells then allow opposite directions in one group and
    every axis passes.

    Parameters
    ----------
    direction_step : float
        :math:`h`, the width of the cells of each direction component.

    Returns
    -------
    float

    Example
    -------
    :math:`h = 0.5` gives :math:`\sqrt{1 - 0.375} = 0.79`, :math:`h = 1` gives 0:

    >>> round(shortest_axis(0.5), 4), shortest_axis(1.0)
    (0.7906, 0.0)
    """
    return float(np.sqrt(max(0.0, 1 - 1.5 * direction_step ** 2)))


# ---------------------------------------------------------------------------
# Intermediate results
# ---------------------------------------------------------------------------

@dataclass
class Groups:
    r"""Source groups (step 1).

    Attributes
    ----------
    points : (G, 3) array
        :math:`\mathbf x_g`, m.
    directions : (G, 3) array
        :math:`\hat u_g`.
    coefficient0 : (G,) array
        :math:`\sum C_0`.
    beta : (G,) array
        :math:`\beta_g`.
    radius : (G,) array
        Largest distance of a member midpoint from :math:`\mathbf x_g` plus
        half its length, m.
    primary : (G,) bool array
        The group holds light of the primary.
    counts : (G,) int array
        Members of the group.
    """
    points: np.ndarray
    directions: np.ndarray
    coefficient0: np.ndarray
    beta: np.ndarray
    radius: np.ndarray
    primary: np.ndarray
    counts: np.ndarray


@dataclass(frozen=True)
class AtlasEstimate:
    r"""Atlas lookup of the groups at every OM, per unit area at :math:`A = 1` (step 2).

    Attributes
    ----------
    charge : (R, 2) array
        :math:`F_{j,o}`, orders 1 and :math:`\ge 2`, m\ :sup:`-2`.
    sigma_sum : (R, 2) array
        :math:`\Sigma_{j,o}`, m\ :sup:`-2`.
    outside_pairs : (R,) int array
        Groups outside the atlas in :math:`\rho` or :math:`z`.
    empty_pairs : (R,) int array
        Groups inside the atlas on empty cells.
    beta_clipped_charge : (R, 2) array
        Part of ``charge`` from groups with :math:`\beta` outside the beta
        nodes (clamped), m\ :sup:`-2`.
    nearest_clearance_m : (R,) array
        :math:`\min_g (|\mathbf r_j - \mathbf x_g| - R_g)`, m.
    """
    charge: np.ndarray
    sigma_sum: np.ndarray
    outside_pairs: np.ndarray
    empty_pairs: np.ndarray
    beta_clipped_charge: np.ndarray
    nearest_clearance_m: np.ndarray


@dataclass
class Preview:
    r"""Preview charge of every OM and the OMs forced into the full solve (steps 3-5).

    Attributes
    ----------
    charge_components_pe : (R, 3) array
        :math:`0, Q_{j,1}, Q_{j,\ge2}`, pe; column 0 is filled by the route.
    charge_pe : (R,) array
        Sum of the columns, pe.
    forced : (R,) bool array
        Forced OMs (step 4).
    sigma_pe : (R, 2) array
        :math:`\sigma_{j,o}`, pe.
    metadata : dict
        Number of groups and what the preview claims.
    angular_scattered_pe : (R, 2) array or None
        Orders 1 and :math:`\ge 2` with the real acceptance (step 5), pe;
        None when the atlas carries no arrival-direction moments or the
        threshold is 0.
    """
    charge_components_pe: np.ndarray
    charge_pe: np.ndarray
    forced: np.ndarray
    sigma_pe: np.ndarray
    metadata: dict
    angular_scattered_pe: np.ndarray | None = None


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def independent_preview(kernel: TransportKernel, source: SpectralLightElements,
                        atlas: PositiveFluenceAtlas | str | Path, *, primary_uid: int = 0,
                        proposal: PositiveFluenceAtlas | str | Path | None = None) -> Preview:
    r"""Preview of the scattered light of a muon event at every OM of the kernel.

    Parameters
    ----------
    kernel : TransportKernel
        Muon kernel: detector, acceptance, ``config.threshold_pe``,
        ``config.radial_range_m``.
    source : SpectralLightElements
        All light elements of the event, Cherenkov
        (:math:`C_2 = -C_0/\beta^2`).
    atlas : PositiveFluenceAtlas or path
        Atlas of the kernel's water and OM spectrum; its optics are checked
        against the kernel (:func:`check_atlas_optics`).
    primary_uid : int
        ``uid`` of the muon's own elements.
    proposal : PositiveFluenceAtlas or path, optional
        Second atlas used only for the selection (step 3). Its optics are not
        checked here; the route checks it with ``selection_only=True``
        (:class:`lighthit.muon.MuonTransport`).

    Returns
    -------
    Preview
        ``angular_scattered_pe`` (step 5) is None when the atlas carries no
        arrival-direction moments or the threshold is 0.

    Notes
    -----
    No event data is loaded and nothing is certified dark: the metadata says
    ``inactivity_certified=False``.

    Example
    -------
    One group of :math:`C_0 = 4` (the two elements of
    :func:`group_elements`) on a uniform atlas, :math:`D = 1`,
    :math:`\sigma = 0.1`, seen by an OM of area :math:`S = 0.5\ \mathrm{m^2}`
    at :math:`\rho = 1` m, :math:`z = 0`, with the acceptance
    :math:`A(c) = 1 + c/2`, :math:`A_{max} = 1.5`. Then
    :math:`Q = S A_{max} C_0 D = 3` pe in each order and
    :math:`\sigma = S A_{max} C_0 \cdot 0.1 = 0.3` pe. The OM is
    :math:`1 - R_g = 0.15` m from the group (:math:`R_g = 0.85` m), outside
    :math:`r_{min} = 0.1` m, and :math:`\sum\sigma = 0.6 < 0.25 \sum Q`, so
    it is not forced. The check of the optics needs a full kernel
    (``tests/test_receiver_contract.py``) and is replaced here:

    >>> from types import SimpleNamespace
    >>> from unittest import mock
    >>> import lighthit.muon.preview as module
    >>> beta = np.array([1.0, 1.0])
    >>> source = SimpleNamespace(coefficient0=np.array([1.0, 3.0]), coefficient2=-np.array([1.0, 3.0]),
    ...     beta=beta, uid=np.array([0, 0]), midpoints_m=np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]),
    ...     direction=np.array([[0.0, 0.0, 1.0]] * 2), length_m=np.array([0.2, 0.2]))
    >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([-2.0, 2.0]),
    ...     beta_nodes=np.array([0.8, 1.0]), density=np.ones((2, 2, 2, 1)),
    ...     sigma=np.full((2, 2, 2, 1), 0.1), metadata={})
    >>> kernel = SimpleNamespace(
    ...     detector=SimpleNamespace(positions_m=np.array([[2.25, 0.5, 0.5]]), effective_area_m2=[0.5]),
    ...     acceptance=lambda: dict(alpha=4 * np.pi * np.array([1.0, 0.5 / 3])),
    ...     config=SimpleNamespace(threshold_pe=1.0, radial_range_m=(0.1, 30.0)))
    >>> with mock.patch.object(module, 'check_atlas_optics'):
    ...     preview = independent_preview(kernel, source, atlas)
    >>> preview.charge_components_pe.round(12).tolist(), preview.sigma_pe.round(12).tolist()
    ([[0.0, 3.0, 3.0]], [[0.3, 0.3]])
    >>> preview.forced.tolist(), preview.metadata['groups']
    ([False], 1)
    """
    atlas, proposal = open_atlases(atlas, proposal, kernel)
    receivers = kernel.detector.positions_m

    # 1. groups
    groups = group_elements(source, primary_uid=primary_uid)

    # 2. lookup, per unit area at the largest acceptance
    estimate = query_groups(atlas, groups, receivers)

    # 3. charge: Q = S A_max F, sigma = S A_max Sigma; with a proposal atlas the larger of both
    area_acceptance_m2 = np.asarray(kernel.detector.effective_area_m2) * acceptance_maximum(kernel)
    scattered = scattered_charge(estimate, area_acceptance_m2)
    if proposal is not None:
        proposal_estimate = query_groups(proposal, groups, receivers)
        proposal_scattered = scattered_charge(proposal_estimate, area_acceptance_m2)
        scattered = larger_estimate(scattered, proposal_scattered)
    direct_pe = np.zeros(len(receivers))
    charge_components_pe = np.column_stack((direct_pe, scattered.charge_pe))

    # 4. forced OMs: a group member may be nearer than r_min, or a large spread on a reachable estimate
    threshold_pe = float(kernel.config.threshold_pe)
    forced = forced_oms(estimate.nearest_clearance_m, scattered, direct_pe=direct_pe,
                        r_min_m=kernel.config.radial_range_m[0], threshold_pe=threshold_pe)

    # 5. output charge with the real acceptance and orientation
    angular = None
    if atlas.angular_moments is not None and threshold_pe > 0:
        angular = query_angular_groups(atlas=atlas, groups=groups, detector=kernel.detector,
                                       alpha=kernel.acceptance()['alpha'])
    metadata = preview_metadata(groups, atlas, with_proposal=proposal is not None)
    return Preview(charge_components_pe=charge_components_pe,
                   charge_pe=charge_components_pe.sum(1), forced=forced,
                   sigma_pe=scattered.sigma_pe, metadata=metadata, angular_scattered_pe=angular)


def open_atlases(atlas: PositiveFluenceAtlas | str | Path,
                 proposal: PositiveFluenceAtlas | str | Path | None,
                 kernel: TransportKernel) -> tuple[PositiveFluenceAtlas, PositiveFluenceAtlas | None]:
    """Load the atlas and the selection-only proposal atlas if they are paths; check the atlas against the kernel.

    Parameters
    ----------
    atlas : PositiveFluenceAtlas or path
        Checked with :func:`check_atlas_optics`.
    proposal : PositiveFluenceAtlas or path or None
        Loaded without arrival moments; not checked here.
    kernel : TransportKernel

    Returns
    -------
    atlas, proposal : PositiveFluenceAtlas, PositiveFluenceAtlas or None

    Example
    -------
    Atlases that are objects pass through; the missing proposal stays None
    (the check is replaced, it needs a full kernel):

    >>> from unittest import mock
    >>> import lighthit.muon.preview as module
    >>> atlas = object.__new__(PositiveFluenceAtlas)
    >>> with mock.patch.object(module, 'check_atlas_optics'):
    ...     opened, proposal = open_atlases(atlas, None, kernel=None)
    >>> opened is atlas, proposal
    (True, None)
    """
    if not isinstance(atlas, PositiveFluenceAtlas):
        atlas = PositiveFluenceAtlas.load(atlas)
    check_atlas_optics(atlas, kernel)
    if proposal is not None and not isinstance(proposal, PositiveFluenceAtlas):
        proposal = PositiveFluenceAtlas.load(proposal, include_angular=False)
    return atlas, proposal


@dataclass(frozen=True)
class ScatteredCharge:
    r"""Preview charge and spread of orders 1 and :math:`\ge 2` at every OM (step 3).

    Attributes
    ----------
    charge_pe : (R, 2) array
        :math:`Q_{j,o} = S_j A_{max} F_{j,o}`, pe.
    sigma_pe : (R, 2) array
        :math:`\sigma_{j,o} = S_j A_{max} \Sigma_{j,o}`, pe.
    """
    charge_pe: np.ndarray
    sigma_pe: np.ndarray


def scattered_charge(estimate: AtlasEstimate, area_acceptance_m2: np.ndarray) -> ScatteredCharge:
    r"""Scale the atlas estimate to charge: :math:`Q_{j,o} = S_j A_{max} F_{j,o}`, :math:`\sigma_{j,o} = S_j A_{max} \Sigma_{j,o}` (step 3).

    Parameters
    ----------
    estimate : AtlasEstimate
        Per unit area at :math:`A = 1`.
    area_acceptance_m2 : (R,) array
        :math:`S_j A_{max}`, m\ :sup:`2`.

    Returns
    -------
    ScatteredCharge

    Example
    -------
    :math:`S A_{max} = 2` doubles the estimate:

    >>> estimate = AtlasEstimate(charge=np.array([[1.0, 3.0]]), sigma_sum=np.array([[0.1, 0.2]]),
    ...     outside_pairs=np.zeros(1, int), empty_pairs=np.zeros(1, int),
    ...     beta_clipped_charge=np.zeros((1, 2)), nearest_clearance_m=np.array([5.0]))
    >>> scaled = scattered_charge(estimate, np.array([2.0]))
    >>> scaled.charge_pe.tolist(), scaled.sigma_pe.tolist()
    ([[2.0, 6.0]], [[0.2, 0.4]])
    """
    factor = np.asarray(area_acceptance_m2)[:, None]
    return ScatteredCharge(charge_pe=estimate.charge * factor, sigma_pe=estimate.sigma_sum * factor)


def larger_estimate(first: ScatteredCharge, second: ScatteredCharge) -> ScatteredCharge:
    """The larger of two estimates of charge, and the larger of their spreads, at every OM and order (step 3).

    Parameters
    ----------
    first, second : ScatteredCharge

    Returns
    -------
    ScatteredCharge

    Example
    -------
    >>> low = ScatteredCharge(charge_pe=np.array([[1.0, 4.0]]), sigma_pe=np.array([[0.5, 0.1]]))
    >>> high = ScatteredCharge(charge_pe=np.array([[2.0, 3.0]]), sigma_pe=np.array([[0.2, 0.3]]))
    >>> kept = larger_estimate(low, high)
    >>> kept.charge_pe.tolist(), kept.sigma_pe.tolist()
    ([[2.0, 4.0]], [[0.5, 0.3]])
    """
    return ScatteredCharge(charge_pe=np.maximum(first.charge_pe, second.charge_pe),
                           sigma_pe=np.maximum(first.sigma_pe, second.sigma_pe))


def forced_oms(nearest_clearance_m: np.ndarray, scattered: ScatteredCharge, *, direct_pe: np.ndarray,
               r_min_m: float, threshold_pe: float) -> np.ndarray:
    r"""The OMs that go into the full solve whatever their estimate (step 4).

    .. math::
        \text{near}_j = \min_g(|\mathbf r_j - \mathbf x_g| - R_g) < r_{min}, \qquad
        \text{uncertain}_j = \sum_o \sigma_{j,o} >
        \texttt{UNCERTAIN\_FRACTION} \sum_o Q_{j,o},

    .. math::
        \text{reachable}_j = Q_{j,0} + \sum_o (Q_{j,o} +
        \texttt{SPREAD\_MULTIPLE}\,\sigma_{j,o}) \ge
        \texttt{REACH\_FRACTION}\,T,

    and the OM is forced if :math:`\text{near} \lor (\text{uncertain}
    \land \text{reachable})`. At :math:`T = 0` every OM is reachable.

    Parameters
    ----------
    nearest_clearance_m : (R,) array
        :math:`\min_g (|\mathbf r_j - \mathbf x_g| - R_g)`, m.
    scattered : ScatteredCharge
        Step 3.
    direct_pe : (R,) array
        :math:`Q_{j,0}`, pe; zero in the preview.
    r_min_m : float
        :math:`r_{min}`, m.
    threshold_pe : float
        :math:`T`, pe.

    Returns
    -------
    (R,) bool array

    Example
    -------
    Three OMs: one nearer than 3 m, one uncertain and reachable, one
    certain. With :math:`T = 1`: the second has
    :math:`\sum\sigma = 1 > 0.25 \cdot 2` and
    :math:`2 + 4 \cdot 1 \ge 1/8`:

    >>> scattered = ScatteredCharge(charge_pe=np.array([[1.0, 1.0]] * 3),
    ...                             sigma_pe=np.array([[0.0, 0.0], [0.5, 0.5], [0.1, 0.1]]))
    >>> forced_oms(np.array([2.0, 9.0, 9.0]), scattered, direct_pe=np.zeros(3),
    ...            r_min_m=3.0, threshold_pe=1.0).tolist()
    [True, True, False]
    """
    charge_sum = scattered.charge_pe.sum(1)
    sigma_sum = scattered.sigma_pe.sum(1)
    near = nearest_clearance_m < r_min_m
    uncertain = sigma_sum > UNCERTAIN_FRACTION * charge_sum
    reachable = direct_pe + charge_sum + SPREAD_MULTIPLE * sigma_sum >= threshold_pe * REACH_FRACTION
    return near | (uncertain & reachable)


def preview_metadata(groups: Groups, atlas: PositiveFluenceAtlas, *, with_proposal: bool) -> dict:
    """What the preview claims about itself: the group count, no event data, nothing certified dark.

    Parameters
    ----------
    groups : Groups
        Step 1.
    atlas : PositiveFluenceAtlas
        The atlas of step 2.
    with_proposal : bool
        A proposal atlas took part in step 3.

    Returns
    -------
    dict

    Example
    -------
    >>> from types import SimpleNamespace
    >>> info = preview_metadata(SimpleNamespace(points=np.zeros((7, 3))),
    ...                         SimpleNamespace(angular_moments=None), with_proposal=False)
    >>> info['groups'], info['inactivity_certified'], info['angular_moments']
    (7, False, False)
    """
    return dict(independent=True, inactivity_certified=False, fine_event_data_loaded=False,
                groups=len(groups.points), separate_selection_proposal=with_proposal,
                angular_receiver_reference='first-entry',
                angular_moments=atlas.angular_moments is not None)


def check_cherenkov_elements(source: SpectralLightElements, *, cell_m: float, direction_step: float) -> None:
    r"""Refuse cell sizes that are not positive and elements that are not Cherenkov, :math:`C_2 \ne -C_0/\beta^2` (step 1).

    Parameters
    ----------
    source : SpectralLightElements
        With ``coefficient0``, ``coefficient2`` and ``beta``.
    cell_m : float
        Side of the spatial cells, m.
    direction_step : float
        Width of the cells of each direction component.

    Returns
    -------
    None
        Raises ``ValueError`` on a violation. The tolerance is
        :data:`CHERENKOV_RTOL`.

    Example
    -------
    Elements with :math:`C_2 = -C_0/\beta^2` pass; a wrong :math:`C_2` is refused:

    >>> from types import SimpleNamespace
    >>> good = SimpleNamespace(coefficient0=np.array([2.0]), coefficient2=np.array([-2.0]), beta=np.array([1.0]))
    >>> check_cherenkov_elements(good, cell_m=4.0, direction_step=0.5)
    >>> bad = SimpleNamespace(coefficient0=np.array([2.0]), coefficient2=np.array([-1.0]), beta=np.array([1.0]))
    >>> check_cherenkov_elements(bad, cell_m=4.0, direction_step=0.5)
    Traceback (most recent call last):
    ValueError: atlas assumes Cherenkov coefficient2=-coefficient0/beta²
    """
    if cell_m <= 0 or direction_step <= 0:
        raise ValueError('cell and direction sizes must be positive')
    c0, c2 = np.asarray(source.coefficient0), np.asarray(source.coefficient2)
    if not np.allclose(c2, -c0 / source.beta ** 2, rtol=CHERENKOV_RTOL, atol=0):
        raise ValueError('atlas assumes Cherenkov coefficient2=-coefficient0/beta²')


def group_elements(source: SpectralLightElements, *, primary_uid: int = 0, cell_m: float = CELL_M,
                   direction_step: float = DIRECTION_STEP,
                   beta_edges: tuple[float, ...] = BETA_EDGES) -> Groups:
    r"""Merge the light elements into groups that keep :math:`\sum C_0` and :math:`\sum C_2` exactly (step 1).

    Parameters
    ----------
    source : SpectralLightElements
        Elements with ``coefficient0``, ``coefficient2``, ``beta``, ``uid``,
        ``midpoints_m``, ``direction``, ``length_m``.
    primary_uid : int
        ``uid`` of the primary.
    cell_m : float
        Side of the spatial cells, m.
    direction_step : float
        Width of the cells of each direction component.
    beta_edges : sequence of float
        Edges of the velocity classes.

    Returns
    -------
    Groups

    Example
    -------
    Two parallel elements 1 m apart in one cell become one group in the
    middle with the summed light:

    >>> from types import SimpleNamespace
    >>> beta = np.array([1.0, 1.0])
    >>> source = SimpleNamespace(coefficient0=np.array([1.0, 3.0]), coefficient2=-np.array([1.0, 3.0]),
    ...     beta=beta, uid=np.array([0, 0]), midpoints_m=np.array([[0.5, 0.5, 0.5], [1.5, 0.5, 0.5]]),
    ...     direction=np.array([[0.0, 0.0, 1.0]] * 2), length_m=np.array([0.2, 0.2]))
    >>> groups = group_elements(source)
    >>> groups.points.tolist(), groups.coefficient0.tolist(), groups.beta.tolist()
    ([[1.25, 0.5, 0.5]], [4.0], [1.0])
    """
    check_cherenkov_elements(source, cell_m=cell_m, direction_step=direction_step)
    c0, c2 = np.asarray(source.coefficient0), np.asarray(source.coefficient2)
    primary = np.asarray(source.uid) == primary_uid
    midpoint = source.midpoints_m

    # the key of every element: spatial cell, direction cells, velocity class, primary
    keys = np.column_stack((np.floor(midpoint / cell_m).astype(np.int64),
                            np.floor(source.direction / direction_step).astype(np.int64),
                            np.searchsorted(beta_edges, source.beta), primary))
    _, member_of = np.unique(keys, axis=0, return_inverse=True)
    member_of = member_of.ravel()
    count = int(member_of.max()) + 1

    def group_sum(values):
        """Sum of ``values`` over the members of every group."""
        return np.bincount(member_of, weights=values, minlength=count)

    # light-weighted position and axis; beta from the summed coefficients
    light = group_sum(c0)
    points = np.column_stack([group_sum(c0 * midpoint[:, i]) / light for i in range(3)])
    directions = np.column_stack([group_sum(c0 * source.direction[:, i]) / light for i in range(3)])
    norm = np.linalg.norm(directions, axis=1)
    if np.any(norm < shortest_axis(direction_step)):
        raise ValueError('direction bins permitted cancelling directions')
    directions /= norm[:, None]
    # R_g: largest distance of a member midpoint from x_g, plus half its length
    radius = np.zeros(count)
    np.maximum.at(radius, member_of,
                  np.linalg.norm(midpoint - points[member_of], axis=1) + source.length_m / 2)
    return Groups(points=np.ascontiguousarray(points), directions=np.ascontiguousarray(directions),
                  coefficient0=light, beta=np.sqrt(-light / group_sum(c2)), radius=radius,
                  primary=group_sum(c0 * primary) > 0,
                  counts=np.bincount(member_of, minlength=count))


@njit(cache=True, parallel=True)
def screen_points(points: np.ndarray, directions: np.ndarray, coefficient0: np.ndarray,
                  beta: np.ndarray, radius: np.ndarray, receivers: np.ndarray, rho_nodes: np.ndarray,
                  z_edges: np.ndarray, beta_nodes: np.ndarray, density: np.ndarray,
                  sigma: np.ndarray) -> tuple:
    r"""Atlas lookup of every group at every OM, summed over the groups (step 2).

    Parameters
    ----------
    points, directions : (G, 3) arrays
        :math:`\mathbf x_g` (m), :math:`\hat u_g`.
    coefficient0, beta : (G,) arrays
        :math:`C_{0,g}`, :math:`\beta_g`.
    radius : (G,) array
        :math:`R_g`, m.
    receivers : (R, 3) array
        OM positions, m.
    rho_nodes, z_edges, beta_nodes : arrays
        Atlas axes.
    density, sigma : (K, 2, A, B) arrays
        :math:`D`, :math:`\sigma`.

    Returns
    -------
    tuple
        The fields of :class:`AtlasEstimate`, in its order.

    Notes
    -----
    The OMs are independent: each OM's sums run over the groups in their
    order on one thread, so the result does not depend on the number of
    threads. ``prange`` splits the OMs into ``numba.get_num_threads()``
    blocks of equal size; every OM visits all groups, so equal blocks
    balance the threads.

    Time: the three preview lookups of the route (two of
    :func:`screen_points`, one of
    :func:`lighthit.muon.angular_preview.angular_points`) on the golden
    1 TeV and 300 GeV muons, 68.5 and 48.8 million group-OM pairs each:
    8.07 and 7.00 s on one thread, 2.15 and 2.06 s on four (x3.76 and
    x3.40), equal byte for byte (``scripts/muon_preview/preview_threads.txt``).

    Example
    -------
    See :func:`query_groups`.
    """
    charge = np.zeros((len(receivers), 2))
    sigma_sum = np.zeros_like(charge)
    outside_pairs = np.zeros(len(receivers), np.int64)
    empty_pairs = np.zeros(len(receivers), np.int64)
    beta_clipped_charge = np.zeros_like(charge)
    nearest_clearance_m = np.full(len(receivers), np.inf)
    for j in prange(len(receivers)):
        for i in range(len(points)):
            # the OM about the group axis: z along it, rho from it
            dx = receivers[j, 0] - points[i, 0]
            dy = receivers[j, 1] - points[i, 1]
            dz = receivers[j, 2] - points[i, 2]
            distance_squared = dx * dx + dy * dy + dz * dz
            z = dx * directions[i, 0] + dy * directions[i, 1] + dz * directions[i, 2]
            rho = np.sqrt(max(0., distance_squared - z * z))
            nearest_clearance_m[j] = min(nearest_clearance_m[j], np.sqrt(distance_squared) - radius[i])
            if rho > rho_nodes[-1] or z < z_edges[0] or z >= z_edges[-1]:
                outside_pairs[j] += 1
                continue
            # bilinear in (rho, beta), the cell in z
            rho_index, rho_weight = linear_bracket(rho_nodes, rho)
            beta_index, beta_weight = linear_bracket(beta_nodes, beta[i])
            cell = min(np.searchsorted(z_edges, z, side='right') - 1, len(z_edges) - 2)
            empty = True
            beta_out = beta[i] < beta_nodes[0] or beta[i] > beta_nodes[-1]
            for beta_step in range(2):
                for rho_step in range(2):
                    weight = (coefficient0[i] * (beta_weight if beta_step else 1 - beta_weight)
                              * (rho_weight if rho_step else 1 - rho_weight))
                    for order in range(2):
                        value = weight * density[beta_index + beta_step, order, rho_index + rho_step, cell]
                        charge[j, order] += value
                        sigma_sum[j, order] += weight * sigma[beta_index + beta_step, order,
                                                              rho_index + rho_step, cell]
                        empty = empty and value == 0
                        if beta_out:
                            beta_clipped_charge[j, order] += value
            if empty:
                empty_pairs[j] += 1
    return charge, sigma_sum, outside_pairs, empty_pairs, beta_clipped_charge, nearest_clearance_m


def query_groups(atlas: PositiveFluenceAtlas, groups: Groups, receivers: np.ndarray) -> AtlasEstimate:
    r"""Atlas estimate of orders 1 and :math:`\ge 2` at every OM, per unit area at :math:`A = 1` (step 2).

    Parameters
    ----------
    atlas : PositiveFluenceAtlas
    groups : Groups
    receivers : (R, 3) array
        OM positions, m.

    Returns
    -------
    AtlasEstimate

    Example
    -------
    One group of :math:`C_0 = 2` on a uniform atlas:

    >>> from types import SimpleNamespace
    >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([-2.0, 2.0]),
    ...     beta_nodes=np.array([0.8, 1.0]), density=np.ones((2, 2, 2, 1)),
    ...     sigma=np.full((2, 2, 2, 1), 0.1), metadata={})
    >>> groups = SimpleNamespace(points=np.zeros((1, 3)), directions=np.array([[0.0, 0.0, 1.0]]),
    ...                          coefficient0=np.array([2.0]), beta=np.array([0.9]), radius=np.array([0.25]))
    >>> estimate = query_groups(atlas, groups, np.array([[1.0, 0.0, 0.0]]))
    >>> estimate.charge.tolist(), estimate.sigma_sum.tolist(), estimate.nearest_clearance_m.tolist()
    ([[2.0, 2.0]], [[0.2, 0.2]], [0.75])
    """
    (charge, sigma_sum, outside_pairs, empty_pairs, beta_clipped_charge,
     nearest_clearance_m) = screen_points(
        points=groups.points, directions=groups.directions, coefficient0=groups.coefficient0,
        beta=groups.beta, radius=groups.radius, receivers=np.ascontiguousarray(receivers),
        rho_nodes=atlas.rho_nodes, z_edges=atlas.z_edges_m, beta_nodes=atlas.beta_nodes,
        density=atlas.density, sigma=atlas.sigma)
    return AtlasEstimate(charge=charge, sigma_sum=sigma_sum, outside_pairs=outside_pairs,
                         empty_pairs=empty_pairs, beta_clipped_charge=beta_clipped_charge,
                         nearest_clearance_m=nearest_clearance_m)


def acceptance_maximum(kernel: TransportKernel) -> float:
    r"""Largest value :math:`A_{max}` of the OM acceptance over all directions (step 3).

    The acceptance is the Legendre series
    :math:`A(c) = \sum_l a_l P_l(c)` with :math:`a_l = (2l+1)\alpha_l/(4\pi)`
    (:func:`lighthit.muon.angular_preview.acceptance_legendre`, which holds the
    convention). Its maximum on :math:`[-1, 1]` lies at an end or at a real root of its derivative.

    Parameters
    ----------
    kernel : TransportKernel
        Its ``acceptance()['alpha']``.

    Returns
    -------
    float

    Example
    -------
    :math:`\alpha = 4\pi\,[1, 0.5/3]` gives :math:`a_0 = 1`,
    :math:`a_1 = 3 \cdot 0.5/3 = 0.5`, so :math:`A(c) = 1 + c/2`, largest at
    :math:`c = 1`:

    >>> from types import SimpleNamespace
    >>> kernel = SimpleNamespace(acceptance=lambda: dict(alpha=4 * np.pi * np.array([1.0, 0.5 / 3])))
    >>> acceptance_maximum(kernel)
    1.5
    """
    polynomial = acceptance_legendre(kernel.acceptance()['alpha'])
    # every candidate lies in [-1, 1], so none exceeds the maximum; the real
    # parts of complex roots are candidates too, which needs no test of the
    # imaginary part against the round-off of the roots
    candidates = [-1., 1.] + [float(root.real) for root in polynomial.deriv().roots()
                              if -1 <= root.real <= 1]
    return float(np.max(polynomial(candidates)))


def check_atlas_optics(atlas: PositiveFluenceAtlas, kernel: TransportKernel,
                       rtol: float = OPTICS_RTOL, *, selection_only: bool = False) -> None:
    r"""Refuse an atlas built for other water optics, OM spectrum or receiver boundary.

    Parameters
    ----------
    atlas : PositiveFluenceAtlas
        With ``metadata['tables']``, ``metadata['g']`` (HG) or
        ``metadata['phase_function']`` and, unless
        ``selection_only``, ``metadata['angular_receiver_contract']``.
    kernel : TransportKernel
    rtol : float
        Relative tolerance of the tables.
    selection_only : bool
        The atlas only selects OMs; its receiver boundary is not checked.

    Returns
    -------
    None
        Raises ``ValueError`` on a mismatch.

    Notes
    -----
    The tables compared, on the wavelength nodes (``docs/computation.md``,
    "Wavelength quadrature"):

    =================  ============================================================
    ``wavelength_nm``  the nodes :math:`\lambda`, nm
    ``mus``            scattering coefficient :math:`\mu_s`, m\ :sup:`-1`
    ``mut``            attenuation coefficient :math:`\mu_t`, m\ :sup:`-1`
    ``phase_index``    phase index :math:`n`, 1
    ``s0w``, ``s2w``   spectral weights of :math:`C_0` and :math:`C_2` on the nodes
    =================  ============================================================

    The phase function (for HG its :math:`g`) is compared separately.

    Example
    -------
    An atlas without optical tables is refused before the kernel is read
    (the other mismatches are in ``tests/test_receiver_contract.py`` and
    ``tests/test_wavelength_quadrature.py``):

    >>> atlas = PositiveFluenceAtlas(rho_edges_m=np.array([0.0, 1.0, 2.0]), z_edges_m=np.array([-2.0, 2.0]),
    ...     beta_nodes=np.array([0.8, 1.0]), density=np.ones((2, 2, 2, 1)),
    ...     sigma=np.full((2, 2, 2, 1), 0.1), metadata={})
    >>> check_atlas_optics(atlas, kernel=None)
    Traceback (most recent call last):
    ValueError: preview atlas carries no optical tables
    """
    from ..prompt import spectral_tables
    stored = atlas.metadata.get('tables')
    if not stored:
        raise ValueError('preview atlas carries no optical tables')
    tables = spectral_tables(kernel)
    if len(stored['wavelength_nm']) != len(tables['wavelength_nm']):
        raise ValueError(
            f"the muon tables hold {len(stored['wavelength_nm'])} wavelength nodes, the kernel "
            f"uses {len(tables['wavelength_nm'])} (KernelConfig.wavelength_nodes); use tables "
            "built for this quadrature or set wavelength_nodes to the tables'")
    for key in ('wavelength_nm', 'mus', 'mut', 'phase_index', 's0w', 's2w'):
        if not np.allclose(np.asarray(stored[key], float), tables[key], rtol=rtol, atol=0):
            raise ValueError(f'preview atlas optics differ from the kernel ({key})')
    recorded = {key: atlas.metadata[key] for key in ('g', 'phase_function') if key in atlas.metadata}
    if not recorded or not same_phase_function(phase_from_options(recorded), kernel.medium.phase_function):
        raise ValueError('preview atlas optics differ from the kernel (phase function)')
    if selection_only:
        return
    boundary = atlas.metadata.get('angular_receiver_contract')
    if boundary is None or not kernel.receiver_matches(boundary):
        raise ValueError('preview arrival moments belong to another receiver boundary')
