r"""Direct light (order 0) of an electromagnetic shower from nodes on its axis.

Why
---
A Geant4 shower consists of many charged steps: about :math:`10^5` for an
electron of 100 GeV and :math:`10^6` for 1 TeV. The direct ring
(:mod:`lighthit.direct_ring`) computes order 0 for every step; at 1 TeV this
takes about 30 s. The steps of one short piece of the axis differ mainly in
their directions, and the distribution of these directions about the axis is
nearly the same in every shower. Here the steps of each piece are replaced by
a few elements on the axis, the *nodes*. The direct ring then runs on
hundreds of nodes in place of a million steps.

Notation
--------
=====================  ======================================================
:math:`\hat a`         unit vector of the shower axis
:math:`s`              coordinate of a step midpoint along the axis, m
:math:`\rho`           distance of a step midpoint from the axis, m
:math:`\Delta`         slice length ``slice_m``, m
:math:`k`              slice of the axis, :math:`k = \lfloor s/\Delta \rfloor`
:math:`b`              bin of the effective step velocity :math:`\beta`
:math:`\hat u`         direction of a step
:math:`\alpha`         angle between :math:`\hat u` and :math:`\hat a`
:math:`\kappa`         von Mises-Fisher (vMF) concentration
:math:`n,\ n_g`        reference phase index of the steps, group index
:math:`w`              light of a step at the index :math:`n`,
                       :math:`w = c_0 + c_2/n^2`
:math:`j`              component of the direction mixture of bin :math:`b`,
                       with :math:`\beta_j,\ \kappa_j,\ p_j`
:math:`\pi_j`          light of component :math:`j` in one cell :math:`(k, b)`
:math:`t_e`            emission time of a step moved to its node point, ns
:math:`T`              time of the light front at the axis origin, ns
=====================  ======================================================

Method
------
In every bin :math:`b` the step directions about the axis follow a mixture
of vMF distributions (:class:`NodeBasis`, fitted once on Geant4 showers by
``scripts/shower_nodes/fit_basis.py``):

.. math::
    f_b(\alpha) = \sum_j p_j\, \mathrm{vMF}(\alpha; \kappa_j), \qquad
    \mathrm{vMF}(\alpha; \kappa) =
    \frac{\kappa\, e^{\kappa(\cos\alpha - 1)}}{2\pi\,(1 - e^{-2\kappa})} .

1. **Axis** (:class:`ShowerAxis`): centroid and principal axis of the light,
   and the time :math:`T` of the light front at the centroid.
2. **Placement** (:func:`place_steps_on_axis`): for every step its slice
   :math:`k`, bin :math:`b`, distance :math:`\rho` and the time :math:`t_e`
   moved along its Cherenkov cone to the node point of its slice
   (:func:`time_at_node`).
3. **Selection** (:func:`steps_kept_as_steps`): the steps that a node cannot
   represent stay steps.
4. **Moments** (:func:`direction_moments`): in every cell :math:`(k, b)` the
   light-weighted Legendre moments of the step directions. Each step has its
   own spread inside the step, a vMF of concentration :math:`\kappa_i`
   (:class:`lighthit.g4_source.StepSpread`), and for a vMF the mean of
   :math:`P_\ell` factorises:

   .. math::
       M_\ell = \sum_{i \in (k,b)} w_i\, A_\ell(\kappa_i)\, P_\ell(\cos\alpha_i),
       \qquad A_\ell(\kappa) = \frac{I_{\ell+1/2}(\kappa)}{I_{1/2}(\kappa)} .

5. **Component light** (:func:`component_light`): nonnegative :math:`\pi_j`
   with :math:`\sum_j \pi_j A_\ell(\kappa_j) \approx M_\ell`; the light
   :math:`M_0` is kept exactly.
6. **Component time** (:func:`component_times`): the mean :math:`t_e` of the
   steps, each step shared among the components by its responsibility
   :math:`r_j \propto p_j\, \mathrm{vMF}(\alpha; \kappa_j)`.
7. **Elements** (:func:`node_elements`): one element per component with
   :math:`\pi_j > 0`, along the axis over its slice.

The nodes serve order 0 only. Orders 1 and :math:`\ge 2` need sharp
directions (the cell stencil of a wide vMF fails) and are cheaper on the
emission cells of the steps. Measurements: docs/shower-nodes.md.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib.resources import files
from pathlib import Path

import numpy as np
from scipy.optimize import nnls
from scipy.spatial import cKDTree

from .constants import C_VACUUM_M_PER_NS
from . import vmf
from .band_fold import legendre_table
from .sources import SpectralLightElements, light_axis

#: File of the packaged basis in ``lighthit/assets``.
BASIS_ASSET = "em_node_basis.json"


# ---------------------------------------------------------------------------
# Input data: the direction basis, the settings, the axis
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class NodeBasis:
    """Mixture of vMF distributions of the step directions about the axis.

    The bins of the effective velocity are
    ``beta_edges[b] <= beta < beta_edges[b + 1]``. Component ``j`` belongs to
    bin ``bin[j]`` and has

    * ``beta[j]``: velocity of its node elements,
    * ``kappa[j]``: vMF concentration about the axis,
    * ``prior[j]``: its share of the bin's light in the showers the mixture
      was fitted on; the priors of one bin add to 1.

    The values are kept as tuples, so a :class:`NodeConfig` that holds the
    basis stays immutable and hashable.

    Attributes
    ----------
    name : str
        Short name of the basis, written into the provenance of the nodes.
    provenance : str
        How the basis was made: data, script, settings.
    """
    beta_edges: tuple[float, ...]
    bin: tuple[int, ...]
    beta: tuple[float, ...]
    kappa: tuple[float, ...]
    prior: tuple[float, ...]
    name: str = ""
    provenance: str = ""

    def __post_init__(self):
        edges = np.asarray(self.beta_edges, float)
        if edges.ndim != 1 or len(edges) < 2 or np.any(np.diff(edges) <= 0):
            raise ValueError("beta_edges must be an increasing list of at least two values")

        size = len(self.bin)
        if size == 0:
            raise ValueError("the basis needs at least one component")
        for name in ("beta", "kappa", "prior"):
            if len(getattr(self, name)) != size:
                raise ValueError(f"bin, beta, kappa and prior need one value per component; "
                                 f"{name} has {len(getattr(self, name))}, bin has {size}")

        component_bin = np.asarray(self.bin)
        if set(component_bin.tolist()) != set(range(len(edges) - 1)):
            raise ValueError("every beta bin needs at least one component")

        beta = np.asarray(self.beta, float)
        if np.any(beta < edges[component_bin]) or np.any(beta >= edges[component_bin + 1]):
            raise ValueError("the beta of a component must lie in its bin")
        if np.any(np.asarray(self.kappa, float) <= 0):
            raise ValueError("kappa must be positive")

        prior = np.asarray(self.prior, float)
        if np.any(prior <= 0):
            raise ValueError("prior must be positive")
        if not np.allclose(np.bincount(component_bin, prior), 1.0, rtol=0, atol=1e-6):
            raise ValueError("the priors of a bin must add to 1")

    @classmethod
    def load(cls, path=None):
        """Read the basis from a JSON file.

        Parameters
        ----------
        path : str or Path, optional
            JSON file with ``beta_edges`` and a list ``components`` of objects
            with ``bin``, ``beta``, ``kappa``, ``prior``. Without it, the
            packaged basis of electromagnetic showers is read.
        """
        if path is None:
            text = files("lighthit").joinpath("assets", BASIS_ASSET).read_text(encoding="utf-8")
        else:
            text = Path(path).read_text(encoding="utf-8")
        data = json.loads(text)
        components = data["components"]
        return cls(
            beta_edges=tuple(data["beta_edges"]),
            bin=tuple(c["bin"] for c in components),
            beta=tuple(c["beta"] for c in components),
            kappa=tuple(c["kappa"] for c in components),
            prior=tuple(c["prior"] for c in components),
            name=data.get("name", ""),
            provenance=data.get("provenance", ""),
        )

    @property
    def bins(self):
        """Number of bins of the effective velocity."""
        return len(self.beta_edges) - 1

    def components(self, b):
        """Indices of the components of bin ``b``."""
        return np.flatnonzero(np.asarray(self.bin) == b)


@dataclass(frozen=True)
class NodeConfig:
    """Settings of the nodes.

    The measurements behind the default values are in docs/shower-nodes.md.

    Attributes
    ----------
    slice_m : float
        Length of a slice of the axis, m. One node element per component and
        slice.
    legendre_max : int
        Highest Legendre degree of the direction moments that are fitted.
    light_row_weight : float
        Weight of the light row (l = 0) in the nonnegative least squares of
        :func:`component_light`. The fitted light is then rescaled to
        :math:`M_0` exactly.
    late_ns : float
        A step stays a step if its time at the node lags the light front by
        more than this, ns.
    off_axis_m : float
        A step stays a step if its midpoint is farther from the axis, m.
    near_receiver_m : float
        A step stays a step if its midpoint is closer to an OM, m. An OM
        inside the shower sees the transverse spread of the light, which
        nodes on the axis do not have. Zero switches the rule off.
    basis : NodeBasis
        Direction mixture; the packaged one by default.
    """
    slice_m: float = 0.25
    legendre_max: int = 20
    light_row_weight: float = 1e3
    late_ns: float = 5.0
    off_axis_m: float = 1.0
    near_receiver_m: float = 1.0
    basis: NodeBasis = field(default_factory=NodeBasis.load)

    def __post_init__(self):
        for name in ("slice_m", "light_row_weight", "late_ns", "off_axis_m"):
            if not getattr(self, name) > 0:
                raise ValueError(f"{name} must be positive")
        if not self.near_receiver_m >= 0:
            raise ValueError("near_receiver_m must be zero or positive")
        if int(self.legendre_max) < 1:
            raise ValueError("legendre_max must be at least 1")


@dataclass(frozen=True)
class ShowerAxis:
    """Axis of the shower.

    Attributes
    ----------
    origin_m : (3,) array
        A point on the axis (the centroid of the light), m.
    direction : (3,) array
        Unit vector along the shower.
    time_ns : float
        Time at which the light front passes ``origin_m``, ns.
    """
    origin_m: np.ndarray
    direction: np.ndarray
    time_ns: float

    @classmethod
    def of(cls, elements):
        r"""Axis of a set of light elements.

        The point and the direction are the centroid and the principal axis
        (:func:`lighthit.sources.light_axis`). A step at the coordinate
        :math:`s` along the axis that emits at :math:`t` belongs to the front
        passing the centroid at :math:`t - s/c`. The front time :math:`T` is
        the median of :math:`t - s/c` over the steps, weighted by
        ``coefficient0``.
        """
        light = light_axis(elements)
        origin, direction = light.centre_m, light.direction
        s = (elements.midpoints_m - origin) @ direction
        t_mid = 0.5 * (elements.start_ns + elements.end_ns)
        front_time = t_mid - s / C_VACUUM_M_PER_NS

        # weighted median: the first value at which the cumulative weight
        # reaches half of the total
        order = np.argsort(front_time)
        cumulative = np.cumsum(elements.coefficient0[order])
        half = np.searchsorted(cumulative, 0.5 * cumulative[-1])
        return cls(origin, direction, float(front_time[order][half]))


# ---------------------------------------------------------------------------
# Intermediate results
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StepsOnAxis:
    r"""Every step placed on the axis (step 2 of the method).

    Attributes
    ----------
    along_m : (N,) array
        Coordinate :math:`s` of the midpoint along the axis, m.
    off_axis_m : (N,) array
        Distance :math:`\rho` of the midpoint from the axis, m.
    slice_index : (N,) int array
        Slice :math:`k = \lfloor s/\Delta \rfloor`.
    beta_bin : (N,) int array
        Velocity bin; -1 or ``basis.bins`` outside the bins.
    time_at_node_ns : (N,) array
        Emission time :math:`t_e` moved to the node point of the slice, ns.
    """
    along_m: np.ndarray
    off_axis_m: np.ndarray
    slice_index: np.ndarray
    beta_bin: np.ndarray
    time_at_node_ns: np.ndarray


@dataclass(frozen=True)
class KeptSteps:
    """Reasons for a step to stay a step (step 3 of the method).

    Each attribute is an ``(N,)`` boolean array. A step may have several
    reasons; :meth:`counts` gives each step to its first reason in the order
    late, off axis, below the reference, near a receiver.
    """
    late: np.ndarray
    off_axis: np.ndarray
    below_reference: np.ndarray
    near_receiver: np.ndarray

    @property
    def any(self):
        """Steps with at least one reason."""
        return self.late | self.off_axis | self.below_reference | self.near_receiver

    def counts(self):
        """Number of kept steps, in total and by first reason."""
        counted = np.zeros_like(self.late)
        by_reason = {}
        for name in ("late", "off_axis", "below_reference", "near_receiver"):
            reason = getattr(self, name)
            by_reason[f"kept_{name}"] = int((reason & ~counted).sum())
            counted = counted | reason
        return dict(kept_steps=int(counted.sum()), **by_reason)


@dataclass(frozen=True)
class NodeTable:
    r"""The nodes before they become light elements.

    Attributes
    ----------
    slice_index : (M,) int array
        Slice :math:`k` of the node.
    component : (M,) int array
        Component :math:`j` of the basis.
    light : (M,) array
        Light :math:`\pi_j` at the reference phase index.
    time_ns : (M,) array
        Mean emission time at the node point, ns.
    """
    slice_index: np.ndarray
    component: np.ndarray
    light: np.ndarray
    time_ns: np.ndarray

    @classmethod
    def concatenate(cls, tables):
        """One table from several, in their order."""
        return cls(
            slice_index=np.concatenate([t.slice_index for t in tables]),
            component=np.concatenate([t.component for t in tables]),
            light=np.concatenate([t.light for t in tables]),
            time_ns=np.concatenate([t.time_ns for t in tables]),
        )


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def shower_nodes(elements, *, group_index, config=None, axis=None, receivers_m=None):
    """Replace the steps of a shower by node elements on its axis.

    Parameters
    ----------
    elements : SpectralLightElements
        Steps of one electromagnetic shower.
    group_index : float
        Group index :math:`n_g` of the light, used to move the step times to
        the node points. The shower route passes the mean over the detected
        spectrum (:func:`lighthit.shower.api.order0_nodes`).
    config : NodeConfig, optional
        Settings; the defaults if omitted.
    axis : ShowerAxis, optional
        Axis of the shower; :meth:`ShowerAxis.of` the radiating steps if
        omitted.
    receivers_m : (R, 3) array, optional
        Positions of the OMs, for ``config.near_receiver_m``.

    Returns
    -------
    elements : SpectralLightElements
        Node elements followed by the steps kept as steps. The nodes carry
        ``direction_kappa`` of their component; the kept steps keep their
        own. The total light at the reference phase index equals that of
        the input.
    info : dict
        Numbers of steps, kept steps by reason, nodes and slices; the axis.
    """
    if config is None:
        config = NodeConfig()
    basis = config.basis
    n_phase = float(elements.reference_phase_index)
    light = light_at_reference_index(elements)

    # 1. axis
    if axis is None:
        axis = ShowerAxis.of(elements.subset(light > 0))

    # 2-3. place the steps on the axis and decide which of them stay steps
    placed = place_steps_on_axis(elements, axis, config.slice_m, basis.beta_edges,
                                 n_phase=n_phase, n_group=group_index)
    kept = steps_kept_as_steps(placed, light, elements.midpoints_m, axis, config,
                               bins=basis.bins, receivers_m=receivers_m)
    info = dict(steps=len(elements), **kept.counts(),
                axis=dict(origin_m=axis.origin_m.tolist(), direction=axis.direction.tolist(),
                          time_ns=axis.time_ns))
    used = np.flatnonzero(~kept.any)
    if len(used) == 0:
        return elements, dict(info, nodes=0, slices=0)

    # 4-6. light and time of the components in every cell
    table = node_table(elements, placed, light, used, axis, config)

    # 7. node elements, then the kept steps
    earliest_step = np.argmin(elements.start_ns)
    nodes = node_elements(table, axis, config, n_phase=n_phase,
                          parent_uid=int(elements.uid[earliest_step]),
                          provenance={**(elements.provenance or {}), "shower_nodes": basis.name})
    if kept.any.any():
        nodes = SpectralLightElements.joined(nodes, elements.subset(kept.any))
    slices = len(np.unique(placed.slice_index[used]))
    return nodes, dict(info, nodes=len(table.light), slices=slices)


def light_at_reference_index(elements):
    r"""Light :math:`w` of every element at its reference phase index :math:`n`.

    The photon yield per nanometre is
    :math:`\lambda^{-2}\,(c_0 + c_2/n(\lambda)^2)`
    (:class:`lighthit.sources.SpectralLightElements`). At the reference
    index the bracket is :math:`w = c_0 + c_2/n^2`. It is zero at the
    Cherenkov threshold and negative below it.
    """
    n_phase = float(elements.reference_phase_index)
    return elements.coefficient0 + elements.coefficient2 / n_phase ** 2


def place_steps_on_axis(elements, axis, slice_m, beta_edges, *, n_phase, n_group):
    r"""Slice, velocity bin, distance from the axis and time at the node of every step.

    The node point of slice :math:`k` is the middle of the slice,
    :math:`\mathbf{x}_n = \mathbf{x}_0 + (k + \tfrac12)\,\Delta\,\hat a`.

    Parameters
    ----------
    elements : SpectralLightElements
        The steps.
    axis : ShowerAxis
        Axis of the shower, origin :math:`\mathbf{x}_0`.
    slice_m : float
        Slice length :math:`\Delta`, m.
    beta_edges : sequence of float
        Edges of the velocity bins.
    n_phase, n_group : float
        Phase and group index for :func:`time_at_node`.

    Returns
    -------
    StepsOnAxis
    """
    from_origin_m = elements.midpoints_m - axis.origin_m
    along_m = from_origin_m @ axis.direction
    off_axis_m = np.linalg.norm(from_origin_m - np.outer(along_m, axis.direction), axis=1)

    slice_index = np.floor(along_m / slice_m).astype(np.int64)
    node_along_m = (slice_index + 0.5) * slice_m
    from_node_m = from_origin_m - np.outer(node_along_m, axis.direction)

    edges = np.asarray(beta_edges, float)
    beta_bin = np.searchsorted(edges, elements.beta, side="right") - 1

    t_mid_ns = 0.5 * (elements.start_ns + elements.end_ns)
    t_e = time_at_node(t_mid_ns, from_node_m, elements.direction, elements.beta,
                       n_phase=n_phase, n_group=n_group)
    return StepsOnAxis(along_m, off_axis_m, slice_index, beta_bin, t_e)


def time_at_node(t_mid_ns, from_node_m, u, beta, *, n_phase, n_group):
    r"""Emission time of a step moved from its midpoint to its node point.

    A step emits at :math:`t_{mid}` from its midpoint
    :math:`\mathbf{x}_{mid} = \mathbf{x}_n + \mathbf{d}`. Light from the node
    point :math:`\mathbf{x}_n` reaches a distant receiver in the direction
    :math:`\hat k` at the same time if it is emitted at

    .. math::
        t_e = t_{mid} - \frac{n_g}{c}\, \mathbf{d}\cdot\hat k .

    A node keeps no azimuth of the Cherenkov ring, so :math:`\hat k` is
    averaged over the cone,
    :math:`\hat k = \cos\theta_c\,\hat u + \sin\theta_c\,(\cos\varphi\,\hat e_1
    + \sin\varphi\,\hat e_2)`. This gives
    :math:`\langle\hat k\rangle_\varphi = \cos\theta_c\,\hat u` and

    .. math::
        t_e = t_{mid} - \frac{n_g}{c}\,\cos\theta_c\,(\mathbf{d}\cdot\hat u),
        \qquad \cos\theta_c = \min\!\left(\frac{1}{\beta n}, 1\right).

    Below the threshold, :math:`\beta n < 1`, the cone is closed and
    :math:`\cos\theta_c = 1`.

    Parameters
    ----------
    t_mid_ns : (N,) array
        Emission time at the step midpoint, ns.
    from_node_m : (N, 3) array
        :math:`\mathbf{d}`, the vector from the node point to the step
        midpoint, m.
    u : (N, 3) array
        Unit direction :math:`\hat u` of the step.
    beta : (N,) array
        Effective velocity of the step, v/c.
    n_phase : float
        Phase index :math:`n`; sets the cone angle.
    n_group : float
        Group index :math:`n_g`; sets the speed of the light front.

    Returns
    -------
    (N,) array
        :math:`t_e`, ns.

    Example
    -------
    A step 1 m ahead of its node along its own direction, beta = 1,
    n = 1.35, n_g = 1.38:

    >>> time_at_node(np.array([10.0]), np.array([[0.0, 0.0, 1.0]]),
    ...              np.array([[0.0, 0.0, 1.0]]), np.array([1.0]),
    ...              n_phase=1.35, n_group=1.38)
    array([6.59023369])
    """
    cos_theta_c = np.minimum(1.0 / (beta * n_phase), 1.0)
    shift_along_step_m = np.einsum("ij,ij->i", from_node_m, u)   # d . u, row by row
    return t_mid_ns - shift_along_step_m * cos_theta_c * float(n_group) / C_VACUUM_M_PER_NS


def steps_kept_as_steps(placed, light, midpoints_m, axis, config, *, bins, receivers_m=None):
    r"""The steps that a node cannot represent.

    * **late**: :math:`t_e - s/c - T >` ``late_ns``. The step emits behind
      the light front: photonuclear products, decays, neutron captures, up
      to :math:`10^5` ns late and about :math:`10^{-4}` of the light.
    * **off axis**: :math:`\rho >` ``off_axis_m``.
    * **below the reference**: no light at the reference index,
      :math:`w \le 0`, or the velocity outside the bins of the basis.
    * **near a receiver**: the midpoint closer than ``near_receiver_m`` to
      an OM.

    Parameters
    ----------
    placed : StepsOnAxis
        The steps on the axis.
    light : (N,) array
        Light :math:`w` of the steps.
    midpoints_m : (N, 3) array
        Step midpoints, m.
    axis : ShowerAxis
        Axis with the front time :math:`T`.
    config : NodeConfig
        Limits ``late_ns``, ``off_axis_m``, ``near_receiver_m``.
    bins : int
        Number of velocity bins of the basis.
    receivers_m : (R, 3) array, optional
        Positions of the OMs.

    Returns
    -------
    KeptSteps
    """
    lag_ns = placed.time_at_node_ns - placed.along_m / C_VACUUM_M_PER_NS - axis.time_ns
    late = lag_ns > config.late_ns
    off_axis = placed.off_axis_m > config.off_axis_m
    below_reference = ~(light > 0) | (placed.beta_bin < 0) | (placed.beta_bin >= bins)

    near_receiver = np.zeros(len(light), bool)
    if receivers_m is not None and config.near_receiver_m > 0:
        # the query returns an infinite distance when no OM is within the bound
        receivers = cKDTree(np.asarray(receivers_m, float))
        distance_m, _ = receivers.query(midpoints_m, distance_upper_bound=config.near_receiver_m)
        near_receiver = np.isfinite(distance_m)
    return KeptSteps(late, off_axis, below_reference, near_receiver)


def node_table(elements, placed, light, used, axis, config):
    """Light and time of every component in every cell (steps 4-6 of the method).

    A cell is a pair (slice, velocity bin). The cells are numbered from the
    first slice that holds a used step and ordered by slice, then by bin.
    The nodes come in the order: bin, slice, component.

    Parameters
    ----------
    elements : SpectralLightElements
        All steps.
    placed : StepsOnAxis
        All steps on the axis.
    light : (N,) array
        Light :math:`w` of all steps.
    used : (U,) int array
        Indices of the steps that go into nodes.
    axis : ShowerAxis
        Axis of the shower.
    config : NodeConfig
        Settings with the basis.

    Returns
    -------
    NodeTable
        The components with nonzero light.
    """
    basis = config.basis
    degree = int(config.legendre_max)

    # quantities of the used steps
    cos_alpha = elements.direction[used] @ axis.direction
    if elements.direction_kappa is None:
        kappa = np.full(len(used), np.inf)
    else:
        kappa = elements.direction_kappa[used]
    w = light[used]
    t_e = placed.time_at_node_ns[used]

    # cell of every used step
    first_slice = placed.slice_index[used].min()
    cell_number = (placed.slice_index[used] - first_slice) * basis.bins + placed.beta_bin[used]
    cells, step_cell = np.unique(cell_number, return_inverse=True)

    # 4. moments M_l of every cell, shape (cells, degree + 1)
    step_moments = direction_moments(cos_alpha, kappa, w, degree)
    moments = np.stack([np.bincount(step_cell, m, len(cells)) for m in step_moments], axis=1)

    tables = []
    for b in range(basis.bins):
        cells_of_bin = np.flatnonzero(cells % basis.bins == b)
        if len(cells_of_bin) == 0:
            continue
        members = basis.components(b)
        kappa_j = np.asarray(basis.kappa)[members]
        prior_j = np.asarray(basis.prior)[members]

        # 5. light of the components, shape (cells of the bin, components)
        pi = component_light(moments[cells_of_bin], vmf.legendre(kappa_j, degree),
                             config.light_row_weight)

        # 6. time of the components, same shape
        in_bin = np.isin(step_cell, cells_of_bin)
        row = np.searchsorted(cells_of_bin, step_cell[in_bin])
        times = component_times(row, len(cells_of_bin), cos_alpha[in_bin], w[in_bin],
                                t_e[in_bin], kappa_j, prior_j)

        # one node per component with light
        cell_row, j = np.nonzero(pi > 0)
        tables.append(NodeTable(
            slice_index=cells[cells_of_bin][cell_row] // basis.bins + first_slice,
            component=members[j],
            light=pi[cell_row, j],
            time_ns=times[cell_row, j],
        ))
    return NodeTable.concatenate(tables)


def direction_moments(cos_alpha, kappa, light, degree):
    r"""Light-weighted Legendre moments of the step directions about the axis.

    A step of direction :math:`\hat u_i` spread as a vMF of concentration
    :math:`\kappa_i` has the mean
    :math:`\langle P_\ell(\cos\alpha)\rangle = A_\ell(\kappa_i)\, P_\ell(\cos\alpha_i)`
    (:func:`lighthit.vmf.legendre`), so its contribution to :math:`M_\ell` is

    .. math::
        w_i\, A_\ell(\kappa_i)\, P_\ell(\cos\alpha_i) .

    Parameters
    ----------
    cos_alpha : (N,) array
        Cosine of the angle between the step and the axis.
    kappa : (N,) array
        Spread of the direction inside each step; ``inf`` for a sharp one.
    light : (N,) array
        Light :math:`w` of the steps.
    degree : int
        Highest degree :math:`\ell`.

    Returns
    -------
    (degree + 1, N) array
        Contribution of every step to every moment.
    """
    return legendre_table(degree, cos_alpha) * vmf.legendre(kappa, degree) * light


def component_light(moments, coefficients, light_row_weight):
    r"""Nonnegative light of the components in every cell from its direction moments.

    For each cell, :math:`\pi \ge 0` minimises

    .. math::
        \lambda^2 \Big(\sum_j \pi_j - M_0\Big)^2
        + \sum_{\ell \ge 1} \Big(\sum_j \pi_j A_\ell(\kappa_j) - M_\ell\Big)^2,

    with :math:`\lambda` = ``light_row_weight`` (:math:`A_0 = 1`). Then
    :math:`\pi` is rescaled so that :math:`\sum_j \pi_j = M_0` exactly. A
    bin with one component needs no fit: :math:`\pi = M_0`.

    Parameters
    ----------
    moments : (C, degree + 1) array
        :math:`M_\ell` of each cell.
    coefficients : (degree + 1, K) array
        :math:`A_\ell(\kappa_j)` of the components.
    light_row_weight : float
        :math:`\lambda`.

    Returns
    -------
    (C, K) array
        :math:`\pi_j` of each cell.
    """
    light = moments[:, 0]
    components = coefficients.shape[1]
    if components == 1:
        return light[:, None].copy()

    system = np.vstack([light_row_weight * coefficients[:1], coefficients[1:]])
    pi = np.zeros((len(moments), components))
    for cell, m in enumerate(moments):
        target = np.r_[light_row_weight * m[0], m[1:]]
        fitted, _ = nnls(system, target)
        pi[cell] = fitted * m[0] / fitted.sum()
    return pi


def component_times(row, cells, cos_alpha, light, t_e, kappa_j, prior_j):
    r"""Mean emission time of every component in the cells of one velocity bin.

    Step :math:`i` belongs to component :math:`j` with the probability

    .. math::
        r_{ij} = \frac{p_j\, \mathrm{vMF}(\alpha_i; \kappa_j)}
                      {\sum_{j'} p_{j'}\, \mathrm{vMF}(\alpha_i; \kappa_{j'})},

    and the time of component :math:`j` in a cell is the mean of
    :math:`t_e` weighted by :math:`r_{ij} w_i`. A component without steps
    takes the mean time of all steps of the cell.

    Parameters
    ----------
    row : (S,) int array
        Cell of each step, ``0 .. cells - 1``.
    cells : int
        Number of cells of the bin.
    cos_alpha, light, t_e : (S,) arrays
        Direction cosine, light :math:`w` and time at the node (ns) of the
        steps.
    kappa_j, prior_j : (K,) arrays
        The components of the bin.

    Returns
    -------
    (cells, K) array
        Times, ns.
    """
    # light of each step shared among the components: r_ij w_i, computed in
    # logarithms (vMF densities span hundreds of orders of magnitude)
    log_r = vmf.log_density(kappa_j[None, :], cos_alpha[:, None]) + np.log(prior_j)[None, :]
    r = np.exp(log_r - log_r.max(axis=1, keepdims=True))
    r *= (light / r.sum(axis=1))[:, None]

    components = len(kappa_j)
    light_sum = np.stack([np.bincount(row, r[:, j], cells) for j in range(components)], axis=1)
    time_sum = np.stack([np.bincount(row, r[:, j] * t_e, cells) for j in range(components)], axis=1)

    mean_of_cell = time_sum.sum(axis=1) / light_sum.sum(axis=1)
    has_light = light_sum > 0
    safe_light_sum = np.where(has_light, light_sum, 1.0)
    return np.where(has_light, time_sum / safe_light_sum, mean_of_cell[:, None])


def node_elements(table, axis, config, *, n_phase, parent_uid, provenance):
    r"""Light elements of the nodes.

    Node :math:`(k, j)` is a straight element along the axis over slice
    :math:`k`, from :math:`\mathbf{x}_0 + k\Delta\,\hat a`, of length
    :math:`\Delta`, with velocity :math:`\beta_j` and direction spread
    :math:`\kappa_j`. Its Cherenkov coefficients are chosen so that its
    light at the reference index is :math:`\pi_j`:

    .. math::
        c_0 = \frac{\pi_j}{1 - 1/(\beta_j n)^2}, \qquad
        c_2 = -\frac{c_0}{\beta_j^2}
        \quad\Rightarrow\quad c_0 + \frac{c_2}{n^2} = \pi_j .

    The element covers its slice in the time :math:`\Delta/c` centred on
    the component time.

    Parameters
    ----------
    table : NodeTable
        The nodes.
    axis : ShowerAxis
        Axis of the shower.
    config : NodeConfig
        Settings with the slice length and the basis.
    n_phase : float
        Reference phase index :math:`n`.
    parent_uid : int
        ``uid`` given to all nodes (the earliest step of the shower).
    provenance : dict
        Provenance of the elements.

    Returns
    -------
    SpectralLightElements
    """
    slice_m = config.slice_m
    count = len(table.light)
    beta = np.asarray(config.basis.beta)[table.component]
    kappa = np.asarray(config.basis.kappa)[table.component]

    coefficient0 = table.light / (1.0 - 1.0 / (beta * n_phase) ** 2)
    start_ns = table.time_ns - 0.5 * slice_m / C_VACUUM_M_PER_NS
    slice_start_m = table.slice_index * slice_m
    return SpectralLightElements(
        start_m=axis.origin_m + np.outer(slice_start_m, axis.direction),
        direction=np.tile(axis.direction, (count, 1)),
        length_m=np.full(count, slice_m),
        coefficient0=coefficient0,
        coefficient2=-coefficient0 / beta ** 2,
        beta=beta,
        start_ns=start_ns,
        end_ns=start_ns + slice_m / C_VACUUM_M_PER_NS,
        row_index=np.arange(count, dtype=np.int64),
        uid=np.full(count, parent_uid, np.int64),
        reference_phase_index=n_phase,
        provenance=provenance,
        cone_model="spectral",
        direction_kappa=kappa,
    )
