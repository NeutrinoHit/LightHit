r"""A positive wavelength rule with few nodes for the order-1 light of the primary muon, learned from transport responses.

Why
---
The order-1 integral of a piece of the primary sums the transport over the
nodes of the primary spectral rule
(:func:`lighthit.muon.optics_contract.primary_spectral_quadrature`, 70
nodes in the data bundle), and the route computes it directly for every
piece the atlases do not answer. The responses of all pieces, OMs and
:math:`\beta` are smooth functions of the wavelength and span a space of
few dimensions; a rule that integrates that space exactly needs only as
many nodes as its dimension. With positive weights such a rule keeps the
total measure and cannot turn a positive response negative. The rule of the
data bundle has 25 nodes; it replaces the 70-node rule in the direct
order-1 charge of :mod:`lighthit.muon.universal_primary` (for
:math:`\beta \ge 0.95`) and is the spectral rule behind the table of
:mod:`lighthit.muon.first_charge_beta_atlas`.

Notation
--------
=========================  ===================================  =========================
symbol                     name in the code                     unit
=========================  ===================================  =========================
:math:`\lambda_b,\ w_b`    nodes and weights of the reference   nm, nm
                           rule (``reference``,
                           ``weight_nm``), :math:`b = 1..B`
:math:`R_{ib}`             training response :math:`i` at node  :math:`[R]`
                           :math:`b` (``responses``)
:math:`W`                  :math:`\operatorname{diag}(w_b)`     nm
:math:`\sigma_k`           ``singular``: singular values of     :math:`[R]\,\mathrm{nm}^{1/2}`
                           :math:`R W^{1/2}`
:math:`v_k`                ``vt[k]``: right singular vectors    1
:math:`\phi_k`             ``modes``: :math:`W^{-1/2} v_k`,     :math:`\mathrm{nm}^{-1/2}`
                           :math:`k \le K`
:math:`K`                  ``rank``                             1
:math:`x_b \ge 0`          weights of the new rule, nonzero on  nm
                           few nodes
=========================  ===================================  =========================

The modes are orthonormal in the weighted product, so their unit is
:math:`\mathrm{nm}^{-1/2}`; the caller normalises the responses (the builder:
unit total), and the equations of step 2 hold in any unit of :math:`R`.

Method
------
1. **Modes** (:func:`fit_response_cubature`): the weighted proper
   orthogonal decomposition of the training responses,

   .. math::
       R W^{1/2} = U \Sigma V^T, \qquad \phi_k = W^{-1/2} v_k,\quad k \le K,

   so that the :math:`\phi_k` are orthonormal in
   :math:`\langle f, g\rangle = \sum_b w_b f_b g_b` and the first
   :math:`K` hold all of :math:`R` but the fraction
   :math:`\sum_{k > K}\sigma_k^2/\sum_k\sigma_k^2` (``omitted_pod_energy_fraction``).
2. **Positive rule**: a vertex of the polytope

   .. math::
       \sum_b x_b = \sum_b w_b, \qquad
       \sum_b x_b\,\phi_k(\lambda_b) = \sum_b w_b\,\phi_k(\lambda_b),
       \qquad x_b \ge 0,

   found by linear programming (HiGHS, zero cost); each row is scaled by
   its largest entry first, :math:`\tilde\phi_k = \phi_k/\max_b|\phi_k(\lambda_b)|`
   (the constant row by 1). A vertex has at most :math:`K + 1` nonzero
   :math:`x_b`. The rule integrates the constant and every mode as the
   reference does; the largest defect of the scaled equations,
   :math:`\max_k |\sum_b (x_b - w_b)\tilde\phi_k(\lambda_b)|`, must stay
   below :math:`10^{-7}\max(1, \sum_b w_b)`.
3. **Use** (:func:`evaluate_cubature`):
   :math:`\int f\,d\lambda \approx \sum_{b \in \text{chosen}} x_b f(\lambda_b)`;
   the route puts the rule (:attr:`ResponseCubature.quadrature`) in place of
   the wavelength rule of its kernel and evaluates the actual cone of
   every :math:`\beta` at the chosen nodes.
4. **Optics** (:meth:`ResponseCubature.validate_optics`): the rule holds
   for the optics it was trained with; a kernel with other water or OM
   is refused (:mod:`lighthit.muon.optics_contract`).

The rule is exact on the span of the modes and has no error bound outside
it: the builder (``tools/tables/build_response_cubature.py``) trains on
synthetic pieces at 5, 40 and 150 m, four :math:`\beta` from 0.95 to 1 and
four cuts, normalised to unit total, and checks held-out pieces at 10, 80
and 250 m and other :math:`\beta`. For the data bundle (rank 24, 25 nodes
of 70) the first-entry check gives at most :math:`5.6\cdot 10^{-7}` in
charge and 0.79 % in the L1 of the bins (``surface-rule.npz``,
``metadata``); on the active OMs of the 1 TeV and 300 GeV muons a 17-node
rule reproduces the 82-node charge to :math:`2.8\cdot 10^{-4}` and the
bins to 0.63 % (``experiments/ideas/response-cubature.toml``, run with
``PYTHONPATH=src python experiments/run.py run 'response-cubature/*'``; its
17-node rule is learned on an 82-node reference rule, not on the 70-node
rule of the data bundle). Docs: ``docs/muon-ge2.md``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from scipy.optimize import linprog

from ..model import WavelengthQuadrature

if TYPE_CHECKING:
    from ..transport import TransportKernel

__all__ = ["MOMENT_DEFECT_TOLERANCE", "ResponseCubature", "WeightedPod", "weighted_pod",
           "fit_response_cubature", "evaluate_cubature"]

#: Largest defect of the scaled moment equations, relative to
#: :math:`\max(1, \sum_b w_b)` (step 2). Not derived: a margin of
#: seven orders above the defect of the solver (the bundle rule has
#: :math:`6\cdot 10^{-14}`), far below the charge error of the held-out
#: check of the bundle rule (:math:`5.6\cdot 10^{-7}`, module docstring), so
#: a rule that passes cannot dominate it. A scan of the largest defect over
#: the ranks and training sets of the builder is open
#: (``docs/muon-ge2.md``, "Numbers to measure").
MOMENT_DEFECT_TOLERANCE = 1e-7


@dataclass(frozen=True)
class ResponseCubature:
    r"""A learned positive wavelength rule (steps 1-2).

    Attributes
    ----------
    quadrature : WavelengthQuadrature
        The chosen nodes :math:`\lambda_b` and weights :math:`x_b > 0`.
    selected_indices : (N,) int array
        Their indices in the reference rule.
    modes : (K, B) array
        :math:`\phi_k` on the reference nodes.
    singular_values : array
        :math:`\sigma_k`, all of them.
    metadata : dict
        ``rank``, ``reference_nodes``, ``selected_nodes``, ``moment_defect``,
        ``omitted_pod_energy_fraction``, ``optics_fingerprint`` and the
        training and check record.
    """
    quadrature: WavelengthQuadrature
    selected_indices: np.ndarray
    modes: np.ndarray
    singular_values: np.ndarray
    metadata: dict

    @classmethod
    def load(cls, path: str | Path) -> ResponseCubature:
        """Read a rule written by ``tools/tables/build_response_cubature.py``.

        Parameters
        ----------
        path : str or Path
            ``.npz`` with ``wavelength_nm``, ``weight_nm``, ``selected_indices``,
            ``modes``, ``singular_values`` and ``metadata`` (JSON).

        Returns
        -------
        ResponseCubature

        Example
        -------
        >>> import tempfile, os
        >>> reference = WavelengthQuadrature.gauss_legendre(350.0, 610.0, 9)
        >>> rule = fit_response_cubature(reference, np.stack([1 + a * reference.wavelength_nm for a in (0.1, 0.2, 0.3)]), 1)
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     path = os.path.join(directory, "rule.npz")
        ...     np.savez(path, wavelength_nm=rule.quadrature.wavelength_nm, weight_nm=rule.quadrature.weight_nm,
        ...              selected_indices=rule.selected_indices, modes=rule.modes,
        ...              singular_values=rule.singular_values, metadata=json.dumps(rule.metadata))
        ...     loaded = ResponseCubature.load(path)
        >>> loaded.metadata["selected_nodes"] == len(loaded.selected_indices)
        True
        """
        with np.load(path, allow_pickle=False) as data:
            model = cls(quadrature=WavelengthQuadrature(data['wavelength_nm'].copy(), data['weight_nm'].copy()),
                        selected_indices=data['selected_indices'].copy(), modes=data['modes'].copy(),
                        singular_values=data['singular_values'].copy(), metadata=json.loads(str(data['metadata'])))
        if (model.modes.shape != (model.metadata['rank'], model.metadata['reference_nodes'])
                or model.selected_indices.shape != model.quadrature.weight_nm.shape
                or len(model.selected_indices) != model.metadata['selected_nodes']):
            raise ValueError('response basis file dimensions differ')
        return model

    def validate_optics(self, kernel: TransportKernel, *, recorded_contract: dict | None = None) -> None:
        """Refuse a kernel whose optics differ from those of the training (step 4).

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        recorded_contract : dict or None
            When the rule stores only the fingerprint of the optics, the full
            contract to compare with: that of the order-1 atlas, accepted
            only if its fingerprint is the rule's.

        Example
        -------
        See ``tests/test_response_cubature.py``: a kernel with other OM
        positions passes, one with other absorption raises ``ValueError``.
        """
        from .optics_contract import contract_matches, track_first_optical_contract
        actual, _ = track_first_optical_contract(kernel)
        stored = self.metadata.get('optical_contract', recorded_contract)
        if not contract_matches(actual, stored, self.metadata['optics_fingerprint'], allow_nan=False):
            raise ValueError('spectral response basis optical contract differs')


@dataclass(frozen=True)
class WeightedPod:
    r"""The weighted proper orthogonal decomposition of the training responses (step 1).

    Attributes
    ----------
    modes : (K, B) array
        :math:`\phi_k = W^{-1/2} v_k`, orthonormal in
        :math:`\sum_b w_b f_b g_b`.
    singular_values : array
        :math:`\sigma_k`, all of them.
    """
    modes: np.ndarray
    singular_values: np.ndarray


@dataclass(frozen=True)
class _PositiveRule:
    """The vertex of step 2: the chosen nodes, their weights and the defect of the equations."""
    chosen: np.ndarray
    weights_nm: np.ndarray
    defect: float


def weighted_pod(responses: np.ndarray, weight_nm: np.ndarray, rank: int) -> WeightedPod:
    r"""Modes of the training responses in the weighted product (step 1).

    .. math::
        R W^{1/2} = U \Sigma V^T, \qquad \phi_k = W^{-1/2} v_k, \quad k \le K .

    Parameters
    ----------
    responses : (I, B) array
        :math:`R_{ib}`.
    weight_nm : (B,) array
        :math:`w_b > 0`.
    rank : int
        :math:`K`.

    Returns
    -------
    WeightedPod

    Example
    -------
    Two proportional responses :math:`(1, 2)` and :math:`(2, 4)` with weights
    :math:`w = (1, 1)` have the single mode :math:`\phi = (1, 2)/\sqrt 5` (up
    to the sign) and :math:`\sigma = \sqrt{1 + 4 + 4 + 16} = 5`:

    >>> pod = weighted_pod(np.array([[1.0, 2.0], [2.0, 4.0]]), np.ones(2), 1)
    >>> np.abs(pod.modes[0]).round(6).tolist(), round(float(pod.singular_values[0]), 6)
    ([0.447214, 0.894427], 5.0)
    """
    _, singular, vt = np.linalg.svd(responses * np.sqrt(weight_nm)[None, :], full_matrices=False)
    return WeightedPod(modes=vt[:rank] / np.sqrt(weight_nm)[None, :], singular_values=singular)


def _checked_training(reference: WavelengthQuadrature, responses: np.ndarray, rank: int) -> np.ndarray:
    """The training responses as a finite float array ``(I, B)`` with a valid ``rank``."""
    values = np.asarray(responses, float)
    if values.ndim != 2 or values.shape[1] != len(reference.weight_nm) or not len(values) or not np.isfinite(values).all():
        raise ValueError('finite feature-by-wavelength training responses required')
    if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)) or not 1 <= rank < len(values):
        raise ValueError('rank must be a positive integer smaller than the number of training responses')
    return values


def _positive_vertex(weight_nm: np.ndarray, modes: np.ndarray) -> _PositiveRule:
    r"""A vertex :math:`x \ge 0` with :math:`\sum_b x_b [1, \phi_k(\lambda_b)] = \sum_b w_b [1, \phi_k(\lambda_b)]` (step 2).

    The rows are scaled by their largest entry; the defect is that of the
    scaled equations, and must stay below :data:`MOMENT_DEFECT_TOLERANCE`.
    """
    equations = np.vstack((np.ones(len(weight_nm)), modes))
    scales = np.max(abs(equations), axis=1)
    equations = equations / scales[:, None]
    reference_moments = equations @ weight_nm
    result = linprog(np.zeros(len(weight_nm)), A_eq=equations, b_eq=reference_moments,
                     bounds=(0, None), method='highs')
    if not result.success:
        raise ValueError('positive cubature solve failed: ' + result.message)
    chosen = np.flatnonzero(result.x > 0)
    defect = np.max(abs(equations[:, chosen] @ result.x[chosen] - reference_moments))
    if defect > MOMENT_DEFECT_TOLERANCE * max(1., weight_nm.sum()):
        raise ValueError('cubature mode conservation failed')
    return _PositiveRule(chosen=chosen, weights_nm=result.x[chosen], defect=float(defect))


def _omitted_energy_fraction(singular: np.ndarray, rank: int) -> float:
    r""":math:`\sum_{k > K}\sigma_k^2 / \sum_k\sigma_k^2`; the smallest normal float guards a rule without energy."""
    energy = singular**2
    return float(energy[rank:].sum() / max(energy.sum(), np.finfo(float).tiny))


def fit_response_cubature(reference: WavelengthQuadrature, responses: np.ndarray, rank: int, *,
                          metadata: dict | None = None) -> ResponseCubature:
    r"""The positive rule that integrates the constant and the first ``rank`` modes of ``responses`` exactly (steps 1-2).

    Parameters
    ----------
    reference : WavelengthQuadrature
        :math:`\lambda_b`, :math:`w_b`.
    responses : (I, B) array
        :math:`R_{ib}`, finite, without the weights :math:`w_b`; normalised
        by the caller to the norm it wants (the builder: unit total).
    rank : int
        :math:`K`, with :math:`1 \le K < I`. For :math:`K \ge B` the modes
        span every function on the :math:`B` nodes, the equations of step 2
        have the single solution :math:`x = w`, and the rule is ``reference``
        itself with ``rank`` :math:`B` in the record.
    metadata : dict or None
        Added to the record.

    Returns
    -------
    ResponseCubature
        The rule; its ``metadata`` has ``rank``, ``reference_nodes``,
        ``selected_nodes``, ``moment_defect``, ``fit_features`` (number of
        training responses), ``omitted_pod_energy_fraction``, and the
        constants ``positive_weights=True``, ``error_certified=False`` (the
        rule has no bound outside the span of the modes) and
        ``source_beta_approximated=False`` (the rule changes the wavelength
        nodes only, the cone of every :math:`\beta` is exact).

    Raises
    ------
    ValueError
        For responses that are not a finite ``(I, B)`` array, a ``rank``
        outside :math:`[1, I)`, a failed linear program or a
        defect above :data:`MOMENT_DEFECT_TOLERANCE`.

    Example
    -------
    Responses in the span of :math:`1, x, x^2`: three modes and at most
    four nodes integrate any of them exactly.

    >>> reference = WavelengthQuadrature.gauss_legendre(350.0, 610.0, 20)
    >>> x = (reference.wavelength_nm - 480.0) / 130.0
    >>> rule = fit_response_cubature(reference, np.random.default_rng(1).normal(size=(10, 3)) @ [x**0, x, x * x], 3)
    >>> len(rule.selected_indices) <= 4, bool(np.isclose(evaluate_cubature(rule, x**2), x**2 @ reference.weight_nm))
    (True, True)
    """
    # 0. the training set
    responses = _checked_training(reference, responses, rank)
    weight_nm = reference.weight_nm
    rank = min(int(rank), len(weight_nm))
    # 1. modes: R W^{1/2} = U Sigma V^T, phi_k = W^{-1/2} v_k
    pod = weighted_pod(responses, weight_nm, rank)
    # 2. positive rule: a vertex of sum_b x_b [1, phi_k] = sum_b w_b [1, phi_k], x >= 0
    rule = (_positive_vertex(weight_nm, pod.modes) if rank < len(weight_nm) else
            _PositiveRule(chosen=np.arange(len(weight_nm)), weights_nm=weight_nm.copy(), defect=0.0))
    reduced = WavelengthQuadrature(reference.wavelength_nm[rule.chosen], rule.weights_nm)
    info = dict(metadata or {}, rank=rank, reference_nodes=len(weight_nm), selected_nodes=len(rule.chosen),
                moment_defect=rule.defect, fit_features=len(responses), positive_weights=True,
                omitted_pod_energy_fraction=_omitted_energy_fraction(pod.singular_values, rank),
                error_certified=False, source_beta_approximated=False)
    return ResponseCubature(quadrature=reduced, selected_indices=rule.chosen, modes=pod.modes,
                            singular_values=pod.singular_values, metadata=info)


def evaluate_cubature(model: ResponseCubature, spectral_responses: np.ndarray) -> np.ndarray:
    r""":math:`\sum_{b \in \text{chosen}} x_b f(\lambda_b)` of responses on the reference nodes (step 3).

    Parameters
    ----------
    model : ResponseCubature
    spectral_responses : (..., B) array
        :math:`f(\lambda_b)` on all reference nodes.

    Returns
    -------
    (...) array
        The integrals.

    Example
    -------
    >>> reference = WavelengthQuadrature.gauss_legendre(350.0, 610.0, 9)
    >>> rule = fit_response_cubature(reference, np.stack([1 + a * reference.wavelength_nm for a in (0.1, 0.2, 0.3)]), 1)
    >>> bool(np.isclose(evaluate_cubature(rule, np.ones(9)), reference.weight_nm.sum()))
    True
    """
    f = np.asarray(spectral_responses, float)
    if f.shape[-1] != model.metadata['reference_nodes']:
        raise ValueError('reference wavelength dimension differs')
    return f[..., model.selected_indices] @ model.quadrature.weight_nm
