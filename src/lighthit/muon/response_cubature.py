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
=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`\lambda_b,\ w_b`    nodes and weights of the reference   nm, nm
                           rule (``reference``), :math:`b =
                           1..B`
:math:`R_{ib}`             training response :math:`i` at node  any
                           :math:`b` (``responses``)
:math:`W`                  :math:`\operatorname{diag}(w_b)`     nm
:math:`\sigma_k,\ v_k`     singular values and right singular   1
                           vectors of :math:`R W^{1/2}`
:math:`\phi_k`             modes :math:`W^{-1/2} v_k`,          1
                           :math:`k \le K` (``modes``)
:math:`x_b \ge 0`          weights of the new rule, nonzero on  nm
                           few nodes
=========================  ===================================  ==========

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
   its largest entry first. A vertex has at most :math:`K + 1` nonzero
   :math:`x_b`. The rule integrates the constant and every mode as the
   reference does; the largest defect of the equations must stay below
   :math:`10^{-7}\max(1, \sum_b w_b)`.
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
bins to 0.63 % (``experiments/ideas/response-cubature.toml``). Docs:
``docs/muon-ge2.md``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

from ..model import WavelengthQuadrature

__all__ = ["MOMENT_DEFECT_TOLERANCE", "ResponseCubature", "fit_response_cubature", "evaluate_cubature"]

#: Largest defect of the moment equations, relative to :math:`\max(1, \sum_b w_b)` (step 2).
#: Not derived: a margin above the roundoff of HiGHS (the bundle rule has
#: :math:`6\cdot 10^{-14}`); ``docs/muon-ge2.md``, "Numbers to measure".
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

    def validate_optics(self, kernel, *, recorded_contract: dict | None = None) -> None:
        """Refuse a kernel whose optics differ from those of the training (step 4).

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        recorded_contract : dict or None
            The full contract to compare with when the rule stores only its
            fingerprint (older files): that of the order-1 atlas, accepted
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
        :math:`K`, with :math:`1 \le K < \min(I, B)`.
    metadata : dict or None
        Added to the record.

    Returns
    -------
    ResponseCubature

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
    values = np.asarray(responses, float)
    weight = reference.weight_nm
    if values.ndim != 2 or values.shape[1] != len(weight) or not len(values) or not np.isfinite(values).all():
        raise ValueError('finite feature-by-wavelength training responses required')
    if isinstance(rank, (bool, np.bool_)) or not isinstance(rank, (int, np.integer)) or not 1 <= rank < min(values.shape):
        raise ValueError('rank must be a positive integer smaller than both matrix dimensions')
    # R W^{1/2} = U Sigma V^T, phi_k = W^{-1/2} v_k
    _, singular, vt = np.linalg.svd(values * np.sqrt(weight)[None, :], full_matrices=False)
    modes = vt[:rank] / np.sqrt(weight)[None, :]
    # sum_b x_b [1, phi_k(lambda_b)] = sum_b w_b [1, phi_k(lambda_b)], rows scaled by their largest entry
    equations = np.vstack((np.ones(len(weight)), modes))
    scales = np.max(abs(equations), axis=1)
    equations = equations / scales[:, None]
    rhs = equations @ weight
    result = linprog(np.zeros(len(weight)), A_eq=equations, b_eq=rhs, bounds=(0, None), method='highs')
    if not result.success:
        raise ValueError('positive cubature solve failed: ' + result.message)
    chosen = np.flatnonzero(result.x > 0)
    reduced = reference.__class__(reference.wavelength_nm[chosen], result.x[chosen])
    defect = np.max(abs(equations[:, chosen] @ result.x[chosen] - rhs))
    if defect > MOMENT_DEFECT_TOLERANCE * max(1., weight.sum()):
        raise ValueError('cubature mode conservation failed')
    # the smallest normal float in the denominator: 0 for a rule without energy
    info = dict(metadata or {}, rank=int(rank), reference_nodes=len(weight), selected_nodes=len(chosen),
                moment_defect=float(defect), fit_features=len(values), positive_weights=True,
                omitted_pod_energy_fraction=float((singular[rank:]**2).sum() / max((singular**2).sum(), np.finfo(float).tiny)),
                error_certified=False, source_beta_approximated=False)
    return ResponseCubature(quadrature=reduced, selected_indices=chosen, modes=modes, singular_values=singular,
                            metadata=info)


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
    values = np.asarray(spectral_responses, float)
    if values.shape[-1] != model.metadata['reference_nodes']:
        raise ValueError('reference wavelength dimension differs')
    return values[..., model.selected_indices] @ model.quadrature.weight_nm
