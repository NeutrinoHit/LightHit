r"""The response of the prompt orders: orders 0 and exactly 1 at every OM, its record and its file.

Why
---
:func:`lighthit.prompt.transport_prompt` computes orders 0 and 1 only.
Order :math:`\ge 2` comes from the RTE tables of the routes; a response that
held zeros in its place would read as no light. The response therefore keeps
the two orders apart (``charge_orders_pe``, ``bins_orders_pe``), says which
orders it computed (``computed_orders``) and refuses to hand out order
:math:`\ge 2` (:class:`OrderNotComputedError`). Step 8 of
:mod:`lighthit.prompt` fills it; :func:`response_metadata` writes the record
of the call: settings, optics, counts, ``order1_level`` and timings.

Notation
--------
=====================  ===============================  ==================
symbol                 name in the code                 unit
=====================  ===============================  ==================
:math:`q_0,\ q_1`      ``charge_orders_pe[:, 0]``,      pe
                       ``[:, 1]``
:math:`q_e`            ``selection_extra_charge``       pe
:math:`T`              ``threshold_pe``                 pe
:math:`N,\ E`          OMs, bin edges                   1
=====================  ===============================  ==================

Method
------
1. **Orders** (:class:`PromptTransportResponse`): :math:`q_0` and
   :math:`q_1` per OM at all times and per bin; ``active`` where
   :math:`q_0 + q_1 + q_e \ge T`.
2. **Selection** (:meth:`PromptTransportResponse.select`): orders ``0``,
   ``1`` or ``"0+1"`` as a :class:`PromptComponent`.
3. **File** (:meth:`PromptTransportResponse.save`,
   :meth:`PromptTransportResponse.load`): a compressed ``.npz`` with the
   schema :data:`RESPONSE_SCHEMA` and the record in JSON (:func:`json_value`).
4. **Record** (:func:`response_metadata`): computed orders, source and
   optics, OM selection, total and in-window charge, run settings and
   the order-1 record. See ``docs/prompt.md``.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .phase_functions import phase_record
from .prompt import thread_count
from .prompt_order0 import ballistic_backend

if TYPE_CHECKING:
    from .model import DetectorArray
    from .prompt import OMSelection, PromptConfig, PromptOMs, PromptSource
    from .prompt_units import Order1Charges
    from .transport import TransportKernel

__all__ = ["OrderNotComputedError", "PromptComponent", "PromptTransportResponse", "json_value",
           "response_metadata", "LEVEL_LEGEND", "RESPONSE_SCHEMA"]

#: Legend of ``order1_level`` in the metadata.
LEVEL_LEGEND = {"0": "not computed (beyond max distance)",
                "1": "coarse screen only (below threshold)",
                "2": "full resolution"}

#: Schema of :meth:`PromptTransportResponse.save`.
RESPONSE_SCHEMA = "lighthit/prompt-response/1"

_COMPUTED_ORDERS = (0, 1)


class OrderNotComputedError(ValueError):
    """Raised when a prompt response is asked for an order it never computed."""


@dataclass
class PromptComponent:
    """Orders selected from a :class:`PromptTransportResponse` (:meth:`PromptTransportResponse.select`).

    Attributes
    ----------
    charge_pe : (N,) array
        Charge of the selected orders, all times, pe.
    bins_pe : (N, E - 1) array
        Charge per time bin, pe.
    time_origin_ns : (N,) array
        Clock origin of every OM, ns.
    relative_time_edges_ns : (E,) array
        Bin edges from the origin, ns.
    active : (N,) bool array
        OMs above the threshold.
    orders : tuple of int
        The selected orders.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    time_origin_ns: np.ndarray
    relative_time_edges_ns: np.ndarray
    active: np.ndarray
    orders: tuple[int, ...]


@dataclass(frozen=True)
class _ViewerOrders:
    """Bins (N, E - 1, 3) and charge (N, 3) in pe, with a third placeholder slot."""

    bins_pe: np.ndarray
    charge_pe: np.ndarray
    computed_orders: list[int]


@dataclass
class PromptTransportResponse:
    """Orders 0 and exactly 1 at every OM; order >= 2 is not computed.

    Attributes
    ----------
    detector : lighthit.model.DetectorArray
        The OMs.
    relative_time_edges_ns : (E,) array
        Bin edges from the clock origin of every OM, ns.
    time_origin_ns : (N,) array
        Clock origin of every OM, ns.
    charge_orders_pe : (N, 2) array
        Charge of order 0 and of order 1 at all times, pe.
    bins_orders_pe : (N, E - 1, 2) array
        Charge per bin; filled for the ``active`` OMs (all computed OMs with
        ``compute_bins_for_all``). The charge outside the window is the
        difference to ``charge_orders_pe``.
    active : (N,) bool array
        Computed OMs with :math:`q_0 + q_1 + q_e \\ge T`.
    computed : (N,) bool array
        OMs within the distance of step 3.
    method : str
        ``"prompt"``.
    metadata : dict
        Settings, optics, counts, ``order1_level`` and timings.
    computed_orders : tuple of int
        ``(0, 1)``.

    Example
    -------
    >>> response = PromptTransportResponse(
    ...     detector=None, relative_time_edges_ns=np.array([0.0, 1.0]), time_origin_ns=np.zeros(1),
    ...     charge_orders_pe=np.array([[2.0, 1.0]]), bins_orders_pe=np.array([[[2.0, 0.5]]]),
    ...     active=np.ones(1, bool), computed=np.ones(1, bool), method="prompt", metadata={})
    >>> response.charge_pe, response.select("1").charge_pe
    (array([3.]), array([1.]))
    >>> response.bins_pe
    array([[2.5]])
    """
    detector: DetectorArray
    relative_time_edges_ns: np.ndarray
    time_origin_ns: np.ndarray
    charge_orders_pe: np.ndarray
    bins_orders_pe: np.ndarray
    active: np.ndarray
    computed: np.ndarray
    method: str
    metadata: dict
    computed_orders: tuple[int, ...] = _COMPUTED_ORDERS

    #: What the response says of order >= 2.
    ORDER_GE2 = "not computed"

    @property
    def charge_pe(self) -> np.ndarray:
        """Sum the two order columns at each OM, in pe, shape (N,).

        The :class:`PromptTransportResponse` example gives 2 + 1 = 3 pe.
        """
        return self.charge_orders_pe.sum(axis=1)

    @property
    def bins_pe(self) -> np.ndarray:
        """Sum the two order columns in each bin, in pe, shape (N, E - 1).

        The :class:`PromptTransportResponse` example gives 2 + 0.5 = 2.5 pe.
        """
        return self.bins_orders_pe.sum(axis=2)

    def select(self, component: int | str = "0+1") -> PromptComponent:
        """Orders ``0``, ``1`` or ``"0+1"`` (also ``"prompt"``); order >= 2 is refused.

        Parameters
        ----------
        component : int or str
            The orders.

        Returns
        -------
        PromptComponent

        Raises
        ------
        OrderNotComputedError
            For ``2``, ``">=2"`` or ``"all"``.

        Example
        -------
        >>> response = PromptTransportResponse(
        ...     detector=None, relative_time_edges_ns=np.array([0.0, 1.0]), time_origin_ns=np.zeros(1),
        ...     charge_orders_pe=np.array([[2.0, 1.0]]), bins_orders_pe=np.array([[[2.0, 0.5]]]),
        ...     active=np.ones(1, bool), computed=np.ones(1, bool), method="prompt", metadata={})
        >>> response.select(0).bins_pe, response.select("0+1").orders
        (array([[2.]]), (0, 1))
        >>> response.select(">=2")
        Traceback (most recent call last):
        ...
        lighthit.prompt_response.OrderNotComputedError: order >= 2 was not computed by transport_prompt; use ShowerTransport, MuonTransport or EventTransport for the full response
        """
        choices = {0: (0,), 1: (1,), "0": (0,), "1": (1,), "0+1": _COMPUTED_ORDERS,
                   "prompt": _COMPUTED_ORDERS}
        if component in (2, "2", ">=2", "all"):
            raise OrderNotComputedError(
                "order >= 2 was not computed by transport_prompt; use "
                "ShowerTransport, MuonTransport or EventTransport for the full response")
        if component not in choices:
            raise ValueError(f"component must be 0, 1, '0+1' or 'prompt', got {component!r}")
        selected = choices[component]
        charge_pe = self.charge_orders_pe[:, selected].sum(axis=1)
        bins_pe = self.bins_orders_pe[:, :, selected].sum(axis=2)
        return PromptComponent(charge_pe=charge_pe, bins_pe=bins_pe,
                               time_origin_ns=self.time_origin_ns,
                               relative_time_edges_ns=self.relative_time_edges_ns,
                               active=self.active, orders=selected)

    def save(self, path: str | Path) -> Path:
        """Write the response to a compressed ``.npz`` file.

        Parameters
        ----------
        path : str or Path
            The file; its folder is made.

        Returns
        -------
        Path
            The file.

        Raises
        ------
        ValueError
            If ``metadata`` gives another value to a schema key (``schema``,
            ``method``, ``computed_orders``, ``order_ge2``): :meth:`load`
            reads these keys, so a replaced one would make the file unreadable.

        Example
        -------
        :meth:`load` reads it back.

        >>> from tempfile import TemporaryDirectory
        >>> response = PromptTransportResponse(
        ...     detector=None, relative_time_edges_ns=np.array([0.0, 1.0]), time_origin_ns=np.zeros(1),
        ...     charge_orders_pe=np.array([[2.0, 1.0]]), bins_orders_pe=np.array([[[2.0, 0.5]]]),
        ...     active=np.ones(1, bool), computed=np.ones(1, bool), method="prompt", metadata={})
        >>> with TemporaryDirectory() as folder:
        ...     path = response.save(Path(folder) / "prompt.npz")
        ...     with np.load(path, allow_pickle=False) as archive:
        ...         archive["charge_orders_pe"].tolist()
        [[2.0, 1.0]]
        """
        # The schema keys describe the file and are read back by :meth:`load`;
        # caller metadata may repeat one of them but never replace it.
        schema = {"schema": RESPONSE_SCHEMA, "method": self.method,
                  "computed_orders": list(self.computed_orders), "order_ge2": self.ORDER_GE2}
        clashes = sorted(key for key in schema if key in self.metadata and self.metadata[key] != schema[key])
        if clashes:
            raise ValueError(f"metadata keys {clashes} are reserved for the response schema")
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {**self.metadata, **schema}
        np.savez_compressed(path, relative_time_edges_ns=self.relative_time_edges_ns,
                            time_origin_ns=self.time_origin_ns, charge_orders_pe=self.charge_orders_pe,
                            bins_orders_pe=self.bins_orders_pe, active=self.active, computed=self.computed,
                            computed_orders=np.asarray(self.computed_orders, int),
                            metadata=json.dumps(metadata, default=json_value))
        return path

    @classmethod
    def load(cls, path: str | Path, detector: DetectorArray) -> PromptTransportResponse:
        """Read a response written by :meth:`save`.

        Parameters
        ----------
        path : str or Path
            The file.
        detector : lighthit.model.DetectorArray
            The OMs of the response.

        Returns
        -------
        PromptTransportResponse

        Example
        -------
        >>> from tempfile import TemporaryDirectory
        >>> from lighthit.direct_ring import example_kernel
        >>> detector = example_kernel([[3.0, 0.0, 0.0]]).detector
        >>> response = PromptTransportResponse(
        ...     detector=detector, relative_time_edges_ns=np.array([0.0, 1.0]), time_origin_ns=np.zeros(1),
        ...     charge_orders_pe=np.array([[2.0, 1.0]]), bins_orders_pe=np.array([[[2.0, 0.5]]]),
        ...     active=np.ones(1, bool), computed=np.ones(1, bool), method="prompt", metadata={"note": "test"})
        >>> with TemporaryDirectory() as folder:
        ...     loaded = PromptTransportResponse.load(response.save(Path(folder) / "prompt.npz"), detector)
        >>> loaded.charge_orders_pe, loaded.metadata
        (array([[2., 1.]]), {'note': 'test'})
        """
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if metadata.get("schema") != RESPONSE_SCHEMA:
                raise ValueError("not a LightHit prompt response")
            orders = tuple(int(v) for v in archive["computed_orders"])
            if orders != _COMPUTED_ORDERS or metadata.get("order_ge2") != cls.ORDER_GE2:
                raise ValueError("prompt response must record computed_orders (0, 1) "
                                 "and order_ge2 'not computed'")
            if len(detector) != archive["charge_orders_pe"].shape[0]:
                raise ValueError("detector does not match the saved response")
            method = metadata.pop("method")
            for key in ("schema", "computed_orders", "order_ge2"):
                metadata.pop(key)
            return cls(detector=detector, relative_time_edges_ns=archive["relative_time_edges_ns"],
                       time_origin_ns=archive["time_origin_ns"], charge_orders_pe=archive["charge_orders_pe"],
                       bins_orders_pe=archive["bins_orders_pe"], active=archive["active"],
                       computed=archive["computed"], method=method, metadata=metadata, computed_orders=orders)

    def viewer_components(self) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Bins and charges padded to three orders for the viewer, and the computed orders.

        Returns
        -------
        components : (N, E - 1, 3) array
            Bins of orders 0, 1 and a placeholder for order >= 2, pe.
        charge : (N, 3) array
            The same for the charge.
        computed_orders : list of int
            ``[0, 1]``: tells the viewer that the third column is no
            physical zero.

        Example
        -------
        >>> response = PromptTransportResponse(
        ...     detector=None, relative_time_edges_ns=np.array([0.0, 1.0]), time_origin_ns=np.zeros(1),
        ...     charge_orders_pe=np.array([[2.0, 1.0]]), bins_orders_pe=np.array([[[2.0, 0.5]]]),
        ...     active=np.ones(1, bool), computed=np.ones(1, bool), method="prompt", metadata={})
        >>> bins_pe, charge_pe, computed_orders = response.viewer_components()
        >>> bins_pe.tolist(), charge_pe.tolist(), computed_orders
        ([[[2.0, 0.5, 0.0]]], [[2.0, 1.0, 0.0]], [0, 1])
        """
        orders = self._viewer_orders()
        return orders.bins_pe, orders.charge_pe, orders.computed_orders

    def _viewer_orders(self) -> _ViewerOrders:
        """Fill the two computed columns in the viewer's three-column layout."""
        om_count, bin_count = self.bins_orders_pe.shape[:2]
        bins_pe = np.zeros((om_count, bin_count, 3))
        bins_pe[:, :, :2] = self.bins_orders_pe
        charge_pe = np.zeros((om_count, 3))
        charge_pe[:, :2] = self.charge_orders_pe
        return _ViewerOrders(bins_pe=bins_pe, charge_pe=charge_pe, computed_orders=list(self.computed_orders))


def json_value(value: object) -> object:
    """A numpy value or a path as a value that :mod:`json` writes.

    Parameters
    ----------
    value : numpy array, numpy scalar or Path
        Value to encode.

    Returns
    -------
    list, scalar or str
        Array converted to a nested list, scalar converted to a Python
        scalar, or path converted to text. Other objects raise TypeError.

    Example
    -------
    >>> json_value(np.arange(2)), json_value(np.float64(0.5))
    ([0, 1], 0.5)
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating, np.bool_)):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def response_metadata(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                      acceptance: dict, oms: PromptOMs, selection: OMSelection, charge: np.ndarray,
                      bins: np.ndarray, active: np.ndarray, order1_result: Order1Charges,
                      compute_bins_for_all: bool, extra_charge_given: bool, compiled_before: dict,
                      timings: dict) -> dict:
    """The record of a call of :func:`lighthit.prompt.transport_prompt` (step 4).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Medium and detector that produced the response.
    prepared : lighthit.prompt.PromptSource
        Source elements after the spectral threshold, their cone model
        and the description of the OM clock origins.
    config : lighthit.prompt.PromptConfig
        Numerical settings and selection tolerances.
    tables : dict
        :func:`lighthit.prompt.spectral_tables`.
    acceptance : dict
        ``kernel.acceptance()``.
    oms : lighthit.prompt.PromptOMs
        Collection geometry, time bins and threshold in pe.
    selection : lighthit.prompt.OMSelection
        Computed OMs, including any kept beyond the distance cut, and
        the charge estimates (pe) used for this decision.
    charge : (N, 2) array
        Orders 0 and 1, pe.
    bins : (N, E - 1, 2) array
        Charge per relative time bin, pe, for orders 0 and 1.
    active : (N,) bool array
        OMs that reached the threshold, including the caller's extra charge.
    order1_result : lighthit.prompt_units.Order1Charges
        Charge and bin results, computation level per OM and algorithm record.
    compute_bins_for_all : bool
        Bins for every computed OM.
    extra_charge_given : bool
        ``selection_extra_charge`` was given.
    compiled_before : dict of bool
        :func:`lighthit.prompt.jit_state` before the call.
    timings : dict of float
        Wall time by step of :func:`lighthit.prompt.transport_prompt`, s.

    Returns
    -------
    dict
        Computed orders and the status of order >= 2, source counts and
        cone model, wavelength weights (nm) and optical coefficients (1/m),
        detector counts and acceptance, selection counts and threshold
        (pe), all-time and in-window charge totals (pe), run settings and
        timings (s), and the order-1 record. :data:`LEVEL_LEGEND` defines
        the per-OM values in ``order1_level``.

    Example
    -------
    Order 1 of a track 3 m from an OM, and its record:

    >>> import lighthit as lh
    >>> from lighthit import prompt
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> from lighthit.prompt_units import frozen_order1
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> settings = prompt.PromptConfig()
    >>> tables = prompt.spectral_tables(kernel)
    >>> acceptance = kernel.acceptance()
    >>> oms = prompt.PromptOMs.of(kernel)
    >>> prepared = prompt.prepare_source(kernel, track, settings, tables=tables, positions_m=oms.positions_m)
    >>> selection = prompt.select_oms(kernel, prepared, settings, tables=tables, oms=oms)
    >>> order1_result = frozen_order1(kernel, prepared, settings, tables=tables, oms=oms, work=selection.work,
    ...                               polynomial=prompt.acceptance_polynomial(acceptance["alpha"]),
    ...                               order0_pe=np.zeros(1))
    >>> charge = np.column_stack([np.zeros(1), order1_result.charge_pe])
    >>> bins = np.stack([np.zeros_like(order1_result.bins_pe), order1_result.bins_pe], axis=2)
    >>> record = response_metadata(kernel, prepared, settings, tables=tables, acceptance=acceptance, oms=oms,
    ...                            selection=selection, charge=charge, bins=bins, active=selection.computed,
    ...                            order1_result=order1_result, compute_bins_for_all=False,
    ...                            extra_charge_given=False, compiled_before={}, timings={})
    >>> record["prompt_algorithm"], record["computed_modules"], record["order1_level"]
    ('segment', 1, [2])
    """
    # 4. Record the source, optics, selection, charge, run and order 1.
    return {
        "computed_orders": list(_COMPUTED_ORDERS),
        "order_ge2": PromptTransportResponse.ORDER_GE2,
        **_source_record(prepared),
        **_optics_record(kernel, tables=tables, acceptance=acceptance),
        "prompt_config": asdict(config),
        **_selection_record(oms=oms, selection=selection, active=active,
                            compute_bins_for_all=compute_bins_for_all, extra_charge_given=extra_charge_given),
        "total_charge_pe": _charge_totals(charge),
        "window_charge_pe": _charge_totals(bins.sum(axis=1)),
        **_run_record(time_origin=prepared.time_origin, config=config,
                      compiled_before=compiled_before, timings=timings),
        **_order1_record(order1_result, om_count=len(oms.positions_m),
                         tolerance_pe=config.batch_charge_tolerance_pe),
    }


def _source_record(prepared: PromptSource) -> dict:
    elements = prepared.elements
    retained_elements = len(elements)
    return {
        "prompt_algorithm": prepared.algorithm,
        "source_type": type(prepared.source).__name__,
        "source_elements": retained_elements,
        "source_elements_original": prepared.original_elements,
        "source_elements_dropped_at_spectral_threshold": prepared.original_elements - retained_elements,
        "source_coefficient_fraction_dropped": prepared.coefficient_fraction_dropped,
        "reference_phase_index": float(elements.reference_phase_index),
        "cherenkov_cone": ("wavelength-dependent medium phase index" if prepared.spectral_cone
                           else "frozen at reference_phase_index (as the full path)"),
    }


def _optics_record(kernel: TransportKernel, *, tables: dict, acceptance: dict) -> dict:
    return {
        "medium": {"provenance": kernel.medium.provenance, **phase_record(kernel.medium.phase_function)},
        "wavelength_nm": tables["wavelength_nm"].tolist(),
        "wavelength_weight_nm": tables["weight_nm"].tolist(),
        "scattering_per_m": tables["mus"].tolist(),
        "absorption_per_m": tables["mua"].tolist(),
        "group_index": tables["group_index"].tolist(),
        "phase_index": tables["phase_index"].tolist(),
        "detector": {"modules": len(kernel.detector), "provenance": kernel.detector.provenance,
                     "acceptance_degree": int(acceptance["degree"]),
                     "acceptance_alpha": np.asarray(acceptance["alpha"], float).tolist(),
                     "acceptance_residual_above_degree": float(acceptance["residual_above_degree"])},
    }


def _selection_record(*, oms: PromptOMs, selection: OMSelection, active: np.ndarray,
                      compute_bins_for_all: bool, extra_charge_given: bool) -> dict:
    outside = ~selection.computed
    return {
        "threshold_pe": oms.threshold_pe,
        "max_distance_m": selection.max_distance_m,
        "computed_modules": int(selection.computed.sum()),
        "active_modules": int(active.sum()),
        "bins_for_all_computed_modules": bool(compute_bins_for_all),
        "selection_extra_charge_used": extra_charge_given,
        "omitted_beyond_max_distance": int(outside.sum()),
        "computed_beyond_max_distance": int(selection.extended.sum()),
        "omitted_estimate_max_pe": float(selection.estimate_pe[outside].max()) if np.any(outside) else 0.0,
    }


def _charge_totals(charge_pe: np.ndarray) -> dict[str, float]:
    return {"order0": float(charge_pe[:, 0].sum()), "order1": float(charge_pe[:, 1].sum())}


def _run_record(*, time_origin: str, config: PromptConfig, compiled_before: dict, timings: dict) -> dict:
    if config.ballistic_method == "external":
        ballistic = "not computed: order 0 supplied by the caller"
    else:
        backend = ballistic_backend()
        ballistic = f"point-module quadrature: {backend.__module__}.{backend.__name__}"
    return {
        "time_origin": time_origin,
        "ballistic": ballistic,
        # The order-1 algorithms of transport_prompt require Numba.
        "backend": "numba",
        "threads": thread_count(),
        "jit_warm_before_call": compiled_before,
        "timings": timings,
    }


def _order1_record(order1_result: Order1Charges, *, om_count: int, tolerance_pe: float) -> dict:
    record = dict(order1_result.metadata)
    omission = record.pop("order1_batch_omission", np.zeros((om_count, 2)))
    skipped_batches = omission[:, 0]
    omitted_charge_pe = omission[:, 1]
    record["order1_batch_screen"] = {
        "tolerance_pe_per_om": tolerance_pe,
        "skipped_batches_per_om": skipped_batches.astype(int).tolist(),
        "omitted_charge_estimate_pe_per_om": omitted_charge_pe.tolist(),
        "scope": "no batch is skipped by the first-entry order 1; the tolerance widens the screen selection",
    }
    # Where the aggregate has no profile, use the description from the
    # first spectral unit. An absent or empty unit list has no description.
    units = record.get("order1_by_wavelength")
    first_profile = units[0].get("order1_backward_profile") if units else None
    record.setdefault("order1_backward_profile", first_profile)
    record["order1_level"] = np.asarray(order1_result.level).tolist()
    record["order1_level_legend"] = LEVEL_LEGEND
    return record
