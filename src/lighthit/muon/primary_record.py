"""Metadata of the primary muon: work, settings and the limits of the answer.

Why
---
The record says how many intervals each table answered, what was integrated
directly, what was left out and with which settings. It is made here from the
finished steps, so that the functions of the physics hold none of it.

Notation
--------
==============================  ==============================================================
key                             meaning
==============================  ==============================================================
``q1_...``, ``ge2_...``         order 1 and orders >=2
``..._cached_pairs``            pairs (OM, interval) answered by a table of beta = 1
``q1_beta_...``, ``ge2_beta``   answers of the corrections for beta < 1
``..._fallback_...``            pairs or OMs that needed something else
``timings``                     wall seconds of every step
==============================  ==============================================================

Method
------
1. :func:`primary_record` collects the counts from the results of the steps of
   :mod:`lighthit.muon.universal_primary`.
2. The seconds of the whole call are added by the wrapper
   :func:`lighthit.muon.step_time.timed`.

See docs/muon-primary-transport.md and docs/muon-route.md, "Times and counters".
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .first_charge_beta_atlas import FirstChargeBetaAtlas
    from .ge2_charge_beta_atlas import Ge2ChargeBetaAtlas
    from .primary_ge2 import Ge2Charge, Ge2Spectra, Ge2Tables, SlowCharge
    from .primary_order1 import Order1Charge, Order1Profiles, Order1Tables
    from .primary_paths import PrimaryPaths


def order1_record(tables: Order1Tables, charge: Order1Charge, profiles: Order1Profiles) -> dict:
    """Counts of order 1: corrected tails, direct integrals and time profiles."""
    slow = charge.slow
    return dict(
        q1_beta_charge_pairs=int(slow.valid.sum()), q1_beta_failed_pairs=int((~slow.valid).sum()),
        q1_direct_charge_oms=len(slow.rest), q1_charge_deferred_to_time=charge.deferred,
        q1_fallback_time_oms=profiles.ray_oms, q1_cone_line_oms=profiles.line_oms,
        q1_time_beta_cached_pieces=profiles.anchored_pieces, q1_time_fallback_pairs=profiles.direct_rows,
        q1_beta_selected_charge_refinement_pe=profiles.refinement_pe.tolist(),
        q1_beta_charge_metadata=None if tables.slow is None else tables.slow.metadata,
        q1_beta_charge_active=tables.slow is not None, q1_time_row_loads=tables.base.time_row_loads)


def ge2_record(tables: Ge2Tables, charge: Ge2Charge, spectra: Ge2Spectra) -> dict:
    """Counts of orders >=2: corrected charges, direct integrals and spectra."""
    base, direct = tables.base, tables.direct
    return dict(
        **slow_charge_record(charge.slow, oms=len(charge.charge_pe)),
        ge2_direct_charge_pairs=charge.direct_rows, beta_charge_batch=charge.batch,
        ge2_time_fallback_pairs=spectra.refused_rows, ge2_direct_time_pairs=spectra.direct_rows,
        ge2_direct_backend=direct.backend, ge2_direct_quadrature=direct.quadrature,
        ge2_direct_timings=direct.timings,
        ge2_row_io_statistics=getattr(base, 'io_statistics', {}), ge2_row_io_log=getattr(base, 'row_io_log', []),
        ge2_beta_charge_metadata=None if tables.slow is None else tables.slow.metadata,
        ge2_beta_charge_active=tables.slow is not None, ge2_time_row_loads=base.full_row_loads)


def slow_charge_record(slow: SlowCharge | None, *, oms: int) -> dict:
    """Answers of the charge modes: pieces charged, negative parts per OM, and failures.

    Example
    -------
    One OM and three intervals of two pieces; the last answer failed:

    >>> from types import SimpleNamespace
    >>> rows = SimpleNamespace(om=np.zeros(3, int), index=np.array([0, 0, 1]))
    >>> slow = SimpleNamespace(rows=rows, charge_pe=np.array([.5, -.1, np.nan]))
    >>> record = slow_charge_record(slow, oms=1)
    >>> record['ge2_beta_charge_pairs'], record['ge2_beta_nonfinite_fallbacks']
    (1, 1)
    >>> record['ge2_beta_negative_pair_mass_pe']
    [0.1]
    """
    if slow is None:
        return dict(ge2_beta_charge_pairs=0, ge2_beta_negative_reconstructions=0,
                    ge2_beta_negative_pair_mass_pe=[0.] * oms, ge2_beta_nonfinite_fallbacks=0)
    finite = np.isfinite(slow.charge_pe)
    negative = finite & (slow.charge_pe < 0)
    negative_pe = np.zeros(oms)
    np.add.at(negative_pe, slow.rows.om[negative], abs(slow.charge_pe[negative]))
    charged = set(zip(slow.rows.om[finite].tolist(), slow.rows.index[finite].tolist()))
    return dict(ge2_beta_charge_pairs=len(charged), ge2_beta_negative_reconstructions=int(negative.sum()),
                ge2_beta_negative_pair_mass_pe=negative_pe.tolist(), ge2_beta_nonfinite_fallbacks=int((~finite).sum()))


def primary_record(paths: PrimaryPaths, *, charge_orders_pe: np.ndarray, active: np.ndarray, compute: np.ndarray,
                   budget_pe: float, margin: float, steps: int, pieces: int,
                   first_beta: FirstChargeBetaAtlas | None, ge2_beta: Ge2ChargeBetaAtlas | None,
                   order1: Order1Tables, ge2: Ge2Tables, cubature_metadata: dict | None) -> dict:
    """Settings, coverage of the tables and the limits of the answer.

    Parameters
    ----------
    paths : PrimaryPaths
        Coverage and the order-1 charge left out.
    charge_orders_pe : (N, 3) array
        The answer, pe.
    active, compute : (N,) bool arrays
        OMs above the threshold, and OMs with time profiles.
    budget_pe, margin : float
        Budget of the order-1 charge left out, pe, and the selection margin.
    steps, pieces : int
        Geant4 steps of the primary, and fitted pieces.
    first_beta, ge2_beta : optional
        The corrections for beta < 1 that the caller gave.
    order1, ge2 : Order1Tables, Ge2Tables
        What answered.
    cubature_metadata : dict or None
        Record of the reduced wavelength nodes.

    Returns
    -------
    dict
    """
    resident = sum(table.resident_bytes for table in (order1.base, ge2.base, ge2_beta, first_beta)
                   if table is not None)
    return dict(
        primary_only=True, computed_orders=[0, 1, '>=2'], secondaries_computed=False,
        source_steps=steps, source_pieces=pieces, modules=len(active), active=int(active.sum()),
        time_computed_mask=compute.tolist(), q1_cached_pairs=len(paths.order1), ge2_cached_pairs=len(paths.ge2),
        q1_fallback_oms=len(paths.tails), ge2_fallback_pairs=len(paths.ge2_rest),
        q1_charge_response_cubature=cubature_metadata,
        q1_beta_charge_requested=first_beta is not None, ge2_beta_charge_requested=ge2_beta is not None,
        q1_omitted_bound_pe=paths.omitted_pe.tolist(), q1_tail_budget_pe=budget_pe,
        ge2_near_field_oms=sorted(paths.near_oms), ge2_near_field_radius_m=paths.inner_radius_m,
        negative_charge_counts=(charge_orders_pe < 0).sum(0).tolist(), selection_margin=margin,
        atlas_resident_bytes=resident,
        limits=['>=2 inherits finite radial window and original RTE spectral/angular errors',
                'atlas interpolation is validated numerically, not a certified transport error bound',
                'time profiles outside the computed mask are not evaluated'])
