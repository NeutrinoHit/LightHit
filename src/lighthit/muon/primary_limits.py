r"""Limits of the finite-track tables and of the order-1 light left out of a primary muon.

Why
---
The tables hold the cone and the clock of a muon of :math:`\beta = 1`. A piece of
a real track may use them only while its cone and its speed are close enough.
The order-1 light of a piece outside the tables is integrated directly unless
its bound is far below the threshold. This module holds those limits in one
place.

Notation
--------
==========================  =======================  ================================================
symbol                      name in the code         meaning, unit
==========================  =======================  ================================================
:math:`\Delta\theta`        ``cone_rad``             change of the Cherenkov angle from
                                                     :math:`\beta = 1`, rad
:math:`|1 - \beta|`         ``beta_gap``             change of the speed
:math:`Q_{\rm budget}`      ``tail_pe``              order-1 charge left out per OM, pe
--                          ``margin``               factor on the charge that selects the OMs for
                                                     time profiles
--                          ``fold_residual``        relative residual of the band fold
==========================  =======================  ================================================

Method
------
:data:`LIMITS` is the set used by the route. See
docs/muon-primary-transport.md, "Primary limits".
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PrimaryLimits:
    """Limits of the queries (``docs/muon-primary-transport.md``, "Primary limits").

    Every field is a setting of a method, not a measured constant; the
    measurement that supports each value is named in its comment.
    """
    #: Largest change of the order-1 cone from beta = 1, rad: the atlas
    #: holds the cone of beta = 1. At 1e-6 rad the cut leaves out 0 of 35
    #: fitted chords at 1 TeV and 15 of 33 at 300 GeV (measured by
    #: ``scripts/shower_basis/probe_direct_ge2_backend.py INPUTS``, which logs
    #: the counts of both cuts; ``docs/muon-primary-transport.md``).
    cone_rad: float = 1e-6
    #: Largest speed change :math:`|1 - \beta|` for the order >= 2 base row,
    #: from the same measurement: it leaves out 0 and 2 of the chords.
    beta_gap: float = 1e-5
    #: Budget of the order-1 charge left out per OM, pe. The largest omitted
    #: bounds of the 1 TeV and 300 GeV samples were 3.98e-7 and 9.71e-7 pe,
    #: below it (the same command logs them; the bound against the direct
    #: order 1 is checked by ``scripts/check_primary_bounds.py``).
    tail_pe: float = 1e-6
    #: Factor on the nonnegative charge score that selects the OMs for time
    #: profiles. A score short of the final charge by the fraction
    #: :math:`1 - 1/\text{margin}` (4.76 % for 1.05) still reaches the
    #: threshold; the charge changes after the selection by the time refinements.
    #: A setting, not a measurement: the size of the refinements is logged per
    #: OM as ``q1_beta_selected_charge_refinement_pe`` in the metadata, and
    #: the margin is described in ``docs/muon-primary-transport.md``, "Primary limits".
    margin: float = 1.05
    #: Largest relative residual of the band fold over the degrees (the
    #: fold of the prepared pack, ``docs/computation.md``, "band fold"). A
    #: tolerance of the method: at 1e-3 the prepared fold gave a relative
    #: spectral error 2.481e-5 against all bands (``docs/muon-primary-transport.md``,
    #: "Direct rules", measured by the same probe script).
    fold_residual: float = 1e-3


LIMITS = PrimaryLimits()
