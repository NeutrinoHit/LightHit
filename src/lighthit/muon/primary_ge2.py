r"""Orders :math:`\ge 2` of the primary muon at the optical modules (OMs): charge, spectrum, time bins.

Why
---
As for order 1, the charge is computed first at every OM and the spectrum only
where a time profile is needed. A track table answers for a muon close to
:math:`\beta = 1`, a second one corrects its charge for slower pieces, and the
other intervals are integrated directly on the point kernels of the radiative
transfer equation (RTE).

Notation
--------
==============================  ======================  ================================================
symbol                          name in the code        meaning, unit
==============================  ======================  ================================================
:math:`q_{\ge2}`                ``charge_pe``           all-time charge per OM, pe
:math:`S(\omega)`               ``spectra_pe``          spectrum per OM from its time zero, pe
:math:`\omega`                  ``omega_per_ns``        angular frequency of the tables, rad/ns
:math:`\delta = 1/\beta - 1`    not stored              slowness of a piece
:math:`h_0, h_1, h_2`           modes of the table      charge as :math:`h_0 + h_1\delta + h_2\delta^2`
:math:`\alpha,\ \alpha_{ref}`   ``clock_ns_per_m``      clocks of the piece and of the table row, ns/m
:math:`t_c`                     ``closest_ns``          time of the closest approach, ns
==============================  ======================  ================================================

Method
------
**Charge** (:func:`ge2_charge`):

1. An interval of the table gives the difference of the stored primitive at its
   ends times :math:`c_0'`.
2. The other intervals of a slower muon take the charge
   :math:`h_0 + h_1\delta + h_2\delta^2`
   (:mod:`lighthit.muon.ge2_charge_beta_atlas`). Its signs are kept: a truncated
   expansion in angles can give small negative parts. Non-finite answers go to
   step 3.
3. The rest is integrated directly, one interval at a time
   (:class:`lighthit.muon.direct_ge2.DirectGe2`).
4. Pieces slower than both tables are compiled into one source for all OMs
   (:func:`lighthit.muon.ge2_beta_response.transport_ge2_tail_batch`).

**Spectrum** (:func:`ge2_spectra`) at the selected OMs:

5. Intervals of the table read :math:`S(\omega)` with the clock matched at the
   midpoint (:meth:`lighthit.muon.primary_paths.TimedIntervals.shifted_closest_ns`),
   if :math:`|\alpha - \alpha_{ref}|(u_h - u_l)/2 \le` ``RESIDUAL_CLOCK_NS``.
6. The others are integrated directly with their own cone and clock. Where the
   table gave the charge before, the integral replaces it,

   .. math:: q_{\ge2} \mathrel{+}= \mathrm{Re}\,S_{direct}(0) - q_{table} .

**Time bins** (:func:`ge2_bins`):

7. The spectrum is resampled by a cubic spline to the readout frequencies and
   integrated over the bins (:func:`lighthit.readout.inverse_bins`).

See docs/muon-primary-transport.md and docs/muon-route.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.interpolate import CubicSpline

from ..readout import inverse_bins
from . import ge2_beta_response
from .direct_ge2 import DirectGe2
from .filon_ge2 import TrackIntegral
from .first_time_beta import RESIDUAL_CLOCK_NS
from .primary_paths import PrimaryPaths, TimedIntervals, joined, published_rows
from .step_time import timed

if TYPE_CHECKING:
    from ..transport import TransportKernel
    from .ge2_charge_beta_atlas import Ge2ChargeBetaAtlas
    from .track_ge2_atlas import DiskTrackGe2Atlas
    from .track_pieces import TrackPieces


@dataclass(frozen=True)
class Ge2Tables:
    r"""What answers for orders >=2.

    Attributes
    ----------
    base : DiskTrackGe2Atlas
        Charge and spectrum primitives of :math:`\beta = 1`.
    slow : Ge2ChargeBetaAtlas or None
        Charge modes in :math:`\delta`; None when no piece needs them.
    direct : DirectGe2
        Integrals without a track table.
    """
    base: DiskTrackGe2Atlas
    slow: Ge2ChargeBetaAtlas | None
    direct: DirectGe2


class SlowCharge(NamedTuple):
    r"""Charge from the modes in :math:`\delta` (step 2).

    Attributes
    ----------
    rows : TimedIntervals
        Intervals the modes answer.
    charge_pe : (M,) array
        The answers, pe; signed, and non-finite where the modes fail.
    """
    rows: TimedIntervals
    charge_pe: np.ndarray


@dataclass(frozen=True)
class Ge2Charge:
    r"""Charge of orders >=2 before the spectra.

    Attributes
    ----------
    charge_pe : (N,) array
        :math:`q_{\ge2}`, pe.
    slow : SlowCharge or None
        The answers of the modes, None when none was asked.
    direct_rows : int
        Intervals integrated one at a time.
    batch : dict or None
        Record of the compiled source of step 4, None without such pieces.
    metadata : dict
        Seconds of the step.
    """
    charge_pe: np.ndarray
    slow: SlowCharge | None
    direct_rows: int
    batch: dict | None
    metadata: dict = field(default_factory=dict)


@dataclass(frozen=True)
class Ge2Spectra:
    r"""Spectra of orders >=2 at the selected OMs, and the charge that follows from them.

    Attributes
    ----------
    charge_pe : (N,) array
        :math:`q_{\ge2}` after the direct spectra, pe.
    spectra_pe : (N, F) complex array
        :math:`S(\omega)` from the time zero of every OM, pe.
    refused_rows, direct_rows : int
        Intervals of the table with another clock, and intervals outside it.
    metadata : dict
        Seconds of the step.
    """
    charge_pe: np.ndarray
    spectra_pe: np.ndarray
    refused_rows: int
    direct_rows: int
    metadata: dict = field(default_factory=dict)


def slow_modes(track: TrackPieces, table: Ge2ChargeBetaAtlas | None) -> Ge2ChargeBetaAtlas | None:
    r"""The charge modes in :math:`\delta`, if a piece above their smallest speed needs them."""
    if table is None:
        return None
    needs = ~track.relativistic & (track.elements.beta >= table.metadata['beta_min']) & track.one_particle
    return table if needs.any() else None


def table_charge(tables: Ge2Tables, rows: TimedIntervals) -> np.ndarray:
    """Difference of the stored primitives at the ends of every interval times its light per metre, pe.

    The tables integrate along the flight, where ``u = z - s`` falls, so an
    interval starts at ``u_high`` and ends at ``u_low``. Their look is the OM
    normal reversed, as in :attr:`lighthit.prompt.PromptOMs.looks`.
    """
    if tables.slow is None:
        return tables.base.segment_charge_many(impact_m=rows.rho_m, look=-rows.normal, u_start_m=rows.high_m,
                                               u_end_m=rows.low_m, coefficient0_per_m=rows.density)
    return tables.slow.segment_charge_many(rho=rows.rho_m, looks=-rows.normal, a=rows.high_m, b=rows.low_m,
                                           beta=rows.beta, coefficient0_per_m=rows.density)


@timed(wall='ge2_charge_seconds')
def ge2_charge(paths: PrimaryPaths, tables: Ge2Tables, track: TrackPieces, *, origins_ns: np.ndarray,
               compile_slow: bool, cell_m: float) -> Ge2Charge:
    """All-time charge of orders >=2 at every OM (steps 1 to 4).

    Parameters
    ----------
    paths : PrimaryPaths
        Intervals inside the table, and the rest of the radial shell.
    tables : Ge2Tables
        What answers for them.
    track : TrackPieces
        The pieces of ``paths``.
    origins_ns : (N,) array
        Time zero of every OM, ns.
    compile_slow : bool
        Compile the pieces slower than both tables into one source; otherwise
        their intervals are integrated one at a time.
    cell_m : float
        Cell of that source along the track, m.

    Returns
    -------
    Ge2Charge
    """
    rest = paths.ge2_rest
    charge_pe = np.zeros(len(origins_ns))
    compiled = np.zeros(len(track), bool)
    if compile_slow:
        compiled = ~track.relativistic
        if tables.slow is not None:
            compiled &= ~track.one_particle | (track.elements.beta < tables.slow.metadata['beta_min'])

    # 1. Differences of the primitives of the table.
    if len(paths.ge2):
        np.add.at(charge_pe, paths.ge2.om, table_charge(tables, paths.ge2))

    # 2. Charge modes of slower pieces. A piece cut in two by the inner ball counts as answered when either
    # part has a finite answer, so a part that failed beside a finite one is not integrated in step 3.
    slow = None
    answered = np.zeros(len(rest), bool)
    if tables.slow is not None and len(rest):
        asked = track.one_particle[rest.index] & ~compiled[rest.index]
        asked[asked] = tables.slow.supports_many(rho=rest.rho_m[asked], beta=rest.beta[asked],
                                                 a=rest.high_m[asked], b=rest.low_m[asked])
        if asked.any():
            rows = rest.take(asked)
            slow = SlowCharge(rows, table_charge(tables, rows))
            finite = np.isfinite(slow.charge_pe)
            np.add.at(charge_pe, rows.om[finite], slow.charge_pe[finite])
            pair = rest.om * len(track) + rest.index
            answered = np.isin(pair, pair[asked][finite])

    # 3. Direct integrals, one interval at a time.
    direct_rows = np.flatnonzero(~compiled[rest.index] & ~answered)
    for i in direct_rows:
        charge_pe[rest.om[i]] += tables.direct(**interval_of(rest, i), full=False)[0].real

    # 4. The slowest pieces as one source for all OMs.
    batch = None
    if compiled.any():
        light = ge2_beta_response.transport_ge2_tail_batch(
            tables.direct.kernel, track.elements.subset(compiled), tables.direct.directory, cell_m=cell_m,
            time_origin_ns=origins_ns)
        charge_pe += light.charge_pe
        batch = light.metadata
    return Ge2Charge(charge_pe=charge_pe, slow=slow, direct_rows=len(direct_rows), batch=batch)


def interval_of(rows: TimedIntervals, i: int) -> dict:
    """Keywords of :meth:`lighthit.muon.direct_ge2.DirectGe2.__call__` for the row ``i``."""
    return dict(rho=rows.rho_m[i], look=-rows.normal[i], beta=rows.beta[i], clock=rows.clock_ns_per_m[i],
                lo=rows.low_m[i], hi=rows.high_m[i], density=rows.density[i], closest=rows.closest_ns[i])


def direct_spectra(direct: DirectGe2, rows: TimedIntervals) -> np.ndarray:
    """Spectra of the rows with their own cones and clocks, (M, F), pe (step 6)."""
    if direct.quadrature == 'fixed12':
        return np.array([direct(**interval_of(rows, i), full=True) for i in range(len(rows))])
    return direct.many([
        TrackIntegral(rho_m=rows.rho_m[i], look=-rows.normal[i], beta=rows.beta[i],
                      clock_ns_per_m=rows.clock_ns_per_m[i], low_m=rows.low_m[i], high_m=rows.high_m[i],
                      density=rows.density[i], closest_ns=rows.closest_ns[i]) for i in range(len(rows))])


@timed(wall='ge2_time_seconds')
def ge2_spectra(paths: PrimaryPaths, tables: Ge2Tables, charge: Ge2Charge, *, compute: np.ndarray) -> Ge2Spectra:
    """Spectra of orders >=2 at the selected OMs (steps 5 and 6).

    Parameters
    ----------
    paths : PrimaryPaths
        Intervals inside the table, and the rest of the radial shell.
    tables : Ge2Tables
        What answers for them.
    charge : Ge2Charge
        Steps 1 to 4.
    compute : (N,) bool array
        The selected OMs.

    Returns
    -------
    Ge2Spectra
    """
    charge_pe = charge.charge_pe.copy()
    spectra_pe = np.zeros((len(compute), len(tables.base.omega_per_ns)), complex)

    # 5. Rows of the table with the clock matched at their midpoints.
    rows = paths.ge2.take(compute[paths.ge2.om])
    reference = float(tables.base.metadata['clock_ns_per_m'])
    matched = published_rows(tables.base, rows, rows.residual_ns(reference) <= RESIDUAL_CLOCK_NS, charge_only=False)
    if matched.any():
        stored = rows.take(matched)
        np.add.at(spectra_pe, stored.om, tables.base.segment_many(
            impact_m=stored.rho_m, look=-stored.normal, u_start_m=stored.high_m, u_end_m=stored.low_m,
            closest_time_ns=stored.shifted_closest_ns(reference), coefficient0_per_m=stored.density))

    # 6. Direct spectra of the refused rows, then of the intervals outside the table.
    refused = rows.take(~matched)
    outside = paths.ge2_rest.take(compute[paths.ge2_rest.om])
    direct = joined([refused, outside])
    if len(direct):
        values_pe = direct_spectra(tables.direct, direct)
        np.add.at(spectra_pe, direct.om, values_pe)
    if len(refused):
        previous_pe = table_charge(tables, refused)
        known = ~np.isnan(previous_pe)
        change_pe = values_pe[:len(refused), 0].real - previous_pe
        np.add.at(charge_pe, refused.om[known], change_pe[known])
    return Ge2Spectra(charge_pe=charge_pe, spectra_pe=spectra_pe, refused_rows=len(refused),
                      direct_rows=len(outside))


def ge2_bins(kernel: TransportKernel, spectra_pe: np.ndarray, *, omega_per_ns: np.ndarray,
             compute: np.ndarray) -> np.ndarray:
    r"""Charge of orders :math:`\ge 2` in the relative time bins of the selected OMs (step 7).

    Parameters
    ----------
    kernel : TransportKernel
        Readout frequencies and time edges.
    spectra_pe : (N, F) complex array
        :math:`S(\omega)` from the time zero of every OM, pe.
    omega_per_ns : (F,) array
        :math:`\omega`, rad/ns.
    compute : (N,) bool array
        The selected OMs.

    Returns
    -------
    (N, B) array
        pe; zero at the other OMs.
    """
    edges_ns = np.asarray(kernel.config.relative_time_edges_ns)
    readout_per_ns = getattr(kernel.config, 'readout_omega_per_ns', None)
    readout_per_ns = omega_per_ns if readout_per_ns is None else np.asarray(readout_per_ns)
    bins_pe = np.zeros((len(compute), len(edges_ns) - 1))
    if compute.any():
        resampled = CubicSpline(omega_per_ns, spectra_pe[compute].T, axis=0)(readout_per_ns)
        bins_pe[compute] = inverse_bins(readout_per_ns, resampled, edges_ns)
    return bins_pe
