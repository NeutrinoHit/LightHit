r"""Settings of the axial-slice basis of an order :math:`\ge 2` source, and what each setting costs in accuracy.

Why
---
The order :math:`\ge 2` light of a shower or of a slow muon piece is computed
from an axial-slice basis of its source (:mod:`lighthit.axial_slices`): the
light on slices of the principal axis, a five-point stencil across it and a
time lattice, contracted with the directional kernel
(:mod:`lighthit.basis_response`). :class:`ShowerBasis` holds the choices of
that basis for the routes that build it: the shower route
(:mod:`lighthit.shower`, through :mod:`lighthit.shower.ge2`) and the hybrid of
prompt orders and basis (:func:`lighthit.hybrid_basis.transport_hybrid_basis`,
which the muon route calls for the slow pieces of a stopping muon).

Notation
--------
======================  ===============================  ======
symbol                  name in the code                 unit
======================  ===============================  ======
:math:`h`               ``cell_m``                       m
:math:`s`               ``stencil_m``                    m
:math:`\rho_{thin}`     ``stencil_threshold_m``          m
:math:`\Delta t`        ``time_step_ns``                 ns
:math:`r_{max}`         ``radial_high_m``                m
:math:`\varepsilon`     ``apply_tolerance_pe``           pe
:math:`\omega`          frequency                        rad/ns
======================  ===============================  ======

Method
------
The steps of the basis are in :mod:`lighthit.axial_slices`; the fields here
choose among their options:

1. **Slices**: spacing :math:`h` and the axial Lagrange order (1 or 3);
   error :math:`|K''|h^2/8` (linear) or :math:`3|K''''|h^4/128` (cubic) of
   the kernel :math:`K` along the axis.
2. **Across the axis**: a five-point stencil of arm :math:`s` (exact in the
   zeroth, first and diagonal second moments) or every point on the axis;
   a slice whose light lies within :math:`\rho_{thin}` of the axis (rms
   distance :math:`\sqrt{|M_{xx} + M_{yy}|/|M_0|}`) keeps one point at its
   centroid.
3. **Time lattice**: :math:`e^{i\omega t}` interpolated from ticks
   :math:`\Delta t` apart: nearest, linear (phase error at most
   :math:`(\omega\Delta t)^2/8`) or cubic (at most
   :math:`3(\omega\Delta t)^4/128`); pointwise bounds on the source phase,
   :func:`lighthit.axial_slices.time_lattice`.
4. **Radial reach**: points beyond :math:`r_{max}` of an OM are left out
   and their light is estimated (:mod:`lighthit.radial_tail`).
5. **Muon pieces** (hybrid only): a straight primary track as an axial
   :math:`m = 0` component, wavelength bands that share their points
   applied together, and a pair screen of tolerance :math:`\varepsilon`.

Measured on the shower route against a finer reference (order :math:`\ge 2`
bin L1 of the default basis 0.309 % on a 100 GeV electron and 0.044 % on a
100 GeV pion): each field below names its measurement. Documentation:
docs/shower-route.md, "Axial-slice basis"; docs/accuracy.md.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["ShowerBasis"]


@dataclass(frozen=True)
class ShowerBasis:
    r"""Settings of the order :math:`\ge 2` axial-slice basis.

    Example
    -------
    >>> ShowerBasis().cell_m, ShowerBasis(transverse="collapse").transverse
    (0.25, 'collapse')
    """

    cell_m: float = 0.25
    r""":math:`h`, m: slice spacing along the axis. 0.125 m changed order
    :math:`\ge 2` L1 against the reference from 0.309 % to 0.339 % (electron) at
    1.15 times the wall time, 0.5 m raised it to 0.584 % (electron) and 0.605 %
    (pion) (``experiments/ideas/shower-basis-cell.toml``)."""

    axial_order: int = 3
    r"""1 (linear) or 3 (cubic) Lagrange weights of the slices. Linear raised
    order :math:`\ge 2` L1 from 0.309 % to 0.356 % (electron) and from 0.044 %
    to 0.636 % (pion) and saved no time
    (``experiments/ideas/shower-basis-axial-order.toml``)."""

    transverse: str = "stencil"
    r"""``"stencil"`` (five points per wide slice) or ``"collapse"`` (every
    point on the axis). Collapsing raised order :math:`\ge 2` L1 from 0.309 %
    to 1.11 % (electron) and from 0.044 % to 18.2 % (pion) for 0.87 and 0.66
    of the wall time (``experiments/ideas/shower-basis-transverse.toml``)."""

    stencil_m: float = 0.2
    r""":math:`s`, m: arm of the stencil. Any :math:`s > 0` keeps the five
    moments; the centre weight :math:`M_0 - (M_{xx} + M_{yy})/s^2` stays
    positive for slices whose rms distance from the axis is below :math:`s`.
    0.2 m is about three times that distance in an electron shower,
    0.06-0.07 m (:mod:`lighthit.axial_slices`, "Why"). Not varied in a
    measurement."""

    stencil_threshold_m: float = 0.03
    r""":math:`\rho_{thin}`, m: a slice whose light lies within this rms
    distance of the axis keeps one point at its centroid instead of five.
    On a Geant4 electron of 10 GeV in synthetic water, against 0 m: 0.03 m
    kept 102 of 130 points of a node band, changed the order :math:`\ge 2`
    bin L1 by 3.3e-4 and the charge of an OM by at most 0.29 %; 0.1 m kept
    78 points, 2.0e-3 and 2.0 %. Counted are the nine OMs with a positive
    order :math:`\ge 2` charge of at least 1e-2 of the largest; the coarse
    tables of the measurement (:math:`L = 6`) give the three others a
    negative or nearly vanishing charge (``scripts/shower_ge2_settings.py``,
    docs/shower-route.md, "Order >=2 step by step")."""

    time_step_ns: float = 0.02
    r""":math:`\Delta t`, ns: tick of the emission-time lattice. 0.01 ns gave the
    same order :math:`\ge 2` (electron L1 0.3090 % against 0.3088 %), 0.1 ns
    0.3005 % (``experiments/ideas/shower-basis-time-step.toml``)."""

    radial_high_m: float | None = None
    r""":math:`r_{max}`, m: farthest source point of an OM; the table's
    ``radial_range_m[1]`` when None. A smaller value narrows the window
    inside the table; the light left out is screened by
    ``radial_tail_tolerance_pe``."""

    radial_tail_tolerance_pe: float = 1e-4
    r"""pe: an OM whose estimated light beyond ``radial_high_m``
    (:func:`lighthit.radial_tail.radial_window_counts`) exceeds this gets a
    warning or an error (``radial_tail_policy``). A screening level, four
    orders below one photoelectron (docs/computation.md, section 5)."""

    radial_tail_policy: str = "warn"
    r"""``"warn"`` (a ``RuntimeWarning``, the OMs listed in
    ``metadata["radial_tail"]``) or ``"raise"`` (``ValueError``)."""

    track_uid: int | None = None
    r"""Hybrid only: UID of a nearly straight primary track that gets an axial
    :math:`m = 0` component of its own; the other elements keep the full
    azimuthal band. The shower route refuses it. Measured on muons:
    ``experiments/ideas/shower-basis-track-channel.toml``."""

    track_cell_m: float = 0.5
    r"""m: slice spacing of the ``track_uid`` component, the setting of the
    track-channel measurement (``shower-basis-track-channel.toml``)."""

    track_transverse: str = "stencil"
    r"""``"stencil"`` or ``"collapse"`` for the ``track_uid`` component."""

    secondary_cell_m: float = 0.5
    r"""m: slice spacing of the elements other than ``track_uid``, as
    ``track_cell_m``."""

    spectral_fusion: bool = False
    r"""Hybrid with spectral cones only: wavelength bands with identical points
    share their geometry, at the cost of ``complex64`` source blocks; order
    :math:`\ge 2` then agrees with the separate bands to 2e-5 relative
    (``tests/test_hybrid_basis.py``). The muon route sets it."""

    apply_tolerance_pe: float = 0.0
    r""":math:`\varepsilon`, pe (hybrid with spectral cones only): pairs of
    point, OM and band whose bound is below their share of :math:`\varepsilon`
    are skipped (:mod:`lighthit.basis_screen`). Bounds the omitted spectrum at
    each computed frequency, relative to the same tables and basis; not the
    transport or Fourier interpolation error. 0 disables the screen."""

    time_deposit: str = "linear"
    r"""``"nearest"``, ``"linear"`` or ``"cubic"`` ticks per emission time. The
    three gave order :math:`\ge 2` L1 0.3090 %, 0.3088 % and 0.3091 %
    (electron) (``experiments/ideas/shower-basis-time-deposit.toml``)."""

    def __post_init__(self) -> None:
        """Refuse values outside the ranges stated above."""
        if self.time_deposit not in ("linear", "nearest", "cubic"):
            raise ValueError("time_deposit must be linear, nearest or cubic")
        if not (self.cell_m > 0 and self.stencil_m > 0 and self.time_step_ns > 0
                and self.stencil_threshold_m >= 0):
            raise ValueError("ShowerBasis lengths and time step must be positive")
        if self.axial_order not in (1, 3):
            raise ValueError("axial_order must be 1 or 3")
        if self.transverse not in ("stencil", "collapse"):
            raise ValueError("transverse must be 'stencil' or 'collapse'")
        if self.radial_high_m is not None and (not np.isfinite(self.radial_high_m)
                                               or self.radial_high_m <= 0):
            raise ValueError("radial_high_m must be positive and finite")
        if (not np.isfinite(self.radial_tail_tolerance_pe)
                or self.radial_tail_tolerance_pe < 0):
            raise ValueError("radial_tail_tolerance_pe must be finite and nonnegative")
        if self.radial_tail_policy not in ("warn", "raise"):
            raise ValueError("radial_tail_policy must be 'warn' or 'raise'")
        if (self.track_uid is not None
                and (not isinstance(self.track_uid, (int, np.integer))
                     or isinstance(self.track_uid, (bool, np.bool_)))):
            raise ValueError("track_uid must be an integer or None")
        if (not np.isfinite(self.track_cell_m) or self.track_cell_m <= 0
                or not np.isfinite(self.secondary_cell_m)
                or self.secondary_cell_m <= 0):
            raise ValueError("track and secondary cell sizes must be positive and finite")
        if self.track_transverse not in ("stencil", "collapse"):
            raise ValueError("track_transverse must be 'stencil' or 'collapse'")
        if not isinstance(self.spectral_fusion, (bool, np.bool_)):
            raise ValueError("spectral_fusion must be a boolean")
        if not np.isfinite(self.apply_tolerance_pe) or self.apply_tolerance_pe < 0:
            raise ValueError("apply_tolerance_pe must be finite and nonnegative")
