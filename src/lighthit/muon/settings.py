r"""Settings of the muon route.

Why
---
One object holds every number that a user may change in the scattered light of
a muon event: the cells of the secondary sources, the budgets of the omitted
charge and the forms of the order-1 sources. Each field names the measurement
that fixed its value.

Notation
--------
===============================  ==========================  =========================================
symbol                           field                       meaning, unit
===============================  ==========================  =========================================
:math:`\Delta_z`                 ``ge2_z_step_m``            axial cell of a point source, m
:math:`\Delta_\tau`              ``ge2_tau_step_ns``         retarded-time cell, ns
:math:`\Delta_\perp`             ``ge2_transverse_step_m``   transverse cell, m
:math:`\epsilon`                 ``ge2_skip_epsilon``        omitted fraction of the predicted charge
:math:`s`                        ``ge2_skip_safety``         safety factor of the prediction
:math:`f`                        ``ge2_skip_near_factor``    nearness factor of the centroid estimate
===============================  ==========================  =========================================

Method
------
The settings are read by the steps of :mod:`lighthit.muon.joint_muon`: order 1
of the secondaries takes the ``first_*`` fields
(:mod:`lighthit.muon.secondary_light`), orders :math:`\ge 2` the ``ge2_*``
fields (:mod:`lighthit.muon.secondary_ge2`, :mod:`lighthit.muon.ge2_omission`),
the primary track ``primary_uid`` and ``primary_cone_line``.
``JointMuonConfig.__post_init__`` refuses values and combinations that the
route does not support.

See docs/muon-secondaries.md, table "numbers of the route".
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from .muon_packets import PacketConfig

if TYPE_CHECKING:
    from ..prompt import PromptConfig


@dataclass(frozen=True)
class JointMuonConfig:
    """Settings of the muon route.

    Source grid steps, prompt radius, seed fraction and axial piece scale
    follow the convergence checks in docs/muon-secondaries.md (table
    "numbers of the route"). The batch size, point precision and fold
    tolerance are speed settings.
    The skip fractions give the budget relative to computed charge for order 1
    and predicted charge for orders >=2. PacketConfig supplies the ancestry
    partition scales. The event route passes the UID of the incoming muon.

    Secondary Q1: grouped physical-time solver with the spectral bands fused and weak
    packet-OM pairs omitted under a certified bound (``first_*``). Secondary >=2:
    point RTE sources applied in float32 batches, with predicted weak pairs omitted
    (``ge2_*``). ``ge2_backend='basis'`` and ``ge2_operator='scalar'`` select
    alternative implementations outside the default :class:`lighthit.muon.MuonTransport`
    configuration.

    Order 0: charge and bins of every OM from
    :func:`lighthit.direct_ring.direct_ring`, which needs OMs that are spheres
    of one radius and uniform time bins; other kernels are refused.

    Example
    -------
    The defaults are valid; a safety factor below one is refused, because the
    omitted charge would then exceed the predicted one by the factor
    :math:`1/s`.

    >>> JointMuonConfig().ge2_skip_safety
    3.0
    >>> JointMuonConfig(ge2_skip_safety=.5)
    Traceback (most recent call last):
    ...
    ValueError: ge2_skip_safety must be finite and >= 1
    """

    ge2_z_step_m: float = .25
    """Cell of the point source along the packet axis, m. Fixed by the
    convergence check of the cell steps: ``python scripts/shower_basis/probe_joint_ge2.py
    --energy 1000 --kinds shower --resolutions .25,.5,.1,inf .5,.5,.1,inf .25,.25,.1,inf
    --output <folder>`` (docs/muon-secondaries.md)."""

    ge2_tau_step_ns: float = .5
    r"""Cell of the retarded time :math:`\tau = t - t_{ref} - \xi_z/c`, ns. Same
    measurement as ``ge2_z_step_m``."""

    ge2_transverse_step_m: float = .1
    """Cell of the transverse coordinates of the point source, m. Same
    measurement as ``ge2_z_step_m``."""

    ge2_backend: str = 'joint'
    """Orders >=2 of the secondaries: ``'joint'`` (point sources of the
    packets) or ``'basis'`` (axial basis response)."""

    ge2_operator: str = 'blas'
    """Operator that applies the point sources: ``'blas'`` or ``'scalar'``."""

    prompt_radius_m: float = 400.
    """Radius around a packet inside which order 1 is solved, m. Fixed by
    ``python S --vary radius_m --values 50 100 200 400`` with
    ``S = scripts/muon_secondaries_settings.py`` (docs/muon-secondaries.md)."""

    primary_uid: int = 0
    """UID of the incoming muon, the primary of the event."""

    first_skip_epsilon: float = 1e-3
    """Fraction of the computed order 1 charge that weak packet-OM pairs may
    omit, under a certified bound: 1e-3 of a charge is below its Poisson error up
    to a million pe."""

    first_skip_seed_fraction: float = .5
    """Fraction of the summed bounds that the first pass must cover. Fixed by
    ``python S --vary skip_seed_fraction --values 0.1 0.3 0.5 0.7 0.9``
    (the certificate holds for any value; the time changes)."""

    first_fuse_bands: bool = True
    """Fuse the spectral bands in the grouped order 1 solve."""

    ge2_batch_points: int = 2000
    """Point count at which a queue of packet sources is applied in one call.
    ``0`` applies every packet alone. 500 and 8000 take the same time for muons of
    300 GeV and 1 TeV."""

    ge2_blas_precision: str = 'float32'
    """Precision of the BLAS apply, ``'float32'`` or ``'float64'``."""

    ge2_skip_epsilon: float = 1e-3
    r""":math:`\epsilon`, fraction of the predicted charge that the omitted
    packet-OM pairs of orders >=2 may carry. ``0`` omits nothing: it
    changes the bins of muons of 300 GeV and 1 TeV by 7.9e-5 of their Poisson error."""

    ge2_skip_safety: float = 3.
    r""":math:`s \ge 1`, factor applied to every omitted prediction. 1 and 6
    move the same bins by 1.1e-4 and 5.5e-5 of their Poisson error."""

    ge2_skip_near_factor: float = 3.
    r""":math:`f \ge 1`. A pair is a candidate only if the OM is at least
    :math:`f` packet radii from the centroid. 1 and 2 give the same light, 6 moves a bin by
    6.2e-5 of its Poisson error."""

    first_prompt: PromptConfig | None = None
    """Replaces the grouped solver settings of the secondary order 1."""

    first_source: str = 'packets'
    """Secondary order 1 per packet (``'packets'``: one grouped call per packet,
    weak packet-OM pairs omitted under ``first_skip_epsilon``) or ``'axial'``:
    shower and general packets whose family root reaches
    ``first_axial_family_GeV`` keep their own grouped call, all other
    secondary steps are cut along the muon into pieces of ``first_axial_m``,
    one grouped call per piece; no packet omission."""

    first_axial_m: float = 100.
    """Length of an axial piece in ``first_source='axial'``, m. Fixed by
    ``python S --vary first_axial_m --values 25 50 100 200``."""

    first_axial_family_GeV: float = 1.
    """Root energy from which a family keeps its own call in axial mode, GeV.
    Fixed by ``python S --vary first_axial_family_GeV --values 0.3 1 3 10``; the
    pencil memory of the 10 TeV muon is measured by
    ``scripts/route_speed/muon_split.py``."""

    first_halo_GeV: float = 0.
    """The soft packets and the showers with a root below this energy, GeV, shine
    in order 1 as one line along the muon, uniform in azimuth, with the light of
    their steps along it (:mod:`lighthit.muon.halo_line`);
    ``0`` computes every step. Only with ``first_source='axial'`` and not above
    ``first_axial_family_GeV``. Measured in docs/muon-secondaries.md, "The halo
    as a line"."""

    primary_cone_line: bool = False
    """Order 1 of the muon's own light outside its atlas from a luminous line
    (:mod:`lighthit.muon.cone_line`) for the pieces that
    :func:`lighthit.muon.cone_line.on_line` accepts; False integrates them ray by ray.
    Measured in docs/muon-primary-transport.md, "The cone as a line"."""

    ge2_fold: bool = False
    r"""Orders >=2 of elements whose :math:`\beta` the prepared band fold
    represents within ``ge2_fold_tolerance`` are compiled in the fold's node
    bands and applied with the folded kernels (the shower route's fold)
    instead of every node."""

    ge2_fold_tolerance: float = 1e-2
    r"""Relative column residual of the band fold (``BandFold.residual``) up
    to which an element uses the fold. It exceeds this value only below
    :math:`\beta = 0.76`."""

    packet_config: PacketConfig = field(default_factory=PacketConfig)
    """Scales of the ancestry partition."""

    def __post_init__(self) -> None:
        """Reject grids, budgets and combinations that the route does not support."""
        grid_lengths = [self.ge2_z_step_m, self.ge2_tau_step_ns,
                        self.ge2_transverse_step_m, self.prompt_radius_m]
        if not np.isfinite(grid_lengths).all() or min(grid_lengths) <= 0:
            raise ValueError('joint source grid lengths must be positive and finite')
        if self.ge2_backend not in ('joint', 'basis'):
            raise ValueError('ge2_backend must be joint or basis')
        if self.ge2_operator not in ('scalar', 'blas'):
            raise ValueError('ge2_operator must be scalar or blas')
        if not (np.isfinite(self.first_skip_epsilon) and 0 <= self.first_skip_epsilon < 1):
            raise ValueError('first_skip_epsilon must be finite and in [0, 1)')
        if not (np.isfinite(self.first_skip_seed_fraction) and 0 < self.first_skip_seed_fraction <= 1):
            raise ValueError('first_skip_seed_fraction must be in (0, 1]')
        if not (np.isfinite(self.ge2_skip_epsilon) and 0 <= self.ge2_skip_epsilon < 1):
            raise ValueError('ge2_skip_epsilon must be finite and in [0, 1)')
        if self.first_source not in ('packets', 'axial'):
            raise ValueError("first_source must be 'packets' or 'axial'")
        if not (np.isfinite(self.first_axial_m) and self.first_axial_m > 0):
            raise ValueError('first_axial_m must be finite and positive')
        if not self.first_axial_family_GeV > 0:
            raise ValueError('first_axial_family_GeV must be positive (inf: no shower packets)')
        if not 0 <= self.first_halo_GeV <= self.first_axial_family_GeV:
            raise ValueError('first_halo_GeV must lie between 0 and first_axial_family_GeV')
        if self.first_halo_GeV and self.first_source != 'axial':
            raise ValueError("first_halo_GeV requires first_source='axial'")
        batch_points_is_integer = (isinstance(self.ge2_batch_points, (int, np.integer))
                                   and not isinstance(self.ge2_batch_points, bool))
        if not batch_points_is_integer or self.ge2_batch_points < 0:
            raise ValueError('ge2_batch_points must be a nonnegative integer')
        if self.ge2_blas_precision not in ('float64', 'float32'):
            raise ValueError("ge2_blas_precision must be 'float64' or 'float32'")
        uses_blas_settings = bool(self.ge2_batch_points) or self.ge2_blas_precision != 'float64'
        if uses_blas_settings and (self.ge2_backend != 'joint' or self.ge2_operator != 'blas'):
            raise ValueError('ge2 batching/precision require ge2_backend=joint and ge2_operator=blas')
        if self.ge2_skip_epsilon and self.ge2_backend != 'joint':
            raise ValueError('ge2_skip_epsilon requires ge2_backend=joint')
        if not (np.isfinite(self.ge2_skip_safety) and self.ge2_skip_safety >= 1):
            raise ValueError('ge2_skip_safety must be finite and >= 1')
        if not (np.isfinite(self.ge2_skip_near_factor) and self.ge2_skip_near_factor >= 1):
            raise ValueError('ge2_skip_near_factor must be finite and >= 1')
        if not (np.isfinite(self.ge2_fold_tolerance) and self.ge2_fold_tolerance > 0):
            raise ValueError('ge2_fold_tolerance must be finite and positive')
