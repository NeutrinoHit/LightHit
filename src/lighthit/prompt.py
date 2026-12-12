r"""Orders 0 and exactly 1 of a light source at the OMs, in physical time.

Why
---
Light scattered more than once comes from the RTE tables of the kernel, in
frequency (:mod:`lighthit.directional`). The unscattered light (order 0) and
the light scattered exactly once (order 1) keep the sharp Cherenkov cone and
the forward peak of the Henyey-Greenstein (HG) phase function: a truncated
angular series describes them badly (:mod:`lighthit.single`), so they are
computed here in coordinate space and physical time, without the RTE tables.
Order 1 is counted where a photon first enters the glass sphere of an OM,
from the order-1 tables of the glass bundle (:mod:`lighthit.receiver_prompt`,
:mod:`lighthit.receiver_segment`).

Entry points
------------
* :meth:`lighthit.transport.TransportKernel.transport_prompt` calls
  :func:`transport_prompt`: orders 0 and 1 of a source at every OM of the
  kernel, as a :class:`PromptTransportResponse`. The shower route
  (:func:`lighthit.shower.api.transport_shower`) calls it with order 0 left
  to the direct ring (``ballistic_method="external"``) and the light of the
  other orders as ``selection_extra_charge``; :mod:`lighthit.shower_basis`
  calls it for the prompt orders of its hybrid response.
* :func:`order1`: order 1 of a set of elements at chosen OMs, for one set of
  wavelength nodes. :func:`transport_prompt` calls it, and so do the muon
  routes (:mod:`lighthit.muon.secondary_first`,
  :mod:`lighthit.muon.muon_integral`, :mod:`lighthit.muon.first_charge_only`).
* :func:`compress`: the pencils of the elements
  (:mod:`lighthit._prompt_numba`), for :func:`lighthit.receiver_prompt.grouped_order1`.
* :func:`spectral_tables`, :func:`thread_count`, :class:`Segments`: shared
  with the order-1 tables and the muon routes.

Notation
--------
=========================  ===================================  ==================
symbol                     name in the code                     unit
=========================  ===================================  ==================
:math:`\hat s_0`           direction of a pencil (one photon    1
                           direction of a Cherenkov ring)
:math:`r,\ \theta`         distance from the pencil to the OM   m, rad
                           centre, angle between :math:`\hat s_0`
                           and the OM direction
:math:`a,\ \rho`           first and second flight              m
:math:`S = a + \rho`       ``path_m``, total path               m
:math:`\chi`               scattering angle                     rad
:math:`y`                  :math:`\tan(\chi/2)`                 1
:math:`\mu_s,\ \mu_t,\ g`  scattering, extinction, HG           1/m, 1/m, 1
                           anisotropy
:math:`p(\cos\chi)`        HG phase function                    1/sr
:math:`A(x)`               acceptance of the OM at the arrival  1
                           cosine :math:`x`,
                           :math:`A = \sum_k a_k x^k`
:math:`v_b`                group speed :math:`c/n_{g,b}`        m/ns
:math:`\lambda_b,\ w_b`    wavelength node, its weight          nm, nm
:math:`\eta_b,\ n_b`       spectral efficiency, phase index     1, 1
:math:`c_0,\ c_2`          Cherenkov coefficients of an         photons nm
                           element: :math:`dN/d\lambda =
                           c_0/\lambda^2 + c_2/(\lambda^2 n^2)`
:math:`s_{0,b},\ s_{2,b}`  ``s0w``, ``s2w``                     1/nm
:math:`q_0,\ q_1`          order 0 and 1 of an OM               pe
:math:`\tilde q_1`         order 1 of the screen                pe
:math:`q_e`                ``selection_extra_charge``           pe
:math:`T,\ m`              threshold, ``screen_margin``         pe, 1
=========================  ===================================  ==================

Order 1 of one pencil in :math:`y = \tan(\chi/2)`
--------------------------------------------------
A photon leaves the point :math:`\mathbf x` in the direction :math:`\hat s_0`,
scatters once after the flight :math:`a` by the angle :math:`\chi` and flies
:math:`\rho` to the OM at :math:`\mathbf R`, :math:`r = |\mathbf R - \mathbf x|`.
In the triangle (emission, scattering, OM) the angle at the emission point is
:math:`\theta`, the exterior angle at the scattering point is :math:`\chi`,
so the angle at the OM is :math:`\chi - \theta` and :math:`\chi` runs from
:math:`\theta` (:math:`a = 0`) to :math:`\pi` (:math:`a \to \infty`). The law
of sines gives

.. math::
    \rho = \frac{r\sin\theta}{\sin\chi}, \qquad
    a = \frac{r\sin(\chi - \theta)}{\sin\chi}, \qquad
    \frac{da}{d\chi} = \frac{r\sin\theta}{\sin^2\chi} .

The fluence of order 1 at the OM is the probability to scatter in
:math:`da` into the solid angle :math:`1/\rho^2` of a unit area, attenuated
on both flights:

.. math::
    N_1 = \int_0^\infty da\, \frac{\mu_s\, e^{-\mu_t S}\, p(\cos\chi)\,
          A(\hat s_1\cdot\hat n)}{\rho^2}
        = \frac{\mu_s}{r\sin\theta}\int_\theta^\pi d\chi\,
          e^{-\mu_t S}\, p(\cos\chi)\, A(\hat s_1\cdot\hat n),

because :math:`da/\rho^2 = d\chi/(r\sin\theta)`: the :math:`1/\rho^2` of the
second flight cancels against the Jacobian of :math:`\chi`. The arrival
direction is :math:`\hat s_1 = \cos\chi\,\hat s_0 + \sin\chi\,\hat e_\perp`
with :math:`\hat e_\perp` the unit vector of :math:`\mathbf R - \mathbf x`
normal to :math:`\hat s_0`. With
:math:`\sin\theta + \sin(\chi - \theta) = 2\sin\frac\chi2\cos(\frac\chi2 - \theta)`
and :math:`\sin\chi = 2\sin\frac\chi2\cos\frac\chi2` the path is linear in
:math:`y = \tan(\chi/2)`:

.. math::
    S = r\cos\theta + r\sin\theta\, y, \qquad
    d\chi = \frac{2\, dy}{1 + y^2}, \qquad
    \cos\chi = \frac{1 - y^2}{1 + y^2}, \qquad
    \sin\chi = \frac{2y}{1 + y^2},

with :math:`y` from :math:`\tan(\theta/2)` to :math:`\infty`
(:func:`order1_integrand`, :func:`order1_path_m`). The photon arrives at
:math:`t = t_e + S/v`. The only singular factor left is
:math:`1/\sin\theta`, for a pencil aimed at the OM; it is integrable over
the directions of the source, :math:`d\Omega = 2\pi\sin\theta\, d\theta`.
The routes do not evaluate this integral pencil by pencil: the glass tables
hold it for the finite sphere of the glass, with the direction of every
photon at its entry (``docs/order1.md``, ``docs/order1-tables.md``).
:mod:`lighthit.prompt_reference` integrates it in :math:`\chi` by adaptive
quadrature and is the slow reference of the tests.

Method
------
:func:`transport_prompt` reads as these steps:

1. **Optics** (:func:`spectral_tables`, :func:`acceptance_polynomial`): per
   wavelength node :math:`b` of the kernel :math:`\mu_s,\ \mu_t = \mu_a +
   \mu_s,\ v_b,\ n_b` and the weights of the two Cherenkov fields

   .. math::
       s_{0,b} = \frac{w_b\,\eta_b}{\lambda_b^2}, \qquad
       s_{2,b} = \frac{w_b\,\eta_b}{\lambda_b^2 n_b^2},

   so that an element brings :math:`\sum_b (c_0 s_{0,b} + c_2 s_{2,b})`
   photons that the OM can detect; the collection area is applied per OM.
   The acceptance of the kernel, :math:`A(x) = \sum_\ell \alpha_\ell
   (2\ell + 1) P_\ell(x)/4\pi`, becomes the monomials :math:`a_k`.
2. **Source** (:func:`prepare_source`): the elements of the source; those
   below the Cherenkov threshold at every wavelength are dropped; their
   straight :class:`Segments`; the algorithm of order 1 (``segment`` for at
   most ``segment_max_elements`` elements, ``grouped`` above); the clock
   origin of every OM (the earliest arrival of the fastest light).
3. **OMs** (:func:`select_oms`): the OMs within ``max_distance_m`` of the
   nearest element are computed. An OM farther away is omitted if the bound

   .. math::
       q_{max} = 10\, N_{em}\, A_{OM}\, \max_x |A(x)|\, \max_b\eta_b\,
       \frac{e^{-\min_b\mu_{a,b}\, d}}{4\pi d^2}

   (:math:`N_{em}` the emitted photons, :math:`d` the distance) stays below
   the threshold; otherwise it is computed up to the reach of the order-1
   tables (:func:`order1_reach_m`), or the call fails.
4. **Order 0** (:func:`order0_charge`): with ``ballistic_method="quadrature"``
   the closed form of :mod:`lighthit.ballistic` for a point OM on every
   wavelength node: an element of :math:`N/\ell` photons per metre and nm,
   at the distance :math:`\rho` of the OM from its line, reaches it from the
   point of its cone root by the flight :math:`d_* = \rho/\sin\theta_c`,

   .. math::
       \Phi_0 = \frac{N}{\ell}\,\frac{e^{-\mu_t d_*}}{2\pi\rho\sin\theta_c}\,
       A(\hat s\cdot\hat n)

   (m\ :sup:`-2` nm\ :sup:`-1`), times :math:`w_b\eta_b` and the area; zero
   when the root lies off the element. With ``"external"`` order 0 stays 0
   and the caller adds its own (the shower route: :mod:`lighthit.direct_ring`).
5. **Order 1** (:func:`order1`): for a cone frozen at the reference index,
   one call with all wavelength nodes. For a spectral cone
   (:func:`spectral_order1`) every band has its own cone, so the elements
   are split into units (:func:`spectral_units`): one per band, or with
   ``fuse_bands`` one shared unit of the elements above threshold in every
   band with the cone frozen at the :math:`s_0`-weighted mean index, and
   per-band units of the rest. Then, with ``selection_extra_charge``, the
   grouped algorithm, ``screen`` and a nonzero threshold:

   a. **screen** (:func:`screen_units`): the coarse charge :math:`\tilde q_1`
      of every unit at every computed OM (:data:`lighthit.receiver_prompt.SCREEN_THETA_RATIO`
      and ``screen_*`` settings);
   b. **selection**: the fine pass runs where
      :math:`q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) \ge T`
      (:math:`\epsilon` = ``batch_charge_tolerance_pe``);
   c. **fine pass** (:func:`fine_units`): charge and time bins of every unit;
   d. **check**: with :math:`\kappa` the smallest :math:`\tilde q_1/q_1` of
      the fine OMs, if :math:`\kappa m < 1` the OMs with
      :math:`q_0 + q_e + (1.5/\max(\kappa, 10^{-3}))\max(\tilde q_1 + \epsilon, 0) \ge T`
      get the fine pass too.

   The screen leaves an OM at ``order1_level`` 1 (:math:`\tilde q_1`, no
   bins) when :math:`q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) < T`. This
   bounds its true charge below :math:`T` only while
   :math:`q_1 \le m\,\tilde q_1`; step d checks the ratio on the OMs of the
   fine pass, and ``tests/test_prompt.py`` checks that no OM above the
   threshold is left. Measured on Geant4 electrons with
   ``python scripts/prompt_screen.py`` (``docs/prompt.md``, "Screen").
6. **Near the threshold**: with ``batch_charge_tolerance_pe`` :math:`> 0`
   and an OM within it of the threshold, the call is repeated with the
   tolerance 0. The order-1 passes skip no batch any more
   (``order1_batch_omission`` is 0); the tolerance only widens the
   selection of step 5b.
7. **Active OMs and order 0 bins** (:func:`order0_bins`): ``active`` where
   :math:`q_0 + q_1 + q_e \ge T` (every computed OM for :math:`T = 0`); an
   active OM left at the screen raises. The bins of order 0 for the active
   OMs (all computed OMs with ``compute_bins_for_all``).
8. **Response** (:class:`PromptTransportResponse`): orders 0 and 1, and
   order :math:`\ge 2` marked not computed.

Threads: :func:`compress` cuts its sub-segments into ranges of whole cells
and runs them on :func:`thread_count` threads; the pencils do not depend on
the ranges (``tests/test_prompt.py``). :mod:`lighthit.receiver_prompt`
computes the OMs on the same number of threads, each OM alone.

The time budget of a band in the grouped algorithm depends on the last
full-spectrum charge :math:`Q` of the OM stored on the kernel
(``kernel._first_entry_common_charge``,
:data:`lighthit.receiver_prompt.COMMON_CHARGE_BUDGET`). :func:`transport_prompt`
sets it to 0 when it starts, so its bins depend only on the units computed
before in the same call (the fused unit comes first).
:mod:`lighthit.muon.secondary_first` keeps one :math:`Q` per packet;
:func:`lighthit.muon.muon_integral.order1_integrals` with the grouped
algorithm keeps :math:`Q` of the earlier calls on the kernel, so its bins
can depend on what the kernel computed before.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, replace
from importlib.util import find_spec
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Callable, Iterator

import numpy as np
from numpy.polynomial import legendre

from ._prompt_screen import RangePencils, pack_pencils, parent_keys, pencil_table
from .ballistic import ballistic_directional
from .constants import C_VACUUM_M_PER_NS, FRANK_TAMM_PREFACTOR_NM_PER_M
from .model import DetectorArray
from .single import hg_phase
from .sources import CherenkovTrack, SpectralLightElements

if TYPE_CHECKING:
    from .medium import Medium
    from .receiver_segment import Order1Result
    from .transport import TransportKernel

__all__ = ["PromptConfig", "PromptTransportResponse", "PromptComponent", "OrderNotComputedError",
           "transport_prompt", "order1", "compress", "spectral_tables", "thread_count", "Segments"]

#: Ring nodes of one range of sub-segments in :func:`compress`. A range holds
#: whole cells, so its hash table of bins stays small (at most
#: :math:`2^{16}` slots) and the ranges run in parallel.
COMPRESS_RANGE_NODES = 1 << 18

#: The hash table of one range has :math:`2^h` slots with
#: :math:`h = \lceil\log_2(2\,\mathrm{nodes} + 2)\rceil` clipped to
#: [:data:`HASH_BITS_MIN`, :data:`HASH_BITS_MAX`]: at least twice the nodes
#: of the range (a half-full table), and it grows when full
#: (:func:`lighthit._prompt_numba.compress_subsegments`).
HASH_BITS_MIN = 10
HASH_BITS_MAX = 16

#: A pencil is numbered ``cell * 6 F^2 + pixel`` in an int64; the grid of
#: cells times the pixels must stay below this.
LARGEST_PENCIL_KEY = 2.0 ** 62

#: Factor of safety of the bound of step 3 for the OMs beyond
#: ``max_distance_m``: the bound is the unscattered light of all photons at
#: the distance of the nearest element without the scattering loss, times
#: this factor for the scattered light that comes from farther away.
#: Chosen by hand.
BOUND_SAFETY = 10

#: Cosines at which the largest acceptance of step 3 is sampled.
ACCEPTANCE_SAMPLES = 257

#: Smallest distance in the bound of step 3, m (an OM on an element).
TINY_DISTANCE_M = 1e-9

#: A source longer than ``radial_range_m[1]`` of the kernel, or lasting
#: longer than this fraction of the time window, gets the clock origin of its
#: nearest element at every OM (step 2).
LOCAL_ORIGIN_WINDOW_FRACTION = 0.5

#: Legend of ``order1_level`` in the metadata.
LEVEL_LEGEND = {"0": "not computed (beyond max distance)",
                "1": "coarse screen only (below threshold)",
                "2": "full resolution"}

#: Schema of :meth:`PromptTransportResponse.save`.
RESPONSE_SCHEMA = "lighthit/prompt-response/1"


class OrderNotComputedError(ValueError):
    """Raised when a prompt response is asked for an order it never computed."""


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PromptConfig:
    """Settings of orders 0 and 1.

    Example
    -------
    >>> PromptConfig().pixel_face, PromptConfig(screen=False).screen
    (32, False)
    """
    #: Gauss-Legendre nodes of one panel along a segment
    #: (:func:`lighthit._receiver_segment_numba.segment_pencils`). Chosen by
    #: hand; the segment algorithm serves sources of at most
    #: ``segment_max_elements`` elements and the checks of the muon route.
    a_gauss: int = 3
    #: Largest change of the front time over one panel along a segment, ns.
    #: Chosen by hand, as ``a_gauss``.
    front_width_ns: float = 2.5
    #: Panels along a segment shrink by this ratio towards the cone root.
    #: Chosen by hand, as ``a_gauss``.
    grade_ratio: float = 0.3
    #: Smallest panel near the cone root, relative to its scale. Chosen by
    #: hand, as ``a_gauss``.
    grade_min: float = 1e-4
    #: Longest panel along a segment, relative to the OM distance. Chosen by
    #: hand, as ``a_gauss``.
    panel_max_relative: float = 0.5
    #: Width of a panel of the azimuth of the cone in its ``sinh`` variable.
    #: Chosen by hand, as ``a_gauss``.
    phi_w_panel: float = 1.0
    #: Gauss-Legendre nodes of one panel of the azimuth. Chosen by hand, as
    #: ``a_gauss``.
    phi_gauss: int = 4
    #: Equal azimuth nodes when the ring stays more than 0.5 rad from the OM.
    #: Chosen by hand, as ``a_gauss``.
    phi_uniform: int = 16
    #: Largest number of panel edges along one segment; more raises.
    max_a_breaks: int = 20_000
    #: OMs closer than this to an element are refused, m: the point model of
    #: the pencils has no meaning inside the glass.
    min_distance_m: float = 0.1
    #: ``"auto"``, ``"segment"`` or ``"grouped"`` (step 2).
    element_method: str = "auto"
    #: ``"auto"`` takes the segment algorithm up to this many elements; above
    #: it the pencils of the grouped algorithm are cheaper. Chosen by hand.
    segment_max_elements: int = 256
    #: Cell of the pencils, m (:mod:`lighthit._prompt_numba`); an element is
    #: cut into pieces of at most ``cell_m/2``.
    cell_m: float = 0.5
    #: Pixels along one face of the direction cube sphere, :math:`6F^2` pixels.
    pixel_face: int = 32
    #: Azimuths of the Cherenkov ring of one piece.
    ring_nodes: int = 96
    #: A pencil group is wide, and spread by the width cubature, when its
    #: angular variance exceeds :math:`(\theta^2 + (R/r)^2)/f^2` with this
    #: :math:`f`; also the distance of a parent pixel from the OM, in its
    #: angular extents, beyond which it stands for its children in the
    #: screen (``docs/route-speed.md``).
    smoothing_factor: float = 6.0
    #: Smallest angle cell of the groups, rad (``docs/order1.md``).
    merge_theta_min: float = 2e-3
    #: Relative width of the angle cells of the groups (``docs/order1.md``,
    #: error of the grouping).
    merge_theta_ratio: float = 0.08
    #: Width of the arrival-clock cells of the groups, ns (``docs/order1.md``).
    merge_tau_ns: float = 0.5
    #: Width of the cells of :math:`\ln r` of the groups (``docs/order1.md``).
    merge_log_r: float = 0.02
    #: Screen the OMs before the fine pass (step 5a; grouped algorithm and a
    #: nonzero threshold only).
    screen: bool = True
    #: :math:`m` of the selection of step 5b. Chosen by hand; step 5d widens
    #: it when the screen is too low.
    screen_margin: float = 3.0
    #: Cell of the screen pencils, m.
    screen_cell_m: float = 2.0
    #: Pixels along a cube face of the parent pixels of the screen.
    screen_pixel_face: int = 8
    #: Azimuths of the rings of the screen.
    screen_ring_nodes: int = 24
    #: A parent pixel of the screen near the OM direction is replaced by its
    #: ``screen_refine_factor**2`` children.
    screen_refine_factor: int = 4
    #: Charge tolerance of the selection of step 5b and of step 6, pe. Zero
    #: switches step 6 off.
    batch_charge_tolerance_pe: float = 0.0
    #: Largest distance of a computed OM from the source, m; None takes
    #: ``kernel.config.radial_range_m[1]`` (step 3).
    max_distance_m: float | None = None
    #: Order 0: ``"quadrature"`` (point OM, step 4) or ``"external"`` (none).
    ballistic_method: str = "quadrature"
    #: One shared unit for the elements above threshold in every band (step
    #: 5). Changes the grouping; accepted against the segment algorithm on the
    #: original steps (``docs/accuracy.md``).
    fuse_bands: bool = False
    #: ``pixel_face`` of the fused unit.
    fused_pixel_face: int = 64
    #: ``ring_nodes`` of the fused unit.
    fused_ring_nodes: int = 192
    #: Face of the parent pixels of the fine pass (0: none); it must divide
    #: ``pixel_face`` (``docs/route-speed.md``, "Parent pixels").
    fine_parent_pixel_face: int = 0
    #: A parent pixel of the fine pass stands for its children for an OM when
    #: its direction is farther from the OM cone than this many angular
    #: spreads (``docs/route-speed.md``).
    fine_parent_smoothing: float = 6.0
    #: ... and when the emission times of its children spread (rms) by at most
    #: this, ns (``docs/route-speed.md``).
    fine_parent_time_spread_ns: float = 1.0
    #: Tolerance of the width cubature of the fine pass; None:
    #: ``1/smoothing_factor**2`` (``docs/route-speed.md``, "Width cubature").
    fine_covariance_tolerance: float | None = None

    def __post_init__(self) -> None:
        if self.ballistic_method not in ("quadrature", "external"):
            raise ValueError("ballistic_method must be quadrature or external; the direct "
                             "light on the OM glass is lighthit.direct_ring")
        if not isinstance(self.fuse_bands, (bool, np.bool_)):
            raise ValueError("fuse_bands must be a boolean")
        positive = ("grade_ratio", "grade_min", "front_width_ns", "panel_max_relative",
                    "phi_w_panel", "cell_m", "screen_cell_m", "smoothing_factor",
                    "merge_theta_min", "merge_theta_ratio", "merge_tau_ns", "merge_log_r")
        for name in positive:
            value = float(getattr(self, name))
            if not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.grade_ratio < 1:
            raise ValueError("grade_ratio must be in (0, 1)")
        for name in ("a_gauss", "phi_gauss", "phi_uniform", "segment_max_elements",
                     "pixel_face", "ring_nodes", "fused_pixel_face", "fused_ring_nodes"):
            if int(getattr(self, name)) < 1:
                raise ValueError(f"{name} must be a positive integer")
        for name, minimum in (("max_a_breaks", 3), ("screen_pixel_face", 1),
                              ("screen_ring_nodes", 1), ("screen_refine_factor", 1)):
            value = getattr(self, name)
            if (isinstance(value, (bool, np.bool_))
                    or not isinstance(value, (int, np.integer)) or value < minimum):
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if self.fine_covariance_tolerance is not None and not float(self.fine_covariance_tolerance) > 0:
            raise ValueError("fine_covariance_tolerance must be positive or None")
        if (int(self.fine_parent_pixel_face) < 0 or not float(self.fine_parent_smoothing) > 0
                or not float(self.fine_parent_time_spread_ns) >= 0):
            raise ValueError("fine_parent_pixel_face >= 0, fine_parent_smoothing > 0 and "
                             "fine_parent_time_spread_ns >= 0 required")
        if self.element_method not in ("auto", "segment", "grouped"):
            raise ValueError("element_method must be auto, segment or grouped")
        if not np.isfinite(self.screen_margin) or self.screen_margin < 1:
            raise ValueError("screen_margin must be finite and >= 1")
        if not np.isfinite(self.batch_charge_tolerance_pe) or self.batch_charge_tolerance_pe < 0:
            raise ValueError("batch_charge_tolerance_pe must be finite and nonnegative")
        if not np.isfinite(self.min_distance_m) or self.min_distance_m < 0:
            raise ValueError("min_distance_m must be finite and nonnegative")
        if self.max_distance_m is not None and (
                not np.isfinite(self.max_distance_m) or self.max_distance_m <= 0):
            raise ValueError("max_distance_m must be finite and positive")


# ---------------------------------------------------------------------------
# The response
# ---------------------------------------------------------------------------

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
    orders: tuple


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
    computed_orders: tuple = (0, 1)

    #: What the response says of order >= 2.
    ORDER_GE2 = "not computed"

    @property
    def charge_pe(self) -> np.ndarray:
        """Charge of orders 0 and 1 at all times, pe, shape (N,)."""
        return self.charge_orders_pe.sum(axis=1)

    @property
    def bins_pe(self) -> np.ndarray:
        """Charge of orders 0 and 1 per bin, pe, shape (N, E - 1)."""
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
        """
        choices = {0: (0,), 1: (1,), "0": (0,), "1": (1,), "0+1": (0, 1), "prompt": (0, 1)}
        if component in (2, "2", ">=2", "all"):
            raise OrderNotComputedError(
                "order >= 2 was not computed by transport_prompt; use "
                "ShowerTransport, MuonTransport or EventTransport for the full response")
        if component not in choices:
            raise ValueError("component must be 0, 1 or 0+1")
        selected = choices[component]
        return PromptComponent(charge_pe=self.charge_orders_pe[:, selected].sum(axis=1),
                               bins_pe=self.bins_orders_pe[:, :, selected].sum(axis=2),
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
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        metadata = {"schema": RESPONSE_SCHEMA, "method": self.method,
                    "computed_orders": list(self.computed_orders), "order_ge2": self.ORDER_GE2,
                    **self.metadata}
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
        """
        with np.load(path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"]))
            if metadata.get("schema") != RESPONSE_SCHEMA:
                raise ValueError("not a LightHit prompt response")
            orders = tuple(int(v) for v in archive["computed_orders"])
            if orders != (0, 1) or metadata.get("order_ge2") != cls.ORDER_GE2:
                raise ValueError("prompt response must record computed_orders (0, 1)")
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
        """
        count, bins = self.bins_orders_pe.shape[:2]
        components = np.zeros((count, bins, 3))
        components[:, :, :2] = self.bins_orders_pe
        charge = np.zeros((count, 3))
        charge[:, :2] = self.charge_orders_pe
        return components, charge, list(self.computed_orders)


def json_value(value: object) -> object:
    """A numpy value or a path as a value that :mod:`json` writes.

    Parameters
    ----------
    value : numpy array, numpy scalar or Path

    Returns
    -------
    list, scalar or str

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


# ---------------------------------------------------------------------------
# Order 1 of one pencil (module docstring)
# ---------------------------------------------------------------------------

def order1_path_m(y: np.ndarray, *, r_m: float, theta: float) -> np.ndarray:
    r"""Total path of a photon of order 1 scattered by :math:`\chi = 2\arctan y`.

    .. math::
        S = r\cos\theta + r\sin\theta\, y

    (module docstring, "Order 1 of one pencil").

    Parameters
    ----------
    y : array
        :math:`\tan(\chi/2) \ge \tan(\theta/2)`.
    r_m : float
        Distance from the pencil to the OM, m.
    theta : float
        Angle between the pencil and the OM direction, rad.

    Returns
    -------
    array
        :math:`S`, m.

    Example
    -------
    The scattering at the start, :math:`\chi = \theta`, keeps the straight path:

    >>> float(order1_path_m(np.tan(0.5), r_m=2.0, theta=1.0))
    2.0
    """
    return r_m * np.cos(theta) + r_m * np.sin(theta) * y


def order1_integrand(y: np.ndarray, *, r_m: float, theta: float, medium: Medium,
                     look_along: float = 0.0, look_across: float = 0.0,
                     polynomial: np.ndarray = (1.0,)) -> np.ndarray:
    r"""Order-1 fluence of one photon per unit :math:`y = \tan(\chi/2)`, m\ :sup:`-2`.

    .. math::
        \frac{dN_1}{dy} = \frac{\mu_s}{r\sin\theta}\, e^{-\mu_t S}\,
        p(\cos\chi)\, A(\cos\chi\, c_1 + \sin\chi\, c_3)\, \frac{2}{1 + y^2},

    with :math:`S` of :func:`order1_path_m`,
    :math:`\cos\chi = (1 - y^2)/(1 + y^2)`, :math:`\sin\chi = 2y/(1 + y^2)`
    (module docstring, "Order 1 of one pencil"). Its integral from
    :math:`\tan(\theta/2)` to :math:`\infty` is :math:`N_1`.

    Parameters
    ----------
    y : array
        :math:`\tan(\chi/2)`.
    r_m : float
        Distance from the pencil to the OM, m.
    theta : float
        Angle between the pencil and the OM direction, rad, in :math:`(0, \pi)`.
    medium : lighthit.medium.Medium
        :math:`\mu_s,\ \mu_t,\ g`.
    look_along, look_across : float
        :math:`c_1 = \hat s_0\cdot\hat n` and :math:`c_3 = \hat e_\perp\cdot\hat n`
        for the unit look :math:`\hat n` of the OM.
    polynomial : (K,) array
        :math:`a_k` of :math:`A(x) = \sum_k a_k x^k`; 1 by default.

    Returns
    -------
    array
        :math:`dN_1/dy`, m\ :sup:`-2`.

    Notes
    -----
    ``tests/test_prompt.py`` checks its integral against
    :func:`lighthit.single.single_spectrum` (:math:`A = 1`) and
    :func:`lighthit.prompt_reference.pencil_order1_bins`.

    Example
    -------
    >>> from lighthit.medium import synthetic_medium
    >>> value = order1_integrand(np.array([1.0]), r_m=2.0, theta=1.0, medium=synthetic_medium())
    >>> bool(value[0] > 0)
    True
    """
    y = np.asarray(y, float)
    one_plus_y2 = 1.0 + y * y
    cos_chi = (1.0 - y * y) / one_plus_y2
    sin_chi = 2.0 * y / one_plus_y2
    path_m = order1_path_m(y, r_m=r_m, theta=theta)
    acceptance = np.polynomial.polynomial.polyval(cos_chi * look_along + sin_chi * look_across,
                                                  np.asarray(polynomial, float))
    return (medium.scattering_per_m / (r_m * np.sin(theta)) * np.exp(-medium.extinction_per_m * path_m)
            * hg_phase(cos_chi, medium.g) * acceptance * 2.0 / one_plus_y2)


# ---------------------------------------------------------------------------
# 1. Optics
# ---------------------------------------------------------------------------

def spectral_tables(kernel: TransportKernel) -> dict:
    r"""Optics and Cherenkov weights of the wavelength nodes of a kernel (step 1).

    .. math::
        s_{0,b} = \frac{w_b\,\eta_b}{\lambda_b^2}, \qquad
        s_{2,b} = \frac{w_b\,\eta_b}{\lambda_b^2 n_b^2}, \qquad
        \mu_{t,b} = \mu_{a,b} + \mu_{s,b}, \qquad v_b = \frac{c}{n_{g,b}} .

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Medium, OM spectral efficiency and wavelength nodes.

    Returns
    -------
    dict of (B,) arrays
        ``wavelength_nm``, ``weight_nm`` (:math:`w_b`, nm), ``efficiency``
        (:math:`\eta_b`), ``mus``, ``mua``, ``mut`` (1/m), ``speed`` (m/ns),
        ``phase_index``, ``group_index``, ``s0w``, ``s2w`` (1/nm). The keys
        are those the order-1 tables read.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> tables = spectral_tables(example_kernel([[3.0, 0.0, 0.0]]))
    >>> len(tables["wavelength_nm"]), bool(np.allclose(tables["s2w"], tables["s0w"] / tables["phase_index"] ** 2))
    (32, True)
    """
    wavelength_nm = np.asarray(kernel.wavelength.wavelength_nm, float)
    weight_nm = np.asarray(kernel.wavelength.weight_nm, float)
    sample = kernel.medium.sample(wavelength_nm)
    efficiency = np.array([float(kernel.detector.spectral_weight(float(w))) for w in wavelength_nm])
    mus = np.asarray(sample["scattering_per_m"], float)
    mua = np.asarray(sample["absorption_per_m"], float)
    speed = C_VACUUM_M_PER_NS / np.asarray(sample["group_index"], float)
    phase = np.asarray(sample["phase_index"], float)
    s0w = weight_nm * efficiency / wavelength_nm ** 2
    s2w = weight_nm * efficiency / (wavelength_nm ** 2 * phase ** 2)
    return {"wavelength_nm": wavelength_nm, "weight_nm": weight_nm, "efficiency": efficiency,
            "mus": mus, "mua": mua, "mut": mua + mus, "speed": speed, "phase_index": phase,
            "group_index": np.asarray(sample["group_index"], float), "s0w": s0w, "s2w": s2w}


def acceptance_polynomial(alpha: np.ndarray) -> np.ndarray:
    r"""Monomial coefficients :math:`a_k` of the acceptance from its Legendre coefficients (step 1).

    .. math::
        A(x) = \sum_\ell \alpha_\ell\, \frac{2\ell + 1}{4\pi}\, P_\ell(x)
             = \sum_k a_k x^k .

    Parameters
    ----------
    alpha : (L + 1,) array
        :math:`\alpha_\ell` (``kernel.acceptance()["alpha"]``).

    Returns
    -------
    (L + 1,) array
        :math:`a_k`.

    Example
    -------
    An isotropic OM, :math:`\alpha_0 = 4\pi`, has :math:`A = 1`:

    >>> acceptance_polynomial(np.array([4 * np.pi]))
    array([1.])
    """
    alpha = np.asarray(alpha, float)
    series = alpha * (2 * np.arange(len(alpha)) + 1) / (4 * np.pi)
    return legendre.leg2poly(series)


def thread_count() -> int:
    """Number of threads of the compiled kernels and of the thread pools of order 1.

    Returns
    -------
    int
        ``numba.get_num_threads()``; set by ``NUMBA_NUM_THREADS``.

    Example
    -------
    >>> thread_count() >= 1
    True
    """
    import numba
    return int(numba.get_num_threads())


# ---------------------------------------------------------------------------
# 2. Source
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Segments:
    r"""Straight Cherenkov segments with the densities of the two fields per metre.

    Attributes
    ----------
    start_m : (N, 3) array
        Start of every segment, m.
    direction : (N, 3) array
        Unit direction.
    length_m : (N,) array
        Length, m.
    field0_per_m, field2_per_m : (N,) arrays
        :math:`c_0/\ell` and :math:`c_2/\ell`, photons nm per m.
    cone_cosine : (N,) array
        :math:`\cos\theta_c = 1/(\beta n)` at the reference index.
    start_ns : (N,) array
        Emission time at the start, ns.
    ns_per_m : (N,) array
        Emission time per metre along the segment, :math:`1/(\beta c)`, ns/m.
    """
    start_m: np.ndarray
    direction: np.ndarray
    length_m: np.ndarray
    field0_per_m: np.ndarray
    field2_per_m: np.ndarray
    cone_cosine: np.ndarray
    start_ns: np.ndarray
    ns_per_m: np.ndarray

    @classmethod
    def of_track(cls, track: CherenkovTrack) -> Segments:
        r"""The track as one segment with the Frank-Tamm fields.

        :math:`c_0/\ell = 2\pi\alpha\cdot 10^9`, :math:`c_2 = -c_0/\beta^2`
        (:data:`lighthit.constants.FRANK_TAMM_PREFACTOR_NM_PER_M`).

        Parameters
        ----------
        track : lighthit.sources.CherenkovTrack

        Returns
        -------
        Segments

        Example
        -------
        >>> import lighthit as lh
        >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=1.0)
        >>> float(Segments.of_track(track).ns_per_m[0]) == 1 / 0.299792458
        True
        """
        direction = np.asarray(track.direction, float)
        direction = direction / np.linalg.norm(direction)
        density = FRANK_TAMM_PREFACTOR_NM_PER_M
        beta = float(track.beta)
        return cls(start_m=np.asarray(track.start_m, float)[None, :], direction=direction[None, :],
                   length_m=np.array([float(track.length_m)]), field0_per_m=np.array([density]),
                   field2_per_m=np.array([-density / beta ** 2]),
                   cone_cosine=np.array([1.0 / (beta * track.reference_phase_index)]),
                   start_ns=np.array([float(track.time_ns)]),
                   ns_per_m=np.array([1.0 / (beta * C_VACUUM_M_PER_NS)]))

    @classmethod
    def of_elements(cls, elements: SpectralLightElements) -> Segments:
        """Every element as one segment, with its cone at ``elements.reference_phase_index``.

        Parameters
        ----------
        elements : lighthit.sources.SpectralLightElements

        Returns
        -------
        Segments

        Example
        -------
        >>> import lighthit as lh
        >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=1.0)
        >>> len(Segments.of_elements(track.to_elements(step_m=0.5)).length_m)
        4
        """
        length_m = np.asarray(elements.length_m, float)
        return cls(start_m=np.ascontiguousarray(elements.start_m, float),
                   direction=np.ascontiguousarray(elements.direction, float), length_m=length_m,
                   field0_per_m=np.asarray(elements.coefficient0, float) / length_m,
                   field2_per_m=np.asarray(elements.coefficient2, float) / length_m,
                   cone_cosine=1.0 / (np.asarray(elements.beta, float) * elements.reference_phase_index),
                   start_ns=np.asarray(elements.start_ns, float),
                   ns_per_m=(np.asarray(elements.end_ns, float) - np.asarray(elements.start_ns, float))
                   / length_m)


@dataclass(frozen=True)
class PromptSource:
    """The source as orders 0 and 1 read it (step 2).

    Attributes
    ----------
    source : object
        The source as given.
    elements : lighthit.sources.SpectralLightElements
        Its elements above the Cherenkov threshold at some wavelength.
    segments : Segments
        Their segments (the track itself for a :class:`lighthit.sources.CherenkovTrack`).
    algorithm : str
        ``"segment"`` or ``"grouped"``.
    spectral_cone : bool
        The cone follows the phase index of every band.
    origins_ns : (N,) array
        Clock origin of every OM, ns.
    time_origin : str
        How the origins were chosen.
    original_elements : int
        Elements before the threshold cut.
    coefficient_fraction_dropped : float
        Share of :math:`\\sum c_0` dropped by the cut.
    """
    source: object
    elements: SpectralLightElements
    segments: Segments
    algorithm: str
    spectral_cone: bool
    origins_ns: np.ndarray
    time_origin: str
    original_elements: int
    coefficient_fraction_dropped: float


def prepare_source(kernel: TransportKernel, source: object, config: PromptConfig, *, tables: dict,
                   positions_m: np.ndarray, time_origin_ns: np.ndarray | None = None) -> PromptSource:
    r"""Elements above threshold, segments, algorithm and clock origins (step 2).

    An element emits at some wavelength if :math:`\beta n > 1` for the
    largest phase index of the nodes (spectral cone) or the smallest (cone
    frozen at the reference index). The clock origin of an OM is the
    earliest arrival of the light at the group speed of the fastest node:
    from the start of the track (:meth:`lighthit.sources.CherenkovTrack.earliest_arrival_ns`),
    from the start of the earliest element, or, for a source longer than the
    radial range of the kernel or than half the time window, from the
    nearest element (:func:`lighthit.basis_response.earliest_element_arrival`).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    source : CherenkovTrack, G4Shower, SyntheticShower or SpectralLightElements
    config : PromptConfig
        ``element_method`` and ``segment_max_elements``.
    tables : dict
        :func:`spectral_tables` of the kernel.
    positions_m : (N, 3) array
        OM centres, m.
    time_origin_ns : (N,) array, optional
        Origins given by the caller, ns.

    Returns
    -------
    PromptSource

    Example
    -------
    A track of 10 m in elements of 0.25 m, with the segment algorithm:

    >>> import lighthit as lh
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> tables = spectral_tables(kernel)
    >>> oms = PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prepare_source(kernel, track, PromptConfig(), tables=tables, positions_m=oms.positions_m)
    >>> prepared.algorithm, len(prepared.elements)
    ('segment', 40)
    """
    elements = kernel._source_elements(source)
    spectral_cone = elements.cone_model == "spectral"
    original_elements = len(elements)
    original_coefficient = float(elements.coefficient0.sum())
    threshold_phase = np.max(tables["phase_index"]) if spectral_cone else np.min(tables["phase_index"])
    above = elements.beta * float(threshold_phase) > 1
    if not np.any(above):
        raise ValueError("source is below Cherenkov threshold over the wavelength range")
    if not np.all(above):
        elements = elements.subset(above)
    dropped = 1 - float(elements.coefficient0.sum()) / original_coefficient
    fastest_group = float(np.min(tables["group_index"]))

    local_origin = False
    if isinstance(source, CherenkovTrack):
        if source.beta * float(threshold_phase) <= 1:
            raise ValueError("source is below Cherenkov threshold over the wavelength range")
        origins = source.earliest_arrival_ns(positions_m, fastest_group)
        segments = Segments.of_track(source)
        algorithm = "segment"
        described = "earliest straight-track emission and group flight"
    else:
        first = int(np.argmin(elements.start_ns))
        origins = (float(elements.start_ns[first])
                   + np.linalg.norm(positions_m - elements.start_m[first], axis=1)
                   / (C_VACUUM_M_PER_NS / fastest_group))
        segments = Segments.of_elements(elements)
        algorithm = config.element_method
        if algorithm == "auto":
            algorithm = "segment" if len(elements) <= config.segment_max_elements else "grouped"
        described = "earliest element start and fastest group flight"
        extent_m = float(np.linalg.norm(np.ptp(elements.midpoints_m, axis=0)))
        span_ns = float(np.max(elements.end_ns) - np.min(elements.start_ns))
        window_ns = float(np.ptp(np.asarray(kernel.config.relative_time_edges_ns, float)))
        local_origin = time_origin_ns is None and (
            extent_m > float(kernel.config.radial_range_m[1])
            or span_ns > LOCAL_ORIGIN_WINDOW_FRACTION * window_ns)
        if local_origin:
            from .basis_response import earliest_element_arrival
            origins = earliest_element_arrival(
                np.ascontiguousarray(positions_m), np.ascontiguousarray(elements.start_m),
                np.ascontiguousarray(elements.direction), np.ascontiguousarray(elements.length_m),
                np.ascontiguousarray(elements.start_ns), fastest_group)
            described = "earliest local segment and fastest group flight"
    if time_origin_ns is not None:
        origins = np.asarray(time_origin_ns, float)
        if origins.shape != (len(positions_m),) or not np.isfinite(origins).all():
            raise ValueError("time_origin_ns must be finite with one value per OM")
        described = "caller-supplied per-OM origin"
    return PromptSource(source=source, elements=elements, segments=segments, algorithm=algorithm,
                        spectral_cone=spectral_cone, origins_ns=np.asarray(origins, float),
                        time_origin=described, original_elements=original_elements,
                        coefficient_fraction_dropped=dropped)


# ---------------------------------------------------------------------------
# 3. OMs
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PromptOMs:
    """The OMs of a kernel as the steps read them.

    Attributes
    ----------
    positions_m : (N, 3) array
        Centres, m.
    looks : (N, 3) array
        Unit vectors along which an OM looks at the arriving light
        (``-orientations``).
    areas_m2 : (N,) array
        Collection areas, m\\ :sup:`2`.
    edges_ns : (E,) array
        Bin edges from the clock origin, ns.
    threshold_pe : float
        :math:`T`, pe.
    extra_pe : (N,) array
        :math:`q_e`, pe (0 without ``selection_extra_charge``).
    """
    positions_m: np.ndarray
    looks: np.ndarray
    areas_m2: np.ndarray
    edges_ns: np.ndarray
    threshold_pe: float
    extra_pe: np.ndarray

    @classmethod
    def of(cls, kernel: TransportKernel, selection_extra_charge: np.ndarray | None = None) -> PromptOMs:
        """The OMs of ``kernel`` with the extra charge of the caller.

        Parameters
        ----------
        kernel : lighthit.transport.TransportKernel
        selection_extra_charge : (N,) array, optional
            :math:`q_e`, pe.

        Returns
        -------
        PromptOMs

        Example
        -------
        >>> from lighthit.direct_ring import example_kernel
        >>> PromptOMs.of(example_kernel([[3.0, 0.0, 0.0]])).looks
        array([[-0., -0.,  1.]])
        """
        detector = kernel.detector
        positions_m = np.ascontiguousarray(detector.positions_m, float)
        extra_pe = (np.zeros(len(positions_m)) if selection_extra_charge is None
                    else np.asarray(selection_extra_charge, float))
        if extra_pe.shape != (len(positions_m),) or not np.isfinite(extra_pe).all():
            raise ValueError("selection_extra_charge must be finite per OM")
        return cls(positions_m=positions_m, looks=np.ascontiguousarray(-detector.orientations, float),
                   areas_m2=np.asarray(detector.effective_area_m2, float),
                   edges_ns=np.asarray(kernel.config.relative_time_edges_ns, float),
                   threshold_pe=float(kernel.config.threshold_pe), extra_pe=extra_pe)


@dataclass(frozen=True)
class OMSelection:
    """The OMs that orders 0 and 1 compute (step 3).

    Attributes
    ----------
    distance_m : (N,) array
        Distance to the nearest element, m.
    bound_pe : (N,) array
        :math:`q_{max}` of the module docstring, pe.
    computed : (N,) bool array
        Within ``max_distance_m``, or beyond it with the bound above the
        threshold and within the reach of order 1.
    extended : (N,) bool array
        The latter.
    max_distance_m : float
        The distance limit, m.
    """
    distance_m: np.ndarray
    bound_pe: np.ndarray
    computed: np.ndarray
    extended: np.ndarray
    max_distance_m: float

    @property
    def work(self) -> np.ndarray:
        """Indices of the computed OMs."""
        return np.flatnonzero(self.computed)


def emitted_photons(elements: SpectralLightElements, *, tables: dict, spectral_cone: bool) -> float:
    r"""Photons emitted on the wavelength nodes, :math:`\sum_b w_b \sum_i dN_i/d\lambda(\lambda_b)`.

    With a spectral cone the density of every element is clipped at zero
    below its threshold (:meth:`lighthit.sources.SpectralLightElements.photon_density_per_nm`).

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
    tables : dict
        :func:`spectral_tables`.
    spectral_cone : bool

    Returns
    -------
    float
        Photons.

    Example
    -------
    About 250 photons per cm of a track of :math:`\beta = 1` over 350-600 nm:

    >>> import lighthit as lh
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> tables = spectral_tables(kernel)
    >>> oms = PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prepare_source(kernel, track, PromptConfig(), tables=tables, positions_m=oms.positions_m)
    >>> round(emitted_photons(prepared.elements, tables=tables, spectral_cone=False) / 1000.0)
    248
    """
    wavelength_nm = tables["wavelength_nm"]
    if spectral_cone:
        density = elements.photon_density_per_nm(wavelength_nm, tables["phase_index"])
        return float(np.sum(tables["weight_nm"][None, :] * np.maximum(density, 0.0)))
    return float(np.sum(tables["weight_nm"] * (
        elements.coefficient0.sum() / wavelength_nm ** 2
        + elements.coefficient2.sum() / (wavelength_nm ** 2 * tables["phase_index"] ** 2))))


def order1_reach_m(kernel: TransportKernel, algorithm: str, max_distance_m: float) -> float:
    """Largest OM distance at which order 1 can be computed, m (step 3).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    algorithm : str
        ``"grouped"`` reads the glass tables up to their largest radius;
        ``"segment"`` keeps ``max_distance_m``.
    max_distance_m : float
        The limit of the settings, m.

    Returns
    -------
    float
        m.

    Example
    -------
    >>> order1_reach_m(None, "segment", 300.0)
    300.0
    """
    if algorithm == "grouped":
        from .receiver_prompt import first_entry_backend
        return max(max_distance_m, float(first_entry_backend(kernel).radius_range[1]))
    return max_distance_m


def select_oms(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *,
               tables: dict, oms: PromptOMs) -> OMSelection:
    r"""The OMs within ``max_distance_m`` of the source, and those beyond it whose bound reaches the threshold (step 3).

    .. math::
        q_{max} = 10\, N_{em}\, A_{OM}\, \max_x |A(x)|\, \max_b\eta_b\,
        \frac{e^{-\min_b\mu_{a,b}\, d}}{4\pi d^2} .

    With the default ``max_distance_m`` (the radial range of the kernel,
    which orders 0 and 1 do not read) an OM beyond it whose bound reaches
    the threshold is computed up to :func:`order1_reach_m`.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : PromptSource
    config : PromptConfig
        ``max_distance_m`` and ``min_distance_m``.
    tables : dict
        :func:`spectral_tables`.
    oms : PromptOMs

    Returns
    -------
    OMSelection

    Raises
    ------
    ValueError
        An OM beyond the reach has a bound at or above the threshold, or a
        computed OM is closer than ``min_distance_m`` to an element.

    Example
    -------
    The OM 400 m away is far below the threshold and is not computed:

    >>> import lighthit as lh
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> tables = spectral_tables(kernel)
    >>> oms = PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prepare_source(kernel, track, PromptConfig(), tables=tables, positions_m=oms.positions_m)
    >>> select_oms(kernel, prepared, PromptConfig(), tables=tables, oms=oms).computed
    array([ True, False])
    """
    from . import _prompt_numba as kernels
    max_distance_m = (float(kernel.config.radial_range_m[1]) if config.max_distance_m is None
                      else float(config.max_distance_m))
    segments = prepared.segments
    distance_m = kernels.min_distance_to_segments(
        receivers=np.ascontiguousarray(oms.positions_m, float), start=np.ascontiguousarray(segments.start_m, float),
        direction=np.ascontiguousarray(segments.direction, float),
        length=np.ascontiguousarray(segments.length_m, float))
    computed = distance_m <= max_distance_m

    # the bound q_max
    emitted = emitted_photons(prepared.elements, tables=tables, spectral_cone=prepared.spectral_cone)
    peak_acceptance = float(np.max(np.abs(np.asarray(
        kernel.detector.angular_acceptance(np.linspace(-1, 1, ACCEPTANCE_SAMPLES)), float))))
    far_m = np.maximum(distance_m, TINY_DISTANCE_M)
    bound_pe = (BOUND_SAFETY * max(emitted, 0.0) * oms.areas_m2 * peak_acceptance
                * float(np.max(tables["efficiency"]))
                * np.exp(-float(np.min(tables["mua"])) * far_m) / (4 * np.pi * far_m ** 2))

    # beyond the limit: computed up to the reach of order 1, or refused
    unsafe = (~computed) & (bound_pe >= oms.threshold_pe)
    extended = np.zeros(len(distance_m), bool)
    if np.any(unsafe) and config.max_distance_m is None:
        reach_m = order1_reach_m(kernel, prepared.algorithm, max_distance_m)
        extended = unsafe & (distance_m <= reach_m)
        computed = computed | extended
        unsafe = unsafe & ~extended
    if np.any(unsafe):
        raise ValueError(f"{int(unsafe.sum())} OMs beyond max_distance_m={max_distance_m:g} have a "
                         "conservative estimate above threshold; increase max_distance_m")
    too_close = computed & (distance_m < config.min_distance_m)
    if np.any(too_close):
        raise ValueError(f"{int(too_close.sum())} OMs are closer than min_distance_m="
                         f"{config.min_distance_m:g} m to the source")
    return OMSelection(distance_m=distance_m, bound_pe=bound_pe, computed=computed, extended=extended,
                       max_distance_m=max_distance_m)


# ---------------------------------------------------------------------------
# 4. Order 0
# ---------------------------------------------------------------------------

def ballistic_backend() -> Callable:
    """The closed form of order 0: :func:`lighthit.ballistic_fast.ballistic_directional_fast`, or the numpy one.

    Returns
    -------
    callable
        With the signature of :func:`lighthit.ballistic.ballistic_directional`.

    Example
    -------
    >>> ballistic_backend().__name__
    'ballistic_directional_fast'
    """
    if find_spec("numba") is not None:
        try:
            from .ballistic_fast import ballistic_directional_fast
            return ballistic_directional_fast
        except ImportError:  # pragma: no cover
            pass
    return ballistic_directional  # pragma: no cover


def ballistic_fields(prepared: PromptSource, tables: dict) -> Callable:
    r"""The photons of every element and its cone on one wavelength node, for order 0 (step 4).

    The photons per nm of an element at :math:`\lambda_b` are

    .. math::
        \frac{c_0}{\lambda_b^2} + \frac{c_2}{\lambda_b^2 n_b^2}
        \quad\text{(elements)}, \qquad
        \frac{c_0}{\lambda_b^2}\Big(1 - \frac{1}{\beta^2 n_b^2}\Big)
        \quad\text{(a track)},

    (field 0 minus field 2 over :math:`n_b^2`). A spectral cone keeps the
    elements above threshold at :math:`n_b` and opens at :math:`n_b`; a
    frozen cone opens at the reference index.

    Parameters
    ----------
    prepared : PromptSource
    tables : dict
        :func:`spectral_tables`.

    Returns
    -------
    callable
        ``field(b)`` gives ``(elements, cone_cosine)`` of node ``b``, or None
        when no element emits there.

    Example
    -------
    >>> import lighthit as lh
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> tables = spectral_tables(kernel)
    >>> oms = PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prepare_source(kernel, track, PromptConfig(), tables=tables, positions_m=oms.positions_m)
    >>> photons, cone_cosine = ballistic_fields(prepared, tables)(0)
    >>> len(photons.photons), round(float(cone_cosine[0]), 4)
    (40, 0.7407)
    """
    elements = prepared.elements
    if prepared.spectral_cone:
        def spectral(band: int):
            phase = float(tables["phase_index"][band])
            emitting = elements.beta * phase > 1
            if not np.any(emitting):
                return None
            subset = elements if np.all(emitting) else elements.subset(emitting)
            field0 = subset.field(0, phase_index=phase)
            field2 = subset.field(2, phase_index=phase)
            s0 = 1.0 / tables["wavelength_nm"][band] ** 2
            s2 = s0 / phase ** 2
            return (replace(field0, photons=np.ascontiguousarray(s0 * field0.photons - s2 * field2.photons)),
                    field0.cone_cosine)
        return spectral
    field0 = elements.field(0)
    field2 = elements.field(2)
    if isinstance(prepared.source, CherenkovTrack):
        beta = float(prepared.source.beta)
        factor = (1.0 / tables["wavelength_nm"] ** 2
                  * (1.0 - 1.0 / (beta ** 2 * tables["phase_index"] ** 2)))

        def track(band: int):
            return replace(field0, photons=np.ascontiguousarray(factor[band] * field0.photons)), field0.cone_cosine
        return track

    def frozen(band: int):
        s0 = 1.0 / tables["wavelength_nm"][band] ** 2
        s2 = 1.0 / (tables["wavelength_nm"][band] ** 2 * tables["phase_index"][band] ** 2)
        return (replace(field0, photons=np.ascontiguousarray(s0 * field0.photons - s2 * field2.photons)),
                field0.cone_cosine)
    return frozen


def order0_charge(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                  oms: PromptOMs, work: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    r"""Order 0 of the OMs ``work`` at all times, pe (step 4).

    .. math::
        q_0 = A_{OM} \sum_b w_b\,\eta_b\, \Phi_{0,b},

    with :math:`\Phi_{0,b}` of :func:`lighthit.ballistic.ballistic_directional`
    on the photons of :func:`ballistic_fields`. Zero with
    ``ballistic_method="external"``.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : PromptSource
    config : PromptConfig
    tables : dict
        :func:`spectral_tables`.
    oms : PromptOMs
    work : (W,) int array
        OMs to compute.
    alpha : (L + 1,) array
        Legendre coefficients of the acceptance.

    Returns
    -------
    (N,) array
        :math:`q_0`, pe; 0 outside ``work``.

    Notes
    -----
    ``tests/test_prompt.py`` checks it against the closed form of a track.

    Example
    -------
    >>> import lighthit as lh
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> tables = spectral_tables(kernel)
    >>> oms = PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prepare_source(kernel, track, PromptConfig(), tables=tables, positions_m=oms.positions_m)
    >>> alpha = kernel.acceptance()["alpha"]
    >>> charge = order0_charge(kernel, prepared, PromptConfig(), tables=tables, oms=oms, work=np.array([0]),
    ...                        alpha=alpha)
    >>> bool(charge[0] > 0), float(charge[1])
    (True, 0.0)
    """
    charge = np.zeros(len(oms.positions_m))
    if config.ballistic_method != "quadrature" or not len(work):
        return charge
    ballistic = ballistic_backend()
    field = ballistic_fields(prepared, tables)
    for band in range(len(tables["wavelength_nm"])):
        detector_scale = tables["weight_nm"][band] * oms.areas_m2[work] * tables["efficiency"][band]
        emitting = field(band)
        if emitting is None:
            continue
        photons, cone_cosine = emitting
        medium = kernel.medium.band(float(tables["wavelength_nm"][band]))
        fluence, _ = ballistic(elements=photons, receivers=oms.positions_m[work], look_directions=oms.looks[work],
                               medium=medium, cone_cosine=cone_cosine, alpha=alpha)
        charge[work] += detector_scale * fluence
    return charge


def order0_bins(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                oms: PromptOMs, indices: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Order 0 of the OMs ``indices`` in the time bins, pe (step 7).

    The same sum as :func:`order0_charge`, binned from the clock origin of
    every OM; light outside the window stays out of the bins.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : PromptSource
    config : PromptConfig
    tables : dict
        :func:`spectral_tables`.
    oms : PromptOMs
    indices : (I,) int array
        OMs to bin.
    alpha : (L + 1,) array
        Legendre coefficients of the acceptance.

    Returns
    -------
    (N, E - 1) array
        pe; 0 outside ``indices``.

    Example
    -------
    The window of the kernel holds the whole order 0 of the near OM:

    >>> import lighthit as lh
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> tables = spectral_tables(kernel)
    >>> oms = PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prepare_source(kernel, track, PromptConfig(), tables=tables, positions_m=oms.positions_m)
    >>> alpha = kernel.acceptance()["alpha"]
    >>> settings = PromptConfig()
    >>> bins = order0_bins(kernel, prepared, settings, tables=tables, oms=oms, indices=np.array([0]), alpha=alpha)
    >>> charge = order0_charge(kernel, prepared, settings, tables=tables, oms=oms, work=np.array([0]), alpha=alpha)
    >>> bool(np.isclose(bins[0].sum(), charge[0], rtol=1e-9))
    True
    """
    bins = np.zeros((len(oms.positions_m), len(oms.edges_ns) - 1))
    if config.ballistic_method != "quadrature" or not len(indices):
        return bins
    ballistic = ballistic_backend()
    field = ballistic_fields(prepared, tables)
    for band in range(len(tables["wavelength_nm"])):
        detector_scale = tables["weight_nm"][band] * oms.areas_m2[indices] * tables["efficiency"][band]
        emitting = field(band)
        if emitting is None:
            continue
        photons, cone_cosine = emitting
        medium = kernel.medium.band(float(tables["wavelength_nm"][band]))
        _, binned = ballistic(elements=photons, receivers=oms.positions_m[indices],
                              look_directions=oms.looks[indices], medium=medium, cone_cosine=cone_cosine,
                              alpha=alpha, time_origin_ns=prepared.origins_ns[indices],
                              relative_edges_ns=oms.edges_ns)
        bins[indices] += detector_scale[:, None] * binned
    return bins


# ---------------------------------------------------------------------------
# 5. Order 1
# ---------------------------------------------------------------------------

def order1(*, algorithm: str, kernel: TransportKernel, elements: SpectralLightElements, segments: Segments,
           positions: np.ndarray, looks: np.ndarray, areas: np.ndarray, origins: np.ndarray, work: np.ndarray,
           tables: dict, polynomial: np.ndarray, edges: np.ndarray, config: PromptConfig,
           order0_charge: np.ndarray, coarse_only: bool = False,
           selection_extra_charge: np.ndarray | None = None, compute_bins: bool = True,
           reuse_geometry: bool = False) -> Order1Result:
    """Order 1 of elements at the OMs ``work``, counted at the first entry into the glass (step 5).

    ``"grouped"``: the pencils of the elements, grouped per OM and read from
    the glass tables, with the screen of the OMs
    (:func:`lighthit.receiver_prompt.grouped_order1`). ``"segment"``: the
    point pencils of every segment and the glass geometry
    (:func:`lighthit.receiver_segment.segment_order1`).

    Parameters
    ----------
    algorithm : str
        ``"grouped"`` or ``"segment"``.
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle.
    elements : lighthit.sources.SpectralLightElements
        The elements, with the cone they emit on.
    segments : Segments
        Their segments.
    positions, looks : (N, 3) arrays
        OM centres (m) and unit looks.
    areas : (N,) array
        Collection areas, m\\ :sup:`2`.
    origins : (N,) array
        Clock origins, ns.
    work : (W,) int array
        OMs to compute.
    tables : dict
        :func:`spectral_tables`, or some of its nodes.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    edges : (E,) array
        Bin edges from the origins, ns.
    config : PromptConfig
    order0_charge : (N,) array
        :math:`q_0`, pe, for the screen.
    coarse_only : bool
        Only the screen (grouped).
    selection_extra_charge : (N,) array, optional
        :math:`q_e`, pe, for the screen (grouped).
    compute_bins : bool
        Also the time bins (segment).
    reuse_geometry : bool
        Share the geometry of pencils at the same point (grouped).

    Returns
    -------
    lighthit.receiver_segment.Order1Result
        Charge (N,) and bins (N, E - 1) in pe, metadata.

    Example
    -------
    ``tests/test_prompt.py`` compares it with :mod:`lighthit.prompt_reference`.
    """
    if algorithm == "segment":
        from .receiver_segment import segment_order1
        if coarse_only:
            raise ValueError("first-entry segment uses its prepared analytic path fold")
        return segment_order1(kernel=kernel, segments=segments, positions=positions, looks=looks, areas=areas,
                              origins=origins, work=work, tables=tables, polynomial=polynomial, edges=edges,
                              config=config, compute_bins=compute_bins)
    if algorithm != "grouped":
        raise ValueError("first-entry Q1 supports grouped and segment quadratures")
    from .receiver_prompt import grouped_order1
    return grouped_order1(kernel=kernel, elements=elements, segments=segments, positions=positions, looks=looks,
                          areas=areas, origins=origins, work=work, tables=tables, polynomial=polynomial,
                          edges=edges, config=config, order0_charge=order0_charge, coarse_only=coarse_only,
                          selection_extra_charge=selection_extra_charge, reuse_geometry=reuse_geometry)


@dataclass(frozen=True)
class BandUnit:
    """Bands whose order 1 is computed together, and the elements that emit in them (step 5).

    Attributes
    ----------
    bands : list of int
        The wavelength nodes.
    valid : (N,) bool array
        The elements of the unit.
    cone_index : float
        Phase index of the frozen cone of the unit.
    fused : bool
        The shared unit of the elements above threshold in every band.
    tables : dict
        :func:`spectral_tables` on ``bands``.
    """
    bands: list
    valid: np.ndarray
    cone_index: float
    fused: bool
    tables: dict


def band_units(tables: dict, band_valid: list, *, fuse: bool) -> list[BandUnit]:
    r"""Bands computed together and the elements of each (step 5).

    Without fusion every band :math:`b` is a unit of its elements, the cone
    at :math:`n_b`. With fusion the first unit holds the elements above
    threshold in every band, the cone at

    .. math::
        \bar n = \frac{\sum_b s_{0,b}\, n_b}{\sum_b s_{0,b}},

    and every band keeps a unit of its other elements.

    Parameters
    ----------
    tables : dict
        :func:`spectral_tables`.
    band_valid : list of (N,) bool arrays
        The elements above threshold in every band.
    fuse : bool
        One shared unit.

    Returns
    -------
    list of BandUnit
        The shared unit first.

    Example
    -------
    >>> tables = dict(wavelength_nm=np.array([400.0, 500.0]), phase_index=np.array([1.35, 1.34]),
    ...               s0w=np.array([1.0, 1.0]))
    >>> units = band_units(tables, [np.array([True, True]), np.array([True, False])], fuse=True)
    >>> [unit.bands for unit in units], units[0].valid.tolist(), round(units[0].cone_index, 3)
    ([[0, 1], [0], [1]], [True, False], 1.345)
    """
    phase = np.asarray(tables["phase_index"], float)
    single = [BandUnit(bands=[band], valid=band_valid[band], cone_index=float(phase[band]), fused=False,
                       tables={key: value[band:band + 1] for key, value in tables.items()})
              for band in range(len(tables["wavelength_nm"]))]
    if not fuse:
        return single
    everywhere = np.logical_and.reduce(band_valid)
    weight = np.asarray(tables["s0w"], float)
    fused = BandUnit(bands=list(range(len(tables["wavelength_nm"]))), valid=everywhere,
                     cone_index=float(np.sum(weight * phase) / np.sum(weight)), fused=True, tables=tables)
    return [fused] + [replace(unit, valid=unit.valid & ~everywhere) for unit in single]


@dataclass(frozen=True)
class SpectralUnit:
    """Bands whose order 1 is computed together, with their elements (step 5).

    Attributes
    ----------
    bands : list of int
        The wavelength nodes.
    fused : bool
        The shared unit of ``fuse_bands``.
    elements : lighthit.sources.SpectralLightElements
        The elements of the unit, with the cone frozen at ``cone_index``.
    segments : Segments
        Their segments.
    tables : dict
        :func:`spectral_tables` on ``bands``.
    config : PromptConfig
        Its settings: the fused faces and rings, the batch tolerance of its
        bands.
    """
    bands: list
    fused: bool
    elements: SpectralLightElements
    segments: Segments
    tables: dict
    config: PromptConfig

    @property
    def label(self) -> int | list[int]:
        """The bands of a fused unit, the band of another."""
        return self.bands if self.fused else self.bands[0]


@dataclass(frozen=True)
class SpectralUnits:
    """The units of a spectral cone (step 5).

    Attributes
    ----------
    units : list of SpectralUnit
        Units with at least one element.
    fused : dict or None
        Faces, rings, cone index and elements of the shared unit
        (``order1_fused_bands`` of the metadata).
    """
    units: list
    fused: dict | None


def spectral_units(prepared: PromptSource, config: PromptConfig, *, tables: dict) -> SpectralUnits:
    r"""Split the elements of a spectral cone into units with one frozen cone each (step 5).

    The units of :func:`band_units`, with ``fuse_bands`` for the grouped
    algorithm of elements (not of a track); band :math:`b` holds the
    elements with :math:`\beta n_b > 1`. The fused unit takes the fused
    faces and rings. The batch tolerance is shared among the bands.

    Parameters
    ----------
    prepared : PromptSource
    config : PromptConfig
    tables : dict
        :func:`spectral_tables`.

    Returns
    -------
    SpectralUnits

    Example
    -------
    ``tests/test_receiver_prompt.py`` runs fused and per-band units.
    """
    elements = prepared.elements
    bands = len(tables["wavelength_nm"])
    band_config = replace(config, batch_charge_tolerance_pe=config.batch_charge_tolerance_pe / bands)
    fuse = (config.fuse_bands and prepared.algorithm == "grouped"
            and not isinstance(prepared.source, CherenkovTrack))
    band_valid = [elements.beta * phase > 1 for phase in tables["phase_index"]]
    raw = band_units(tables, band_valid, fuse=fuse)

    units = []
    for unit in raw:
        if not np.any(unit.valid):
            continue
        subset = elements if np.all(unit.valid) else elements.subset(unit.valid)
        subset = replace(subset, reference_phase_index=unit.cone_index, cone_model="frozen")
        if isinstance(prepared.source, CherenkovTrack):
            segments = Segments.of_track(replace(prepared.source, reference_phase_index=unit.cone_index))
        else:
            segments = Segments.of_elements(subset)
        unit_config = band_config
        if unit.fused:
            unit_config = replace(band_config, pixel_face=int(config.fused_pixel_face),
                                  ring_nodes=int(config.fused_ring_nodes),
                                  batch_charge_tolerance_pe=(config.batch_charge_tolerance_pe
                                                             * len(unit.bands) / bands))
        units.append(SpectralUnit(bands=unit.bands, fused=unit.fused, elements=subset, segments=segments,
                                  tables=unit.tables, config=unit_config))
    fused = ({"pixel_face": int(config.fused_pixel_face), "ring_nodes": int(config.fused_ring_nodes),
              "cone_phase_index": raw[0].cone_index,
              "fused_elements": int(np.count_nonzero(raw[0].valid))} if fuse else None)
    return SpectralUnits(units=units, fused=fused)


@dataclass
class Order1Screen:
    r"""The coarse order 1 of the screen and the OMs it selects (steps 5a-b).

    Attributes
    ----------
    coarse_pe : (N,) array
        :math:`\tilde q_1` summed over the units, pe.
    base_pe : (N,) array
        :math:`q_0 + q_e`, pe.
    work : (W,) int array
        The computed OMs.
    fine : (F,) int array
        The OMs selected for the fine pass.
    margin : float
        :math:`m`.
    tolerance_pe : float
        :math:`\epsilon`, pe.
    threshold_pe : float
        :math:`T`, pe.
    omission : (N, 2) array
        Skipped batches and their charge (0: no batch is skipped).
    timings : dict
        s.
    """
    coarse_pe: np.ndarray
    base_pe: np.ndarray
    work: np.ndarray
    fine: np.ndarray
    margin: float
    tolerance_pe: float
    threshold_pe: float
    omission: np.ndarray
    timings: dict


def screen_units(kernel: TransportKernel, units: list, *, prepared: PromptSource, oms: PromptOMs,
                 work: np.ndarray, polynomial: np.ndarray, order0_pe: np.ndarray,
                 config: PromptConfig) -> Order1Screen:
    r"""The coarse order 1 of every unit and the OMs of the fine pass (steps 5a-b).

    .. math::
        \tilde q_1 = \sum_{units} \tilde q_{1,u}, \qquad
        \text{fine:}\quad q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) \ge T .

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    units : list of SpectralUnit
    prepared : PromptSource
        Clock origins.
    oms : PromptOMs
    work : (W,) int array
        The computed OMs.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    order0_pe : (N,) array
        :math:`q_0`, pe.
    config : PromptConfig
        ``screen_margin``, ``batch_charge_tolerance_pe``.

    Returns
    -------
    Order1Screen

    Example
    -------
    ``tests/test_prompt.py`` checks that no OM with the bound above the
    threshold is dropped.
    """
    coarse_pe = np.zeros(len(oms.positions_m))
    omission = np.zeros((len(oms.positions_m), 2))
    timings = {}
    for unit in units:
        result = order1(algorithm=prepared.algorithm, kernel=kernel, elements=unit.elements,
                        segments=unit.segments, positions=oms.positions_m, looks=oms.looks,
                        areas=oms.areas_m2, origins=prepared.origins_ns, work=work, tables=unit.tables,
                        polynomial=polynomial, edges=oms.edges_ns, config=unit.config,
                        order0_charge=order0_pe, coarse_only=True)
        coarse_pe += result.charge
        omission += result.metadata.pop("order1_batch_omission", 0.)
        for key, value in result.metadata["timings"].items():
            timings[key] = timings.get(key, 0.0) + value
    base_pe = order0_pe + oms.extra_pe
    tolerance_pe = config.batch_charge_tolerance_pe
    fine = work[(base_pe[work] + config.screen_margin * np.maximum(coarse_pe[work] + tolerance_pe, 0.0))
                >= oms.threshold_pe]
    return Order1Screen(coarse_pe=coarse_pe, base_pe=base_pe, work=work, fine=fine,
                        margin=config.screen_margin, tolerance_pe=tolerance_pe,
                        threshold_pe=oms.threshold_pe, omission=omission, timings=timings)


@dataclass
class Order1Charges:
    """Order 1 at every OM with its levels and record (step 5).

    Attributes
    ----------
    charge_pe : (N,) array
        :math:`q_1` (fine) or :math:`\\tilde q_1` (screen only), pe.
    bins_pe : (N, E - 1) array
        Bins of the fine OMs, pe.
    level : (N,) int8 array
        ``order1_level``: 0 not computed, 1 screen only, 2 fine.
    metadata : dict
        Per-unit numerics, the screen record, ``order1_batch_omission``.
    timings : dict
        s.
    screen : Order1Screen or None
        The screen of a spectral cone.
    """
    charge_pe: np.ndarray
    bins_pe: np.ndarray
    level: np.ndarray
    metadata: dict
    timings: dict
    screen: Order1Screen | None = None


def add_timings(total: dict, timings: dict) -> None:
    """Add the run times ``timings`` into ``total``, key by key.

    Parameters
    ----------
    total, timings : dict of float
        s.

    Example
    -------
    >>> total = {"a": 1.0}
    >>> add_timings(total, {"a": 0.5, "b": 2.0})
    >>> total
    {'a': 1.5, 'b': 2.0}
    """
    for key, value in timings.items():
        total[key] = total.get(key, 0.0) + value


def fine_units(kernel: TransportKernel, units: list, *, prepared: PromptSource, oms: PromptOMs,
               targets: np.ndarray, polynomial: np.ndarray, order0_pe: np.ndarray) -> Iterator[Order1Result]:
    """Charge and bins of every unit at the OMs ``targets``, without screen (step 5c).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    units : list of SpectralUnit
    prepared : PromptSource
        Algorithm and clock origins.
    oms : PromptOMs
    targets : (F,) int array
        The OMs.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    order0_pe : (N,) array
        :math:`q_0`, pe.

    Yields
    ------
    lighthit.receiver_segment.Order1Result
        One per unit, computed when it is asked for (the bins of all
        units together would hold many copies of the bin table).

    Example
    -------
    ``tests/test_receiver_prompt.py`` runs spectral units.
    """
    for unit in units:
        yield order1(algorithm=prepared.algorithm, kernel=kernel, elements=unit.elements, segments=unit.segments,
                     positions=oms.positions_m, looks=oms.looks, areas=oms.areas_m2, origins=prepared.origins_ns,
                     work=targets, tables=unit.tables, polynomial=polynomial, edges=oms.edges_ns,
                     config=replace(unit.config, screen=False), order0_charge=order0_pe)


def spectral_order1(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                    oms: PromptOMs, work: np.ndarray, polynomial: np.ndarray, order0_pe: np.ndarray,
                    screened: bool) -> Order1Charges:
    r"""Order 1 of a spectral cone: units, screen, fine pass and its check (steps 5a-d).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : PromptSource
    config : PromptConfig
    tables : dict
        :func:`spectral_tables`.
    oms : PromptOMs
    work : (W,) int array
        The computed OMs.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    order0_pe : (N,) array
        :math:`q_0`, pe.
    screened : bool
        Run the screen (``selection_extra_charge`` given, grouped algorithm,
        ``config.screen`` and a nonzero threshold).

    Returns
    -------
    Order1Charges

    Example
    -------
    ``tests/test_prompt.py`` runs it through :func:`transport_prompt`.
    """
    from .receiver_prompt import SCREEN_LEVEL, SMALLEST_SCREEN_RATIO, TINY_CHARGE, WIDENING_FACTOR
    from .receiver_segment import FULL_LEVEL
    count = len(oms.positions_m)
    charge = np.zeros(count)
    bins = np.zeros((count, len(oms.edges_ns) - 1))
    level = np.zeros(count, dtype=np.int8)
    omission = np.zeros((count, 2))
    timings = {}
    metadata = {"order1_spectral_cone": True, "order1_by_wavelength": []}
    split = spectral_units(prepared, config, tables=tables)

    # a-b. screen and selection
    fine = work
    screen = None
    if screened:
        screen = screen_units(kernel, split.units, prepared=prepared, oms=oms, work=work,
                              polynomial=polynomial, order0_pe=order0_pe, config=config)
        charge += screen.coarse_pe
        omission += screen.omission
        add_timings(timings, screen.timings)
        level[work] = SCREEN_LEVEL
        fine = screen.fine
        metadata["order1_global_screen"] = {"enabled": True, "fine_modules": len(fine),
                                            "coarse_only_modules": len(work) - len(fine),
                                            "margin": config.screen_margin}
        charge[fine] = 0.0
        omission[fine] = 0.0

    # c. fine pass
    if len(fine):
        for unit, result in zip(split.units, fine_units(kernel, split.units, prepared=prepared, oms=oms,
                                                        targets=fine, polynomial=polynomial,
                                                        order0_pe=order0_pe)):
            unit_metadata = result.metadata
            charge[fine] += result.charge[fine]
            bins += result.bins
            omission += unit_metadata.pop("order1_batch_omission", 0.)
            unit_level = unit_metadata.pop("order1_level", None)
            if unit_level is None:
                unit_level = np.zeros(count, dtype=np.int8)
                unit_level[fine] = FULL_LEVEL
            level = np.maximum(level, unit_level)
            add_timings(timings, unit_metadata.pop("timings"))
            wavelength_nm = (tables["wavelength_nm"][unit.label].tolist() if unit.fused
                             else float(tables["wavelength_nm"][unit.label]))
            metadata["order1_by_wavelength"].append({"wavelength_nm": wavelength_nm, "fused_bands": unit.fused,
                                                     "source_elements": len(unit.elements), **unit_metadata})

    # d. check of the screen: widen the selection if the screen was too low
    if screen is not None and len(fine):
        ratio = screen.coarse_pe[fine] / np.maximum(charge[fine], TINY_CHARGE)
        worst = float(np.min(ratio))
        metadata["order1_global_screen"]["coarse_over_fine_ratio_min"] = worst
        if worst * config.screen_margin < 1.0:
            wider = WIDENING_FACTOR / max(worst, SMALLEST_SCREEN_RATIO)
            widened = work[(level[work] == SCREEN_LEVEL)
                           & (screen.base_pe[work] + wider * np.maximum(screen.coarse_pe[work] + screen.tolerance_pe,
                                                                         0.0)
                              >= oms.threshold_pe)]
            if len(widened):
                charge[widened] = 0.0
                omission[widened] = 0.0
                for result in fine_units(kernel, split.units, prepared=prepared, oms=oms, targets=widened,
                                         polynomial=polynomial, order0_pe=order0_pe):
                    charge[widened] += result.charge[widened]
                    bins[widened] += result.bins[widened]
                    omission += result.metadata.pop("order1_batch_omission", 0.)
                    add_timings(timings, result.metadata.pop("timings"))
                level[widened] = FULL_LEVEL
            metadata["order1_global_screen"]["widened_modules"] = len(widened)
            metadata["order1_global_screen"]["fine_modules"] = int((level == FULL_LEVEL).sum())
            metadata["order1_global_screen"]["coarse_only_modules"] = int((level == SCREEN_LEVEL).sum())
    metadata["order1_batch_omission"] = omission
    metadata["order1_fused_bands"] = split.fused
    return Order1Charges(charge_pe=charge, bins_pe=bins, level=level, metadata=metadata, timings=timings,
                         screen=screen)


def frozen_order1(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                  oms: PromptOMs, work: np.ndarray, polynomial: np.ndarray,
                  order0_pe: np.ndarray) -> Order1Charges:
    """Order 1 of a cone frozen at the reference index: one call of :func:`order1` with all nodes (step 5).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : PromptSource
    config : PromptConfig
    tables : dict
        :func:`spectral_tables`.
    oms : PromptOMs
    work : (W,) int array
        The computed OMs.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    order0_pe : (N,) array
        :math:`q_0`, pe.

    Returns
    -------
    Order1Charges

    Example
    -------
    ``tests/test_prompt.py`` runs it through :func:`transport_prompt`.
    """
    from .receiver_segment import FULL_LEVEL
    result = order1(algorithm=prepared.algorithm, kernel=kernel, elements=prepared.elements,
                    segments=prepared.segments, positions=oms.positions_m, looks=oms.looks, areas=oms.areas_m2,
                    origins=prepared.origins_ns, work=work, tables=tables, polynomial=polynomial,
                    edges=oms.edges_ns, config=config, order0_charge=order0_pe,
                    selection_extra_charge=oms.extra_pe)
    metadata = result.metadata
    timings = metadata.pop("timings")
    level = metadata.pop("order1_level", None)
    if level is None:
        level = np.zeros(len(oms.positions_m), dtype=np.int8)
        level[work] = FULL_LEVEL
    return Order1Charges(charge_pe=result.charge, bins_pe=result.bins, level=np.asarray(level),
                         metadata=metadata, timings=timings)


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def transport_prompt(kernel: TransportKernel, source: object, config: PromptConfig | None = None, *,
                     compute_bins_for_all: bool = False, selection_extra_charge: np.ndarray | None = None,
                     time_origin_ns: np.ndarray | None = None) -> PromptTransportResponse:
    """Orders 0 and exactly 1 of ``source`` at the OMs of ``kernel`` (steps 1-8 of the module docstring).

    Uses the medium, OMs, wavelength nodes, time edges and threshold of the
    kernel and its glass tables; never its RTE tables.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Kernel with a glass bundle (``config.first_entry_tables``).
    source : CherenkovTrack, G4Shower, SyntheticShower or SpectralLightElements
        The light.
    config : PromptConfig, optional
        The defaults if omitted.
    compute_bins_for_all : bool
        Bins for every computed OM, not only the active ones; switches the
        screen off.
    selection_extra_charge : (N,) array, optional
        :math:`q_e`, pe: light of other orders or sources counted for the
        selection and ``active``.
    time_origin_ns : (N,) array, optional
        Clock origins, ns; step 2 chooses them if omitted.

    Returns
    -------
    PromptTransportResponse

    Example
    -------
    ``tests/test_receiver_prompt.py`` and ``tests/test_prompt.py`` run
    sources through it; ``notebooks/prompt.ipynb`` goes through the steps.
    """
    if find_spec("numba") is None:
        raise ImportError("transport_prompt requires the optional Numba accelerator; "
                          "install lighthit[accelerate]")
    config = config or PromptConfig()
    if compute_bins_for_all and config.screen:
        config = replace(config, screen=False)
    # the band budgets of this call do not depend on earlier calls
    kernel._first_entry_common_charge = np.zeros(len(kernel.detector))
    began = perf_counter()
    timings = {}
    compiled_before = jit_state()

    # 1. optics
    stage = perf_counter()
    tables = spectral_tables(kernel)
    acceptance = kernel.acceptance()
    alpha = np.ascontiguousarray(acceptance["alpha"], float)
    polynomial = acceptance_polynomial(alpha)
    oms = PromptOMs.of(kernel, selection_extra_charge)
    timings["tables_seconds"] = perf_counter() - stage

    # 2. source
    stage = perf_counter()
    prepared = prepare_source(kernel, source, config, tables=tables, positions_m=oms.positions_m,
                              time_origin_ns=time_origin_ns)
    timings["source_seconds"] = perf_counter() - stage

    # 3. OMs
    stage = perf_counter()
    selection = select_oms(kernel, prepared, config, tables=tables, oms=oms)
    work = selection.work
    timings["selection_seconds"] = perf_counter() - stage

    # 4. order 0
    stage = perf_counter()
    charge = np.zeros((len(oms.positions_m), 2))
    charge[:, 0] = order0_charge(kernel, prepared, config, tables=tables, oms=oms, work=work, alpha=alpha)
    timings["order0_charge_seconds"] = perf_counter() - stage

    # 5. order 1
    stage = perf_counter()
    if prepared.spectral_cone:
        screened = (selection_extra_charge is not None and prepared.algorithm == "grouped"
                    and config.screen and oms.threshold_pe > 0)
        order1_result = spectral_order1(kernel, prepared, config, tables=tables, oms=oms, work=work,
                                        polynomial=polynomial, order0_pe=charge[:, 0], screened=screened)
        add_timings(timings, order1_result.timings)
    else:
        order1_result = frozen_order1(kernel, prepared, config, tables=tables, oms=oms, work=work,
                                      polynomial=polynomial, order0_pe=charge[:, 0])
        timings.update(order1_result.timings)
    charge[:, 1] = order1_result.charge_pe

    # 6. an OM within the batch tolerance of the threshold: repeat without it
    if (config.batch_charge_tolerance_pe > 0 and oms.threshold_pe > 0
            and np.any(np.abs(charge.sum(axis=1) + oms.extra_pe - oms.threshold_pe)
                       <= config.batch_charge_tolerance_pe)):
        result = transport_prompt(kernel, source, replace(config, batch_charge_tolerance_pe=0.),
                                  compute_bins_for_all=compute_bins_for_all,
                                  selection_extra_charge=selection_extra_charge, time_origin_ns=time_origin_ns)
        result.metadata["order1_batch_screen_fallback"] = "near-threshold OM"
        result.metadata["order1_batch_screen_requested_tolerance_pe"] = config.batch_charge_tolerance_pe
        result.metadata["timings"]["elapsed_seconds"] = perf_counter() - began
        return result
    timings["order1_seconds"] = perf_counter() - stage

    # 7. active OMs and the bins
    from .receiver_segment import FULL_LEVEL
    computed = selection.computed.copy()
    active = computed & (charge.sum(axis=1) + oms.extra_pe >= oms.threshold_pe)
    if oms.threshold_pe == 0:
        active = computed.copy()
    if selection_extra_charge is not None and np.any(active & (order1_result.level < FULL_LEVEL)):
        raise ValueError("prompt screen omitted an OM selected by the combined charge")
    stage = perf_counter()
    binned = work if compute_bins_for_all else np.flatnonzero(active)
    bins = np.zeros((len(oms.positions_m), len(oms.edges_ns) - 1, 2))
    bins[:, :, 0] = order0_bins(kernel, prepared, config, tables=tables, oms=oms, indices=binned, alpha=alpha)
    timings["order0_bins_seconds"] = perf_counter() - stage
    bins[binned, :, 1] = order1_result.bins_pe[binned]
    timings["elapsed_seconds"] = perf_counter() - began

    # 8. response
    metadata = response_metadata(kernel, prepared, config, tables=tables, acceptance=acceptance, oms=oms,
                                 selection=selection, charge=charge, bins=bins, active=active,
                                 order1_result=order1_result,
                                 options=dict(compute_bins_for_all=compute_bins_for_all,
                                              selection_extra_charge=selection_extra_charge is not None,
                                              compiled_before=compiled_before, timings=timings))
    return PromptTransportResponse(detector=kernel.detector, relative_time_edges_ns=oms.edges_ns.copy(),
                                   time_origin_ns=prepared.origins_ns, charge_orders_pe=charge,
                                   bins_orders_pe=bins, active=active, computed=computed, method="prompt",
                                   metadata=metadata)


def response_metadata(kernel: TransportKernel, prepared: PromptSource, config: PromptConfig, *, tables: dict,
                      acceptance: dict, oms: PromptOMs, selection: OMSelection, charge: np.ndarray,
                      bins: np.ndarray, active: np.ndarray, order1_result: Order1Charges,
                      options: dict) -> dict:
    """The record of a call of :func:`transport_prompt` (step 8).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    prepared : PromptSource
    config : PromptConfig
    tables : dict
        :func:`spectral_tables`.
    acceptance : dict
        ``kernel.acceptance()``.
    oms : PromptOMs
    selection : OMSelection
    charge : (N, 2) array
        Orders 0 and 1, pe.
    bins : (N, E - 1, 2) array
        pe.
    active : (N,) bool array
    order1_result : Order1Charges
    options : dict
        ``compute_bins_for_all``, ``selection_extra_charge`` (given or not),
        ``compiled_before`` (:func:`jit_state`), ``timings``.

    Returns
    -------
    dict

    Example
    -------
    ``tests/test_receiver_prompt.py`` reads it.
    """
    order1_metadata = dict(order1_result.metadata)
    omission = order1_metadata.pop("order1_batch_omission", np.zeros((len(oms.positions_m), 2)))
    order1_metadata["order1_batch_screen"] = {
        "tolerance_pe_per_om": config.batch_charge_tolerance_pe,
        "skipped_batches_per_om": omission[:, 0].astype(int).tolist(),
        "omitted_charge_estimate_pe_per_om": omission[:, 1].tolist(),
        "scope": "no batch is skipped by the first-entry order 1; the tolerance widens the screen selection"}
    units = order1_metadata.get("order1_by_wavelength") or [{}]
    order1_metadata.setdefault("order1_backward_profile", units[0].get("order1_backward_profile"))
    order1_metadata["order1_level"] = np.asarray(order1_result.level).tolist()
    order1_metadata["order1_level_legend"] = LEVEL_LEGEND
    elements = prepared.elements
    window = bins.sum(axis=1)
    outside = ~selection.computed
    ballistic = ("not computed: order 0 supplied by the caller" if config.ballistic_method == "external" else
                 "point-module quadrature: " + ballistic_backend().__module__ + "." + ballistic_backend().__name__)
    return {
        "computed_orders": [0, 1],
        "order_ge2": "not computed",
        "prompt_algorithm": prepared.algorithm,
        "source_type": type(prepared.source).__name__,
        "source_elements": len(elements),
        "source_elements_original": prepared.original_elements,
        "source_elements_dropped_at_spectral_threshold": prepared.original_elements - len(elements),
        "source_coefficient_fraction_dropped": prepared.coefficient_fraction_dropped,
        "reference_phase_index": float(elements.reference_phase_index),
        "cherenkov_cone": ("wavelength-dependent medium phase index" if prepared.spectral_cone
                           else "frozen at reference_phase_index (as the full path)"),
        "medium": {"provenance": kernel.medium.provenance, "g": float(kernel.medium.g)},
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
        "prompt_config": asdict(config),
        "threshold_pe": oms.threshold_pe,
        "max_distance_m": selection.max_distance_m,
        "computed_modules": int(selection.computed.sum()),
        "active_modules": int(active.sum()),
        "bins_for_all_computed_modules": bool(options["compute_bins_for_all"]),
        "selection_extra_charge_used": options["selection_extra_charge"],
        "omitted_beyond_max_distance": int(outside.sum()),
        "computed_beyond_max_distance": int(selection.extended.sum()),
        "omitted_conservative_bound_max_pe": (float(selection.bound_pe[outside].max()) if np.any(outside)
                                              else 0.0),
        "total_charge_pe": {"order0": float(charge[:, 0].sum()), "order1": float(charge[:, 1].sum())},
        "window_charge_pe": {"order0": float(window[:, 0].sum()), "order1": float(window[:, 1].sum())},
        "time_origin": prepared.time_origin,
        "ballistic": ballistic,
        "backend": "numba",
        "threads": thread_count(),
        "jit_warm_before_call": options["compiled_before"],
        "timings": options["timings"],
        **order1_metadata,
    }


def jit_state() -> dict:
    """Whether the compiled kernels of the pencils were compiled before in this process.

    Returns
    -------
    dict of bool
        By kernel name.

    Example
    -------
    >>> sorted(jit_state())
    ['compress_subsegments', 'finish_pencils']
    """
    from . import _prompt_numba as kernels
    return {name: bool(getattr(getattr(kernels, name), "signatures", ()))
            for name in ("compress_subsegments", "finish_pencils")}


# ---------------------------------------------------------------------------
# Pencils
# ---------------------------------------------------------------------------

# compress takes 4.4 ms for the 478 pieces of notebooks/order1.ipynb (one thread, 2026-12-12):
# NUMBA_NUM_THREADS=1 python scripts/time_order1.py
def compress(elements: SpectralLightElements, *, cone_cosine: np.ndarray, config: PromptConfig,
             parent_pixel_face: int | None = None) -> dict:
    r"""The pencils of the elements: their rings binned by position cell and direction pixel.

    Steps 1-4 of :mod:`lighthit._prompt_numba`: every element is cut into
    pieces of at most :math:`\Delta/2` (:math:`\Delta` = ``config.cell_m``),
    the ring of a piece is sampled at ``config.ring_nodes`` azimuths and the
    nodes are summed into bins of a position cell and one of the
    :math:`6F^2` pixels (:math:`F` = ``config.pixel_face``). The sub-segments,
    sorted by cell, are cut into ranges of whole cells of about
    :data:`COMPRESS_RANGE_NODES` ring nodes that run on :func:`thread_count`
    threads; a pencil sums its nodes in the order of the elements whatever
    the ranges.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        The elements.
    cone_cosine : (N,) array
        :math:`\cos\theta_c` of every element.
    config : PromptConfig
        ``cell_m``, ``pixel_face``, ``ring_nodes``.
    parent_pixel_face : int, optional
        Also sum the pencils into the parent pixels of this face, laid out by
        :func:`lighthit._prompt_screen.pack_pencils`.

    Returns
    -------
    dict
        ``position`` (P, 3) m, ``direction`` (P, 3), ``w0``, ``w2`` (P,)
        photons nm, ``time`` (P,) ns, ``major`` (P, 3), ``var_major``,
        ``var_minor`` (P,) rad\ :sup:`2`, ``pos_cov`` (P, 6) m\ :sup:`2`;
        ``ring_nodes_deposited`` without parents, the hierarchy with them.

    Example
    -------
    >>> import lighthit as lh
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=1.0)
    >>> elements = track.to_elements(step_m=0.5)
    >>> pencils = compress(elements, cone_cosine=np.full(4, 1 / 1.35), config=PromptConfig())
    >>> bool(np.isclose(pencils["w0"].sum(), elements.coefficient0.sum()))
    True
    """
    from . import _prompt_numba as kernels
    start_m = np.ascontiguousarray(elements.start_m, float)
    direction = np.ascontiguousarray(elements.direction, float)
    length_m = np.asarray(elements.length_m, float)
    start_ns = np.asarray(elements.start_ns, float)
    end_ns = np.asarray(elements.end_ns, float)
    end_m = start_m + length_m[:, None] * np.asarray(elements.direction, float)

    # the grid of cells around the elements
    cell_m = float(config.cell_m)
    piece_m = 0.5 * cell_m
    low_m = np.minimum(start_m.min(axis=0), end_m.min(axis=0)) - cell_m
    high_m = np.maximum(start_m.max(axis=0), end_m.max(axis=0)) + cell_m
    dims = np.ceil((high_m - low_m) / cell_m).astype(np.int64) + 1
    face = int(config.pixel_face)
    if float(np.prod(dims.astype(float))) * (6 * face ** 2) >= LARGEST_PENCIL_KEY:
        raise ValueError("cell grid too large for 64-bit pencil keys; increase cell_m")
    coefficient0 = np.asarray(elements.coefficient0, float)
    coefficient2 = np.asarray(elements.coefficient2, float)
    cone_cosine = np.asarray(cone_cosine, float)
    ring_nodes = int(config.ring_nodes)

    # 1. sub-segments sorted by cell, cut into ranges of whole cells
    pieces = kernels.subsegment_cells(start=start_m, direction=direction, length=length_m, start_ns=start_ns,
                                      end_ns=end_ns, cell_m=cell_m, a_step=piece_m, origin_m=low_m, dims=dims)
    order = np.argsort(pieces.cell, kind="stable")
    cells, element, sub = pieces.cell[order], pieces.element[order], pieces.sub[order]
    cuts = range_cuts(cells, per_range=max(1, COMPRESS_RANGE_NODES // ring_nodes))

    # 2-4. pencils of every range
    def run(index: int):
        chosen = slice(cuts[index], cuts[index + 1])
        nodes = (cuts[index + 1] - cuts[index]) * ring_nodes
        hash_bits = int(min(HASH_BITS_MAX, max(HASH_BITS_MIN, np.ceil(np.log2(2 * nodes + 2)))))
        binned = kernels.compress_subsegments(
            start=start_m, direction=direction, length=length_m, coefficient0=coefficient0,
            coefficient2=coefficient2, cone_cosine=cone_cosine, start_ns=start_ns, end_ns=end_ns, cell_m=cell_m,
            face_pixels=face, ring_nodes=ring_nodes, a_step=piece_m, origin_m=low_m, dims=dims,
            element=element[chosen], sub=sub[chosen], capacity=1 << hash_bits)
        keys, moments = binned.keys, binned.moments
        fine = kernels.finish_pencils(keys, moments, np.argsort(keys))
        if parent_pixel_face is None:
            return fine
        coarse_keys = parent_keys(keys, face=face, parent_face=int(parent_pixel_face))
        coarse = kernels.finish_pencils(coarse_keys, moments, np.lexsort((keys, coarse_keys)))
        with_light = moments[:, 0] > 0
        return RangePencils(fine=fine, coarse=coarse, fine_keys=np.sort(keys[with_light]),
                            coarse_keys=np.unique(coarse_keys[with_light]))

    ranges = len(cuts) - 1
    if ranges == 0:
        empty = kernels.finish_pencils(np.zeros(0, np.int64), np.zeros((0, kernels.N_PENCIL_MOMENTS)),
                                       np.zeros(0, np.int64))
        parts = [empty if parent_pixel_face is None
                 else RangePencils(fine=empty, coarse=empty, fine_keys=np.zeros(0, np.int64),
                                   coarse_keys=np.zeros(0, np.int64))]
    elif ranges == 1:
        parts = [run(0)]
    else:
        with ThreadPoolExecutor(max_workers=min(thread_count(), ranges)) as pool:
            parts = list(pool.map(run, range(ranges)))
    if parent_pixel_face is not None:
        return pack_pencils(parts, face=face, parent_face=int(parent_pixel_face))
    pencils = pencil_table(parts)
    pieces_per_element = np.maximum(1, np.ceil(np.asarray(elements.length_m) / (0.5 * config.cell_m)))
    pencils["ring_nodes_deposited"] = np.array(int(pieces_per_element.sum() * config.ring_nodes))
    return pencils


def range_cuts(cells: np.ndarray, *, per_range: int) -> list[int]:
    """Cut a list of sub-segments sorted by cell into ranges of whole cells.

    A range ends at the first cell boundary at or before ``per_range``
    sub-segments from its start; a cell with more sub-segments than that is
    a range of its own.

    Parameters
    ----------
    cells : (S,) int array
        Cell of every sub-segment, sorted.
    per_range : int
        Sub-segments of a range.

    Returns
    -------
    list of int
        Start of every range and the end of the last.

    Example
    -------
    >>> range_cuts(np.array([0, 0, 1, 1, 1, 2]), per_range=3)
    [0, 2, 5, 6]
    """
    runs = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    cuts = [0]
    while cuts[-1] < len(cells):
        target = cuts[-1] + per_range
        if target >= len(cells):
            cuts.append(len(cells))
            break
        cut = int(runs[np.searchsorted(runs, target, side="right") - 1])
        if cut <= cuts[-1]:
            # one cell holds more than a range: keep it whole
            after = int(np.searchsorted(runs, cuts[-1], side="right"))
            cut = int(runs[after]) if after < len(runs) else len(cells)
        cuts.append(cut)
    return cuts
