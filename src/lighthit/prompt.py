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
  kernel, as a :class:`lighthit.prompt_response.PromptTransportResponse`.
  The shower route (:func:`lighthit.shower.api.transport_shower`) calls it
  with order 0 left to the direct ring (``ballistic_method="external"``) and
  the light of the other orders as ``selection_extra_charge``;
  :mod:`lighthit.shower_basis` calls it for the prompt orders of its hybrid
  response.
* :func:`order1`: order 1 of a set of elements at chosen OMs, for one set of
  wavelength nodes. :func:`transport_prompt` calls it, and so do the muon
  routes (:mod:`lighthit.muon.secondary_first`,
  :mod:`lighthit.muon.muon_integral`, :mod:`lighthit.muon.first_charge_only`).
* :func:`spectral_tables`, :func:`thread_count`, :class:`Segments`,
  :class:`PromptConfig`: shared with the order-1 tables and the muon routes.

The steps live in four neighbours: :mod:`lighthit.prompt_order0` (step 4),
:mod:`lighthit.prompt_units` (step 5 of a spectral cone),
:mod:`lighthit.prompt_pencils` (the pencils that the grouped algorithm
reads) and :mod:`lighthit.prompt_response` (step 8). ``docs/prompt.md``
draws the flow.

Notation
--------
=========================  ====================================  ==================
symbol                     name in the code                      unit
=========================  ====================================  ==================
:math:`\hat s_0`           direction of a pencil (one photon     1
                           direction of a Cherenkov ring)
:math:`r,\ \theta`         distance from the pencil to the OM    m, rad
                           centre, angle between
                           :math:`\hat s_0` and the OM
                           direction
:math:`a,\ \rho`           first and second flight               m
:math:`S = a + \rho`       ``path_m``, total path                m
:math:`\chi`               scattering angle                      rad
:math:`y`                  :math:`\tan(\chi/2)`                  1
:math:`\mu_s,\ \mu_a`      scattering, absorption                1/m, 1/m
:math:`\mu_t,\ g`          extinction, HG anisotropy             1/m, 1
:math:`p(\cos\chi)`        HG phase function                     1/sr
:math:`A(x)`               acceptance of the OM at the arrival   1
                           cosine :math:`x`,
                           :math:`A = \sum_k a_k x^k`
:math:`\alpha_\ell`        Legendre coefficients of              sr
                           :math:`A`, degree :math:`\ell`
:math:`v_b`                group speed :math:`c/n_{g,b}`         m/ns
:math:`\lambda_b,\ w_b`    wavelength node, its weight           nm, nm
:math:`\eta_b,\ n_b`       spectral efficiency, phase index      1, 1
:math:`\beta`              speed of an element over c            1
:math:`\theta_c`           Cherenkov angle,                      rad
                           :math:`\cos\theta_c = 1/(\beta n)`
:math:`c_0,\ c_2`          Cherenkov coefficients of an          photons nm
                           element: :math:`dN/d\lambda =
                           c_0/\lambda^2 + c_2/(\lambda^2 n^2)`
:math:`N_\lambda`          :math:`dN/d\lambda` of an element     1/nm
                           at :math:`\lambda_b`
:math:`L_e`                length of an element                  m
:math:`s_{0,b},\ s_{2,b}`  ``s0w``, ``s2w``                      1/nm
:math:`N_{em}`             photons emitted on the nodes          1
:math:`A_{OM}`             collection area of an OM              m\ :sup:`2`
:math:`d`                  distance of an OM from the nearest    m
                           element
:math:`d_\perp,\ d_*`      distance of an OM from the line of    m
                           an element, flight from its cone
                           root to the OM
:math:`q_0,\ q_1`          order 0 and 1 of an OM                pe
:math:`\tilde q_1`         order 1 of the screen                 pe
:math:`q_{est}`            estimate of step 3                    pe
:math:`q_e`                ``selection_extra_charge``            pe
:math:`T,\ m`              threshold, ``screen_margin``          pe, 1
:math:`\epsilon`           ``batch_charge_tolerance_pe``         pe
:math:`\xi`                smallest :math:`\tilde q_1/q_1` of    1
                           the fine OMs
=========================  ====================================  ==================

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
   that cannot emit are dropped: for a spectral cone the elements with
   :math:`\beta n_b \le 1` at every node, for a cone frozen at the
   reference index the elements with :math:`\beta n_b \le 1` at some node
   (the frozen cone keeps the elements above threshold at every node);
   their straight :class:`Segments`; the algorithm of order 1 (``segment``
   for at most ``segment_max_elements`` elements, ``grouped`` above); the
   clock origin of every OM (the earliest arrival of the fastest light).
3. **OMs** (:func:`select_oms`): the OMs within ``max_distance_m`` of the
   nearest element are computed. An OM farther away is omitted if the
   estimate

   .. math::
       q_{est} = 10\, N_{em}\, A_{OM}\, \max_x |A(x)|\, \max_b\eta_b\,
       \frac{e^{-\min_b\mu_{a,b}\, d}}{4\pi d^2}

   stays below the threshold; otherwise it is computed up to the reach of
   the order-1 tables (:func:`order1_reach_m`), or the call fails. The
   estimate is the isotropic light of a point without the scattering loss,
   times 10 (:data:`ESTIMATE_FACTOR`); it is a heuristic and no bound, since the
   light of a cone is focused and that of a long track falls as :math:`1/d`.
   Measured with ``python scripts/prompt_screen.py`` ("Estimate",
   ``docs/prompt.md``).
4. **Order 0** (:mod:`lighthit.prompt_order0`): with
   ``ballistic_method="quadrature"`` the closed form of
   :mod:`lighthit.ballistic` for a point OM on every wavelength node: an
   element of :math:`N_\lambda/L_e` photons per metre and nm, at the
   distance :math:`d_\perp` of the OM from its line, reaches it from the
   point of its cone root by the flight :math:`d_* = d_\perp/\sin\theta_c`,

   .. math::
       \Phi_0 = \frac{N_\lambda}{L_e}\,
       \frac{e^{-\mu_t d_*}}{2\pi d_\perp\sin\theta_c}\, A(\hat s\cdot\hat n)

   (m\ :sup:`-2` nm\ :sup:`-1`), times :math:`w_b\eta_b` and the area; zero
   when the root lies off the element. With ``"external"`` order 0 stays 0
   and the caller adds its own (the shower route: :mod:`lighthit.direct_ring`).
5. **Order 1** (:func:`order1`). A cone frozen at the reference index is
   one call with all wavelength nodes
   (:func:`lighthit.prompt_units.frozen_order1`); with the grouped
   algorithm, ``screen`` and a nonzero threshold
   :func:`lighthit.receiver_prompt.grouped_order1` screens the OMs inside
   that call. A spectral cone opens at every :math:`n_b`, so its elements
   are split into units of one frozen cone each
   (:func:`lighthit.prompt_units.spectral_units`), and steps 5a-d run over
   all units together (:func:`lighthit.prompt_units.spectral_order1`): with
   ``selection_extra_charge``, the grouped algorithm, ``screen`` and a
   nonzero threshold,

   a. **screen**: the coarse charge :math:`\tilde q_1` of every unit at
      every computed OM (:data:`lighthit.receiver_prompt.SCREEN_THETA_RATIO`
      and the ``screen_*`` settings);
   b. **selection**: the fine pass runs where
      :math:`q_0 + q_e + m\max(\tilde q_1 + \epsilon, 0) \ge T`;
   c. **fine pass**: charge and time bins of every unit;
   d. **check** (:func:`lighthit.receiver_prompt.check_screen`): while
      :math:`\xi m < 1`, the OMs left at the screen with
      :math:`q_0 + q_e + \max(\tilde q_1 + \epsilon, 0)/\xi \ge T` get the
      fine pass too, and :math:`\xi` is taken again over all fine OMs,
      until no OM is added.

   An OM left at the screen keeps ``order1_level`` 1 (:math:`\tilde q_1`, no
   bins); its true charge is below :math:`T` only while
   :math:`q_1 \le m\,\tilde q_1` (:mod:`lighthit.prompt_units`, measured in
   ``docs/prompt.md``, "Screen").
6. **Near the threshold**: with ``batch_charge_tolerance_pe`` :math:`> 0`
   and an OM within it of the threshold, the call is repeated with the
   tolerance 0. The order-1 passes skip no batch any more
   (``order1_batch_omission`` is 0); the tolerance only widens the
   selection of step 5b.
7. **Active OMs and order 0 bins** (:func:`lighthit.prompt_order0.order0_bins`):
   ``active`` where :math:`q_0 + q_1 + q_e \ge T` (every computed OM for
   :math:`T = 0`); with ``selection_extra_charge`` given, an active OM left
   at the screen raises (the check is not made without it). The bins of
   order 0 for the active OMs (all computed OMs with
   ``compute_bins_for_all``).
8. **Response** (:class:`lighthit.prompt_response.PromptTransportResponse`):
   orders 0 and 1, and order :math:`\ge 2` marked not computed.

Threads: :func:`lighthit.prompt_pencils.compress` cuts its pieces into
ranges of whole cells and runs them on :func:`thread_count` threads; the
pencils do not depend on the ranges (``tests/test_prompt_pencils.py``).
:mod:`lighthit.receiver_prompt` computes the OMs on the same number of
threads, each OM alone.

The time budget of a band in the grouped algorithm depends on the last
full-spectrum charge :math:`Q` of the OM stored on the kernel
(``kernel._first_entry_common_charge``,
:data:`lighthit.receiver_prompt.COMMON_CHARGE_BUDGET`). :func:`transport_prompt`
sets it to 0 when it starts (:func:`reset_band_budget`), so its bins depend only on the units computed
before in the same call (the fused unit comes first).
:mod:`lighthit.muon.secondary_first` keeps one :math:`Q` per packet;
:func:`lighthit.muon.muon_integral.order1_integrals` with the grouped
algorithm keeps :math:`Q` of the earlier calls on the kernel, so its bins
can depend on what the kernel computed before.
"""
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, replace
from importlib.util import find_spec
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from numpy.polynomial import legendre

from .constants import C_VACUUM_M_PER_NS, FRANK_TAMM_PREFACTOR_NM_PER_M
from .single import hg_phase
from .sources import CherenkovTrack, SpectralLightElements

if TYPE_CHECKING:
    from .medium import Medium
    from .prompt_response import PromptTransportResponse
    from .receiver_segment import Order1Result
    from .transport import TransportKernel

__all__ = ["PromptConfig", "transport_prompt", "order1", "spectral_tables", "acceptance_polynomial",
           "thread_count", "Segments", "PromptSource", "prepare_source", "PromptOMs", "OMSelection",
           "select_oms", "ThresholdCut", "ClockOrigins", "elements_above_threshold",
           "choose_algorithm", "clock_origins", "near_threshold", "active_oms"]

#: Factor of the estimate of step 3 for the OMs beyond ``max_distance_m``.
#: The estimate is the light of all photons spread isotropically from the
#: nearest element without the scattering loss, times this factor for the
#: light that a cone sends to some directions more than to others and for
#: the scattered light that comes from farther away. It is a heuristic and
#: no bound: the light of a cone falls as :math:`1/d` along the track and
#: is focused on the cone. Measured on the OMs within ``max_distance_m`` of
#: a 10 and a 100 GeV Geant4 electron and a track of 100 m: no OM got more
#: light (orders 0 and 1) than its estimate, the largest ratio was 0.05
#: (``python scripts/prompt_screen.py``, "Estimate"; ``docs/prompt.md``).
ESTIMATE_FACTOR = 10

#: Cosines, equally spaced on [-1, 1], at which the largest acceptance of
#: step 3 is sampled. On the Baikal-GVD acceptance the largest value of 257
#: samples equals that of 65537 samples (``python scripts/prompt_screen.py``,
#: "Estimate").
ACCEPTANCE_SAMPLES = 257

#: Smallest distance in the estimate of step 3, m (an OM on an element).
TINY_DISTANCE_M = 1e-9

#: A source longer than ``radial_range_m[1]`` of the kernel, or lasting
#: longer than this fraction of the time window, gets the clock origin of its
#: nearest element at every OM (step 2). With the origin of the earliest
#: element, an OM near the far end of a source that lasts more than half the
#: window would see its prompt light only in the second half of the window,
#: and the light of order :math:`\ge 2` that follows it would leave the
#: window; the nearest element puts the prompt light at the start. The value
#: is the half of the window kept for that light; it is no measurement.
LOCAL_ORIGIN_WINDOW_FRACTION = 0.5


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
    #: Gauss-Legendre nodes of one panel along a segment, :math:`a` being the
    #: flight along the segment
    #: (:func:`lighthit._receiver_segment_numba.segment_pencils`). This and
    #: the seven settings below, each halved and doubled on a track of 1 m
    #: placed 10 m from the centre of Baikal-GVD cluster 0, change the order 1
    #: of the OM above the threshold by at most 3e-4; run times are given as
    #: multiples of the 20 s of the defaults (``python scripts/prompt_settings.py``,
    #: "Segment"; ``docs/prompt.md``, "Settings"). Halved: -2.9e-4 at 0.7
    #: times the time; doubled: -1.3e-4 at 2.0 times.
    a_gauss: int = 3
    #: Largest change of the front time over one panel along a segment, ns.
    #: No change of the charge on that track; halved at 1.6 times the time.
    front_width_ns: float = 2.5
    #: Panels along a segment shrink by this ratio towards the cone root.
    #: Halved: -1.7e-4, doubled: -1.1e-4, at the same time.
    grade_ratio: float = 0.3
    #: Smallest panel near the cone root, relative to its scale. No change
    #: of the charge on that track, at the same time.
    grade_min: float = 1e-4
    #: Longest panel along a segment, relative to the OM distance. No change
    #: of the charge on that track, at the same time.
    panel_max_relative: float = 0.5
    #: Width of a panel of the azimuth :math:`\varphi` of the cone in its
    #: ``sinh`` variable.
    #: Halved: -6.5e-5 at 1.3 times the time; doubled: -8.7e-5 at 0.9 times.
    phi_w_panel: float = 1.0
    #: Gauss-Legendre nodes of one panel of the azimuth. Halved: -4.2e-5 at
    #: 0.85 times the time; doubled: -1.1e-4 at 1.35 times.
    phi_gauss: int = 4
    #: Equal azimuth nodes when the ring stays more than 0.5 rad from the OM.
    #: No change of the charge on that track; halved at 0.7 times the time,
    #: doubled at 1.7 times.
    phi_uniform: int = 16
    #: Largest number of panel edges along one segment; more raises. A guard
    #: against a runaway grading and no accuracy setting: the track of 1 m
    #: above needs 8 (``python scripts/prompt_settings.py``, "Segment").
    max_a_breaks: int = 20_000
    #: OMs closer than this to an element are refused, m: the point model of
    #: the pencils has no meaning inside the glass. The value is a chosen
    #: margin; it is not derived from the glass radius of a bundle (open).
    min_distance_m: float = 0.1
    #: ``"auto"``, ``"segment"`` or ``"grouped"`` (step 2).
    element_method: str = "auto"
    #: ``"auto"`` takes the segment algorithm up to this many elements and the
    #: grouped one above. Against the adaptive reference on Geant4 electrons
    #: of 10 MeV to 1 GeV (15 to 1031 steps, the 20 nearest OMs) the segment
    #: algorithm is within 0.21 % in the summed order 1 and 1.1 % per OM. For
    #: the grouped one with the defaults below, grouped/reference - 1 is
    #: 0.6 % in the sum on average, up to 2.2 % in the sum and up to 34 % on
    #: single OMs (``python scripts/prompt_algorithms.py``, docs/prompt.md
    #: "Algorithm"). The value 256 is chosen by hand; the criterion that
    #: picks it is not recorded (open). On the
    #: first 64, 128 and 256 steps of a 10 GeV electron the segment algorithm
    #: took 766, 1508 and 2890 s, the grouped one 0.18-0.24 s (``python
    #: scripts/prompt_settings.py``).
    segment_max_elements: int = 256
    #: Cell of the pencils, m (:mod:`lighthit._prompt_numba`); an element is
    #: cut into pieces of at most ``cell_m/2``. On a 10 GeV electron (frozen
    #: cone, Baikal-GVD) halving it changes the order 1 of the OMs above the
    #: threshold by -0.4 % (one OM by 1.5 %) at 1.3 times the time, doubling
    #: by +0.9 % (one OM 3.4 %). This and ``pixel_face``, ``ring_nodes``:
    #: ``python scripts/prompt_settings.py``, "Pencils"; ``docs/prompt.md``,
    #: "Settings".
    cell_m: float = 0.5
    #: Pixels along one face of the direction cube sphere, :math:`6F^2` pixels.
    #: Halving it changes the order 1 above by +5.8 % (one OM 20 %), doubling
    #: by -1.7 % (one OM 4 %) at 1.6 times the time.
    pixel_face: int = 32
    #: Azimuths of the Cherenkov ring of one piece. Halved or doubled, it
    #: changes the order 1 above by -0.7 % (one OM 4.5 % and 3.0 %); the time
    #: changes by at most 5 %.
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
    #: :math:`m` of the selection of step 5b; step 5d widens it when
    #: :math:`\xi m < 1`. With the measured :math:`\xi \ge 0.73` (all rows of
    #: ``docs/prompt.md``, "Screen") the value 3 keeps :math:`\xi m \ge 2.2`,
    #: so no widening was needed; the OMs it sends to the fine pass in vain are
    #: those within a factor 3 below the threshold.
    screen_margin: float = 3.0
    #: Cell of the screen pencils, m. This and the three settings below are
    #: the coarsest values whose :math:`\xi` stays within 0.01 of that of the
    #: doubled resolution on a 10 and a 100 GeV electron; each halved
    #: resolution lowers :math:`\xi` by 0.03-0.07 on one of them
    #: (``python scripts/prompt_screen.py``, "Screen settings";
    #: ``docs/prompt.md``, "Screen").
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
    #: 5). The elements above threshold at every node form one frozen-cone
    #: unit for all bands, so the grouping differs from that of the bands
    #: taken one by one; the difference to the segment algorithm is in
    #: ``docs/accuracy.md``.
    fuse_bands: bool = False
    #: ``pixel_face`` of the fused unit. On a 10 GeV electron (spectral cone)
    #: halving it changes the order 1 of the OMs above the threshold by
    #: +1.2 % (one OM 2.9 %), doubling by +0.2 % (one OM 0.9 %) at 1.6 times
    #: the time (``python scripts/prompt_settings.py``, "Fused";
    #: ``docs/prompt.md``, "Settings").
    fused_pixel_face: int = 64
    #: ``ring_nodes`` of the fused unit. Halving it changes the order 1 above
    #: by less than 0.01 % (one OM 1.4 %), doubling by +0.2 % (one OM 0.7 %)
    #: at 1.2 times the time.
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
    Isotropic scattering (:math:`g = 0`, :math:`p = 1/4\pi`), :math:`A = 1`,
    :math:`\theta = \pi/2`, :math:`r = 2` m, at :math:`y = 1`
    (:math:`\chi = \pi/2`): :math:`S = r\cos\theta + r\sin\theta\, y = 2` m
    and :math:`dN_1/dy = \mu_s e^{-2\mu_t}/(8\pi)`, since
    :math:`1/(r\sin\theta) = 1/2` and :math:`2/(1 + y^2) = 1`:

    >>> from lighthit.medium import Medium
    >>> medium = Medium(absorption_per_m=0.05, scattering_per_m=0.05, g=0.0, group_index=1.36,
    ...                 wavelength_nm=450.0, provenance="isotropic example")
    >>> value = order1_integrand(np.array([1.0]), r_m=2.0, theta=np.pi / 2, medium=medium)
    >>> bool(np.isclose(value[0], 0.05 * np.exp(-2 * 0.1) / (8 * np.pi)))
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
        :math:`c_0/L_e` and :math:`c_2/L_e`, photons nm per m.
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

        :math:`c_0/L_e = 2\pi\alpha\cdot 10^9`, :math:`c_2/L_e = -c_0/(L_e\beta^2)`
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
        Its elements that emit: above the Cherenkov threshold at some node
        (spectral cone) or at every node (frozen cone).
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


@dataclass(frozen=True)
class ThresholdCut:
    """Elements of a source that can emit, and what the cut dropped.

    Attributes
    ----------
    elements : lighthit.sources.SpectralLightElements
        The elements with :math:`\\beta n > 1`.
    threshold_phase_index : float
        :math:`n` of the test: the largest node index for a spectral cone,
        the smallest for a cone frozen at the reference index.
    coefficient_fraction_dropped : float
        Share of :math:`\\sum c_0` dropped by the cut.
    """
    elements: SpectralLightElements
    threshold_phase_index: float
    coefficient_fraction_dropped: float


@dataclass(frozen=True)
class ClockOrigins:
    """Clock origin of every OM and how it was chosen.

    Attributes
    ----------
    origins_ns : (N,) array
        Origin of every OM, ns.
    description : str
        The rule, for the metadata.
    """
    origins_ns: np.ndarray
    description: str


def elements_above_threshold(elements: SpectralLightElements, *, phase_index: np.ndarray,
                             spectral_cone: bool) -> ThresholdCut:
    r"""The elements with :math:`\beta n > 1` at the node that decides (step 2).

    .. math::
        n = \max_b n_b \ \text{(spectral cone)}, \qquad
        n = \min_b n_b \ \text{(frozen cone)}, \qquad \beta n > 1 .

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
    phase_index : (B,) array
        :math:`n_b` of the nodes (``tables["phase_index"]``).
    spectral_cone : bool
        The cone follows the index of every node.

    Returns
    -------
    ThresholdCut

    Raises
    ------
    ValueError
        No element is above threshold.

    Example
    -------
    Both elements of a track with :math:`\beta = 1` pass :math:`\beta n > 1`
    for :math:`n = 1.33`, the smallest index of the nodes, so nothing is
    dropped; the track below :math:`\beta = 1/1.33 = 0.752` raises:

    >>> import lighthit as lh
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=1.0)
    >>> elements = track.to_elements(step_m=1.0)
    >>> cut = elements_above_threshold(elements, phase_index=np.array([1.33, 1.35]), spectral_cone=False)
    >>> len(cut.elements), cut.coefficient_fraction_dropped
    (2, 0.0)
    >>> slow = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=0.7)
    >>> elements_above_threshold(slow.to_elements(step_m=1.0), phase_index=np.array([1.33, 1.35]),
    ...                          spectral_cone=False)
    Traceback (most recent call last):
    ...
    ValueError: source is below Cherenkov threshold over the wavelength range
    """
    original_coefficient = float(elements.coefficient0.sum())
    threshold_phase = float(np.max(phase_index) if spectral_cone else np.min(phase_index))
    above = elements.beta * threshold_phase > 1
    if not np.any(above):
        raise ValueError("source is below Cherenkov threshold over the wavelength range")
    if not np.all(above):
        elements = elements.subset(above)
    dropped = 1 - float(elements.coefficient0.sum()) / original_coefficient
    return ThresholdCut(elements=elements, threshold_phase_index=threshold_phase,
                        coefficient_fraction_dropped=dropped)


def choose_algorithm(elements: SpectralLightElements, config: PromptConfig) -> str:
    """``"segment"`` or ``"grouped"`` for a set of elements (step 2).

    ``config.element_method`` if it is not ``"auto"``; otherwise ``"segment"``
    up to ``config.segment_max_elements`` elements and ``"grouped"`` above.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
    config : PromptConfig

    Returns
    -------
    str

    Example
    -------
    >>> import lighthit as lh
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=1.0)
    >>> elements = track.to_elements(step_m=0.5)
    >>> choose_algorithm(elements, PromptConfig()), choose_algorithm(elements, PromptConfig(segment_max_elements=3))
    ('segment', 'grouped')
    """
    if config.element_method != "auto":
        return config.element_method
    return "segment" if len(elements) <= config.segment_max_elements else "grouped"


def clock_origins(kernel: TransportKernel, source: object, elements: SpectralLightElements, *,
                  positions_m: np.ndarray, fastest_group_index: float,
                  time_origin_ns: np.ndarray | None = None) -> ClockOrigins:
    r"""The clock origin of every OM: the earliest arrival at the fastest group speed (step 2).

    The origin of the OM at :math:`\mathbf R` is the earliest time at which
    light of the speed :math:`c/n_g` (:math:`n_g` the smallest group index of
    the nodes) can arrive from the source. In the order of the tests:

    1. ``time_origin_ns`` of the caller, if given;
    2. a track: :meth:`lighthit.sources.CherenkovTrack.earliest_arrival_ns`;
    3. elements of a source longer than the radial range of the kernel or
       lasting longer than :data:`LOCAL_ORIGIN_WINDOW_FRACTION` of the time
       window: from the nearest element
       (:func:`lighthit.basis_response.earliest_element_arrival`);
    4. other elements: from the start of the earliest element,
       :math:`t_0 + |\mathbf R - \mathbf x_0|\, n_g / c`.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    source : object
        The source as given.
    elements : lighthit.sources.SpectralLightElements
        The elements above threshold.
    positions_m : (N, 3) array
        OM centres, m.
    fastest_group_index : float
        Smallest group index of the nodes.
    time_origin_ns : (N,) array, optional
        Origins given by the caller, ns.

    Returns
    -------
    ClockOrigins

    Raises
    ------
    ValueError
        ``time_origin_ns`` is not finite with one value per OM.

    Example
    -------
    An OM at 3 m from the start of a track at rest in time, group index 1.36:

    >>> import lighthit as lh
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> origins = clock_origins(kernel, track, track.to_elements(step_m=1.0),
    ...                         positions_m=np.array([[3.0, 0.0, 0.0]]), fastest_group_index=1.36,
    ...                         time_origin_ns=np.array([5.0]))
    >>> origins.origins_ns, origins.description
    (array([5.]), 'caller-supplied per-OM origin')
    """
    if time_origin_ns is not None:
        given_ns = np.asarray(time_origin_ns, float)
        if given_ns.shape != (len(positions_m),) or not np.isfinite(given_ns).all():
            raise ValueError("time_origin_ns must be finite with one value per OM")
        return ClockOrigins(given_ns, "caller-supplied per-OM origin")
    if isinstance(source, CherenkovTrack):
        return ClockOrigins(np.asarray(source.earliest_arrival_ns(positions_m, fastest_group_index), float),
                            "earliest straight-track emission and group flight")
    extent_m = float(np.linalg.norm(np.ptp(elements.midpoints_m, axis=0)))
    span_ns = float(np.max(elements.end_ns) - np.min(elements.start_ns))
    window_ns = float(np.ptp(np.asarray(kernel.config.relative_time_edges_ns, float)))
    if (extent_m > float(kernel.config.radial_range_m[1])
            or span_ns > LOCAL_ORIGIN_WINDOW_FRACTION * window_ns):
        from .basis_response import earliest_element_arrival
        origins_ns = earliest_element_arrival(
            receivers=np.ascontiguousarray(positions_m), starts=np.ascontiguousarray(elements.start_m),
            directions=np.ascontiguousarray(elements.direction),
            lengths=np.ascontiguousarray(elements.length_m),
            start_ns=np.ascontiguousarray(elements.start_ns), group_index=fastest_group_index)
        return ClockOrigins(np.asarray(origins_ns, float), "earliest local segment and fastest group flight")
    first = int(np.argmin(elements.start_ns))
    fastest_speed_m_per_ns = C_VACUUM_M_PER_NS / fastest_group_index
    origins_ns = (float(elements.start_ns[first])
                  + np.linalg.norm(positions_m - elements.start_m[first], axis=1) / fastest_speed_m_per_ns)
    return ClockOrigins(np.asarray(origins_ns, float), "earliest element start and fastest group flight")


def prepare_source(kernel: TransportKernel, source: object, config: PromptConfig, *, tables: dict,
                   positions_m: np.ndarray, time_origin_ns: np.ndarray | None = None) -> PromptSource:
    r"""Elements above threshold, segments, algorithm and clock origins (step 2).

    A spectral cone keeps the elements with :math:`\beta n_b > 1` at some
    node (the largest phase index); a cone frozen at the reference index
    keeps those with :math:`\beta n_b > 1` at every node (the smallest
    phase index). The clock origin of an OM is the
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
    elements = kernel.source_elements(source)
    spectral_cone = elements.cone_model == "spectral"
    original_elements = len(elements)
    cut = elements_above_threshold(elements, phase_index=tables["phase_index"], spectral_cone=spectral_cone)
    origins = clock_origins(kernel, source, cut.elements, positions_m=positions_m,
                            fastest_group_index=float(np.min(tables["group_index"])),
                            time_origin_ns=time_origin_ns)
    if isinstance(source, CherenkovTrack):
        segments, algorithm = Segments.of_track(source), "segment"
    else:
        segments, algorithm = Segments.of_elements(cut.elements), choose_algorithm(cut.elements, config)
    return PromptSource(source=source, elements=cut.elements, segments=segments, algorithm=algorithm,
                        spectral_cone=spectral_cone, origins_ns=origins.origins_ns,
                        time_origin=origins.description, original_elements=original_elements,
                        coefficient_fraction_dropped=cut.coefficient_fraction_dropped)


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
    estimate_pe : (N,) array
        :math:`q_{est}` of the module docstring, pe.
    computed : (N,) bool array
        Within ``max_distance_m``, or beyond it with the estimate at or above
        the threshold and within the reach of order 1.
    extended : (N,) bool array
        The latter.
    max_distance_m : float
        The distance limit, m.
    """
    distance_m: np.ndarray
    estimate_pe: np.ndarray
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
    About 250 photons per cm of a track of :math:`\beta = 1` over the 350-610 nm of the kernel:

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
    r"""The OMs within ``max_distance_m`` of the source, and those beyond it whose estimate reaches the threshold (step 3).

    .. math::
        q_{est} = 10\, N_{em}\, A_{OM}\, \max_x |A(x)|\, \max_b\eta_b\,
        \frac{e^{-\min_b\mu_{a,b}\, d}}{4\pi d^2} .

    With the default ``max_distance_m`` (the radial range of the kernel,
    which orders 0 and 1 do not read) an OM beyond it whose estimate
    reaches the threshold is computed up to :func:`order1_reach_m`.

    Notes
    -----
    :math:`q_{est}` is a heuristic (:data:`ESTIMATE_FACTOR`): the isotropic
    light of a point bounds neither a cone nor a long track.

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
        An OM beyond the reach has an estimate at or above the threshold, or
        a computed OM is closer than ``min_distance_m`` to an element.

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

    # the estimate q_est
    emitted = emitted_photons(prepared.elements, tables=tables, spectral_cone=prepared.spectral_cone)
    peak_acceptance = float(np.max(np.abs(np.asarray(
        kernel.detector.angular_acceptance(np.linspace(-1, 1, ACCEPTANCE_SAMPLES)), float))))
    far_m = np.maximum(distance_m, TINY_DISTANCE_M)
    estimate_pe = (ESTIMATE_FACTOR * max(emitted, 0.0) * oms.areas_m2 * peak_acceptance
                   * float(np.max(tables["efficiency"]))
                   * np.exp(-float(np.min(tables["mua"])) * far_m) / (4 * np.pi * far_m ** 2))

    # beyond the limit: computed up to the reach of order 1, or refused
    unsafe = (~computed) & (estimate_pe >= oms.threshold_pe)
    extended = np.zeros(len(distance_m), bool)
    if np.any(unsafe) and config.max_distance_m is None:
        reach_m = order1_reach_m(kernel, prepared.algorithm, max_distance_m)
        extended = unsafe & (distance_m <= reach_m)
        computed = computed | extended
        unsafe = unsafe & ~extended
    if np.any(unsafe):
        raise ValueError(f"{int(unsafe.sum())} OMs beyond max_distance_m={max_distance_m:g} have a "
                         "light estimate above threshold; increase max_distance_m")
    too_close = computed & (distance_m < config.min_distance_m)
    if np.any(too_close):
        raise ValueError(f"{int(too_close.sum())} OMs are closer than min_distance_m="
                         f"{config.min_distance_m:g} m to the source")
    return OMSelection(distance_m=distance_m, estimate_pe=estimate_pe, computed=computed, extended=extended,
                       max_distance_m=max_distance_m)

# ---------------------------------------------------------------------------
# 5. Order 1
# ---------------------------------------------------------------------------

def order1(*, algorithm: str, kernel: TransportKernel, elements: SpectralLightElements, segments: Segments,
           positions_m: np.ndarray, looks: np.ndarray, areas_m2: np.ndarray, origins_ns: np.ndarray,
           work: np.ndarray, tables: dict, polynomial: np.ndarray, edges_ns: np.ndarray, config: PromptConfig,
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
    positions_m : (N, 3) array
        OM centres, m.
    looks : (N, 3) array
        Unit looks of the OMs.
    areas_m2 : (N,) array
        Collection areas, m\\ :sup:`2`.
    origins_ns : (N,) array
        Clock origins, ns.
    work : (W,) int array
        OMs to compute.
    tables : dict
        :func:`spectral_tables`, or some of its nodes.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    edges_ns : (E,) array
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

    Notes
    -----
    ``tests/test_prompt.py`` compares both algorithms with the ring of a
    point element of :mod:`lighthit.prompt_reference`.

    Example
    -------
    A track of 10 m, 3 m from the OM, with both algorithms; on the coarse
    tables of the example they differ by 3 %:

    >>> import lighthit as lh
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0]])
    >>> tables = spectral_tables(kernel)
    >>> oms = PromptOMs.of(kernel)
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> prepared = prepare_source(kernel, track, PromptConfig(), tables=tables, positions_m=oms.positions_m)
    >>> charge = {}
    >>> for algorithm in ("segment", "grouped"):
    ...     result = order1(algorithm=algorithm, kernel=kernel, elements=prepared.elements,
    ...                     segments=Segments.of_elements(prepared.elements), positions_m=oms.positions_m,
    ...                     looks=oms.looks, areas_m2=oms.areas_m2, origins_ns=prepared.origins_ns,
    ...                     work=np.array([0]), tables=tables,
    ...                     polynomial=acceptance_polynomial(kernel.acceptance()["alpha"]), edges_ns=oms.edges_ns,
    ...                     config=PromptConfig(screen=False), order0_charge=np.zeros(1))
    ...     charge[algorithm] = float(result.charge[0])
    >>> round(charge["segment"], 3), round(charge["grouped"], 3)
    (8.0, 7.769)
    """
    if algorithm == "segment":
        from .receiver_segment import segment_order1
        if coarse_only:
            raise ValueError("coarse_only (the screen) exists only for the grouped algorithm")
        return segment_order1(kernel=kernel, segments=segments, positions=positions_m, looks=looks,
                              areas=areas_m2, origins=origins_ns, work=work, tables=tables, polynomial=polynomial,
                              edges=edges_ns, config=config, compute_bins=compute_bins)
    if algorithm != "grouped":
        raise ValueError(f'algorithm must be "grouped" or "segment", got {algorithm!r}')
    from .receiver_prompt import grouped_order1
    return grouped_order1(kernel=kernel, elements=elements, segments=segments, positions=positions_m,
                          looks=looks, areas=areas_m2, origins=origins_ns, work=work, tables=tables,
                          polynomial=polynomial, edges=edges_ns, config=config, order0_charge=order0_charge,
                          coarse_only=coarse_only, selection_extra_charge=selection_extra_charge,
                          reuse_geometry=reuse_geometry)

# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

@dataclass
class OrdersOneAndZero:
    """Steps 1-5 of one call of :func:`transport_prompt`.

    Attributes
    ----------
    began : float
        ``perf_counter()`` at the start of the call, s.
    timings : dict
        Seconds of every step done so far.
    compiled_before : dict of bool
        :func:`jit_state` at the start of the call.
    tables : dict
        :func:`spectral_tables`.
    acceptance : dict
        ``kernel.acceptance()``.
    alpha : (L + 1,) array
        :math:`\\alpha_\\ell` of the acceptance.
    polynomial : (K,) array
        :func:`acceptance_polynomial`.
    oms : PromptOMs
    prepared : PromptSource
    selection : OMSelection
    charge : (N, 2) array
        :math:`q_0` and :math:`q_1`, pe (steps 4 and 5).
    order1_result : lighthit.receiver_segment.Order1Result
    order1_started : float
        ``perf_counter()`` at the start of step 5, s.
    """
    began: float
    timings: dict
    compiled_before: dict
    tables: dict
    acceptance: dict
    alpha: np.ndarray
    polynomial: np.ndarray
    oms: PromptOMs
    prepared: PromptSource
    selection: OMSelection
    charge: np.ndarray
    order1_result: Order1Result
    order1_started: float


@contextmanager
def timed(timings: dict, name: str) -> Iterator[None]:
    """Store the seconds of the block in ``timings[name]``.

    Example
    -------
    >>> timings = {}
    >>> with timed(timings, "step_seconds"):
    ...     pass
    >>> timings["step_seconds"] >= 0.0
    True
    """
    started = perf_counter()
    yield
    timings[name] = perf_counter() - started


def require_numba() -> None:
    """Raise ImportError unless the optional Numba accelerator is installed.

    Example
    -------
    >>> require_numba()
    """
    if find_spec("numba") is None:
        raise ImportError("transport_prompt requires the optional Numba accelerator; "
                          "install lighthit[accelerate]")


def reset_band_budget(kernel: TransportKernel) -> None:
    r"""Set the last full-spectrum charge :math:`Q` of every OM stored on the kernel to 0.

    The time budget of a band of the grouped algorithm depends on :math:`Q`
    (module docstring, last paragraph); after the reset the bins of a call do
    not depend on earlier calls.
    """
    kernel._first_entry_common_charge = np.zeros(len(kernel.detector))


def orders_zero_and_one(kernel: TransportKernel, source: object, config: PromptConfig, *,
                        selection_extra_charge: np.ndarray | None,
                        time_origin_ns: np.ndarray | None) -> OrdersOneAndZero:
    """Steps 1-5 of the module docstring: optics, source, OMs, order 0 and order 1."""
    from .prompt_order0 import order0_charge
    from .prompt_units import add_timings, frozen_order1, spectral_order1
    reset_band_budget(kernel)
    began = perf_counter()
    timings = {}
    compiled_before = jit_state()

    # 1. optics
    with timed(timings, "tables_seconds"):
        tables = spectral_tables(kernel)
        acceptance = kernel.acceptance()
        alpha = np.ascontiguousarray(acceptance["alpha"], float)
        polynomial = acceptance_polynomial(alpha)
        oms = PromptOMs.of(kernel, selection_extra_charge)

    # 2. source
    with timed(timings, "source_seconds"):
        prepared = prepare_source(kernel, source, config, tables=tables, positions_m=oms.positions_m,
                                  time_origin_ns=time_origin_ns)

    # 3. OMs
    with timed(timings, "selection_seconds"):
        selection = select_oms(kernel, prepared, config, tables=tables, oms=oms)
        work = selection.work

    # 4. order 0
    charge = np.zeros((len(oms.positions_m), 2))
    with timed(timings, "order0_charge_seconds"):
        charge[:, 0] = order0_charge(kernel, prepared, config, tables=tables, oms=oms, work=work, alpha=alpha)

    # 5. order 1
    order1_started = perf_counter()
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
    return OrdersOneAndZero(began=began, timings=timings, compiled_before=compiled_before, tables=tables,
                            acceptance=acceptance, alpha=alpha, polynomial=polynomial, oms=oms,
                            prepared=prepared, selection=selection, charge=charge,
                            order1_result=order1_result, order1_started=order1_started)


def near_threshold(charge: np.ndarray, oms: PromptOMs, config: PromptConfig) -> bool:
    r"""Whether an OM lies within :math:`\epsilon` of the threshold (step 6).

    .. math::
        \exists\ \text{OM}: \quad |q_0 + q_1 + q_e - T| \le \epsilon,
        \qquad \epsilon > 0,\ T > 0 .

    Parameters
    ----------
    charge : (N, 2) array
        :math:`q_0` and :math:`q_1`, pe.
    oms : PromptOMs
        :math:`T` and :math:`q_e`.
    config : PromptConfig
        :math:`\epsilon` = ``batch_charge_tolerance_pe``.

    Returns
    -------
    bool

    Example
    -------
    The OM with :math:`q_0 + q_1 = 4.9` pe is within 0.2 pe of :math:`T = 5` pe:

    >>> from lighthit.direct_ring import example_kernel
    >>> oms = replace(PromptOMs.of(example_kernel([[3.0, 0.0, 0.0]])), threshold_pe=5.0)
    >>> near_threshold(np.array([[4.0, 0.9]]), oms, PromptConfig(batch_charge_tolerance_pe=0.2))
    True
    >>> near_threshold(np.array([[4.0, 0.9]]), oms, PromptConfig())
    False
    """
    if not (config.batch_charge_tolerance_pe > 0 and oms.threshold_pe > 0):
        return False
    distance_pe = np.abs(charge.sum(axis=1) + oms.extra_pe - oms.threshold_pe)
    return bool(np.any(distance_pe <= config.batch_charge_tolerance_pe))


def active_oms(selection: OMSelection, charge: np.ndarray, oms: PromptOMs) -> np.ndarray:
    r"""The computed OMs with :math:`q_0 + q_1 + q_e \ge T`; every computed OM for :math:`T = 0` (step 7).

    Parameters
    ----------
    selection : OMSelection
    charge : (N, 2) array
        :math:`q_0` and :math:`q_1`, pe.
    oms : PromptOMs
        :math:`T` and :math:`q_e`.

    Returns
    -------
    (N,) bool array

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> oms = replace(PromptOMs.of(example_kernel([[3.0, 0.0, 0.0], [0.0, 9.0, 0.0]])), threshold_pe=5.0)
    >>> selection = OMSelection(distance_m=np.zeros(2), estimate_pe=np.zeros(2),
    ...                         computed=np.array([True, True]), extended=np.zeros(2, bool),
    ...                         max_distance_m=1.0)
    >>> active_oms(selection, np.array([[4.0, 1.0], [1.0, 1.0]]), oms)
    array([ True, False])
    """
    if oms.threshold_pe == 0:
        return selection.computed.copy()
    return selection.computed & (charge.sum(axis=1) + oms.extra_pe >= oms.threshold_pe)


def prompt_response(kernel: TransportKernel, stage: OrdersOneAndZero, config: PromptConfig, *,
                    compute_bins_for_all: bool, extra_charge_given: bool) -> PromptTransportResponse:
    """Steps 7 and 8 of the module docstring: the active OMs, the bins and the response."""
    from .prompt_order0 import order0_bins
    from .prompt_response import PromptTransportResponse, response_metadata
    from .receiver_segment import FULL_LEVEL
    oms, selection, charge = stage.oms, stage.selection, stage.charge
    order1_result, timings = stage.order1_result, stage.timings
    timings["order1_seconds"] = perf_counter() - stage.order1_started

    # 7. active OMs and the bins
    active = active_oms(selection, charge, oms)
    if extra_charge_given and np.any(active & (order1_result.level < FULL_LEVEL)):
        raise ValueError("prompt screen omitted an OM selected by the combined charge")
    binned = selection.work if compute_bins_for_all else np.flatnonzero(active)
    bins = np.zeros((len(oms.positions_m), len(oms.edges_ns) - 1, 2))
    with timed(timings, "order0_bins_seconds"):
        bins[:, :, 0] = order0_bins(kernel, stage.prepared, config, tables=stage.tables, oms=oms,
                                    indices=binned, alpha=stage.alpha)
    bins[binned, :, 1] = order1_result.bins_pe[binned]
    timings["elapsed_seconds"] = perf_counter() - stage.began

    # 8. response
    metadata = response_metadata(kernel, stage.prepared, config, tables=stage.tables,
                                 acceptance=stage.acceptance, oms=oms, selection=selection,
                                 charge=charge, bins=bins, active=active, order1_result=order1_result,
                                 compute_bins_for_all=compute_bins_for_all,
                                 extra_charge_given=extra_charge_given,
                                 compiled_before=stage.compiled_before, timings=timings)
    return PromptTransportResponse(detector=kernel.detector, relative_time_edges_ns=oms.edges_ns.copy(),
                                   time_origin_ns=stage.prepared.origins_ns, charge_orders_pe=charge,
                                   bins_orders_pe=bins, active=active, computed=selection.computed.copy(),
                                   method="prompt", metadata=metadata)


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

    Notes
    -----
    ``tests/test_prompt.py`` and ``tests/test_receiver_prompt.py`` run
    sources through it; ``notebooks/prompt.ipynb`` goes through the steps.

    Example
    -------
    A track of 10 m, 3 m from one OM and 400 m from the other:

    >>> import lighthit as lh
    >>> from lighthit.examples.glass_tables import example_glass_kernel
    >>> kernel = example_glass_kernel([[3.0, 0.0, 0.0], [0.0, 400.0, 0.0]])
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0)
    >>> response = transport_prompt(kernel, track)
    >>> response.charge_orders_pe.round(3), response.computed, response.metadata["prompt_algorithm"]
    (array([[58.802,  8.013],
           [ 0.   ,  0.   ]]), array([ True, False]), 'segment')
    """
    require_numba()
    config = config or PromptConfig()
    if compute_bins_for_all and config.screen:
        config = replace(config, screen=False)
    stage = orders_zero_and_one(kernel, source, config, selection_extra_charge=selection_extra_charge,
                                time_origin_ns=time_origin_ns)

    # 6. an OM within the batch tolerance of the threshold: repeat without it
    if near_threshold(stage.charge, stage.oms, config):
        result = transport_prompt(kernel, source, replace(config, batch_charge_tolerance_pe=0.),
                                  compute_bins_for_all=compute_bins_for_all,
                                  selection_extra_charge=selection_extra_charge, time_origin_ns=time_origin_ns)
        result.metadata["order1_batch_screen_fallback"] = "near-threshold OM"
        result.metadata["order1_batch_screen_requested_tolerance_pe"] = config.batch_charge_tolerance_pe
        result.metadata["timings"]["elapsed_seconds"] = perf_counter() - stage.began
        return result
    return prompt_response(kernel, stage, config, compute_bins_for_all=compute_bins_for_all,
                           extra_charge_given=selection_extra_charge is not None)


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
