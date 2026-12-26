r"""Direct light (order 0): the Cherenkov ring of every step on the sphere of every OM.

Why
---
Order 0 is the light that reaches an OM without scattering. It is the
sharpest part of the response, in charge and in time, and it is the order 0
of every route of LightHit (shower, muon, event). The Geant4 electron
showers measured in docs/direct-ring.md have 42,194 charged steps at
100 GeV and 420,169 at 1 TeV; for each step and each OM in reach of its
cone the ring is computed directly, from the cone and the sphere of the OM,
without tables of the light field. Accuracy
and speed against the former first-entry integrator: docs/direct-ring.md.

Notation
--------
=============================  ============================  ============================================================================
symbol                         name in the code              meaning
=============================  ============================  ============================================================================
:math:`\mathbf{x}`             ``point``                     emission point of a piece of a step, m
:math:`\hat d`                 ``direction``                 direction of the step
:math:`\beta`                  ``beta``                      effective velocity of the step, v/c
:math:`c_0, c_2`               ``c0``, ``c2``                light coefficients of the step, nm
:math:`w_0, w_2`               ``w0``, ``w2``                the same for one piece, :math:`c_{0,2}/N_p`
:math:`S(\lambda)`             ``light_per_nm``              photons per nm, :math:`(w_0 + w_2/n^2)/\lambda^2`
:math:`n,\ n_g`                ``n_phase``, ``n_group``      phase and group index of the water
:math:`\theta(\lambda)`        ``theta``                     Cherenkov angle, :math:`\cos\theta = 1/(\beta n)`
:math:`\mu_t`                  ``mu_per_m``                  attenuation, absorption plus scattering, 1/m
:math:`\mathbf{y},\ R`         ``position_m``, ``radius_m``  centre and radius of the OM sphere, m
:math:`r`                      ``r_m``                       distance from :math:`\mathbf{x}` to the centre, m
:math:`\alpha`                 ``alpha_rad``                 angle between :math:`\hat d` and :math:`\mathbf{y} - \mathbf{x}`
:math:`\rho`                   ``rho_rad``                   angular radius of the sphere, :math:`\arcsin(R/r)`
:math:`\Omega`                 ``cap_solid_angle``           solid angle of the sphere, sr
:math:`A,\ a(c)`               ``area_m2``, ``acceptance``   effective area (m^2) and acceptance of the OM
:math:`\varepsilon(\lambda)`   ``efficiency_g``              spectral efficiency of the OM (with :math:`g`)
:math:`g(\mu_t R)`             ``entry_factor``              attenuation from the centre plane to the entry
:math:`t_e`                    ``t_emit_ns``                 emission time of a piece, ns
:math:`\kappa,\ \sigma`        ``kappa``, ``sigma_rad``      vMF spread of the step direction, its transverse angle (rad)
:math:`r'`                     ``vmf.moments``               mean resultant length of vMF(:math:`\kappa`), :math:`\coth\kappa - 1/\kappa`
:math:`p(\alpha)`              ``spread_cone_density``       photon directions per sr of a spread cone
:math:`y`                      ``y``                         :math:`\sigma/\rho`, the spread in cap radii
=============================  ============================  ============================================================================

Method
------
The kernel functions of each step are in :mod:`lighthit._direct_ring_numba`
(steps 1, 8, 9 and the loop), :mod:`lighthit._ring_strings_numba` (step 2),
:mod:`lighthit._ring_light_numba` (steps 3-6),
:mod:`lighthit._spread_cone_numba` (steps 7 and 8 of a spread step) and
:mod:`lighthit._near_ring_numba` (the pairs close to an OM, "Near field" below).

1. **Pieces** (``ring_of_step``). A step of length :math:`L` is cut into
   :math:`N_p = \lceil L/\ell \rceil` pieces (:math:`\ell` = ``piece_m``),
   each a point emitter at its middle, emitting at the middle of its time
   with :math:`w_{0,2} = c_{0,2}/N_p`. A piece much shorter than the window
   :math:`R/\sin\theta` in which its cone crosses the sphere is a point.
2. **Candidate OMs** (``candidate_oms``). The OMs of a string lie near a
   vertical line; the cone band :math:`[\theta_{min}, \theta_{max}]` of the
   step, widened by the angle of an OM sphere about that line, crosses the
   line in height intervals found from a quadratic. Only the OMs inside
   them are tested, as in NTSim's ``SmartRayTracer``.
3. **Central ray and cap** (``central_ray``, ``cap_solid_angle``, ``pair_prefactor``). For the OM at distance
   :math:`r` and angle :math:`\alpha`, the rays that enter the sphere fill the
   cap of angular radius :math:`\rho = \arcsin(R/r)` about the central ray,
   of solid angle :math:`\Omega = 2\pi(1 - \sqrt{1 - R^2/r^2})`. A photon
   crossing the disk :math:`\pi R^2` is detected with the probability
   :math:`A\, a(c)\, \varepsilon(\lambda)/(\pi R^2)`, :math:`a` taken at the
   central ray, :math:`c = \cos(\text{ray}, -\text{orientation})`.
4. **Crossing interval** (``crossing_interval``). The cone of wavelength
   :math:`\lambda` crosses the cap where :math:`|\theta(\lambda) - \alpha| < \rho`.
   :math:`n` decreases with :math:`\lambda`, so :math:`\theta` does too, and
   the interval is
   :math:`[\lambda(\theta = \alpha + \rho),\ \lambda(\theta = \alpha - \rho)]`.
5. **Spectral integral** (``sharp_ring_light``). Photons of one wavelength
   per steradian of a sharp cone are
   :math:`S\,\delta(\cos\psi - \cos\theta)/(2\pi)`. Their mean over the cap
   (flat, area :math:`\pi\rho^2`) is the arc of the cone inside the cap,
   :math:`2\sqrt{\rho^2 - (\theta - \alpha)^2}`, over
   :math:`2\pi\sin\theta \cdot \pi\rho^2`. Times :math:`\Omega`, the detection
   of step 3 and the attenuation:

   .. math::
       Q = \frac{A\, a}{\pi R^2}\, \frac{\Omega}{\pi^2\rho^2}
           \int d\lambda\; S\, \varepsilon\, g(\mu_t R)\, e^{-\mu_t r}\,
           \frac{\sqrt{\rho^2 - (\theta(\lambda) - \alpha)^2}}{\sin\theta(\lambda)} .

   The light is counted at its first entry into the glass:
   :math:`e^{-\mu_t r}` reaches the centre plane, and :math:`g` (:func:`entry_factor`)
   is the mean of :math:`e^{\mu_t s}` over the entry depth :math:`s`. The
   integral is cut at the knots of the medium and efficiency tables; the
   two end pieces use :math:`\lambda = \lambda_a + (\lambda_b - \lambda_a)(1 - \cos\pi s)/2`
   with Gauss-Legendre in :math:`s`, which makes the square-root ends smooth,
   the inner pieces plain Gauss-Legendre. For :math:`\rho \to 0` the chord
   integrates to :math:`\pi\rho^2/(2|d\theta/d\lambda|)`, and :math:`Q` tends
   to the central ray,

   .. math::
       Q \to \frac{dN}{d\Omega}(\alpha)\, \frac{A\, a\, \varepsilon\, g\, e^{-\mu_t r}}{r^2}, \qquad
       \frac{dN}{d\Omega} = \frac{S(\lambda^*)}{2\pi\, |d\cos\theta/d\lambda|},
       \quad \theta(\lambda^*) = \alpha

   (``test_far_step_is_the_central_ray``).
6. **Arrival time** (``add_to_bins``). The light of wavelength
   :math:`\lambda` reaches the centre plane at :math:`t_e + r\, n_g/c`; the
   entry depth :math:`s` has the density :math:`2s/R^2` on :math:`[0, R]`,
   and the light that enters before the start of its bin goes to the bin
   before (a bin is at least :math:`R\, n_g/c` wide, :func:`require_ring`).
7. **Direction spread** (``spread_pair``). A Geant4 step carries the spread
   of the particle direction inside it, a vMF(:math:`\kappa`) about
   :math:`\hat d` (:class:`lighthit.g4_source.StepSpread`), with the
   transverse angle :math:`\sigma = \sqrt{r'/\kappa}`
   (:func:`step_spread_angles`). Its cone has the density
   :math:`p(\alpha) = \frac{\kappa}{4\pi\sinh\kappa} e^{\kappa\cos\alpha\cos\theta}
   I_0(\kappa\sin\alpha\sin\theta)` (``spread_cone_density``).

   * Narrow (:math:`\sigma \le` ``band_sigma_deg``, :math:`y < 4`): near the
     cone :math:`p` is a Gaussian across it; the chord of step 5 becomes
     :math:`\rho\, c\big((\theta - \alpha)/\rho,\ y\big)`,
     :math:`c(x, y) = \int_{-1}^{1}\sqrt{1 - t^2}\, N(t - x; y)\, dt`
     (:func:`band_table`, ``smeared_chord``). For :math:`\kappa \to \infty`
     it is the sharp ring (``test_large_kappa_is_the_sharp_ring``).
   * Wide: :math:`p` averaged over the cap, in ``spread_subbands`` bands of
     the spectrum with the light of each band tabulated against :math:`r`
     (:func:`sub_band_tables`). A slow step, :math:`\beta n_{min} \le 1`,
     radiates in part of the spectrum only and is integrated wavelength by
     wavelength (``spread_pair_per_wavelength``).
8. **Bounds** (``sharp_pair``, ``spread_pair``, ``reach_of_spread_step``).
   A pair is skipped when a bound of its charge is below
   ``pair_tolerance_pe``; the skipped bounds are summed per OM. The bound is
   strict for sharp steps, the narrow spread and the wide spread, where it
   takes the cone of the band nearest to the cap (``sub_band_pair_bound``,
   ``test_the_bound_of_a_pair_is_above_its_charge``). A spread step tests only OMs within the
   distance beyond which no pair can reach the tolerance.
9. **Chunks** (``order0``). The steps are cut into ``chunks`` fixed parts
   summed in order: the result does not depend on the number of threads.

Near field and grazing cones
----------------------------
The cap of step 3 is flat, the acceptance is taken at the central ray and the
attenuation is :math:`e^{-\mu_t r} g(\mu_t R)`: all three need :math:`\rho`
small. A pair closer than ``near_radii`` sphere radii (30, or 6.5 m) is
therefore taken ray by ray (:mod:`lighthit._near_ring_numba`): the arc of the
cone that meets the sphere is integrated with the path, the angle of incidence
and the acceptance of every ray at its first entry.
``scripts/direct_ring_near_field.py`` compares one sharp step with the exact
first entry over the sphere, for OMs scanned across the band in synthetic
water with a curved acceptance. OM by OM (charge-weighted L1) the ring is off
by 41-43 % within 1.25 R, 18 % at 2 R, 5.2 % at 5 R, 2.4 % at 10 R, 1.2 % at
20 R and 0.8 % at 30 R, where the rays end; the rays agree within 0.013 % at
every distance from 1.001 R on. An emission point inside the sphere
(:math:`r \le R`) gives no direct light to that OM. The cone angle
stays below :math:`\pi/2` (:math:`\cos\theta = 1/(\beta n) > 0`); the
interval of step 4 is cut at :math:`\pi/2 - 10^{-9}`.

The ring needs every OM to be a sphere of one radius and uniform time bins
no narrower than :math:`R\, n_{g,max}/c`, so that the light entering early
falls into the bin before (:func:`require_ring`). docs/direct-ring.md is the long form of this
docstring, with the measurements.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from .constants import C_VACUUM_M_PER_NS
from .geometry import identifier
from .prompt import thread_count
from . import vmf
from ._direct_ring_numba import Numerics, RingSums, Steps, Tables, order0
from ._ring_light_numba import (Clock, acceptance_at, cap_solid_angle, central_ray, crossing_interval, pair_prefactor,
                                sharp_ring_light)
from ._ring_strings_numba import candidate_oms
from ._spread_cone_numba import spread_cone_density
from .ring_cells import RingCells, wide_steps_in_cells

if TYPE_CHECKING:
    from .model import DetectorArray
    from .sources import SpectralLightElements
    from .transport import TransportKernel

__all__ = [
    # the ring of a source
    "direct_ring", "RingConfig", "CapBand", "RingLight", "ring_spectrum", "RingSpectrum",
    # the kernel and its inputs (lighthit.streamed calls it directly)
    "order0", "Steps", "Tables", "Clock", "Numerics", "RingSums", "ring_steps", "ring_tables", "ring_numerics",
    "step_spread_angles", "ring_unavailable", "require_ring",
    # formulas used by the figures and the notebook
    "cap_solid_angle", "central_ray", "central_ray_charge", "candidate_oms", "spread_cone_density", "entry_factor",
    "band_table", "sub_band_tables", "acceptance_table",
    "string_lines", "ring_wavelengths", "medium_on_grid", "entry_time_ns", "narrow_bins", "ChordTable",
    "MediumOnGrid", "SubBands",
    "example_kernel", "example_step", "EXAMPLE_WATER", "EXAMPLE_OM",
]

#: A wavelength range holds a whole number of steps when it does within this part of a step.
WHOLE_STEPS_ATOL = 1e-6
#: Time bins are uniform when every width equals the first within this fraction of it.
UNIFORM_BINS_RTOL = 1e-9


# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CapBand:
    r"""Grid of the chord table :func:`band_table` (step 7, narrow spread).

    Each default is checked by refining it on the test set of
    ``scripts/direct_ring_settings.py`` (synthetic water with nine knots,
    400 sharp and spread steps, 75 OMs): the change of the summed charge, and
    the largest change of an OM charge among the OMs that hold at least 1e-3
    of the brightest.

    Attributes
    ----------
    rows : int
        Rows: the spread :math:`y = \sigma/\rho` in cap radii, log-spaced.
        481 rows change no OM by more than 0.008 %.
    cols : int
        Columns: the offset :math:`|x|` of the cone from the cap centre, in
        cap radii, uniform on :math:`[0, 1 + x_o y]`. 4801 columns change no
        OM by more than 0.00004 %.
    sigma_min : float
        :math:`y` of the first row; below it the chord is the sharp
        :math:`\sqrt{1 - x^2}`. 0.0025 changes no OM by more than 0.0034 %.
    sigma_max : float
        :math:`y` of the last row; above it the spread is wide (cap mean of
        the density). 8 changes no OM by more than 0.003 %.
    x_over_sigmas : float
        :math:`x_o`: the row of spread :math:`y` ends :math:`x_o y` beyond the
        cap edge; the Gaussian beyond 6 :math:`\sigma` holds 1e-9 of it. 8
        changes no OM by more than 0.00003 %.
    cells_per_sigma : float
        The semicircle is cut into cells of width ``y / cells_per_sigma``,
    cell_max : float
        but at most ``cell_max``. 32 cells per :math:`\sigma` and cells of at
        most 0.0005 change no OM by more than 0.00002 %.
    """
    rows: int = 121
    cols: int = 1201
    sigma_min: float = 0.01
    sigma_max: float = 4.0
    x_over_sigmas: float = 6.0
    cells_per_sigma: float = 8.0
    cell_max: float = 0.002

    def __post_init__(self):
        if (min(int(self.rows), int(self.cols)) < 2 or not 0 < self.sigma_min < self.sigma_max
                or min(self.x_over_sigmas, self.cells_per_sigma, self.cell_max) <= 0):
            raise ValueError("invalid cap band table")


@dataclass(frozen=True)
class RingConfig:
    r"""Numerical settings of the direct ring.

    Each default is checked by refining it on the test set of
    ``scripts/direct_ring_settings.py`` (synthetic water with nine knots,
    400 sharp and spread steps, 75 OMs). The numbers below are the change of
    the summed charge and the largest change of an OM charge among the OMs
    that hold at least 1e-3 of the brightest.

    Attributes
    ----------
    piece_m : float
        Longest piece of a step, m (step 1): much shorter than the window
        :math:`R/\sin\theta` (0.32 m for a 17-inch sphere at 42 degrees) in
        which the cone of a point crosses the sphere. 5 mm changes the sum by
        0.012 % and an OM by at most 0.16 %.
    end_nodes : int
        Gauss-Legendre nodes of each end piece of the wavelength interval
        (step 5). 24 change an OM by at most 0.002 %.
    inner_nodes : int
        Nodes of each inner piece, between two table knots (step 5). 8 change
        an OM by at most 0.036 %.
    pair_tolerance_pe : float
        Pairs whose charge bound is below it are skipped, pe (step 8); the
        skipped bounds are reported in the metadata. 0 (no pair skipped)
        changes an OM by at most 0.024 %.
    table_step_nm : float
        Step of the wavelength grid of the medium and efficiency tables, nm.
        0.0625 nm changes an OM by at most 0.0002 %.
    acceptance_nodes : int
        Points of the acceptance table on :math:`c \in [-1, 1]` (step 3).
        16001 change an OM by at most 0.00002 %.
    chunks : int
        Fixed parts of the step range (step 9), at least the number of
        threads of a machine. One chunk changes no charge to the printed
        digits; the golden outputs of the routes are made with 16.
    spread_switch : float
        From :math:`y = \sigma/\rho` = ``spread_switch`` on, the cap mean of
        the density is its value at the cap centre (step 7). 10 changes an OM
        by at most 0.15 %.
    spread_sigmas : float
        The cone band of a spread step is widened by this many :math:`\sigma`
        (steps 2, 7). 8 changes an OM by at most 0.007 %.
    spread_nodes : int
        Gauss-Legendre nodes of each piece of the partial band of a slow
        spread step (step 7). 16 change no charge to the printed digits.
    band_sigma_deg : float
        Widest :math:`\sigma` of the narrow case (chord table), degrees. The
        two cases differ by up to 1.1 % on an OM when the switch is moved to
        0.25 or to 1 degree.
    spread_subbands : int
        Bands of the spectrum of the wide case (step 7). 48 bands change the
        sum by 0.009 % and an OM by at most 1.25 %.
    spread_dr_m : float
        Step of the distance grid of the sub-band tables, m. 0.0625 m changes
        an OM by at most 0.01 %.
    spread_r_max_m : float
        End of the distance grid, m; beyond it a spread step gives no light.
        6000 m changes no charge to the printed digits.
    spread_subband_nodes : int
        Gauss-Legendre nodes per piece of a sub-band between knots. 64 change
        an OM by at most 0.00004 %.
    spread_peak_margin : float
        Factor on the largest of seven samples of the spread-cone density
        within two :math:`\sigma` of the cone (step 8). The samples lie at
        most 2.19 % below the peak for :math:`\kappa` 0.5-1e5 and cone angles
        0.05-1.4 rad (``test_sampled_peak_of_the_spread_cone_is_within_the_margin``);
        a margin of 2 changes an OM by at most 0.002 %.
    spread_shared_ratio : float
        One angular factor serves all sub-bands when :math:`\sigma` exceeds this
        many widths of the cone band (step 7). 1000 changes an OM by at most
        0.08 %.
    cap_nodes : tuple of int
        Gauss-Legendre nodes in the squared cap radius (times twice as many
        azimuths) for :math:`y <` ``cap_mid_y``, below ``spread_switch`` and
        above (0: the cap centre alone). (24, 8, 0) changes an OM by at most
        0.0034 %, (6, 2, 8) by at most 0.16 %.
    cap_mid_y : float
        :math:`y` between the first two cap rules. 4 changes an OM by at most
        0.0032 %.
    band : CapBand
        Grid of the chord table.
    near_radii : float
        A pair closer to the OM centre than this many sphere radii is taken
        ray by ray (:mod:`lighthit._near_ring_numba`). The default is the
        distance from which the ring is within 1 % of the exact first entry,
        OM by OM over the cone of one step: 0.78 % at 30 radii, 6.5 m, and
        1.2 % at 20; the sum over the cone is then within 0.07 %
        (``python scripts/direct_ring_near_field.py`` prints the table and
        this distance). 0 takes the ring at every distance.
    near_nodes : int
        Gauss-Legendre nodes over the arc of a cone inside the sphere. 32
        change the light of a near pair by less than 1e-5, 8 by 0.35 %.
    near_polar_nodes : int
        Nodes over the polar angle of a widely spread cone near an OM. 128
        change the light by up to 0.3 % OM by OM, 16 by up to 5 %.
    cells : RingCells or None
        Cells of the widely spread steps (:mod:`lighthit.ring_cells`); None
        takes every step by itself.
    """
    piece_m: float = 0.02
    end_nodes: int = 6
    inner_nodes: int = 2
    pair_tolerance_pe: float = 1e-9
    table_step_nm: float = 0.25
    acceptance_nodes: int = 4001
    chunks: int = 16
    spread_switch: float = 5.0
    spread_sigmas: float = 5.0
    spread_nodes: int = 4
    band_sigma_deg: float = 0.5
    spread_subbands: int = 6
    spread_dr_m: float = 0.25
    spread_r_max_m: float = 3000.0
    spread_subband_nodes: int = 16
    spread_peak_margin: float = 1.2
    spread_shared_ratio: float = 10.0
    cap_nodes: tuple[int, int, int] = (6, 2, 0)
    cap_mid_y: float = 2.0
    band: CapBand = field(default_factory=CapBand)
    near_radii: float = 30.0
    near_nodes: int = 12
    near_polar_nodes: int = 24
    cells: RingCells | None = field(default_factory=RingCells)

    def __post_init__(self):
        if not (self.piece_m > 0 and self.table_step_nm > 0 and self.pair_tolerance_pe >= 0):
            raise ValueError("positive piece_m, table_step_nm and nonnegative pair_tolerance_pe required")
        if min(int(self.end_nodes), int(self.inner_nodes), int(self.chunks),
               int(self.spread_nodes), int(self.near_nodes), int(self.near_polar_nodes)) < 1 or int(self.acceptance_nodes) < 3:
            raise ValueError("node, chunk and acceptance counts must be positive")
        if not self.near_radii >= 0:
            raise ValueError("nonnegative near_radii required")
        if not (self.spread_switch > 0 and self.spread_sigmas > 0 and self.spread_peak_margin >= 1
                and self.spread_shared_ratio > 0 and int(self.spread_subband_nodes) >= 1):
            raise ValueError("positive spread settings and spread_peak_margin >= 1 required")


# ---------------------------------------------------------------------------
# Named results
# ---------------------------------------------------------------------------

class ChordTable(NamedTuple):
    """The chord table of :func:`band_table`."""
    values: np.ndarray     #: :math:`c(x, y)`, (rows, cols)
    y0: float              #: :math:`y` of the first row
    log_step: float        #: step of :math:`\ln y` between rows
    x_over_sigmas: float   #: the row of spread :math:`y` runs over :math:`x \in [0, 1 + x_o y]`, this is :math:`x_o`


class MediumOnGrid(NamedTuple):
    """Medium and OM efficiency on the wavelength grid of :func:`medium_on_grid`."""
    wavelength_nm: np.ndarray    #: :math:`\lambda_i = \lambda_0 + i\,\Delta\lambda`, the last one clipped
    n: np.ndarray                #: phase index, decreasing
    n_group: np.ndarray          #: group index
    mu_per_m: np.ndarray         #: attenuation :math:`\mu_t`, 1/m
    efficiency_g: np.ndarray     #: :math:`\varepsilon(\lambda)\, g(\mu_t R)`
    knots_nm: np.ndarray         #: knots of the medium and efficiency tables inside the range


class SubBands(NamedTuple):
    """Light of the sub-bands of the spectrum (:func:`sub_band_tables`)."""
    n: np.ndarray               #: light-weighted phase index of each band, (K,)
    group_speed: np.ndarray     #: light-weighted group speed, (K,), m/ns
    light0: np.ndarray          #: :math:`L_{0k}(r)`, (K + 1, M), last row the sum over bands
    light2: np.ndarray          #: :math:`L_{2k}(r)`, (K, M)
    dr_m: float                 #: step of the distance grid, m


class StringLines(NamedTuple):
    """The OMs grouped by string (:func:`string_lines`)."""
    x_m: np.ndarray             #: x of the vertical line of each string, (S,)
    y_m: np.ndarray             #: y of the line, (S,)
    offset_m: np.ndarray        #: largest horizontal distance of an OM from its line, (S,)
    start: np.ndarray           #: first entry of each string in ``om_order``, (S,)
    count: np.ndarray           #: OMs of each string, (S,)
    om_order: np.ndarray        #: OM indices string by string, ordered by height
    om_z_m: np.ndarray          #: heights in ``om_order``, m


class SpreadAngles(NamedTuple):
    """Direction spread of the elements (:func:`step_spread_angles`)."""
    sigma_rad: np.ndarray       #: transverse angle :math:`\sigma = \sqrt{r'/\kappa}`, 0 when sharp, rad
    kappa: np.ndarray           #: vMF concentration, 0 when sharp


class RingLight(NamedTuple):
    """Order 0 of a source at every OM (:func:`direct_ring`)."""
    charge_pe: np.ndarray       #: charge of every OM, (J,), pe
    bins_pe: np.ndarray         #: charge in the time bins, (J, bins), pe
    metadata: dict              #: method, counts, skipped bounds, run time


@dataclass(frozen=True)
class RingSpectrum:
    """The sharp ring of one piece at one OM, wavelength by wavelength (:func:`ring_spectrum`).

    Attributes
    ----------
    r_m, alpha_rad, rho_rad : float
        Distance, angle to the step and angular radius of the sphere (step 3).
    omega_sr : float
        Solid angle of the sphere, sr.
    prefactor : float
        :math:`A\\, a\\, \\Omega/(\\pi R^2 \\pi^2\\rho^2)`.
    lambda_a_nm, lambda_b_nm : float
        The crossing interval (step 4), nm.
    wavelength_nm : (W,) array
        Wavelengths over the interval, nm.
    cone_angle_rad : (W,) array
        :math:`\\theta(\\lambda)`.
    charge_per_nm : (W,) array
        :math:`dQ/d\\lambda`, pe/nm (step 5).
    arrival_ns : (W,) array
        :math:`t_e + r/v_g(\\lambda)`, ns (step 6).
    """
    r_m: float
    alpha_rad: float
    rho_rad: float
    omega_sr: float
    prefactor: float
    lambda_a_nm: float
    lambda_b_nm: float
    wavelength_nm: np.ndarray
    cone_angle_rad: np.ndarray
    charge_per_nm: np.ndarray
    arrival_ns: np.ndarray


# ---------------------------------------------------------------------------
# The method
# ---------------------------------------------------------------------------

def direct_ring(kernel: TransportKernel, source: object, time_origin_ns: ArrayLike, relative_edges_ns: ArrayLike,
                *, config: RingConfig | None = None) -> RingLight:
    """Order 0 of a source at every OM of ``kernel``: charge and time bins.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Medium, OMs (spheres of one radius) and the wavelength range.
    source
        Anything ``kernel`` turns into spectral light elements
        (``cone_model="spectral"``).
    time_origin_ns : float or (J,) array
        Time origin of every OM, ns.
    relative_edges_ns : (B + 1,) array
        Uniform bin edges relative to the origin, ns.
    config : RingConfig, optional
        Numerical settings; the defaults if omitted.

    Returns
    -------
    RingLight
        ``charge_pe`` (J,), ``bins_pe`` (J, B) and ``metadata`` (numbers of
        elements, pairs and OM tests, the skipped bounds, the run time).

    Example
    -------
    One step of 1 mm at :math:`\\beta = 1` (:func:`example_step`) and an OM 10 m
    away on its cone:

    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> light = direct_ring(kernel, example_step(), 0.0, kernel.config.relative_time_edges_ns)
    >>> round(float(light.charge_pe[0]), 6), np.flatnonzero(light.bins_pe[0]).tolist()
    (0.008456, [44, 45, 46])
    """
    config = config or RingConfig()
    began = perf_counter()

    # input of steps 1 and 7: the light elements, their spectral cones and direction spread
    elements = kernel.source_elements(source)
    steps = ring_steps(elements)

    # input of steps 2-7: the tables of the kernel (strings; OMs; medium, efficiency;
    # chord table and sub-bands of a spread cone)
    tables = ring_tables(kernel, config)

    # input of step 6: one time origin per OM and uniform bins that hold the early light
    edges = np.asarray(relative_edges_ns, float)
    if not uniform_bins(edges):
        raise ValueError("the direct ring needs uniform time bins")
    reason = narrow_bins(float(edges[1] - edges[0]), kernel, tables.radius_m)
    if reason is not None:
        raise ValueError(f"the direct ring needs time bins no narrower than R n_g/c; these are {reason}")
    origins = np.ascontiguousarray(np.broadcast_to(np.asarray(time_origin_ns, float), (len(tables.position_m),)))
    clock = Clock(origin_ns=origins, first_edge_ns=float(edges[0]), bin_width_ns=float(edges[1] - edges[0]),
                  bins=len(edges) - 1)

    # many widely spread steps shine as a few cells (lighthit.ring_cells)
    if config.cells is not None:
        steps = wide_steps_in_cells(steps, tables, config.cells)

    # steps 1-9 in the kernel: pieces, candidate OMs, cap, crossing interval, spectral
    # integral, arrival time, spread, bounds, fixed chunks
    sums = order0(steps=steps, tables=tables, clock=clock, numerics=ring_numerics(config))
    metadata = dict(method="direct ring: central ray times the cap of the OM sphere",
                    elements=len(elements), elements_and_cells=len(steps.c0), pairs=int(sums.pairs),
                    om_tests=int(sums.om_tests),
                    pair_tolerance_pe=float(config.pair_tolerance_pe),
                    skipped_bound_max_pe=float(sums.skipped_bound_pe.max(initial=0.0)),
                    skipped_bound_sum_pe=float(sums.skipped_bound_pe.sum()),
                    elapsed_seconds=perf_counter() - began)
    return RingLight(sums.charge_pe, sums.bins_pe, metadata)


def ring_steps(elements: SpectralLightElements) -> Steps:
    """The light elements as the kernel takes them (step 1): contiguous arrays and the spread.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        Elements with spectral cones (``cone_model="spectral"``).

    Returns
    -------
    lighthit._direct_ring_numba.Steps
        Start, direction, length, light coefficients, :math:`\\beta`, times
        and the direction spread (:func:`step_spread_angles`) of every element.

    Example
    -------
    >>> steps = ring_steps(example_step(kappa=100.0))
    >>> steps.length_m.tolist(), steps.c0.tolist(), steps.sigma_rad.round(6).tolist()
    ([0.001], [10000.0], [0.099499])
    """
    if elements.cone_model != "spectral":
        raise ValueError("the direct ring requires spectral cones (cone_model='spectral')")
    spread = step_spread_angles(elements)
    as_array = np.ascontiguousarray
    return Steps(start_m=as_array(elements.start_m, float), direction=as_array(elements.direction, float),
                 length_m=as_array(elements.length_m, float), c0=as_array(elements.coefficient0, float),
                 c2=as_array(elements.coefficient2, float), beta=as_array(elements.beta, float),
                 start_ns=as_array(elements.start_ns, float), end_ns=as_array(elements.end_ns, float),
                 sigma_rad=spread.sigma_rad, kappa=spread.kappa)


def step_spread_angles(elements: SpectralLightElements) -> SpreadAngles:
    """Transverse angle :math:`\\sigma` and concentration :math:`\\kappa` of the direction
    spread of every element (step 7).

    The direction of an element with ``direction_kappa`` is vMF(:math:`\\kappa`)
    about its chord; along each transverse axis
    :math:`\\langle(\\hat u\\cdot\\hat e)^2\\rangle = r'/\\kappa`
    (:func:`lighthit.vmf.moments`), so :math:`\\sigma = \\sqrt{r'/\\kappa}`.
    Sharp elements (no ``direction_kappa`` or :math:`\\kappa = \\infty`) get 0 and 0.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        The elements.

    Returns
    -------
    SpreadAngles
        ``sigma_rad`` and ``kappa``, (N,) each.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> angles = step_spread_angles(SimpleNamespace(direction_kappa=np.array([100.0, np.inf])))
    >>> angles.sigma_rad.round(6), angles.kappa
    (array([0.099499, 0.      ]), array([100.,   0.]))
    """
    kappa = getattr(elements, "direction_kappa", None)
    if kappa is None:
        size = len(elements)
        return SpreadAngles(np.zeros(size), np.zeros(size))
    kappa = np.asarray(kappa, float)
    _, transverse = vmf.moments(kappa)
    spread = np.isfinite(kappa)
    return SpreadAngles(np.ascontiguousarray(np.where(spread, np.sqrt(transverse), 0.0), float),
                        np.ascontiguousarray(np.where(spread, kappa, 0.0), float))


# ---------------------------------------------------------------------------
# Which kernels the ring serves
# ---------------------------------------------------------------------------

def common_sphere_radius(detector: DetectorArray) -> float | None:
    """Radius of the OM spheres when every OM is a sphere of one radius, else ``None``.

    Parameters
    ----------
    detector : lighthit.DetectorArray
        The OMs; the radius is ``detector.receiver_surface.radius_m``.

    Returns
    -------
    float or None
        :math:`R`, m.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> detector = SimpleNamespace(receiver_surface=SimpleNamespace(radius_m=0.2), positions_m=np.zeros((3, 3)))
    >>> common_sphere_radius(detector)
    0.2
    """
    radius = np.asarray(getattr(detector.receiver_surface, "radius_m", np.nan), float)
    radius = np.broadcast_to(radius, (len(detector.positions_m),))
    if not np.all(np.isfinite(radius)) or np.ptp(radius) > 0:
        return None
    return float(radius[0])


def uniform_bins(edges_ns: ArrayLike) -> bool:
    """Whether the time bins are uniform: every width equal to the first within
    ``UNIFORM_BINS_RTOL`` of it.

    Parameters
    ----------
    edges_ns : (B + 1,) array
        Bin edges, ns.

    Returns
    -------
    bool
        True when the bins are uniform.

    Example
    -------
    >>> uniform_bins(np.arange(0.0, 10.0, 2.0)), uniform_bins(np.array([0.0, 1.0, 3.0]))
    (True, False)
    """
    edges = np.asarray(edges_ns, float)
    if len(edges) < 2:
        return False
    width = edges[1] - edges[0]
    return bool(np.allclose(np.diff(edges), width, rtol=0, atol=UNIFORM_BINS_RTOL * abs(width)))


def entry_time_ns(kernel: TransportKernel, radius_m: float) -> float:
    r"""Longest time from the entry into an OM sphere to its centre plane, ns.

    Light entering at the depth :math:`s \le R` before the centre plane
    arrives :math:`s/v_g` early (step 6), at most :math:`R\, n_{g,max}/c`,
    :math:`n_{g,max}` the largest group index on the wavelength grid of the
    ring. A time bin at least this wide holds the early light in the bin
    before (:func:`lighthit._ring_light_numba.add_to_bins`).

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Medium and wavelength range.
    radius_m : float
        :math:`R`, m.

    Returns
    -------
    float
        :math:`R\, n_{g,max}/c`, ns.

    Example
    -------
    The 17-inch sphere in water of :math:`n_g \le 1.38`:

    >>> round(entry_time_ns(example_kernel([[6.65, 0., 7.47]]), 0.2159), 4)
    0.9938
    """
    wavelength_nm = ring_wavelengths(kernel, RingConfig().table_step_nm)
    n_group = kernel.medium.sample(wavelength_nm)["group_index"]
    return float(radius_m * np.max(n_group) / C_VACUUM_M_PER_NS)


def narrow_bins(width_ns: float, kernel: TransportKernel, radius_m: float) -> str | None:
    """Why bins of ``width_ns`` are too narrow for the ring (``None`` when they are wide enough).

    Parameters
    ----------
    width_ns : float
        Width of a time bin, ns.
    kernel : lighthit.TransportKernel
        Medium and wavelength range.
    radius_m : float
        Radius of the OM spheres, m.

    Returns
    -------
    str or None
        The reason, in words (:func:`entry_time_ns`).

    Example
    -------
    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> narrow_bins(1.0, kernel, 0.2159) is None, narrow_bins(0.5, kernel, 0.2159)[:26]
    (True, 'time bins of 0.5 ns, below')
    """
    entry_ns = entry_time_ns(kernel, radius_m)
    if width_ns < entry_ns:
        smallest_ns = np.ceil(100 * entry_ns) / 100
        return (f"time bins of {width_ns:g} ns, below the {entry_ns:.4f} ns light takes from the entry "
                f"into an OM sphere to its centre plane (R n_g/c); take bins of {smallest_ns:g} ns or wider: "
                f"bin_ns of Detector.open or relative_time_edges_ns of KernelConfig")
    return None


def ring_unavailable(kernel: TransportKernel) -> str | None:
    """Why :func:`direct_ring` cannot serve ``kernel`` (``None`` when it can).

    The ring needs every OM to be a sphere of one radius
    (:func:`common_sphere_radius`) and uniform time bins (:func:`uniform_bins`)
    at least as wide as the time from the entry into a sphere to its centre
    plane (:func:`narrow_bins`).

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        The kernel.

    Returns
    -------
    str or None
        The reason, in words.

    Example
    -------
    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> ring_unavailable(kernel) is None
    True
    """
    radius_m = common_sphere_radius(kernel.detector)
    if radius_m is None:
        return "OMs without one common sphere radius"
    edges = np.asarray(kernel.config.relative_time_edges_ns, float)
    if not uniform_bins(edges):
        return "non-uniform time bins"
    return narrow_bins(float(edges[1] - edges[0]), kernel, radius_m)


def require_ring(kernel: TransportKernel) -> None:
    """Raise ``ValueError`` when :func:`direct_ring` cannot serve ``kernel``
    (:func:`ring_unavailable`).

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        The kernel.

    Returns
    -------
    None
        Returns when the ring serves the kernel.

    Example
    -------
    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> require_ring(kernel)
    """
    reason = ring_unavailable(kernel)
    if reason is not None:
        raise ValueError(f"the direct light (order 0) needs every OM to be a sphere of one radius "
                         f"(DetectorArray.receiver_surface) and equal time bins; this kernel has {reason}")


# ---------------------------------------------------------------------------
# Tables of a kernel
# ---------------------------------------------------------------------------

_TABLES = {}


def ring_tables(kernel: TransportKernel, config: RingConfig) -> Tables:
    """Tables of ``kernel`` for the ring, kept for the last kernel and configuration.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Medium, OMs and wavelength range.
    config : RingConfig
        Grids of the tables.

    Returns
    -------
    lighthit._direct_ring_numba.Tables
        Medium (:func:`medium_on_grid`), acceptance (:func:`acceptance_table`),
        OMs, chord table (:func:`band_table`), sub-bands
        (:func:`sub_band_tables`) and strings (:func:`string_lines`).

    Example
    -------
    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> tables = ring_tables(kernel, RingConfig())
    >>> tables is ring_tables(kernel, RingConfig()), tables.radius_m, float(tables.lambda0_nm), len(tables.n_phase)
    (True, 0.2159, 350.0, 1041)
    """
    key = (id(kernel), id(kernel.detector), id(kernel.medium), config.table_step_nm,
           config.acceptance_nodes, config.spread_subbands, config.spread_dr_m, config.spread_r_max_m,
           config.spread_subband_nodes, config.band)
    entry = _TABLES.get(key)
    if entry is None or entry[0] is not kernel:
        entry = (kernel, build_ring_tables(kernel, config))
        _TABLES.clear()
        _TABLES[key] = entry
    return entry[1]


def build_ring_tables(kernel: TransportKernel, config: RingConfig) -> Tables:
    """The tables of :func:`ring_tables`, built anew.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Medium, OMs and wavelength range.
    config : RingConfig
        Grids of the tables.

    Returns
    -------
    lighthit._direct_ring_numba.Tables
        The tables; their field names are the keys of the plan of
        :mod:`lighthit.streamed` read by the lighthit-g4 sink.

    Example
    -------
    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> tables = build_ring_tables(kernel, RingConfig())
    >>> tables.position_m.tolist(), float(tables.n_phase_max), float(tables.n_phase_min)
    ([[6.65, 0.0, 7.47]], 1.35, 1.33)
    """
    detector = kernel.detector
    radius_m = common_sphere_radius(detector)
    if radius_m is None:
        raise ValueError("the direct ring needs one sphere radius for every OM")
    medium = medium_on_grid(kernel, config, radius_m=radius_m)
    lambda_nm = medium.wavelength_nm
    chord = band_table(config.band)
    bands = sub_band_tables(medium, config)
    positions = np.ascontiguousarray(detector.positions_m, float)
    strings = string_lines(detector, positions)
    return Tables(
        position_m=positions, orientation=np.ascontiguousarray(detector.orientations, float),
        area_m2=np.ascontiguousarray(detector.effective_area_m2, float), radius_m=radius_m,
        n_phase=medium.n, n_group=medium.n_group, mu_per_m=medium.mu_per_m, efficiency_g=medium.efficiency_g,
        lambda0_nm=float(lambda_nm[0]), step_nm=float(config.table_step_nm), knots_nm=medium.knots_nm,
        acceptance=acceptance_table(kernel, int(config.acceptance_nodes)),
        n_phase_max=float(medium.n.max()), n_phase_min=float(medium.n.min()),
        efficiency_over_lambda2_max=float(np.max(medium.efficiency_g / lambda_nm ** 2)),
        mu_min_per_m=float(medium.mu_per_m.min()),
        chord=chord.values, chord_y0=chord.y0, chord_log_step=chord.log_step,
        chord_x_over_sigmas=chord.x_over_sigmas, chord_y_max=float(config.band.sigma_max),
        sub_band_n_phase=bands.n, sub_band_group_speed=bands.group_speed,
        sub_band_light0=np.ascontiguousarray(bands.light0.T),
        sub_band_light2=np.ascontiguousarray(bands.light2.T), sub_band_dr_m=bands.dr_m,
        string_x_m=strings.x_m, string_y_m=strings.y_m, string_offset_m=strings.offset_m,
        string_start=strings.start, string_count=strings.count, om_order=strings.om_order,
        om_z_m=strings.om_z_m)


def entry_factor(x: ArrayLike) -> np.ndarray:
    """Mean attenuation gain from the centre plane of the sphere to the entry point.

    Light that enters the sphere at impact parameter :math:`b` crosses the
    centre plane :math:`s = \\sqrt{R^2 - b^2}` after its entry; :math:`b` is
    uniform over the disk. With :math:`x = \\mu_t R`,

    .. math::
        g(x) = \\int_0^R \\frac{2b\\,db}{R^2}\\, e^{\\mu_t\\sqrt{R^2 - b^2}}
             = \\int_0^R \\frac{2s\\,ds}{R^2}\\, e^{\\mu_t s}
             = \\frac{2}{x^2}\\big((x - 1)\\,e^{x} + 1\\big),

    and :math:`g \\to 1 + 2x/3` for :math:`x \\to 0`.

    Parameters
    ----------
    x : array
        :math:`\\mu_t R`, positive.

    Returns
    -------
    array
        :math:`g(x)`.

    Example
    -------
    >>> float(entry_factor(np.array(1.0)))
    2.0
    """
    x = np.asarray(x, float)
    return 2.0 / x ** 2 * ((x - 1.0) * np.exp(x) + 1.0)


def ring_wavelengths(kernel: TransportKernel, step_nm: float) -> np.ndarray:
    """Wavelength grid of the ring tables, nm.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Its wavelength range (``config.wavelength_range_nm``, else that of the medium).
    step_nm : float
        Step of the grid, nm (``RingConfig.table_step_nm``).

    Returns
    -------
    (L,) array
        From the start of the range in steps of ``step_nm``; the last node is
        the end of the range.

    Example
    -------
    >>> ring_wavelengths(example_kernel([[6.65, 0., 7.47]]), 0.25)[[0, 1, -1]].tolist()
    [350.0, 350.25, 610.0]
    """
    low, high = kernel.config.wavelength_range_nm or kernel.medium.wavelength_range_nm
    step_nm = float(step_nm)
    # a whole number of steps may come out a rounding error larger: no second node at the end
    count = int(np.ceil((high - low) / step_nm - WHOLE_STEPS_ATOL)) + 1
    wavelength_nm = float(low) + step_nm * np.arange(count)
    wavelength_nm[-1] = high
    return wavelength_nm


def medium_on_grid(kernel: TransportKernel, config: RingConfig, *, radius_m: float) -> MediumOnGrid:
    """Phase and group index, attenuation and OM efficiency on the wavelength grid.

    The grid runs from the start of the kernel's wavelength range (or the
    medium's) in steps of ``table_step_nm``; its last point is clipped to the
    end of the range. The efficiency carries :func:`entry_factor`:
    ``efficiency_g`` = :math:`\\varepsilon(\\lambda)\\, g(\\mu_t R)`.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Medium, OMs and wavelength range.
    config : RingConfig
        ``table_step_nm``, the step of the grid.
    radius_m : float
        :math:`R`, m.

    Returns
    -------
    MediumOnGrid
        The tables on the grid and the knots inside the range.

    Example
    -------
    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> grid = medium_on_grid(kernel, RingConfig(), radius_m=0.2159)
    >>> grid.wavelength_nm[[0, -1]].tolist(), grid.n[[0, -1]].tolist(), round(float(grid.efficiency_g[0]), 5)
    ([350.0, 610.0], [1.35, 1.33], 0.25181)
    """
    detector, medium = kernel.detector, kernel.medium
    wavelength_nm = ring_wavelengths(kernel, config.table_step_nm)
    sample = medium.sample(wavelength_nm)
    n = np.ascontiguousarray(sample["phase_index"], float)
    if not np.all(np.diff(n) < 0):
        raise ValueError("the direct ring needs a phase index decreasing with wavelength")
    mu_per_m = np.ascontiguousarray(sample["absorption_per_m"] + sample["scattering_per_m"], float)
    efficiency = np.asarray(detector.spectral_weight(wavelength_nm), float)
    knots = [np.asarray(medium.wavelength_nm, float)]
    efficiency_knots = getattr(detector.spectral_efficiency, "wavelength_knots_nm", None)
    if efficiency_knots is not None:
        knots.append(np.asarray(efficiency_knots, float))
    knots = np.unique(np.concatenate(knots))
    return MediumOnGrid(
        wavelength_nm=wavelength_nm, n=n,
        n_group=np.ascontiguousarray(sample["group_index"], float), mu_per_m=mu_per_m,
        efficiency_g=np.ascontiguousarray(efficiency * entry_factor(mu_per_m * radius_m)),
        knots_nm=np.ascontiguousarray(knots[(knots > wavelength_nm[0]) & (knots < wavelength_nm[-1])]))


def acceptance_table(kernel: TransportKernel, nodes: int) -> np.ndarray:
    """The kernel's Legendre acceptance on a uniform grid of :math:`c \\in [-1, 1]` (step 3).

    .. math::
        a(c) = \\max\\Big(0,\\ \\sum_\\ell \\frac{2\\ell + 1}{4\\pi}\\, \\alpha_\\ell\\, P_\\ell(c)\\Big),

    with :math:`\\alpha_\\ell` of :meth:`lighthit.TransportKernel.acceptance`,
    as in every other order-0 path; :math:`c` is the cosine between the ray
    and the reversed OM orientation.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        The OM acceptance of the kernel.
    nodes : int
        Points of the grid.

    Returns
    -------
    (nodes,) array
        :math:`a(c)` at :math:`c = -1, \\ldots, 1`.

    Example
    -------
    An OM that accepts every direction:

    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> acceptance_table(kernel, 5).round(6).tolist()
    [1.0, 1.0, 1.0, 1.0, 1.0]
    """
    alpha = np.asarray(kernel.acceptance()["alpha"], float)
    ell = np.arange(len(alpha))
    cosines = np.linspace(-1.0, 1.0, nodes)
    values = np.polynomial.legendre.legval(cosines, (2 * ell + 1) * alpha / (4 * np.pi))
    return np.ascontiguousarray(np.maximum(values, 0.0))


@lru_cache(maxsize=4)
def band_table(band: CapBand) -> ChordTable:
    """Chord of the unit cap through a cone spread across it by a Gaussian (step 7, narrow).

    .. math::
        c(x, y) = \\int_{-1}^{1} \\sqrt{1 - t^2}\\, N(t - x; y)\\, dt ,

    :math:`N` the normal density of standard deviation :math:`y`, on the grid
    of ``band``. The semicircle is cut into cells; each cell keeps its exact
    area :math:`F(t) = (t\\sqrt{1 - t^2} + \\arcsin t)/2`, spread uniformly
    over the cell and convolved exactly with :math:`N` (differences of the
    normal distribution function). :math:`c(x, 0) = \\sqrt{1 - x^2}` and
    :math:`\\int c\\, dx = \\pi/2` for every :math:`y`.

    Parameters
    ----------
    band : CapBand
        The grid.

    Returns
    -------
    ChordTable
        The table, read only.

    Example
    -------
    >>> table = band_table(CapBand(rows=3, cols=11, sigma_min=0.01, sigma_max=0.1))
    >>> table.values.shape, round(float(table.values[0, 0]), 3)
    ((3, 11), 1.0)
    """
    from scipy.special import ndtr
    rows, cols = int(band.rows), int(band.cols)
    y0, y1 = float(band.sigma_min), float(band.sigma_max)
    spreads = y0 * (y1 / y0) ** (np.arange(rows) / (rows - 1))

    def chords(y: float) -> np.ndarray:
        """The row of the spread ``y``."""
        width = min(y / band.cells_per_sigma, band.cell_max)
        edges = np.linspace(-1.0, 1.0, int(np.ceil(2.0 / width)) + 1)
        area = 0.5 * (edges * np.sqrt(1.0 - edges ** 2) + np.arcsin(edges))
        density = np.diff(area) / np.diff(edges)
        x = np.linspace(0.0, 1.0 + band.x_over_sigmas * y, cols)
        upper = ndtr((edges[1:][None, :] - x[:, None]) / y)
        lower = ndtr((edges[:-1][None, :] - x[:, None]) / y)
        return ((upper - lower) * density[None, :]).sum(axis=1)

    # the rows are independent, and scipy releases the interpreter in ndtr
    with ThreadPoolExecutor(thread_count()) as pool:
        table = np.array(list(pool.map(chords, spreads)))
    table.setflags(write=False)
    return ChordTable(values=table, y0=y0, log_step=float(np.log(y1 / y0) / (rows - 1)),
                      x_over_sigmas=float(band.x_over_sigmas))


def sub_band_tables(medium: MediumOnGrid, config: RingConfig) -> SubBands:
    """Light of the sub-bands of the spectrum against distance (step 7, wide spread).

    The range is cut into ``spread_subbands`` equal bands :math:`k`. On the
    distances :math:`r = m\\,\\Delta r` up to ``spread_r_max_m``,

    .. math::
        L_{0k}(r) = \\int_k \\frac{\\varepsilon g\\, e^{-\\mu_t r}}{\\lambda^2}\\, d\\lambda, \\qquad
        L_{2k}(r) = \\int_k \\frac{\\varepsilon g\\, e^{-\\mu_t r}}{n^2\\lambda^2}\\, d\\lambda,

    with ``spread_subband_nodes`` Gauss-Legendre nodes between the knots,
    the tables interpolated linearly in :math:`\\lambda`. The light of a
    piece in band :math:`k` is :math:`w_0 L_{0k} + w_2 L_{2k}`. Each band also
    has its light-weighted phase index
    :math:`n_k = \\int n\\,\\varepsilon g/\\lambda^2 / \\int \\varepsilon g/\\lambda^2`
    and group speed :math:`c/\\bar n_{g,k}`.

    Parameters
    ----------
    medium : MediumOnGrid
        Medium and efficiency on the wavelength grid (:func:`medium_on_grid`).
    config : RingConfig
        ``spread_subbands``, ``spread_subband_nodes``, ``spread_dr_m`` and
        ``spread_r_max_m``.

    Returns
    -------
    SubBands
        ``light0`` has one more row, the sum over the bands.

    Example
    -------
    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> grid = medium_on_grid(kernel, RingConfig(), radius_m=0.2159)
    >>> bands = sub_band_tables(grid, RingConfig(spread_subbands=2, spread_dr_m=5.0, spread_r_max_m=10.0))
    >>> bands.n.round(4).tolist(), bands.light0.shape
    ([1.3455, 1.3354], (3, 3))
    """
    wavelength_nm, knots = medium.wavelength_nm, medium.knots_nm
    edges = np.linspace(wavelength_nm[0], wavelength_nm[-1], int(config.spread_subbands) + 1)
    x, w = np.polynomial.legendre.leggauss(int(config.spread_subband_nodes))
    dr_m, r_max_m = float(config.spread_dr_m), float(config.spread_r_max_m)
    r_m = dr_m * np.arange(int(np.ceil(r_max_m / dr_m)) + 1)
    band_n, group_speed, light0, light2 = [], [], [], []
    total = np.zeros(len(r_m))
    for k in range(len(edges) - 1):
        # Gauss-Legendre nodes between the knots of band k
        cuts = np.unique(np.concatenate([[edges[k], edges[k + 1]],
                                         knots[(knots > edges[k]) & (knots < edges[k + 1])]]))
        nodes = np.concatenate([0.5 * (b - a) * x + 0.5 * (a + b) for a, b in zip(cuts[:-1], cuts[1:])])
        weights = np.concatenate([0.5 * (b - a) * w for a, b in zip(cuts[:-1], cuts[1:])])
        n = np.interp(nodes, wavelength_nm, medium.n)
        n_group = np.interp(nodes, wavelength_nm, medium.n_group)
        mu = np.interp(nodes, wavelength_nm, medium.mu_per_m)
        efficiency_g = np.interp(nodes, wavelength_nm, medium.efficiency_g)
        # light-weighted indices of the band
        base = weights * efficiency_g / nodes ** 2
        band_n.append(float((base * n).sum() / base.sum()))
        group_speed.append(C_VACUUM_M_PER_NS / float((base * n_group).sum() / base.sum()))
        # L_0k(r) and L_2k(r)
        attenuation = np.exp(-mu[None, :] * r_m[:, None])
        light0_k = (base[None, :] * attenuation).sum(axis=1)
        light2_k = (base[None, :] / n[None, :] ** 2 * attenuation).sum(axis=1)
        total += light0_k
        light0.append(light0_k)
        light2.append(light2_k)
    light0.append(total)
    return SubBands(n=np.ascontiguousarray(band_n, float), group_speed=np.ascontiguousarray(group_speed, float),
                    light0=np.ascontiguousarray(np.array(light0), float),
                    light2=np.ascontiguousarray(np.array(light2), float), dr_m=dr_m)


def string_lines(detector: DetectorArray, positions_m: np.ndarray) -> StringLines:
    """The OMs grouped by string, for the candidate search of step 2.

    A string is the set of OMs with one (``cluster_id``, ``string_id``) of
    ``detector.identifiers`` (:func:`lighthit.geometry.identifier`); its line is vertical, through the mean
    horizontal position of its OMs, and ``offset_m`` is the largest horizontal
    distance of an OM from it. Without ``string_id`` every OM is its own line
    (exact, slower).

    Parameters
    ----------
    detector : lighthit.DetectorArray
        The OMs and their ``identifiers``.
    positions_m : (J, 3) array
        OM centres, m.

    Returns
    -------
    StringLines
        One vertical line per string.

    Example
    -------
    Two OMs on one string, 0.5 m apart horizontally, and one on a second string:

    >>> import lighthit as lh
    >>> positions = np.array([[0., 0., 0.], [0.5, 0., 15.], [60., 0., 0.]])
    >>> oms = lh.DetectorArray(positions, [[0., 0., -1.]] * 3, 0.15, lambda c: np.ones_like(c),
    ...                        lambda w: np.full(len(w), 0.25), identifiers={"string_id": np.array([0, 0, 1])})
    >>> lines = string_lines(oms, positions)
    >>> lines.x_m.tolist(), lines.offset_m.tolist(), lines.count.tolist()
    ([0.25, 60.0], [0.25, 0.0], [2, 1])
    """
    count = len(positions_m)
    string = identifier(detector, "string_id", default=np.arange(count))
    cluster = identifier(detector, "cluster_id", default=np.zeros(count, int))
    # the number of the pair (cluster, string) among the distinct pairs
    _, string = np.unique(string, return_inverse=True)
    _, cluster = np.unique(cluster, return_inverse=True)
    key = string + (string.max(initial=0) + 1) * cluster
    x_m, y_m, offset_m, start, count, order = [], [], [], [], [], []
    for value in np.unique(key):
        members = np.flatnonzero(key == value)
        members = members[np.argsort(positions_m[members, 2], kind="stable")]
        centre = positions_m[members, :2].mean(axis=0)
        x_m.append(centre[0])
        y_m.append(centre[1])
        offset_m.append(float(np.linalg.norm(positions_m[members, :2] - centre, axis=1).max()))
        start.append(len(order))
        count.append(len(members))
        order.extend(members.tolist())
    om_order = np.array(order, np.int64)
    return StringLines(x_m=np.array(x_m), y_m=np.array(y_m), offset_m=np.array(offset_m),
                       start=np.array(start, np.int64), count=np.array(count, np.int64), om_order=om_order,
                       om_z_m=np.ascontiguousarray(positions_m[om_order, 2]))


def ring_numerics(config: RingConfig) -> Numerics:
    """The settings of ``config`` as the kernel takes them: Gauss-Legendre nodes
    and weights on :math:`[-1, 1]`, and numbers.

    Parameters
    ----------
    config : RingConfig
        The settings.

    Returns
    -------
    lighthit._direct_ring_numba.Numerics
        Nodes, weights and numbers of the kernel.

    Example
    -------
    >>> numerics = ring_numerics(RingConfig())
    >>> len(numerics.end_nodes), len(numerics.wide_cap_nodes), round(numerics.band_sigma_rad, 6)
    (6, 0, 0.008727)
    """
    def gauss_legendre(count):
        if count:
            return np.polynomial.legendre.leggauss(int(count))
        return np.empty(0), np.empty(0)

    narrow, middle, wide = (gauss_legendre(count) for count in config.cap_nodes)
    end_nodes, end_weights = gauss_legendre(config.end_nodes)
    inner_nodes, inner_weights = gauss_legendre(config.inner_nodes)
    spread_nodes, spread_weights = gauss_legendre(config.spread_nodes)
    near_nodes, near_weights = gauss_legendre(config.near_nodes)
    polar_nodes, polar_weights = gauss_legendre(config.near_polar_nodes)
    return Numerics(
        end_nodes=end_nodes, end_weights=end_weights, inner_nodes=inner_nodes, inner_weights=inner_weights,
        piece_m=float(config.piece_m), pair_tolerance_pe=float(config.pair_tolerance_pe),
        spread_switch=float(config.spread_switch), spread_sigmas=float(config.spread_sigmas),
        spread_nodes=spread_nodes, spread_weights=spread_weights,
        band_sigma_rad=float(np.radians(config.band_sigma_deg)),
        wide_cap_nodes=wide[0], wide_cap_weights=wide[1], mid_cap_nodes=middle[0], mid_cap_weights=middle[1],
        narrow_cap_nodes=narrow[0], narrow_cap_weights=narrow[1],
        spread_peak_margin=float(config.spread_peak_margin), spread_shared_ratio=float(config.spread_shared_ratio),
        cap_mid_y=float(config.cap_mid_y), chunks=int(config.chunks),
        near_radii=float(config.near_radii), near_nodes=near_nodes, near_weights=near_weights,
        near_polar_nodes=polar_nodes, near_polar_weights=polar_weights)


# ---------------------------------------------------------------------------
# One pair, for figures and checks
# ---------------------------------------------------------------------------

def ring_spectrum(tables: Tables, *, point_m: ArrayLike, direction: ArrayLike, beta: float, om_index: int,
                  t_emit_ns: float = 0.0, light_coefficient: float = 1.0, wavelengths: int = 400) -> RingSpectrum:
    """The sharp ring of one point emitter at one OM, wavelength by wavelength (steps 3-6).

    The same kernel functions as :func:`direct_ring`, on a uniform grid of
    the crossing interval instead of the quadrature nodes. The emitter has
    :math:`w_0 =` ``light_coefficient`` and :math:`w_2 = -w_0/\\beta^2`
    (a particle of velocity :math:`\\beta`).

    Parameters
    ----------
    tables : lighthit._direct_ring_numba.Tables
        Tables of the kernel (:func:`ring_tables`).
    point_m : (3,) array
        Emission point, m.
    direction : (3,) array
        Unit direction of the step.
    beta : float
        Velocity, v/c.
    om_index : int
        The OM.
    t_emit_ns : float
        Emission time, ns; 0 puts the arrival times relative to the emission.
    light_coefficient : float
        :math:`w_0`, nm; 1 gives the charge per unit :math:`w_0`.
    wavelengths : int
        Points of the grid; 400 points draw a smooth curve.

    Returns
    -------
    RingSpectrum
        Empty arrays when the cone misses the cap.

    Example
    -------
    The step and OM of :func:`direct_ring`: the integral of the spectrum is its charge.

    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> spectrum = ring_spectrum(ring_tables(kernel, RingConfig()), point_m=np.zeros(3),
    ...                          direction=np.array([0., 0., 1.]), beta=1.0, om_index=0, light_coefficient=1e4)
    >>> round(spectrum.lambda_a_nm, 1), round(spectrum.lambda_b_nm, 1)
    (350.0, 610.0)
    >>> round(float(np.trapezoid(spectrum.charge_per_nm, spectrum.wavelength_nm)), 5)
    0.00845
    """
    point = np.asarray(point_m, float)
    direction = np.asarray(direction, float)
    w0 = float(light_coefficient)
    w2 = -w0 / beta ** 2
    # 3. central ray and cap
    r_m, alpha, rho, cosine = central_ray(centre_m=tables.position_m[om_index], point_m=point, direction=direction,
                                          orientation=tables.orientation[om_index], radius_m=tables.radius_m)
    omega = cap_solid_angle(r_m=r_m, radius_m=tables.radius_m)
    prefactor = pair_prefactor(area_m2=float(tables.area_m2[om_index]),
                               acceptance=acceptance_at(tables.acceptance, cosine), r_m=r_m, rho_rad=rho,
                               radius_m=float(tables.radius_m))
    # 4. crossing interval
    lambda_a, lambda_b = crossing_interval(n_table=tables.n_phase, lambda0_nm=tables.lambda0_nm,
                                           step_nm=tables.step_nm, alpha_rad=alpha, rho_rad=rho, beta=beta)
    # 5-6. integrand and arrival time on the grid
    grid = np.linspace(lambda_a, lambda_b, wavelengths) if lambda_b > lambda_a else np.empty(0)
    charge_per_nm, arrival_ns, theta = np.zeros(len(grid)), np.zeros(len(grid)), np.zeros(len(grid))
    for i, lambda_nm in enumerate(grid):
        crosses, light, group_speed = sharp_ring_light(lambda_nm=lambda_nm, r_m=r_m, alpha_rad=alpha, rho_rad=rho,
                                                       beta=beta, w0=w0, w2=w2, tables=tables)
        n = np.interp(lambda_nm, tables.lambda0_nm + tables.step_nm * np.arange(len(tables.n_phase)), tables.n_phase)
        theta[i] = np.arccos(min(1.0 / (beta * n), 1.0))
        if crosses:
            charge_per_nm[i] = light * prefactor
            arrival_ns[i] = t_emit_ns + r_m / group_speed
    return RingSpectrum(r_m=r_m, alpha_rad=alpha, rho_rad=rho, omega_sr=float(omega), prefactor=float(prefactor),
                        lambda_a_nm=float(lambda_a), lambda_b_nm=float(lambda_b), wavelength_nm=grid,
                        cone_angle_rad=theta, charge_per_nm=charge_per_nm, arrival_ns=arrival_ns)


def central_ray_charge(tables: Tables, *, point_m: ArrayLike, direction: ArrayLike, beta: float, om_index: int,
                       light_coefficient: float = 1.0) -> float:
    r"""The far limit of the sharp ring of one point emitter at one OM (step 5), pe.

    .. math::
        Q_\infty = \frac{dN}{d\Omega}(\alpha)\, \frac{A\, a\, \varepsilon\, g\, e^{-\mu_t r}}{r^2},
        \qquad \frac{dN}{d\Omega} = \frac{S(\lambda^*)}{2\pi\, |d\cos\theta/d\lambda|},
        \qquad \theta(\lambda^*) = \alpha,

    with :math:`|d\cos\theta/d\lambda| = |dn/d\lambda|/(\beta n^2)` from the
    cell of the phase-index table at :math:`\lambda^*`. The ring tends to it
    for :math:`\rho \to 0` (``test_far_step_is_the_central_ray``).

    Parameters
    ----------
    tables : Tables
        Tables of the kernel (:func:`ring_tables`).
    point_m : (3,) array
        Emission point, m.
    direction : (3,) array
        Unit direction of the step.
    beta : float
        Velocity, v/c.
    om_index : int
        The OM.
    light_coefficient : float
        :math:`w_0`, nm, with :math:`w_2 = -w_0/\beta^2`; 1 gives the charge per unit :math:`w_0`.

    Returns
    -------
    float
        :math:`Q_\infty`; 0 when the central ray is off the cone band.

    Example
    -------
    The step and OM of :func:`direct_ring`, 10 m away: the cap (1.24 degrees)
    is wider than the cone band (0.96 degrees), and the ring, 0.008456 pe,
    stays below the far limit:

    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> round(central_ray_charge(tables, point_m=np.zeros(3), direction=np.array([0., 0., 1.]), beta=1.0,
    ...                          om_index=0, light_coefficient=1e4), 6)
    0.015325
    """
    ray = central_ray(centre_m=tables.position_m[om_index], point_m=np.asarray(point_m, float),
                      direction=np.asarray(direction, float), orientation=tables.orientation[om_index],
                      radius_m=tables.radius_m)
    n_star = 1.0 / (beta * np.cos(ray.alpha_rad))
    if not tables.n_phase_min <= n_star <= tables.n_phase_max:
        return 0.0
    grid_nm = tables.lambda0_nm + tables.step_nm * np.arange(len(tables.n_phase))
    lambda_star = float(np.interp(n_star, tables.n_phase[::-1], grid_nm[::-1]))
    cell = min(int((lambda_star - tables.lambda0_nm) / tables.step_nm), len(tables.n_phase) - 2)
    slope = (tables.n_phase[cell + 1] - tables.n_phase[cell]) / tables.step_nm
    per_sr = (light_coefficient * (1.0 - 1.0 / (beta * n_star) ** 2) / lambda_star ** 2
              / (2.0 * np.pi * abs(slope) / (beta * n_star ** 2)))
    efficiency_g = float(np.interp(lambda_star, grid_nm, tables.efficiency_g))
    mu_per_m = float(np.interp(lambda_star, grid_nm, tables.mu_per_m))
    acceptance = acceptance_at(tables.acceptance, ray.cosine)
    return float(per_sr * tables.area_m2[om_index] * acceptance * efficiency_g * np.exp(-mu_per_m * ray.r_m)
                 / ray.r_m ** 2)


# ---------------------------------------------------------------------------
# A synthetic kernel and step for the examples, figures and notebook
# ---------------------------------------------------------------------------

#: Synthetic water of the examples: wavelengths (nm), absorption and scattering
#: (1/m), phase and group index at them. Round numbers of the order of deep
#: lake and sea water, not a measurement of any site.
EXAMPLE_WATER = dict(wavelength_nm=[350.0, 610.0], absorption_per_m=[0.02, 0.02], scattering_per_m=[0.03, 0.03],
                     phase_index=[1.35, 1.33], group_index=[1.38, 1.36], g=0.9)
#: Synthetic OM of the examples: effective area (m^2), efficiency (one for all
#: wavelengths) and the radius of a 17-inch glass sphere, 0.4318 m / 2.
EXAMPLE_OM = dict(area_m2=0.15, efficiency=0.25, radius_m=0.2159)


def example_kernel(positions_m: ArrayLike, orientations: ArrayLike | None = None,
                   edges_ns: ArrayLike | None = None, identifiers: dict | None = None) -> TransportKernel:
    """A kernel of synthetic water (``EXAMPLE_WATER``) and OMs (``EXAMPLE_OM``)
    that accept every direction.

    Parameters
    ----------
    positions_m : (J, 3) array
        OM centres, m.
    orientations : (J, 3) array, optional
        OM axes; looking down, :math:`(0, 0, -1)`, if omitted.
    edges_ns : (B + 1,) array, optional
        Uniform time bins relative to the OM origin; 0 to 99 ns by 1 ns if
        omitted, which hold the direct light of steps up to 20 m away.
    identifiers : dict, optional
        ``cluster_id``, ``string_id`` and other numbers of every OM
        (:func:`string_lines` groups the OMs by string with them).

    Returns
    -------
    lighthit.TransportKernel
        The kernel, ready for :func:`direct_ring`.

    Example
    -------
    >>> kernel = example_kernel([[6.65, 0., 7.47]])
    >>> float(kernel.detector.receiver_surface.radius_m), len(kernel.config.relative_time_edges_ns)
    (0.2159, 100)
    """
    from .model import DetectorArray, SpectralMedium
    from .receiver import SphereSurface
    from .transport import KernelConfig, TransportKernel
    positions = np.atleast_2d(np.asarray(positions_m, float))
    if orientations is None:
        orientations = np.tile([0.0, 0.0, -1.0], (len(positions), 1))
    if edges_ns is None:
        edges_ns = np.arange(0.0, 100.0, 1.0)
    water = SpectralMedium(**EXAMPLE_WATER)
    oms = DetectorArray(positions_m=positions, orientations=np.asarray(orientations, float),
                        effective_area_m2=EXAMPLE_OM["area_m2"],
                        angular_acceptance=lambda cosine: np.ones_like(np.asarray(cosine, float)),
                        spectral_efficiency=lambda wavelength: np.full(np.shape(wavelength), EXAMPLE_OM["efficiency"]),
                        identifiers=identifiers or {}, receiver_surface=SphereSurface(EXAMPLE_OM["radius_m"]))
    config = KernelConfig(omega_per_ns=np.array([0.0]), acceptance_degree=6,
                          relative_time_edges_ns=np.asarray(edges_ns, float))
    return TransportKernel(medium=water, detector=oms, config=config)


def example_step(point_m: ArrayLike = (0.0, 0.0, 0.0), direction: ArrayLike = (0.0, 0.0, 1.0),
                 *, beta: float = 1.0, length_m: float = 1e-3, light_coefficient: float = 1e4,
                 kappa: float | None = None, start_ns: float = 0.0) -> SpectralLightElements:
    """One step of a charged particle as a spectral light element.

    The light coefficients are those of a particle of velocity :math:`\\beta`:
    :math:`c_0` = ``light_coefficient`` and :math:`c_2 = -c_0/\\beta^2`.

    Parameters
    ----------
    point_m : (3,) array
        Start of the step, m; the origin by default.
    direction : (3,) array
        Unit direction; up, :math:`+z`, by default.
    beta : float
        Velocity, v/c; 1 by default.
    length_m : float
        Length, m; 1 mm by default, a point for any OM.
    light_coefficient : float
        :math:`c_0`, nm; :math:`10^4` gives a charge of order 0.01 pe on an OM
        10 m away (:func:`direct_ring`).
    kappa : float, optional
        vMF concentration of the direction spread; sharp if omitted.
    start_ns : float
        Start time, ns; the step takes no time.

    Returns
    -------
    lighthit.sources.SpectralLightElements
        One element with ``cone_model="spectral"``.

    Example
    -------
    >>> step = example_step(beta=0.9)
    >>> step.coefficient2.round(3).tolist()
    [-12345.679]
    """
    from .sources import SpectralLightElements
    return SpectralLightElements(
        start_m=np.asarray(point_m, float).reshape(1, 3), direction=np.asarray(direction, float).reshape(1, 3),
        length_m=np.array([length_m]), coefficient0=np.array([light_coefficient]),
        coefficient2=np.array([-light_coefficient / beta ** 2]), beta=np.array([beta]),
        start_ns=np.array([start_ns]), end_ns=np.array([start_ns]), row_index=np.zeros(1, int),
        uid=np.zeros(1, int), cone_model="spectral",
        direction_kappa=None if kappa is None else np.array([kappa]))
