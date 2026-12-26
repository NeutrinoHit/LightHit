r"""Numba kernel of the direct ring: the loops over steps, OMs and wavelengths.

Why
---
Emit light from the middle of each short piece of a step, find the OMs
whose spheres can intercept it, and sum their direct charge and arrival-time
bins. For timing and the measurement inputs, see :func:`order0`.
The full method and derivations are in :mod:`lighthit.direct_ring` and
``docs/direct-ring.md``. The kernel :func:`order0` takes
four named tuples:

* :class:`Steps`: the light elements and their direction spread;
* :class:`Tables`: medium, OM, chord, sub-band and string tables of one
  transport kernel (:func:`lighthit.direct_ring.ring_tables`);
* :class:`Clock`: the time origin of every OM and the uniform bins;
* :class:`Numerics`: the quadrature nodes and the numbers of
  :class:`lighthit.direct_ring.RingConfig` (:func:`lighthit.direct_ring.ring_numerics`).

The kernel is in five modules:

* :mod:`lighthit._ring_light_numba`: the wavelength grid, the cap, the
  light of one wavelength and the time bins (steps 3-6);
* :mod:`lighthit._ring_strings_numba`: the candidate OMs (step 2);
* :mod:`lighthit._spread_cone_numba`: the cone of a spread direction
  (steps 7 and 8 of a spread step);
* :mod:`lighthit._near_ring_numba`: a pair closer than ``near_radii``, ray by ray;
* this module: the sharp pair, the loop over the steps and the sums
  (steps 1, 4-6, 8 and 9).

Notation
--------
=====================================  ================================  ==========================================
symbol                                 code                              meaning and unit
=====================================  ================================  ==========================================
:math:`L,\ \ell,\ N_p`                 ``length_m, piece_m, count``      step length, piece limit (m), count
:math:`\hat d,\ \beta`                 ``direction``, ``beta``           direction and speed in units of :math:`c`
:math:`w_0,\ w_2`                      ``w0``, ``w2``                    spectral coefficients of a piece, nm
:math:`\theta_{\min},\ \theta_{\max}`  ``theta_min_rad, theta_max_rad``  cone band, rad
:math:`r,\ R`                          ``r_m``, ``radius_m``             OM distance and sphere radius, m
:math:`\alpha,\ \rho`                  ``alpha_rad``, ``rho_rad``        angles of the central ray and cap, rad
:math:`P`                              ``prefactor``                     geometric and angular response factor
:math:`\lambda_a,\ \lambda_b`          ``lambda_a_nm, lambda_b_nm``      wavelengths spanning the cap crossing, nm
:math:`\sigma,\ \kappa`                ``sigma_rad``, ``kappa``          spread angle (rad) and vMF concentration
:math:`t_e,\ v_g`                      ``t_emit_ns, group_speed``        emission time (ns) and photon speed (m/ns)
=====================================  ================================  ==========================================

Method
------
1. Prepare the cone band :math:`\cos\theta=1/(\beta n)` and cut the
   step into :math:`N_p=\max(1,\lceil L/\ell\rceil)` midpoint emitters.
   The band closes at :math:`\beta n_{\max}\le 1`.
2. Search the strings for candidate OMs in the cone band of each piece.
3. Obtain the central ray and cap. Reject points inside the sphere and those for
   which :math:`[\alpha-\rho,\alpha+\rho]` misses the band.
4. Invert :math:`\theta(\lambda)=\alpha\pm\rho` for the sharp crossing.
5. Sum the spectral light across the crossing, splitting at table knots.
6. At each wavelength distribute the light around :math:`t_e+r/v_g`
   into time bins, allowing for the entry depth of the sphere.
7. For a spread step, widen the search band before steps 2–3 and use the
   spread cone in the pair integral of steps 4–6.
8. Before the search, find the reach of each spread step where the
   estimated charge falls to the tolerance. Before integrating each pair,
   compare its charge bound with the tolerance.
9. Evaluate fixed chunks of steps in parallel and sum the chunks in order.

The sharp integral uses the flat-cap chord and central-ray acceptance.
The spread integral averages over the cap or uses a smeared chord.

Agreement with other code
-------------------------
``tests/test_direct_ring.py`` holds a plain numpy version of every formula of
the kernel and compares them. The light sink of lighthit-g4
(``cpp/light_sink.cpp``) computes the same ring in C++ while Geant4 makes the
steps. Two tests of lighthit-g4 compare it with
:func:`lighthit.streamed.stream_elements`, which calls :func:`order0`:

* sharp steps of a synthetic shower, to a relative 1e-11:
  ``tests/test_light.py::test_sink_equals_lighthit_and_does_not_depend_on_threads_or_blocks``;
* spread Geant4 steps, to a relative 1e-10:
  ``tests/test_light.py::test_geant4_steps_into_the_sink_equal_lighthit_on_the_written_tracks``.

Bit for bit
-----------
Sums follow a fixed order and products retain their grouping. The steps are
cut into ``Numerics.chunks`` fixed parts summed in order, so the result is
independent of the number of threads.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from ._jit import njit, prange

from ._near_ring_numba import near_pair
from ._ring_light_numba import (SMALLEST_BOUND_ANGLE_RAD, Clock, Pair, Piece, Sums, acceptance_at, add_to_bins,
                                central_ray, crossing_interval, end_piece_node, inner_piece_node, pair_prefactor,
                                sharp_ring_light)
from ._ring_strings_numba import STRING_HEIGHT_CAPACITY, candidate_oms
from ._spread_cone_numba import reach_of_spread_step, spread_pair, spread_peak_density


# ---------------------------------------------------------------------------
# Named tuples of the kernel
# ---------------------------------------------------------------------------

class Steps(NamedTuple):
    r"""Light elements for the kernel, one row per element (``N`` of them).

    The photon yield of an element per nanometre of wavelength is
    :math:`(c_0 + c_2/n(\lambda)^2)/\lambda^2`
    (:class:`lighthit.sources.SpectralLightElements`).
    """
    start_m: np.ndarray        #: start point, (N, 3), m
    direction: np.ndarray      #: unit direction :math:`\hat d`, (N, 3)
    length_m: np.ndarray       #: length :math:`L`, (N,), m
    c0: np.ndarray             #: light coefficient :math:`c_0`, (N,), nm
    c2: np.ndarray             #: light coefficient :math:`c_2`, (N,), nm
    beta: np.ndarray           #: effective velocity :math:`\beta`, (N,)
    start_ns: np.ndarray       #: time at the start, (N,), ns
    end_ns: np.ndarray         #: time at the end, (N,), ns
    sigma_rad: np.ndarray      #: transverse spread :math:`\sigma` of the direction, 0 when sharp, (N,), rad
    kappa: np.ndarray          #: vMF concentration :math:`\kappa` of the direction, 0 when sharp, (N,)


class Tables(NamedTuple):
    r"""Tables of one transport kernel (:func:`lighthit.direct_ring.ring_tables`).

    The wavelength grid is :math:`\lambda_i = \lambda_0 + i\,\Delta\lambda`.
    The light-sink plan of lighthit-g4 holds the same tables under short keys
    (:data:`lighthit.streamed.PLAN_KEYS`).
    """
    position_m: np.ndarray          #: OM centres :math:`\mathbf{y}_j`, (J, 3), m
    orientation: np.ndarray         #: OM orientations (unit vectors), (J, 3)
    area_m2: np.ndarray             #: OM effective areas :math:`A_j`, (J,), m^2
    radius_m: float                 #: radius :math:`R` of the OM spheres, m
    n_phase: np.ndarray             #: phase index :math:`n(\lambda_i)`, decreasing
    n_group: np.ndarray             #: group index :math:`n_g(\lambda_i)`
    mu_per_m: np.ndarray            #: attenuation :math:`\mu_t = \mu_a + \mu_s`, 1/m
    efficiency_g: np.ndarray        #: OM efficiency times the entry factor, :math:`\varepsilon\, g(\mu_t R)`
    lambda0_nm: float               #: first wavelength :math:`\lambda_0`, nm
    step_nm: float                  #: grid step :math:`\Delta\lambda`, nm
    knots_nm: np.ndarray            #: knots of the medium and efficiency tables inside the grid, nm
    acceptance: np.ndarray          #: acceptance :math:`a(c)` on a uniform grid of :math:`c \in [-1, 1]`
    n_phase_max: float              #: largest phase index
    n_phase_min: float              #: smallest phase index
    efficiency_over_lambda2_max: float  #: largest :math:`\varepsilon g/\lambda^2`, 1/nm^2
    mu_min_per_m: float             #: smallest :math:`\mu_t`, 1/m
    chord: np.ndarray               #: smeared chord :math:`\operatorname{chord}(x, y)` (:func:`lighthit.direct_ring.band_table`)
    chord_y0: float                 #: :math:`y` of its first row
    chord_log_step: float           #: step of :math:`\ln y` between its rows
    chord_x_over_sigmas: float      #: its columns run over :math:`|x| \in [0, 1 + x_o y]`, this is :math:`x_o`
    chord_y_max: float              #: :math:`y` of its last row
    sub_band_n_phase: np.ndarray    #: light-weighted phase index of each sub-band, (K,)
    sub_band_group_speed: np.ndarray  #: light-weighted group speed of each sub-band, (K,), m/ns
    #: :math:`L_{0k}(r) = \int_k \varepsilon g e^{-\mu_t r}/\lambda^2 d\lambda` on
    #: :math:`r = m\,\Delta r`, (M, K + 1), the last column the sum over the sub-bands
    sub_band_light0: np.ndarray
    sub_band_light2: np.ndarray     #: :math:`L_{2k}(r)`, the same with :math:`1/n^2` inside, (M, K)
    sub_band_dr_m: float            #: :math:`\Delta r`, m
    string_x_m: np.ndarray          #: x of the line of each string, (S,), m
    string_y_m: np.ndarray          #: y of the line of each string, (S,), m
    string_offset_m: np.ndarray     #: largest horizontal offset of an OM from its string line, (S,), m
    string_start: np.ndarray        #: first entry of each string in ``om_order``, (S,)
    string_count: np.ndarray        #: number of OMs of each string, (S,)
    om_order: np.ndarray            #: OM indices string by string, by height
    om_z_m: np.ndarray              #: heights of the OMs in ``om_order``, m


class Numerics(NamedTuple):
    """Quadrature nodes and numbers of :class:`lighthit.direct_ring.RingConfig`.

    Nodes and weights are Gauss-Legendre on :math:`[-1, 1]`.
    :func:`lighthit.direct_ring.ring_numerics` maps the orders and
    settings from :class:`lighthit.direct_ring.RingConfig`.
    """
    end_nodes: np.ndarray            #: nodes of the two end pieces of the wavelength interval
    end_weights: np.ndarray          #: weights for ``end_nodes``
    inner_nodes: np.ndarray          #: nodes of the inner pieces
    inner_weights: np.ndarray        #: weights for ``inner_nodes``
    piece_m: float                   #: longest piece of a step, m
    pair_tolerance_pe: float         #: pairs whose bound is below it are skipped, pe
    spread_switch: float             #: :math:`y = \sigma/\rho` from which the wide cap rule is used
    spread_sigmas: float             #: widening of the cone band for a spread direction, in :math:`\sigma`
    spread_nodes: np.ndarray         #: nodes of the wavelength pieces of a partial band
    spread_weights: np.ndarray       #: weights for ``spread_nodes``
    band_sigma_rad: float            #: widest :math:`\sigma` of the narrow (chord-table) case, rad
    wide_cap_nodes: np.ndarray       #: cap nodes in :math:`u = a^2/\rho^2` for the widest-spread rule
    wide_cap_weights: np.ndarray     #: weights for ``wide_cap_nodes``
    mid_cap_nodes: np.ndarray        #: cap nodes for ``cap_mid_y`` :math:`\le y <` ``spread_switch``
    mid_cap_weights: np.ndarray      #: weights for ``mid_cap_nodes``
    narrow_cap_nodes: np.ndarray     #: cap nodes for :math:`y <` ``cap_mid_y``
    narrow_cap_weights: np.ndarray   #: weights for ``narrow_cap_nodes``
    spread_peak_margin: float        #: factor on the sampled peak of the spread cone
    spread_shared_ratio: float       #: share one angular factor if sigma / full cone-band width exceeds this
    cap_mid_y: float                  #: use the narrow cap rule below this dimensionless sigma / rho
    chunks: int                      #: fixed parts of the step range, summed in order
    near_radii: float                #: a pair closer than this many sphere radii is taken ray by ray
    near_nodes: np.ndarray           #: nodes over the arc of a cone inside the sphere, near pairs
    near_weights: np.ndarray         #: weights for ``near_nodes``
    near_polar_nodes: np.ndarray     #: nodes over the polar angle of a widely spread cone, near pairs
    near_polar_weights: np.ndarray   #: weights for ``near_polar_nodes``


class RingSums(NamedTuple):
    """What :func:`order0` returns."""
    charge_pe: np.ndarray         #: charge of every OM, (J,), pe
    bins_pe: np.ndarray           #: the charge in the time bins, (J, bins), pe
    skipped_bound_pe: np.ndarray  #: sum of the bounds of the skipped pairs of every OM, (J,), pe
    pairs: int                    #: pairs (piece, OM) evaluated
    om_tests: int                 #: candidate OMs tested


class Work(NamedTuple):
    """Work arrays of one chunk of steps (:func:`work_arrays`)."""
    candidates: np.ndarray   #: candidate OMs of a piece, (J,)
    heights: np.ndarray      #: height bounds and roots of the string search, (STRING_HEIGHT_CAPACITY,)
    breaks: np.ndarray       #: wavelength breaks, (knots + SPREAD_BREAK_CAPACITY,)
    point: np.ndarray        #: emission point of a piece, (3,), m
    acceptance_max: float    #: largest acceptance
    area_max: float          #: largest effective area, m^2


class Counts(NamedTuple):
    """Work done on a range of steps (:func:`ring_of_steps`)."""
    pairs: int               #: pairs (piece, OM) evaluated
    om_tests: int            #: candidate OMs tested


class _ConeBand(NamedTuple):
    """Angular limits and peak density used to search for OMs."""
    theta_min_rad: float
    theta_max_rad: float
    peak_density: float


class _StepPieces(NamedTuple):
    """Length, duration and spectral coefficients of each equal piece."""
    count: int
    length_m: float
    duration_ns: float
    w0: float
    w2: float


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

#: Both integration endpoints, both sharp-chord edges of the spread integral,
#: and two spare slots. See lighthit._spread_cone_numba.spread_pair_per_wavelength.
SPREAD_BREAK_CAPACITY = 2 + 2 + 2


# ---------------------------------------------------------------------------
# Steps 4-6 and 8 of one pair (piece, OM) of a sharp step
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def sharp_pair(pair: Pair, piece: Piece, tables: Tables, clock: Clock, numerics: Numerics, sums: Sums) -> int:
    r"""Charge and bins of one piece of a sharp step at one OM (steps 4-6, 8).

    4. The cone crosses the cap where :math:`|\theta(\lambda) - \alpha| < \rho`;
       with :math:`n` decreasing, :math:`\theta` decreases with
       :math:`\lambda`, so the interval is
       :math:`[\lambda_a, \lambda_b] = [\lambda(\theta = \alpha + \rho),\ \lambda(\theta = \alpha - \rho)]`.

    8. The pair is skipped, its bound added to ``sums.skipped``, when

       .. math::
           \frac{P\, \rho\, w_0 \max(\varepsilon g/\lambda^2)\, e^{-\mu_{min} r}}
                {\sin\max(\theta_{\min},\theta_{\mathrm{floor}})}\, (\lambda_b - \lambda_a)

       is below the tolerance (chord :math:`\le \rho`,
       :math:`w_0 + w_2/n^2 \le w_0` as :math:`w_2 \le 0`).
       When :math:`\beta n_{\min}\le 1`, :math:`\theta_{\min}=0` and
       :math:`1/\sin\theta_{\min}` diverges. The implemented estimate
       uses :math:`\theta_{\mathrm{floor}}` = ``SMALLEST_BOUND_ANGLE_RAD``
       in that limit.

    5. Over the interval, with prefactor :math:`P`,

       .. math::
           Q = P \int_{\lambda_a}^{\lambda_b}
               \frac{w_0+w_2/n^2}{\lambda^2}\,\varepsilon g\, e^{-\mu_t r}
               \sqrt{\frac{\rho^2-(\theta-\alpha)^2}{1-\cos^2\theta}}\;d\lambda .

       :func:`sharp_ring_light` evaluates the integrand on each Gauss-Legendre
       piece between table knots. :func:`end_piece_node` maps the two end
       pieces with a cosine substitution to smooth the square-root edge.
       :func:`inner_piece_node` maps the inner pieces linearly.
    6. Each wavelength goes to the bins at :math:`t_e + r/v_g(\lambda)`
       (:func:`add_to_bins`).

    Parameters
    ----------
    pair : Pair
        The OM, :math:`r`, :math:`\alpha`, :math:`\rho` and the prefactor :math:`P`.
    piece : Piece
        The point emitter.
    tables : Tables
        Tables of the kernel (:func:`lighthit.direct_ring.ring_tables`).
    clock : Clock
        Origins and bins.
    numerics : Numerics
        Settings (:func:`lighthit.direct_ring.ring_numerics`).
    sums : Sums
        Charge, bins and skipped bounds, changed in place.

    Returns
    -------
    int
        1 when the pair was evaluated, 0 when the cone misses the cap or the
        pair was skipped by its bound. Against a numpy version of the
        formula in ``test_sharp_ring_against_numpy``.

    Example
    -------
    One piece of the step of :func:`lighthit.direct_ring.direct_ring` at its OM 10 m away.
    The coefficients :math:`w_0=-w_2=10^4` nm give the spectrum of a
    :math:`\beta=1` piece as in :func:`lighthit.direct_ring.example_step`.
    The whole 350–610 nm band fits in the cap. Using its midpoint for the
    integrand gives :math:`P\simeq A/(\pi^2R^2)\simeq 0.33` and
    :math:`w_0(1-1/n^2)\varepsilon e^{-0.05r}\rho/(\lambda^2\sin\theta)
    \simeq 9\times10^{-5}` per nm, hence a charge of about 0.008 pe.

    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_numerics, ring_tables
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> r_m, alpha = np.hypot(6.65, 7.47), np.arctan2(6.65, 7.47)
    >>> rho = np.arcsin(tables.radius_m / r_m)
    >>> pair = Pair(om=0, r_m=r_m, alpha_rad=alpha, rho_rad=rho, prefactor=pair_prefactor(
    ...     area_m2=0.15, acceptance=1.0, r_m=r_m, rho_rad=rho, radius_m=tables.radius_m))
    >>> piece = Piece(beta=1.0, theta_min=np.arccos(1 / 1.33), sigma_rad=0.0, kappa=0.0, peak_density=0.0,
    ...               w0=1e4, w2=-1e4, t_emit_ns=0.0)
    >>> sharp_pair(pair=pair, piece=piece, tables=tables, clock=clock, numerics=ring_numerics(RingConfig()), sums=sums)
    1
    >>> round(float(sums.charge[0]), 6)
    0.008454
    """
    # 4. Wavelengths whose cone crosses the cap.
    interval = crossing_interval(n_table=tables.n_phase, lambda0_nm=tables.lambda0_nm, step_nm=tables.step_nm,
                                 alpha_rad=pair.alpha_rad, rho_rad=pair.rho_rad, beta=piece.beta)
    if interval.lambda_b_nm <= interval.lambda_a_nm:
        return 0

    # 8. Screen out pairs below the charge tolerance.
    if numerics.pair_tolerance_pe > 0.0:
        bound_pe = _sharp_pair_bound(pair=pair, piece=piece, tables=tables,
                                     span_nm=interval.lambda_b_nm - interval.lambda_a_nm)
        if bound_pe < numerics.pair_tolerance_pe:
            sums.skipped[pair.om] += bound_pe
            return 0

    # 5–6. Integrate the spectrum and distribute it in time.
    charge_pe = _sharp_ring_over_wavelength(
        pair=pair, piece=piece, lambda_a_nm=interval.lambda_a_nm, lambda_b_nm=interval.lambda_b_nm,
        tables=tables, clock=clock, numerics=numerics, bins=sums.bins)
    sums.charge[pair.om] += charge_pe
    return 1


@njit(cache=True, nogil=True, inline="always")
def _sharp_pair_bound(pair: Pair, piece: Piece, tables: Tables, span_nm: float) -> float:
    """Charge bound with the cone-angle floor of step 8."""
    return (pair.prefactor * pair.rho_rad * piece.w0 * tables.efficiency_over_lambda2_max
            * np.exp(-tables.mu_min_per_m * pair.r_m)
            / np.sin(max(piece.theta_min, SMALLEST_BOUND_ANGLE_RAD)) * span_nm)


@njit(cache=True, nogil=True, inline="always")
def _sharp_ring_over_wavelength(pair: Pair, piece: Piece, lambda_a_nm: float, lambda_b_nm: float,
                                tables: Tables, clock: Clock, numerics: Numerics, bins: np.ndarray) -> float:
    """Integrate the sharp-ring spectrum between knots and fill the bins (steps 5–6)."""
    total_pe = 0.0
    low_nm = lambda_a_nm
    knots_nm = tables.knots_nm
    next_knot = 0
    while next_knot < len(knots_nm) and knots_nm[next_knot] <= lambda_a_nm:
        next_knot += 1
    # 5. Pieces between successive knots or ends of the crossing interval.
    while low_nm < lambda_b_nm:
        high_nm = lambda_b_nm
        if next_knot < len(knots_nm) and knots_nm[next_knot] < lambda_b_nm:
            high_nm = knots_nm[next_knot]
            next_knot += 1
        span_nm = high_nm - low_nm
        end_piece = low_nm == lambda_a_nm or high_nm == lambda_b_nm
        node_count = len(numerics.end_nodes) if end_piece else len(numerics.inner_nodes)
        for k in range(node_count):
            if end_piece:
                node = end_piece_node(low_nm=low_nm, span_nm=span_nm, x=numerics.end_nodes[k],
                                      weight=numerics.end_weights[k])
            else:
                node = inner_piece_node(low_nm=low_nm, span_nm=span_nm, x=numerics.inner_nodes[k],
                                        weight=numerics.inner_weights[k])
            spectral_light = sharp_ring_light(lambda_nm=node.lambda_nm, r_m=pair.r_m, alpha_rad=pair.alpha_rad,
                                              rho_rad=pair.rho_rad, beta=piece.beta, w0=piece.w0, w2=piece.w2,
                                              tables=tables)
            if not spectral_light.crosses:
                continue
            charge_pe = spectral_light.light * node.weight * pair.prefactor
            total_pe += charge_pe
            # 6. Place this wavelength's charge at its arrival time.
            add_to_bins(bins=bins, j=pair.om, light=charge_pe, t_emit_ns=piece.t_emit_ns, r_m=pair.r_m,
                        group_speed=spectral_light.group_speed, radius_m=tables.radius_m, clock=clock)
        low_nm = high_nm
    return total_pe


# ---------------------------------------------------------------------------
# Steps 1-9: all steps
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def _cone_band(beta: float, n_phase_min: float, n_phase_max: float) -> _ConeBand:
    r"""Sharp band :math:`\cos\theta=1/(\beta n)` of a radiating step (step 1)."""
    theta_max_rad = np.arccos(1.0 / (beta * n_phase_max))
    theta_min_rad = np.arccos(min(1.0 / (beta * n_phase_min), 1.0))
    return _ConeBand(theta_min_rad=theta_min_rad, theta_max_rad=theta_max_rad, peak_density=0.0)


@njit(cache=True, nogil=True, inline="always")
def _step_pieces(i: int, steps: Steps, piece_m: float) -> _StepPieces:
    r"""Split length, duration and light across :math:`N_p=\max(1,\lceil L/\ell\rceil)` pieces."""
    count = max(1, int(np.ceil(steps.length_m[i] / piece_m)))
    return _StepPieces(count=count, length_m=steps.length_m[i] / count,
                       duration_ns=(steps.end_ns[i] - steps.start_ns[i]) / count,
                       w0=steps.c0[i] / count, w2=steps.c2[i] / count)


@njit(cache=True, nogil=True, inline="always")
def _piece_at_midpoint(i: int, p: int, steps: Steps, pieces: _StepPieces, band: _ConeBand, kappa: float,
                       point_m: np.ndarray) -> Piece:
    r"""Prepare the point emitter at fraction :math:`(p+1/2)/N_p` of the step."""
    direction = steps.direction[i]
    midpoint_m = (p + 0.5) * pieces.length_m
    for k in range(3):
        point_m[k] = steps.start_m[i, k] + midpoint_m * direction[k]
    return Piece(beta=steps.beta[i], theta_min=band.theta_min_rad, sigma_rad=steps.sigma_rad[i], kappa=kappa,
                 peak_density=band.peak_density, w0=pieces.w0, w2=pieces.w2,
                 t_emit_ns=steps.start_ns[i] + (p + 0.5) * pieces.duration_ns)


@njit(cache=True, nogil=True, inline="always")
def _spread_band(band: _ConeBand, sigma_rad: float, kappa: float, numerics: Numerics) -> _ConeBand:
    r"""Widen the sharp band by :math:`s\sigma` on both sides (step 7)."""
    peak_density = spread_peak_density(kappa=kappa, sigma=sigma_rad,
                                       theta_mid=0.5 * (band.theta_min_rad + band.theta_max_rad),
                                       peak_margin=numerics.spread_peak_margin)
    return _ConeBand(theta_min_rad=max(band.theta_min_rad - numerics.spread_sigmas * sigma_rad, 0.0),
                     theta_max_rad=min(band.theta_max_rad + numerics.spread_sigmas * sigma_rad, np.pi),
                     peak_density=peak_density)


@njit(cache=True, nogil=True, inline="always")
def _spread_step_reach(c0: float, count: int, peak_density: float, tables: Tables, numerics: Numerics,
                       work: Work) -> float:
    """Reach where the spread charge estimate falls to the tolerance (step 8)."""
    if numerics.pair_tolerance_pe > 0.0:
        # A_max a_max p_peak c0 / N_p, multiplied before dividing by N_p.
        charge_scale = work.area_max * work.acceptance_max * peak_density * c0 / count
        return reach_of_spread_step(scale=charge_scale, radius_m=tables.radius_m, sub_light=tables.sub_band_light0,
                                    dr_m=tables.sub_band_dr_m, pair_tolerance_pe=numerics.pair_tolerance_pe)
    return np.inf


@njit(cache=True, nogil=True, inline="always")
def _pair_at_om(j: int, point_m: np.ndarray, direction: np.ndarray, band: _ConeBand, tables: Tables) -> Pair | None:
    r"""Pair geometry and response, provided the cap overlaps the band (step 3).

    The central ray gives the distance :math:`r`, its angle :math:`\alpha`
    to the step, the cap half-angle :math:`\rho`, and the acceptance cosine
    between the ray and the negative OM orientation.
    """
    radius_m = tables.radius_m
    ray = central_ray(centre_m=tables.position_m[j], point_m=point_m, direction=direction,
                      orientation=tables.orientation[j], radius_m=radius_m)
    if ray.r_m <= radius_m:
        return None
    if ray.alpha_rad + ray.rho_rad < band.theta_min_rad or ray.alpha_rad - ray.rho_rad > band.theta_max_rad:
        return None
    prefactor = pair_prefactor(area_m2=tables.area_m2[j], acceptance=acceptance_at(tables.acceptance, ray.cosine),
                               r_m=ray.r_m, rho_rad=ray.rho_rad, radius_m=radius_m)
    return Pair(om=j, r_m=ray.r_m, alpha_rad=ray.alpha_rad, rho_rad=ray.rho_rad, prefactor=prefactor)


@njit(cache=True, nogil=True, inline="always")
def _ring_of_piece(piece: Piece, direction: np.ndarray, band: _ConeBand, r_cut_m: float, spread: bool,
                   tables: Tables, clock: Clock, numerics: Numerics, sums: Sums, work: Work) -> Counts:
    """Search, test and integrate the candidate pairs of one piece (steps 2–8)."""
    # 2. Search the strings.
    found = candidate_oms(point_m=work.point, direction=direction, theta_min=band.theta_min_rad,
                          theta_max=band.theta_max_rad, radius_m=tables.radius_m, tables=tables,
                          candidates=work.candidates, heights=work.heights, r_cut_m=r_cut_m)
    pairs = 0
    for i in range(found):
        # 3. Test the central ray and cap.
        pair = _pair_at_om(j=work.candidates[i], point_m=work.point, direction=direction, band=band, tables=tables)
        if pair is None:
            continue

        # 4–8. Integrate the ring and fill the bins; close to the sphere, ray by ray.
        if pair.r_m < numerics.near_radii * tables.radius_m:
            pairs += near_pair(pair=pair, piece=piece, point_m=work.point, direction=direction, tables=tables,
                               clock=clock, numerics=numerics, sums=sums)
        elif spread:
            pairs += spread_pair(pair=pair, piece=piece, tables=tables, clock=clock, numerics=numerics,
                                 breaks=work.breaks, sums=sums)
        else:
            pairs += sharp_pair(pair=pair, piece=piece, tables=tables, clock=clock, numerics=numerics, sums=sums)
    return Counts(pairs=pairs, om_tests=found)


@njit(cache=True, nogil=True, inline="always")
def ring_of_step(i: int, spread: bool, steps: Steps, tables: Tables, clock: Clock, numerics: Numerics, sums: Sums,
                 work: Work) -> Counts:
    r"""Direct ring of step ``i`` added to ``sums`` (steps 1-8).

    Compiled twice, for a sharp and for a spread step
    (:func:`ring_of_sharp_step`, :func:`ring_of_spread_step`): with
    ``spread`` a constant each copy holds only its own branch.

    Method
    ------
    1. At :math:`\beta n_{\max}\le1` there is no ring. Otherwise the
       two phase-index extremes give the cone band through
       :math:`\cos\theta=1/(\beta n)`, with
       :math:`\theta_{\min}=0` when :math:`\beta n_{\min}\le1`.
       Divide into :math:`N_p=\max(1,\lceil L/\ell\rceil)` pieces.

    7. For a spread step, widen the band by :math:`s\sigma` at each
       edge (:math:`s` is ``spread_sigmas``) and clip to :math:`[0,\pi]`.
    8. The spread reach solves :math:`(A_{\max} a_{\max} p_{\max} c_0/N_p)
       \operatorname{cap\_light}(r) = \mathrm{tolerance}` at the distance-table
       resolution. A sharp step or a zero tolerance leaves the reach infinite.

    1. Emit piece :math:`p` at :math:`\mathbf{x}_s+(p+1/2)(L/N_p)\hat d`
       and :math:`t_s+(p+1/2)(t_f-t_s)/N_p` with weights
       :math:`w_{0,2}=c_{0,2}/N_p`; a zero-length step is one point.

    2–8. Search the strings, reject near-field OMs and caps outside the band,
       then integrate and bin the sharp or spread cone at each surviving pair.

    Parameters
    ----------
    i : int
        The step.
    spread : bool
        The step has a direction spread (:math:`\sigma > 0`).
    steps : Steps
        The steps (:func:`lighthit.direct_ring.ring_steps`).
    tables : Tables
        Tables of the kernel (:func:`lighthit.direct_ring.ring_tables`).
    clock : Clock
        Origins and bins.
    numerics : Numerics
        Settings (:func:`lighthit.direct_ring.ring_numerics`).
    sums : Sums
        Changed in place.
    work : Work
        Work arrays and the largest area and acceptance of the OMs.

    Returns
    -------
    Counts
        Pairs evaluated and OMs tested.

    Example
    -------
    >>> from lighthit.direct_ring import (RingConfig, example_kernel, example_step, ring_numerics, ring_steps,
    ...                                   ring_tables)
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> ring_of_step(i=0, spread=False, steps=ring_steps(example_step()), tables=tables, clock=clock,
    ...              numerics=ring_numerics(RingConfig()), sums=sums, work=work_arrays(tables))
    Counts(pairs=1, om_tests=1)
    >>> round(float(sums.charge[0]), 6)
    0.008456
    """
    # 1. Cherenkov threshold, sharp cone band and equal pieces.
    beta = steps.beta[i]
    if beta * tables.n_phase_max <= 1.0:
        return Counts(pairs=0, om_tests=0)
    band = _cone_band(beta=beta, n_phase_min=tables.n_phase_min, n_phase_max=tables.n_phase_max)
    pieces = _step_pieces(i=i, steps=steps, piece_m=numerics.piece_m)

    kappa = 0.0
    r_cut_m = np.inf
    if spread:
        # 7. Angular broadening of the search band.
        kappa = steps.kappa[i]
        band = _spread_band(band=band, sigma_rad=steps.sigma_rad[i], kappa=kappa, numerics=numerics)
        # 8. Distance limit for candidate OMs.
        r_cut_m = _spread_step_reach(c0=steps.c0[i], count=pieces.count, peak_density=band.peak_density,
                                     tables=tables, numerics=numerics, work=work)

    pairs = 0
    tested = 0
    direction = steps.direction[i]
    for p in range(pieces.count):
        # 1. Emit from the midpoint of the piece.
        piece = _piece_at_midpoint(i=i, p=p, steps=steps, pieces=pieces, band=band, kappa=kappa, point_m=work.point)
        # 2–8. Search for OMs and integrate each passing pair.
        done = _ring_of_piece(piece=piece, direction=direction, band=band, r_cut_m=r_cut_m, spread=spread,
                              tables=tables, clock=clock, numerics=numerics, sums=sums, work=work)
        pairs += done.pairs
        tested += done.om_tests
    return Counts(pairs=pairs, om_tests=tested)


@njit(cache=True, nogil=True)
def ring_of_sharp_step(i: int, steps: Steps, tables: Tables, clock: Clock, numerics: Numerics, sums: Sums,
                       work: Work) -> Counts:
    r""":func:`ring_of_step` of a sharp step (:math:`\sigma = 0`): :class:`Counts`.

    Parameters
    ----------
    i, steps, tables, clock, numerics, sums, work
        As :func:`ring_of_step`.

    Returns
    -------
    Counts
        Pairs evaluated and OMs tested.

    Example
    -------
    >>> from lighthit.direct_ring import (RingConfig, example_kernel, example_step, ring_numerics, ring_steps,
    ...                                   ring_tables)
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> ring_of_sharp_step(i=0, steps=ring_steps(example_step()), tables=tables, clock=clock,
    ...                    numerics=ring_numerics(RingConfig()), sums=sums, work=work_arrays(tables))
    Counts(pairs=1, om_tests=1)
    """
    return ring_of_step(i=i, spread=False, steps=steps, tables=tables, clock=clock, numerics=numerics, sums=sums,
                        work=work)


@njit(cache=True, nogil=True)
def ring_of_spread_step(i: int, steps: Steps, tables: Tables, clock: Clock, numerics: Numerics, sums: Sums,
                        work: Work) -> Counts:
    r""":func:`ring_of_step` of a step with a direction spread (:math:`\sigma > 0`): :class:`Counts`.

    Parameters
    ----------
    i, steps, tables, clock, numerics, sums, work
        As :func:`ring_of_step`.

    Returns
    -------
    Counts
        Pairs evaluated and OMs tested.

    Example
    -------
    >>> from lighthit.direct_ring import (RingConfig, example_kernel, example_step, ring_numerics, ring_steps,
    ...                                   ring_tables)
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> ring_of_spread_step(i=0, steps=ring_steps(example_step(kappa=1e5)), tables=tables, clock=clock,
    ...                     numerics=ring_numerics(RingConfig()), sums=sums, work=work_arrays(tables))
    Counts(pairs=1, om_tests=1)
    """
    return ring_of_step(i=i, spread=True, steps=steps, tables=tables, clock=clock, numerics=numerics, sums=sums,
                        work=work)


@njit(cache=True, nogil=True)
def work_arrays(tables: Tables) -> Work:
    """Work arrays of one chunk of steps: :class:`Work`.

    Parameters
    ----------
    tables : Tables
        Tables of the kernel.

    Returns
    -------
    Work
        Room for the candidate OMs, the roots of the string search, the
        breaks of a wavelength interval and the emission point; the largest
        area and acceptance of the OMs (the reach of a spread step, step 8).

    Example
    -------
    >>> from lighthit.direct_ring import RingConfig, example_kernel, ring_tables
    >>> work = work_arrays(ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig()))
    >>> len(work.candidates), round(work.area_max, 2)
    (1, 0.15)
    """
    return Work(candidates=np.empty(tables.position_m.shape[0], np.int64), heights=np.empty(STRING_HEIGHT_CAPACITY),
                breaks=np.empty(len(tables.knots_nm) + SPREAD_BREAK_CAPACITY), point=np.empty(3),
                acceptance_max=tables.acceptance.max(), area_max=tables.area_m2.max())


@njit(cache=True, nogil=True)
def ring_of_steps(first: int, last: int, steps: Steps, tables: Tables, clock: Clock, numerics: Numerics,
                  sums: Sums) -> Counts:
    """Direct ring of the steps ``first .. last - 1`` added to ``sums`` (steps 1-8).

    Parameters
    ----------
    first, last : int
        The steps.
    steps : Steps
        The steps (:func:`lighthit.direct_ring.ring_steps`).
    tables : Tables
        Tables of the kernel (:func:`lighthit.direct_ring.ring_tables`).
    clock : Clock
        Origins and bins.
    numerics : Numerics
        Settings (:func:`lighthit.direct_ring.ring_numerics`).
    sums : Sums
        Changed in place.

    Returns
    -------
    Counts
        Pairs evaluated and OMs tested.

    Example
    -------
    >>> from lighthit.direct_ring import (RingConfig, example_kernel, example_step, ring_numerics, ring_steps,
    ...                                   ring_tables)
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = Sums(charge=np.zeros(1), bins=np.zeros((1, 99)), skipped=np.zeros(1))
    >>> ring_of_steps(first=0, last=1, steps=ring_steps(example_step()), tables=tables, clock=clock,
    ...               numerics=ring_numerics(RingConfig()), sums=sums)
    Counts(pairs=1, om_tests=1)
    >>> round(float(sums.charge[0]), 6)
    0.008456
    """
    work = work_arrays(tables)
    pairs = 0
    tested = 0
    for i in range(first, last):
        if steps.sigma_rad[i] > 0.0:
            done = ring_of_spread_step(i=i, steps=steps, tables=tables, clock=clock, numerics=numerics, sums=sums,
                                       work=work)
        else:
            done = ring_of_sharp_step(i=i, steps=steps, tables=tables, clock=clock, numerics=numerics, sums=sums,
                                      work=work)
        pairs += done.pairs
        tested += done.om_tests
    return Counts(pairs=pairs, om_tests=tested)


@njit(cache=True, nogil=True, parallel=True)
def order0(steps: Steps, tables: Tables, clock: Clock, numerics: Numerics) -> RingSums:
    """Direct ring of all ``steps`` at all OMs (step 9): :class:`RingSums`.

    The steps are cut into ``numerics.chunks`` fixed parts; each part fills
    its own arrays (in parallel), and the parts are summed in their order, so
    the result does not depend on the number of threads.

    Run time on one thread of an Apple M4 Pro: 3.10 s for the 100,662 steps
    of a Geant4 electron of 100 GeV with their direction spread at the 288
    OMs of a cluster (10.5 million pairs), 0.20 s for the same steps sharp
    (``NUMBA_NUM_THREADS=1 python scripts/direct_ring_timing.py 100``).

    Parameters
    ----------
    steps : Steps
        The steps (:func:`lighthit.direct_ring.ring_steps`).
    tables : Tables
        Tables of the kernel (:func:`lighthit.direct_ring.ring_tables`).
    clock : Clock
        Origins and bins.
    numerics : Numerics
        Settings (:func:`lighthit.direct_ring.ring_numerics`).

    Returns
    -------
    RingSums
        Charge, bins and skipped bounds of every OM; pairs and OM tests.

    Example
    -------
    >>> from lighthit.direct_ring import (RingConfig, example_kernel, example_step, ring_numerics, ring_steps,
    ...                                   ring_tables)
    >>> tables = ring_tables(example_kernel([[6.65, 0., 7.47]]), RingConfig())
    >>> clock = Clock(origin_ns=np.zeros(1), first_edge_ns=0.0, bin_width_ns=1.0, bins=99)
    >>> sums = order0(steps=ring_steps(example_step()), tables=tables, clock=clock,
    ...               numerics=ring_numerics(RingConfig()))
    >>> round(float(sums.charge_pe[0]), 6), int(sums.pairs)
    (0.008456, 1)
    """
    # 9. Fixed chunks own their partial sums.
    n_om = tables.position_m.shape[0]
    n_steps = steps.start_m.shape[0]
    n_bins = clock.bins
    chunks = max(1, min(numerics.chunks, n_steps))
    charge_of_chunk = np.zeros((chunks, n_om))
    bins_of_chunk = np.zeros((chunks, n_om, n_bins))
    skipped_of_chunk = np.zeros((chunks, n_om))
    pairs_of_chunk = np.zeros(chunks, np.int64)
    om_tests_of_chunk = np.zeros(chunks, np.int64)
    for chunk in prange(chunks):
        first = chunk * n_steps // chunks
        last = (chunk + 1) * n_steps // chunks
        sums = Sums(charge=charge_of_chunk[chunk], bins=bins_of_chunk[chunk], skipped=skipped_of_chunk[chunk])
        done = ring_of_steps(first=first, last=last, steps=steps, tables=tables, clock=clock, numerics=numerics,
                             sums=sums)
        pairs_of_chunk[chunk] = done.pairs
        om_tests_of_chunk[chunk] = done.om_tests

    # 9. Reduce in chunk order.
    charge = np.zeros(n_om)
    bins = np.zeros((n_om, n_bins))
    skipped = np.zeros(n_om)
    for chunk in range(chunks):
        charge += charge_of_chunk[chunk]
        bins += bins_of_chunk[chunk]
        skipped += skipped_of_chunk[chunk]
    return RingSums(charge_pe=charge, bins_pe=bins, skipped_bound_pe=skipped, pairs=pairs_of_chunk.sum(),
                    om_tests=om_tests_of_chunk.sum())
