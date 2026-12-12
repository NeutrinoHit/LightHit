r"""Numba kernel of the direct ring: the loops over steps, OMs and wavelengths.

The method, the notation and the derivations are in the docstring of
:mod:`lighthit.direct_ring`; every function here names the step of that
method it computes and repeats its formula. The kernel :func:`order0` takes
four named tuples:

* :class:`Steps`: the light elements and their direction spread;
* :class:`Tables`: medium, OM, chord, sub-band and string tables of one
  transport kernel (:func:`lighthit.direct_ring.ring_tables`);
* :class:`Clock`: the time origin of every OM and the uniform bins;
* :class:`Numerics`: the quadrature nodes and the numbers of
  :class:`lighthit.direct_ring.RingConfig` (:func:`lighthit.direct_ring.ring_numerics`).

The kernel is in four modules:

* :mod:`lighthit._ring_light_numba`: the wavelength grid, the cap, the
  light of one wavelength and the time bins (steps 3-6);
* :mod:`lighthit._ring_strings_numba`: the candidate OMs (step 2);
* :mod:`lighthit._spread_cone_numba`: the cone of a spread direction
  (steps 7 and 8 of a spread step);
* this module: the sharp pair, the loop over the steps and the sums
  (steps 1, 4-6, 8 and 9).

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
The order of the floating-point operations is that of the measured route
(the golden outputs of the rewrite): sums run in the same order and products
keep their grouping. The steps are cut into ``Numerics.chunks`` fixed parts
summed in order, so the result does not depend on the number of threads.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit, prange

from ._ring_light_numba import (SMALLEST_BOUND_ANGLE_RAD, Clock, Pair, Piece, Sums, acceptance_at, add_to_bins,
                                central_ray, crossing_interval, end_piece_node, inner_piece_node, pair_prefactor,
                                sharp_ring_light)
from ._ring_strings_numba import candidate_oms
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
    chord: np.ndarray               #: chord table :math:`c(x, y)` (:func:`lighthit.direct_ring.band_table`)
    chord_y0: float                 #: :math:`y` of its first row
    chord_log_step: float           #: step of :math:`\ln y` between its rows
    chord_x_over_sigmas: float      #: its columns run over :math:`|x| \in [0, 1 + x_o y]`, this is :math:`x_o`
    chord_y_max: float              #: :math:`y` of its last row
    sub_band_n_phase: np.ndarray    #: light-weighted phase index of each sub-band, (K,)
    sub_band_group_speed: np.ndarray  #: light-weighted group speed of each sub-band, (K,), m/ns
    #: :math:`L_{0k}(r) = \int_k \varepsilon g e^{-\mu_t r}/\lambda^2 d\lambda` on
    #: :math:`r = m\,\Delta r`, (K + 1, M), the last row the sum over the sub-bands
    sub_band_light0: np.ndarray
    sub_band_light2: np.ndarray     #: :math:`L_{2k}(r)`, the same with :math:`1/n^2` inside, (K, M)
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
    """
    end_nodes: np.ndarray            #: nodes of the two end pieces of the wavelength interval
    end_weights: np.ndarray
    inner_nodes: np.ndarray          #: nodes of the inner pieces
    inner_weights: np.ndarray
    piece_m: float                   #: longest piece of a step, m
    pair_tolerance_pe: float         #: pairs whose bound is below it are skipped, pe
    spread_switch: float             #: :math:`y = \sigma/\rho` from which the cap centre alone is used
    spread_sigmas: float             #: widening of the cone band for a spread direction, in :math:`\sigma`
    spread_nodes: np.ndarray         #: nodes of the wavelength pieces of a partial band
    spread_weights: np.ndarray
    band_sigma_rad: float            #: widest :math:`\sigma` of the narrow (chord-table) case, rad
    wide_cap_nodes: np.ndarray       #: cap nodes in :math:`u = a^2/\rho^2` for :math:`y \ge` ``spread_switch``
    wide_cap_weights: np.ndarray
    mid_cap_nodes: np.ndarray        #: cap nodes for ``cap_mid_y`` :math:`\le y <` ``spread_switch``
    mid_cap_weights: np.ndarray
    narrow_cap_nodes: np.ndarray     #: cap nodes for :math:`y <` ``cap_mid_y``
    narrow_cap_weights: np.ndarray
    spread_peak_margin: float        #: factor on the sampled peak of the spread cone
    spread_shared_ratio: float       #: one angular factor for all sub-bands above this :math:`\sigma`/band
    cap_mid_y: float
    chunks: int                      #: fixed parts of the step range, summed in order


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
    heights: np.ndarray      #: roots of the string search, (6,)
    breaks: np.ndarray       #: breaks of a wavelength interval, (knots + 6,)
    point: np.ndarray        #: emission point of a piece, (3,), m
    acceptance_max: float    #: largest acceptance
    area_max: float          #: largest effective area, m^2


class Counts(NamedTuple):
    """Work done on a range of steps (:func:`ring_of_steps`)."""
    pairs: int               #: pairs (piece, OM) evaluated
    om_tests: int            #: candidate OMs tested


# ---------------------------------------------------------------------------
# Numbers
# ---------------------------------------------------------------------------

#: An emission point closer to an OM centre than this many radii is inside the
#: sphere (near field); it gives no direct light to that OM.
INSIDE_SPHERE_RATIO = 1.0001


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
           P\, \rho\, w_0 \max\frac{\varepsilon g}{\lambda^2}\, e^{-\mu_{min} r}\,
           \frac{\lambda_b - \lambda_a}{\sin\theta_{min}}

       is below the tolerance (chord :math:`\le \rho`,
       :math:`w_0 + w_2/n^2 \le w_0` as :math:`w_2 \le 0`).
    5. Over the interval, cut at the knots of the tables,
       :math:`Q = P \int d\lambda` :func:`sharp_ring_light`, :math:`P` the
       prefactor; :func:`end_piece_node` on the two end pieces,
       :func:`inner_piece_node` inside.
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
    One piece of the step of :func:`lighthit.direct_ring.direct_ring` at its OM 10 m away:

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
    j, r_m, alpha, rho, prefactor = pair
    beta, w0, w2, t_emit_ns = piece.beta, piece.w0, piece.w2, piece.t_emit_ns
    n_table, lambda0, step_nm, knots = tables.n_phase, tables.lambda0_nm, tables.step_nm, tables.knots_nm
    end_nodes, end_weights = numerics.end_nodes, numerics.end_weights
    inner_nodes, inner_weights = numerics.inner_nodes, numerics.inner_weights
    bins = sums.bins
    # 4. the interval of wavelengths whose cone crosses the cap
    lambda_a, lambda_b = crossing_interval(n_table=n_table, lambda0_nm=lambda0, step_nm=step_nm, alpha_rad=alpha,
                                           rho_rad=rho, beta=beta)
    if lambda_b <= lambda_a:
        return 0
    # 8. bound of the pair
    if numerics.pair_tolerance_pe > 0.0:
        bound = (prefactor * rho * w0 * tables.efficiency_over_lambda2_max * np.exp(-tables.mu_min_per_m * r_m)
                 / np.sin(max(piece.theta_min, SMALLEST_BOUND_ANGLE_RAD)) * (lambda_b - lambda_a))
        if bound < numerics.pair_tolerance_pe:
            sums.skipped[j] += bound
            return 0
    # 5. pieces between the knots: [lambda_a, knot], [knot, knot], ..., [knot, lambda_b]
    total = 0.0
    low = lambda_a
    next_knot = 0
    while next_knot < len(knots) and knots[next_knot] <= lambda_a:
        next_knot += 1
    while low < lambda_b:
        high = lambda_b
        if next_knot < len(knots) and knots[next_knot] < lambda_b:
            high = knots[next_knot]
            next_knot += 1
        span = high - low
        end_piece = (low == lambda_a) or (high == lambda_b)
        nodes = len(end_nodes) if end_piece else len(inner_nodes)
        for k in range(nodes):
            if end_piece:
                lambda_nm, weight = end_piece_node(low_nm=low, span_nm=span, x=end_nodes[k], weight=end_weights[k])
            else:
                lambda_nm, weight = inner_piece_node(low_nm=low, span_nm=span, x=inner_nodes[k],
                                                     weight=inner_weights[k])
            crosses, light, group_speed = sharp_ring_light(lambda_nm=lambda_nm, r_m=r_m, alpha_rad=alpha, rho_rad=rho,
                                                           beta=beta, w0=w0, w2=w2, tables=tables)
            if not crosses:
                continue
            light = light * weight * prefactor
            total += light
            # 6. arrival time
            add_to_bins(bins=bins, j=j, light=light, t_emit_ns=t_emit_ns, r_m=r_m,
                        group_speed=group_speed, radius_m=tables.radius_m, clock=clock)
        low = high
    sums.charge[j] += total
    return 1


# ---------------------------------------------------------------------------
# Steps 1-9: all steps
# ---------------------------------------------------------------------------

@njit(cache=True, nogil=True, inline="always")
def ring_of_step(i: int, spread: bool, steps: Steps, tables: Tables, clock: Clock, numerics: Numerics, sums: Sums,
                 work: Work) -> Counts:
    r"""Direct ring of step ``i`` added to ``sums`` (steps 1-8).

    Compiled twice, for a sharp and for a spread step
    (:func:`ring_of_sharp_step`, :func:`ring_of_spread_step`): with
    ``spread`` a constant each copy holds only its own branch.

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
    pos, n_max, n_min, R = tables.position_m, tables.n_phase_max, tables.n_phase_min, tables.radius_m
    piece_m, pair_tolerance_pe = numerics.piece_m, numerics.pair_tolerance_pe
    candidates, point = work.candidates, work.point
    pairs = 0
    tested = 0
    beta = steps.beta[i]
    if beta * n_max <= 1.0:
        return Counts(pairs=0, om_tests=0)
    # 1. the band of cone angles of the step, cos(theta) = 1/(beta n)
    theta_max = np.arccos(1.0 / (beta * n_max))
    theta_min = np.arccos(min(1.0 / (beta * n_min), 1.0))
    sigma = steps.sigma_rad[i]
    kappa = 0.0
    peak = 0.0
    r_cut_m = np.inf
    if spread:
        # 7-8. a spread direction: the peak density, a wider band, the reach of the step
        kappa = steps.kappa[i]
        peak = spread_peak_density(kappa=kappa, sigma=sigma, theta_mid=0.5 * (theta_min + theta_max),
                                   peak_margin=numerics.spread_peak_margin)
        theta_min = max(theta_min - numerics.spread_sigmas * sigma, 0.0)
        theta_max = min(theta_max + numerics.spread_sigmas * sigma, np.pi)
        if pair_tolerance_pe > 0.0:
            scale = work.area_max * work.acceptance_max * peak * steps.c0[i] / max(
                1, int(np.ceil(steps.length_m[i] / piece_m)))
            r_cut_m = reach_of_spread_step(scale=scale, radius_m=R, sub_light=tables.sub_band_light0,
                                           dr_m=tables.sub_band_dr_m, pair_tolerance_pe=pair_tolerance_pe)
    # 1. pieces of at most piece_m, each a point emitter at its middle
    pieces = max(1, int(np.ceil(steps.length_m[i] / piece_m)))
    piece_length = steps.length_m[i] / pieces
    piece_duration = (steps.end_ns[i] - steps.start_ns[i]) / pieces
    w0 = steps.c0[i] / pieces
    w2 = steps.c2[i] / pieces
    direction = steps.direction[i]
    dx, dy, dz = direction[0], direction[1], direction[2]
    for p in range(pieces):
        point[0] = steps.start_m[i, 0] + (p + 0.5) * piece_length * dx
        point[1] = steps.start_m[i, 1] + (p + 0.5) * piece_length * dy
        point[2] = steps.start_m[i, 2] + (p + 0.5) * piece_length * dz
        piece = Piece(beta=beta, theta_min=theta_min, sigma_rad=sigma, kappa=kappa, peak_density=peak, w0=w0,
                      w2=w2, t_emit_ns=steps.start_ns[i] + (p + 0.5) * piece_duration)
        # 2. candidate OMs
        found = candidate_oms(point_m=point, direction=direction, theta_min=theta_min, theta_max=theta_max,
                              radius_m=R, tables=tables, candidates=candidates, heights=work.heights,
                              r_cut_m=r_cut_m)
        tested += found
        for candidate in range(found):
            j = candidates[candidate]
            # 3. central ray: distance r, angle alpha to the step, angular radius rho of the
            # sphere, the cosine c = cos(ray, -orientation) of the acceptance
            r_m, alpha, rho, cosine = central_ray(centre_m=pos[j], point_m=point, direction=direction,
                                                  orientation=tables.orientation[j], radius_m=R)
            if r_m <= R * INSIDE_SPHERE_RATIO:
                continue
            if alpha + rho < theta_min or alpha - rho > theta_max:
                continue
            prefactor = pair_prefactor(area_m2=tables.area_m2[j], acceptance=acceptance_at(tables.acceptance, cosine),
                                       r_m=r_m, rho_rad=rho, radius_m=R)
            pair = Pair(om=j, r_m=r_m, alpha_rad=alpha, rho_rad=rho, prefactor=prefactor)
            # 4-8. the ring of the pair
            if spread:
                pairs += spread_pair(pair=pair, piece=piece, tables=tables, clock=clock, numerics=numerics,
                                     breaks=work.breaks, sums=sums)
            else:
                pairs += sharp_pair(pair=pair, piece=piece, tables=tables, clock=clock, numerics=numerics, sums=sums)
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
    return Work(candidates=np.empty(tables.position_m.shape[0], np.int64), heights=np.empty(6),
                breaks=np.empty(len(tables.knots_nm) + 6), point=np.empty(3),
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
    n_om = tables.position_m.shape[0]
    n_steps = steps.start_m.shape[0]
    n_bins = clock.bins
    chunks = max(1, min(numerics.chunks, n_steps))
    charge_of_chunk = np.zeros((chunks, n_om))
    bins_of_chunk = np.zeros((chunks, n_om, n_bins))
    skipped_of_chunk = np.zeros((chunks, n_om))
    counts = np.zeros((chunks, 2), np.int64)
    for chunk in prange(chunks):
        first = chunk * n_steps // chunks
        last = (chunk + 1) * n_steps // chunks
        sums = Sums(charge=charge_of_chunk[chunk], bins=bins_of_chunk[chunk], skipped=skipped_of_chunk[chunk])
        done = ring_of_steps(first=first, last=last, steps=steps, tables=tables, clock=clock, numerics=numerics,
                             sums=sums)
        counts[chunk, 0] = done.pairs
        counts[chunk, 1] = done.om_tests
    charge = np.zeros(n_om)
    bins = np.zeros((n_om, n_bins))
    skipped = np.zeros(n_om)
    for chunk in range(chunks):
        charge += charge_of_chunk[chunk]
        bins += bins_of_chunk[chunk]
        skipped += skipped_of_chunk[chunk]
    return RingSums(charge_pe=charge, bins_pe=bins, skipped_bound_pe=skipped, pairs=counts[:, 0].sum(),
                    om_tests=counts[:, 1].sum())
