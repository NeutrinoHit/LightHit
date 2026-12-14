r"""Order :math:`\ge 2` along a straight piece with the exact flight phase.

Why
---
A backward source moves away from the OM. Both the emission time and the
flight time grow along the track. Sampling their rapidly rotating Fourier
phase by ordinary quadrature can cost many more evaluations than resolving
the smooth response. A Filon rule interpolates only the amplitude. It uses
the same finite RTE coefficients, spectral cones and detector acceptance.
No event response enters the tables.

Notation
--------
======================  =======================================  =======
symbol                  name                                     unit
======================  =======================================  =======
:math:`\rho,u`          impact, signed distance before closest    m
:math:`r`               :math:`\sqrt{\rho^2+u^2}`                 m
:math:`v,\kappa`        band speed, clock of the piece            m/ns, ns/m
:math:`t_c,d`           closest time, coefficient0 per metre     ns, nm/m
:math:`\omega`          angular frequency                        rad/ns
:math:`\tau`            :math:`r/v-\kappa u`                     ns
:math:`G_b`             point response without flight phase      pe/nm
======================  =======================================  =======

Method
------
1. **Panels** (:func:`backward_panels`). Split at radial knots and limit
   rotation of the source and OM. On the backward branch :math:`u\le0`,
   :math:`d\tau/du=u/(vr)-\kappa<0`. Descending u gives ascending time.
   Forward and short intervals can use Gauss quadrature directly in u.
2. **One wavelength plane at a time** (:func:`wavelength_plane`). Evaluate
   :math:`G_b(u,\omega)` for the actual cone of every piece with the flight
   phase removed. In retarded time the amplitude to interpolate is
   :math:`A=G_b/(\kappa-u/(vr))`, including the Jacobian.
3. **Phase integral** (:func:`filon_integral`). Set :math:`\tau=m+hx` on
   each panel and interpolate A in Legendre polynomials at p Gauss nodes.
   Integrate each polynomial times the plane wave exactly. For the
   interpolant I the absolute panel error is bounded by
   :math:`2h\|A-I\|_\infty` since the wave has unit modulus. The interpolation
   remainder for smooth A is bounded by
   :math:`h^p\|A^{(p)}\|_\infty\max_x|\prod_j(x-x_j)|/p!` (derivatives in
   time, by the integral divided difference). Splitting at knots keeps the
   derivative on a single spline piece.
4. **Sum** :math:`d e^{i\omega t_c}\sum_b\int_{u_l}^{u_h}
   G_b(u,\omega)e^{i\omega\tau_b(u)}du`. At zero frequency this is charge.

The panel estimate concerns interpolation alone. Finite angular and
spectral resolution remain. See docs/muon-primary-transport.md, "Filon panels".
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Iterator, NamedTuple, Sequence

import numpy as np
from scipy.special import spherical_jn

from .._portable import RTOL
from . import track_ge2_primitive

if TYPE_CHECKING:
    from ..transport import TransportKernel


@dataclass(frozen=True)
class PanelRule:
    """Spatial and time quadrature, measured in docs/muon-primary-transport.md.

    Gauss panels span at most panel_m. For shorter panels the pairs give
    maximum width (m) and number of nodes. Longer panels use fixed_order.
    Filon uses order nodes when the span reaches minimum_span_m and its
    point count is at most point_fraction of the Gauss count. Requiring
    clock * v >= 1/2 bounds the backward Jacobian by 2v at every point.
    """
    panel_m: float = 2.
    fixed_order: int = 12
    short_rules: tuple = ((.03, 2), (.1, 3), (.25, 4), (.6, 6), (1., 8))
    order: int = 6
    minimum_span_m: float = 8.
    point_fraction: float = .65
    minimum_clock_ratio: float = 1 / 2


RULE = PanelRule()


@dataclass(frozen=True)
class TrackIntegral:
    """One query in the notation above. Look is a unit vector in the track frame."""
    rho_m: float
    look: np.ndarray
    beta: float
    clock_ns_per_m: float
    low_m: float
    high_m: float
    density: float
    closest_ns: float


@dataclass(frozen=True)
class GaussPoints:
    """Coordinates and integration weights (both m), concatenated in panel order."""
    u_m: np.ndarray
    weights_m: np.ndarray


@dataclass(frozen=True)
class _Projection:
    """Gauss nodes on [-1, 1] and the inverse Legendre Vandermonde matrix."""
    nodes: np.ndarray
    inverse: np.ndarray


class BatchSpectrum(NamedTuple):
    """One row per query (pe), and counts of panels, points and mapped bytes."""
    spectrum_pe: np.ndarray
    metadata: dict


@cache
def _gauss(order):
    """One immutable-in-use rule for each requested polynomial order."""
    return GaussPoints(*np.polynomial.legendre.leggauss(order))


@cache
def _projection(order):
    """Solve V a = A at Gauss nodes once per order, V[j,l] = P_l(x_j)."""
    nodes = _gauss(order).u_m
    inverse = np.linalg.inv(np.polynomial.legendre.legvander(nodes, order - 1))
    return _Projection(nodes, inverse)


def gauss_points(low_m: float, high_m: float, order: int | None = None) -> GaussPoints:
    r"""Map a Gauss rule to equal panels in u (step 1).

    Parameters
    ----------
    low_m, high_m : float
        Increasing endpoints in m.
    order : int, optional
        Nodes per panel. Without it the widest panel sets the order by RULE.

    Returns
    -------
    GaussPoints
        Flat arrays of :math:`u_l+h(1+x_j)` and :math:`h w_j` in m.

    Example
    -------
    >>> float(gauss_points(-1., 1., order=1).weights_m.sum())
    2.0
    """
    count = max(1, int(np.ceil((high_m - low_m) / RULE.panel_m)))
    edges = np.linspace(low_m, high_m, count + 1)
    half = np.diff(edges) / 2
    if order is None:
        span_m = float(2 * half.max())
        order = next((n for width, n in RULE.short_rules if span_m <= width), RULE.fixed_order)
    rule = _gauss(order)
    return GaussPoints((edges[:-1, None] + half[:, None] * (rule.u_m + 1)).ravel(),
                       (half[:, None] * rule.weights_m).ravel())


def backward_panels(bundle: dict, rho: float, lo: float, hi: float,
                    *, angular_step: float | None = None) -> np.ndarray:
    r"""Split the backward interval at radial knots and in viewing angle (step 1).

    Parameters
    ----------
    bundle : dict
        RTE spline knots and degrees L of source and M of acceptance.
    rho, lo, hi : float
        Positive impact and endpoints :math:`u_l<u_h\le0`, m.
    angular_step : float, optional
        Maximum change in :math:`\arctan(u/\rho)`, rad. The product of
        angular factors has harmonics up to L+M. A step 1/(L+M+1) keeps
        their rotation below one radian even at highest order.

    Returns
    -------
    (P + 1,) array
        Descending u in m. A knot r gives :math:`u=-\sqrt{r^2-\rho^2}`.

    Example
    -------
    >>> bundle = dict(log_r=np.log([5.]), degree=0, acceptance_degree=0)
    >>> backward_panels(bundle, rho=3., lo=-5., hi=-3.).round(6).tolist()
    [-3.0, -4.0, -5.0]
    """
    if not np.isfinite([rho, lo, hi]).all() or rho <= 0 or not lo < hi <= 0:
        raise ValueError("Filon requires a positive impact and a backward interval")
    if angular_step is None:
        angular_step = 1 / (bundle["degree"] + bundle["acceptance_degree"] + 1)
    if not np.isfinite(angular_step) or angular_step <= 0:
        raise ValueError("positive angular step required")
    radii = np.exp(bundle["log_r"])
    knots = radii[(radii > np.hypot(rho, hi)) & (radii < np.hypot(rho, lo))]
    u_m = -np.sqrt(np.maximum(0., knots * knots - rho * rho))
    angles = np.arctan2(np.array([hi, lo]), rho)
    count = max(1, int(np.ceil(abs(angles[1] - angles[0]) / angular_step)))
    angular = rho * np.tan(np.linspace(angles[1], angles[0], count + 1))
    return np.unique(np.clip(np.r_[lo, hi, u_m, angular[1:-1]], lo, hi))[::-1]


def retarded_inverse(tau: np.ndarray, rho: float, speed: float, clock: float) -> np.ndarray:
    r"""Stable backward root of :math:`\tau=r/v-\kappa u` (step 2).

    Squaring :math:`T+Bu=r` with :math:`T=v\tau,B=v\kappa` and rationalising
    the negative root removes division by :math:`1-B^2` even at B=1.

    Parameters
    ----------
    tau : array
        Retarded times in ns, at least rho/speed.
    rho, speed, clock : float
        Positive impact (m), band speed (m/ns) and clock (ns/m).

    Returns
    -------
    array
        Coordinates in m, same shape as tau.

    Example
    -------
    >>> retarded_inverse(np.array([9.]), rho=3., speed=1., clock=1.).tolist()
    [-4.0]
    """
    distance_m = np.asarray(tau) * speed
    ratio = clock * speed
    root_m = np.sqrt(np.maximum(0., distance_m * distance_m - (1 - ratio * ratio) * rho * rho))
    return (rho * rho - distance_m * distance_m) / (ratio * distance_m + root_m)


@contextmanager
def wavelength_plane(coefficients: np.ndarray, band: int, *,
                     bounded_mapping: bool = True) -> Iterator[np.ndarray]:
    """Map one spectral plane for synchronous evaluation, then close it (step 2).

    Parameters
    ----------
    coefficients : (B, ...) array
        The full pack. Its own mapping remains untouched.
    band : int
        Wavelength index.
    bounded_mapping : bool
        Remap contiguous disk data to bound the live mapping to one plane.
        Ordinary arrays and noncontiguous packs retain a zero-copy slice.

    Returns
    -------
    context manager
        Yields (1, ...) coefficients valid only inside the context.

    Example
    -------
    >>> with wavelength_plane(np.arange(6).reshape(2, 3), 1) as plane:
    ...     plane.tolist()
    [[3, 4, 5]]
    """
    if not (bounded_mapping and isinstance(coefficients, np.memmap) and coefficients.flags.c_contiguous):
        yield coefficients[band:band + 1]
        return
    size = int(np.prod(coefficients.shape[1:])) * coefficients.dtype.itemsize
    mapped = np.memmap(coefficients.filename, mode="r", dtype=coefficients.dtype,
                       offset=coefficients.offset + band * size, shape=(1,) + coefficients.shape[1:])
    try:
        yield mapped
    finally:
        mapped._mmap.close()


def filon_integral(values: np.ndarray, half_ns: np.ndarray, centre_ns: np.ndarray,
                   *, omega: np.ndarray) -> np.ndarray:
    r"""Integrate the polynomial amplitude times the exact phase on each panel (step 3).

    Projecting the plane wave expansion on :math:`P_\ell` gives
    :math:`\int_{-1}^1 P_\ell(x)e^{izx}dx=2i^\ell j_\ell(z)`
    by orthogonality. Here :math:`z=h\omega`. At zero only degree zero remains.

    Parameters
    ----------
    values : (P, p, F) array
        Amplitude including Jacobian at p Gauss nodes in time, pe m/(nm ns).
    half_ns, centre_ns : (P,) arrays
        Half-width and centre in ns.
    omega : (F,) array
        Nonnegative frequencies in rad/ns.

    Returns
    -------
    (P, F) array
        Panel integrals before multiplication by density, pe m/nm.

    Example
    -------
    >>> filon_integral(np.ones((1, 2, 1)), np.ones(1), np.zeros(1), omega=np.zeros(1)).real
    array([[2.]])
    """
    order = values.shape[1]
    ell = np.arange(order)[None, :, None]
    amplitude = np.einsum("kn,pnf->pkf", _projection(order).inverse, values)
    phase = half_ns[:, None] * omega[None, :]
    moments = 2 * (1j)**ell * spherical_jn(ell, phase[:, None, :])
    integral = np.einsum("pnf,pnf->pf", amplitude, moments)
    return half_ns[:, None] * np.exp(1j * centre_ns[:, None] * omega) * integral


def _plan(piece, bundle, *, order, allow_gauss):
    """Use retarded time only on the monotone branch and when it saves work."""
    if not np.isfinite([piece.rho_m, piece.beta, piece.clock_ns_per_m, piece.low_m, piece.high_m,
                        piece.density, piece.closest_ns]).all() or not 0 < piece.beta <= 1 or not piece.low_m < piece.high_m:
        raise ValueError("invalid source integral")
    stable = piece.clock_ns_per_m * np.min(bundle["speed"]) >= RULE.minimum_clock_ratio
    if not allow_gauss and not stable:
        raise ValueError("Filon clock too small for the backward branch")
    if allow_gauss:
        points = gauss_points(piece.low_m, piece.high_m)
        if not stable or piece.high_m > 0 or piece.high_m - piece.low_m < RULE.minimum_span_m:
            return points
    edges = backward_panels(bundle, rho=piece.rho_m, lo=piece.low_m, hi=piece.high_m)
    if allow_gauss and order * (len(edges) - 1) > RULE.point_fraction * len(points.u_m):
        return points
    return edges


def _spectral_nodes(kernel, bundle, spectral):
    """Check node counts for a fold, or absorption against the full kernel."""
    if spectral is not None:
        nodes = {name: np.asarray(spectral[name], float)
                 for name in ("wavelength_nm", "weight_nm", "phase_index", "efficiency")}
        if any(len(values) != len(bundle["speed"]) for values in nodes.values()):
            raise ValueError("spectral arrays do not match the bundle bands")
        return nodes
    wave = kernel.wavelength
    sample = kernel.medium.sample(wave.wavelength_nm)
    if not np.allclose(sample["absorption_per_m"], bundle["absorption"], rtol=RTOL, atol=0):
        raise ValueError("RTE optics differ")
    efficiency = kernel.detector.spectral_weight(wave.wavelength_nm)
    return dict(wavelength_nm=np.asarray(wave.wavelength_nm, float), weight_nm=np.asarray(wave.weight_nm, float),
                phase_index=np.asarray(sample["phase_index"], float),
                efficiency=np.broadcast_to(np.asarray(efficiency), wave.wavelength_nm.shape))


def _band_integral(piece, plan, evaluate, *, speed, omega, order):
    """Integrate G exp(i omega tau) in u or A exp(i omega tau) in time."""
    def time_ns(u_m):
        return np.hypot(piece.rho_m, u_m) / speed - piece.clock_ns_per_m * u_m

    if isinstance(plan, GaussPoints):
        phase = np.exp(1j * time_ns(plan.u_m)[:, None] * omega)
        return (plan.weights_m[:, None] * evaluate(plan.u_m) * phase).sum(0)

    # The descending u edges give positive time widths.
    tau = time_ns(plan)
    half_ns = np.diff(tau) / 2
    centre_ns = (tau[1:] + tau[:-1]) / 2
    nodes = centre_ns[:, None] + half_ns[:, None] * _projection(order).nodes
    u_m = retarded_inverse(nodes, rho=piece.rho_m, speed=speed, clock=piece.clock_ns_per_m)
    jacobian = 1 / (piece.clock_ns_per_m - u_m / (speed * np.hypot(piece.rho_m, u_m)))
    values = evaluate(u_m.ravel()).reshape(len(half_ns), order, len(omega)) * jacobian[:, :, None]
    return filon_integral(values, half_ns, centre_ns, omega=omega).sum(0)


def _apply_plane(local, pieces, plans, *, nodes, alpha, area_m2, order, output):
    """One unphased band, shared harmonics for equal beta, no escaping mapped views."""
    harmonics = {}
    count = 0
    for i, (piece, plan) in enumerate(zip(pieces, plans)):
        if piece.beta * nodes["phase_index"][0] <= 1:
            continue
        if piece.beta not in harmonics:
            harmonics[piece.beta] = track_ge2_primitive.cone_harmonics(
                nodes["wavelength_nm"], nodes["phase_index"], beta=piece.beta, degree=local["degree"])
        evaluate = track_ge2_primitive.cone_point_evaluator(
            local, impact_m=piece.rho_m, look=piece.look, beta=piece.beta, alpha=alpha,
            wavelength_nm=nodes["wavelength_nm"], wavelength_weight_nm=nodes["weight_nm"],
            phase_index=nodes["phase_index"], efficiency=nodes["efficiency"], effective_area_m2=area_m2,
            backend="fused-looks", source_harmonics=harmonics[piece.beta])
        output[i] += _band_integral(piece, plan, evaluate, speed=local["speed"][0],
                                    omega=local["omega"], order=order)
        count += len(plan.u_m) if isinstance(plan, GaussPoints) else order * (len(plan) - 1)
    return count


def backward_ge2_filon_many(kernel: TransportKernel, bundle: dict,
                            queries: Sequence[TrackIntegral | tuple], *, order: int = RULE.order,
                            bounded_mapping: bool = True, allow_gauss: bool = False,
                            spectral: dict | None = None) -> BatchSpectrum:
    r"""Integrate every query over all bands, mapping one wavelength plane at a time.

    Parameters
    ----------
    kernel : TransportKernel
        Acceptance, area and wavelength rule.
    bundle : dict
        Flight-referenced RTE pack.
    queries : sequence
        TrackIntegral records or (rho, look, beta, clock, lo, hi, density,
        closest) tuples in the units of the module table.
    order : int
        Gauss nodes in retarded time. See docs/muon-primary-transport.md.
    bounded_mapping : bool
        Close each separate mapping immediately after its synchronous sum.
    allow_gauss : bool
        Use spatial quadrature where Filon is inapplicable or costs too much.
        Otherwise require backward intervals and clocks at least 0.5/min(speed)
        to stay away from a turning point.
    spectral : dict, optional
        wavelength_nm, weight_nm, phase_index and efficiency per band
        replace the kernel's nodes for a folded bundle with common attenuation
        (:func:`lighthit.band_fold.fold_bundle`). Otherwise the pack must
        hold the kernel's wavelength nodes.

    Returns
    -------
    BatchSpectrum
        (queries, frequencies) spectra in pe and numerical work metadata.

    Example
    -------
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel, Ge2KernelStore
    >>> kernel = example_ge2_kernel()
    >>> bundle = Ge2KernelStore().bundle(kernel, np.arange(3))
    >>> query = (5., np.array([0., 0., 1.]), 1., 4., -3., 0., 1., 0.)
    >>> backward_ge2_filon_many(kernel, bundle, [query]).spectrum_pe.shape
    (1, 3)
    """
    if order not in (4, 6, 8, 10, 12):
        raise ValueError("unsupported Filon order")
    if bundle["phase"] != "flight":
        raise ValueError("Filon needs flight-referenced RTE coefficients")
    # 1. Geometry and quadrature are common to all bands.
    nodes = _spectral_nodes(kernel, bundle, spectral)
    pieces = [q if isinstance(q, TrackIntegral) else TrackIntegral(*q) for q in queries]
    plans = [_plan(piece, bundle, order=order, allow_gauss=allow_gauss) for piece in pieces]
    omega = bundle["omega"]
    output = np.zeros((len(pieces), len(omega)), complex)
    alpha = kernel.acceptance()["alpha"]
    band_points = plane_bytes = 0
    # 2-3. Remove the flight phase in the evaluator and integrate it once in tau.
    for band in range(len(bundle["speed"])):
        if nodes["efficiency"][band] == 0 or nodes["weight_nm"][band] == 0:
            continue
        row = slice(band, band + 1)
        with wavelength_plane(bundle["coefficients"], band, bounded_mapping=bounded_mapping) as coefficients:
            plane_bytes = max(plane_bytes, coefficients.nbytes)
            local = dict(bundle, coefficients=coefficients, absorption=bundle["absorption"][row],
                         speed=bundle["speed"][row], phase="unphased")
            band_points += _apply_plane(local, pieces, plans, nodes={k: v[row] for k, v in nodes.items()},
                                        alpha=alpha, area_m2=float(kernel.detector.effective_area_m2[0]),
                                        order=order, output=output)
            del local
    # 4. Restore the light per metre and time of closest approach.
    for i, piece in enumerate(pieces):
        output[i] *= piece.density * np.exp(1j * piece.closest_ns * omega)
    grids = [p for p in plans if not isinstance(p, GaussPoints)]
    return BatchSpectrum(output, dict(
        filon_order=order, panels=sum(len(p) - 1 for p in grids),
        filon_queries=len(grids), gauss_queries=len(plans) - len(grids),
        spectral_point_evaluations=int(band_points), max_coefficient_plane_bytes=int(plane_bytes),
        bounded_mapping=bool(bounded_mapping), clock_actual=True, beta_actual=True))
