r"""Order :math:`\ge 2` along a straight piece with the exact flight phase.

Why
---
A backward source moves away from the OM. Both the emission time and the
flight time grow along the track. Sampling their rapidly rotating Fourier
phase by ordinary quadrature can cost many more evaluations than resolving
the smooth response. A Filon rule interpolates only the amplitude. It uses
the finite RTE coefficients, spectral cones and detector acceptance of the
spatial Gauss rule. In the synthetic-water example with a 16 m span it
uses 42 points versus 96 in the spatial rule. See the measurement command
for ``scripts/measure_primary_panels.py`` in docs/muon-primary-transport.md.
No event response enters the tables.

Notation
--------
===============  =====================  ======  ===============================================
symbol           name in the code       unit    definition
===============  =====================  ======  ===============================================
:math:`\rho`     ``rho_m``              m       impact parameter
:math:`u`        ``u_m``                m       axial distance, negative after closest approach
:math:`u_l,u_h`  ``low_m``, ``high_m``  m       increasing integration limits
:math:`r`        ``radius_m``           m       :math:`\sqrt{\rho^2+u^2}`
:math:`v`        ``speed``              m/ns    group speed of the band
:math:`\kappa`   ``clock_ns_per_m``     ns/m    emission time per metre of chord
:math:`t_c`      ``closest_ns``         ns      emission time at closest approach
:math:`d`        ``density``            nm/m    Frank–Tamm coefficient per metre
:math:`\omega`   ``omega``              rad/ns  angular frequency
:math:`\tau`     ``tau_ns``             ns      :math:`r/v-\kappa u`
:math:`G_b`      ``evaluate(u_m)``      pe/nm   point response without flight phase
===============  =====================  ======  ===============================================

The clock is :math:`1/(\beta c)` for a constant-speed particle. The piece
supplies its actual emission clock and cone speed independently.

Method
------
1. **Panels** (:func:`backward_panels`). Split at radial knots and limit
   rotation of the source and OM. On the backward branch :math:`u\le0`,
   :math:`d\tau/du=u/(vr)-\kappa<0`. Descending u gives ascending time.
   Forward and short intervals can use Gauss quadrature directly in u.
2. **Retarded amplitude** (:func:`_band_nodes`). For one wavelength
   plane at a time, evaluate
   :math:`G_b(u,\omega)` for the actual cone of every piece with the flight
   phase removed. In retarded time the amplitude to interpolate is
   :math:`A=G_b/(\kappa-u/(vr))`, including the Jacobian. Reversing the
   integration limits replaces :math:`du/d\tau` by its absolute value.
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

from concurrent.futures import Executor, ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Iterator, NamedTuple, Sequence, TypedDict

import numpy as np
from numba import get_num_threads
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
    The panel widths, orders, span and work budget are described under
    "Direct rules" in docs/muon-primary-transport.md. The measurements
    use ``NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/measure_primary_panels.py``.

    Attributes
    ----------
    panel_m : float
        Largest spatial Gauss panel width, m.
    fixed_order : int
        Gauss nodes per panel beyond the measured short widths.
    short_rules : tuple of (float, int)
        Maximum panel width in m and its Gauss node count.
    order : int
        Default nodes of the retarded-time Legendre interpolant.
    minimum_span_m : float
        Minimum piece span in m when choosing between both rules.
    point_fraction : float
        Maximum ratio of Filon to Gauss points, leaving work for the inverse
        time map and the Bessel moments.
    minimum_clock_ratio : float
        Minimum dimensionless clock times band speed, from the Jacobian bound.
    """
    panel_m: float = 2.
    fixed_order: int = 12
    short_rules: tuple[tuple[float, int], ...] = ((.03, 2), (.1, 3), (.25, 4), (.6, 6), (1., 8))
    order: int = 6
    minimum_span_m: float = 8.
    point_fraction: float = .65
    minimum_clock_ratio: float = 1 / 2


RULE = PanelRule()

#: Supported retarded-time interpolation orders (nodes per panel).
_FILON_ORDERS = (4, 6, 8, 10, 12)


@dataclass(frozen=True)
class TrackIntegral:
    """One query in the notation above. Look is a unit vector in the track frame.

    Attributes
    ----------
    rho_m : float
        Impact parameter, m.
    look : (3,) array
        Unit OM axis in the track frame, with z along the track and x
        toward the OM at closest approach.
    beta : float
        Cone speed in units of the vacuum speed of light, in (0, 1].
    clock_ns_per_m : float
        Change in emission time per metre along the chord, ns/m.
    low_m, high_m : float
        Axial ends in m, increasing in u. Negative u is after closest approach.
    density : float
        Frank–Tamm coefficient per metre of track, nm/m.
    closest_ns : float
        Emission time of the piece extrapolated to closest approach, ns.
    """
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

    @property
    def points(self) -> int:
        """Number of spatial quadrature points.

        Example
        -------
        >>> gauss_points(low_m=0., high_m=1., order=2).points
        2
        """
        return len(self.u_m)


@dataclass(frozen=True)
class _FilonPanels:
    """Descending spatial edges and the number of time nodes per panel."""

    u_edges_m: np.ndarray
    order: int

    @property
    def panels(self) -> int:
        return len(self.u_edges_m) - 1

    @property
    def points(self) -> int:
        return self.order * self.panels


@dataclass(frozen=True)
class _ReferenceGauss:
    """Dimensionless Gauss nodes and weights on [-1, 1]."""

    x: np.ndarray
    w: np.ndarray


@dataclass(frozen=True)
class _Projection:
    """Gauss nodes on [-1, 1] and the inverse Legendre Vandermonde matrix."""
    nodes: np.ndarray
    inverse: np.ndarray


class BatchSpectrum(NamedTuple):
    """One row per query (pe), and counts of panels, points and mapped bytes."""
    spectrum_pe: np.ndarray
    metadata: dict


class _FlightBundle(TypedDict):
    """Fields used here from the RTE bundle, with other fields passed on intact.

    The coefficient axes are those of ``Ge2KernelStore.bundle``. ``log_r``
    holds logs of the radial spline knots in m. Source and acceptance degrees
    are dimensionless. Frequencies are in rad/ns, speeds in m/ns, absorption
    in inverse m and ``phase`` identifies the time convention.
    """

    log_r: np.ndarray
    degree: int
    acceptance_degree: int
    omega: np.ndarray
    speed: np.ndarray
    absorption: np.ndarray
    coefficients: np.ndarray
    phase: str


class _SpectralInputs(TypedDict):
    """Wavelength and quadrature weight in nm, phase index and efficiency in one."""

    wavelength_nm: np.ndarray
    weight_nm: np.ndarray
    phase_index: np.ndarray
    efficiency: np.ndarray


@dataclass(frozen=True)
class _SpectralNodes:
    """Wavelength nodes and weights in nm, phase indices and OM efficiencies."""

    wavelength_nm: np.ndarray
    weight_nm: np.ndarray
    phase_index: np.ndarray
    efficiency: np.ndarray

    def band(self, row: slice) -> _SpectralNodes:
        return _SpectralNodes(wavelength_nm=self.wavelength_nm[row], weight_nm=self.weight_nm[row],
                              phase_index=self.phase_index[row], efficiency=self.efficiency[row])


@dataclass(frozen=True)
class _BandSum:
    """Unshifted spectra and the work of summing their wavelength bands."""

    spectrum: np.ndarray
    points: int
    max_plane_bytes: int


@cache
def _gauss(order: int) -> _ReferenceGauss:
    """Cached Gauss–Legendre nodes and weights on [-1, 1]."""
    x, w = np.polynomial.legendre.leggauss(order)
    return _ReferenceGauss(x, w)


@cache
def _projection(order: int) -> _Projection:
    """Solve V a = A at Gauss nodes once per order, V[j,l] = P_l(x_j)."""
    nodes = _gauss(order).x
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
    half_m = np.diff(edges) / 2
    if order is None:
        span_m = float(2 * half_m.max())
        order = next((n for width, n in RULE.short_rules if span_m <= width), RULE.fixed_order)
    rule = _gauss(order)
    u_m = edges[:-1, None] + half_m[:, None] * (rule.x + 1)
    weights_m = half_m[:, None] * rule.w
    return GaussPoints(u_m.ravel(), weights_m.ravel())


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
    rho_m, low_m, high_m = rho, lo, hi
    if not np.isfinite([rho_m, low_m, high_m]).all() or rho_m <= 0 or not low_m < high_m <= 0:
        raise ValueError("Filon requires a positive impact and a backward interval")
    if angular_step is None:
        angular_step = 1 / (bundle["degree"] + bundle["acceptance_degree"] + 1)
    if not np.isfinite(angular_step) or angular_step <= 0:
        raise ValueError("positive angular step required")
    angular_step_rad = angular_step
    radii_m = np.exp(bundle["log_r"])
    knots_m = radii_m[(radii_m > np.hypot(rho_m, high_m)) & (radii_m < np.hypot(rho_m, low_m))]
    knot_u_m = -np.sqrt(np.maximum(0., knots_m * knots_m - rho_m * rho_m))
    angles_rad = np.arctan2(np.array([high_m, low_m]), rho_m)
    count = max(1, int(np.ceil(abs(angles_rad[1] - angles_rad[0]) / angular_step_rad)))
    angular_u_m = rho_m * np.tan(np.linspace(angles_rad[1], angles_rad[0], count + 1))
    edges_m = np.r_[low_m, high_m, knot_u_m, angular_u_m[1:-1]]
    return np.unique(np.clip(edges_m, low_m, high_m))[::-1]


def retarded_inverse(tau: np.ndarray, rho: float, speed: float, clock: float) -> np.ndarray:
    r"""Stable backward root of :math:`\tau=r/v-\kappa u` (step 2).

    Squaring :math:`T+Bu=r` with :math:`T=v\tau,B=v\kappa` and rationalising
    the backward root removes division by :math:`1-B^2` even at B=1:

    .. math::
        (1-B^2)u^2 - 2BTu + \rho^2 - T^2 = 0, \qquad
        u = \frac{\rho^2-T^2}{BT+\sqrt{T^2-(1-B^2)\rho^2}} .

    The reduced discriminant is :math:`T^2-(1-B^2)\rho^2`. At the
    closest point :math:`T=\rho`, the numerator vanishes and :math:`u=0`
    for positive :math:`\kappa`.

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
    rho_m = rho
    T_m = np.asarray(tau) * speed
    B = clock * speed
    sqrt_discriminant_m = np.sqrt(np.maximum(0., T_m * T_m - (1 - B * B) * rho_m * rho_m))
    return (rho_m * rho_m - T_m * T_m) / (B * T_m + sqrt_discriminant_m)


@contextmanager
def wavelength_plane(coefficients: np.ndarray, band: int, *,
                     bounded_mapping: bool = True) -> Iterator[np.ndarray]:
    """Map one spectral plane for synchronous evaluation, then close it (memory handling for steps 2–3).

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
    # A slice of a memmap keeps the file offset of the mapping it came from, so
    # the offset of its own first byte is the root offset plus the address shift.
    root = coefficients
    while isinstance(root.base, np.memmap):
        root = root.base
    start = root.offset + coefficients.ctypes.data - root.ctypes.data
    mapped = np.memmap(coefficients.filename, mode="r", dtype=coefficients.dtype,
                       offset=start + band * size, shape=(1,) + coefficients.shape[1:])
    try:
        yield mapped
    finally:
        # Release the plane before opening the next one to bound live mapped data.
        mapped._mmap.close()


def filon_integral(values: np.ndarray, half_ns: np.ndarray, centre_ns: np.ndarray,
                   *, omega: np.ndarray) -> np.ndarray:
    r"""Integrate the polynomial amplitude times the exact phase on each panel (step 3).

    Projecting the plane wave expansion on :math:`P_\ell` gives
    :math:`\int_{-1}^1 P_\ell(x)e^{izx}dx=2i^\ell j_\ell(z)`
    by orthogonality. For :math:`z=h\omega`, the panel integral is

    .. math::
        h e^{i m\omega}\sum_\ell a_\ell\,2i^\ell j_\ell(z) .

    The coefficients :math:`a_\ell` solve :math:`V a=A` at the Gauss
    nodes, where :math:`V_{j\ell}=P_\ell(x_j)`. At zero only degree zero remains.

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
    a = np.einsum("kn,pnf->pkf", _projection(order).inverse, values)
    z = half_ns[:, None] * omega[None, :]
    moments = 2 * (1j)**ell * spherical_jn(ell, z[:, None, :])
    integral = np.einsum("pnf,pnf->pf", a, moments)
    return half_ns[:, None] * np.exp(1j * centre_ns[:, None] * omega) * integral


def _checked_query(query: TrackIntegral | tuple) -> TrackIntegral:
    """Normalize the positional query format and check the scalar fields."""
    piece = query if isinstance(query, TrackIntegral) else TrackIntegral(*query)
    for name in ("rho_m", "beta", "clock_ns_per_m", "low_m", "high_m", "density", "closest_ns"):
        if not np.isfinite(getattr(piece, name)):
            raise ValueError(f"{name} must be finite")
    if not 0 < piece.beta <= 1:
        raise ValueError(f"beta must lie in (0, 1], got {piece.beta}")
    if not piece.low_m < piece.high_m:
        raise ValueError("low_m must be less than high_m")
    return piece


def _plan(piece: TrackIntegral, bundle: _FlightBundle, *,
          order: int, allow_gauss: bool) -> GaussPoints | _FilonPanels:
    """Choose the quadrature for one piece (step 1).

    When allowed, use spatial Gauss if the clock fails the Jacobian bound,
    the piece extends forward of closest approach, the span is short, or
    the Filon rule would use too many points relative to Gauss.
    """
    jacobian_bounded = piece.clock_ns_per_m * np.min(bundle["speed"]) >= RULE.minimum_clock_ratio
    if not allow_gauss and not jacobian_bounded:
        raise ValueError("Filon clock too small for the backward branch")
    if allow_gauss:
        points = gauss_points(piece.low_m, piece.high_m)
        if not jacobian_bounded or piece.high_m > 0 or piece.high_m - piece.low_m < RULE.minimum_span_m:
            return points
    edges_m = backward_panels(bundle, rho=piece.rho_m, lo=piece.low_m, hi=piece.high_m)
    filon = _FilonPanels(edges_m, order)
    if allow_gauss and filon.points > RULE.point_fraction * points.points:
        return points
    return filon


def _spectral_nodes(kernel: TransportKernel, bundle: _FlightBundle,
                    spectral: _SpectralInputs | None) -> _SpectralNodes:
    """Check node counts for a fold, or absorption against the full kernel."""
    if spectral is not None:
        arrays = {name: np.asarray(spectral[name], float)
                  for name in ("wavelength_nm", "weight_nm", "phase_index", "efficiency")}
        if any(len(values) != len(bundle["speed"]) for values in arrays.values()):
            raise ValueError("spectral arrays do not match the bundle bands")
        return _SpectralNodes(**arrays)
    wave = kernel.wavelength
    sample = kernel.medium.sample(wave.wavelength_nm)
    if not np.allclose(sample["absorption_per_m"], bundle["absorption"], rtol=RTOL, atol=0):
        raise ValueError("RTE optics differ")
    efficiency = kernel.detector.spectral_weight(wave.wavelength_nm)
    return _SpectralNodes(wavelength_nm=np.asarray(wave.wavelength_nm, float),
                          weight_nm=np.asarray(wave.weight_nm, float),
                          phase_index=np.asarray(sample["phase_index"], float),
                          efficiency=np.broadcast_to(np.asarray(efficiency), wave.wavelength_nm.shape))


def _retarded_time_ns(u_m: np.ndarray, *, piece: TrackIntegral, speed: float) -> np.ndarray:
    r"""Retarded flight and emission time :math:`\tau=r/v-\kappa u`."""
    return np.hypot(piece.rho_m, u_m) / speed - piece.clock_ns_per_m * u_m


@dataclass(frozen=True)
class _BandNodes:
    """Nodes of one piece in one band: u (m) in a flat array and, for Filon, the panels in ns."""
    u_m: np.ndarray
    half_ns: np.ndarray | None = None
    centre_ns: np.ndarray | None = None
    jacobian: np.ndarray | None = None


def _band_nodes(piece: TrackIntegral, plan: GaussPoints | _FilonPanels, *, speed: float) -> _BandNodes:
    r"""The points where the amplitude of a piece is needed (step 2).

    Spatial Gauss keeps the points of the plan. Filon puts the Gauss nodes of
    each panel in retarded time :math:`\tau`; the amplitude in time is
    :math:`A=G_b/(\kappa-u/(vr))`.
    """
    if isinstance(plan, GaussPoints):
        return _BandNodes(plan.u_m)
    # Descending u at the edges gives positive time widths.
    tau_ns = _retarded_time_ns(plan.u_edges_m, piece=piece, speed=speed)
    half_ns = np.diff(tau_ns) / 2
    centre_ns = (tau_ns[1:] + tau_ns[:-1]) / 2
    nodes_ns = centre_ns[:, None] + half_ns[:, None] * _projection(plan.order).nodes
    u_m = retarded_inverse(nodes_ns, rho=piece.rho_m, speed=speed, clock=piece.clock_ns_per_m)
    jacobian = 1 / (piece.clock_ns_per_m - u_m / (speed * np.hypot(piece.rho_m, u_m)))
    return _BandNodes(u_m.ravel(), half_ns=half_ns, centre_ns=centre_ns, jacobian=jacobian)


def _band_integral(values: np.ndarray, piece: TrackIntegral, plan: GaussPoints | _FilonPanels, *,
                   nodes: _BandNodes, speed: float, omega: np.ndarray) -> np.ndarray:
    """Integrate G exp(i omega tau) in u or A exp(i omega tau) in time (step 3)."""
    if isinstance(plan, GaussPoints):
        tau_ns = _retarded_time_ns(plan.u_m, piece=piece, speed=speed)
        phase = np.exp(1j * tau_ns[:, None] * omega)
        return (plan.weights_m[:, None] * values * phase).sum(0)
    amplitude = values.reshape(*nodes.jacobian.shape, len(omega)) * nodes.jacobian[:, :, None]
    return filon_integral(amplitude, half_ns=nodes.half_ns, centre_ns=nodes.centre_ns, omega=omega).sum(0)


#: Points per matrix product. The angular rows of a block take
#: ``8 (L + 1) K`` bytes per point, 5 MB for the L = 32, K = 10 tables.
BLOCK_POINTS = 2048


def _blocks(counts: Sequence[int]) -> Iterator[range]:
    """Consecutive pieces with about ``BLOCK_POINTS`` points together (one piece at least).

    >>> [list(block) for block in _blocks([1500, 1000, 10])]
    [[0, 1], [2]]
    """
    begin = total = 0
    for i, count in enumerate(counts):
        total += count
        if total >= BLOCK_POINTS:
            yield range(begin, i + 1)
            begin, total = i + 1, 0
    if begin < len(counts):
        yield range(begin, len(counts))


def _apply_plane(local: _FlightBundle, pieces: list[TrackIntegral], plans: list[GaussPoints | _FilonPanels],
                 *, nodes: _SpectralNodes, alpha: np.ndarray, area_m2: float, output: np.ndarray,
                 pool: Executor) -> int:
    r"""Add the unshifted spectrum from one band to every piece (steps 2–3).

    The points of many pieces share one matrix product with the coefficients
    of the band (:func:`~lighthit.muon.track_ge2_primitive.cone_points`).

    Parameters
    ----------
    local : dict
        One wavelength plane with the flight phase removed in the evaluator.
    pieces, plans : lists
        Track queries and their quadrature plans, in matching order.
    nodes : _SpectralNodes
        Spectral inputs for this single band.
    alpha : ndarray
        Legendre coefficients of the OM acceptance.
    area_m2 : float
        Effective area of the OM, m².
    output : ndarray
        Running sum, in pe m/nm, before light coefficient and closest phase.
    pool : Executor
        Threads for the blocks of pieces; each block writes its own rows.

    Returns
    -------
    int
        Number of spectral point evaluations. Cone harmonics are shared by
        pieces of equal beta. No mapped views leave this function.
    """
    # At beta n <= 1 there is no Cherenkov cone in this band.
    lit = [i for i, piece in enumerate(pieces) if piece.beta * nodes.phase_index[0] > 1]
    speed, omega = float(local["speed"][0]), np.asarray(local["omega"], float)
    weight = float(nodes.weight_nm[0] * nodes.efficiency[0] * area_m2)
    harmonics = {beta: track_ge2_primitive.cone_harmonics(nodes.wavelength_nm, nodes.phase_index, beta=beta,
                                                          degree=local["degree"])[0]
                 for beta in {pieces[i].beta for i in lit}}

    def solve(block: range) -> None:
        rows = [lit[k] for k in block]
        grids = [_band_nodes(pieces[i], plans[i], speed=speed) for i in rows]
        counts = [len(grid.u_m) for grid in grids]
        values = track_ge2_primitive.cone_points(
            local, impact_m=np.repeat([pieces[i].rho_m for i in rows], counts),
            u_m=np.concatenate([grid.u_m for grid in grids]),
            looks=np.repeat([pieces[i].look for i in rows], counts, axis=0),
            harmonics=np.repeat([harmonics[pieces[i].beta] for i in rows], counts, axis=0),
            weight=weight, alpha=alpha)
        for i, grid, part in zip(rows, grids, np.split(values, np.cumsum(counts)[:-1])):
            output[i] += _band_integral(part, pieces[i], plans[i], nodes=grid, speed=speed, omega=omega)

    list(pool.map(solve, _blocks([plans[i].points for i in lit])))
    return sum(plans[i].points for i in lit)


def _sum_bands(kernel: TransportKernel, bundle: _FlightBundle, *, pieces: list[TrackIntegral],
               plans: list[GaussPoints | _FilonPanels], nodes: _SpectralNodes,
               bounded_mapping: bool) -> _BandSum:
    """Accumulate independent wavelength bands in pack order (steps 2–3)."""
    output = np.zeros((len(pieces), len(bundle["omega"])), complex)
    alpha = kernel.acceptance()["alpha"]
    band_points = plane_bytes = 0
    with ThreadPoolExecutor(get_num_threads()) as pool:
        for band in range(len(bundle["speed"])):
            if nodes.efficiency[band] == 0 or nodes.weight_nm[band] == 0:
                continue
            row = slice(band, band + 1)
            with wavelength_plane(bundle["coefficients"], band, bounded_mapping=bounded_mapping) as coefficients:
                plane_bytes = max(plane_bytes, coefficients.nbytes)
                local = dict(bundle, coefficients=coefficients, absorption=bundle["absorption"][row],
                             speed=bundle["speed"][row], phase="unphased")
                band_points += _apply_plane(local, pieces=pieces, plans=plans, nodes=nodes.band(row),
                                            alpha=alpha, area_m2=float(kernel.detector.effective_area_m2[0]),
                                            output=output, pool=pool)
                # Drop the reference to the plane before its context closes.
                del local
    return _BandSum(spectrum=output, points=band_points, max_plane_bytes=plane_bytes)


def _restore_source(output: np.ndarray, *, pieces: list[TrackIntegral], omega: np.ndarray) -> None:
    r"""Apply :math:`d e^{i\omega t_c}` to each wavelength sum (step 4)."""
    for i, piece in enumerate(pieces):
        output[i] *= piece.density * np.exp(1j * piece.closest_ns * omega)


def _work_metadata(plans: list[GaussPoints | _FilonPanels], *, bands: _BandSum, order: int,
                   bounded_mapping: bool) -> dict:
    """Report quadrature counts and mapping size in the batch metadata format."""
    grids = [plan for plan in plans if isinstance(plan, _FilonPanels)]
    return dict(filon_order=order, panels=sum(plan.panels for plan in grids),
                filon_queries=len(grids), gauss_queries=len(plans) - len(grids),
                spectral_point_evaluations=int(bands.points), max_coefficient_plane_bytes=int(bands.max_plane_bytes),
                bounded_mapping=bool(bounded_mapping), clock_actual=True, beta_actual=True)


def backward_ge2_filon_many(kernel: TransportKernel, bundle: _FlightBundle,
                            queries: Sequence[TrackIntegral | tuple], *, order: int = RULE.order,
                            bounded_mapping: bool = True, allow_gauss: bool = False,
                            spectral: _SpectralInputs | None = None) -> BatchSpectrum:
    r"""Integrate every query over all bands, mapping one wavelength plane at a time.

    Parameters
    ----------
    kernel : TransportKernel
        Acceptance, area and wavelength rule.
    bundle : dict
        Flight-referenced RTE pack from :meth:`lighthit.ge2_kernel_store.Ge2KernelStore.bundle`.
        Contains log radial knots, source and acceptance degrees, angular
        frequencies (rad/ns), band speeds (m/ns), absorption (1/m), spline
        coefficients and the phase convention.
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
        to bound the backward Jacobian by twice the band speed.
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
    >>> query = TrackIntegral(rho_m=5., look=np.array([0., 0., 1.]), beta=1.,
    ...                       clock_ns_per_m=4., low_m=-3., high_m=0., density=1., closest_ns=0.)
    >>> filon = backward_ge2_filon_many(kernel, bundle=bundle, queries=[query]).spectrum_pe
    >>> filon.shape
    (1, 3)
    >>> gauss = backward_ge2_filon_many(kernel, bundle=bundle, queries=[query], allow_gauss=True).spectrum_pe
    >>> bool(np.allclose(filon[:, 0], gauss[:, 0], atol=0, rtol=1e-5))
    True
    """
    if order not in _FILON_ORDERS:
        raise ValueError("unsupported Filon order")
    if bundle["phase"] != "flight":
        raise ValueError("Filon needs flight-referenced RTE coefficients")
    nodes = _spectral_nodes(kernel, bundle=bundle, spectral=spectral)
    pieces = [_checked_query(query) for query in queries]

    # 1. Geometry and quadrature are common to all bands.
    plans = [_plan(piece, bundle, order=order, allow_gauss=allow_gauss) for piece in pieces]
    # 2–3. Evaluate the amplitude and integrate it with the flight phase.
    bands = _sum_bands(kernel, bundle, pieces=pieces, plans=plans, nodes=nodes, bounded_mapping=bounded_mapping)
    # 4. Restore the light per metre and time of closest approach.
    _restore_source(bands.spectrum, pieces=pieces, omega=bundle["omega"])
    return BatchSpectrum(bands.spectrum, _work_metadata(plans, bands=bands, order=order,
                                                        bounded_mapping=bounded_mapping))
