"""Direct light (order 0) of Cherenkov steps: central ray times the OM's solid angle.

A step shorter than the window ``R/sin(theta)`` of the OM sphere is a point
emitter whose light lies on the cone ``cos theta(lambda) = 1/(beta n(lambda))``.
For an emission point ``x``, a step direction ``d`` and an OM sphere (centre
``y``, radius ``R``) at distance ``r``, put ``alpha = angle(d, y - x)`` and
``rho = asin(R/r)``. The rays entering the sphere fill the cap of angular radius
``rho`` around the central ray; the cone crosses it along a chord, so the cap
average of the photons per steradian, written directly in wavelength, is

    Q = A acc(c) / (pi R^2) * Omega / (pi^2 rho^2)
        * int dlambda S eps exp(-mu_t r) g(mu_t R) sqrt(rho^2 - (theta(lambda) - alpha)^2) / sin(theta)

with ``S = (c0 + c2/n^2)/lambda^2`` (photons per nm), ``Omega = 2 pi (1 - sqrt(1 -
R^2/r^2))``, ``acc`` the kernel's Legendre acceptance (``TransportKernel.acceptance``)
at the central ray and
``g(x) = 2/x^2 ((x - 1) e^x + 1)`` the mean of ``exp(mu_t sqrt(R^2 - b^2))`` over
the disk of impact parameters (light counted at the first entry into the glass).
For ``rho -> 0`` this is the central-ray formula
``dN/dOmega (alpha) A acc eps exp(-mu_t r) / r^2`` with
``dN/dOmega = S / (2 pi |d cos(theta)/d lambda|)``.

The wavelength integral runs over the interval where ``|theta - alpha| < rho``,
split at the knots of the medium and of the OM efficiency tables; the two end
pieces use ``lambda = l0 + (l1 - l0)(1 - cos(pi s))/2`` with Gauss-Legendre in
``s``, which integrates the square-root ends smoothly, the inner pieces plain
Gauss-Legendre. The arrival time is ``t_emit + (r - s) n_g/c``; the entry depth
``s`` has density ``2 s / R^2`` on ``[0, R]`` and its light is split between the
two bins it can reach. A step is divided into ``ceil(L / piece_m)`` points.

OMs are found per point through their strings: each string is a vertical line
through the mean position of its OMs, the cone band is widened by
``(R + d)/(h - d)`` (``d`` the largest horizontal offset of an OM from that line,
``h`` the horizontal distance), the cone-line intersection is a quadratic in
height, and only OMs within the resulting height intervals are tested. A pair is
skipped when an upper bound of its charge (``S <= c0/lambda^2``, semicircle
``<= rho``, ``sin theta >= sin theta_min``, the largest ``eps g / lambda^2`` and the
smallest ``mu_t``) is below ``pair_tolerance_pe``; the skipped bounds are summed
per OM and reported.

Its accuracy against the exact entry integral over the glass sphere is in
docs/direct-ring.md.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
from time import perf_counter

import numpy as np

from .constants import C_VACUUM_M_PER_NS
from . import vmf
from ._direct_ring_numba import Clock, Numerics, Steps, Tables, order0


@dataclass(frozen=True)
class CapBand:
    """Table of the chord of the OM cap through a cone spread across it (:func:`band_table`).

    The spread ``y`` (in cap radii) runs log-spaced over ``rows`` from ``sigma_min`` to
    ``sigma_max``, the offset ``|x|`` uniformly over ``cols`` on ``[0, 1 + x_over_sigmas y]``.
    The semicircle is cut into cells of width ``min(y / cells_per_sigma, cell_max)``.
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
    """Numerical choices of the direct-ring order 0.

    Steps with a spread direction: ``spread_peak_margin`` multiplies the largest of seven
    samples of the cone's direction density (within two spread sigmas of the cone) to bound
    it from above (the samples lie at most 2.6 % below the peak for kappa 0.5-1e5 and cone
    angles 0.05-1.4 rad; test_direct_ring checks it); one angular factor serves all
    wavelength sub-bands when the spread exceeds ``spread_shared_ratio`` times the cone band.
    The vMF-smeared cone is averaged over the cap with ``cap_nodes`` Gauss-Legendre nodes in
    the squared cap radius for a spread below ``cap_mid_y`` cap radii, below
    ``spread_switch`` and above (0: the centre of the cap alone).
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

    def __post_init__(self):
        if not (self.piece_m > 0 and self.table_step_nm > 0 and self.pair_tolerance_pe >= 0):
            raise ValueError("positive piece_m, table_step_nm and nonnegative pair_tolerance_pe required")
        if min(int(self.end_nodes), int(self.inner_nodes), int(self.chunks),
               int(self.spread_nodes)) < 1 or int(self.acceptance_nodes) < 3:
            raise ValueError("node, chunk and acceptance counts must be positive")
        if not (self.spread_switch > 0 and self.spread_sigmas > 0 and self.spread_peak_margin >= 1
                and self.spread_shared_ratio > 0 and int(self.spread_subband_nodes) >= 1):
            raise ValueError("positive spread settings and spread_peak_margin >= 1 required")


@lru_cache(maxsize=4)
def band_table(band: CapBand):
    """``c(x, y) = int_{-1}^{1} sqrt(1 - t^2) N(t - x; y) dt`` (``N`` the normal density of
    standard deviation ``y``): the chord of the OM cap (radius 1) through a cone whose
    position across the cap is spread by ``N``, on the grid of ``band``. The semicircle is
    cut into cells of exact mass, each spread uniformly and convolved exactly with ``N``.
    Returns the table, ``y`` of its first row and the step of ``log y``."""
    from scipy.special import ndtr
    rows, cols, y0, y1 = int(band.rows), int(band.cols), float(band.sigma_min), float(band.sigma_max)
    ys = y0 * (y1 / y0) ** (np.arange(rows) / (rows - 1))
    table = np.empty((rows, cols))
    for i, y in enumerate(ys):
        h = min(y / band.cells_per_sigma, band.cell_max)
        edges = np.linspace(-1.0, 1.0, int(np.ceil(2.0 / h)) + 1)
        F = 0.5 * (edges * np.sqrt(1.0 - edges ** 2) + np.arcsin(edges))
        density = np.diff(F) / np.diff(edges)
        x = np.linspace(0.0, 1.0 + band.x_over_sigmas * y, cols)
        upper = ndtr((edges[1:][None, :] - x[:, None]) / y)
        lower = ndtr((edges[:-1][None, :] - x[:, None]) / y)
        table[i] = ((upper - lower) * density[None, :]).sum(axis=1)
    table.setflags(write=False)
    return table, y0, float(np.log(y1 / y0) / (rows - 1))


class RingTables:
    """Medium, OM and string tables of one kernel for :func:`direct_ring`."""

    def __init__(self, kernel, config: RingConfig):
        detector, medium = kernel.detector, kernel.medium
        low, high = kernel.config.wavelength_range_nm or medium.wavelength_range_nm
        self.lam0, self.dlam = float(low), float(config.table_step_nm)
        count = int(np.ceil((high - low) / self.dlam)) + 1
        lam = self.lam0 + self.dlam * np.arange(count)
        lam[-1] = min(lam[-1], high)
        sample = medium.sample(lam)
        self.n = np.ascontiguousarray(sample["phase_index"], float)
        if not np.all(np.diff(self.n) < 0):
            raise ValueError("the direct ring needs a phase index decreasing with wavelength")
        self.ng = np.ascontiguousarray(sample["group_index"], float)
        self.mu = np.ascontiguousarray(sample["absorption_per_m"] + sample["scattering_per_m"], float)
        radius = np.asarray(getattr(detector.receiver_surface, "radius_m", np.nan), float)
        radius = np.broadcast_to(radius, (len(detector.positions_m),))
        if not np.all(np.isfinite(radius)) or np.ptp(radius) > 0:
            raise ValueError("the direct ring needs one sphere radius for every OM")
        self.R = float(radius[0])
        x = self.mu * self.R
        g = 2.0 / x ** 2 * ((x - 1.0) * np.exp(x) + 1.0)
        efficiency = np.asarray(detector.spectral_weight(lam), float)
        self.eg = np.ascontiguousarray(efficiency * g)
        knots = [np.asarray(medium.wavelength_nm, float)]
        extra = getattr(detector.spectral_efficiency, "wavelength_knots_nm", None)
        if extra is not None:
            knots.append(np.asarray(extra, float))
        knots = np.unique(np.concatenate(knots))
        self.knots = np.ascontiguousarray(knots[(knots > low) & (knots < high)])
        # the kernel's Legendre acceptance, as in every other order-0 path:
        # A(x) = sum (2l+1) alpha_l P_l(x) / (4 pi), x = cos(ray, -orientation)
        alpha = np.asarray(kernel.acceptance()["alpha"], float)
        ell = np.arange(len(alpha))
        cosines = np.linspace(-1.0, 1.0, int(config.acceptance_nodes))
        values = np.polynomial.legendre.legval(cosines, (2 * ell + 1) * alpha / (4 * np.pi))
        self.acc = np.ascontiguousarray(np.maximum(values, 0.0))
        self.pos = np.ascontiguousarray(detector.positions_m, float)
        self.ori = np.ascontiguousarray(detector.orientations, float)
        self.area = np.ascontiguousarray(detector.effective_area_m2, float)
        self.n_max, self.n_min = float(self.n.max()), float(self.n.min())
        self.spec_max = float(np.max(self.eg / lam ** 2))
        self.mu_min = float(self.mu.min())
        self.band, self.band_y0, self.band_dly = band_table(config.band)
        self.band_xo, self.band_y1 = float(config.band.x_over_sigmas), float(config.band.sigma_max)
        self._sub_bands(lam, config)
        self._strings(detector)

    def packed(self):
        """The tables as the kernel takes them (:class:`lighthit._direct_ring_numba.Tables`)."""
        return Tables(*(getattr(self, name) for name in Tables._fields))

    def _sub_bands(self, lam, config):
        """Light of the wavelength sub-bands for steps with a wide spread: per sub-band the
        light-weighted phase index and group speed, and on ``r = j dr``
        ``int eps g exp(-mu r) / lambda^2 dlambda`` (``sub_ln0``, last row the sum) and the
        same with ``/ n^2`` (``sub_ln2``); ``spread_subband_nodes`` Gauss-Legendre nodes
        between the knots."""
        edges = np.linspace(lam[0], lam[-1], int(config.spread_subbands) + 1)
        x, w = np.polynomial.legendre.leggauss(int(config.spread_subband_nodes))
        dr, r_max = float(config.spread_dr_m), float(config.spread_r_max_m)
        r = dr * np.arange(int(np.ceil(r_max / dr)) + 1)
        n_sub, vg, ln0, ln2 = [], [], [], []
        total = np.zeros(len(r))
        for k in range(len(edges) - 1):
            cuts = np.unique(np.concatenate([[edges[k], edges[k + 1]],
                                             self.knots[(self.knots > edges[k]) & (self.knots < edges[k + 1])]]))
            nodes = np.concatenate([0.5 * (b - a) * x + 0.5 * (a + b) for a, b in zip(cuts[:-1], cuts[1:])])
            weights = np.concatenate([0.5 * (b - a) * w for a, b in zip(cuts[:-1], cuts[1:])])
            n = np.interp(nodes, lam, self.n)
            ng = np.interp(nodes, lam, self.ng)
            mu = np.interp(nodes, lam, self.mu)
            eg = np.interp(nodes, lam, self.eg)
            base = weights * eg / nodes ** 2
            n_sub.append(float((base * n).sum() / base.sum()))
            vg.append(C_VACUUM_M_PER_NS / float((base * ng).sum() / base.sum()))
            att = np.exp(-mu[None, :] * r[:, None])
            t0 = (base[None, :] * att).sum(axis=1)
            t2 = (base[None, :] / n[None, :] ** 2 * att).sum(axis=1)
            total += t0
            ln0.append(t0)
            ln2.append(t2)
        ln0.append(total)
        self.sub_n = np.ascontiguousarray(n_sub, float)
        self.sub_vg = np.ascontiguousarray(vg, float)
        self.sub_ln0 = np.ascontiguousarray(np.array(ln0), float)
        self.sub_ln2 = np.ascontiguousarray(np.array(ln2), float)
        self.sub_dr = dr

    def _strings(self, detector):
        ids = getattr(detector, "identifiers", None) or {}
        if "string_id" in ids:
            key = np.asarray(ids["string_id"], np.int64)
            if "cluster_id" in ids:
                key = key + 100000 * np.asarray(ids["cluster_id"], np.int64)
        else:
            key = np.arange(len(self.pos))    # every OM its own line: exact, slower
        cx, cy, dev, start, count, order = [], [], [], [], [], []
        for value in np.unique(key):
            members = np.flatnonzero(key == value)
            members = members[np.argsort(self.pos[members, 2], kind="stable")]
            centre = self.pos[members, :2].mean(axis=0)
            cx.append(centre[0])
            cy.append(centre[1])
            dev.append(float(np.linalg.norm(self.pos[members, :2] - centre, axis=1).max()))
            start.append(len(order))
            count.append(len(members))
            order.extend(members.tolist())
        self.s_cx, self.s_cy, self.s_dev = np.array(cx), np.array(cy), np.array(dev)
        self.s_start = np.array(start, np.int64)
        self.s_count = np.array(count, np.int64)
        self.om_order = np.array(order, np.int64)
        self.om_z = np.ascontiguousarray(self.pos[self.om_order, 2])


def ring_unavailable(kernel):
    """Why :func:`direct_ring` cannot serve ``kernel`` (``None`` when it can).

    It needs one sphere radius for every OM and uniform time bins.
    """
    detector = kernel.detector
    radius = np.asarray(getattr(detector.receiver_surface, "radius_m", np.nan), float)
    radius = np.broadcast_to(radius, (len(detector.positions_m),))
    if not np.all(np.isfinite(radius)) or np.ptp(radius) > 0:
        return "OMs without one common sphere radius"
    edges = np.asarray(kernel.config.relative_time_edges_ns, float)
    if len(edges) < 2 or not np.allclose(np.diff(edges), edges[1] - edges[0], rtol=0,
                                         atol=1e-9 * abs(edges[1] - edges[0])):
        return "non-uniform time bins"
    return None


def require_ring(kernel):
    """Raise ``ValueError`` when :func:`direct_ring` cannot serve ``kernel``."""
    reason = ring_unavailable(kernel)
    if reason is not None:
        raise ValueError(f"order 0 is the direct ring, which needs every OM to be a sphere of "
                         f"one radius (DetectorArray.receiver_surface) and uniform time bins; "
                         f"this kernel has {reason}")


_TABLES = {}


def ring_numerics(config: RingConfig):
    """The numerical choices of ``config`` as the kernel takes them (Gauss-Legendre nodes
    and numbers, :class:`lighthit._direct_ring_numba.Numerics`)."""
    def nodes(count):
        return np.polynomial.legendre.leggauss(int(count)) if count else (np.empty(0), np.empty(0))
    narrow, mid, wide = (nodes(m) for m in config.cap_nodes)
    return Numerics(*nodes(config.end_nodes), *nodes(config.inner_nodes), float(config.piece_m),
                    float(config.pair_tolerance_pe), float(config.spread_switch),
                    float(config.spread_sigmas), *nodes(config.spread_nodes),
                    float(np.radians(config.band_sigma_deg)), *wide, *mid, *narrow,
                    float(config.spread_peak_margin), float(config.spread_shared_ratio),
                    float(config.cap_mid_y), int(config.chunks))


def ring_tables(kernel, config: RingConfig):
    """Tables of ``kernel`` (kept per kernel object and configuration)."""
    key = (id(kernel), id(kernel.detector), id(kernel.medium), config.table_step_nm,
           config.acceptance_nodes, config.spread_subbands, config.spread_dr_m, config.spread_r_max_m,
           config.spread_subband_nodes, config.band)
    entry = _TABLES.get(key)
    if entry is None or entry[0] is not kernel:
        entry = (kernel, RingTables(kernel, config))
        _TABLES.clear()
        _TABLES[key] = entry
    return entry[1]


def step_spread_angles(elements):
    """Per element: transverse angular sigma ``sqrt(r'/kappa)`` of its direction and the vMF
    ``kappa`` (0 and 0 for sharp elements), from ``direction_kappa``."""
    n = len(elements)
    kappa = getattr(elements, "direction_kappa", None)
    if kappa is None:
        return np.zeros(n), np.zeros(n)
    kappa = np.asarray(kappa, float)
    _, b = vmf.moments(kappa)
    spread = np.isfinite(kappa)
    return (np.ascontiguousarray(np.where(spread, np.sqrt(b), 0.0), float),
            np.ascontiguousarray(np.where(spread, kappa, 0.0), float))


def direct_ring(kernel, source, time_origin_ns, relative_edges_ns, *, config=None):
    """Order 0 of spectral elements: ``(charge_pe, bins_pe, metadata)`` for every OM."""
    config = config or RingConfig()
    began = perf_counter()
    elements = kernel._source_elements(source)
    if elements.cone_model != "spectral":
        raise ValueError("the direct ring requires spectral cones (cone_model='spectral')")
    tables = ring_tables(kernel, config)
    edges = np.asarray(relative_edges_ns, float)
    width = float(edges[1] - edges[0])
    if len(edges) < 2 or not np.allclose(np.diff(edges), width, rtol=0, atol=1e-9 * abs(width)):
        raise ValueError("the direct ring needs uniform time bins")
    origins = np.ascontiguousarray(np.broadcast_to(np.asarray(time_origin_ns, float),
                                                   (len(tables.pos),)))
    sigma, kappa = step_spread_angles(elements)
    c = np.ascontiguousarray
    steps = Steps(c(elements.start_m, float), c(elements.direction, float), c(elements.length_m, float),
                  c(elements.coefficient0, float), c(elements.coefficient2, float), c(elements.beta, float),
                  c(elements.start_ns, float), c(elements.end_ns, float), sigma, kappa)
    clock = Clock(origins, float(edges[0]), width, len(edges) - 1)
    charge, bins, skipped, pairs, tested = order0(steps, tables.packed(), clock, ring_numerics(config))
    metadata = dict(method="direct ring: central ray times the cap of the OM sphere",
                    elements=len(elements), pairs=int(pairs), om_tests=int(tested),
                    pair_tolerance_pe=float(config.pair_tolerance_pe),
                    skipped_bound_max_pe=float(skipped.max(initial=0.0)),
                    skipped_bound_sum_pe=float(skipped.sum()),
                    elapsed_seconds=perf_counter() - began)
    return charge, bins, metadata
