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

Measured against :func:`lighthit.ballistic_interval.first_entry_ballistic`:
docs/direct-ring.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np

C_M_PER_NS = 0.299792458


@dataclass(frozen=True)
class RingConfig:
    """Numerical choices of the direct-ring order 0."""
    piece_m: float = 0.02
    end_nodes: int = 6
    inner_nodes: int = 2
    pair_tolerance_pe: float = 1e-9
    table_step_nm: float = 0.25
    acceptance_nodes: int = 4001
    chunks: int = 16

    def __post_init__(self):
        if not (self.piece_m > 0 and self.table_step_nm > 0 and self.pair_tolerance_pe >= 0):
            raise ValueError("positive piece_m, table_step_nm and nonnegative pair_tolerance_pe required")
        if min(int(self.end_nodes), int(self.inner_nodes), int(self.chunks)) < 1 \
                or int(self.acceptance_nodes) < 3:
            raise ValueError("node, chunk and acceptance counts must be positive")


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
        self._strings(detector)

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


_TABLES = {}


def ring_tables(kernel, config: RingConfig):
    """Tables of ``kernel`` (kept per kernel object and configuration)."""
    key = (id(kernel), id(kernel.detector), id(kernel.medium), config.table_step_nm,
           config.acceptance_nodes)
    entry = _TABLES.get(key)
    if entry is None or entry[0] is not kernel:
        entry = (kernel, RingTables(kernel, config))
        _TABLES.clear()
        _TABLES[key] = entry
    return entry[1]


def direct_ring(kernel, source, time_origin_ns, relative_edges_ns, *, config=None):
    """Order 0 of spectral elements: ``(charge_pe, bins_pe, metadata)`` for every OM."""
    from ._direct_ring_numba import order0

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
    end_x, end_w = np.polynomial.legendre.leggauss(int(config.end_nodes))
    inner_x, inner_w = np.polynomial.legendre.leggauss(int(config.inner_nodes))
    t = tables
    charge, bins, skipped, pairs, tested = order0(
        np.ascontiguousarray(elements.start_m, float), np.ascontiguousarray(elements.direction, float),
        np.ascontiguousarray(elements.length_m, float), np.ascontiguousarray(elements.coefficient0, float),
        np.ascontiguousarray(elements.coefficient2, float), np.ascontiguousarray(elements.beta, float),
        np.ascontiguousarray(elements.start_ns, float), np.ascontiguousarray(elements.end_ns, float),
        t.pos, t.ori, t.area, t.R, t.n, t.ng, t.mu, t.eg, t.lam0, t.dlam, t.knots, t.acc,
        t.n_max, t.n_min, t.spec_max, t.mu_min, origins, float(edges[0]), width, len(edges) - 1,
        end_x, end_w, inner_x, inner_w, float(config.piece_m), float(config.pair_tolerance_pe),
        t.s_cx, t.s_cy, t.s_dev, t.s_start, t.s_count, t.om_order, t.om_z, int(config.chunks))
    metadata = dict(method="direct ring: central ray times the cap of the OM sphere",
                    elements=len(elements), pairs=int(pairs), om_tests=int(tested),
                    pair_tolerance_pe=float(config.pair_tolerance_pe),
                    skipped_bound_max_pe=float(skipped.max(initial=0.0)),
                    skipped_bound_sum_pe=float(skipped.sum()),
                    elapsed_seconds=perf_counter() - began)
    return charge, bins, metadata
