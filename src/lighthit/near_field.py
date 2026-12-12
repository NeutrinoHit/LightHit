"""Order >=2 light of source points closer to an OM than the RTE tables reach.

The prepared order >=2 kernels are tabulated from the radial minimum of the
cache (3 m) outwards. A track that passes an OM closer than that has source
points the tables do not cover. The routes leave those points out of their
own order >=2 sums and this module adds them back with an explicit
approximation, the *near-field clamp*:

    G>=2(r, directions) ~= G>=2(r_min, same directions),   r < r_min,

with the flight phase (arrival time) of the actual distance ``r``. Directions
(source cone, OM orientation) are exact. The clamp rests on the bounded
behaviour of multiply scattered light near its source: the probability of two
scatterings within ``r`` grows as ``r**2`` while the geometric dilution falls
as ``r**-2``, so the order >=2 Green function tends to a finite, slowly
varying limit as ``r -> 0`` instead of the ``r**-2`` growth of direct light.
Its error is the variation of ``G>=2`` between ``r`` and ``r_min``.

Each OM that uses the clamp is reported (never silently): the route metadata
gets ``near_field`` (OM indices, the clamped charge) and a ``RuntimeWarning``
names the OMs. Orders 0 and 1 are not affected: they are computed in physical
space without the radial table.
"""
from dataclasses import dataclass, field
import warnings

import numpy as np
from numba import njit, prange

from .muon.track_ge2_primitive import cone_many_looks


@dataclass
class NearFieldGe2:
    """Clamped order >=2 of the near source portions, per OM."""
    oms: np.ndarray                 # OM indices that have near source points
    charge_pe: np.ndarray           # (n,) clamped order >=2 charge
    spectrum_pe: np.ndarray         # (frequency, n) relative to time_origin_ns
    metadata: dict = field(default_factory=dict)


def near_portions(positions_m, source, radius_m):
    """Element portions within ``radius_m`` of each OM.

    Returns {om: [(element, s0, s1), ...]} with ``s`` measured along the
    element from its start.
    """
    from scipy.spatial import cKDTree
    positions = np.asarray(positions_m, float)
    start = np.asarray(source.start_m, float)
    direction = np.asarray(source.direction, float)
    length = np.asarray(source.length_m, float)
    middle = start + 0.5 * length[:, None] * direction
    nearest, _ = cKDTree(positions).query(middle, k=1)
    candidates = np.flatnonzero(nearest < radius_m + 0.5 * length)
    portions = {}
    if not len(candidates):
        return portions
    tree = cKDTree(positions)
    for index in candidates:
        reach = radius_m + 0.5 * length[index]
        for om in tree.query_ball_point(middle[index], reach):
            delta = positions[om] - start[index]
            z = float(delta @ direction[index])
            rho2 = max(float(delta @ delta) - z * z, 0.)
            if rho2 >= radius_m * radius_m:
                continue
            half = np.sqrt(radius_m * radius_m - rho2)
            s0, s1 = max(z - half, 0.), min(z + half, float(length[index]))
            if s1 > s0:
                portions.setdefault(int(om), []).append((int(index), s0, s1))
    return portions


def _harmonics(source, index, wavelength_nm, phase_index, degree):
    """Spectral cone harmonics per unit coefficient0 of the elements ``index`` (k, band, l)."""
    from scipy.special import eval_legendre
    index = np.atleast_1d(np.asarray(index, np.int64))
    ell = np.arange(degree + 1)
    norm = np.sqrt((2 * ell + 1) / (4 * np.pi))
    beta = np.asarray(source.beta, float)[index]
    c0 = np.asarray(source.coefficient0, float)[index]
    ratio = np.where(c0 > 0, np.asarray(source.coefficient2, float)[index] / np.where(c0 > 0, c0, 1.), 0.)
    frozen = source.cone_model == "frozen"
    out = np.zeros((len(index), len(wavelength_nm), degree + 1))
    for band, (wavelength, phase) in enumerate(zip(wavelength_nm, phase_index)):
        cone_phase = source.reference_phase_index if frozen else phase
        yield_ = (1 + ratio / cone_phase ** 2) / wavelength ** 2
        ok = (beta * cone_phase > 1) & (yield_ > 0)
        if np.any(ok):
            out[ok, band] = norm[None, :] * eval_legendre(
                ell[None, :], 1 / (beta[ok, None] * cone_phase)) * yield_[ok, None]
    return out


def _portion_spectra(impact, looks, harmonics, area, u, w, first, clock, closest, density,
                     weights, alpha, bundle, norm, omega, low, high):
    """Clamped order >=2 spectrum of every near portion (numba, parallel over portions)."""
    return _portions_numba(impact, looks, harmonics, area, u, w, first, clock, closest, density,
                           weights, np.asarray(alpha, float), bundle["pair_lambda"],
                           bundle["pair_mu"], bundle["log_r"], bundle["coefficients"],
                           bundle["absorption"], bundle["speed"], omega,
                           bundle["phase"] == "flight", norm, int(bundle["acceptance_degree"]),
                           float(low), float(high))


def near_field_ge2(kernel, source, bundle, *, time_origin_ns, radius_m=None,
                   panel_m=0.05, gauss_order=6):
    """Clamped order >=2 of every source portion closer than ``radius_m``.

    ``bundle`` is the order >=2 spline of the route (``Ge2KernelStore.bundle``
    on the kernel's frequencies, flight-referenced); ``radius_m`` defaults to
    its radial minimum. ``time_origin_ns`` is the per-OM clock of the
    response the result is added to. All portions are evaluated in one
    parallel pass (``cone_many_looks`` of the muon primitive per portion).
    """
    from ._directional_numba import wigner_start_norms
    low = float(np.exp(bundle["log_r"][0]))
    high = float(np.exp(bundle["log_r"][-1]))
    radius = low if radius_m is None else float(radius_m)
    omega = np.asarray(bundle["omega"], float)
    detector = kernel.detector
    positions = np.asarray(detector.positions_m, float)
    n = len(positions)
    origins = np.asarray(time_origin_ns, float)
    if origins.shape != (n,) or not np.isfinite(origins).all():
        raise ValueError("one finite time origin per OM required")
    wave = kernel.wavelength
    sample = kernel.medium.sample(wave.wavelength_nm)
    efficiency = kernel.detector.spectral_weight(wave.wavelength_nm)
    weights = np.asarray(wave.weight_nm, float) * np.asarray(efficiency, float)
    if len(weights) != len(bundle["absorption"]):
        raise ValueError("spectral arrays do not match cache")
    alpha = kernel.acceptance()["alpha"]
    area = np.broadcast_to(np.asarray(detector.effective_area_m2, float), (n,))
    nodes, gauss = np.polynomial.legendre.leggauss(int(gauss_order))
    charge = np.zeros(n)
    spectrum = np.zeros((len(omega), n), complex)
    portions = near_portions(positions, source, radius)
    rows = [(om, index, s0, s1) for om, parts in portions.items() for index, s0, s1 in parts]
    elements = 0
    if rows:
        om = np.array([r[0] for r in rows], np.int64)
        index = np.array([r[1] for r in rows], np.int64)
        s0 = np.array([r[2] for r in rows], float)
        s1 = np.array([r[3] for r in rows], float)
        harmonics = _harmonics(source, index, wave.wavelength_nm, sample["phase_index"],
                               int(bundle["degree"]))
        keep = np.any(harmonics.reshape(len(rows), -1) != 0, axis=1)
        om, index, s0, s1, harmonics = om[keep], index[keep], s0[keep], s1[keep], harmonics[keep]
        elements = int(len(om))
    if elements:
        axis = np.asarray(source.direction, float)[index]
        delta = positions[om] - np.asarray(source.start_m, float)[index]
        z = np.einsum("ij,ij->i", delta, axis)
        radial = delta - z[:, None] * axis
        rho = np.linalg.norm(radial, axis=1)
        through = rho < 1e-9
        if np.any(through):
            # The line goes through the OM centre: any transverse axis.
            trial = np.where(np.abs(axis[through, :1]) < .9, [[1., 0., 0.]], [[0., 1., 0.]])
            radial[through] = trial - np.einsum("ij,ij->i", trial, axis[through])[:, None] * axis[through]
            rho[through] = 1e-9
        ex = radial / np.linalg.norm(radial, axis=1)[:, None]
        ey = np.cross(axis, ex)
        normal = np.asarray(detector.orientations, float)[om]
        looks = -np.stack([np.einsum("ij,ij->i", normal, ex), np.einsum("ij,ij->i", normal, ey),
                           np.einsum("ij,ij->i", normal, axis)], axis=1)
        if not np.allclose(np.linalg.norm(looks, axis=1), 1.):
            raise ValueError("looks must be unit vectors")
        # Points as u = z - s (OM minus source along the axis), panels of panel_m.
        count = np.maximum(1, np.ceil((s1 - s0) / panel_m).astype(np.int64))
        first = np.r_[0, np.cumsum(count * len(nodes))].astype(np.int64)
        u = np.empty(first[-1])
        w = np.empty(first[-1])
        for k in range(elements):
            edges = np.linspace(z[k] - s1[k], z[k] - s0[k], count[k] + 1)
            half = np.diff(edges) / 2
            u[first[k]:first[k + 1]] = (edges[:-1, None] + half[:, None] * (nodes + 1)).ravel()
            w[first[k]:first[k + 1]] = (half[:, None] * gauss).ravel()
        length = np.asarray(source.length_m, float)[index]
        clock = (np.asarray(source.end_ns, float)[index] - np.asarray(source.start_ns, float)[index]) / length
        density = np.asarray(source.coefficient0, float)[index] / length
        # Emission at s = z - u, time start + s * clock.
        closest = np.asarray(source.start_ns, float)[index] + z * clock - origins[om]
        parts = _portion_spectra(rho, looks, np.ascontiguousarray(harmonics), area[om].copy(), u, w,
                                 first, clock, closest, density, weights, alpha, bundle,
                                 wigner_start_norms(int(bundle["acceptance_degree"])), omega, low, high)
        for k in range(elements):          # in portion order, as before
            spectrum[:, om[k]] += parts[k]
            charge[om[k]] += parts[k, 0].real
    oms = np.array(sorted(portions), int)
    metadata = dict(
        radius_m=radius, table_radial_minimum_m=low, oms=oms.tolist(),
        charge_pe=[float(charge[om]) for om in oms], elements=elements,
        approximation="order >=2 Green function clamped at the table radial minimum "
                      "along the same directions; flight time of the actual distance",
        panel_m=float(panel_m), gauss_order=int(gauss_order))
    return NearFieldGe2(oms, charge, spectrum, metadata)


def add_near_field(response, kernel, source, bundle, *, label=None):
    """Add the clamped near-field order >=2 to a ``HybridTransportResponse``.

    Charges of the near OMs receive it where the response computed them in
    detail (``metadata['fine_charge_mask']`` when present, else every OM);
    time bins only where it is ``active``. The OMs are recorded in
    ``response.metadata['near_field']`` and named in a ``RuntimeWarning``.
    Returns the response (changed in place).
    """
    from .readout import readout_bins
    near = near_field_ge2(kernel, source, bundle, time_origin_ns=response.time_origin_ns)
    if not len(near.oms):
        return response
    omega = np.asarray(response.omega_per_ns, float)
    if not np.allclose(np.asarray(bundle["omega"], float), omega, rtol=0, atol=1e-12):
        raise ValueError("near-field frequencies differ from the response")
    fine = response.metadata.get("fine_charge_mask")
    fine = np.ones(len(response.active), bool) if fine is None else np.asarray(fine, bool)
    oms = near.oms[fine[near.oms]]
    response.charge_components_pe[oms, 2] += near.charge_pe[oms]
    active = np.asarray(response.active, bool)
    detailed = oms[active[oms]]
    if len(detailed):
        response.components_pe[detailed, :, 2] += readout_bins(
            omega, near.spectrum_pe[:, detailed], response.relative_time_edges_ns,
            getattr(kernel.config, "readout_omega_per_ns", None))
    if response.spectrum_ge2_pe is not None:
        response.spectrum_ge2_pe[:, oms] += (
            near.spectrum_pe[:, oms]
            * np.exp(1j * omega[:, None] * np.asarray(response.time_origin_ns)[None, oms]))
    record = dict(near.metadata, label=label, charge_added_oms=oms.tolist(),
                  bins_added_oms=detailed.tolist())
    response.metadata.setdefault("near_field", []).append(record)
    ids = kernel.detector.identifiers.get("uid") if kernel.detector.identifiers else None
    named = near.oms.tolist() if ids is None else [int(np.asarray(ids)[i]) for i in near.oms]
    warnings.warn(
        f"{len(near.oms)} OMs have source points closer than the {near.metadata['radius_m']:g} m "
        f"radial minimum of the order >=2 tables (OM {'uid' if ids is not None else 'index'} "
        f"{named}); their order >=2 near part uses the near-field clamp "
        f"({sum(near.metadata['charge_pe']):.3g} pe), see metadata['near_field']",
        RuntimeWarning, stacklevel=2)
    return response


@njit(cache=True, parallel=True)
def _portions_numba(impact, looks, harmonics, area, u, w, first, clock, closest, density, weights,
                    alpha, pair_lambda, pair_mu, log_r, coefficients, absorption, velocity, omega,
                    flight, start_norm, max_out, low, high):
    count = len(impact)
    out = np.zeros((count, len(omega)), np.complex128)
    for k in prange(count):
        points = u[first[k]:first[k + 1]]
        values = cone_many_looks(impact=impact[k], u=points, looks=looks[k:k + 1], harmonics=harmonics[k],
                                 weights=weights * area[k], alpha=alpha, pair_lambda=pair_lambda, pair_mu=pair_mu,
                                 log_r=log_r, coefficients=coefficients, absorption=absorption, velocity=velocity,
                                 omega=omega, flight=flight, start_norm=start_norm, max_out=max_out,
                                 radial_low=low, radial_high=high, clamp_low=0.)
        for f in range(len(omega)):
            total = 0j
            for q in range(len(points)):
                angle = -points[q] * clock[k] * omega[f]
                total += w[first[k] + q] * values[0, q, f] * (np.cos(angle) + 1j * np.sin(angle))
            angle = omega[f] * closest[k]
            out[k, f] = density[k] * (np.cos(angle) + 1j * np.sin(angle)) * total
    return out
