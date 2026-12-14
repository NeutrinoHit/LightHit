r"""Order :math:`\ge 2` of source points inside the radial minimum of the RTE cache.

Why
---
The prepared tables start at the radial minimum (3 m for the cache in
docs/transport-kernel.md). The shower and muon routes exclude closer
points from their ordinary order >=2 sums. Here the original elements
supply those missing portions. Orders 0 and 1 use physical space and
are unaffected. For the primary, the shell cut uses fitted chords, while
the correction integrates original steps.

Notation
--------
======================  ======================================  =====
symbol                  name                                    unit
======================  ======================================  =====
:math:`s,z`             distance along element, OM projection   m
:math:`\rho,u`          impact, z minus s                       m
:math:`r,R`             actual distance, radial minimum          m
:math:`v,\alpha`        band speed, emission clock              m/ns, ns/m
:math:`G_b(r)`          band response without flight phase      pe/nm
======================  ======================================  =====

Method
------
1. **Portions** (:func:`near_portions`). Solve
   :math:`\rho^2+(z-s)^2<R^2` on the finite element.
2. **Cones**. At each wavelength keep the actual direction and positive
   yield of each open cone. Express the OM look in the element frame.
3. **Clamp** (:func:`near_field_ge2`). Integrate by Gauss panels with
   :math:`G_b(r)\simeq G_b(R)` along the same directions, including the
   flight and emission phase :math:`e^{i\omega(r/v+t_c-\alpha u)}`
   at the actual distance r.
4. **Add** (:func:`add_near_field`). Record every affected OM and its
   charge in near_field metadata and issue a RuntimeWarning naming the OMs.
   Add charge on detailed receivers and bins on active detailed receivers.

Bound
-----
Two local scatterings within distance r have probability of order
:math:`r^2`, compensating the :math:`r^{-2}` geometric dilution of direct
light. This motivates a finite, slowly varying limit near the source.
It does not prove a flat response. At fixed directions the point error
is exactly :math:`|G_b(r)-G_b(R)|` since the phase has unit modulus.
For a differentiable continuation it is at most
:math:`(R-r)\sup_{[r,R]}|\partial_r G_b|`, zero on the boundary.
Integrating the bound against the nonnegative source density and summing
bands bounds the spectrum by the triangle inequality. The tables alone
cannot supply the derivative below R. See docs/transport-kernel.md,
"Near passes", and docs/muon-primary-transport.md.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple
from dataclasses import dataclass, field
import warnings

import numpy as np
from numba import njit, prange

from ._directional_numba import wigner_start_norms
from .muon.track_ge2_primitive import cone_many_looks
from .sources import SpectralLightElements

if TYPE_CHECKING:
    from .transport import HybridTransportResponse, TransportKernel


@dataclass(frozen=True)
class NearRule:
    """Gauss resolution measured in docs/muon-primary-transport.md, "Near passes".

    The axial limit uses a transverse displacement of one nm. The absolute
    frequency tolerance is the same as for the folded pack (docs/computation.md).
    """
    panel_m: float = .05
    order: int = 6
    axial_m: float = 1e-9
    frequency_atol_per_ns: float = 1e-12


RULE = NearRule()


class Portion(NamedTuple):
    """One interval of an element, with endpoints measured from its start."""
    element: int
    start_m: float
    end_m: float


@dataclass
class NearFieldGe2:
    """Clamped order >=2 of the near source portions, per OM."""
    oms: np.ndarray                 # OM indices that have near source points
    charge_pe: np.ndarray           # (n,) clamped order >=2 charge
    spectrum_pe: np.ndarray         # (frequency, n) relative to time_origin_ns
    metadata: dict = field(default_factory=dict)


def near_portions(positions_m: np.ndarray, source: SpectralLightElements,
                  radius_m: float) -> dict[int, list[Portion]]:
    r"""Element portions inside the sphere around each OM (step 1).

    A midpoint farther than R + L/2 cannot contribute by the triangle
    inequality. For a candidate solve the quadratic for the endpoints
    :math:`s=z\pm\sqrt{R^2-\rho^2}` and intersect with [0,L].

    Parameters
    ----------
    positions_m : (N, 3) array
        OM centres, m.
    source : SpectralLightElements
        Finite straight elements.
    radius_m : float
        Sphere radius R in m.

    Returns
    -------
    dict
        OM index to positive-length portions (element, s0, s1) in m.

    Example
    -------
    >>> from lighthit.direct_ring import example_step
    >>> source = example_step(length_m=4.)
    >>> part = near_portions(np.array([[0., 0., 2.]]), source, 1.)[0][0]
    >>> float(part.start_m), float(part.end_m)
    (1.0, 3.0)
    """
    from scipy.spatial import cKDTree
    positions = np.asarray(positions_m, float)
    start = np.asarray(source.start_m, float)
    direction = np.asarray(source.direction, float)
    length = np.asarray(source.length_m, float)
    middle = start + 0.5 * length[:, None] * direction
    tree = cKDTree(positions)
    nearest, _ = tree.query(middle, k=1)
    candidates = np.flatnonzero(nearest < radius_m + 0.5 * length)
    portions = {}
    if not len(candidates):
        return portions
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
                portions.setdefault(int(om), []).append(Portion(int(index), s0, s1))
    return portions


def _harmonics(source, index, wavelength_nm, phase_index, degree):
    r"""Spectral cone harmonics per unit coefficient0, (element, band, degree).

    The axial coefficient is :math:`\sqrt{(2\ell+1)/(4\pi)}P_\ell(1/(\beta n))`
    times :math:`(1+c_2/(c_0n^2))/\lambda^2`. A frozen cone uses its
    reference index for both factors.
    """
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


@dataclass(frozen=True)
class _Radiating:
    """Parallel arrays of the portions with at least one open, bright band."""
    om: np.ndarray
    element: np.ndarray
    start_m: np.ndarray
    end_m: np.ndarray
    harmonics: np.ndarray


def _radiating(portions, source, kernel, *, degree):
    """Step 2. Gather the harmonics and discard rows with no light at any node."""
    rows = [(om, *part) for om, parts in portions.items() for part in parts]
    om, index, start_m, end_m = map(np.asarray, zip(*rows))
    wave = kernel.wavelength.wavelength_nm
    harmonics = _harmonics(source, index, wavelength_nm=wave,
                           phase_index=kernel.medium.sample(wave)["phase_index"], degree=degree)
    keep = np.any(harmonics.reshape(len(rows), -1) != 0, axis=1)
    return _Radiating(om=om[keep], element=index[keep], start_m=start_m[keep], end_m=end_m[keep],
                      harmonics=np.ascontiguousarray(harmonics[keep]))


@dataclass(frozen=True)
class _Frame:
    """Axial projection and impact in metres and the unit OM look in the track frame."""
    z_m: np.ndarray
    rho_m: np.ndarray
    looks: np.ndarray


def _frame(rows, source, detector):
    """Use the transverse displacement and its cross product with the axis as the basis."""
    index, om = rows.element, rows.om
    positions = np.asarray(detector.positions_m, float)
    axis = np.asarray(source.direction, float)[index]
    delta = positions[om] - np.asarray(source.start_m, float)[index]
    z = np.einsum("ij,ij->i", delta, axis)
    radial = delta - z[:, None] * axis
    rho = np.linalg.norm(radial, axis=1)
    through = rho < RULE.axial_m
    if np.any(through):
        # The line goes through the OM centre. Any transverse axis works.
        # The least aligned coordinate has a projection of at most 1/sqrt(3),
        # leaving a transverse norm of at least sqrt(2/3).
        trial = np.eye(3)[np.argmin(abs(axis[through]), axis=1)]
        radial[through] = trial - np.einsum("ij,ij->i", trial, axis[through])[:, None] * axis[through]
        rho[through] = RULE.axial_m
    ex = radial / np.linalg.norm(radial, axis=1)[:, None]
    ey = np.cross(axis, ex)
    normal = np.asarray(detector.orientations, float)[om]
    looks = -np.stack([np.einsum("ij,ij->i", normal, ex), np.einsum("ij,ij->i", normal, ey),
                       np.einsum("ij,ij->i", normal, axis)], axis=1)
    if not np.allclose(np.linalg.norm(looks, axis=1), 1.):
        raise ValueError("looks must be unit vectors")
    return _Frame(z, rho, looks)


@dataclass(frozen=True)
class _Nodes:
    """Concatenated coordinates, Gauss weights in metres and offsets of each portion."""
    u_m: np.ndarray
    weights_m: np.ndarray
    first: np.ndarray


def _nodes(rows, z_m, *, panel_m, order):
    """Integrate in increasing u from z-s1 to z-s0, scaling weights by the half-width."""
    nodes, gauss = np.polynomial.legendre.leggauss(int(order))
    s0, s1 = rows.start_m, rows.end_m
    count = np.maximum(1, np.ceil((s1 - s0) / panel_m).astype(np.int64))
    first = np.r_[0, np.cumsum(count * len(nodes))].astype(np.int64)
    u = np.empty(first[-1])
    w = np.empty(first[-1])
    for k in range(len(rows.om)):
        edges = np.linspace(z_m[k] - s1[k], z_m[k] - s0[k], count[k] + 1)
        half = np.diff(edges) / 2
        u[first[k]:first[k + 1]] = (edges[:-1, None] + half[:, None] * (nodes + 1)).ravel()
        w[first[k]:first[k + 1]] = (half[:, None] * gauss).ravel()
    return _Nodes(u, w, first)


def _portion_spectra(rows, source, kernel, *, bundle, origins_ns, weights, panel_m, order):
    """Step 3. Evaluate all portions in parallel on the OM clock t_c - alpha u."""
    frame = _frame(rows, source, kernel.detector)
    nodes = _nodes(rows, frame.z_m, panel_m=panel_m, order=order)
    index, om = rows.element, rows.om
    length = np.asarray(source.length_m, float)[index]
    clock = (np.asarray(source.end_ns, float)[index] - np.asarray(source.start_ns, float)[index]) / length
    density = np.asarray(source.coefficient0, float)[index] / length
    closest = np.asarray(source.start_ns, float)[index] + frame.z_m * clock - origins_ns[om]
    areas = np.broadcast_to(np.asarray(kernel.detector.effective_area_m2, float), origins_ns.shape)
    degree = int(bundle["acceptance_degree"])
    return _portions_numba(
        impact=frame.rho_m, looks=frame.looks, harmonics=rows.harmonics, area=areas[om].copy(),
        u=nodes.u_m, w=nodes.weights_m, first=nodes.first, clock=clock, closest=closest, density=density,
        weights=weights, alpha=np.asarray(kernel.acceptance()["alpha"], float),
        pair_lambda=bundle["pair_lambda"], pair_mu=bundle["pair_mu"], log_r=bundle["log_r"],
        coefficients=bundle["coefficients"], absorption=bundle["absorption"], velocity=bundle["speed"],
        omega=np.asarray(bundle["omega"], float), flight=bundle["phase"] == "flight",
        start_norm=wigner_start_norms(degree), max_out=degree, low=float(np.exp(bundle["log_r"][0])),
        high=float(np.exp(bundle["log_r"][-1])))


def near_field_ge2(kernel: TransportKernel, source: SpectralLightElements, bundle: dict, *,
                   time_origin_ns: np.ndarray, radius_m: float | None = None,
                   panel_m: float = RULE.panel_m, gauss_order: int = RULE.order) -> NearFieldGe2:
    """Integrate clamped order >=2 of the near portions (steps 1-3).

    Parameters
    ----------
    kernel, source : TransportKernel, SpectralLightElements
        Receivers and original elements of the route.
    bundle : dict
        Flight-referenced Ge2KernelStore.bundle on the kernel frequencies.
    time_origin_ns : (N,) array
        Clock of the receiving response in ns.
    radius_m : float, optional
        Portion cut in m, the first table radius by default. The clamp
        always uses the table minimum, even with a different cut.
    panel_m, gauss_order : float, int
        Maximum width in m and nodes per panel. Every portion uses
        cone_many_looks in one parallel pass.

    Returns
    -------
    NearFieldGe2
        Charge (N,) and relative spectrum (frequencies, N) in pe.

    Example
    -------
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel, Ge2KernelStore
    >>> from lighthit.direct_ring import example_step
    >>> kernel = example_ge2_kernel()
    >>> bundle = Ge2KernelStore().bundle(kernel, np.arange(3))
    >>> near_field_ge2(kernel, example_step(), bundle, time_origin_ns=np.zeros(1)).oms.tolist()
    []
    """
    low = float(np.exp(bundle["log_r"][0]))
    radius = low if radius_m is None else float(radius_m)
    positions = np.asarray(kernel.detector.positions_m, float)
    n = len(positions)
    origins = np.asarray(time_origin_ns, float)
    if origins.shape != (n,) or not np.isfinite(origins).all():
        raise ValueError("one finite time origin per OM required")
    wave = kernel.wavelength
    efficiency = kernel.detector.spectral_weight(wave.wavelength_nm)
    weights = np.asarray(wave.weight_nm, float) * np.asarray(efficiency, float)
    if len(weights) != len(bundle["absorption"]):
        raise ValueError("spectral arrays do not match cache")

    # 1. Intersect the original steps with the inner sphere.
    portions = near_portions(positions, source, radius)
    charge = np.zeros(n)
    spectrum = np.zeros((len(bundle["omega"]), n), complex)
    elements = 0
    if portions:
        # 2. Only radiating rows need a frame and a quadrature.
        rows = _radiating(portions, source, kernel, degree=int(bundle["degree"]))
        elements = len(rows.om)
        if elements:
            # 3. Add the integrated spectra in portion order, Q = Re S(0).
            parts = _portion_spectra(rows, source, kernel, bundle=bundle, origins_ns=origins,
                                     weights=weights, panel_m=panel_m, order=gauss_order)
            for i, om in enumerate(rows.om):
                spectrum[:, om] += parts[i]
                charge[om] += parts[i, 0].real
    oms = np.array(sorted(portions), int)
    metadata = dict(
        radius_m=radius, table_radial_minimum_m=low, oms=oms.tolist(),
        charge_pe=[float(charge[om]) for om in oms], elements=elements,
        approximation="order >=2 Green function clamped at the table radial minimum "
                      "along the same directions; flight time of the actual distance",
        panel_m=float(panel_m), gauss_order=int(gauss_order))
    return NearFieldGe2(oms=oms, charge_pe=charge, spectrum_pe=spectrum, metadata=metadata)


def add_near_field(response: HybridTransportResponse, kernel: TransportKernel, source: SpectralLightElements,
                   bundle: dict, *, label: str | None = None) -> HybridTransportResponse:
    """Add the clamped near-field order >=2 to a ``HybridTransportResponse``.

    Charges of the near OMs receive it where the response computed them in
    detail (``metadata['fine_charge_mask']`` when present, else every OM);
    time bins only where it is ``active``. The OMs are recorded in
    ``response.metadata['near_field']`` and named in a ``RuntimeWarning``.

    Parameters
    ----------
    response : HybridTransportResponse
        Detailed charges, time bins and optional absolute spectrum.
    kernel, source, bundle
        Inputs of near_field_ge2 on the same OM and frequency grids.
    label : str, optional
        Route name recorded in metadata.

    Returns
    -------
    HybridTransportResponse
        The same response changed in place. The original active mask stays fixed.

    Example
    -------
    Without a near portion no fields beyond the clock are needed.

    >>> from types import SimpleNamespace
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel, Ge2KernelStore
    >>> from lighthit.direct_ring import example_step
    >>> kernel = example_ge2_kernel()
    >>> bundle = Ge2KernelStore().bundle(kernel, np.arange(3))
    >>> response = SimpleNamespace(time_origin_ns=np.zeros(1))
    >>> add_near_field(response, kernel, example_step(), bundle=bundle) is response
    True
    """
    from .readout import readout_bins
    near = near_field_ge2(kernel, source, bundle, time_origin_ns=response.time_origin_ns)
    if not len(near.oms):
        return response
    omega = np.asarray(response.omega_per_ns, float)
    if not np.allclose(np.asarray(bundle["omega"], float), omega, rtol=0, atol=RULE.frequency_atol_per_ns):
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
            readout_omega_per_ns=getattr(kernel.config, "readout_omega_per_ns", None))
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


# The full near pass at 1 m impact took 0.47 ms in synthetic water.
# NUMBA_NUM_THREADS=4 PYTHONPATH=src python scripts/measure_primary_panels.py
@njit(cache=True, parallel=True)
def _portions_numba(impact, looks, harmonics, area, u, w, first, clock, closest, density, weights,
                    alpha, pair_lambda, pair_mu, log_r, coefficients, absorption, velocity, omega,
                    flight, start_norm, max_out, low, high):
    """Integrate density times the clamped point response with emission phase exp(i omega (t_c-alpha u))."""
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
