r"""Isotropic point flash counted at the first entry into the glass sphere.

Why
---
A calibration laser emits an isotropic flash. As in the shower and muon
routes, a photon is counted where it first enters the OM
sphere, with the module acceptance of its direction there and the weight
:math:`A/(\pi R^2)` per entering photon. The three collision orders stay
separate. See `docs/event-and-laser.md`.

Notation
--------
========================  ========================  ===================================
Symbol                    Name                      Meaning and unit
========================  ========================  ===================================
:math:`d, R, s`           distance_m, radius_m,     centre distance, sphere radius and
                          paths_m                   first-entry path, m
:math:`c`                 head_on_cosine            cosine of the OM angle (+1 head-on)
:math:`N,\eta,A`          photons, efficiency,      band photon count, efficiency and
                          effective_area_m2         effective area (m²)
:math:`\mu_t, v`          extinction_per_m,         extinction (m⁻¹) and speed (m/ns)
                          speed_m_per_ns
:math:`\mu_a, n_g`        absorption_per_m,         absorption (m⁻¹) and group index
                          group_index
:math:`\omega`            omega_per_ns              angular frequency, rad/ns
:math:`\theta`            sin_theta, cos_theta      ray angle to the flash-to-module
                                                    line
:math:`\psi,\phi`         psi, phi                  angle at the sphere centre from the
                                                    entry normal (0 to :math:`\pi/2`)
                                                    and azimuth about the line
:math:`b`                 (not named in code)       impact parameter, m
:math:`a`                 acceptance                module acceptance of a direction
                                                    cosine, dimensionless
:math:`\alpha_\lambda`    alpha                     Legendre coefficients of :math:`a`
:math:`t_{0\lambda0,o}`   coefficients_at           first-entry table entries of order
                                                    :math:`o`
:math:`t_e`               source.time_ns            emission time, ns
========================  ========================  ===================================

Method
------
1. Place the spherical receivers about the flash. In the frame with the
   flash-to-module line as polar axis, a ray at angle :math:`\theta` has
   impact parameter :math:`b=d\sin\theta=R\sin\psi` and enters after
   :math:`s=d\cos\theta-R\cos\psi`.
2. Integrate the direct flux (order 0) over the cap. Substitution gives
   :math:`\sin\theta\,d\theta=(R/d)^2\sin\psi\cos\psi\,d\psi/\cos\theta`,
   so for directional acceptance :math:`a`,

   .. math::
       q_0 = \frac{N\eta A}{4\pi^2R^2}\left(\frac{R}{d}\right)^2
       \int_0^{\pi/2}\frac{\sin\psi\cos\psi}{\cos\theta}\,d\psi
       \int_0^{2\pi} e^{-\mu_t s}
       a(c\cos\theta+\sqrt{1-c^2}\sin\theta\cos\phi)\,d\phi.

   Use Gauss–Legendre in :math:`\psi` and the periodic trapezoid in
   :math:`\phi`. The latter is exact for cubic acceptance, since powers
   of :math:`\cos\phi` through degree three have harmonics through order
   three and the equally spaced nodes cancel those nonzero harmonics.
   As :math:`R\to0` this gives
   :math:`N\eta A a(c)e^{-\mu_t d}/(4\pi d^2)`. In that limit, the
   leading mean path shortening is :math:`2R/3`: the entry depth
   :math:`\sqrt{R^2-b^2}` is averaged with projected disk weight
   :math:`2b\,db/R^2`.
3. At each band, give each direct ray its arrival time
   :math:`t_e+s/v`. For orders 1 and ≥2, use the first-entry directional
   table (:class:`lighthit.directional.DirectionalCache` built with a
   ``receiver_surface``). Only the :math:`\ell=0` source channel of a
   point flash is populated, so for either scattered order :math:`o`,

   .. math::
       G_o(d,\omega)=\sum_\lambda \frac{\alpha_\lambda\sqrt{2\lambda+1}}
       {4\pi}\, t_{0\lambda 0,o}(d,\omega) P_\lambda(c),

   and the scattered charge spectrum of one band is
   :math:`q_o=N\eta A\,G_o`.
4. Sum over bands. Bin direct rays by their entry times and Fourier-invert
   the two scattered spectra in time relative to the fastest centre flight.

The default node counts are the doubled rules (12 → 24 polar, 8 → 16
azimuthal) tested by ``PYTHONPATH=src python scripts/measure_flash_quadrature.py``.
For synthetic acceptance :math:`a(x)=e^x`, this brings the worst spectral
error down from ``2.17e-6`` (12 × 16) or ``5.36e-8`` (24 × 8) to
``1.52e-10`` (24 × 16), in units of reference DC charge. The sweep covers
the ratios, directions and optical and phase depths listed in the script.
These are measured errors for that sweep, with no uniform bound for general
acceptance or as :math:`d\downarrow R`.

Coverage. An OM whose distance lies outside ``radial_range_m`` has no table
and gets only order 0. The run is refused if, for such an OM, the
absorption-only estimate

.. math::
    E=\sum_{\rm bands} N\eta A\,a(c)\,
    \frac{e^{-\mu_a(d-R)}}{4\pi(d-R)^2}

satisfies ``OUTSIDE_RANGE_SAFETY`` :math:`\times E \ge` threshold. :math:`E` is
the flux of a medium without scattering at the nearest point of the sphere;
the factor 10 is a hand-chosen margin (see ``docs/computation.md``), not a
measured bound.

With a single frequency node only the charge exists: the two scattered
orders are not Fourier-inverted and their time bins stay zero. The charge is
the :math:`\omega=0` entry, the first of ``omega_per_ns``.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike
from scipy.special import eval_legendre

from .constants import C_VACUUM_M_PER_NS
from .directional import DirectionalCache
from .readout import readout_bins
from .sources import IsotropicFlash

if TYPE_CHECKING:
    from .transport import FlashBands, TransportKernel, TransportResponse

# Doubling rules measured by scripts/measure_flash_quadrature.py.
DIRECT_POLAR_NODES = 2 * 12
DIRECT_AZIMUTH_NODES = 2 * 8
# Margin of the absorption-only coverage estimate E (module docstring, "Coverage"):
# a run is refused if OUTSIDE_RANGE_SAFETY * E >= threshold. Hand-chosen heuristic,
# described in docs/computation.md; no measurement supports the value 10.
OUTSIDE_RANGE_SAFETY = 10


@dataclass(frozen=True)
class DirectNodes:
    """First-entry paths (m) and weighted solid angles, both (OM, polar node)."""
    paths_m: np.ndarray
    weights: np.ndarray


@dataclass(frozen=True)
class _FlashGeometry:
    """Flash-to-module geometry, one entry per OM (D OMs).

    Attributes
    ----------
    distance_m : (D,) array
        Centre distances :math:`d`, m.
    head_on_cosine : (D,) array
        Cosines :math:`c` of the OM angle.
    inside_table : (D,) bool array
        True where :math:`d` lies in ``radial_range_m``, so the table covers the OM.
    entry_weight : (D,) array
        :math:`A/(\\pi R^2)`, the entry weight per photon entering the sphere, dimensionless.
    radius_m : float
        Sphere radius :math:`R`, m.
    receiver_contract : dict
        The receiver description of the kernel, copied into the metadata.
    """
    distance_m: np.ndarray
    head_on_cosine: np.ndarray
    inside_table: np.ndarray
    entry_weight: np.ndarray
    radius_m: float
    receiver_contract: dict


@dataclass(frozen=True)
class _DirectArrivals:
    """Direct light of one band, both arrays (D, polar node).

    ``charge_pe`` is the charge of the node and ``time_ns`` its arrival time
    :math:`t_e+s/v`.
    """
    charge_pe: np.ndarray
    time_ns: np.ndarray


@dataclass(frozen=True)
class _FlashSpectra:
    """Band-summed flash response.

    ``spectrum_pe`` is (frequency, D, order 0/1/≥2) complex, in photoelectrons.
    ``direct_arrivals`` has one entry per band. ``outside_estimate_pe`` is the
    coverage estimate :math:`E` of the module docstring, (D,), pe.
    """
    spectrum_pe: np.ndarray
    direct_arrivals: list[_DirectArrivals]
    outside_estimate_pe: np.ndarray


def direct_nodes(distance_m: ArrayLike, head_on_cosine: ArrayLike, radius_m: ArrayLike,
                 acceptance: Callable[[np.ndarray], ArrayLike], *,
                 polar_nodes: int = DIRECT_POLAR_NODES,
                 azimuth_nodes: int = DIRECT_AZIMUTH_NODES) -> DirectNodes:
    r"""Entry paths and weights of the direct flux into the sphere (step 2).

    Parameters
    ----------
    distance_m, head_on_cosine : scalar or (D,) arrays
        OM centre distances :math:`d` in m, and head-on cosines :math:`c`.
    radius_m : scalar or (D,) array
        Sphere radii :math:`R < d`, m.
    acceptance : callable
        Dimensionless :math:`a`, mapping a cosine array to a finite array of
        the same shape.
    polar_nodes, azimuth_nodes : int
        Positive quadrature orders. The module docstring gives their accuracy.

    Returns
    -------
    DirectNodes
        Both arrays have shape (D, polar_nodes). For one isotropic photon the
        weighted count is ``sum(weights * exp(-mu_t * paths_m))`` per OM,
        before the factor :math:`A/(\pi R^2)` and the efficiency.

    With :math:`a=1` the weights sum to the fraction of all directions taken by
    the cap, :math:`(1-\cos\theta_{\max})/2` with :math:`\sin\theta_{\max}=R/d`;
    for :math:`R/d=1/2` this is :math:`(1-\sqrt{3}/2)/2=0.0670`.

    Example
    -------
    >>> nodes = direct_nodes(distance_m=2.0, head_on_cosine=1.0, radius_m=1.0,
    ...                      acceptance=np.ones_like)
    >>> round(float(nodes.weights.sum()), 4)
    0.067
    """
    d = np.atleast_1d(np.asarray(distance_m, float))
    c = np.clip(np.atleast_1d(np.asarray(head_on_cosine, float)), -1.0, 1.0)
    R = np.broadcast_to(np.asarray(radius_m, float), d.shape)
    if d.shape != c.shape or d.ndim != 1:
        raise ValueError("distances and cosines must be matching 1-D arrays")
    if np.any(d <= R):
        raise ValueError("the flash must lie outside every glass sphere")

    # Map the Gauss rule from [-1, 1] to [0, pi/2].
    legendre_nodes, legendre_weights = np.polynomial.legendre.leggauss(int(polar_nodes))
    psi = np.pi / 4 * (legendre_nodes + 1)
    psi_weights = np.pi / 4 * legendre_weights
    sin_theta = (R[:, None] / d[:, None]) * np.sin(psi)[None, :]
    cos_theta = np.sqrt((1 - sin_theta) * (1 + sin_theta))
    paths_m = d[:, None] * cos_theta - R[:, None] * np.cos(psi)[None, :]
    polar_weight = ((R / d)[:, None] ** 2 * (psi_weights * np.sin(psi) * np.cos(psi))[None, :]
                    / cos_theta / (4 * np.pi))
    angular = _azimuth_integral(c, sin_theta, cos_theta, acceptance=acceptance,
                                azimuth_nodes=azimuth_nodes)
    return DirectNodes(paths_m=paths_m, weights=polar_weight * angular)


def _azimuth_integral(c, sin_theta, cos_theta, *, acceptance, azimuth_nodes):
    """Integrate acceptance around each ring of the cap."""
    phi = 2 * np.pi * np.arange(int(azimuth_nodes)) / int(azimuth_nodes)
    phi_weight = 2 * np.pi / int(azimuth_nodes)
    perpendicular = np.sqrt((1 - c) * (1 + c))
    argument = (c[:, None, None] * cos_theta[:, :, None]
                + perpendicular[:, None, None] * sin_theta[:, :, None] * np.cos(phi)[None, None, :])
    values = np.asarray(acceptance(np.clip(argument, -1.0, 1.0).ravel()), float)
    if values.shape != argument.ravel().shape or not np.isfinite(values).all():
        raise ValueError("acceptance must map cosines to finite values")
    return values.reshape(argument.shape).sum(axis=2) * phi_weight


def first_entry_contraction(table: DirectionalCache, distance_m: ArrayLike,
                            head_on_cosine: ArrayLike, alpha: ArrayLike) -> np.ndarray:
    r"""Orders 1 and ≥2 of a unit isotropic flash from the first-entry table.

    Only :math:`\ell=0, \mu=0` coefficients enter the sum of step 3, so any
    source degree serves.

    Parameters
    ----------
    table : DirectionalCache
        Directional table with the first-entry boundary.
    distance_m : (D,) array
        Centre distances :math:`d` within the radial grid, m.
    head_on_cosine : (D,) array
        OM angle cosines :math:`c`.
    alpha : array
        Legendre coefficients :math:`\alpha_\lambda` through the acceptance degree.

    Returns
    -------
    (frequency, D, 2) complex array
        Both scattered spectra per photon and per unit area, m⁻².

    Example
    -------
    >>> from types import SimpleNamespace
    >>> pairs = SimpleNamespace(acceptance_degree=0, pair_lambda=[0], pair_mu=[0])
    >>> table = SimpleNamespace(table=pairs, coefficients_at=lambda r: np.ones((1, 1, 1, 1, 2)))
    >>> first_entry_contraction(table=table, distance_m=[2.0], head_on_cosine=[1.0],
    ...                         alpha=[4 * np.pi]).real
    array([[[1., 1.]]])
    """
    distance = np.atleast_1d(np.asarray(distance_m, float))
    c = np.atleast_1d(np.asarray(head_on_cosine, float))
    alpha = np.asarray(alpha, float)
    pairs = table.table
    if len(alpha) < pairs.acceptance_degree + 1:
        raise ValueError("alpha must cover the acceptance degree of the table")
    coefficients = table.coefficients_at(distance)[:, :, 0]
    spectrum = np.zeros((coefficients.shape[0], len(distance), 2), complex)
    for j, (degree, azimuthal_order) in enumerate(zip(pairs.pair_lambda, pairs.pair_mu)):
        if azimuthal_order:
            continue
        legendre_factor = (alpha[degree] * np.sqrt(2 * degree + 1)
                           * eval_legendre(degree, c) / (4 * np.pi))
        spectrum += coefficients[:, :, j, :] * legendre_factor[None, :, None]
    return spectrum


def transport_flash_first_entry(kernel: TransportKernel, source: IsotropicFlash, *,
                                method: str) -> TransportResponse:
    """Transport a laser flash to the glass boundary, keeping all collision orders.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector, table store and readout settings.
    source : IsotropicFlash
        Photon count, position, spectrum and emission time of the flash.
    method : str
        Response label, normally ``"isotropic"``.

    Returns
    -------
    TransportResponse
        Wavelength-folded spectra, charge and bins of orders 0, 1 and ≥2. With
        a single frequency node the bins of orders 1 and ≥2 stay zero (module
        docstring, "Coverage"). The charge is the :math:`\\omega=0` spectrum.

    Raises
    ------
    ValueError
        If the flash lies inside an OM sphere, or if an OM beyond the table
        has a coverage estimate above threshold.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> kernel = example_kernel([[3.0, 0.0, 0.0]])
    >>> flash = IsotropicFlash.monochromatic([3.0, 0.0, 0.0], 1.0, 450.0)
    >>> transport_flash_first_entry(kernel, flash, method="isotropic")
    Traceback (most recent call last):
    ...
    ValueError: isotropic point source lies inside an OM sphere
    """
    if not isinstance(source, IsotropicFlash):
        raise TypeError("isotropic method requires IsotropicFlash")
    began = perf_counter()

    # 1. Sphere geometry, receiver directions and radial domain.
    geometry = _flash_geometry(kernel, source)
    # 2. Direct entry paths and solid-angle weights.
    nodes = direct_nodes(distance_m=geometry.distance_m, head_on_cosine=geometry.head_on_cosine,
                         radius_m=geometry.radius_m,
                         acceptance=kernel.detector.angular_acceptance)
    # 3. Band-dependent direct and scattered spectra, then the coverage check.
    bands = kernel.flash_nodes(source)
    acceptance = kernel.acceptance()
    signals = _flash_spectra(kernel=kernel, source=source, bands=bands, geometry=geometry,
                             nodes=nodes, alpha=acceptance["alpha"])
    _check_table_coverage(kernel, geometry, signals.outside_estimate_pe)
    # 4. Read out the band sum and report the collision orders separately.
    origins = _flash_origins(kernel=kernel, source=source, bands=bands, geometry=geometry)
    orders = _inverted_orders(kernel)
    components = _flash_bins(kernel=kernel, signals=signals, origins=origins, orders=orders)
    charge = signals.spectrum_pe[0].real
    active = _active_oms(kernel, geometry, charge)
    metadata = _flash_metadata(kernel=kernel, geometry=geometry, bands=bands,
                               degree=acceptance["degree"], orders=orders, began=began)
    return kernel.response(spectrum=signals.spectrum_pe, components=components, charge=charge,
                           origins=origins, active=active, method=method, metadata=metadata)


def _flash_geometry(kernel, source) -> _FlashGeometry:
    """Centre distances and direction cosines, with the sphere's area conversion."""
    detector = kernel.detector
    contract = kernel.receiver_contract()
    radius_m = float(contract["radius_m"])
    distance_m = np.linalg.norm(detector.positions_m - source.position_m[None, :], axis=1)
    if np.any(distance_m <= radius_m):
        raise ValueError("isotropic point source lies inside an OM sphere")
    cosines = detector.head_on_cosine(source.position_m)
    low, high = kernel.config.radial_range_m
    inside = (distance_m >= low) & (distance_m <= high)
    # A / (pi R^2): effective area over the projected disk of the sphere.
    entry = np.broadcast_to(np.asarray(detector.effective_area_m2, float),
                            distance_m.shape) / (np.pi * radius_m * radius_m)
    return _FlashGeometry(distance_m=distance_m, head_on_cosine=cosines, inside_table=inside,
                          entry_weight=entry, radius_m=radius_m, receiver_contract=contract)


def _flash_spectra(*, kernel, source, bands: FlashBands, geometry: _FlashGeometry,
                   nodes: DirectNodes, alpha) -> _FlashSpectra:
    """Sum the band spectra in quadrature order and keep direct arrivals for binning."""
    detector = kernel.detector
    omega = kernel.config.omega_per_ns
    inside = geometry.inside_table
    spectrum = np.zeros((len(omega), len(detector), 3), complex)
    direct_arrivals = []
    outside_estimate_pe = np.zeros(len(detector))
    for wavelength, photons in zip(bands.wavelength_nm, bands.photons, strict=True):
        table = kernel.directional_cache_for(float(wavelength))
        medium = table.medium
        efficiency = float(detector.spectral_weight(float(wavelength)))
        photons_eta_area_m2 = photons * detector.effective_area_m2 * efficiency

        # Scattered light: q_o = N eta A G_o, with G_o the table contraction.
        if np.any(inside):
            scattered_per_m2 = first_entry_contraction(
                table=table, distance_m=geometry.distance_m[inside],
                head_on_cosine=geometry.head_on_cosine[inside], alpha=alpha)
            spectrum[:, inside, 1:] += (scattered_per_m2
                                        * photons_eta_area_m2[inside][None, :, None])

        # Direct light: q_0,node = N eta A/(pi R^2) w_node exp(-mu_t s_node), with
        # the Fourier phase exp(i omega t_node) of its arrival time.
        survival = np.exp(-medium.extinction_per_m * nodes.paths_m)
        node_charge = photons * efficiency * geometry.entry_weight[:, None] * nodes.weights * survival
        arrival = source.time_ns + nodes.paths_m / medium.speed_m_per_ns
        spectrum[:, :, 0] += np.einsum("dq,wdq->wd", node_charge,
                                       np.exp(1j * omega[:, None, None] * arrival[None]))
        direct_arrivals.append(_DirectArrivals(charge_pe=node_charge, time_ns=arrival))
        outside_estimate_pe += _absorption_estimate(
            detector, geometry, medium.absorption_per_m, photons_eta_area_m2=photons_eta_area_m2)
    return _FlashSpectra(spectrum_pe=spectrum, direct_arrivals=direct_arrivals,
                         outside_estimate_pe=outside_estimate_pe)


def _absorption_estimate(detector, geometry: _FlashGeometry, absorption_per_m, *,
                         photons_eta_area_m2) -> np.ndarray:
    r"""Absorption-only coverage estimate of one band, pe per OM.

    .. math::
        E = N\eta A\,a(c)\,\frac{e^{-\mu_a(d-R)}}{4\pi(d-R)^2}

    This is the flux of a medium without scattering at the nearest point of
    the sphere, where the path is :math:`d-R`. It uses the head-on
    acceptance of the centre line, so it is a heuristic for the light left out
    of OMs outside the table, not a proven bound.
    """
    distance_m = geometry.distance_m
    radius_m = geometry.radius_m
    acceptance = np.asarray(detector.angular_acceptance(geometry.head_on_cosine), float)
    return (photons_eta_area_m2 * acceptance * np.exp(-absorption_per_m * (distance_m - radius_m))
            / (4 * np.pi * (distance_m - radius_m) ** 2))


def _check_table_coverage(kernel, geometry: _FlashGeometry, estimate_pe) -> None:
    """Refuse to omit scattered light where the coverage estimate reaches threshold."""
    unsafe = ((~geometry.inside_table)
              & (OUTSIDE_RANGE_SAFETY * estimate_pe >= kernel.config.threshold_pe))
    if np.any(unsafe):
        raise ValueError(
            f"{int(unsafe.sum())} OMs outside radial_range_m have an absorption-only "
            "estimate above threshold; prepare a laser table covering the source-to-OM "
            f"distances (up to {float(np.max(geometry.distance_m[unsafe])):g} m)")


def _flash_origins(*, kernel, source, bands, geometry: _FlashGeometry) -> np.ndarray:
    """Time origin per OM: :math:`t_e + d\\,n_{g,\\min}/c`, the fastest centre flight."""
    group_index_min = min(kernel.medium.band(float(wavelength_nm)).group_index
                          for wavelength_nm in bands.wavelength_nm)
    return source.time_ns + geometry.distance_m / (C_VACUUM_M_PER_NS / group_index_min)


def _inverted_orders(kernel) -> tuple[int, ...]:
    """Scattered orders that are Fourier-inverted; none with a single frequency node.

    With one frequency (:math:`\\omega=0`) only the charge is defined, so the
    time bins of orders 1 and ≥2 stay zero.
    """
    return (1, 2) if len(kernel.config.omega_per_ns) > 1 else ()


def _active_oms(kernel, geometry: _FlashGeometry, charge_pe) -> np.ndarray:
    """OMs inside the table whose total charge reaches the threshold (all, if it is 0)."""
    threshold = kernel.config.threshold_pe
    if threshold == 0:
        return geometry.inside_table
    return geometry.inside_table & (charge_pe.sum(axis=1) >= threshold)


def _flash_bins(*, kernel, signals, origins, orders):
    """Read out scattered orders by Fourier inversion and direct arrivals by binning."""
    config = kernel.config
    omega = config.omega_per_ns
    edges = config.relative_time_edges_ns
    relative = signals.spectrum_pe * np.exp(-1j * omega[:, None] * origins[None, :])[:, :, None]
    components = np.zeros((len(origins), len(edges) - 1, 3))
    for order in orders:
        components[:, :, order] = readout_bins(omega, relative[:, :, order], edges,
                                               readout_omega_per_ns=config.readout_omega_per_ns)
    rows = np.arange(len(origins))[:, None]
    for arrivals in signals.direct_arrivals:
        index = np.searchsorted(edges, arrivals.time_ns - origins[:, None], side="right") - 1
        keep = (index >= 0) & (index < len(edges) - 1)
        np.add.at(components[:, :, 0], (np.broadcast_to(rows, index.shape)[keep], index[keep]),
                  arrivals.charge_pe[keep])
    return components


def _flash_metadata(*, kernel, geometry, bands, degree, orders, began):
    """Describe the receiver, approximations and readout in the response."""
    return {"elapsed_seconds": perf_counter() - began,
            "wavelength_nm": np.asarray(bands.wavelength_nm).tolist(),
            "scattered_receiver": "first-entry",
            "receiver_contract": geometry.receiver_contract,
            "orders_receiver": {"0": "first-entry", "1": "first-entry", ">=2": "first-entry"},
            "detector_angular_model": "exact l=0 contraction of the first-entry directional table",
            "order0": "direct flux into the glass sphere, entry-path extinction and clock",
            "first_order": "finite-L first-entry table spectrum and Fourier bins",
            "fourier_inverted_orders": list(orders),
            "acceptance_degree": int(degree),
            "radial_range_m": list(kernel.config.radial_range_m),
            "omitted_outside_range": int((~geometry.inside_table).sum())}
