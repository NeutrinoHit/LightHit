r"""Light of a directed point flash: a laser with a diffuser of any angular law.

Why
---
A calibration laser shines through a diffuser whose brightness depends on the
angle to its axis. The table of the isotropic flash
(:mod:`lighthit._flash_receiver`) holds one source harmonic and cannot
describe it. The laser is a shower contracted to a point: one position, one
moment of emission, one axis. This has two consequences.

* **Order 1 needs no table.** The integral over the point of scattering is
  smooth in the angles of the triangle source - scattering point - OM, and
  the azimuth separates from the other two angles because the acceptance of
  the optical module (OM) is a cubic. What is left is an integral over two
  angles. For an isotropic law it agrees with the glass table of the
  isotropic flash to 0.01 % for an OM that faces the source and to 0.2 % for
  one that looks away from it, from 10 m on (``docs/directed-flash.md``).
* **One table serves every diffuser.** The light of the orders
  :math:`\ge 2` at an OM is linear in the emission law, and the directional
  table of the shower route holds the answer to every harmonic of it. The
  law, its axis and the place of the laser enter at run time.

Notation
--------
=============================  ===================================  =========
symbol                         name in the code                     unit
=============================  ===================================  =========
:math:`N`                      ``photons``                          1
:math:`\hat a`                 ``axis`` of the emission law         1
:math:`f(\theta)`              ``emission``, photons per steradian  1/sr
                               at the angle :math:`\theta` to
                               :math:`\hat a`, over :math:`N`
:math:`\hat r,\ r`             direction and distance from the      1, m
                               source to the OM
:math:`\theta_0`               ``axis_angle_rad``, between          rad
                               :math:`\hat a` and :math:`\hat r`
:math:`\hat n`                 look of the OM: light along          1
                               :math:`\hat n` is head-on
:math:`n_\parallel, n_\perp`   ``look_along``, ``look_across``,     1
                               components of :math:`\hat n` along
                               and across :math:`\hat r`
:math:`\varphi_n`              ``look_azimuth_rad``, azimuth of     rad
                               :math:`\hat n` about :math:`\hat r`
                               from the plane of :math:`\hat a`
:math:`\gamma`                 angle at the source between the      rad
                               photon and :math:`\hat r`
:math:`\alpha`                 angle at the OM between the source   rad
                               and the point of scattering
:math:`\chi`                   scattering angle,                    rad
                               :math:`\gamma + \alpha`
:math:`s,\ \rho`               path before and after the            m
                               scattering
:math:`R`                      radius of the glass                  m
:math:`L,\ \kappa`             path in the water and solid angle    m, 1
                               of the glass
                               (:mod:`lighthit.muon.line_light`)
:math:`a(c) = \sum_k a_k c^k`  acceptance of the OM                 1
:math:`A,\ \eta`               effective area and efficiency        m\ :sup:`2`, 1
:math:`\mu_s,\ \mu_t,\ v`      scattering, extinction, group speed  1/m, m/ns
:math:`p(\cos\chi)`            phase function                       1/sr
:math:`M_k(\gamma)`            azimuth moments of the law           1/sr
:math:`f_\ell,\ F_\ell`        Legendre coefficients of the law     1
                               and the filter of the series
=============================  ===================================  =========

Method
------
1. **Geometry** (:func:`flash_receivers`): :math:`r`, :math:`\theta_0` and
   the look of every OM in the frame of the line from the source to the OM.
2. **Order 0** (:func:`direct_light`). The flux through the glass is the
   integral over the cap of the sphere of
   :func:`lighthit._flash_receiver.direct_nodes`, with :math:`f` on every ray
   in place of :math:`1/4\pi`.
3. **Triangle.** The light scattered once at a point :math:`\mathbf x`,

   .. math::
       Q_1 = N\eta A\,\mu_s \int d^3x\, \frac{f}{s^2}\,p(\cos\chi)\,
       \frac{\kappa\,a}{\rho^2}\,e^{-\mu_t L} .

   At a fixed :math:`\gamma` the sines of the triangle give
   :math:`s = r\sin\alpha/\sin\chi`, :math:`\rho = r\sin\gamma/\sin\chi` and
   :math:`ds = r\sin\gamma\,d\alpha/\sin^2\chi`, so

   .. math::
       d^3x = s^2 ds\,\sin\gamma\,d\gamma\,d\varphi
       = \frac{s^2\rho^2}{r}\,d\alpha\,d\gamma\,d\varphi .

   Both inverse squares cancel. With :math:`\chi` in place of :math:`\alpha`

   .. math::
       Q_1 = \frac{N\eta A\,\mu_s}{r} \int_0^\pi d\gamma
       \int_\gamma^\pi d\chi\; p(\cos\chi)\,\kappa(\rho)\,e^{-\mu_t L}
       \int_0^{2\pi} d\varphi\, f\, a .

4. **Azimuth** (:func:`lighthit._directed_flash_numba.azimuth_moments`,
   :func:`~lighthit._directed_flash_numba.accepted_ring`). The law depends on
   :math:`\gamma` and :math:`\varphi`, the acceptance on :math:`\alpha` and
   :math:`\varphi`:

   .. math::
       c = n_\parallel\cos\alpha - n_\perp\sin\alpha\cos(\varphi - \varphi_n) .

   An acceptance of degree :math:`K` is a polynomial of degree :math:`K` in
   :math:`\cos(\varphi - \varphi_n)`, so the integral over :math:`\varphi`
   is a finite sum of the moments
   :math:`M_k(\gamma) = \int f\cos^k(\varphi - \varphi_n)\,d\varphi`,
   :math:`k \le K`. They do not depend on :math:`\chi` and are computed once
   per :math:`\gamma`.
5. **Scattering angle and time**
   (:func:`~lighthit._directed_flash_numba.largest_turn`,
   :func:`~lighthit._directed_flash_numba.turn_light`,
   :func:`~lighthit._directed_flash_numba.turn_at_path`). At a fixed
   :math:`\gamma` the path :math:`P = s + \rho` grows with :math:`\chi`, and
   :math:`\chi(P)` has a closed form. The edge of a time bin is therefore a
   known point on the axis of :math:`\chi`, and a cell that crosses it is cut
   there.
6. **Quadrature** (:func:`flash_nodes`,
   :func:`~lighthit._directed_flash_numba.emission_panels`). Gauss-Legendre
   panels in :math:`\gamma` whose edges follow the glass and the law, equal
   cells of :math:`\ln\tan(\chi/2)`, equal steps in :math:`\varphi`; a ring
   that crosses an edge of the law is cut there
   (:func:`~lighthit._directed_flash_numba.ring_nodes`).
7. **Orders** :math:`\ge 2` (:func:`one_cell_source`,
   :func:`multiple_light`). The source is one cell of the shower route with
   the channels

   .. math::
       S_{\ell 0} = \sqrt{\frac{2\ell + 1}{4\pi}}\; f_\ell\,F_\ell, \qquad
       F_\ell = \exp\!\left[-12\left(\frac{\ell}{L_s + 1}\right)^{8}\right],

   in the frame of :math:`\hat a`; equation (*) of
   :mod:`lighthit.directional` gives the spectrum. The filter
   (:func:`series_filter`) stops the ringing of the series of a narrow law
   and leaves a broad one as it is.
8. **Readout** (:func:`transport_directed_flash`): time zero at an OM is the
   centre flight :math:`t_e + r/v`; orders 0 and 1 are binned in time, the
   spectrum of the orders :math:`\ge 2` is inverted.

Approximations
--------------
The finite glass enters order 1 through :math:`L` and :math:`\kappa`, as for
the light of a muon near an OM; the acceptance is taken at the centre of the
glass. The orders :math:`\ge 2` see the law through its harmonics up to
:math:`L_s`. The measured errors are in ``docs/directed-flash.md``.
"""
from __future__ import annotations

from time import perf_counter
from typing import TYPE_CHECKING, NamedTuple
from weakref import WeakKeyDictionary

import numpy as np

from ._directed_flash_numba import FlashNodes, FlashOrder1, FlashReceivers, FlashWater, flash_order1
from ._directional_numba import ORDER_GE2, PreparedDirectionalKernel
from ._flash_receiver import (ACCEPTANCE_SCAN_NODES, DirectedBrightness, _active_oms, _check_table_coverage,
                              _flash_geometry, direct_nodes)
from ._ring_light_numba import Clock
from .axial_source import AxialSource, AxisFrame, channel_index
from .direct_ring import uniform_bins
from .emission import emission_nodes
from .prompt import acceptance_polynomial
from .readout import readout_bins
from .sources import DirectedFlash

if TYPE_CHECKING:
    from .medium import Medium
    from .phase_functions import PhaseFunction
    from .transport import HybridTransportResponse, TransportKernel

__all__ = ["DirectLight", "MultipleLight", "flash_receivers", "direct_light", "flash_nodes", "order1_light",
           "series_filter", "one_cell_source", "multiple_light", "transport_directed_flash"]

# Quadrature of order 1 (step 6). Against nodes three times finer in every
# angle, on the laws of scripts/directed_flash_accuracy.py at 3 to 200 m; the
# output of the script is quoted in docs/directed-flash.md.

#: Gauss-Legendre nodes per panel of :math:`\gamma`.
PANEL_NODES = 8

#: Cells of :math:`\ln\tan(\chi/2)`.
TURN_CELLS = 24

#: Gauss-Legendre nodes per cell.
CELL_NODES = 2

#: Azimuths for a broad law.
FEWEST_AZIMUTHS = 64

#: Azimuths per half-light angle of a narrow law.
AZIMUTHS_PER_WIDTH = 6.0

# Filter of the harmonic series (step 7).

#: Strength of the filter: :math:`e^{-12} = 6\cdot10^{-6}` at the first degree
#: that is left out.
FILTER_STRENGTH = 12.0

#: Power of the filter: at half of the last degree it is still 0.95.
FILTER_POWER = 8


class DirectLight(NamedTuple):
    """Order 0 (step 2), both arrays (D, Q): D OMs, Q rings of the cap."""

    charge_pe: np.ndarray    #: charge of a ring, pe
    time_ns: np.ndarray      #: arrival after the emission of the flash, ns


class MultipleLight(NamedTuple):
    """Orders >= 2 (step 7)."""

    spectrum_pe: np.ndarray    #: from the emission of the flash, (W, D) complex, pe
    inside: np.ndarray         #: OMs within the radial range of the table, (D,) bool


# ---------------------------------------------------------------------------
# 1. Geometry
# ---------------------------------------------------------------------------

def flash_receivers(kernel: TransportKernel, flash: DirectedFlash) -> FlashReceivers:
    r"""Every OM in the frame of the line from the source to it (step 1).

    Parameters
    ----------
    kernel : TransportKernel
        Detector and acceptance.
    flash : DirectedFlash
        Position and axis of the source.

    Returns
    -------
    FlashReceivers

    Example
    -------
    An OM on the x axis and a laser that points along z:

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.emission import LambertianEmission
    >>> laser = DirectedFlash([0., 0., 0.], 1., 450., axis=[0., 0., 1.], emission=LambertianEmission())
    >>> receivers = flash_receivers(example_kernel([[5., 0., 0.]]), laser)
    >>> receivers.distance_m.tolist(), np.degrees(receivers.axis_angle_rad).round(9).tolist()
    ([5.0], [90.0])
    """
    detector = kernel.detector
    line = detector.positions_m - flash.position_m
    distance_m = np.linalg.norm(line, axis=1)
    line = line / distance_m[:, None]
    look = _looks(kernel)

    # components along the line and across it
    axis_along = np.clip(line @ flash.axis, -1.0, 1.0)
    look_along = np.sum(line * look, axis=1)
    axis_across = flash.axis - axis_along[:, None] * line
    look_across = look - look_along[:, None] * line

    # signed angle about the line from the axis of the source to the look
    cosine = np.sum(axis_across * look_across, axis=1)
    sine = np.sum(np.cross(axis_across, look_across) * line, axis=1)
    return FlashReceivers(distance_m=distance_m,
                          axis_angle_rad=np.arctan2(np.linalg.norm(axis_across, axis=1), axis_along),
                          look_along=look_along, look_across=np.linalg.norm(look_across, axis=1),
                          look_azimuth_rad=np.arctan2(sine, cosine),
                          acceptance=np.ascontiguousarray(acceptance_polynomial(kernel.acceptance()["alpha"]), float),
                          radius_m=float(kernel.receiver_contract()["radius_m"]))


def _looks(kernel):
    """Unit vectors along which the OMs look at the arriving light, (D, 3)."""
    return np.ascontiguousarray(-kernel.detector.orientations, float)


# ---------------------------------------------------------------------------
# 2. Order 0
# ---------------------------------------------------------------------------

def direct_light(kernel: TransportKernel, flash: DirectedFlash, receivers: FlashReceivers) -> DirectLight:
    r"""Light that reaches the glass without scattering (step 2).

    .. math::
        q_0 = N\eta\,\frac{A}{\pi R^2} \int_{cap} f\,a\,e^{-\mu_t s}\,dS_\perp/d^2

    Parameters
    ----------
    kernel : TransportKernel
        Medium and detector.
    flash : DirectedFlash
        The source.
    receivers : FlashReceivers
        Its geometry.

    Returns
    -------
    DirectLight

    Example
    -------
    Far away a matte diffuser that faces the OM gives four times the light of
    an isotropic source:

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.emission import LambertianEmission
    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> kernel = example_kernel([[0., 0., 50.]])
    >>> charge = []
    >>> for law in (LambertianEmission(), HenyeyGreenstein(0.)):
    ...     laser = DirectedFlash([0., 0., 0.], 1., 450., axis=[0., 0., 1.], emission=law)
    ...     charge.append(direct_light(kernel, laser, flash_receivers(kernel, laser)).charge_pe.sum())
    >>> round(float(charge[0] / charge[1]), 4)
    4.0
    """
    detector = kernel.detector
    medium = kernel.medium.band(flash.wavelength_nm)
    brightness = DirectedBrightness(law=flash.emission, axis_cosine=np.cos(receivers.axis_angle_rad),
                                    axis_azimuth_rad=receivers.look_azimuth_rad)
    nodes = direct_nodes(receivers.distance_m, receivers.look_along, radius_m=receivers.radius_m,
                         acceptance=detector.angular_acceptance, brightness=brightness)
    entry = _photons_times_area_m2(kernel, flash) / (np.pi * receivers.radius_m**2)
    charge_pe = entry[:, None] * nodes.weights * np.exp(-medium.extinction_per_m * nodes.paths_m)
    return DirectLight(charge_pe=charge_pe, time_ns=nodes.paths_m / medium.speed_m_per_ns)


def _photons_times_area_m2(kernel, flash):
    r""":math:`N\eta A` of every OM, (D,), m^2."""
    detector = kernel.detector
    efficiency = float(detector.spectral_weight(flash.wavelength_nm))
    return flash.photons * efficiency * np.broadcast_to(np.asarray(detector.effective_area_m2, float), len(detector))


# ---------------------------------------------------------------------------
# 3-6. Order 1
# ---------------------------------------------------------------------------

def flash_nodes(refine: int = 1) -> FlashNodes:
    """Quadrature of the three angles of order 1 (step 6).

    Parameters
    ----------
    refine : int
        Divides the steps of all angles.

    Returns
    -------
    FlashNodes

    Example
    -------
    >>> nodes = flash_nodes()
    >>> round(float(nodes.panel_weight.sum()), 12), nodes.turn_cells
    (1.0, 24)
    """
    panel_x, panel_weight = np.polynomial.legendre.leggauss(PANEL_NODES * refine)
    cell_x, cell_weight = np.polynomial.legendre.leggauss(CELL_NODES)
    return FlashNodes(panel_x=.5 * (panel_x + 1.), panel_weight=.5 * panel_weight, cell_x=.5 * (cell_x + 1.),
                      cell_weight=.5 * cell_weight, turn_cells=TURN_CELLS * refine,
                      fewest_azimuths=FEWEST_AZIMUTHS * refine, azimuths_per_width=AZIMUTHS_PER_WIDTH * refine)


def order1_light(receivers: FlashReceivers, law: PhaseFunction, medium: Medium, edges_ns: np.ndarray,
                 origins_ns: np.ndarray, nodes: FlashNodes | None = None) -> FlashOrder1:
    r"""Order 1 of one photon per unit of effective area (steps 3-6).

    Parameters
    ----------
    receivers : FlashReceivers
        The OMs.
    law : PhaseFunction
        The emission law :math:`f`.
    medium : Medium
        Water at the wavelength of the flash.
    edges_ns : (B + 1,) array
        Uniform bin edges relative to the origins, ns.
    origins_ns : (D,) array
        Time origins from the emission of the flash, ns.
    nodes : FlashNodes, optional
        Quadrature; that of :func:`flash_nodes` when omitted.

    Returns
    -------
    FlashOrder1

    Example
    -------
    Isotropic light, isotropic scattering, clear water and a small OM with
    :math:`a = 1`: :math:`Q_1 = \frac{\mu_s}{r}\cdot\frac{1}{16\pi^2}\cdot 2\pi\cdot\frac{\pi^2}{2}
    = \pi\mu_s/16r`.

    >>> from lighthit.medium import Medium
    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> one = np.ones(1)
    >>> om = FlashReceivers(distance_m=10. * one, axis_angle_rad=0. * one, look_along=one, look_across=0. * one,
    ...                     look_azimuth_rad=0. * one, acceptance=one, radius_m=1e-4)
    >>> clear = Medium(1e-9, 1e-6, 0., 1.35, 450., "clear water")
    >>> light = order1_light(om, HenyeyGreenstein(0.), clear, edges_ns=np.array([0., 5.]), origins_ns=0. * one)
    >>> bool(abs(light.charge_per_m2[0] / (np.pi * 1e-6 / 160.) - 1.) < 2e-3)
    True
    """
    edges_ns = np.asarray(edges_ns, float)
    clock = Clock(origin_ns=np.ascontiguousarray(origins_ns, float), first_edge_ns=float(edges_ns[0]),
                  bin_width_ns=float(edges_ns[1] - edges_ns[0]), bins=len(edges_ns) - 1)
    water = FlashWater(scattering_per_m=float(medium.scattering_per_m), extinction_per_m=float(medium.extinction_per_m),
                       speed_m_per_ns=float(medium.speed_m_per_ns))
    return flash_order1(receivers, emission_nodes(law), water=water, phase=medium.phase_function.table(),
                        clock=clock, nodes=flash_nodes() if nodes is None else nodes)


# ---------------------------------------------------------------------------
# 7. Orders >= 2
# ---------------------------------------------------------------------------

def series_filter(degree: int) -> np.ndarray:
    r"""Filter :math:`F_\ell` of the harmonic series, :math:`\ell = 0 \dots L_s` (step 7).

    Example
    -------
    >>> series_filter(63)[[0, 16, 32]].round(3).tolist()
    [1.0, 1.0, 0.954]
    """
    ell = np.arange(degree + 1)
    return np.exp(-FILTER_STRENGTH * (ell / (degree + 1.0))**FILTER_POWER)


def one_cell_source(flash: DirectedFlash, degree: int, frequencies: int) -> AxialSource:
    r"""The flash as a shower of one cell: one photon, emitted at time zero (step 7).

    Parameters
    ----------
    flash : DirectedFlash
        Position, axis and law.
    degree : int
        Last harmonic :math:`L_s`.
    frequencies : int
        Number of frequencies; the channels do not depend on them.

    Returns
    -------
    AxialSource

    Example
    -------
    An isotropic law has one channel, :math:`S_{00} = 1/\sqrt{4\pi}`:

    >>> from lighthit.phase_functions import HenyeyGreenstein
    >>> laser = DirectedFlash([0., 0., 0.], 1., 450., axis=[0., 0., 1.], emission=HenyeyGreenstein(0.))
    >>> source = one_cell_source(laser, degree=2, frequencies=1)
    >>> (source.channels[0, :, 0].real * np.sqrt(4. * np.pi)).round(12).tolist()
    [1.0, 0.0, 0.0]
    """
    ell = np.arange(degree + 1)
    legendre = flash.emission.legendre_coefficients(degree) * series_filter(degree)
    moments = np.sqrt((2 * ell + 1) / (4 * np.pi)) * legendre
    channels = np.repeat(moments[None, :, None], frequencies, axis=2).astype(complex)
    index = channel_index(degree, 0)

    # any two perpendiculars complete the axis of a symmetric law to a frame
    helper = np.eye(3)[np.argmin(np.abs(flash.axis))]
    first = np.cross(helper, flash.axis)
    first = first / np.linalg.norm(first)
    frame = AxisFrame(centre_m=flash.position_m, axis=flash.axis, first=first, second=np.cross(flash.axis, first))
    return AxialSource(frame=frame, z_m=np.zeros(1), transverse_m=np.zeros((1, 2)), channels=channels,
                       kept=index.flat_index, channel_degree=index.degree, degree=degree, azimuthal_degree=0,
                       reference_ns=0.0, summary={})


#: The radial splines of the wavelengths already used, by kernel. They live as long as the kernel.
_PREPARED: WeakKeyDictionary[TransportKernel, dict[float, PreparedDirectionalKernel]] = WeakKeyDictionary()


def _prepared_table(kernel, wavelength_nm):
    """The table of a wavelength with its radial spline, made on the first flash."""
    splines = _PREPARED.setdefault(kernel, {})
    if wavelength_nm not in splines:
        splines[wavelength_nm] = PreparedDirectionalKernel.from_cache(kernel.directional_cache_for(wavelength_nm))
    return splines[wavelength_nm]


def multiple_light(kernel: TransportKernel, flash: DirectedFlash, receivers: FlashReceivers) -> MultipleLight:
    r"""Spectrum of the light scattered twice and more (step 7).

    Parameters
    ----------
    kernel : TransportKernel
        Its table has the source harmonics :math:`\ell \le` ``source_degree``.
    flash : DirectedFlash
        The source.
    receivers : FlashReceivers
        Its geometry.

    Returns
    -------
    MultipleLight
        OMs outside the radial range of the table have no light here.

    Example
    -------
    :func:`transport_directed_flash` shows a call.
    """
    omega = kernel.config.omega_per_ns
    low_m, high_m = kernel.config.radial_range_m
    inside = (receivers.distance_m >= low_m) & (receivers.distance_m <= high_m)
    spectrum_pe = np.zeros((len(omega), len(inside)), complex)
    if np.any(inside):
        table = _prepared_table(kernel, flash.wavelength_nm)
        source = one_cell_source(flash, degree=table.degree, frequencies=len(omega))
        per_m2 = table.apply(source, kernel.detector.positions_m[inside], _looks(kernel)[inside],
                             kernel.acceptance()["alpha"], source_omega_per_ns=omega, ge2_only=True)
        spectrum_pe[:, inside] = per_m2[:, :, ORDER_GE2] * _photons_times_area_m2(kernel, flash)[inside]
    return MultipleLight(spectrum_pe=spectrum_pe, inside=inside)


# ---------------------------------------------------------------------------
# 8. The response
# ---------------------------------------------------------------------------

def transport_directed_flash(kernel: TransportKernel, flash: DirectedFlash) -> HybridTransportResponse:
    """Expected photoelectrons of a directed flash in every OM, orders 0, 1 and >= 2.

    Parameters
    ----------
    kernel : TransportKernel
        Medium, detector and readout. The table of the wavelength of the flash
        needs ``source_degree`` > 0.
    flash : DirectedFlash
        The source.

    Returns
    -------
    HybridTransportResponse
        Charge and time bins by order; the spectrum of the orders >= 2. With
        one frequency the bins of the orders >= 2 stay zero.

    Raises
    ------
    ValueError
        If the source is inside the glass of an OM, if the table knows only an
        isotropic source, if the time bins are not equal, or if an OM beyond the table can have light above
        the threshold.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.emission import LambertianEmission
    >>> laser = DirectedFlash([0., 0., 0.], 1., 450., axis=[0., 0., 1.], emission=LambertianEmission())
    >>> transport_directed_flash(example_kernel([[0.1, 0., 0.]]), laser)
    Traceback (most recent call last):
    ...
    ValueError: point source lies inside an OM sphere
    """
    began = perf_counter()
    if kernel.config.source_degree < 1:
        raise ValueError("this laser table holds an isotropic source only; build one with "
                         "lighthit-laser-table --source-degree 64")
    if not uniform_bins(kernel.config.relative_time_edges_ns):
        raise ValueError("a directed flash needs time bins of equal width: laser_config(..., bin_ns=...) makes them")
    # 1. geometry
    geometry = _flash_geometry(kernel, flash, receiver_contract=kernel.receiver_contract())
    receivers = flash_receivers(kernel, flash)
    medium = kernel.medium.band(flash.wavelength_nm)
    flight_ns = receivers.distance_m / medium.speed_m_per_ns

    # 2. order 0
    direct = direct_light(kernel, flash, receivers)

    # 3-6. order 1
    edges_ns = kernel.config.relative_time_edges_ns
    scale_m2 = _photons_times_area_m2(kernel, flash)
    once = order1_light(receivers, flash.emission, medium, edges_ns=edges_ns, origins_ns=flight_ns)

    # 7. orders >= 2
    multiple = multiple_light(kernel, flash, receivers)
    _check_table_coverage(kernel, geometry, _unscattered_estimate_pe(flash, receivers, medium, scale_m2=scale_m2))

    # 8. charge and time bins
    charge_pe = np.stack([direct.charge_pe.sum(axis=1), once.charge_per_m2 * scale_m2, multiple.spectrum_pe[0].real],
                         axis=1)
    components_pe = np.stack([_binned(direct, flight_ns, edges_ns), once.bins_per_m2 * scale_m2[:, None],
                              _inverted(kernel, multiple, flight_ns)], axis=2)
    return _response(kernel, flash, geometry=geometry, charge_pe=charge_pe, components_pe=components_pe,
                     multiple=multiple, origins_ns=flash.time_ns + flight_ns, began=began)


def _unscattered_estimate_pe(flash, receivers, medium, *, scale_m2):
    r"""Light of water without scattering at the nearest point of the glass, (D,), pe.

    :math:`N\eta A\,f_{max}\,a_{max}\,e^{-\mu_a(r - R)}/(r - R)^2` with the largest
    brightness and acceptance: the scattered light left out beyond the table can
    come from any direction of the source and into any side of the OM.
    """
    gap_m = receivers.distance_m - receivers.radius_m
    brightest_per_sr = float(emission_nodes(flash.emission).density_per_sr.max())
    cosines = np.linspace(-1.0, 1.0, ACCEPTANCE_SCAN_NODES)
    most_accepted = float(np.polynomial.polynomial.polyval(cosines, receivers.acceptance).max())
    return scale_m2 * brightest_per_sr * most_accepted * np.exp(-medium.absorption_per_m * gap_m) / gap_m**2


def _binned(direct, flight_ns, edges_ns):
    """Charge of the direct rays in the time bins, (D, B), pe."""
    bins_pe = np.zeros((len(flight_ns), len(edges_ns) - 1))
    column = np.searchsorted(edges_ns, direct.time_ns - flight_ns[:, None], side="right") - 1
    row = np.broadcast_to(np.arange(len(flight_ns))[:, None], column.shape)
    kept = (column >= 0) & (column < bins_pe.shape[1])
    np.add.at(bins_pe, (row[kept], column[kept]), direct.charge_pe[kept])
    return bins_pe


def _inverted(kernel, multiple, flight_ns):
    """Orders >= 2 in the time bins, (D, B), pe; zero with a single frequency."""
    config = kernel.config
    edges_ns = config.relative_time_edges_ns
    if len(config.omega_per_ns) == 1:
        return np.zeros((len(flight_ns), len(edges_ns) - 1))
    from_flight = multiple.spectrum_pe * np.exp(-1j * config.omega_per_ns[:, None] * flight_ns)
    return readout_bins(config.omega_per_ns, from_flight, edges_ns, readout_omega_per_ns=config.readout_omega_per_ns)


def _response(kernel, flash, *, geometry, charge_pe, components_pe, multiple, origins_ns, began):
    """The arrays with their axes and a record of the calculation."""
    from .transport import HybridTransportResponse
    metadata = {"elapsed_seconds": perf_counter() - began,
                "wavelength_nm": [float(flash.wavelength_nm)],
                "emission": flash.emission.record(),
                "axis": flash.axis.tolist(),
                "receiver_contract": kernel.receiver_contract(),
                "order0": "direct flux into the glass sphere, entry-path extinction and clock",
                "first_order": "integral over the triangle source - scattering point - OM, in time",
                "source_degree": int(kernel.config.source_degree),
                "radial_range_m": list(kernel.config.radial_range_m),
                "omitted_outside_range": int((~multiple.inside).sum())}
    # the spectrum of the response starts at the emission time of the flash
    phase = np.exp(1j * kernel.config.omega_per_ns * flash.time_ns)
    return HybridTransportResponse(detector=kernel.detector, omega_per_ns=kernel.config.omega_per_ns,
                                   relative_time_edges_ns=kernel.config.relative_time_edges_ns,
                                   spectrum_ge2_pe=multiple.spectrum_pe * phase[:, None], components_pe=components_pe,
                                   charge_components_pe=charge_pe, time_origin_ns=origins_ns,
                                   active=_active_oms(kernel, geometry, charge_pe), method="directed-flash",
                                   metadata=metadata)
