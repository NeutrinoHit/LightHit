r"""Order 1 of the delta-electron halo of a muon as a luminous line.

Why
---
A muon of 100 GeV knocks out some 17 electrons of 1-20 MeV per metre. Each is
weak, and together they surround the track with an almost uniform glow. The
light they scatter once into an optical module (OM) is a few per cent of its
charge, while the grouped order 1 of every step
(:mod:`lighthit.muon.secondary_first`) is the longest part of the muon route.
Seen from an OM the halo is a line: light leaves every point of the track
with one angular distribution, uniform in azimuth around the muon. For such a
source the two factors :math:`1/r^2` of single scattering cancel against the
volume element, and order 1 is a smooth integral that needs no tables.

Notation
--------
=============================  =============================================  =========
symbol                         name in the code                               unit
=============================  =============================================  =========
:math:`z`                      coordinate along the axis of the muon          m
:math:`\Lambda(z)`             ``HaloLine.light``, share of the halo light    1
                               emitted before :math:`z`
:math:`N_b`                    ``photons``, detected-spectrum photons of      1
                               the halo in band :math:`b`
:math:`W(\mu)`                 ``angular``, density of the photons in         1
                               :math:`\mu = \cos\theta` to the muon,
                               :math:`\int W\,d\mu = 1`
:math:`r`                      distance from the point of the line to the OM  m
:math:`\gamma`                 angle between the photon and the direction     rad
                               to the OM at the source
:math:`\alpha`                 angle at the OM between the source and the     rad
                               scattering point
:math:`\chi`                   scattering angle, :math:`\gamma + \alpha`      rad
:math:`\delta`                 :math:`(\gamma - \alpha)/2`                    rad
:math:`\varphi`                azimuth of the triangle around the line        rad
                               source - OM
:math:`\mu_{s,b},\ \mu_{t,b}`  ``mus``, ``mut``, scattering and extinction    1/m
:math:`v_b`                    ``speed``, group speed                         m/ns
:math:`A,\ a(c)`               ``areas_m2``, ``polynomial``: area and         m\ :sup:`2`, 1
                               angular acceptance of the OM
:math:`\rho`                   distance from the scattering point to the OM   m
:math:`R`                      radius of the glass                            m
:math:`g`                      asymmetry of the Henyey-Greenstein phase       1
                               function :math:`p`
=============================  =============================================  =========

Method
------
1. **Steps** (:func:`halo_steps`): the soft groups of the partition and the
   electromagnetic families whose root is below ``energy_GeV``. Hadronic,
   late and unknown packets never join the line.
2. **Line** (:func:`compile_halo_line`): the steps of the event itself give
   :math:`N_b`, :math:`\Lambda(z)` and :math:`W(\mu)`. A step at the angle
   :math:`\psi` to the muon with the Cherenkov angle :math:`\theta_C` sends
   photons to

   .. math::
       \mu = \cos\psi\cos\theta_C + \sin\psi\sin\theta_C\cos\phi,

   :math:`\phi` uniform. Positions and clock are those of the muon at
   :math:`z`.
3. **Order 1** (:func:`line_order1`). In the triangle source - scattering
   point - OM the photon travels
   :math:`s + \rho = r\cos\delta/\cos(\chi/2)`. The volume element
   :math:`\rho^2 d\rho\,d\Omega` and the two inverse squares leave

   .. math::
       Q_1 = A\sum_b \mu_{s,b} N_b \int \frac{d\Lambda(z)}{r(z)}
       \int_0^\pi d\chi\, p(\cos\chi)
       \int_{-\chi/2}^{\chi/2} d\delta\;
       e^{-\mu_{t,b} L}\, \kappa(\rho)
       \left\langle W(\mu)\, a(c)\right\rangle_\varphi ,

   read at the time :math:`t = t(z) + L/v_b`, with the glass of finite size in

   .. math::
       L = \frac{r\cos\delta}{\cos(\chi/2)} - \frac{2}{3}R , \qquad
       \kappa = \frac{2}{1 + \sqrt{1 - R^2/\rho^2}} , \qquad
       \rho = \frac{r\sin\gamma}{\sin\chi} > R .

   Parallel light meets the glass at the mean depth
   :math:`R\,\langle\cos\rangle = R\int_0^1 2c^2 dc = 2R/3` before its
   centre; :math:`\kappa` is the solid angle
   :math:`2\pi(1 - \sqrt{1 - R^2/\rho^2})` of the glass over
   :math:`\pi R^2/\rho^2`.
4. **Quadrature.** :math:`p(\cos\chi)\sin\chi\,d\chi = du/2\pi` with
   :math:`u` the cumulative phase function
   (:func:`phase_function_angles`) removes the forward peak; Gauss-Legendre
   nodes in :math:`u` and :math:`2\delta/\chi`, equal steps in
   :math:`\varphi`. Along the line the cells are uniform in
   :math:`\eta = \operatorname{arsinh}((z - z_{OM})/\rho_\perp)`, where
   :math:`dz/r = d\eta`; a cell carries exactly the light the steps emit in
   it, so the light of a nonuniform halo is conserved.

Approximations
--------------
The halo is uniform in azimuth. The direction of every electron is lost, and
with it the differences between the two sides of one track; they average to
zero over events. Photons that would scatter inside the glass
(:math:`\rho < R`) or meet it on the way to the scattering point are left out.
The measured error is in ``docs/muon-secondaries.md``, "The halo as a line".
"""
from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from numba import njit, prange

from .muon_packets import muon_axis

if TYPE_CHECKING:
    from ..sources import SpectralLightElements
    from .muon_packets import SourcePacket

__all__ = ["HaloLine", "LineOrder1", "halo_steps", "compile_halo_line", "phase_function_angles", "line_order1"]

#: Nodes of the angular distribution between :math:`\mu = -1` and 1.
ANGULAR_NODES = 201

#: Azimuths of the Cherenkov ring of a step in :func:`compile_halo_line`.
RING_NODES = 24

#: Length over which the share of the light rises to that of the first step,
#: m: far above the round-off of a coordinate and far below any distance here.
FIRST_STEP_M = 1e-6

#: Cell of the line in :math:`\eta`; the nodes of a cell at the distance
#: :math:`r` are :math:`0.05\,r` apart.
LINE_STEP = .05

#: Nodes in the cumulative phase function, in :math:`2\delta/\chi` and in
#: :math:`\varphi`. Against a grid 3 to 4 times finer in every integral, on the
#: halos of muons of 100 GeV and 1 TeV, the light of the line at an OM changes
#: by 0.4 % (median) and at most 1.6 %, its 5 ns bins by 5 % in L1. Half of
#: these nodes and twice the line step give 1.5 %, 5 % and 13 %.
PHASE_NODES, PATH_NODES, AZIMUTH_NODES = 40, 16, 16


class HaloLine(NamedTuple):
    """The halo of one muon as a luminous line (step 2).

    Attributes
    ----------
    axis : (3,) array
        Axis of the muon, unit.
    z_m : (K,) array
        Increasing coordinates of the nodes of the muon track along the axis, m.
    points_m : (K, 3) array
        The track at the nodes, m.
    times_ns : (K,) array
        Time of the muon at the nodes, ns.
    light_z_m, light : (L,) arrays
        Increasing coordinates of the halo steps, m, and the share of the
        halo light emitted up to each of them, from 0 to 1.
    photons : (B,) array
        Photons of the halo in every band times the spectral efficiency.
    angular : (M,) array
        :math:`W` on equidistant nodes of :math:`\\mu` from -1 to 1.
    """

    axis: np.ndarray
    z_m: np.ndarray
    points_m: np.ndarray
    times_ns: np.ndarray
    light_z_m: np.ndarray
    light: np.ndarray
    photons: np.ndarray
    angular: np.ndarray


class LineOrder1(NamedTuple):
    """Order 1 of the line: charge (J,) and time bins (J, E - 1), pe."""

    charge_pe: np.ndarray
    bins_pe: np.ndarray


def halo_steps(packets: list[SourcePacket], energy_GeV: float) -> np.ndarray:
    """Steps of the electromagnetic families below ``energy_GeV`` (step 1).

    Parameters
    ----------
    packets : list of SourcePacket
        Partition of the event (:func:`lighthit.muon.muon_packets.partition_muon`).
    energy_GeV : float
        Total energy of a root, GeV. 0 selects nothing.

    Returns
    -------
    (K,) int array
        Increasing indices of the steps in the event.

    Example
    -------
    The soft electrons of the example are steps 9 and 10; the shower has 5 GeV:

    >>> from lighthit.muon.muon_packets import example_muon_event, partition_muon
    >>> packets = partition_muon(*example_muon_event(), primary_uid=1)
    >>> halo_steps(packets, 1.).tolist(), halo_steps(packets, 10.).tolist(), halo_steps(packets, 0.).tolist()
    ([9, 10], [5, 6, 7, 9, 10], [])
    """
    if energy_GeV <= 0:
        return np.empty(0, np.int64)
    chosen = [packet.indices for packet in packets if packet.kind == "soft"
              or (packet.kind == "shower" and packet.root_energy_GeV < energy_GeV)]
    return np.sort(np.concatenate(chosen)) if chosen else np.empty(0, np.int64)


def compile_halo_line(elements: SpectralLightElements, indices: np.ndarray, *, primary_uid: int,
                      tables: dict) -> HaloLine | None:
    r"""Light, angular distribution and clock of the line from the steps (step 2).

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        All steps of the event.
    indices : (K,) int array
        The steps of the halo.
    primary_uid : int
        ``uid`` of the muon's steps.
    tables : dict
        Optics of the bands (:func:`lighthit.prompt.spectral_tables`).

    Returns
    -------
    HaloLine or None
        None when the halo has no light above the Cherenkov threshold.

    Example
    -------
    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.muon_packets import example_muon_event
    >>> from lighthit.prompt import spectral_tables
    >>> event, _ = example_muon_event()
    >>> line = compile_halo_line(event, np.array([9, 10]), primary_uid=1,
    ...                          tables=spectral_tables(example_kernel([[3., 0., 0.]])))
    >>> line.axis.tolist(), line.light.tolist()[-1], round(float(np.trapezoid(line.angular, dx=.01)), 12)
    ([0.0, 0.0, 1.0], 1.0, 1.0)
    """
    muon = muon_axis(elements, primary_uid)
    beta, c0, c2 = elements.beta[indices], elements.coefficient0[indices], elements.coefficient2[indices]

    # 1. photons of every step in every band; the light of a step sums the bands
    light, photons = np.zeros(len(indices)), np.zeros(len(tables["phase_index"]))
    for b, n in enumerate(tables["phase_index"]):
        band = np.where(beta * n > 1., np.maximum(tables["s0w"][b] * c0 + tables["s2w"][b] * c2, 0.), 0.)
        light += band
        photons[b] = band.sum()
    if not photons.sum() > 0:
        return None

    # 2. angular distribution around the muon, rings at the mean phase index
    n_mean = float(np.average(tables["phase_index"], weights=photons))
    angular = ring_distribution(cosine=elements.direction[indices] @ muon.axis,
                                ring_cosine=np.minimum(1. / (beta * n_mean), 1.), light=light)

    # 3. share of the light along the axis; a step shines from its middle
    light_z = muon.z_m(elements.midpoints_m[indices])
    order = np.argsort(light_z, kind="stable")
    light_z, cumulative = light_z[order], np.cumsum(light[order])

    # 4. the muon itself: both ends of every step, at increasing z
    track = elements.subset(muon.primary)
    points = np.vstack((track.start_m, track.start_m + track.length_m[:, None] * track.direction))
    z, times = muon.z_m(points), np.r_[track.start_ns, track.end_ns]
    order = np.argsort(z, kind="stable")
    order = order[np.r_[True, np.diff(z[order]) > 0]]
    return HaloLine(
        axis=muon.axis, z_m=z[order], points_m=points[order], times_ns=times[order],
        light_z_m=np.r_[light_z[0] - FIRST_STEP_M, light_z], light=np.r_[0., cumulative / cumulative[-1]],
        photons=photons, angular=angular)


def phase_function_angles(u: np.ndarray, g: float) -> np.ndarray:
    r"""Scattering angles at the cumulative Henyey-Greenstein probabilities ``u``.

    .. math::
        \cos\chi = \frac{1}{2g}\left[1 + g^2 -
                   \left(\frac{1 - g^2}{1 - g + 2gu}\right)^2\right],

    and :math:`\cos\chi = 2u - 1` at :math:`g = 0`.

    Example
    -------
    >>> np.degrees(phase_function_angles(np.array([0., .5, 1.]), 0.)).round(6).tolist()
    [180.0, 90.0, 0.0]
    >>> cosine = np.cos(phase_function_angles((np.arange(10000) + .5) / 10000, .9))
    >>> round(float(cosine.mean()), 4)
    0.9
    """
    if abs(g) < 1e-6:
        cosine = 2. * u - 1. + 1.5 * g * (1. - (2. * u - 1.)**2)
    else:
        cosine = (1. + g * g - ((1. - g * g) / (1. - g + 2. * g * u))**2) / (2. * g)
    return np.arccos(np.clip(cosine, -1., 1.))


def line_order1(line: HaloLine, *, receivers, tables: dict, polynomial: np.ndarray, edges_ns: np.ndarray,
                g: float, glass_radius_m: float, radius_m: float, refine: int = 1) -> LineOrder1:
    r"""Order 1 of the line at the OMs (steps 3 and 4).

    Parameters
    ----------
    line : HaloLine
    receivers : lighthit.muon.secondary_first.SecondaryReceivers
        Positions, looks, areas and clock origins of the OMs.
    tables : dict
        Optics of the bands (:func:`lighthit.prompt.spectral_tables`).
    polynomial : array
        Acceptance :math:`a(c)`, coefficients of :math:`1, c, c^2, \dots`.
    edges_ns : (E,) array
        Uniform edges of the time bins from the clock origins, ns.
    g : float
        Asymmetry of the phase function.
    glass_radius_m : float
        :math:`R`, m.
    radius_m : float
        Points of the line farther from the OM along the axis are left out, m.
    refine : int
        Divides the steps of all four integrals (convergence check).

    Returns
    -------
    LineOrder1

    Example
    -------
    A line of 20 m; the OM 5 m aside sees more than the OM at 30 m:

    >>> from lighthit.direct_ring import example_kernel
    >>> from lighthit.muon.secondary_first import secondary_receivers
    >>> from lighthit.prompt import spectral_tables
    >>> kernel = example_kernel([[5., 0., 10.], [30., 0., 10.]])
    >>> tables = spectral_tables(kernel)
    >>> z = np.array([0., 20.])
    >>> line = HaloLine(axis=np.array([0., 0., 1.]), z_m=z, points_m=np.array([[0., 0., 0.], [0., 0., 20.]]),
    ...                 times_ns=z / .299792458, light_z_m=z, light=np.array([0., 1.]),
    ...                 photons=np.ones(len(tables["mus"])), angular=np.full(ANGULAR_NODES, .5))
    >>> q, bins = line_order1(line, receivers=secondary_receivers(kernel, np.arange(2), np.zeros(2)), tables=tables,
    ...                       polynomial=np.ones(1), edges_ns=np.arange(0., 2001., 5.), g=.9,
    ...                       glass_radius_m=.2, radius_m=400.)
    >>> bool(q[0] > q[1] > 0), bool(np.allclose(bins.sum(axis=1), q))
    (True, True)
    """
    u, u_weight = np.polynomial.legendre.leggauss(PHASE_NODES * refine)
    x, x_weight = np.polynomial.legendre.leggauss(PATH_NODES * refine)
    chi = phase_function_angles(.5 * (u + 1.), g)
    azimuth = 2. * np.pi * (np.arange(AZIMUTH_NODES * refine) + .5) / (AZIMUTH_NODES * refine)
    # du/(2 pi) (chi/2)/sin(chi) dx, and the mean over the azimuth
    weight = np.outer(.5 * u_weight / (2. * np.pi) * .5 * chi / np.sin(chi), x_weight) / len(azimuth)
    charge, bins = _line_order1(
        *(np.ascontiguousarray(a, float) for a in (receivers.positions_m, receivers.looks, receivers.origins_ns,
                                                   receivers.areas_m2, polynomial)),
        line.axis, line.z_m, line.points_m, line.times_ns, line.light_z_m, line.light, line.photons * tables["mus"],
        line.angular, np.ascontiguousarray(tables["mut"], float), np.ascontiguousarray(tables["speed"], float),
        chi, x, weight, np.cos(azimuth), np.sin(azimuth), LINE_STEP / refine, float(edges_ns[0]),
        float(edges_ns[1] - edges_ns[0]), len(edges_ns) - 1, float(glass_radius_m), float(radius_m))
    return LineOrder1(charge, bins)


# ---------------------------------------------------------------------------
# Compiled loops
# ---------------------------------------------------------------------------

def ring_distribution(*, cosine: np.ndarray, ring_cosine: np.ndarray, light: np.ndarray) -> np.ndarray:
    r"""Density in :math:`\mu` of the rings of all steps, uniform around the muon.

    Parameters
    ----------
    cosine, ring_cosine : (K,) arrays
        :math:`\cos\psi` of the step to the muon and :math:`\cos\theta_C`.
    light : (K,) array
        Photons of the steps.

    Returns
    -------
    (ANGULAR_NODES,) array
        :math:`W`, piecewise linear, :math:`\int W\,d\mu = 1`.

    Example
    -------
    A step along the muon shines at its Cherenkov angle:

    >>> w = ring_distribution(cosine=np.ones(1), ring_cosine=np.array([.75]), light=np.ones(1))
    >>> round(-1. + 2. * int(np.argmax(w)) / (ANGULAR_NODES - 1), 6)
    0.75
    """
    ring = np.cos(np.pi * (np.arange(RING_NODES) + .5) / RING_NODES)
    density = _ring_histogram(np.ascontiguousarray(np.clip(cosine, -1., 1.)), np.ascontiguousarray(ring_cosine),
                              np.ascontiguousarray(light), ring, ANGULAR_NODES)
    density[[0, -1]] *= 2.                      # the end nodes stand for half a cell
    return density / np.trapezoid(density, dx=2. / (ANGULAR_NODES - 1))


@njit(cache=True, nogil=True)
def _ring_histogram(cosine, ring_cosine, light, ring, nodes):
    """Light of the ring nodes shared linearly between the two neighbouring nodes of mu."""
    out = np.zeros(nodes)
    for i in range(len(cosine)):
        along = cosine[i] * ring_cosine[i]
        across = np.sqrt((1. - cosine[i]**2) * (1. - ring_cosine[i]**2))
        for k in range(len(ring)):
            x = min(max(.5 * (along + across * ring[k] + 1.), 0.), 1.) * (nodes - 1)
            cell = min(int(x), nodes - 2)
            out[cell] += light[i] * (cell + 1 - x)
            out[cell + 1] += light[i] * (x - cell)
    return out


@njit(cache=True, nogil=True, inline="always")
def _perpendicular(ex, ey, ez):
    """Two unit vectors that complete ``e`` to a right-handed frame."""
    if abs(ez) < .9:
        ax, ay, az = ey, -ex, 0.
    else:
        ax, ay, az = 0., ez, -ey
    norm = np.sqrt(ax * ax + ay * ay + az * az)
    ax, ay, az = ax / norm, ay / norm, az / norm
    return ax, ay, az, ey * az - ez * ay, ez * ax - ex * az, ex * ay - ey * ax


@njit(cache=True, nogil=True, inline="always")
def _ring_mean(cos_gamma, sin_gamma, cos_alpha, sin_alpha, axis_frame, look_frame, cos_phi, sin_phi, angular,
               polynomial):
    r"""Sum over :math:`\varphi` of :math:`W(\mu)\,a(c)` in the frame of the line source - OM."""
    total, last = 0., len(angular) - 1
    for f in range(len(cos_phi)):
        mu = cos_gamma * axis_frame[0] + sin_gamma * (cos_phi[f] * axis_frame[1] + sin_phi[f] * axis_frame[2])
        x = min(max(.5 * (mu + 1.), 0.), 1.) * last
        cell = min(int(x), last - 1)
        density = angular[cell] + (x - cell) * (angular[cell + 1] - angular[cell])
        c = cos_alpha * look_frame[0] - sin_alpha * (cos_phi[f] * look_frame[1] + sin_phi[f] * look_frame[2])
        acceptance = 0.
        for k in range(len(polynomial) - 1, -1, -1):
            acceptance = acceptance * c + polynomial[k]
        total += density * acceptance
    return total


@njit(cache=True, nogil=True, parallel=True)
def _line_order1(positions, looks, origins, areas, polynomial, axis, track_z, track, track_ns, light_z, light,
                 scattered, angular, extinction, speed, chi, x, weight, cos_phi, sin_phi, step, first_edge, width,
                 bin_count, glass, reach):
    """Charge and bins of every OM, one OM per thread."""
    charge, bins = np.zeros(len(positions)), np.zeros((len(positions), bin_count))
    for j in prange(len(positions)):
        om, look = positions[j], looks[j]

        # distance of the OM from the axis, at its closest point of the track
        z_first = track_z[0] + (om - track[0]) @ axis
        near = min(max(z_first, track_z[0]), track_z[-1])
        across2 = 0.
        for k in range(3):
            across2 += (om[k] - np.interp(near, track_z, track[:, k]))**2
        across = max(np.sqrt(max(across2 - (z_first - near)**2, 0.)), glass)
        low = np.arcsinh((max(light_z[0], z_first - reach) - z_first) / across)
        high = np.arcsinh((min(light_z[-1], z_first + reach) - z_first) / across)
        if high < low:
            continue
        cells = max(1, int(np.ceil((high - low) / step)))

        light_low = np.interp(z_first + across * np.sinh(low), light_z, light)
        for cell in range(cells):
            # the light of the cell, emitted at its middle
            z_high = z_first + across * np.sinh(low + (high - low) * (cell + 1) / cells)
            light_high = np.interp(z_high, light_z, light)
            emitted = light_high - light_low
            light_low = light_high
            if emitted <= 0.:
                continue
            z = z_first + across * np.sinh(low + (high - low) * (cell + .5) / cells)
            ex = om[0] - np.interp(z, track_z, track[:, 0])
            ey = om[1] - np.interp(z, track_z, track[:, 1])
            ez = om[2] - np.interp(z, track_z, track[:, 2])
            r = np.sqrt(ex * ex + ey * ey + ez * ez)
            if r <= glass:
                continue
            ex, ey, ez = ex / r, ey / r, ez / r
            ax, ay, az, bx, by, bz = _perpendicular(ex, ey, ez)
            axis_frame = (ex * axis[0] + ey * axis[1] + ez * axis[2], ax * axis[0] + ay * axis[1] + az * axis[2],
                          bx * axis[0] + by * axis[1] + bz * axis[2])
            look_frame = (ex * look[0] + ey * look[1] + ez * look[2], ax * look[0] + ay * look[1] + az * look[2],
                          bx * look[0] + by * look[1] + bz * look[2])
            clock = np.interp(z, track_z, track_ns) - origins[j] - first_edge

            for i in range(len(chi)):
                half = .5 * chi[i]
                for k in range(len(x)):
                    gamma, alpha = half * (1. + x[k]), half * (1. - x[k])
                    sin_gamma, sin_alpha = np.sin(gamma), np.sin(alpha)
                    from_scatter = r * sin_gamma / np.sin(chi[i])
                    to_scatter = r * sin_alpha / np.sin(chi[i])
                    through = gamma < .5 * np.pi and r * sin_gamma < glass and to_scatter > r * np.cos(gamma)
                    if from_scatter < glass or through:
                        continue
                    path = from_scatter + to_scatter - 2. / 3. * glass
                    # solid angle of the glass over pi R^2 / rho^2
                    solid = 2. / (1. + np.sqrt(1. - (glass / from_scatter)**2))
                    ring = _ring_mean(np.cos(gamma), sin_gamma, np.cos(alpha), sin_alpha, axis_frame, look_frame,
                                      cos_phi, sin_phi, angular, polynomial)
                    factor = areas[j] * emitted / r * weight[i, k] * ring * solid
                    for b in range(len(extinction)):
                        value = factor * scattered[b] * np.exp(-extinction[b] * path)
                        charge[j] += value
                        column = int(np.floor((clock + path / speed[b]) / width))
                        if 0 <= column < bin_count:
                            bins[j, column] += value
    return charge, bins
