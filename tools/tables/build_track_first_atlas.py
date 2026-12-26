#!/usr/bin/env python3
r"""Build the order-1 atlas of a straight track: single-scattered light at one OM over impact radius, source position and arrival time.

Why
---
The muon route needs order 1 (single scattering, "Q1") of every straight
piece of track at every OM. Integrating it directly for each piece and each OM
is a full kernel integral per pair; the atlas holds order 1 of a straight track
at one optical module, tabulated over the impact radius, the position of the
source along the track and the arrival time, so the route reads a row in place
of integrating (``docs/muon-primary.md``; reference-machine timings are in the
table builders README).

The first OM of the model supplies the response functions, the effective area
and the glass radius; its position and orientation do not enter the rows and
are excluded from the cache contract. The input is the optics of the model and
the first-entry geometry; no event or detector position enters.

Files. Every radius is one file, resumable and checksummed. The charges of all
radii are read at once from ``charges.npz``; the time CDF of a row is read only
when queried.

Notation
--------
==========================  ===========================  =========  ====================================
symbol                      code                         unit       meaning
==========================  ===========================  =========  ====================================
:math:`\rho`                ``radius``, ``radii``        m          impact radius: distance of the OM
                                                                    centre from the line of the track
:math:`u`                   ``u_edges_m``                m          position of the emitter before the
                                                                    OM along the track
:math:`x = u/\rho`          ``x``, ``x_edges``           1          axial distance in units of
                                                                    :math:`\rho`
:math:`\tau`                ``tau_edges_ns``             ns         canonical arrival time: the emitter
                                                                    at :math:`u` emits at :math:`-u/v`
:math:`t = \tau/\rho`       ``t``,                       ns/m       arrival time in units of
                            ``time_over_rho_edges``                 :math:`\rho`
:math:`\beta`,              ``beta``,                    1, m/ns    speed of the source
:math:`v=\beta c`           ``speed_m_per_ns``
:math:`n,\ n_g`             ``phase_index``,             1          phase and group refractive indices
                            ``group_index``                         at the wavelength nodes
:math:`\theta_c`            not stored                   rad        Cherenkov angle,
                                                                    :math:`\cos\theta_c = 1/(\beta n)`
:math:`x_c`                 ``x_cone``                   1          the cone point
:math:`t_f`                 ``front_over_rho``           ns/m       the first-arrival front
:math:`R`                   ``glass_radius_m``           m          radius of the glass sphere of the OM
:math:`\rho_{\rm ref}`      ``reference_rho``            m          radius at which the time settings
                                                                    in ns are given
:math:`\rho_{\min}`         ``min_radius``               m          the first radius of the axis
:math:`X`                   ``axial_half_width``         1          the source is tabulated for
                                                                    :math:`|x| \le X`
:math:`s`                   ``axial_sinh_scale``         1          width in :math:`x` of the finely
                                                                    resolved region at the cone point
:math:`a`                   ``glass_advance``            ns/m       earliest arrival at the glass sphere
                                                                    before the front, per metre of
                                                                    :math:`\rho_{\min}`
:math:`T_{\rm early}`       ``early_margin_ns``          ns         start of the uniform time edges before
                                                                    the earliest front, at :math:`\rho_{\rm ref}`
:math:`T_{\rm fine}`        ``fine_window_ns``           ns         length of the uniform time edges after
                                                                    the latest front, at :math:`\rho_{\rm ref}`
:math:`C_0,\ C_2`           (unit source)                photons    Cherenkov coefficients of the source
                                                        nm per m   (``lighthit.sources``); light
                                                                    :math:`C_0 + C_2/n^2`
==========================  ===========================  =========  ====================================

rho is the impact radius, x is axial distance in units of rho, and the
arrival-time grid is referred to the radius-dependent first-entry front. The
rows are for a unit source, :math:`C_0 = 1` per metre with
:math:`C_2 = -C_0/\beta^2`, so the light per metre at a wavelength is
:math:`C_0(1 - 1/(\beta n)^2) = C_0\sin^2\theta_c`.

Method
------
1. **Optics and grid.** Read the serialized model and first-entry geometry
   (:func:`optical_kernel`). The grid is the same for every radius in the
   scaled variables :math:`x` and :math:`t` (:func:`grid_contract`).

   *Axial edges* (:func:`cone_axial_point`, :func:`axial_edges`). The
   emitter at :math:`u` sees the OM at the angle :math:`\tan\theta = \rho/u`
   from the track; the unscattered cone points at the OM from

   .. math::
       x_c = \cot\theta_c = \frac{1}{\sqrt{\beta^2 n^2 - 1}} .

   Order 1 is sharply peaked there, so the edges are a sinh grid centred on
   the mean :math:`x_c` of the wavelength nodes with the scale :math:`s`,

   .. math::
       x_k = x_c + s\,\sinh w_k, \qquad
       w_k \text{ uniform from } \operatorname{arcsinh}\frac{-X - x_c}{s}
       \text{ to } \operatorname{arcsinh}\frac{X - x_c}{s} ,

   with spacing about :math:`s\,\Delta w` at the cone point and geometric far
   from it; the end edges are set to :math:`\mp X` exactly.

   *Time edges* (:func:`front_over_rho`, :func:`time_over_rho_edges`). The
   light of the emitter at :math:`u` arrives at the centre of the OM at
   :math:`\tau(u) = -u/v + n_g\sqrt{\rho^2 + u^2}/c`. From
   :math:`d\tau/du = 0`, :math:`u/\sqrt{\rho^2 + u^2} = c/(v n_g)`, and the
   earliest arrival is

   .. math::
       t_f = \frac{\tau_{\min}}{\rho} = \sqrt{\frac{n_g^2}{c^2} - \frac{1}{v^2}} .

   The glass is reached up to :math:`n_g R/c` earlier than the centre; in
   :math:`t = \tau/\rho` this is largest at the smallest radius, so the grid
   starts from :math:`t_0 = \min_\lambda t_f - a`, with
   :math:`a = \max_\lambda n_g\,R/(c\,\rho_{\min})`. The edges are uniform with
   the step :math:`\Delta\tau/\rho_{\rm ref}` from
   :math:`t_0 - T_{\rm early}/\rho_{\rm ref}` to
   :math:`t_1 = \max_\lambda t_f + T_{\rm fine}/\rho_{\rm ref}`, then
   geometric in the excess over :math:`t_0` up to
   :math:`\tau_{\max}/\rho_{\min}`.

   The settings of the grid and of the optics are hashed into the contract
   of the atlas; rows are joined only under the same hash.
2. **Rows.** For each selected impact radius, use
   ``lighthit.muon.track_first_primitive.build_track_first_rows`` to assemble
   the source-cell integrals and charge prefixes for the ten looks of
   ``lighthit.muon.track_first_atlas.orientation_nodes`` and reduce them to
   monomial coefficients (:func:`build_row`). Write a manifest and one NPZ
   per radius. With ``--check-rows``, check selected segments against direct
   quadrature (:func:`check_geometry`).
3. **Charges and held-out radii.** When every radius is present, write
   ``charges.npz`` in the atlas directory (the base of the speed tables of
   ``lighthit.muon.first_time_beta``) and check held-out radial midpoints
   against direct quadrature.

See the table builders README for reference-machine timings.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter, process_time
from typing import Callable

import numba
import numpy as np

import lighthit as lh
from lighthit._atomic import publish, report_line
from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.muon import track_first_primitive
from lighthit.muon.optics_contract import primary_spectral_quadrature, track_first_optical_contract
from lighthit.muon.track_first_atlas import (
    AtlasQuery, TrackFirstAtlasStore, TrackFirstQueries, monomial_coefficients, orientation_nodes)
from lighthit.phase_functions import phase_record
from lighthit.prompt import spectral_tables
from lighthit.receiver_vertex import ReceiverVertexConfig


@dataclass(frozen=True)
class KernelNumerics:
    """Numerical settings of the kernel that integrates order 1 for the atlas.

    ``scattering_degree`` and ``k_max_per_m`` are those of the
    directional tables (``docs/directional-tables.md``, "Settings of the
    solve"); ``spectral_order`` is measured in
    :data:`lighthit.muon.optics_contract.PRIMARY_SPECTRAL_ORDER`.

    Attributes
    ----------
    scattering_degree : int
        Highest Legendre degree of the scattering expansion.
    k_max_per_m : float
        Upper limit of the radial wavenumber, 1/m.
    angular_pairs, radial_nodes : int
        Resolutions of the first-entry boundary integrals
        (``lighthit.receiver_vertex.ReceiverVertexConfig``).
    spectral_order : int
        Order of the wavelength rule of
        ``lighthit.muon.optics_contract.primary_spectral_quadrature``.
    """
    scattering_degree: int = 96
    k_max_per_m: float = 12.
    angular_pairs: int = 96
    radial_nodes: int = 400
    spectral_order: int = 2


@dataclass(frozen=True)
class TrackGridSettings:
    r"""Extent and resolution of the scaled grid :math:`(x, t)`.

    Their common worth is the error of the finished atlas between its nodes
    (README, "Accuracy of the finished tables").

    Attributes
    ----------
    axial_half_width : float
        :math:`X`: the source is tabulated for :math:`|u| \le X\rho`.
    axial_sinh_scale : float
        :math:`s`, the width in :math:`x` of the finely resolved region
        around the cone point.
    reference_rho_m : float
        :math:`\rho_{\rm ref}`: the time step, the fine window and the early
        margin are given in ns at this radius, m.
    fine_window_ns : float
        Length of the uniform part of the time grid after the latest front,
        ns at :math:`\rho_{\rm ref}`.
    early_margin_ns : float
        Start of the uniform part before the earliest front, ns at
        :math:`\rho_{\rm ref}`.
    tail_edges : int
        Number of geometric edges of the tail.
    first_time_edge : float
        Lowest edge of :math:`t`, ns/m. It is below zero: no light arrives
        before :math:`\tau = 0` (``lighthit.muon.track_first_primitive``,
        step 1), so the CDF is zero on this edge.
    cells : int
        Default number of source cells in :math:`x = u/\rho`
        (``--cells``).
    time_step_ns : float
        Default step of the uniform part of the time grid at
        :math:`\rho_{\rm ref}`, ns (``--time-step``).
    max_time_ns : float
        Default largest arrival time at the smallest radius, ns
        (``--max-time-ns``).
    """
    axial_half_width: float = 8.5
    axial_sinh_scale: float = .1
    reference_rho_m: float = 30.
    fine_window_ns: float = 40.
    early_margin_ns: float = 2.
    tail_edges: int = 240
    first_time_edge: float = -5.
    cells: int = 96
    time_step_ns: float = .1
    max_time_ns: float = 900.


@dataclass(frozen=True)
class RowCheckSettings:
    r"""Segments compared with direct quadrature by :func:`check_geometry`.

    The pieces cover the three shapes a route asks for: through the cone
    point, short beside it, and before it.

    Attributes
    ----------
    look_xy : tuple of float
        :math:`(n_x, n_y)` of the look of the OM; :math:`n_z` completes the
        unit vector. A direction off every symmetry axis of the track frame.
    intervals_x : tuple of (float, float)
        Source intervals :math:`[x_1, x_2]`, the second and third given
        relative to the cone point :math:`x_c`: a long piece through the
        closest approach, a piece across the cone point, a piece after it.
    time_edges_ns : (start, stop, step)
        Arguments of ``numpy.arange`` for the time bins of the check, ns.
    time_offset_ns : float
        Interval :math:`j` shifts its time edges by :math:`j` times this
        offset, ns, so the bins of the check do not coincide with each
        other.
    """
    look_xy: tuple = (.23, .61)
    intervals_x: tuple = ((-1., 4.), (-.25, .2), (.6, 3.))
    time_edges_ns: tuple = (-5., 806., 5.)
    time_offset_ns: float = .37


#: Default impact radii of the atlas, m, from 3 m to 300 m: the default
#: radial range of the kernel (``lighthit.transport.KernelConfig.radial_range_m``).
#: The recipe of the bundle has more rows
#: (``build_receiver_bundle.PRIMARY_RADII``); their error is in the README,
#: "Accuracy of the finished tables".
DEFAULT_RADII_M = (3, 5, 8, 12, 18, 25, 35, 50, 70, 100, 150, 220, 300)

#: Smallest impact radius, m: the lower end of
#: ``lighthit.transport.KernelConfig.radial_range_m``.
MIN_RADIUS_M = lh.KernelConfig().radial_range_m[0]

#: Fewest source cells accepted from the command line. A guard against
#: typing errors; a usable atlas has many more.
MIN_CELLS = 16

#: A progress line is written after every this many source cells.
PROGRESS_EVERY_CELLS = 8

NUMERICS = KernelNumerics()
GRID = TrackGridSettings()
ROW_CHECK = RowCheckSettings()


# ---------------------------------------------------------------------------
# Step 1: optics and grid
# ---------------------------------------------------------------------------

def optical_kernel(model_path: str | Path | None, first_entry_tables: str | Path | None,
                   settings: Path | None = None) -> "lh.TransportKernel":
    """One-OM kernel of the model optics, scattered light counted at the first glass entry.

    Parameters
    ----------
    model_path : path
        Serialized model: water, OM response and the glass radius.
    first_entry_tables : path
        Directory of the first-entry geometry and spectral tables.
    settings : path, optional
        Shower manifest with the wavelength grid and glass settings of the directional bank.

    Returns
    -------
    lighthit.TransportKernel
        Stationary kernel (:math:`\\omega = 0` only) with the numerics of
        :class:`KernelNumerics`. Its detector is reduced to the first OM:
        only the response functions, the area and the glass radius of the
        OM are used; its position and orientation are not.

    Raises
    ------
    ValueError
        If either path is None.

    Examples
    --------
    >>> optical_kernel(None, None)
    Traceback (most recent call last):
        ...
    ValueError: order 1 is counted at the first entry into the glass: pass --model and --first-entry-tables
    """
    if model_path is None or first_entry_tables is None:
        raise ValueError('order 1 is counted at the first entry into the glass: '
                         'pass --model and --first-entry-tables')
    config = lh.KernelConfig(
        omega_per_ns=np.array([0.]), cache_policy='require',
        first_entry_tables=first_entry_tables, scattering_degree=NUMERICS.scattering_degree,
        k_max_per_m=NUMERICS.k_max_per_m,
        receiver_vertex=ReceiverVertexConfig(angular_pairs=NUMERICS.angular_pairs,
                                             radial_nodes=NUMERICS.radial_nodes))
    if settings is not None:
        from lighthit.receiver_data import manifest_settings
        bank = manifest_settings(json.loads(settings.read_text()), settings)
        config = replace(config, wavelength_nodes=bank['wavelength_nodes'],
                         scattering_degree=bank['scattering_degree'], receiver_vertex=bank['receiver_vertex'])
    kernel = lh.load_model(model_path).kernel(config)
    # Fails here, before any integration, if the receiver is not a common glass sphere.
    kernel.receiver_contract()
    kernel.detector = kernel.detector.subset(np.array([0]))
    return kernel


def cone_axial_point(phase_index: np.ndarray, beta: float) -> float:
    r"""Mean over the wavelength nodes of the cone point :math:`x_c = \cot\theta_c` (step 1).

    .. math::
        \cos\theta_c = \frac{1}{\beta n}, \qquad
        x_c = \cot\theta_c = \frac{1}{\sqrt{\beta^2 n^2 - 1}} .

    The emitter at :math:`u = x_c\rho` before the OM sends its unscattered
    cone light at the OM. The nodes differ in :math:`n`, so their cone
    points differ; the mean is the centre of the sinh grid, whose fine
    region covers all of them.

    Parameters
    ----------
    phase_index : (L,) array
        :math:`n` of the wavelength nodes; :math:`\beta n > 1` for each.
    beta : float
        :math:`\beta`.

    Returns
    -------
    float
        :math:`\langle x_c\rangle`, dimensionless.

    Examples
    --------
    For :math:`\beta n = \sqrt 2` the Cherenkov angle is 45 degrees and
    :math:`x_c = 1`:

    >>> round(cone_axial_point(np.array([np.sqrt(2.0)]), beta=1.0), 12)
    1.0
    """
    x_cone = 1 / np.sqrt((beta * phase_index)**2 - 1)
    return float(np.mean(x_cone))


def axial_edges(x_cone: float, cells: int) -> np.ndarray:
    r"""Edges of the source cells in :math:`x = u/\rho`: a sinh grid centred on the cone point (step 1).

    .. math::
        x_k = x_c + s\,\sinh w_k, \qquad
        w_k \text{ uniform from } \operatorname{arcsinh}\frac{-X - x_c}{s}
        \text{ to } \operatorname{arcsinh}\frac{X - x_c}{s},

    with :math:`s` = ``GRID.axial_sinh_scale`` and :math:`X` =
    ``GRID.axial_half_width``. The first and last edges are set to
    :math:`\mp X` exactly, without the rounding of sinh(arcsinh).

    Parameters
    ----------
    x_cone : float
        :math:`x_c`.
    cells : int
        Number of cells.

    Returns
    -------
    (cells + 1,) array
        Increasing edges from :math:`-X` to :math:`X`.

    Examples
    --------
    The cells are narrowest at the cone point (here :math:`x_c = 1`, the
    cell between edges 4 and 5 of 8):

    >>> x = axial_edges(1.0, cells=8)
    >>> x[[0, -1]].tolist(), int(np.argmin(np.diff(x)))
    ([-8.5, 8.5], 4)
    """
    scale = GRID.axial_sinh_scale
    half_width = GRID.axial_half_width
    w = np.linspace(np.arcsinh((-half_width - x_cone) / scale), np.arcsinh((half_width - x_cone) / scale),
                    cells + 1)
    x = x_cone + scale * np.sinh(w)
    x[0] = -half_width
    x[-1] = half_width
    return x


def front_over_rho(group_index: np.ndarray, speed_m_per_ns: float) -> np.ndarray:
    r"""Earliest arrival time per unit impact radius, :math:`t_f = \tau_{\min}/\rho` (step 1).

    The light of the emitter at :math:`u` arrives at
    :math:`\tau(u) = -u/v + n_g\sqrt{\rho^2 + u^2}/c`. Its minimum over
    :math:`u`, at :math:`u/\sqrt{\rho^2 + u^2} = c/(v n_g)`, is

    .. math::
        t_f = \sqrt{\frac{n_g^2}{c^2} - \frac{1}{v^2}} .

    It is real for :math:`v > c/n_g`, a source faster than the light it
    emits. In water :math:`dn/d\lambda < 0`, so
    :math:`n_g = n - \lambda\,dn/d\lambda > n`, and the Cherenkov threshold
    :math:`\beta n > 1` checked in ``_optical_inputs`` implies
    :math:`\beta n_g > 1`.

    Parameters
    ----------
    group_index : (L,) array
        :math:`n_g` of the wavelength nodes.
    speed_m_per_ns : float
        :math:`v`, m/ns.

    Returns
    -------
    (L,) array
        :math:`t_f`, ns/m.

    Examples
    --------
    With :math:`n_g = 5/3` and :math:`v = c`:
    :math:`t_f = \sqrt{25/9 - 1}/c = 4/(3c)`:

    >>> bool(np.isclose(front_over_rho(np.array([5 / 3]), C_VACUUM_M_PER_NS)[0] * C_VACUUM_M_PER_NS, 4 / 3))
    True
    """
    return np.sqrt((group_index / C_VACUUM_M_PER_NS)**2 - 1 / speed_m_per_ns**2)


def time_over_rho_edges(fronts: np.ndarray, *, glass_advance: float, time_step_ns: float,
                        min_radius: float, max_time_ns: float) -> np.ndarray:
    r"""Edges of the scaled arrival time :math:`t = \tau/\rho`, ns/m (step 1).

    With the earliest front shifted to the glass,
    :math:`t_0 = \min_\lambda t_f - a`, :math:`a` = ``glass_advance``, and
    the end of the fine part
    :math:`t_1 = \max_\lambda t_f + T_{\rm fine}/\rho_{\rm ref}`, the edges
    are the union of

    * ``GRID.first_time_edge``;
    * the uniform edges from :math:`t_0 - T_{\rm early}/\rho_{\rm ref}` up to
      :math:`t_1` with the step :math:`\Delta\tau/\rho_{\rm ref}`: fine near
      the cone and the front;
    * :math:`t_0 + e_j` with ``GRID.tail_edges`` excess times :math:`e_j`
      geometric from :math:`t_1 - t_0` to :math:`t_{\max} - t_0`: the broad
      positive tail;
    * :math:`t_{\max} = \tau_{\max}/\rho_{\min}`.

    Parameters
    ----------
    fronts : (L,) array
        :math:`t_f` of the wavelength nodes (:func:`front_over_rho`), ns/m.
    glass_advance : float
        :math:`a = \max_\lambda n_g\,R/(c\,\rho_{\min})`, ns/m: the scaled
        glass front depends on :math:`R/\rho`; its earliest value over the
        radius axis is covered by the grid.
    time_step_ns : float
        :math:`\Delta\tau`, the step near the front at
        :math:`\rho_{\rm ref}`, ns.
    min_radius : float
        :math:`\rho_{\min}`, m.
    max_time_ns : float
        :math:`\tau_{\max}`, the largest time at :math:`\rho_{\min}`, ns.

    Returns
    -------
    (M + 1,) array
        Increasing edges, ns/m.

    Examples
    --------
    One node with :math:`t_f = 4` ns/m, no glass advance, a 3 ns step at the
    30 m reference: the uniform part has the step 0.1 ns/m, and the grid
    ends at 900 ns / 3 m = 300 ns/m:

    >>> t = time_over_rho_edges(np.array([4.0]), glass_advance=0.0, time_step_ns=3.0,
    ...                         min_radius=3.0, max_time_ns=900.0)
    >>> float(t[0]), round(float(t[2] - t[1]), 12), float(t[-1])
    (-5.0, 0.1, 300.0)
    """
    reference_rho = GRID.reference_rho_m
    t_1 = float(fronts.max() + GRID.fine_window_ns / reference_rho)
    t_0 = float(fronts.min()) - glass_advance
    delta_t = time_step_ns / reference_rho
    t_max = max_time_ns / min_radius
    uniform = np.arange(t_0 - GRID.early_margin_ns / reference_rho, t_1, delta_t)
    tail = t_0 + np.geomspace(t_1 - t_0, t_max - t_0, GRID.tail_edges)
    return np.unique(np.r_[GRID.first_time_edge, uniform, tail, t_max])


@dataclass(frozen=True)
class ScaledGrid:
    """The scaled grid :math:`(x, t)` shared by every radius (step 1).

    Attributes
    ----------
    x_edges : (K + 1,) array
        Edges of :math:`x = u/\\rho` (:func:`axial_edges`).
    time_over_rho_edges : (M + 1,) array
        Edges of :math:`t = \\tau/\\rho`, ns/m (:func:`time_over_rho_edges`).
    glass_advance : float
        :math:`a`, ns/m: the earliest arrival at the glass before the front
        at :math:`\\rho_{\\min}`.
    """
    x_edges: np.ndarray
    time_over_rho_edges: np.ndarray
    glass_advance: float


@dataclass(frozen=True)
class GridContract:
    """The grid and the physics of an atlas, with their hash.

    Attributes
    ----------
    settings : dict
        JSON content: ``physics`` (speed, acceptance, area, spectral tables,
        receiver contract), ``x_edges``, ``time_over_rho_edges`` and the
        settings of the grid. It becomes the head of ``manifest.json``.
    digest : str
        SHA256 of the settings before ``optical_fingerprint`` and
        ``causal_zero_before_tau0`` are added to ``physics``. Rows are joined
        and reused only under the same digest. The digest is an exact hash of
        the grid and of the physics record; the fingerprint is not part of it
        because it is compared with a relative tolerance, not byte for byte,
        when an atlas is read (``lighthit.muon.optics_contract.contract_matches``,
        called by ``TrackFirstAtlas``).
    """
    settings: dict
    digest: str


def scaled_grid(kernel: "lh.TransportKernel", *, cells: int, time_step_ns: float, min_radius: float,
                max_time_ns: float, beta: float = 1.) -> ScaledGrid:
    r"""The axial and time edges of the atlas and the glass advance :math:`a` (step 1).

    .. math::
        a = \frac{\max_\lambda n_g\,R}{c\,\rho_{\min}}

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Kernel of :func:`optical_kernel`.
    cells : int
        Number of source cells in :math:`x`.
    time_step_ns : float
        Time step near the front at :math:`\rho_{\rm ref}`, ns.
    min_radius : float
        :math:`\rho_{\min}`, m.
    max_time_ns : float
        Largest time at :math:`\rho_{\min}`, ns.
    beta : float
        :math:`\beta` of the cone and of the emission clock.

    Returns
    -------
    ScaledGrid
    """
    medium = kernel.medium
    speed_m_per_ns = beta * C_VACUUM_M_PER_NS
    x_edges = axial_edges(cone_axial_point(medium.phase_index, beta), cells)
    glass_radius_m = kernel.receiver_contract()['radius_m']
    glass_advance = float(np.max(medium.group_index)) * glass_radius_m / (C_VACUUM_M_PER_NS * min_radius)
    t_edges = time_over_rho_edges(front_over_rho(medium.group_index, speed_m_per_ns),
                                  glass_advance=glass_advance, time_step_ns=time_step_ns,
                                  min_radius=min_radius, max_time_ns=max_time_ns)
    return ScaledGrid(x_edges=x_edges, time_over_rho_edges=t_edges, glass_advance=glass_advance)


def contract_record(kernel: "lh.TransportKernel", grid: ScaledGrid, *, time_step_ns: float,
                    max_time_ns: float, beta: float = 1.) -> GridContract:
    """The manifest head of the grid and the physics, hashed (step 1).

    The digest is taken before the optical fingerprint is added (see
    :class:`GridContract`).

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Kernel of :func:`optical_kernel`.
    grid : ScaledGrid
        Result of :func:`scaled_grid`.
    time_step_ns : float
        Time step near the front at :math:`\\rho_{\\rm ref}`, ns.
    max_time_ns : float
        Largest time at :math:`\\rho_{\\min}`, ns.
    beta : float
        :math:`\\beta`.

    Returns
    -------
    GridContract
    """
    settings = dict(
        format_version=1,
        physics=physics_record(kernel, beta=beta, speed_m_per_ns=beta * C_VACUUM_M_PER_NS),
        x_edges=grid.x_edges.tolist(), time_over_rho_edges=grid.time_over_rho_edges.tolist(),
        interpolation='linear positive normalized CDF; log row amplitude; exact cubic acceptance',
        reference_rho_m=GRID.reference_rho_m, near_front_time_step_at_reference_ns=time_step_ns,
        max_time_at_min_radius_ns=max_time_ns)
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    _, optical_fingerprint = track_first_optical_contract(kernel)
    settings['physics'].update(optical_fingerprint=optical_fingerprint, causal_zero_before_tau0=True)
    return GridContract(settings=settings, digest=digest)


def grid_contract(kernel: "lh.TransportKernel", *, cells: int, time_step_ns: float, min_radius: float,
                  max_time_ns: float, beta: float = 1.) -> GridContract:
    r"""The scaled grid of the atlas and the record of its physics (step 1).

    The grid is :func:`scaled_grid`, the record with its hash is
    :func:`contract_record`.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Kernel of :func:`optical_kernel`.
    cells : int
        Number of source cells in :math:`x`.
    time_step_ns : float
        Time step near the front at :math:`\rho_{\rm ref}`, ns.
    min_radius : float
        :math:`\rho_{\min}`, m.
    max_time_ns : float
        Largest time at :math:`\rho_{\min}`, ns.
    beta : float
        :math:`\beta` of the cone and of the emission clock.

    Returns
    -------
    GridContract
    """
    grid = scaled_grid(kernel, cells=cells, time_step_ns=time_step_ns, min_radius=min_radius,
                       max_time_ns=max_time_ns, beta=beta)
    return contract_record(kernel, grid, time_step_ns=time_step_ns, max_time_ns=max_time_ns, beta=beta)


def physics_record(kernel: "lh.TransportKernel", *, beta: float, speed_m_per_ns: float) -> dict:
    r"""The physics of the rows as written into the manifest (step 1).

    The source is one unit of :math:`C_0` per metre with
    :math:`C_2 = -C_0/\beta^2`; the wavelength nodes are those of
    ``primary_spectral_quadrature`` of order ``NUMERICS.spectral_order``.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Kernel of :func:`optical_kernel`.
    beta : float
        :math:`\beta`.
    speed_m_per_ns : float
        :math:`v = \beta c`, m/ns.

    Returns
    -------
    dict
        JSON values: ``beta``, ``speed_m_per_ns``, ``scattering_order``,
        ``acceptance_alpha``, ``effective_area_m2``, ``g``, the wavelength
        rule (``spectral_nodes``, ``spectral_order``), ``spectral_tables``,
        the description of the source and of the inputs, and the
        ``receiver_contract`` of the kernel.

    Notes
    -----
    The spectral tables are evaluated on a shallow copy of the kernel whose
    wavelength rule is replaced by the nodes of
    ``primary_spectral_quadrature``; ``kernel`` itself is not changed.
    """
    local = copy(kernel)
    local.wavelength = primary_spectral_quadrature(
        kernel.medium, kernel.detector, order=NUMERICS.spectral_order,
        wavelength_range_nm=kernel.config.wavelength_range_nm)
    tables = spectral_tables(local)
    return dict(
        beta=beta, speed_m_per_ns=speed_m_per_ns, scattering_order=1,
        acceptance_alpha=np.asarray(kernel.acceptance()['alpha']).tolist(),
        effective_area_m2=float(kernel.detector.effective_area_m2[0]), **phase_record(kernel.medium.phase_function),
        spectral_nodes=len(local.wavelength.wavelength_nm), spectral_order=NUMERICS.spectral_order,
        spectral_tables={key: np.asarray(value).tolist() for key, value in tables.items()},
        source_model='unit C0 per metre; C2=-C0/beta²; homogeneous optical medium',
        event_input=False, geometry_input='glass radius only', accuracy_certified=False,
        receiver_contract=kernel.receiver_contract())


def atomic_json(path: Path, data: dict) -> None:
    """Replace a manifest with the JSON of ``data`` in one rename.

    The text has no trailing newline. The beta tables pin the SHA256 of the
    manifest of their base atlas, so this byte layout is kept.
    """
    text = json.dumps(data, indent=2, allow_nan=False)
    publish(path, write=lambda temporary: temporary.write_text(text), suffix=path.suffix)


# ---------------------------------------------------------------------------
# Step 2: rows
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BuiltRow:
    """One radius of the atlas.

    Attributes
    ----------
    coefficients : dict of arrays
        ``charge_left``, ``charge_right``, ``cdf_left``, ``cdf_right``:
        monomial coefficients of the prefixes
        (``lighthit.muon.track_first_atlas.monomial_coefficients``).
    metadata : dict
        Metadata of the first of the ten rows; ``build_cpu_s`` is the CPU
        time of the direct integrals.
    """
    coefficients: dict
    metadata: dict


def build_row(kernel: "lh.TransportKernel", *, radius: float, x: np.ndarray, t: np.ndarray, beta: float,
              speed_m_per_ns: float, progress: Callable[[int, int], None] | None = None,
              workers: int = 1) -> BuiltRow:
    r"""Order 1 at one impact radius for the ten looks, as monomial coefficients (step 2).

    The scaled edges become :math:`u_k = \rho x_k` and
    :math:`\tau_m = \rho t_m`.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Kernel of :func:`optical_kernel`.
    radius : float
        :math:`\rho`, m.
    x : (K + 1,) array
        Edges of :math:`x = u/\rho`.
    t : (M + 1,) array
        Edges of :math:`t = \tau/\rho`, ns/m.
    beta : float
        :math:`\beta`.
    speed_m_per_ns : float
        :math:`v = \beta c`, m/ns.
    progress : callable, optional
        Receives the completed and the total number of source cells.
    workers : int
        Threads over source cells.

    Returns
    -------
    BuiltRow
    """
    basis = orientation_nodes()
    rows = track_first_primitive.build_track_first_rows(
        kernel, rho_m=radius, orientations=basis.looks, beta=beta,
        speed_m_per_ns=speed_m_per_ns, u_edges_m=radius * x, tau_edges_ns=radius * t,
        progress=progress, workers=workers)
    return BuiltRow(coefficients=monomial_coefficients(rows, basis), metadata=rows[0].metadata)


@dataclass(frozen=True)
class RowPair(TrackFirstQueries):
    r"""One row presented as the rows of two neighbouring radii, with the queries of the atlas.

    The attributes are those :class:`lighthit.muon.track_first_atlas.TrackFirstQueries`
    reads; every list holds one array per radius.
    """
    radii_m: np.ndarray
    x_edges: np.ndarray
    time_over_rho_edges: np.ndarray
    powers: np.ndarray
    metadata: dict
    charge_left: list
    charge_right: list
    cdf_left: list
    cdf_right: list


def row_query(row: dict, radius: float, x: np.ndarray, t: np.ndarray, powers: np.ndarray,
              look: np.ndarray, u_1_m: float, u_2_m: float, tau_edges_ns: np.ndarray, *,
              radial_time_origin_ns: float = 0.) -> AtlasQuery:
    r"""Order 1 of the source :math:`[u_1, u_2]` read from one row, before the atlas is complete.

    ``TrackFirstAtlas.query`` interpolates between two stored radii. Here
    the row is presented as both neighbours, at :math:`\rho` and at
    :math:`\rho(1 + 10^{-9})`, and queried at :math:`\rho`: the radial
    weight of the second copy is zero, so the result tests the accuracy in
    :math:`u`, time and look of this row alone. The offset only makes the
    two radii distinct; both copies hold the same data.

    Parameters
    ----------
    row : dict of arrays
        Coefficients of :class:`BuiltRow`.
    radius : float
        :math:`\rho`, m.
    x, t : arrays
        Scaled edges of the atlas.
    powers : (10, 2) int array
        Monomial powers of ``orientation_nodes``.
    look : (3,) array
        Unit look of the OM in the frame of the track.
    u_1_m, u_2_m : float
        :math:`u_1 \le u_2`, m.
    tau_edges_ns : (M' + 1,) array
        Time bin edges in :math:`\tau`, ns.
    radial_time_origin_ns : float
        :math:`T_0` of ``TrackFirstAtlas.query``, ns.

    Returns
    -------
    lighthit.muon.track_first_atlas.AtlasQuery
        ``(charge_pe, bins_pe)``.
    """
    view = RowPair(
        radii_m=np.array([radius, radius * (1 + 1e-9)]), x_edges=x, time_over_rho_edges=t, powers=powers,
        metadata={'causal_zero_before_tau0': True}, **{key: [value, value] for key, value in row.items()})
    return view.query(radius, look, u_1_m, u_2_m, tau_edges_ns, radial_time_origin_ns=radial_time_origin_ns)


def check_look() -> np.ndarray:
    r"""The unit look of the row checks, :math:`(n_x, n_y, \sqrt{1 - n_x^2 - n_y^2})`.

    Examples
    --------
    >>> round(float(np.linalg.norm(check_look())), 12)
    1.0
    """
    n_x, n_y = ROW_CHECK.look_xy
    return np.array([n_x, n_y, np.sqrt(1 - n_x**2 - n_y**2)])


def check_intervals(x_cone: float) -> list:
    r"""The source intervals of the row checks in :math:`x`, placed at the cone point ``x_cone``.

    Examples
    --------
    >>> check_intervals(1.0)
    [(-1.0, 4.0), (0.75, 1.2), (1.6, 4.0)]
    """
    through, across, after = ROW_CHECK.intervals_x
    return [through, (x_cone + across[0], x_cone + across[1]), (x_cone + after[0], x_cone + after[1])]


def check_geometry(kernel: "lh.TransportKernel", query: Callable, radius: float, x_cone: float, *,
                   beta: float = 1.) -> list:
    r"""Compare atlas queries of a few source intervals with direct quadrature (steps 2 and 3).

    For each interval :math:`[x_1\rho, x_2\rho]` of :func:`check_intervals`
    the direct order-1 integral of the one cell is the reference, and

    .. math::
        \epsilon_q = \frac{|q - q_{\rm ref}|}{q_{\rm ref}}, \qquad
        \epsilon_b = \frac{\sum_m |b_m - b_{{\rm ref},m}|}{\sum_m b_{{\rm ref},m}} .

    Limit: a distant interval may have no light in the finite time window,
    :math:`q_{\rm ref} = 0` or all :math:`b_{\rm ref} = 0`. The errors are
    then reported as 0 (the undefined 0/0 is not formed), and a nonzero
    atlas value there is an error.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Kernel of :func:`optical_kernel`.
    query : callable
        ``query(radius, look, u_1_m, u_2_m, tau_edges_ns)`` returning the
        charge and the bins of the atlas.
    radius : float
        :math:`\rho`, m.
    x_cone : float
        The cone point :math:`x_c` (:func:`cone_axial_point`).
    beta : float
        :math:`\beta`.

    Returns
    -------
    list of dict
        One record per interval with the charges, the two relative errors
        and the CPU time of the reference.

    Raises
    ------
    ValueError
        If the atlas predicts light where the reference has none.
    """
    look = check_look()
    intervals = check_intervals(x_cone)
    start, stop, step = ROW_CHECK.time_edges_ns
    result = []
    for j, (x_1, x_2) in enumerate(intervals):
        u_1_m = x_1 * radius
        u_2_m = x_2 * radius
        edges = np.arange(start, stop, step) + ROW_CHECK.time_offset_ns * j
        direct = track_first_primitive.build_track_first_rows(
            kernel, rho_m=radius, orientations=[look], beta=beta, speed_m_per_ns=beta * C_VACUUM_M_PER_NS,
            u_edges_m=[u_1_m, u_2_m], tau_edges_ns=edges)[0]
        charge, bins = query(radius, look, u_1_m, u_2_m, edges)
        reference_charge = direct.charge_cells[0]
        reference_bins = direct.bins_cells[0]
        # A distant interval may have no support in this finite time window.
        # Keep that exact zero check instead of reporting an undefined 0/0.
        if (reference_charge == 0 and charge != 0) or (not np.any(reference_bins) and np.any(bins)):
            raise ValueError('nonzero prediction outside the reference support')
        charge_relative_error = float(abs(charge - reference_charge) / reference_charge) if reference_charge else 0.
        bins_l1_relative = (float(abs(bins - reference_bins).sum() / reference_bins.sum())
                            if np.any(reference_bins) else 0.)
        result.append(dict(
            rho_m=radius, interval_x=[x_1, x_2], orientation=look.tolist(), charge=charge,
            reference_charge=reference_charge, charge_relative_error=charge_relative_error,
            bins_l1_relative=bins_l1_relative, reference_cpu_s=direct.metadata['build_cpu_s']))
    return result


def sha256_of_file(path: Path) -> str:
    """SHA256 of the content of a file, as hexadecimal digits."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def link_or_copy(source: Path, target: Path) -> None:
    """Make ``target`` a hard link to ``source``; copy where the filesystem refuses the link."""
    try:
        os.link(source, target)
    except OSError:
        shutil.copyfile(source, target)


def _write_row(path: Path, row: dict, storage: str) -> None:
    """Write one row of the atlas as an ``.npz`` archive, deflated or stored, in one rename.

    Parameters
    ----------
    path : Path
        Destination ``.npz``; it appears in one rename.
    row : dict of arrays
        Members of the archive.
    storage : str
        ``'compressed'`` (deflated members) or ``'stored'`` (members kept as
        they are, so a time row is read without inflation). The arrays are
        the same in both.
    """
    if storage not in ('compressed', 'stored'):
        raise ValueError('unknown row storage')
    save = np.savez if storage == 'stored' else np.savez_compressed
    publish(path, write=lambda temporary: save(temporary, **row), suffix='.npz')


@dataclass(frozen=True)
class ParallelRow:
    """A radius built by a child process, checked and ready to be joined.

    Attributes
    ----------
    source : Path
        The row file in the directory of the child.
    record : dict
        Its manifest record (``rho_m``, ``file``, ``sha256``, ...).
    checks : list or None
        Its row checks, if they were requested.
    """
    source: Path
    record: dict
    checks: list | None


def radius_command(args: argparse.Namespace, *, script: Path, radii: np.ndarray, radius: float,
                   directory: Path) -> list:
    """The command line of the child process that builds one radius into ``directory``."""
    command = [
        sys.executable, str(script), '--output', str(directory), '--radii', *map(str, radii),
        '--build-radii', str(radius), '--beta', str(args.beta), '--cells', str(args.cells),
        '--time-step', str(args.time_step), '--max-time-ns', str(args.max_time_ns),
        '--workers', str(args.workers),
        '--row-storage', args.row_storage]
    command.extend(['--model', str(args.model), '--first-entry-tables', str(args.first_entry_tables)])
    if args.settings is not None:
        command.extend(['--settings', str(args.settings)])
    if args.check_rows:
        command.append('--check-rows')
    return command


def read_radius_checkpoint(directory: Path, *, radius: float, radii: np.ndarray, digest: str,
                           check_rows: bool) -> ParallelRow:
    """Read and verify what a child process left for one radius.

    Verified: the contract hash and the radius axis of its manifest, exactly
    one row of this radius, a local file name, the SHA256 of the file and,
    if requested, the presence of the row checks.
    """
    part = json.loads((directory / 'manifest.json').read_text())
    if part['optics_grid_hash'] != digest or part['radii_m'] != radii.tolist():
        raise ValueError('parallel row has a different optics/grid contract')
    rows = [row for row in part['rows'] if float(row['rho_m']) == radius]
    if len(rows) != 1:
        raise ValueError('parallel radius checkpoint is incomplete')
    record = rows[0]
    name = record['file']
    if Path(name).name != name:
        raise ValueError('parallel row path must be local')
    source = directory / name
    if sha256_of_file(source) != record['sha256']:
        raise ValueError('parallel row checksum differs')
    checks = part.get('row_checks', {}).get(str(radius))
    if check_rows and checks is None:
        raise ValueError('parallel row checks are missing')
    return ParallelRow(source=source, record=record, checks=checks)


def place_verified_row(source: Path, target: Path, sha256: str) -> None:
    """Make ``target`` the row file ``source`` with the SHA256 ``sha256``, in one rename.

    A ``target`` already there must have the same SHA256 and is left alone.
    Otherwise ``source`` is linked (or copied) under a temporary name, verified
    again and renamed onto ``target``.

    Raises
    ------
    FileExistsError
        If a different file is at ``target``.
    ValueError
        If the placed copy does not have ``sha256``.
    """
    if target.exists():
        if sha256_of_file(target) != sha256:
            raise FileExistsError(f'a different row already exists at {target.name}')
        return
    temporary = target.with_suffix('.join.tmp')
    if temporary.exists():
        temporary.unlink()
    link_or_copy(source, temporary)
    if sha256_of_file(temporary) != sha256:
        temporary.unlink()
        raise ValueError('placed row checksum differs')
    os.replace(temporary, target)


def join_row(built: ParallelRow, output: Path) -> None:
    """Place a verified child row into the atlas directory in one rename.

    A row already there must have the same SHA256. Otherwise the row is
    linked (or copied) under a temporary name, verified again and renamed.
    """
    place_verified_row(built.source, output / built.record['file'], built.record['sha256'])


def save_rows(manifest: dict, records: dict, manifest_path: Path) -> None:
    """Write ``manifest`` with the rows of ``records`` (by radius, m) in increasing radius."""
    manifest['rows'] = [records[radius] for radius in sorted(records)]
    atomic_json(manifest_path, manifest)


def _parallel_rows(args: argparse.Namespace, radii: np.ndarray, selected: np.ndarray, digest: str,
                   manifest: dict, records: dict, manifest_path: Path, *, script: Path | None = None) -> None:
    """Build independent radius checkpoints; only the parent joins manifests.

    Each missing radius is built by a child process of this script into
    ``blocks/radius-<index>/``. The parent verifies each finished child
    (:func:`read_radius_checkpoint`), joins its row (:func:`join_row`) and
    updates ``manifest`` and ``records`` in place. A failed child does not
    stop the others: the rows that finished are joined, then the first error
    is raised, so a repeated command resumes with the missing radii only.

    Parameters
    ----------
    args : argparse.Namespace
        Command line of the parent.
    radii : (R,) array
        Full radius axis, m.
    selected : array
        Radii to build, m.
    digest : str
        Contract hash of the parent.
    manifest, records : dict
        Manifest of the parent and its rows by radius.
    manifest_path : Path
        ``manifest.json`` of the parent.
    script : path, optional
        Script run by the children; this file by default.
    """
    script = Path(__file__).resolve() if script is None else Path(script)
    missing = [float(radius) for radius in selected if float(radius) not in records]

    def build(radius: float) -> ParallelRow:
        index = int(np.flatnonzero(radii == radius)[0])
        directory = args.output / 'blocks' / f'radius-{index:04d}'
        directory.mkdir(parents=True, exist_ok=True)
        command = radius_command(args, script=script, radii=radii, radius=radius, directory=directory)
        log = directory / 'build.log'
        with log.open('ab') as stream:
            result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
        if result.returncode:
            raise RuntimeError(f'radius {radius} build failed; see {log}')
        return read_radius_checkpoint(directory, radius=radius, radii=radii, digest=digest,
                                      check_rows=args.check_rows)

    with ThreadPoolExecutor(max_workers=min(args.radius_workers, max(1, len(missing)))) as pool:
        futures = [pool.submit(build, radius) for radius in missing]
        errors = []
        for future in as_completed(futures):
            try:
                built = future.result()
            except Exception as error:
                errors.append(error)
                continue
            join_row(built, args.output)
            radius = float(built.record['rho_m'])
            records[radius] = built.record
            if built.checks is not None:
                manifest['row_checks'][str(radius)] = built.checks
            save_rows(manifest, records, manifest_path)
            report_line(json.dumps(dict(radius_completed=built.record, checks=built.checks)))
        if errors:
            raise errors[0]


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """Build first-scattering CDF rows and publish their charge prefixes."""
    parser = _argument_parser()
    args = parser.parse_args(argv)

    # 1. Fix the optics, dimensionless track coordinates, and common time grid.
    inputs = _optical_inputs(parser, args)
    grid = _track_grid(inputs.kernel, args, inputs.radii)

    # 2. Integrate order 1 for the selected impact radii.
    build = _open_atlas(args=args, parser=parser, kernel=inputs.kernel, radii=inputs.radii,
                        selected=inputs.selected, grid=grid)
    build.reuse_rows(parser)
    build.build_rows()

    # 3. Assemble stationary prefixes and check the interpolation.
    if len(build.records) == len(inputs.radii):
        build.write_charges()
        build.validate_midpoints()
    build.report()


def _argument_parser() -> argparse.ArgumentParser:
    """The command line of the builder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='directory of the atlas')
    parser.add_argument('--model', type=Path, required=True,
                        help='serialized optics and actual glass radius; positions are not used')
    parser.add_argument('--settings', type=Path, help='shower manifest with the bank settings')
    parser.add_argument('--first-entry-tables', type=Path, required=True,
                        help='geometry CDF for first glass entry')
    parser.add_argument('--workers', type=int, default=1,
                        help='independent source cells; each keeps its complete wavelength sum')
    parser.add_argument('--radius-workers', type=int, default=1,
                        help='independent radius processes; each uses --workers source-cell threads')
    parser.add_argument('--row-storage', choices=['compressed', 'stored'], default='compressed',
                        help='stored ZIP members avoid repeated time-row inflation; numerical arrays are unchanged')
    parser.add_argument('--beta', type=float, default=1., help='actual source cone and emission-clock speed')
    parser.add_argument('--radii', type=float, nargs='+', default=list(DEFAULT_RADII_M),
                        help='impact radii of the atlas, increasing, m')
    parser.add_argument('--build-radii', type=float, nargs='+',
                        help='Build only this subset, leaving a resumable incomplete store')
    parser.add_argument('--cells', type=int, default=GRID.cells, help='source cells in x = u/rho')
    parser.add_argument('--time-step', type=float, default=GRID.time_step_ns,
                        help=f'time step near the front at the {GRID.reference_rho_m:g} m reference radius, ns')
    parser.add_argument('--max-time-ns', type=float, default=GRID.max_time_ns,
                        help='largest arrival time at the smallest radius, ns')
    parser.add_argument('--check-rows', action='store_true',
                        help='compare segments of every row with direct quadrature')
    parser.add_argument('--reuse-rows-from', type=Path,
                        help='atlas directory with the same contract whose rows are linked')
    parser.add_argument('--validate-midpoints', type=float, nargs='*',
                        help='held-out radii to check, m; without values the geometric midpoints of the axis')
    return parser


@dataclass
class _OpticalInputs:
    """The checked inputs of a build.

    Attributes
    ----------
    kernel : lighthit.TransportKernel
        Kernel of :func:`optical_kernel`.
    radii : (R,) array
        Full radius axis, m.
    selected : array
        Radii built by this run, m.
    """
    kernel: "lh.TransportKernel"
    radii: np.ndarray
    selected: np.ndarray


def _optical_inputs(parser: argparse.ArgumentParser, args: argparse.Namespace) -> _OpticalInputs:
    r"""Check the command line and open the kernel.

    The speed must be above threshold at every wavelength node,
    :math:`\beta n > 1`: below it a node has no cone and
    :math:`x_c = 1/\sqrt{\beta^2 n^2 - 1}` is undefined.

    Notes
    -----
    ``NUMBA_NUM_THREADS`` must be 1. The parallelism of the build is set
    by ``--workers`` (threads over source cells) and ``--radius-workers``
    (processes over radii); Numba threads would multiply it.
    """
    if args.workers < 1 or args.radius_workers < 1:
        parser.error('positive worker counts required')
    if numba.get_num_threads() != 1:
        parser.error('NUMBA_NUM_THREADS=1 required')
    radii = np.asarray(args.radii, float)
    increasing = np.isfinite(radii).all() and len(radii) >= 2 and not np.any(np.diff(radii) <= 0)
    if not increasing or radii[0] < MIN_RADIUS_M:
        parser.error(f'increasing radii >= {MIN_RADIUS_M:g} m required')
    if args.cells < MIN_CELLS or args.time_step <= 0:
        parser.error(f'positive time step and at least {MIN_CELLS} source cells required')
    selected = radii if args.build_radii is None else np.asarray(args.build_radii, float)
    if any(not np.any(radii == radius) for radius in selected):
        parser.error('build radii must occur in full radius axis')
    try:
        kernel = optical_kernel(args.model, args.first_entry_tables, args.settings)
    except ValueError as error:
        parser.error(str(error))
    if not 0 < args.beta <= 1 or np.any(args.beta * kernel.medium.phase_index <= 1):
        parser.error('beta must satisfy 0 < beta <= 1 and beta n > 1 at every wavelength node (Cherenkov threshold)')
    return _OpticalInputs(kernel=kernel, radii=radii, selected=selected)


@dataclass
class _TrackGrid:
    """The grid of an atlas, ready for the rows.

    Attributes
    ----------
    settings : dict
        Head of the manifest: the contract with the radius axis, the
        monomial powers and the storage layout.
    digest : str
        Contract hash.
    x : (K + 1,) array
        Edges of :math:`x = u/\\rho`.
    t : (M + 1,) array
        Edges of :math:`t = \\tau/\\rho`, ns/m.
    powers : (10, 2) int array
        Monomial powers of the looks.
    """
    settings: dict
    digest: str
    x: np.ndarray
    t: np.ndarray
    powers: np.ndarray


def _track_grid(kernel: "lh.TransportKernel", args: argparse.Namespace, radii: np.ndarray) -> _TrackGrid:
    """The contract of the command line, completed with the radius axis and the looks."""
    contract = grid_contract(kernel, cells=args.cells, time_step_ns=args.time_step,
                             min_radius=radii[0], max_time_ns=args.max_time_ns, beta=args.beta)
    settings = contract.settings
    basis = orientation_nodes()
    settings.update(
        radii_m=radii.tolist(), powers=basis.powers.tolist(), optics_grid_hash=contract.digest,
        row_storage=args.row_storage,
        orientation_condition_number=float(np.linalg.cond(basis.matrix)))
    return _TrackGrid(settings=settings, digest=contract.digest, x=np.asarray(settings['x_edges']),
                      t=np.asarray(settings['time_over_rho_edges']), powers=basis.powers)


def _open_atlas(*, args, parser, kernel, radii, selected, grid) -> "_AtlasBuild":
    """Open the manifest of the output directory, or start one.

    An existing manifest must carry the same contract hash, radius axis and
    storage layout.
    """
    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if (manifest['optics_grid_hash'] != grid.digest or manifest['radii_m'] != radii.tolist()
                or manifest.get('row_storage', 'compressed') != args.row_storage):
            parser.error('frozen cache contract differs; choose a new directory')
    else:
        manifest = {**grid.settings, 'status': 'building', 'rows': [], 'row_checks': {}}
        atomic_json(manifest_path, manifest)
    records = {float(row['rho_m']): row for row in manifest['rows']}
    x_cone = cone_axial_point(kernel.medium.phase_index, args.beta)
    return _AtlasBuild(args=args, kernel=kernel, radii=radii, selected=selected,
                       grid=grid, x_cone=x_cone, manifest=manifest, records=records,
                       manifest_path=manifest_path)


@dataclass
class _AtlasBuild:
    """The state of a build: inputs, grid, manifest and the rows present.

    Attributes
    ----------
    args : argparse.Namespace
        Command line.
    kernel : lighthit.TransportKernel
        Kernel of :func:`optical_kernel`.
    radii, selected : arrays
        Full radius axis and the radii of this run, m.
    grid : _TrackGrid
        Scaled grid and contract.
    x_cone : float
        Cone point :math:`x_c`, the centre of the row checks.
    manifest : dict
        Content of ``manifest.json``.
    records : dict
        Manifest records of the rows present, by radius in m.
    manifest_path : Path
        ``manifest.json``.
    """
    args: argparse.Namespace
    kernel: "lh.TransportKernel"
    radii: np.ndarray
    selected: np.ndarray
    grid: _TrackGrid
    x_cone: float
    manifest: dict
    records: dict
    manifest_path: Path

    def reuse_rows(self, parser: argparse.ArgumentParser) -> None:
        """Link the rows of another atlas with the same contract (``--reuse-rows-from``)."""
        directory = self.args.reuse_rows_from
        if not directory:
            return
        old = json.loads((directory / 'manifest.json').read_text())
        if old['optics_grid_hash'] != self.grid.digest:
            parser.error('reused rows have a different optics/grid contract')
        if old.get('row_storage', 'compressed') != self.args.row_storage:
            parser.error('reused rows have a different storage layout')
        for record in old['rows']:
            radius = float(record['rho_m'])
            if radius in self.records or not np.any(self.radii == radius):
                continue
            source = directory / record['file']
            if sha256_of_file(source) != record['sha256']:
                raise ValueError('reused row checksum mismatch')
            place_verified_row(source, self.args.output / record['file'], record['sha256'])
            self.records[radius] = {**record, 'reused_from': str(directory)}
            if str(radius) in old.get('row_checks', {}):
                self.manifest['row_checks'][str(radius)] = old['row_checks'][str(radius)]
        self._save_rows()

    def build_rows(self) -> None:
        """Build the selected radii that are not present; verify those that are (step 2)."""
        report_line(json.dumps(dict(
            contract_hash=self.grid.digest, source_cells=len(self.grid.x) - 1, time_edges=len(self.grid.t),
            radii=self.radii.tolist(), event_inputs=False,
            geometry_inputs=self.grid.settings['physics']['geometry_input'])))
        if self.args.radius_workers > 1:
            _parallel_rows(args=self.args, radii=self.radii, selected=self.selected, digest=self.grid.digest,
                           manifest=self.manifest, records=self.records, manifest_path=self.manifest_path)
        for radius in self.selected:
            radius = float(radius)
            if radius in self.records:
                self._verify_present_row(radius)
            else:
                self._build_one_row(radius)

    def _save_rows(self) -> None:
        """Write the manifest with the rows present, in increasing radius."""
        save_rows(self.manifest, self.records, self.manifest_path)

    def _check_row(self, row: dict, radius: float) -> list:
        """Row checks of one radius against direct quadrature (:func:`check_geometry`)."""
        def query(rho, look, u_1_m, u_2_m, tau_edges_ns):
            return row_query(row=row, radius=rho, x=self.grid.x, t=self.grid.t, powers=self.grid.powers,
                             look=look, u_1_m=u_1_m, u_2_m=u_2_m, tau_edges_ns=tau_edges_ns)
        return check_geometry(self.kernel, query, radius, self.x_cone, beta=self.args.beta)

    def _verify_present_row(self, radius: float) -> None:
        """Verify the checksum of a row built earlier; add its row checks if they are missing."""
        path = self.args.output / self.records[radius]['file']
        if sha256_of_file(path) != self.records[radius]['sha256']:
            raise ValueError('existing row checksum mismatch')
        if self.args.check_rows and str(radius) not in self.manifest['row_checks']:
            with np.load(path, allow_pickle=False) as data:
                row = {key: data[key].copy() for key in data.files}
            self.manifest['row_checks'][str(radius)] = self._check_row(row, radius)
            atomic_json(self.manifest_path, self.manifest)
        report_line(json.dumps(dict(verified_radius_m=radius)))

    def _build_one_row(self, radius: float) -> None:
        """Integrate one radius, write its file and its manifest record."""
        start, cpu = perf_counter(), process_time()

        def progress(completed, total):
            if completed % PROGRESS_EVERY_CELLS == 0 or completed == total:
                report_line(json.dumps(dict(
                    rho_m=radius, source_cells_completed=completed, source_cells_total=total,
                    elapsed_seconds=perf_counter() - start)))

        physics = self.grid.settings['physics']
        built = build_row(self.kernel, radius=radius, x=self.grid.x, t=self.grid.t, beta=physics['beta'],
                          speed_m_per_ns=physics['speed_m_per_ns'], progress=progress,
                          workers=self.args.workers)
        row = built.coefficients
        filename = f'rho-{radius:010.6f}.npz'
        path = self.args.output / filename
        _write_row(path, row, self.args.row_storage)
        record = dict(
            rho_m=radius, file=filename, sha256=sha256_of_file(path),
            build_cpu_s=process_time() - cpu, build_wall_s=perf_counter() - start,
            direct_cpu_s=built.metadata['build_cpu_s'],
            bytes_arrays=sum(value.nbytes for value in row.values()), bytes_file=path.stat().st_size)
        self.records[radius] = record
        if self.args.check_rows:
            self.manifest['row_checks'][str(radius)] = self._check_row(row, radius)
        self._save_rows()
        report_line(json.dumps(dict(radius_completed=record,
                                    checks=self.manifest['row_checks'].get(str(radius)))))

    def write_charges(self) -> None:
        """Collect the charge prefixes of all radii into ``charges.npz`` (step 3).

        The charges of every radius are small and are read together by the
        route; the time CDFs stay in the files of the rows. A completed
        atlas is verified against its recorded checksum.
        """
        if self.manifest['status'] == 'complete':
            path = self.args.output / self.manifest['charge_file']['file']
            if sha256_of_file(path) != self.manifest['charge_file']['sha256']:
                raise ValueError('completed charge cache checksum mismatch')
            return
        charge_left = []
        charge_right = []
        for radius in self.radii:
            with np.load(self.args.output / self.records[float(radius)]['file'], allow_pickle=False) as data:
                charge_left.append(data['charge_left'])
                charge_right.append(data['charge_right'])
        path = self.args.output / 'charges.npz'
        publish(path, write=lambda temporary: np.savez_compressed(
            temporary, charge_left=np.array(charge_left), charge_right=np.array(charge_right)), suffix='.npz')
        self.manifest['charge_file'] = dict(file=path.name, sha256=sha256_of_file(path))
        self.manifest['status'] = 'complete'
        self.manifest['rows'] = [self.records[float(radius)] for radius in self.radii]
        atomic_json(self.manifest_path, self.manifest)

    def validate_midpoints(self) -> None:
        r"""Check held-out radii between the nodes against direct quadrature (step 3).

        Without explicit radii the geometric midpoints
        :math:`\sqrt{\rho_j\rho_{j+1}}` of the axis are used: the points
        farthest, in :math:`\ln\rho`, from the stored rows.
        """
        if self.args.validate_midpoints is None:
            return
        midpoints = self.args.validate_midpoints or np.sqrt(self.radii[:-1] * self.radii[1:]).tolist()
        store = TrackFirstAtlasStore(self.args.output)
        checks = []
        for radius in midpoints:
            found = check_geometry(self.kernel, store.query, float(radius), self.x_cone, beta=self.args.beta)
            checks.extend(found)
            report_line(json.dumps(dict(held_out_rho_m=radius, checks=found)))
        atomic_json(self.args.output / 'midpoint-checks.json', dict(
            checks=checks, time_rows_loaded=store.time_row_loads,
            row_limit_bytes=store.rows.limit_bytes, resident_bytes=store.resident_bytes))

    def report(self) -> None:
        """Write the final status line."""
        report_line(json.dumps(dict(status=self.manifest['status'], finished_radii=len(self.records),
                                    total_radii=len(self.radii))))


if __name__ == '__main__':
    main()
