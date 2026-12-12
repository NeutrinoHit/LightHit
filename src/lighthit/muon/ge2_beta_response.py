r"""The cone of a muon slower than light in :math:`\delta = 1/\beta - 1`, and order :math:`\ge 2` of its slow pieces in one batch.

Why
---
Two parts of the route need the light of pieces with :math:`\beta < 1`.
The charge atlas of :mod:`lighthit.muon.ge2_charge_beta_atlas` corrects the
:math:`\beta = 1` rows by two *modes* of the cone in :math:`\delta`; this
module gives those modes (:func:`cone_beta_quadratic`, and the Taylor
coefficients :func:`cone_beta_taylor` they reduce to). Pieces outside the
range of the modes (the stopping end of a muon, where :math:`\beta` falls
fast and the clock :math:`\kappa = 1/(\beta c)` drifts) are few; their
order :math:`\ge 2` comes from the shower compiler of
:mod:`lighthit.hybrid_basis` in one batch for all OMs
(:func:`transport_ge2_tail_batch`), which takes every :math:`\beta` and
clock as it is.

Notation
--------
=========================  ===================================  ==========
symbol                     name in the code                     unit
=========================  ===================================  ==========
:math:`\delta`             :math:`1/\beta - 1`                  1
:math:`\delta_{max}`       :math:`1/\beta_{min} - 1`            1
:math:`n_b,\ \lambda_b`    phase index and wavelength of node   1, nm
                           :math:`b`
:math:`x_b`                :math:`\cos\theta_c = (1 +           1
                           \delta)/n_b`
:math:`h_{b\ell}(\delta)`  axial harmonics of the cone per      1/nm^2
                           unit :math:`c_0`
:math:`h^{(k)}_{b\ell}`    coefficient of :math:`\delta^k`      1/nm^2
=========================  ===================================  ==========

Method
------
1. **Cone** (as :func:`lighthit.muon.track_ge2_primitive.cone_harmonics`):

   .. math::
       h_{b\ell}(\delta) = \sqrt{\frac{2\ell + 1}{4\pi}}\,
           \frac{(1 - x_b^2)\, P_\ell(x_b)}{\lambda_b^2},
       \qquad x_b = \frac{1 + \delta}{n_b}.

2. **Taylor** (:func:`cone_beta_taylor`): with :math:`dx/d\delta = 1/n`,
   :math:`P_\ell' = \frac{\ell + 1}{2} P^{(1,1)}_{\ell-1}` and
   :math:`P_\ell'' = \frac{(\ell + 1)(\ell + 2)}{4} P^{(2,2)}_{\ell-2}`
   (Jacobi polynomials),

   .. math::
       h^{(1)} \propto \frac{(1 - x^2)P_\ell' - 2xP_\ell}{n}, \qquad
       h^{(2)} \propto \frac{(1 - x^2)P_\ell'' - 4xP_\ell' - 2P_\ell}{2n^2},

   at :math:`\delta = 0`; the remainder is :math:`O(\delta^3)`.
3. **Quadratic through three cones** (:func:`cone_beta_quadratic`): the
   parabola through the exact :math:`h` at :math:`0`,
   :math:`\delta_{max}/2` and :math:`\delta_{max}`. With the slopes
   :math:`m_{1/2} = (h(\delta_{max}/2) - h(0))/(\delta_{max}/2)` and
   :math:`m_1 = (h(\delta_{max}) - h(0))/\delta_{max}`,

   .. math::
       h^{(2)} = \frac{m_1 - m_{1/2}}{\delta_{max}/2}, \qquad
       h^{(1)} = m_{1/2} - \frac{\delta_{max}}{2} h^{(2)} .

   Over the whole range its error is several times below that of the
   Taylor series (``tests/test_ge2_beta_response.py``). Valid only while
   :math:`x_b < 1` for every node and :math:`\delta \le \delta_{max}`: at
   a threshold :math:`h` stops being smooth.
4. **Tail batch** (:func:`transport_ge2_tail_batch`): the slow pieces cut
   into pieces no longer than half a cell, those above the threshold for
   the largest :math:`n_b`, through
   :func:`lighthit.hybrid_basis.transport_hybrid_basis` with orders 0 and 1
   left out; the charge of every OM, and on request the spectrum and the
   bins of the OMs given. Points closer than :math:`r_{min}` are left to
   :mod:`lighthit.near_field`.

On the 103 m, 224-piece stopping tail of the 300 GeV muon the batch and the
direct primitive differ by :math:`4.2\cdot 10^{-5}` and
:math:`5.3\cdot 10^{-5}` in charge and 0.09 % and 0.25 % in the L1 of the
bins on the two OMs it reaches (``experiments/ideas/ge2-beta-atlas.toml``).
Docs: ``docs/muon-ge2.md``.
"""
from __future__ import annotations

from copy import copy
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time
from types import SimpleNamespace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
from scipy.special import eval_jacobi, eval_legendre

from ..constants import C_VACUUM_M_PER_NS

if TYPE_CHECKING:
    from ..ge2_kernel_store import Ge2KernelStore
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel

__all__ = ["TAIL_CELL_M", "TAIL_AZIMUTHAL_DEGREE", "TAIL_TIME_STEP_NS", "TAIL_RADIAL_TOLERANCE_PE",
           "Ge2TailBatch", "cone_beta_taylor", "cone_beta_quadratic", "subdivide_tail_elements",
           "transport_ge2_tail_batch"]

#: Cell of the shower compiler for the tail, m: the setting of the 300 GeV
#: tail check above. Not scanned (``docs/muon-ge2.md``, "Numbers to measure").
TAIL_CELL_M = 0.25

#: Highest azimuthal harmonic of the tail compiler: the setting of the same
#: check. Not scanned (``docs/muon-ge2.md``, "Numbers to measure").
TAIL_AZIMUTHAL_DEGREE = 4

#: Time step of the compiler's lattice, ns, and the light it may drop
#: beyond the radial window per OM, pe: the settings of the same check. Not
#: scanned (``docs/muon-ge2.md``, "Numbers to measure").
TAIL_TIME_STEP_NS = 0.02
TAIL_RADIAL_TOLERANCE_PE = 1e-4

#: Threshold of the charge pass that selects no OM for the time pass, pe:
#: ``KernelConfig`` requires a finite threshold, and the charge of an OM
#: never reaches this one. It is recorded in the metadata of the batch.
NO_OM_THRESHOLD_PE = 1e100


class Ge2TailBatch(NamedTuple):
    r"""Order :math:`\ge 2` of a batch of slow pieces at every OM (step 4).

    Attributes
    ----------
    charge_pe : (M,) array
        Charge per OM, pe.
    spectrum_pe : (W, M) complex array or None
        Spectrum per OM relative to ``time_origin_ns``, when asked.
    bins_pe : (M, T) array or None
        Bins per OM, when asked.
    omega_per_ns : (W,) array
    time_origin_ns : (M,) array
    metadata : dict
        Counts, settings and times.
    """
    charge_pe: np.ndarray
    spectrum_pe: np.ndarray | None
    bins_pe: np.ndarray | None
    omega_per_ns: np.ndarray
    time_origin_ns: np.ndarray
    metadata: dict


def cone_beta_taylor(wavelength_nm: np.ndarray, phase_index: np.ndarray, degree: int, order: int = 2) -> np.ndarray:
    r"""Taylor coefficients :math:`h^{(k)}_{b\ell}` of the cone at :math:`\delta = 0`, :math:`k \le 2` (step 2).

    Parameters
    ----------
    wavelength_nm, phase_index : (B,) arrays
        :math:`\lambda_b` (nm) and :math:`n_b > 1`.
    degree : int
        Highest :math:`\ell`.
    order : int
        Highest :math:`k`: 0, 1 or 2.

    Returns
    -------
    (order + 1, B, degree + 1) array
        :math:`h^{(k)}_{b\ell}`, 1/nm^2.

    Example
    -------
    :math:`h^{(0)}` is the cone of :math:`\beta = 1`:

    >>> from lighthit.muon.track_ge2_primitive import cone_harmonics
    >>> taylor = cone_beta_taylor(np.array([400.0]), np.array([1.35]), 4)
    >>> bool(np.allclose(taylor[0], cone_harmonics(np.array([400.0]), np.array([1.35]), beta=1.0, degree=4)))
    True
    """
    if order not in (0, 1, 2):
        raise ValueError('Taylor orders 0, 1 and 2 only')
    wavelength = np.asarray(wavelength_nm, float)
    n = np.asarray(phase_index, float)
    if wavelength.shape != n.shape or wavelength.ndim != 1 or np.any(n <= 1):
        raise ValueError('invalid optical arrays')
    x = 1 / n
    ell = np.arange(degree + 1)
    p = eval_legendre(ell[None, :], x[:, None])
    # P_l' and P_l'' from the Jacobi polynomials
    dp = np.zeros_like(p)
    ddp = np.zeros_like(p)
    if degree >= 1:
        dp[:, 1:] = (ell[None, 1:] + 1) / 2 * eval_jacobi(ell[None, 1:] - 1, 1, 1, x[:, None])
    if degree >= 2:
        ddp[:, 2:] = (ell[None, 2:] + 1) * (ell[None, 2:] + 2) / 4 * eval_jacobi(ell[None, 2:] - 2, 2, 2, x[:, None])
    factor = np.sqrt((2 * ell + 1) / (4 * np.pi))[None, :] / wavelength[:, None]**2
    values = [(1 - x[:, None]**2) * p]
    if order >= 1:
        values.append(((1 - x[:, None]**2) * dp - 2 * x[:, None] * p) / n[:, None])
    if order >= 2:
        values.append(((1 - x[:, None]**2) * ddp - 4 * x[:, None] * dp - 2 * p) / (2 * n[:, None]**2))
    return np.stack(values) * factor[None, :, :]


def cone_beta_quadratic(wavelength_nm: np.ndarray, phase_index: np.ndarray, degree: int,
                        beta_min: float) -> np.ndarray:
    r"""The parabola in :math:`\delta` through the exact cones at :math:`0, \delta_{max}/2, \delta_{max}` (step 3).

    Parameters
    ----------
    wavelength_nm, phase_index : (B,) arrays
        :math:`\lambda_b` (nm) and :math:`n_b`, with :math:`\beta_{min} n_b > 1`.
    degree : int
        Highest :math:`\ell`.
    beta_min : float
        :math:`\beta_{min} \in (0, 1]`.

    Returns
    -------
    (3, B, degree + 1) array
        :math:`h(0)`, :math:`h^{(1)}`, :math:`h^{(2)}`, 1/nm^2. For
        :math:`\delta_{max} \le \sqrt{\epsilon}` (machine :math:`\epsilon`),
        :func:`cone_beta_taylor`.

    Example
    -------
    Exact at :math:`\delta_{max}`:

    >>> from lighthit.muon.track_ge2_primitive import cone_harmonics
    >>> modes = cone_beta_quadratic(np.array([400.0]), np.array([1.35]), 4, 0.99)
    >>> delta = 1 / 0.99 - 1
    >>> exact = cone_harmonics(np.array([400.0]), np.array([1.35]), beta=0.99, degree=4)
    >>> bool(np.allclose(modes[0] + delta * modes[1] + delta**2 * modes[2], exact, rtol=1e-12))
    True
    """
    wavelength = np.asarray(wavelength_nm, float)
    n = np.asarray(phase_index, float)
    if (wavelength.ndim != 1 or wavelength.shape != n.shape or not len(wavelength)
            or not np.isfinite(wavelength).all() or np.any(wavelength <= 0)
            or not np.isfinite(n).all() or np.any(n <= 1)
            or not np.isfinite(beta_min) or not 0 < beta_min <= 1
            or np.any(beta_min * n <= 1)):
        raise ValueError('finite above-threshold beta interval and optical arrays required')
    delta = 1 / float(beta_min) - 1
    if delta <= np.sqrt(np.finfo(float).eps):
        return cone_beta_taylor(wavelength, n, degree)
    ell = np.arange(degree + 1)
    factor = np.sqrt((2 * ell + 1) / (4 * np.pi))[None, :] / wavelength[:, None]**2

    def exact_cone(delta_node: float) -> np.ndarray:
        """h(delta_node) of step 1."""
        x = (1 + delta_node) / n[:, None]
        return (1 - x * x) * eval_legendre(ell[None, :], x) * factor

    base = exact_cone(0.)
    slope_half = (exact_cone(delta / 2) - base) / (delta / 2)
    slope_end = (exact_cone(delta) - base) / delta
    second = (slope_end - slope_half) / (delta / 2)
    return np.stack((base, slope_half - delta / 2 * second, second))


def subdivide_tail_elements(source: SpectralLightElements, max_length_m: float) -> SpectralLightElements:
    r"""Cut pieces into equal parts no longer than ``max_length_m``; :math:`c_0`, :math:`c_2` and the clock kept (step 4).

    Parameters
    ----------
    source : lighthit.sources.SpectralLightElements
    max_length_m : float
        Longest part, m.

    Returns
    -------
    lighthit.sources.SpectralLightElements
        ``source`` itself when no piece is longer.

    Example
    -------
    >>> from lighthit.sources import SpectralLightElements
    >>> piece = SpectralLightElements(start_m=np.zeros((1, 3)), direction=np.array([[0.0, 0.0, 1.0]]),
    ...                               length_m=np.array([1.0]), coefficient0=np.array([2.0]),
    ...                               coefficient2=np.array([-2.0]), beta=np.array([1.0]), start_ns=np.array([0.0]),
    ...                               end_ns=np.array([3.3]), row_index=np.arange(1), uid=np.zeros(1, int))
    >>> parts = subdivide_tail_elements(piece, 0.3)
    >>> parts.length_m.tolist(), float(parts.coefficient0.sum())
    ([0.25, 0.25, 0.25, 0.25], 2.0)
    """
    from ..sources import SpectralLightElements
    if not np.isfinite(max_length_m) or max_length_m <= 0:
        raise ValueError('invalid substep length')
    counts = np.maximum(1, np.ceil(source.length_m / max_length_m).astype(int))
    if np.all(counts == 1):
        return source
    indices = np.repeat(np.arange(len(source)), counts)
    local = np.arange(len(indices)) - np.repeat(np.cumsum(counts) - counts, counts)
    fraction = local / counts[indices]
    share = 1 / counts[indices]
    lengths = source.length_m[indices]
    duration = source.end_ns[indices] - source.start_ns[indices]
    return SpectralLightElements(
        start_m=source.start_m[indices] + (fraction * lengths)[:, None] * source.direction[indices],
        direction=source.direction[indices], length_m=lengths * share,
        coefficient0=source.coefficient0[indices] * share, coefficient2=source.coefficient2[indices] * share,
        beta=source.beta[indices], start_ns=source.start_ns[indices] + fraction * duration,
        end_ns=source.start_ns[indices] + (fraction + share) * duration, row_index=np.arange(len(indices)),
        uid=source.uid[indices], cone_model=source.cone_model)


def transport_ge2_tail_batch(kernel: TransportKernel, source: SpectralLightElements,
                             store: Ge2KernelStore | str | Path, *, full: bool = False, cell_m: float = TAIL_CELL_M,
                             azimuthal_degree: int = TAIL_AZIMUTHAL_DEGREE,
                             time_origin_ns: np.ndarray | None = None) -> Ge2TailBatch:
    r"""Order :math:`\ge 2` of the slow pieces at all OMs of ``kernel``, one compiled source (step 4).

    Give only the pieces the route assigns to the tail, and nothing of them
    elsewhere. For ``full=True`` give a kernel of the OMs the charge pass
    selected.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    source : lighthit.sources.SpectralLightElements
        The slow pieces, nonempty.
    store : lighthit.ge2_kernel_store.Ge2KernelStore or path
        The order :math:`\ge 2` pack.
    full : bool
        Also the spectrum and the bins.
    cell_m : float
        Cell of the compiler, m; the pieces are cut to ``cell_m / 2``.
    azimuthal_degree : int
        Highest azimuthal harmonic, at most the source degree.
    time_origin_ns : (M,) array or None
        Time origin per OM; None: that of the compiler.

    Returns
    -------
    Ge2TailBatch

    Example
    -------
    Used by :func:`lighthit.muon.universal_primary.transport_universal_primary`
    for the stopping tail; it needs the tables of a data bundle::

        batch = transport_ge2_tail_batch(kernel, tail, pack, cell_m=0.25)
        batch.charge_pe  # one charge per OM
    """
    from ..ge2_kernel_store import Ge2KernelStore
    from ..hybrid_basis import transport_hybrid_basis
    from ..readout import inverse_bins
    from ..shower_basis import ShowerBasis
    from scipy.interpolate import CubicSpline
    if not len(source):
        raise ValueError('tail source must be nonempty')
    original_count = len(source)
    source = subdivide_tail_elements(source, cell_m / 2)
    if azimuthal_degree < 0 or azimuthal_degree > kernel.config.source_degree:
        raise ValueError('invalid angular band')
    local = copy(kernel)
    # no OM is selected for the time pass unless full
    local.config = replace(kernel.config, threshold_pe=0. if full else NO_OM_THRESHOLD_PE,
                           azimuthal_degree=int(azimuthal_degree))
    if isinstance(store, (str, bytes)) or hasattr(store, '__fspath__'):
        store = Ge2KernelStore.load(store)
    local._ge2_store = store
    count = len(local.detector.positions_m)
    edges = np.asarray(local.config.relative_time_edges_ns)
    phase_index = local.medium.sample(local.wavelength.wavelength_nm)['phase_index']
    valid = source.beta * np.max(phase_index) > 1
    filtered = source if valid.all() else source.subset(valid)
    if not len(filtered):
        raise ValueError('tail has no above-threshold source')

    def no_prompt(*unused, **kwargs):
        """Orders 0 and 1 as zero: this batch is order >= 2 alone."""
        origins = kwargs.get('time_origin_ns')
        if origins is None:
            first = int(np.argmin(filtered.start_ns))
            fastest = float(np.min(local.medium.sample(local.wavelength.wavelength_nm)['group_index']))
            origins = (filtered.start_ns[first] + np.linalg.norm(local.detector.positions_m - filtered.start_m[first],
                                                                  axis=1) * fastest / C_VACUUM_M_PER_NS)
        return SimpleNamespace(relative_time_edges_ns=edges, time_origin_ns=np.asarray(origins),
                               charge_orders_pe=np.zeros((count, 2)), charge_pe=np.zeros(count),
                               computed=np.ones(count, bool), bins_orders_pe=np.zeros((count, len(edges) - 1, 2)),
                               metadata=dict(prompt_algorithm='not calculated: isolated >=2 tail',
                                             order1_level=[0] * count))

    local.transport_prompt = no_prompt
    basis = ShowerBasis(cell_m=cell_m, track_uid=None, spectral_fusion=True, transverse='stencil',
                        time_step_ns=TAIL_TIME_STEP_NS, radial_high_m=local.config.radial_range_m[1],
                        radial_tail_tolerance_pe=TAIL_RADIAL_TOLERANCE_PE)
    wall = perf_counter()
    cpu = process_time()
    response = transport_hybrid_basis(local, filtered, basis, frequency_nodes=len(local.config.omega_per_ns),
                                      store=store, near_points='exclude')
    cpu = process_time() - cpu
    wall = perf_counter() - wall
    origins = response.time_origin_ns if time_origin_ns is None else np.asarray(time_origin_ns, float)
    if origins.shape != (count,) or not np.isfinite(origins).all():
        raise ValueError('invalid receiver time origins')
    spectrum = None
    bins = None
    if full:
        spectrum = response.spectrum_ge2_pe * np.exp(-1j * response.omega_per_ns[:, None] * origins[None, :])
        readout = local.config.readout_omega_per_ns
        if readout is None:
            readout = response.omega_per_ns
        relative = spectrum if np.array_equal(readout, response.omega_per_ns) else \
            CubicSpline(response.omega_per_ns, spectrum, axis=0)(readout)
        bins = inverse_bins(readout, relative, edges)
    metadata = dict(source_elements=original_count, subdivided_elements=len(source),
                    max_substep_m=float(np.max(source.length_m)), above_threshold_elements=len(filtered),
                    modules=count, cpu_seconds=cpu, wall_seconds=wall, full=bool(full), cell_m=float(cell_m),
                    azimuthal_degree=int(azimuthal_degree), compiler_metadata=response.metadata,
                    source_beta_range=[float(source.beta.min()), float(source.beta.max())],
                    approximation='existing cubic axial slices, transverse stencil, angular band and0.02ns time lattice',
                    source_policy='actual beta and wavelength-dependent cone; no beta1 approximation',
                    prompt_computed=False)
    return Ge2TailBatch(charge_pe=response.charge_components_pe[:, 2].copy(), spectrum_pe=spectrum, bins_pe=bins,
                        omega_per_ns=response.omega_per_ns.copy(), time_origin_ns=origins.copy(), metadata=metadata)
