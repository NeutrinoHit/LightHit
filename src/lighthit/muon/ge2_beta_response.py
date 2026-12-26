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
============================  ===============================  ==========
symbol                        name in the code                 unit
============================  ===============================  ==========
:math:`\delta`                ``delta`` = :math:`1/\beta - 1`  1
:math:`\delta_{max}`          ``delta_max`` =                  1
                              :math:`1/\beta_{min} - 1`
:math:`n_b,\ \lambda_b`       ``n``, ``wavelength_nm``: phase  1, nm
                              index and wavelength of node
                              :math:`b`
:math:`x_b`                   ``x``, :math:`\cos\theta_c =     1
                              (1 + \delta)/n_b`
:math:`h_{b\ell}(\delta)`     axial harmonics of the cone      1/nm^2
                              per unit :math:`c_0`
:math:`h^{(k)}_{b\ell}`       ``h0``, ``h1``, ``h2``:          1/nm^2
                              coefficient of :math:`\delta^k`
:math:`c_0,\ c_2`             ``coefficient0``,                nm
                              ``coefficient2``: the Cherenkov
                              yield of a piece is
                              :math:`c_0 + c_2/n^2`
                              (``SpectralLightElements``)
:math:`c`                     ``C_VACUUM_M_PER_NS``: speed of  m/ns
                              light in vacuum
:math:`\omega_w`              ``omega_per_ns``                 rad/ns
:math:`t_{0,m}`               ``time_origin_ns`` of OM         ns
                              :math:`m`
:math:`n_{g,min}`             ``group_index_min``              1
:math:`n_{max}`               largest phase index of the       1
                              wavelength nodes
:math:`\beta_{min}`           ``beta_min``: smallest speed     1
                              of the batch (in units of
                              :math:`c`)
:math:`r_{min}`               ``radial_range_m[0]`` of the     m
                              kernel config: nearest
                              distance transported
:math:`\vec r_m`              ``kernel.detector.positions_m``  m
                              of OM :math:`m`
:math:`t_1,\ \vec r_1`        ``start_ns``, ``start_m`` of     ns, m
                              the piece that starts first
:math:`S^{abs}_m,\ S_m`       ``spectrum_abs_pe``,             pe
                              ``spectrum_pe``: spectrum of OM
                              :math:`m` in absolute time and
                              relative to :math:`t_{0,m}`
============================  ===============================  ==========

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
   (Jacobi polynomials), at :math:`\delta = 0`, :math:`x_b = 1/n_b`, with
   the factor :math:`f_{b\ell} = \sqrt{(2\ell + 1)/4\pi}/\lambda_b^2`,

   .. math::
       h^{(1)}_{b\ell} = f_{b\ell}\,
           \frac{(1 - x^2)P_\ell' - 2xP_\ell}{n_b}, \qquad
       h^{(2)}_{b\ell} = f_{b\ell}\,
           \frac{(1 - x^2)P_\ell'' - 4xP_\ell' - 2P_\ell}{2n_b^2},

   the remainder is :math:`O(\delta^3)`.
3. **Quadratic through three cones** (:func:`cone_beta_quadratic`): the
   parabola :math:`h(0) + h^{(1)}\delta + h^{(2)}\delta^2` through the exact
   :math:`h` at :math:`0`, :math:`\delta_{max}/2` and :math:`\delta_{max}`.
   With the slopes
   :math:`m_{1/2} = (h(\delta_{max}/2) - h(0))/(\delta_{max}/2)` and
   :math:`m_1 = (h(\delta_{max}) - h(0))/\delta_{max}`
   (``slope_half``, ``slope_end``),

   .. math::
       h^{(2)} = \frac{m_1 - m_{1/2}}{\delta_{max}/2}, \qquad
       h^{(1)} = m_{1/2} - \frac{\delta_{max}}{2} h^{(2)},

   since :math:`m_{1/2} = h^{(1)} + h^{(2)}\delta_{max}/2` and
   :math:`m_1 = h^{(1)} + h^{(2)}\delta_{max}`.

   Over the whole range its error is about 20 times below that of the
   Taylor series (maximum over :math:`[0, \delta_{max}]` for
   :math:`\beta_{min} = 0.99`, degree 8 and the three nodes of
   ``tests/test_ge2_beta_response.py``:
   :math:`8.0\cdot 10^{-12}` against :math:`1.6\cdot 10^{-10}` 1/nm^2;
   ``test_parabola_is_much_closer_than_taylor_over_the_range``). Valid
   only while :math:`x_b < 1` for every node and
   :math:`\delta \le \delta_{max}`: at a threshold :math:`h` stops being
   smooth.
4. **Tail batch** (:func:`transport_ge2_tail_batch`), in the steps of its
   body:

   a. cut the slow pieces into parts no longer than half a cell
      (:func:`subdivide_tail_elements`);
   b. keep the parts above the threshold for the largest :math:`n_b`,
      :math:`\beta\, n_{max} > 1`;
   c. compile and transport them through
      :func:`lighthit.hybrid_basis.transport_hybrid_basis` with orders 0
      and 1 left out (``_prompt_off``); the charge of every OM is the
      order :math:`\ge 2` component (index 2 of ``charge_components_pe``).
      Points closer than :math:`r_{min}` are left to
      :mod:`lighthit.near_field`;
   d. on request, refer the spectrum to the time origin of every OM,

      .. math::
          S_m(\omega_w) = S^{abs}_m(\omega_w)\, e^{-i\omega_w t_{0,m}},
          \qquad
          t_{0,m} = t_1 + |\vec r_m - \vec r_1|\,\frac{n_{g,min}}{c},

      with piece 1 the one that starts first and :math:`n_{g,min}` the
      smallest group index of the nodes. This is a time origin, not the
      earliest arrival. The sign follows
      :func:`lighthit.readout.inverse_bins`, where a flash at :math:`t_0`
      has :math:`U = e^{i\omega t_0}`; :math:`S^{abs}` is the spectrum in
      absolute time. Then the bins are read from the spectrum
      (``readout_omega_per_ns`` of the kernel; the spectrum is interpolated
      onto it by a cubic spline in :math:`\omega` when the grids differ).

On the 103 m, 224-piece stopping tail of the 300 GeV muon the batch and the
direct primitive differ by :math:`4.2\cdot 10^{-5}` and
:math:`5.3\cdot 10^{-5}` (relative, in charge) and 0.09 % and 0.25 % in the
L1 of the bins on the two OMs it reaches
(``experiments/ideas/ge2-beta-atlas.toml``, run with
``PYTHONPATH=src python experiments/run.py run 'ge2-beta-atlas/*'``).
Docs: ``docs/muon-ge2.md``.
"""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter, process_time
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
from scipy.special import eval_jacobi, eval_legendre

from ..constants import C_VACUUM_M_PER_NS

if TYPE_CHECKING:
    from ..ge2_kernel_store import Ge2KernelStore
    from ..shower_basis import ShowerBasis
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel

__all__ = ["TAIL_CELL_M", "TAIL_AZIMUTHAL_DEGREE", "TAIL_TIME_STEP_NS", "TAIL_RADIAL_TOLERANCE_PE",
           "Ge2TailBatch", "cone_beta_taylor", "cone_beta_quadratic", "subdivide_tail_elements",
           "transport_ge2_tail_batch"]

#: Cell of the shower compiler for the tail, m: the setting of the 300 GeV
#: tail check above. 0.125 and 0.5 m change the light of a stopping muon by less than
#: 3e-7 of its Poisson error (``docs/muon-ge2.md``, "Settings of the tail").
TAIL_CELL_M = 0.25

#: Highest azimuthal harmonic of the tail compiler: the setting of the same
#: check. 2 instead of 4 changes the same light by 2.3e-4 (same section).
TAIL_AZIMUTHAL_DEGREE = 4

#: Time step of the compiler's lattice, ns, and the light it may drop
#: beyond the radial window per OM, pe: the settings of the same check. The
#: linear deposit in time is off by :math:`(\omega\Delta t)^2/8`, 7.2e-5 at the
#: highest frequency of the tables, 1.2 rad/ns; the window is a hundredth of the
#: 0.01 pe of an active OM, and 1e-6 and 1e-2 pe give the same light.
TAIL_TIME_STEP_NS = 0.02
TAIL_RADIAL_TOLERANCE_PE = 1e-4

#: Threshold of the charge pass that selects no OM for the time pass, pe:
#: ``KernelConfig`` requires a finite threshold, and the charge of an OM
#: never reaches this one. It is recorded in the metadata of the batch.
NO_OM_THRESHOLD_PE = 1e100


@dataclass(frozen=True)
class Ge2TailBatch:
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
        Angular frequency nodes of ``spectrum_pe``, rad/ns.
    time_origin_ns : (M,) array
        Time origin :math:`t_{0,m}` of each OM, to which ``spectrum_pe`` and
        ``bins_pe`` refer, ns.
    metadata : dict
        Counts (``source_elements``, ``subdivided_elements``,
        ``above_threshold_elements``, ``modules``), the settings
        (``cell_m``, ``azimuthal_degree``, ``max_substep_m``,
        ``source_beta_range``, ``full``), ``cpu_seconds`` and
        ``wall_seconds`` of the compilation and transport, the metadata of the
        compiler and the description of the approximation.
    """
    charge_pe: np.ndarray
    spectrum_pe: np.ndarray | None
    bins_pe: np.ndarray | None
    omega_per_ns: np.ndarray
    time_origin_ns: np.ndarray
    metadata: dict


def _checked_cone_inputs(wavelength_nm, phase_index) -> tuple[np.ndarray, np.ndarray]:
    """The nodes as float arrays: one dimension, finite, :math:`\\lambda > 0` and :math:`n > 1`."""
    wavelength = np.asarray(wavelength_nm, float)
    n = np.asarray(phase_index, float)
    if wavelength.ndim != 1 or not len(wavelength):
        raise ValueError(f'invalid optical arrays: wavelength must be a nonempty 1-D array, got shape {wavelength.shape}')
    if wavelength.shape != n.shape:
        raise ValueError(f'invalid optical arrays: wavelength shape {wavelength.shape} differs from phase index shape {n.shape}')
    if not np.isfinite(wavelength).all() or not np.isfinite(n).all():
        raise ValueError('invalid optical arrays: wavelength and phase index must be finite')
    if np.any(wavelength <= 0):
        raise ValueError(f'invalid optical arrays: wavelength must be positive, got min {wavelength.min()} nm')
    if np.any(n <= 1):
        raise ValueError(f'invalid optical arrays: phase index must exceed 1, got min {n.min()}')
    return wavelength, n


def _cone_factor(wavelength: np.ndarray, degree: int) -> np.ndarray:
    r""":math:`f_{b\ell} = \sqrt{(2\ell + 1)/4\pi}/\lambda_b^2`, shape ``(B, degree + 1)``, 1/nm^2.

    The normalisation of :func:`lighthit.muon.track_ge2_primitive.cone_harmonics`.
    """
    ell = np.arange(degree + 1)
    return np.sqrt((2 * ell + 1) / (4 * np.pi))[None, :] / wavelength[:, None]**2


def cone_beta_taylor(wavelength_nm: np.ndarray, phase_index: np.ndarray, degree: int, order: int = 2) -> np.ndarray:
    r"""Taylor coefficients :math:`h^{(k)}_{b\ell}` of the cone at :math:`\delta = 0`, :math:`k \le 2` (step 2).

    With :math:`x = 1/n_b`, :math:`f_{b\ell} = \sqrt{(2\ell + 1)/4\pi}/\lambda_b^2`:

    .. math::
        h^{(0)} = f\,(1 - x^2)P_\ell, \quad
        h^{(1)} = f\,\frac{(1 - x^2)P_\ell' - 2xP_\ell}{n_b}, \quad
        h^{(2)} = f\,\frac{(1 - x^2)P_\ell'' - 4xP_\ell' - 2P_\ell}{2n_b^2},

    all at :math:`x = 1/n_b`. Derivation: :math:`h = f(1 - x^2)P_\ell(x)` with
    :math:`x = (1 + \delta)/n`; :math:`dx/d\delta = 1/n` and
    :math:`d[(1 - x^2)P_\ell]/dx = (1 - x^2)P_\ell' - 2xP_\ell`,
    :math:`d^2[\ldots]/dx^2 = (1 - x^2)P_\ell'' - 4xP_\ell' - 2P_\ell`, and
    :math:`h^{(2)}` carries the factor :math:`1/2` of the Taylor series.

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
    :math:`h^{(0)}` is the cone of :math:`\beta = 1`; for :math:`\ell = 0`,
    :math:`n = 1.35`, :math:`\lambda = 400` nm it is
    :math:`(1 - 1/n^2)/(\sqrt{4\pi}\lambda^2) = 0.451303/(3.544908
    \cdot 160000) = 7.957\cdot 10^{-7}` 1/nm^2:

    >>> taylor = cone_beta_taylor(np.array([400.0]), np.array([1.35]), 4)
    >>> float(round(taylor[0, 0, 0] * 1e7, 3))
    7.957
    >>> from lighthit.muon.track_ge2_primitive import cone_harmonics
    >>> bool(np.allclose(taylor[0], cone_harmonics(np.array([400.0]), np.array([1.35]), beta=1.0, degree=4)))
    True
    """
    if order not in (0, 1, 2):
        raise ValueError('Taylor orders 0, 1 and 2 only')
    wavelength, n = _checked_cone_inputs(wavelength_nm, phase_index)
    x = 1 / n[:, None]
    ell = np.arange(degree + 1)
    legendre = eval_legendre(ell[None, :], x)
    # P_l' and P_l'' from the Jacobi polynomials; P_0' = P_1'' = P_0'' = 0
    legendre_d1 = np.zeros_like(legendre)
    legendre_d2 = np.zeros_like(legendre)
    if degree >= 1:
        legendre_d1[:, 1:] = (ell[None, 1:] + 1) / 2 * eval_jacobi(ell[None, 1:] - 1, 1, 1, x)
    if degree >= 2:
        legendre_d2[:, 2:] = (ell[None, 2:] + 1) * (ell[None, 2:] + 2) / 4 * eval_jacobi(ell[None, 2:] - 2, 2, 2, x)
    factor = _cone_factor(wavelength, degree)
    values = [(1 - x**2) * legendre]
    if order >= 1:
        values.append(((1 - x**2) * legendre_d1 - 2 * x * legendre) / n[:, None])
    if order >= 2:
        values.append(((1 - x**2) * legendre_d2 - 4 * x * legendre_d1 - 2 * legendre) / (2 * n[:, None]**2))
    return np.stack(values) * factor[None, :, :]


def cone_beta_quadratic(wavelength_nm: np.ndarray, phase_index: np.ndarray, degree: int,
                        beta_min: float) -> np.ndarray:
    r"""The parabola in :math:`\delta` through the exact cones at :math:`0, \delta_{max}/2, \delta_{max}` (step 3).

    .. math::
        h(\delta) \approx h_0 + h^{(1)}\delta + h^{(2)}\delta^2, \qquad
        h^{(2)} = \frac{m_1 - m_{1/2}}{\delta_{max}/2}, \quad
        h^{(1)} = m_{1/2} - \frac{\delta_{max}}{2}h^{(2)},

    with the exact cone :math:`h(\delta) = f_{b\ell}(1 - x^2)P_\ell(x)`,
    :math:`x = (1 + \delta)/n_b`, and the slopes :math:`m_{1/2}`, :math:`m_1`
    of step 3 of the module. It is exact at the three nodes. It requires
    every node to stay above its Cherenkov threshold,
    :math:`x_b = (1 + \delta)/n_b < 1` for all
    :math:`\delta \le \delta_{max}`.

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
        where the slopes lose their digits, the output of
        :func:`cone_beta_taylor`.

    Raises
    ------
    ValueError
        For non-finite or non-positive input, :math:`n \le 1`, a
        :math:`\beta_{min}` outside :math:`(0, 1]` or one for which a node is
        at or below its threshold.

    Example
    -------
    Exact at :math:`\delta_{max}`:

    >>> from lighthit.muon.track_ge2_primitive import cone_harmonics
    >>> modes = cone_beta_quadratic(np.array([400.0]), np.array([1.35]), 4, 0.99)
    >>> delta_max = 1 / 0.99 - 1
    >>> exact = cone_harmonics(np.array([400.0]), np.array([1.35]), beta=0.99, degree=4)
    >>> bool(np.allclose(modes[0] + delta_max * modes[1] + delta_max**2 * modes[2], exact, rtol=1e-12))
    True
    """
    wavelength, n = _checked_cone_inputs(wavelength_nm, phase_index)
    if not np.isfinite(beta_min) or not 0 < beta_min <= 1:
        raise ValueError(f'above-threshold interval needs beta_min finite and in (0, 1], got {beta_min}')
    if np.any(beta_min * n <= 1):
        raise ValueError(f'above-threshold interval needs every node above its Cherenkov threshold: '
                         f'beta_min * n must exceed 1, got min {(beta_min * n).min()}')
    delta_max = 1 / float(beta_min) - 1
    if delta_max <= np.sqrt(np.finfo(float).eps):
        return cone_beta_taylor(wavelength, n, degree)
    ell = np.arange(degree + 1)
    factor = _cone_factor(wavelength, degree)

    def exact_cone(delta: float) -> np.ndarray:
        """h(delta) of step 1."""
        x = (1 + delta) / n[:, None]
        return (1 - x * x) * eval_legendre(ell[None, :], x) * factor

    h0 = exact_cone(0.)
    slope_half = (exact_cone(delta_max / 2) - h0) / (delta_max / 2)
    slope_end = (exact_cone(delta_max) - h0) / delta_max
    h2 = (slope_end - slope_half) / (delta_max / 2)
    h1 = slope_half - delta_max / 2 * h2
    return np.stack((h0, h1, h2))


def subdivide_tail_elements(source: SpectralLightElements, max_length_m: float) -> SpectralLightElements:
    r"""Cut pieces into equal parts no longer than ``max_length_m``; :math:`c_0`, :math:`c_2` and the clock kept (step 4a).

    Piece :math:`i` of length :math:`L_i`, direction :math:`\hat u_i`, start
    :math:`\vec r_i`, times :math:`t_i`, :math:`t_i^{end}` and coefficients
    :math:`c_{0,i}`, :math:`c_{2,i}` is cut into

    .. math::
        N_i = \max(1, \lceil L_i / L_{max} \rceil)

    parts. Part :math:`j = 0 \ldots N_i - 1` has

    .. math::
        \vec r_{ij} = \vec r_i + \frac{j}{N_i} L_i \hat u_i, \quad
        L_{ij} = \frac{L_i}{N_i}, \quad
        c_{k,ij} = \frac{c_{k,i}}{N_i}, \quad
        t_{ij} = t_i + \frac{j}{N_i}(t_i^{end} - t_i), \quad
        t_{ij}^{end} = t_i + \frac{j + 1}{N_i}(t_i^{end} - t_i),

    so the parts add up to the piece (the light and the clock) and
    :math:`\beta` is the same.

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
        raise ValueError(f'max_length_m must be finite and positive, got {max_length_m}')
    counts = np.maximum(1, np.ceil(source.length_m / max_length_m).astype(int))
    if np.all(counts == 1):
        return source
    # indices[k]: the piece i of part k; part_number[k]: its j (0 ... N_i - 1)
    indices = np.repeat(np.arange(len(source)), counts)
    first_part_of_piece = np.cumsum(counts) - counts
    part_number = np.arange(len(indices)) - np.repeat(first_part_of_piece, counts)
    fraction = part_number / counts[indices]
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


@dataclass(frozen=True)
class _ZeroPromptResponse:
    """Orders 0 and 1 as zero for :func:`lighthit.hybrid_basis.transport_hybrid_basis`.

    The fields are those the compiler reads from the prompt response of the
    kernel: the bin edges, the time origins of the OMs, the charges and bins
    of orders 0 and 1 (zeros, shape ``(M, 2)`` and ``(M, T, 2)``), the
    computed mask (all OMs) and the metadata.
    """
    relative_time_edges_ns: np.ndarray
    time_origin_ns: np.ndarray
    charge_orders_pe: np.ndarray
    charge_pe: np.ndarray
    computed: np.ndarray
    bins_orders_pe: np.ndarray
    metadata: dict


def _default_time_origin_ns(kernel: TransportKernel, source: SpectralLightElements) -> np.ndarray:
    r""":math:`t_{0,m} = t_1 + |\vec r_m - \vec r_1|\, n_{g,min}/c`, shape ``(M,)``, ns.

    Piece 1 is the one of ``source`` that starts first; :math:`n_{g,min}` is
    the smallest group index of the wavelength nodes. A time origin, not the
    earliest arrival.
    """
    first = int(np.argmin(source.start_ns))
    group_index_min = float(np.min(kernel.medium.sample(kernel.wavelength.wavelength_nm)['group_index']))
    distance_m = np.linalg.norm(kernel.detector.positions_m - source.start_m[first], axis=1)
    return source.start_ns[first] + distance_m * group_index_min / C_VACUUM_M_PER_NS


def _prompt_off(kernel: TransportKernel, source: SpectralLightElements) -> Callable:
    """A replacement of ``kernel.transport_prompt`` that returns orders 0 and 1 as zero (step 4c).

    The batch is order :math:`\\ge 2` alone; the compiler asks the kernel
    for the prompt orders, and gets zeros with the time origins of
    :func:`_default_time_origin_ns` unless it passes its own
    ``time_origin_ns``.
    """
    edges = np.asarray(kernel.config.relative_time_edges_ns)
    n_oms = len(kernel.detector.positions_m)

    def transport_prompt(*unused, **kwargs) -> _ZeroPromptResponse:
        origins = kwargs.get('time_origin_ns')
        if origins is None:
            origins = _default_time_origin_ns(kernel, source)
        return _ZeroPromptResponse(
            relative_time_edges_ns=edges, time_origin_ns=np.asarray(origins),
            charge_orders_pe=np.zeros((n_oms, 2)), charge_pe=np.zeros(n_oms),
            computed=np.ones(n_oms, bool), bins_orders_pe=np.zeros((n_oms, len(edges) - 1, 2)),
            metadata=dict(prompt_algorithm='not calculated: isolated >=2 tail',
                          order1_level=[0] * n_oms))
    return transport_prompt


def _tail_kernel(kernel: TransportKernel, store: Ge2KernelStore | str | Path, *, full: bool,
                 azimuthal_degree: int) -> TransportKernel:
    """A copy of ``kernel`` with the order >= 2 pack and the settings of the tail.

    Without ``full`` the threshold of the charge pass is
    :data:`NO_OM_THRESHOLD_PE`, so that no OM is selected for the time pass.
    ``_ge2_store`` is the attribute the compiler reads the pack from; a path
    is loaded there, and the loaded store is the one the transport uses.
    """
    from ..ge2_kernel_store import Ge2KernelStore
    source_degree = kernel.config.source_degree
    if azimuthal_degree < 0 or azimuthal_degree > source_degree:
        raise ValueError(f'azimuthal_degree must be in 0 ... {source_degree} (the source degree), got {azimuthal_degree}')
    tail_kernel = copy(kernel)
    tail_kernel.config = replace(kernel.config, threshold_pe=0. if full else NO_OM_THRESHOLD_PE,
                           azimuthal_degree=int(azimuthal_degree))
    if isinstance(store, (str, bytes)) or hasattr(store, '__fspath__'):
        store = Ge2KernelStore.load(store)
    tail_kernel._ge2_store = store
    return tail_kernel


def _above_threshold(kernel: TransportKernel, source: SpectralLightElements) -> SpectralLightElements:
    r"""The pieces with :math:`\beta\, n_{max} > 1` (step 4b); an error if there are none."""
    phase_index = kernel.medium.sample(kernel.wavelength.wavelength_nm)['phase_index']
    is_above_threshold = source.beta * np.max(phase_index) > 1
    above_threshold_pieces = source if is_above_threshold.all() else source.subset(is_above_threshold)
    if not len(above_threshold_pieces):
        raise ValueError('tail has no above-threshold source')
    return above_threshold_pieces


def _tail_basis(kernel: TransportKernel, cell_m: float) -> ShowerBasis:
    """The shower basis of the tail: cell ``cell_m``, spectral fusion, transverse stencil (step 4c).

    The time step, the radial window and the radial tolerance are
    :data:`TAIL_TIME_STEP_NS`, the upper edge of ``kernel.config.radial_range_m``
    and :data:`TAIL_RADIAL_TOLERANCE_PE`.
    """
    from ..shower_basis import ShowerBasis
    return ShowerBasis(cell_m=cell_m, track_uid=None, spectral_fusion=True, transverse='stencil',
                       time_step_ns=TAIL_TIME_STEP_NS, radial_high_m=kernel.config.radial_range_m[1],
                       radial_tail_tolerance_pe=TAIL_RADIAL_TOLERANCE_PE)


@dataclass(frozen=True)
class _Timed:
    """The value of a call with the CPU and wall time it took, s."""
    value: Any
    cpu_seconds: float
    wall_seconds: float


def _timed(function: Callable, **kwargs) -> _Timed:
    """Call ``function(**kwargs)`` and time it.

    Example
    -------
    >>> timed = _timed(lambda *, values: max(values), values=[3, 1, 2])
    >>> timed.value, timed.cpu_seconds >= 0, timed.wall_seconds >= 0
    (3, True, True)
    """
    wall_start = perf_counter()
    cpu_start = process_time()
    value = function(**kwargs)
    return _Timed(value=value, cpu_seconds=process_time() - cpu_start, wall_seconds=perf_counter() - wall_start)


def _checked_time_origins(time_origin_ns: np.ndarray | None, default_ns: np.ndarray, n_oms: int) -> np.ndarray:
    """The time origins of the OMs: ``time_origin_ns`` as floats, or ``default_ns`` if None; shape ``(M,)``, finite."""
    origins = default_ns if time_origin_ns is None else np.asarray(time_origin_ns, float)
    if origins.shape != (n_oms,):
        raise ValueError(f'time_origin_ns must have shape ({n_oms},), got {origins.shape}')
    if not np.isfinite(origins).all():
        raise ValueError('time_origin_ns must be finite')
    return origins


def _spectrum_relative_to_origin(omega_per_ns: np.ndarray, spectrum_abs_pe: np.ndarray,
                                 origins_ns: np.ndarray) -> np.ndarray:
    r""":math:`S_m(\omega_w) = S^{abs}_m(\omega_w)\, e^{-i\omega_w t_{0,m}}` (step 4d).

    Parameters
    ----------
    omega_per_ns : (W,) array
    spectrum_abs_pe : (W, M) complex array
        The spectrum in absolute time.
    origins_ns : (M,) array
        :math:`t_{0,m}`.

    Example
    -------
    A flash at :math:`t = 5` ns has :math:`S^{abs} = e^{i\omega\cdot 5}`
    (:func:`lighthit.readout.inverse_bins`); relative to :math:`t_0 = 5` it
    is 1:

    >>> omega = np.array([0.0, 0.3])
    >>> relative = _spectrum_relative_to_origin(omega, np.exp(5j * omega)[:, None], np.array([5.0]))
    >>> bool(np.allclose(relative, 1.0))
    True
    """
    return spectrum_abs_pe * np.exp(-1j * omega_per_ns[:, None] * origins_ns[None, :])


def _bins_from_spectrum(kernel: TransportKernel, omega_per_ns: np.ndarray, spectrum_pe: np.ndarray,
                        edges_ns: np.ndarray) -> np.ndarray:
    """Time bins of the spectrum on the readout frequencies of the kernel (cubic spline if they differ)."""
    from scipy.interpolate import CubicSpline
    from ..readout import inverse_bins
    readout = kernel.config.readout_omega_per_ns
    if readout is None:
        readout = omega_per_ns
    if np.array_equal(readout, omega_per_ns):
        relative = spectrum_pe
    else:
        relative = CubicSpline(omega_per_ns, spectrum_pe, axis=0)(readout)
    return inverse_bins(readout, relative, edges_ns)


def _tail_metadata(*, original_count: int, source: SpectralLightElements,
                   above_threshold_pieces: SpectralLightElements, n_oms: int, cpu_seconds: float,
                   wall_seconds: float, full: bool, cell_m: float, azimuthal_degree: int,
                   compiler_metadata: dict) -> dict:
    """The metadata of :class:`Ge2TailBatch`."""
    return dict(
        source_elements=original_count, subdivided_elements=len(source),
        max_substep_m=float(np.max(source.length_m)), above_threshold_elements=len(above_threshold_pieces),
        modules=n_oms, cpu_seconds=cpu_seconds, wall_seconds=wall_seconds, full=bool(full),
        cell_m=float(cell_m), azimuthal_degree=int(azimuthal_degree),
        compiler_metadata=compiler_metadata,
        source_beta_range=[float(source.beta.min()), float(source.beta.max())],
        approximation=('cubic axial slices, transverse stencil, azimuthal degree '
                       f'{azimuthal_degree}, time lattice {TAIL_TIME_STEP_NS} ns'),
        source_policy='Cherenkov cone at the true beta of each piece and each wavelength node',
        prompt_computed=False)


def transport_ge2_tail_batch(kernel: TransportKernel, source: SpectralLightElements,
                             store: Ge2KernelStore | str | Path, *, full: bool = False, cell_m: float = TAIL_CELL_M,
                             azimuthal_degree: int = TAIL_AZIMUTHAL_DEGREE,
                             time_origin_ns: np.ndarray | None = None) -> Ge2TailBatch:
    r"""Order :math:`\ge 2` of the slow pieces at all OMs of ``kernel``, one compiled source (step 4).

    Give only the pieces the route assigns to the tail, and nothing of them
    elsewhere. For ``full=True`` give a kernel of the OMs the charge pass
    selected. The steps are those of step 4 of the module: cut, threshold,
    compile and transport with orders 0 and 1 left out, then (``full``) the
    spectrum relative to the time origins
    :math:`t_{0,m} = t_1 + |\vec r_m - \vec r_1|\,n_{g,min}/c` and the bins.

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
        Time origin per OM; None: that of the compiler,
        :func:`_default_time_origin_ns`.

    Returns
    -------
    Ge2TailBatch

    Raises
    ------
    ValueError
        For an empty source, no piece above the threshold, an azimuthal
        degree outside zero to the source degree, or time origins of
        the wrong shape.

    Example
    -------
    Used by :func:`lighthit.muon.universal_primary.transport_universal_primary`
    for the stopping tail; it needs the tables of a data bundle::

        batch = transport_ge2_tail_batch(kernel, tail, pack, cell_m=0.25)
        batch.charge_pe  # one charge per OM
    """
    from ..hybrid_basis import transport_hybrid_basis
    if not len(source):
        raise ValueError('tail source must be nonempty')
    original_count = len(source)

    # 4a. Cut the pieces to half a cell.
    source = subdivide_tail_elements(source, cell_m / 2)
    tail_kernel = _tail_kernel(kernel, store, full=full, azimuthal_degree=azimuthal_degree)
    n_oms = len(tail_kernel.detector.positions_m)
    edges = np.asarray(tail_kernel.config.relative_time_edges_ns)

    # 4b. Keep the pieces above the threshold.
    above_threshold_pieces = _above_threshold(tail_kernel, source)

    # 4c. Compile and transport order >= 2 alone.
    tail_kernel.transport_prompt = _prompt_off(tail_kernel, above_threshold_pieces)
    transport = _timed(
        transport_hybrid_basis, kernel=tail_kernel, source=above_threshold_pieces,
        basis=_tail_basis(tail_kernel, cell_m), frequency_nodes=len(tail_kernel.config.omega_per_ns),
        store=tail_kernel._ge2_store, near_points='exclude')
    response = transport.value

    # 4d. Spectrum and bins relative to the time origins.
    origins = _checked_time_origins(time_origin_ns, response.time_origin_ns, n_oms)
    spectrum = None
    bins = None
    if full:
        spectrum = _spectrum_relative_to_origin(response.omega_per_ns, response.spectrum_ge2_pe, origins)
        bins = _bins_from_spectrum(tail_kernel, response.omega_per_ns, spectrum, edges)
    metadata = _tail_metadata(
        original_count=original_count, source=source, above_threshold_pieces=above_threshold_pieces,
        n_oms=n_oms, cpu_seconds=transport.cpu_seconds, wall_seconds=transport.wall_seconds, full=full,
        cell_m=cell_m, azimuthal_degree=azimuthal_degree, compiler_metadata=response.metadata)
    return Ge2TailBatch(charge_pe=response.charge_components_pe[:, 2].copy(), spectrum_pe=spectrum, bins_pe=bins,
                        omega_per_ns=response.omega_per_ns.copy(), time_origin_ns=origins.copy(), metadata=metadata)
