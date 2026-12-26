r"""The radial window of the order :math:`\ge 2` tables: which source points an OM uses, and a screen of the light left out.

Why
---
The directional tables of order :math:`\ge 2` cover the distances
:math:`r_{min} \le r \le r_{max}` (``KernelConfig.radial_range_m``, 3-300 m
in the data bundle). A source point closer than :math:`r_{min}` to an OM is
left out of the tables' sum and added back by :mod:`lighthit.near_field`; a
point farther than :math:`r_{max}` is left out and its light is not computed.
This module counts the points of each kind per OM and estimates the light
of the far points, so that an OM whose far light is not negligible is
reported (``ShowerBasis.radial_tail_policy``).

Notation
--------
=========================  =====================================  ===========
symbol                     name in the code                       unit
=========================  =====================================  ===========
:math:`p`                  source point, ``points_m[p]``          m
:math:`d`                  OM, ``receivers_m[d]``                 m
:math:`r_{pd}`             distance of point and OM               m
:math:`N_p`                photons of point :math:`p`             photons
:math:`b`                  wavelength node                        1
:math:`w_b`                quadrature weight                      nm
:math:`\eta_b`             OM efficiency at node :math:`b`        1
:math:`\mu_{a,b}`          absorption at node :math:`b`           1/m
:math:`s_b`                weight of node :math:`b` in the        1/nm
                           detected Cherenkov spectrum
:math:`A(r)`               absorption factor of that              1
                           spectrum at distance :math:`r`
:math:`S_d`                ``effective_area_m2[d]``               m\ :sup:`2`
:math:`a_{max}`            largest angular acceptance             1
:math:`F`                  :data:`TAIL_MARGIN`                    1
:math:`T_d`                far-light estimate of OM :math:`d` pe
=========================  =====================================  ===========

Method
------
1. **Detected spectrum** (:func:`detected_spectrum`): the Frank-Tamm yield
   :math:`1/\lambda^2` times the OM efficiency on the quadrature,
   :math:`s_b = w_b \eta_b / \lambda_b^2`.
2. **Absorption factor** (:func:`spectral_attenuation`):

   .. math::
       A(r) = \frac{\sum_b s_b\, e^{-\mu_{a,b} r}}{\sum_b s_b} .

3. **Counts and estimate** (:func:`radial_window_counts`): per OM the points
   with :math:`r_{pd} < r_{min}` (near), :math:`r_{pd} > r_{max}` (far) and
   the others (used), and

   .. math::
       T_d = F\, S_d\, a_{max}\, \eta \sum_{p:\, r_{pd} > r_{max}}
             \frac{N_p\, A(r_{pd})}{4\pi r_{pd}^2},

   the unscattered flux of the far points times the margin :math:`F`. It
   has no scattering kernel: a screening estimate without a proven bound
   on the RTE.
4. **Screen** (:func:`screen_radial_tail`): the OMs with
   :math:`T_d` above ``ShowerBasis.radial_tail_tolerance_pe`` get a warning
   or stop the route.

Documentation: docs/computation.md, section 5 "Radial range".
"""
from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

if TYPE_CHECKING:
    from .axial_source import AxialSource
    from .shower_basis import ShowerBasis
    from .transport import TransportKernel

__all__ = ["ACCEPTANCE_SAMPLES", "ATTENUATION_GRID_M", "ATTENUATION_GRID_NODES", "DetectedSpectrum",
           "PAIRS_PER_BLOCK", "RadialWindowCounts", "TAIL_MARGIN", "detected_spectrum",
           "radial_window_counts", "screen_radial_tail", "spectral_attenuation",
           "two_field_photons"]

#: :math:`F`: the far-light estimate is the unscattered flux of the far
#: points times this margin. The smallest :math:`F` that makes the estimate a
#: bound is the largest ratio of the order :math:`\ge 2` charge of the tables to
#: the estimate with :math:`F = 1`. In the water of Baikal, one cluster of 288
#: OMs and one straight step of 1 mm (the sharpest cone there is) in 200
#: directions at three places give
#:
#: ===========  =====  ======  =======  =======  =======  =======
#: distance, m  20-50  50-100  100-150  150-200  200-250  250-300
#: largest       1.30    3.48     4.60     5.02     5.01     4.69
#: ===========  =====  ======  =======  =======  =======  =======
#:
#: A 10 GeV electron in 26 directions gives at most 2.67. The ratio stops
#: growing at 150 m, so the same margin serves beyond the 300 m of the
#: tables. 10 is twice the largest ratio: the factor 2 is left for other
#: water. ``python scripts/far_light_margin.py [EVENT.npz]`` (the table: its
#: ``DIRECTIONS`` = 200; 26 directions give 4.99).
TAIL_MARGIN = 10

#: Distances, m, of the table on which :math:`\ln A(r)` is interpolated,
#: and its number of nodes (geometric). Outside the table the end values are
#: kept. Against the exact sum the interpolation agrees to 1e-4 relative
#: (``tests/test_wavelength_quadrature.py``).
ATTENUATION_GRID_M = (1e-3, 1e5)
ATTENUATION_GRID_NODES = 1025

#: Cosines, evenly spaced on [-1, 1] with step :math:`h = 1/128`, at which the
#: angular acceptance is sampled for :math:`a_{max}`, its largest value. For
#: an acceptance polynomial of degree :math:`L_A` in the cosine, Markov's
#: inequality :math:`|a'| \le L_A^2 \max|a|` and a maximum within
#: :math:`h/2` of a sample give a sampled maximum of at least
#: :math:`(1 - L_A^2 h/2)\, a_{max}`: 0.86 :math:`a_{max}` for
#: :math:`L_A = 6`, well inside the margin :math:`F`.
ACCEPTANCE_SAMPLES = 257

#: Pairs (point, OM) per block of :func:`radial_window_counts`: a block of
#: distances needs :math:`3 \times 8` bytes per pair, about 24 MB.
PAIRS_PER_BLOCK = 1_000_000


@dataclass(frozen=True)
class DetectedSpectrum:
    r"""Wavelength nodes and their weights in the detected Cherenkov spectrum.

    Attributes
    ----------
    wavelength_nm : (K,) array
        :math:`\lambda_b`, nm.
    weight : (K,) array
        :math:`s_b = w_b \eta_b / \lambda_b^2`, 1/nm.
    """
    wavelength_nm: np.ndarray
    weight: np.ndarray


def detected_spectrum(kernel: TransportKernel) -> DetectedSpectrum:
    r"""Step 1: the nodes of the kernel's wavelength quadrature weighted by the detected Cherenkov yield.

    .. math::
        s_b = \frac{w_b\, \eta_b}{\lambda_b^2},

    the quadrature weight, the OM efficiency and the Frank-Tamm factor
    :math:`1/\lambda^2` of the photon yield per unit wavelength.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel

    Returns
    -------
    DetectedSpectrum

    Example
    -------
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> spectrum = detected_spectrum(example_ge2_kernel())
    >>> spectrum.wavelength_nm.round(1).tolist(), spectrum.weight.shape
    ([404.9, 555.1], (2,))
    """
    wavelengths = np.asarray(kernel.wavelength.wavelength_nm, float)
    weights = (np.asarray(kernel.wavelength.weight_nm, float)
               * np.asarray(kernel.detector.spectral_weight(wavelengths), float) / wavelengths ** 2)
    return DetectedSpectrum(wavelength_nm=wavelengths, weight=weights)


def spectral_attenuation(kernel: TransportKernel) -> Callable[[ArrayLike], np.ndarray]:
    r"""Step 2: the absorption factor :math:`A(r)` of the detected Cherenkov spectrum.

    .. math::
        A(r) = \frac{\sum_b s_b\, e^{-\mu_{a,b} r}}{\sum_b s_b}
             = e^{-\mu_{min} r}\, \frac{\sum_b s_b\, e^{-(\mu_{a,b} - \mu_{min}) r}}{\sum_b s_b},

    tabulated in the second form (no underflow) as :math:`\ln A` on
    :data:`ATTENUATION_GRID_NODES` geometric distances and interpolated
    linearly in :math:`r`.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel

    Returns
    -------
    callable
        :math:`r` (m, any shape) to :math:`A(r)`.

    Notes
    -----
    At large :math:`r` the least absorbing nodes dominate with their share of
    the spectrum. The smallest absorption applied to the whole spectrum, as
    the screen did before, overstated the far light 16 times at 300 m with
    the 32 nodes of the data bundle.

    Example
    -------
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> attenuation = spectral_attenuation(example_ge2_kernel())
    >>> float(attenuation(1e-3)) > 0.999, bool(attenuation(50.0) < attenuation(10.0))
    (True, True)
    """
    spectrum = detected_spectrum(kernel)
    weights = spectrum.weight
    absorption = np.asarray(kernel.medium.sample(spectrum.wavelength_nm)["absorption_per_m"], float)
    lowest = float(absorption.min())
    radius = np.geomspace(ATTENUATION_GRID_M[0], ATTENUATION_GRID_M[1], ATTENUATION_GRID_NODES)
    # ln A(r) = ln( sum_b s_b exp(-(mu_b - mu_min) r) / sum_b s_b ) - mu_min r
    log_factor = (np.log(np.exp(-np.outer(radius, absorption - lowest)) @ weights / weights.sum())
                  - lowest * radius)
    return lambda distance: np.exp(np.interp(distance, radius, log_factor))


@dataclass(frozen=True)
class RadialWindowCounts:
    r"""Per OM, the source points inside, closer than and beyond the radial window, and the far-light estimate.

    Attributes
    ----------
    used : (D,) int array
        Points with :math:`r_{min} \le r_{pd} \le r_{max}`.
    far : (D,) int array
        Points with :math:`r_{pd} > r_{max}`.
    near : (D,) int array
        Points with :math:`r_{pd} < r_{min}`.
    tail_pe : (D,) array
        :math:`T_d`, pe.
    """
    used: np.ndarray
    far: np.ndarray
    near: np.ndarray
    tail_pe: np.ndarray


def radial_window_counts(kernel: TransportKernel, *, points_m: np.ndarray, photons: np.ndarray,
                         receivers_m: np.ndarray, radial_window_m: tuple[float, float],
                         attenuation: float | Callable[[ArrayLike], np.ndarray],
                         efficiency: float) -> RadialWindowCounts:
    r"""Step 3: per OM the used, far and near points and the estimate :math:`T_d` of the far light.

    .. math::
        T_d = F\, S_d\, a_{max}\, \eta \sum_{p:\, r_{pd} > r_{max}}
              \frac{N_p\, A(r_{pd})}{4\pi r_{pd}^2} .

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Its detector gives :math:`S_d` and :math:`a_{max}`; ``receivers_m``
        are its OMs.
    points_m : (P, 3) array
        Source points, m.
    photons : (P,) array
        :math:`N_p`, photons (the weight of the spectrum is in it).
    receivers_m : (D, 3) array
        OM centres, m.
    radial_window_m : (2,) tuple
        :math:`(r_{min}, r_{max})`, m.
    attenuation : float or callable
        One absorption coefficient :math:`\mu_a` (1/m), then
        :math:`A(r) = e^{-\mu_a r}`, or :math:`A` itself
        (:func:`spectral_attenuation`).
    efficiency : float
        :math:`\eta`.

    Returns
    -------
    RadialWindowCounts

    Example
    -------
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> kernel = example_ge2_kernel()
    >>> counts = radial_window_counts(kernel, points_m=np.array([[9.0, 0, 0], [0, 0, 0], [40.0, 0, 0]]),
    ...     photons=np.ones(3), receivers_m=kernel.detector.positions_m, radial_window_m=(2.0, 20.0),
    ...     attenuation=0.0, efficiency=1.0)
    >>> counts.used.tolist(), counts.far.tolist(), counts.near.tolist()
    ([1], [1], [1])
    >>> bool(np.isclose(counts.tail_pe[0], 10 * 0.15 / (4 * np.pi * 30.0 ** 2)))
    True
    """
    low, high = radial_window_m
    if callable(attenuation):
        absorption_factor = attenuation
    else:
        def absorption_factor(distance):
            # A(r) = exp(-mu_a r)
            return np.exp(-attenuation * distance)
    peak_acceptance = float(np.max(np.abs(np.asarray(
        kernel.detector.angular_acceptance(np.linspace(-1, 1, ACCEPTANCE_SAMPLES)), float))))
    area = np.asarray(kernel.detector.effective_area_m2, float)
    used = np.zeros(len(receivers_m), np.int64)
    far = np.zeros(len(receivers_m), np.int64)
    near = np.zeros(len(receivers_m), np.int64)
    tail = np.zeros(len(receivers_m), float)
    block = max(1, min(len(receivers_m), PAIRS_PER_BLOCK // max(len(points_m), 1)))
    for start in range(0, len(receivers_m), block):
        stop = min(start + block, len(receivers_m))
        radius = np.linalg.norm(points_m[None] - receivers_m[start:stop, None], axis=2)
        near[start:stop] = np.count_nonzero(radius < low, axis=1)
        far_mask = radius > high
        far[start:stop] = np.count_nonzero(far_mask, axis=1)
        used[start:stop] = len(points_m) - near[start:stop] - far[start:stop]
        distance = np.where(far_mask, radius, 1.)
        # T_d = F S_d a_max eta sum_far N_p A(r) / (4 pi r^2)
        tail[start:stop] = (TAIL_MARGIN * area[start:stop] * peak_acceptance * efficiency
                            * np.sum(np.where(far_mask,
                                photons[None] * absorption_factor(distance)
                                / (4 * np.pi * distance ** 2), 0.), axis=1))
    return RadialWindowCounts(used=used, far=far, near=near, tail_pe=tail)


def two_field_photons(kernel: TransportKernel, first_source: AxialSource,
                      second_source: AxialSource) -> np.ndarray:
    r"""Photons :math:`N_p` of the points of a frozen-cone basis, both Cherenkov yield fields, over the spectrum.

    .. math::
        N_p = \sqrt{4\pi}\Bigl(\max_c |A^{(0)}_{p,c}(0)| \sum_b \frac{w_b}{\lambda_b^2}
              + \max_c |A^{(2)}_{p,c}(0)| \sum_b \frac{w_b}{\lambda_b^2 n_b^2}\Bigr),

    with the largest modulus over the channels :math:`c` of the point at
    :math:`\omega = 0`: the cubic axial weights are signed, and every channel
    is looked at so that a cancellation in :math:`Y_{00}` hides no point.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
    first_source, second_source : lighthit.axial_source.AxialSource
        The two fields (:math:`c_0`, :math:`c_2`) on the same points; frequency
        0 first.

    Returns
    -------
    (P,) array
        :math:`N_p`, photons.

    Example
    -------
    >>> from dataclasses import replace
    >>> from lighthit.axial_slices import compile_axial_slices
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> from lighthit.sources import CherenkovTrack
    >>> field = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(step_m=0.5).field(0)
    >>> source = compile_axial_slices(field, 2, [0.0], stencil_threshold_m=0.03, azimuthal_degree=0)
    >>> zero = replace(source, channels=np.zeros_like(source.channels))
    >>> photons = two_field_photons(example_ge2_kernel(), source, zero)
    >>> photons.shape == (len(source.z_m),), bool(np.all(photons >= 0))
    (True, True)
    """
    wavelengths = kernel.wavelength.wavelength_nm
    weights = kernel.wavelength.weight_nm
    sample = kernel.medium.sample(wavelengths)
    amplitude0 = np.max(np.abs(first_source.channels[:, :, 0]), axis=1)
    amplitude2 = np.max(np.abs(second_source.channels[:, :, 0]), axis=1)
    return np.sqrt(4 * np.pi) * (
        amplitude0 * np.sum(weights / wavelengths ** 2)
        + amplitude2 * np.sum(weights / (wavelengths ** 2 * sample["phase_index"] ** 2)))


def screen_radial_tail(tail_pe: ArrayLike, basis: ShowerBasis, high_m: float) -> dict:
    """Step 4: warn of (or refuse) OMs whose estimated light beyond ``high_m`` exceeds the tolerance.

    That light is not computed. With ``basis.radial_tail_policy="warn"`` the
    OMs above ``basis.radial_tail_tolerance_pe`` get one ``RuntimeWarning``;
    with ``"raise"`` a ``ValueError``.

    Parameters
    ----------
    tail_pe : (D,) array
        :math:`T_d`, pe.
    basis : lighthit.shower_basis.ShowerBasis
    high_m : float
        :math:`r_{max}`, m.

    Returns
    -------
    dict
        ``metadata["radial_tail"]`` of the routes: ``policy``,
        ``radial_high_m``, ``tolerance_pe``, ``max_estimate_pe``, the OMs
        above the tolerance (``oms_above_tolerance``) and their estimates
        (``estimate_pe``).

    Example
    -------
    >>> from lighthit.shower_basis import ShowerBasis
    >>> screen_radial_tail([0.0, 1e-6], ShowerBasis(), 300.0)["oms_above_tolerance"]
    []
    """
    tail_pe = np.asarray(tail_pe, float)
    over = np.flatnonzero(tail_pe > basis.radial_tail_tolerance_pe)
    entry = {"policy": basis.radial_tail_policy, "radial_high_m": float(high_m),
             "tolerance_pe": float(basis.radial_tail_tolerance_pe),
             "max_estimate_pe": float(tail_pe.max(initial=0.0)),
             "oms_above_tolerance": over.tolist(),
             "estimate_pe": tail_pe[over].tolist()}
    if len(over):
        message = (f"{len(over)} OMs have estimated light beyond {high_m:g} m above "
                   f"{basis.radial_tail_tolerance_pe:g} pe; largest estimate "
                   f"{entry['max_estimate_pe']:g} pe")
        if basis.radial_tail_policy == "raise":
            raise ValueError(message)
        warnings.warn(message + " (not computed; listed in metadata['radial_tail'])",
                      RuntimeWarning, stacklevel=3)
    return entry
