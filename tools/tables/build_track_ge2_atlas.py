#!/usr/bin/env python3
r"""Build the atlas of order >= 2 light from a straight muon track at one OM.

Why
---
The atlas depends on the water and the OM only: it is built from a
serialized model (or the installed optical provider) and the directional RTE
tables, with no event input. Its rows are primitives over the impact radius
for a track with :math:`\beta = 1`. The
light scattered two and more times (order :math:`\ge 2`) that an
optical module counts from a straight piece of a muon is an integral of the
point response of the Cherenkov cone along the piece
(``lighthit.muon.track_ge2_primitive``). The route has thousands of
(piece, OM) pairs per muon. This script integrates the point response once,
on a set of impact radii, into rows of primitives; the response of any piece
is then a difference of two primitives read from the atlas, interpolated in
the radius (``docs/muon-ge2.md``).

Notation
--------
=============================  ==========================  =========
symbol                         code                        unit
=============================  ==========================  =========
:math:`\rho`                   ``rho``, ``impact_m``:      m
                               impact radius
:math:`u`                      axial position of the OM    m
                               minus that of the emitter
:math:`r_{\max}`               ``radius_max_m``: end of    m
                               the radial window of the
                               tables
:math:`\omega`                 ``omega``                   1/ns
:math:`\kappa`                 ``clock_ns_per_m``: the     ns/m
                               source clock, :math:`1/c`
                               for :math:`\beta = 1`
:math:`n_g`                    ``group_index`` of the      1
                               wavelength nodes
:math:`f`                      ``front_ns_per_m``: slope   ns/m
                               of the first-light front
:math:`t_c`                    ``closest_time_ns``: time   ns
                               of the muon at the closest
                               point
:math:`K`                      ``FRANK_TAMM_PREFACTOR_     nm/m
                               NM_PER_M``: the
                               Frank-Tamm coefficient
                               :math:`c_0` per metre of
                               track, :math:`K = 2\pi\alpha\cdot 10^9`
                               nm/m
:math:`S(\omega)`              spectrum of a piece at the  pe
                               OM
:math:`q,\ b_m`                its charge :math:`S(0)`     pe
                               and its time bins
:math:`N_r`                    ``normalization`` of a row  pe
:math:`G(u, \omega)`           ``_point_response``: point  pe/m
                               response of the cone at
                               :math:`\rho` for one look
=============================  ==========================  =========

The source clock for :math:`\beta = 1` advances by the inverse vacuum light
speed per metre.

Method
------
1. **Optics** (:func:`load_optics`). Read the directional cache and a
   matching RTE pack, and check that the pack was built for the water and
   the glass of the model. The radial window of the pack ends at
   :math:`r_{\max}`.
2. **Rows** (:meth:`_AtlasBuild.build_nodes`). At each impact radius,
   integrate cone response on axial panels with
   ``lighthit.muon.track_ge2_primitive.build_track_ge2_orientation_row``:
   the primitive over :math:`u` of the point response with the clock phase
   :math:`e^{-i\omega\kappa u}`, for the ten monomials of the look. The row
   is divided by its normalisation :math:`N_r`
   (``lighthit.muon.track_ge2_atlas.row_normalization``). Store frequency
   and stationary rows in the atlas with their manifest.
3. **Check and refine** (:meth:`_AtlasBuild.validate_interpolation`). Test
   charge and reconstructed time bins at geometric radial midpoints
   :math:`\rho = \sqrt{\rho_j\rho_{j+1}}` against finer direct quadrature
   (:meth:`_AtlasBuild._reference`), for three looks and the five pieces of
   :func:`validation_cuts`. The time axis of the check starts at the first
   light: the light of the emitter at :math:`u` arrives at
   :math:`t_c - \kappa u + n_g\sqrt{\rho^2 + u^2}/c`, whose minimum over
   :math:`u` is :math:`t_c + \rho f` with

   .. math::
       f = \sqrt{\frac{n_g^2}{c^2} - \kappa^2},

   so :math:`t_c = -\rho f` puts the first light at :math:`t = 0`
   (:func:`front_slope_ns_per_m`). :math:`f` is computed with :math:`n_g` of
   the middle wavelength node (:func:`middle_group_index`); light of nodes
   with a smaller :math:`n_g` arrives up to :math:`\rho (f - f_{\min})`
   before :math:`t = 0`, inside the -60 ns margin of the time bins. The
   spectrum of a piece :math:`u_e \le u \le u_s` of the reference is
   :math:`S(\omega) = K\,e^{i\omega t_c}\,[P(u_s) - P(u_e)]`, with
   :math:`P` the primitive of the point response
   (``SegmentPrimitive.segment``, ``coefficient0_per_m`` = :math:`K`), so
   that the charge is in photoelectrons; the atlas gives the same
   :math:`S` from its rows, which hold :math:`P/N_r`. With the scale
   :math:`q_{\rm bright}` = ``--bright-charge-pe`` the errors are

   .. math::
       \epsilon_q = \frac{|q - q_{\rm ref}|}{\max(|q_{\rm ref}|, q_{\rm bright})},
       \qquad
       \epsilon_b = \frac{\sum_m |b_m - b_{{\rm ref},m}|}
                         {\max(\sum_m |b_{{\rm ref},m}|, q_{\rm bright})},

   and an interval passes when both are within ``--tolerance``
   (:func:`cut_errors`). Add nodes where front or charge accuracy fails, and
   repeat. A piece behind the OM is judged by an absolute bound on its time
   bins (:func:`cut_verdict`); its charge still counts for the refinement.
4. **Publish** (:meth:`_AtlasBuild.finish`): the checksums of the full and
   stationary rows, the manifest and ``report.json``.

See the table builders README for reference-machine timings.
"""
import argparse
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter, process_time, thread_time
from typing import Callable, NamedTuple

import numba
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline

import lighthit as lh
from lighthit._atomic import publish, report_line, savez
from lighthit.compact import digest as sha256_of_file
# K = 2 pi alpha 1e9 nm/m (see the Notation table) comes from lighthit.constants,
# so that the builder and the runtime scale charges by the same number
from lighthit.constants import C_VACUUM_M_PER_NS, FRANK_TAMM_PREFACTOR_NM_PER_M
from lighthit.ge2_kernel_store import Ge2KernelStore
from lighthit.readout import FREQUENCIES_PER_NS, READOUT_NODES
from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas, row_normalization, track_ge2_optics_metadata
from lighthit.muon.track_ge2_primitive import (
    ASINH_STEP, MAX_PANEL_M, MONOMIALS, SegmentPrimitive, build_track_ge2_orientation_row,
    cone_point_evaluator, orientation_basis_looks, track_ge2_axial_edges)
from lighthit.phase_functions import phase_from_options, same_phase_function
from lighthit.readout import inverse_bins
from lighthit.receiver import SphereSurface
from lighthit.receiver_vertex import ReceiverVertexConfig

#: Henyey-Greenstein asymmetry given to the medium of an installed optical
#: provider, which does not supply one: the value LightHit takes for Baikal
#: water (``lighthit.medium``), an input of the water model.
#: ``check_cached_medium`` requires it to equal the value the directional tables were solved with.
PROVIDER_G = .9

#: Difference between two copies of one stored value that is only rounding:
#: relative for the optics, and also in m for the Gauss nodes.
ROUNDING_RTOL = 1e-12

#: Highest acceptance degree the atlas represents: its rows hold the
#: ``MONOMIALS`` = 10 monomials :math:`n_x^i n_z^j`, :math:`i + j \le 3`
#: (``lighthit.muon.track_ge2_primitive``), which span the looks of an
#: acceptance of degree 3.
MAX_ACCEPTANCE_DEGREE = 3

#: Fields of the optical contract that ``cone_point_evaluator`` takes by name:
#: acceptance, wavelength nodes and weights, phase index, efficiency and
#: effective area. The speed is given separately.
EVALUATOR_OPTICS = ('alpha', 'wavelength_nm', 'wavelength_weight_nm', 'phase_index', 'efficiency',
                    'effective_area_m2')

#: Default impact radii, m: from just inside the lower end to just inside
#: the upper end of the radial window (3, 300) m of the kernel
#: (``lighthit.transport.KernelConfig.radial_range_m``). The
#: refinement adds a row in every interval whose midpoint fails the check
#: (step 3): the bundle ends with 39 rows.
DEFAULT_NODES_M = (3.01, 5, 8, 12, 18, 25, 35, 50, 70, 100, 150, 220, 299)


@dataclass(frozen=True)
class ValidationSettings:
    r"""How a midpoint is compared with direct quadrature (step 3).

    The values are the ones the delivered atlas was checked with; its errors
    are in the README, "Accuracy of the finished tables".

    Attributes
    ----------
    output_frequencies : int
        Number of frequencies the spectra are interpolated to before the
        time bins are formed: the length of the readout grid of the
        routes, ``lighthit.readout.READOUT_PER_NS`` =
        ``linspace(0, 1.2, 321)``.
    time_edges_ns : (start, stop, step)
        Arguments of ``numpy.arange`` for the time bins, ns from the first
        light: -60 to 740 ns in 5 ns bins, the readout window of
        ``lighthit.event.laser_config``.
    looks : tuple of 3-tuples
        Unit looks of the OM in the frame of the track: along the track,
        :math:`(0.6, 0, 0.8)` and :math:`(-0.5, \sqrt{0.5}, 0.5)`
        (:math:`0.36 + 0.64 = 1`, :math:`0.25 + 0.5 + 0.25 = 1`).
    reference_order : int
        Gauss-Legendre nodes per panel and primitive order of the
        reference, against the ``--order`` of the atlas (default 10).
    reference_refinement : float
        The reference panels are this many times shorter than the panels
        of the atlas, in metres and in the asinh step.
    compile_rho_m : float
        Radius of the point response evaluated once before the timed rows.
    """
    output_frequencies: int = READOUT_NODES
    time_edges_ns: tuple = (-60., 745., 5.)
    looks: tuple = ((0., 0., 1.), (.6, 0., .8), (-.5, np.sqrt(.5), .5))
    reference_order: int = 14
    reference_refinement: float = 2
    compile_rho_m: float = 10.


VALIDATION = ValidationSettings()

#: The five pieces of :func:`validation_cuts`, in their order.
CUT_NAMES = ('whole track', 'through the closest point', 'before the OM', 'narrow before the OM',
             'behind the OM')

#: Index of the piece the muon has left behind the OM. Its light is weak and
#: all scattered backward, so its time bins are judged by an absolute bound
#: (``--backward-absolute-pe``) and reported as ``backward_passed``; its
#: charge is judged like that of the other pieces (see :func:`cut_verdict`).
BACKWARD_CUT = CUT_NAMES.index('behind the OM')


def front_slope_ns_per_m(group_index: float, clock_ns_per_m: float) -> float:
    r"""Slope :math:`f` of the first-light front, :math:`t_{\rm first} = t_c + \rho f` (step 3).

    The emitter at :math:`u` passes at :math:`t_c - \kappa u` and its light
    takes :math:`n_g\sqrt{\rho^2 + u^2}/c`. The arrival time is smallest at
    :math:`u/\sqrt{\rho^2 + u^2} = \kappa c/n_g`:

    .. math::
        f = \sqrt{\frac{n_g^2}{c^2} - \kappa^2}
          \;\overset{\beta = 1}{=}\; \frac{\sqrt{n_g^2 - 1}}{c} .

    Parameters
    ----------
    group_index : float
        :math:`n_g`.
    clock_ns_per_m : float
        :math:`\kappa`, ns/m.

    Returns
    -------
    float
        :math:`f`, ns/m.

    Examples
    --------
    With :math:`n_g = 5/3` and :math:`\kappa = 1/c`:
    :math:`f = \sqrt{25/9 - 1}/c = 4/(3c)`:

    >>> f = front_slope_ns_per_m(5 / 3, 1 / C_VACUUM_M_PER_NS)
    >>> bool(np.isclose(f * C_VACUUM_M_PER_NS, 4 / 3))
    True
    """
    return float(np.sqrt((group_index / C_VACUUM_M_PER_NS)**2 - clock_ns_per_m**2))


def middle_group_index(metadata: dict) -> float:
    r"""The group index :math:`n_g` of the middle wavelength node, which sets the front slope (step 3).

    One node stands for the spectrum; see :func:`front_slope_ns_per_m` and
    the Method for the early light of the other nodes.

    Examples
    --------
    >>> middle_group_index(dict(group_index=[1.3, 1.4, 1.5]))
    1.4
    """
    group_index = metadata['group_index']
    return group_index[len(group_index) // 2]


def validation_cuts(rho: float, reach: float) -> np.ndarray:
    r"""The five pieces :math:`[u_e, u_s]` of the midpoint check, as rows :math:`(u_s, u_e)` (step 3).

    In the order of ``CUT_NAMES``:

    * the whole track inside the radial window, :math:`|u| \le` ``reach``;
    * :math:`|u| \le \rho`, through the closest point;
    * :math:`u \in [0.5\rho, 1.5\rho]`, before the OM;
    * :math:`u \in [0.9\rho, 1.1\rho]`, a narrow piece before the OM;
    * :math:`u \in [-1.5\rho, -0.5\rho]`, behind the OM.

    They are the shapes a route asks for, at the closest point and on both
    sides of it.

    Parameters
    ----------
    rho : float
        :math:`\rho`, m.
    reach : float
        :math:`\sqrt{r_{\max}^2 - \rho^2}`, m.

    Returns
    -------
    (5, 2) array
        Start :math:`u_s` and end :math:`u_e \le u_s` of each piece, m (the
        track coordinate grows as :math:`u` falls).

    Examples
    --------
    >>> validation_cuts(10.0, 40.0).round(9).tolist()
    [[40.0, -40.0], [10.0, -10.0], [15.0, 5.0], [11.0, 9.0], [-5.0, -15.0]]
    """
    return np.array([[reach, -reach], [rho, -rho], [1.5 * rho, .5 * rho], [1.1 * rho, .9 * rho],
                     [-.5 * rho, -1.5 * rho]])


@dataclass(frozen=True)
class CutErrors:
    r"""Errors of the atlas on one piece and one look (step 3).

    Attributes
    ----------
    charge_error_pe : float
        :math:`|q - q_{\rm ref}|`.
    bins_l1_error_pe : float
        :math:`\sum_m |b_m - b_{{\rm ref},m}|`.
    charge_scaled_error : float
        :math:`\epsilon_q`.
    bins_scaled_l1 : float
        :math:`\epsilon_b`.
    reference_bins_sum_pe : float
        :math:`\sum_m |b_{{\rm ref},m}|`.
    """
    charge_error_pe: float
    bins_l1_error_pe: float
    charge_scaled_error: float
    bins_scaled_l1: float
    reference_bins_sum_pe: float


def cut_errors(*, atlas_spectrum: np.ndarray, reference_spectrum: np.ndarray, atlas_bins: np.ndarray,
               reference_bins: np.ndarray, bright_charge_pe: float) -> CutErrors:
    r"""Charge and time-bin errors of one piece (step 3).

    .. math::
        \epsilon_q = \frac{|q - q_{\rm ref}|}{\max(|q_{\rm ref}|, q_{\rm bright})},
        \qquad
        \epsilon_b = \frac{\sum_m |b_m - b_{{\rm ref},m}|}
                          {\max(\sum_m |b_{{\rm ref},m}|, q_{\rm bright})},

    with the charge :math:`q = S(\omega = 0)`, the first element of a
    spectrum. Below :math:`q_{\rm bright}` the error is relative to
    :math:`q_{\rm bright}`: a piece that gives no light is not judged by a
    ratio of two small numbers.

    Examples
    --------
    A charge 2 % high and bins that agree:

    >>> errors = cut_errors(atlas_spectrum=np.array([1.02 + 0j]), reference_spectrum=np.array([1.0 + 0j]),
    ...                     atlas_bins=np.array([0.5, 0.5]), reference_bins=np.array([0.5, 0.5]),
    ...                     bright_charge_pe=1e-5)
    >>> round(float(errors.charge_scaled_error), 12), float(errors.bins_scaled_l1)
    (0.02, 0.0)
    """
    charge_error_pe = float(abs(atlas_spectrum[0] - reference_spectrum[0]))
    bins_l1_error_pe = float(abs(atlas_bins - reference_bins).sum())
    reference_bins_sum_pe = abs(reference_bins).sum()
    return CutErrors(
        charge_error_pe=charge_error_pe, bins_l1_error_pe=bins_l1_error_pe,
        charge_scaled_error=charge_error_pe / max(abs(reference_spectrum[0]), bright_charge_pe),
        bins_scaled_l1=bins_l1_error_pe / max(reference_bins_sum_pe, bright_charge_pe),
        reference_bins_sum_pe=reference_bins_sum_pe)


@dataclass(frozen=True)
class CutVerdict:
    r"""Verdicts on one piece and one look (step 3).

    Attributes
    ----------
    passed : bool
        :math:`\max(\epsilon_q, \epsilon_b) \le` tolerance.
    charge_passed : bool
        :math:`\epsilon_q \le` tolerance.
    front_passed : bool
        ``passed`` for a piece that is not behind the OM; true for the piece
        behind the OM. ("front" here is "in front of the OM", not the
        first-light front :math:`f`; the name is the manifest key that
        ``lighthit.muon.track_ge2_atlas`` reads.)
    backward_passed : bool
        For the piece behind the OM, the time-bin error is within
        :math:`\max(`\ ``backward_absolute_pe``,
        tolerance :math:`\cdot \max(\sum_m|b_{{\rm ref},m}|, q_{\rm bright}))`;
        true for the other pieces.
    """
    passed: bool
    charge_passed: bool
    front_passed: bool
    backward_passed: bool


def cut_verdict(errors: CutErrors, *, is_backward: bool, tolerance: float, bright_charge_pe: float,
                backward_absolute_pe: float) -> CutVerdict:
    r"""Verdicts of :class:`CutVerdict` from the errors of one piece (step 3).

    The piece behind the OM (``is_backward``) holds weak light, all
    scattered backward: its time bins are judged by the absolute bound
    ``backward_absolute_pe`` or ``tolerance`` times the reference bins,
    whichever is larger. The other pieces are judged by ``tolerance``. The
    charge of every piece, the one behind the OM included, sets
    ``charge_passed``, and :attr:`IntervalCheck.refine` reads it; the absolute
    bound applies to the time bins only.

    Examples
    --------
    A charge 2 % off fails a tolerance of 1 % on a piece in front of the OM:

    >>> errors = CutErrors(charge_error_pe=0.02, bins_l1_error_pe=0.0, charge_scaled_error=0.02,
    ...                    bins_scaled_l1=0.0, reference_bins_sum_pe=1.0)
    >>> cut_verdict(errors, is_backward=False, tolerance=0.01, bright_charge_pe=1e-5,
    ...             backward_absolute_pe=1e-6)
    CutVerdict(passed=False, charge_passed=False, front_passed=False, backward_passed=True)

    Behind the OM the time bins are judged by the absolute bound: a bin
    error 5e-3 pe of 1 pe is within :math:`0.01 \cdot 1` pe (the charge error
    0.5 still fails ``charge_passed``):

    >>> errors = CutErrors(charge_error_pe=0.5, bins_l1_error_pe=5e-3, charge_scaled_error=0.5,
    ...                    bins_scaled_l1=5e-3, reference_bins_sum_pe=1.0)
    >>> cut_verdict(errors, is_backward=True, tolerance=0.01, bright_charge_pe=1e-5,
    ...             backward_absolute_pe=1e-6)
    CutVerdict(passed=False, charge_passed=False, front_passed=True, backward_passed=True)
    """
    passed = bool(max(errors.charge_scaled_error, errors.bins_scaled_l1) <= tolerance)
    if is_backward:
        backward_bound_pe = max(backward_absolute_pe,
                                tolerance * max(errors.reference_bins_sum_pe, bright_charge_pe))
        backward_passed = bool(errors.bins_l1_error_pe <= backward_bound_pe)
    else:
        backward_passed = True
    return CutVerdict(passed=passed, charge_passed=bool(errors.charge_scaled_error <= tolerance),
                      front_passed=passed or is_backward, backward_passed=backward_passed)


@dataclass(frozen=True)
class CutDetail:
    r"""The record of one look and one piece in the manifest (step 3).

    Attributes
    ----------
    orientation, cut : int
        Index of the look and of the piece (``CUT_NAMES``).
    charge_pe : float
        Reference charge :math:`q_{\rm ref}`.
    charge_error_pe, bins_l1_error_pe, charge_scaled_error, bins_scaled_l1 : float
        Fields of :class:`CutErrors`.
    bins_l1_over_whole_track : float
        :math:`\sum_m |b_m - b_{{\rm ref},m}|` over
        :math:`\max(\sum_m |b_{\rm whole}|, q_{\rm bright})`, the bin error of
        the piece against the bins of the whole track of the same look.
    passed : bool
        :attr:`CutVerdict.passed`.
    """
    orientation: int
    cut: int
    charge_pe: float
    charge_error_pe: float
    bins_l1_error_pe: float
    charge_scaled_error: float
    bins_scaled_l1: float
    bins_l1_over_whole_track: float
    passed: bool


@dataclass(frozen=True)
class IntervalCheck:
    r"""The check of one interval at its geometric midpoint (step 3).

    Attributes
    ----------
    impact_m : float
        :math:`\rho = \sqrt{\rho_j\rho_{j+1}}`.
    passed, front_passed, charge_passed, backward_passed : bool
        :class:`CutVerdict` over all looks and pieces.
    max_charge_scaled, max_bins_scaled : float
        Largest :math:`\epsilon_q` and :math:`\epsilon_b`.
    details : list of CutDetail
        Every look and piece.
    low_m, high_m : float
        The nodes :math:`\rho_j`, :math:`\rho_{j+1}` of the interval.
    """
    impact_m: float
    passed: bool
    front_passed: bool
    charge_passed: bool
    backward_passed: bool
    max_charge_scaled: float
    max_bins_scaled: float
    details: list[CutDetail]
    low_m: float
    high_m: float

    @property
    def refine(self) -> bool:
        """The interval gets a new row: its front or its charge failed."""
        return not self.front_passed or not self.charge_passed


def bins_over_whole_track(*, bins_l1_error_pe: float, whole_bins: np.ndarray, bright_charge_pe: float) -> float:
    r"""Bin error of a piece against the bins of the whole track of the same look (step 3).

    .. math::
        \frac{\sum_m |b_m - b_{{\rm ref},m}|}{\max(\sum_m |b_{\rm whole}|, q_{\rm bright})}

    Examples
    --------
    An error of 0.1 pe against whole-track bins of 2 and 3 pe:

    >>> ratio = bins_over_whole_track(bins_l1_error_pe=0.1, whole_bins=np.array([2.0, -3.0]),
    ...                               bright_charge_pe=1e-5)
    >>> round(float(ratio), 12)
    0.02
    """
    return bins_l1_error_pe / max(abs(whole_bins).sum(), bright_charge_pe)


def interval_check(details: list[CutDetail], verdicts: list[CutVerdict], *, impact_m: float, low_m: float,
                   high_m: float) -> IntervalCheck:
    """The verdicts of one interval: each flag holds when it holds on every look and piece (step 3).

    Examples
    --------
    >>> good = CutVerdict(passed=True, charge_passed=True, front_passed=True, backward_passed=True)
    >>> bad = CutVerdict(passed=False, charge_passed=True, front_passed=False, backward_passed=True)
    >>> detail = CutDetail(orientation=0, cut=0, charge_pe=1.0, charge_error_pe=0.0, bins_l1_error_pe=0.0,
    ...                    charge_scaled_error=0.0, bins_scaled_l1=0.0, bins_l1_over_whole_track=0.0, passed=True)
    >>> check = interval_check([detail], [good, bad], impact_m=6.0, low_m=5.0, high_m=8.0)
    >>> check.passed, check.charge_passed, check.refine
    (False, True, True)
    """
    return IntervalCheck(
        impact_m=impact_m, passed=all(v.passed for v in verdicts),
        front_passed=all(v.front_passed for v in verdicts), charge_passed=all(v.charge_passed for v in verdicts),
        backward_passed=all(v.backward_passed for v in verdicts),
        max_charge_scaled=max(detail.charge_scaled_error for detail in details),
        max_bins_scaled=max(detail.bins_scaled_l1 for detail in details), details=details,
        low_m=low_m, high_m=high_m)


@dataclass(frozen=True)
class ReferenceSpectra:
    r"""Spectra of the five pieces at one radius by the finer direct quadrature (step 3).

    Attributes
    ----------
    spectra : (looks, cuts, W) complex array
        :math:`S(\omega)` of each look and piece.
    looks : (3, 3) array
        The looks.
    cuts : (5, 2) array
        :func:`validation_cuts`.
    rho : float
        Impact radius, m.
    cpu_seconds : float
        Cost of the quadrature, s.
    """
    spectra: np.ndarray
    looks: np.ndarray
    cuts: np.ndarray
    rho: float
    cpu_seconds: float

    @classmethod
    def load(cls, path: Path) -> "ReferenceSpectra":
        """Read a reference saved by :meth:`save`."""
        with np.load(path, allow_pickle=False) as saved:
            return cls(spectra=saved['spectra'].copy(), looks=saved['looks'].copy(), cuts=saved['cuts'].copy(),
                       rho=float(saved['rho']), cpu_seconds=float(saved['cpu_seconds']))

    def save(self, path: Path) -> None:
        """Write the reference, atomically."""
        savez(path, spectra=self.spectra, looks=self.looks, cuts=self.cuts, rho=np.array(self.rho),
              cpu_seconds=np.array(self.cpu_seconds))


# ---------------------------------------------------------------------------
# Step 1: optics
# ---------------------------------------------------------------------------

class PreparedOptics(NamedTuple):
    r"""Model kernel, matching directional coefficients, and their optical contract.

    A named tuple: callers also unpack it as ``kernel, bundle, metadata``.

    Attributes
    ----------
    kernel : lighthit.TransportKernel
        Single-receiver kernel on the grid and numerics of the bank.
    bundle : dict
        The entry of the pack on the requested frequency axis (``omega``,
        ``log_r``, ``degree``, ``acceptance_degree``, the coefficients).
    metadata : dict
        ``lighthit.muon.track_ge2_atlas.track_ge2_optics_metadata`` of the
        kernel, with the cache keys, degrees and radial window of the bank.
        It stays a dict because the other table builders read it by key.
        Keys read here: ``group_index`` (:math:`n_g` of each wavelength node),
        ``clock_ns_per_m`` (:math:`\kappa`), ``radius_window_m``
        (:math:`[r_{\min}, r_{\max}]`), ``optics_fingerprint``, and the
        evaluator keys of :func:`evaluator_arguments`.
    """

    kernel: "lh.TransportKernel"
    bundle: dict
    metadata: dict


def provider_acceptance(parameters: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
    r"""Angular acceptance of the installed provider, :math:`a(x) = \max(\sum_k p_k (-x)^k, 0)`.

    :math:`x` is the cosine that LightHit passes to an acceptance and
    :math:`p_k` are the angular parameters of the provider. The provider's
    polynomial variable is the cosine of the opposite sign to the one
    LightHit uses, so the polynomial is evaluated at :math:`-x`. Negative
    values are set to zero.

    Examples
    --------
    >>> provider_acceptance(np.array([0.5, 0.5]))(np.array([-1.0, 0.0, 1.0])).tolist()
    [1.0, 0.5, 0.0]
    """
    def angular(x: np.ndarray) -> np.ndarray:
        return np.maximum(sum(parameters[k] * (-np.asarray(x))**k for k in range(len(parameters))), 0.)
    return angular


def provider_kernel(config: "lh.KernelConfig") -> "lh.TransportKernel":
    """A one-OM kernel from the installed optical provider (package ``bgvd_model``).

    Used when no serialized model is given. Water tables, the OM radius,
    efficiency and angular parameters are read from the provider at run
    time; none of them is written here.
    """
    from bgvd_model.BaikalWater import BaikalWater
    from bgvd_model import OpticalModule
    water = BaikalWater()
    medium = lh.SpectralMedium(
        wavelength_nm=np.asarray(water.wavelength), absorption_per_m=np.asarray(water.absorption_inv_length),
        scattering_per_m=np.asarray(water.scattering_inv_length),
        phase_index=np.asarray(water.phase_refraction_index),
        group_index=np.asarray(water.group_refraction_index), g=PROVIDER_G,
        provenance='installed optical provider only')

    def efficiency(wavelength_nm: np.ndarray) -> np.ndarray:
        return OpticalModule.efficiency(wavelength_nm) * OpticalModule.transmission_gel_glass(wavelength_nm)

    detector = lh.DetectorArray(
        positions_m=np.zeros((1, 3)), orientations=np.array([[0., 0., 1.]]),
        effective_area_m2=np.pi * OpticalModule.radius**2,
        angular_acceptance=provider_acceptance(np.asarray(OpticalModule.angular_parameters, float)),
        spectral_efficiency=efficiency)
    return lh.TransportKernel(medium, detector, config)


def directional_metadata(cache: Path, name: str) -> dict:
    """The metadata recorded in ``directional-<name>.npz`` of the cache."""
    with np.load(cache / f'directional-{name}.npz', allow_pickle=False) as table:
        return json.loads(str(table['metadata']))


def kernel_on_bank_contract(kernel: "lh.TransportKernel", *, bundle: dict, cache: Path, cache_names: tuple,
                            model_given: bool) -> "lh.TransportKernel":
    """The kernel rebuilt on the glass, the numerics and the radial grid recorded by the bank.

    The first directional table of the bank records the receiver contract
    (glass radius, vertex numerics), the solver settings and the radii. A
    model whose glass differs from the bank is refused, and so is a bundle
    that the rebuilt kernel cannot evaluate.
    """
    with np.load(cache / f'directional-{cache_names[0]}.npz', allow_pickle=False) as table:
        bank_metadata = json.loads(str(table['metadata']))
        radii_m = table['radii_m'].copy()
    boundary = bank_metadata['receiver_contract']
    settings = bank_metadata['settings']
    if model_given:
        surface = kernel.detector.receiver_surface
        same_glass = isinstance(surface, SphereSurface) and np.allclose(
            surface.radii(len(kernel.detector)), boundary['radius_m'], rtol=ROUNDING_RTOL, atol=0)
        if not same_glass:
            raise ValueError(f"glass radius of the model differs from the {boundary['radius_m']} m "
                             "recorded by the bank")
    detector = replace(kernel.detector.subset(np.array([0])), receiver_surface=SphereSurface(boundary['radius_m']))
    config = replace(
        kernel.config, cache_directory=cache, wavelength_nodes=len(cache_names),
        receiver_vertex=ReceiverVertexConfig.from_record(boundary['numerics']),
        scattering_degree=settings['scattering_degree'], source_degree=settings['spatial_degree'],
        k_max_per_m=settings['k_max_per_m'], k_panel_per_m=settings['k_panel_per_m'],
        k_order=settings['k_order'], acceptance_degree=bundle['acceptance_degree'],
        radial_range_m=(float(radii_m[0]), float(radii_m[-1])), radial_nodes=len(radii_m))
    rebuilt = lh.TransportKernel(kernel.medium, detector, config)
    if not rebuilt.bundle_matches(bundle):
        raise ValueError('the kernel rebuilt on the bank contract cannot evaluate the bundle of the pack')
    return rebuilt


def check_cached_medium(cache: Path, cache_names: tuple, metadata: dict) -> None:
    """Check that the directional tables were solved for the water of the kernel.

    The wavelengths must be equal; absorption, scattering and group index
    must agree to a relative 1e-12 and the phase functions as in
    :func:`lighthit.phase_functions.same_phase_function`.
    """
    recorded = [directional_metadata(cache, name)['medium'] for name in cache_names]
    wavelengths = np.array([medium['wavelength_nm'] for medium in recorded])
    if not np.array_equal(wavelengths, np.asarray(metadata['wavelength_nm'])):
        raise ValueError(f"wavelengths of the directional tables {wavelengths.tolist()} differ from "
                         f"those of the model {list(metadata['wavelength_nm'])}")
    for field in ('absorption_per_m', 'scattering_per_m', 'group_index'):
        if not np.allclose([medium[field] for medium in recorded], metadata[field], rtol=ROUNDING_RTOL, atol=0):
            raise ValueError('cached optical coefficients mismatch: ' + field)
    phase = phase_from_options(metadata)
    for medium in recorded:
        if not same_phase_function(phase_from_options(medium), phase):
            raise ValueError(f"the phase function of the directional tables {phase_from_options(medium)} "
                             f"differs from the model {phase}")


def atlas_limitations(*, wavelength_nodes: int, radius_max_m: float) -> dict:
    """The descriptive manifest fields: what the atlas normalises, assumes and leaves out.

    Examples
    --------
    >>> atlas_limitations(wavelength_nodes=4, radius_max_m=299.0)['physical_limitations'][2]
    'the radial cutoff at 299 m is not a bound on the light left out'
    """
    return dict(
        normalization=('positive orientation-average charge of the local infinite track; '
                       'the absolute channel norm where that is not positive'),
        physical_limitations=[
            f'{wavelength_nodes} Gauss-Legendre wavelength nodes of the RTE cache (the kernel quadrature)',
            'the finite angular and frequency truncation of the RTE cache',
            f'the radial cutoff at {radius_max_m:.0f} m is not a bound on the light left out',
            'fixed beta = 1 and clock 1/c; sources with beta well below 1 need the direct calculation'],
        source_dependency='none: water and OM response only',
        interpolation_phase='cumulative endpoint of each row at its causal front, with the scaled coordinate u/rho',
        runtime_source_guard='beta = 1 reference; a clock that differs slightly from 1/c needs an explicit bound '
                             'or the direct calculation')


def load_optics(
    pack: Path, cache: Path, model_path: Path | None = None, *, frequency_nodes: int = len(FREQUENCIES_PER_NS),
) -> PreparedOptics:
    """Pair the model's optics with a directional bank on its recorded grid.

    Parameters
    ----------
    pack, cache : pathlib.Path
        Packed GE2 tensors and the directional files that define their bands.
    model_path : pathlib.Path, optional
        Serialized optical model. If omitted, use the installed optical provider.
    frequency_nodes : int
        Take the bundle of the pack with this many frequencies, on its own
        frequency axis. The stationary pack has one node; the time-dependent
        pack has the axis ``lighthit.readout.FREQUENCIES_PER_NS``.

    Returns
    -------
    PreparedOptics
        Single-receiver kernel, the pack entry it can evaluate, and a contract
        containing the verified optical coefficients and radial window.
    """
    store = Ge2KernelStore.load(pack)
    # The key of a bundle is (names of the directional tables, source degree, frequency indices).
    matching = [(key, bundle) for key, bundle in store.bundles.items()
                if len(bundle['omega']) == frequency_nodes]
    if not matching:
        raise ValueError(f'pack has no bundle with {frequency_nodes} frequency nodes')
    key, bundle = matching[0]
    cache_names = key[0]
    config = lh.KernelConfig(omega_per_ns=np.asarray(bundle['omega'], float), cache_policy='require')
    kernel = lh.load_model(model_path).kernel(config) if model_path is not None else provider_kernel(config)
    if bundle.get('receiver_contract'):
        kernel = kernel_on_bank_contract(kernel, bundle=bundle, cache=cache, cache_names=cache_names,
                                         model_given=model_path is not None)
    metadata = track_ge2_optics_metadata(kernel)
    check_cached_medium(cache, cache_names, metadata)
    if kernel.acceptance()['degree'] > MAX_ACCEPTANCE_DEGREE:
        raise ValueError(f'the ten-component atlas requires acceptance degree <= {MAX_ACCEPTANCE_DEGREE}')
    radius_window_m = np.exp(bundle['log_r'][[0, -1]]).tolist()
    metadata.update(
        cache_keys=list(cache_names), source_degree=int(bundle['degree']),
        acceptance_degree=int(bundle['acceptance_degree']), radius_window_m=radius_window_m,
        **atlas_limitations(wavelength_nodes=len(cache_names), radius_max_m=radius_window_m[1]))
    return PreparedOptics(kernel=kernel, bundle=bundle, metadata=metadata)


@dataclass(frozen=True)
class AtlasBuildSettings:
    r"""The settings of the method that decide which rows exist and how they are judged.

    Their defaults are the command-line defaults; the panels and the Gauss
    order are measured in ``docs/muon-ge2.md``.

    Attributes
    ----------
    output : pathlib.Path
        Directory of the atlas.
    nodes : tuple of float
        Impact radii of the first pass, m.
    order : int
        Gauss-Legendre nodes per panel of a row.
    tolerance : float
        Largest scaled error :math:`\epsilon_q`, :math:`\epsilon_b` of an
        interval at its midpoint (default 0.01).
    bright_charge_pe : float
        :math:`q_{\rm bright}`: charge below which errors are relative to
        this value, pe (default 1e-5).
    backward_absolute_pe : float
        Absolute bound of the time-bin error of the piece behind the OM, pe
        (default 1e-6).
    passes : int
        Most rounds of check and refinement (default 3).
    max_nodes : int
        Most impact radii after refinement (default 65).
    workers : int
        Rows built at the same time.
    build_only : bool
        Build the rows without the midpoint check.
    """
    output: Path
    nodes: tuple
    order: int
    tolerance: float
    bright_charge_pe: float
    backward_absolute_pe: float
    passes: int
    max_nodes: int
    workers: int
    build_only: bool

    @classmethod
    def from_arguments(cls, args: argparse.Namespace) -> "AtlasBuildSettings":
        """The settings of a parsed command line."""
        return cls(output=args.output, nodes=tuple(args.nodes), order=args.order, tolerance=args.tolerance,
                   bright_charge_pe=args.bright_charge_pe, backward_absolute_pe=args.backward_absolute_pe,
                   passes=args.passes, max_nodes=args.max_nodes, workers=args.workers,
                   build_only=args.build_only)


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """Build, check, and publish an order >=2 finite-track atlas."""
    parser = _argument_parser()
    args = parser.parse_args(argv)
    _check_workers(parser, args)
    settings = AtlasBuildSettings.from_arguments(args)

    # 1. Read the directional bank and fix the radial and frequency domains.
    optics = load_optics(args.pack, args.cache, args.model)
    atlas = _open_atlas(settings, optics.bundle, optics.metadata)

    # 2. Integrate the angular response into a primitive at each impact radius.
    atlas.build_nodes()

    # 3. Compare geometric midpoints with direct quadrature and refine.
    atlas.validate_interpolation()

    # 4. Publish the full and stationary rows.
    atlas.finish()
    atlas.report()


def _argument_parser() -> argparse.ArgumentParser:
    """The command line of the builder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pack', type=Path, required=True, help='directory of the order >= 2 RTE pack')
    parser.add_argument('--cache', type=Path, required=True, help='directory of the directional tables of the pack')
    parser.add_argument('--output', type=Path, required=True, help='directory of the atlas')
    parser.add_argument('--model', type=Path, help='serialized model; its glass must match the bank')
    parser.add_argument('--workers', type=int, default=1,
                        help='independent rows; the parent alone writes the manifest')
    parser.add_argument('--nodes', type=float, nargs='+', default=list(DEFAULT_NODES_M),
                        help='impact radii of the first pass, m')
    parser.add_argument('--passes', type=int, default=3, help='most rounds of check and refinement')
    parser.add_argument('--max-nodes', type=int, default=65, help='most impact radii after refinement')
    parser.add_argument('--order', type=int, default=10, help='Gauss-Legendre order of a panel of a row')
    parser.add_argument('--tolerance', type=float, default=.01,
                        help='largest scaled error of charge and time bins at a midpoint')
    parser.add_argument('--bright-charge-pe', type=float, default=1e-5,
                        help='charge below which errors are relative to this value, pe')
    parser.add_argument('--build-only', action='store_true', help='build the rows without the midpoint check')
    parser.add_argument('--backward-absolute-pe', type=float, default=1e-6,
                        help='absolute bound of the time-bin error of the piece behind the OM, pe')
    return parser


def _check_workers(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse a worker count below one and more than one Numba thread.

    Rows are built in Python threads. Each call into a compiled kernel
    must then stay on its own thread: the CPU time of a row is measured
    with ``thread_time``, and the sums inside a row keep one order.
    """
    if args.workers < 1:
        parser.error('positive worker count required')
    if numba.get_num_threads() != 1:
        parser.error('requires NUMBA_NUM_THREADS=1')


def evaluator_arguments(metadata: dict) -> dict:
    r"""``EVALUATOR_OPTICS`` and :math:`\beta` of the contract, the arguments of ``cone_point_evaluator``.

    Examples
    --------
    >>> sorted(evaluator_arguments(dict.fromkeys(['alpha', 'wavelength_nm', 'wavelength_weight_nm',
    ...     'phase_index', 'efficiency', 'effective_area_m2', 'beta', 'clock_ns_per_m'])))
    ['alpha', 'beta', 'effective_area_m2', 'efficiency', 'phase_index', 'wavelength_nm', 'wavelength_weight_nm']
    """
    return {key: metadata[key] for key in (*EVALUATOR_OPTICS, 'beta')}


def _open_atlas(settings: AtlasBuildSettings, bundle: dict, metadata: dict) -> "_AtlasBuild":
    """Open the manifest of the output directory, or start one.

    An existing manifest must have the optics fingerprint of this build;
    its rows are kept and its status returns to ``building``.
    """
    omega = bundle['omega']
    clock_ns_per_m = metadata['clock_ns_per_m']
    front_ns_per_m = front_slope_ns_per_m(middle_group_index(metadata), clock_ns_per_m)
    settings.output.mkdir(parents=True, exist_ok=True)
    (settings.output / 'rows').mkdir(exist_ok=True)
    (settings.output / 'references').mkdir(exist_ok=True)
    manifest_path = settings.output / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['metadata']['optics_fingerprint'] != metadata['optics_fingerprint']:
            raise ValueError('the optics of the existing manifest differ from the optics of this build')
        rows = {float(item['impact_m']): item for item in manifest['rows']}
        manifest['status'] = 'building'
        manifest['metadata'] = metadata
    else:
        rows = {}
        manifest = dict(schema='lighthit/track-ge2-disk-atlas/1', status='building', metadata=metadata,
                        omega_per_ns=omega.tolist(), front_ns_per_m=front_ns_per_m, rows=[], validation=[])
    return _AtlasBuild(
        settings=settings, bundle=bundle, metadata=metadata, omega=omega, clock_ns_per_m=clock_ns_per_m,
        radius_max_m=metadata['radius_window_m'][1], front_ns_per_m=front_ns_per_m,
        output_omega=np.linspace(0, omega[-1], VALIDATION.output_frequencies),
        time_edges_ns=np.arange(*VALIDATION.time_edges_ns), looks=np.array(VALIDATION.looks),
        evaluator_optics=evaluator_arguments(metadata), manifest_path=manifest_path, manifest=manifest, rows=rows,
        began=perf_counter(), cpu_began=process_time())


@dataclass(frozen=True)
class BuiltRow:
    """One impact radius of the atlas, before it is written.

    Attributes
    ----------
    row : SegmentPrimitive
        Primitive of the ten monomials, divided by ``normalization``.
    normalization : float
        :math:`N_r` of ``lighthit.muon.track_ge2_atlas.row_normalization``.
    cpu_seconds, wall_seconds : float
        Cost of the integration, s.
    """
    row: SegmentPrimitive
    normalization: float
    cpu_seconds: float
    wall_seconds: float


@dataclass
class _AtlasBuild:
    r"""The state of a build.

    Attributes
    ----------
    settings : AtlasBuildSettings
        Method settings and the output directory.
    bundle : dict
        Entry of the pack on the full frequency axis.
    metadata : dict
        Optical contract of :func:`load_optics`.
    omega : (W,) array
        Frequencies of the pack, 1/ns.
    clock_ns_per_m : float
        :math:`\kappa`, ns/m.
    radius_max_m : float
        :math:`r_{\max}`, m.
    front_ns_per_m : float
        :math:`f`, ns/m.
    output_omega : array
        Frequencies the spectra of the check are interpolated to, 1/ns.
    time_edges_ns : array
        Time bins of the check, ns from the first light.
    looks : (3, 3) array
        Looks of the check.
    evaluator_optics : dict
        Arguments of ``cone_point_evaluator`` taken from the contract
        (acceptance, wavelength rule, phase index, efficiency, area, beta).
    manifest_path : Path
        ``manifest.json``.
    manifest : dict
        Its content.
    rows : dict
        Manifest records of the rows present, by impact radius in m.
    began, cpu_began : float
        ``perf_counter`` and ``process_time`` at the start of the build.
    """
    settings: AtlasBuildSettings
    bundle: dict
    metadata: dict
    omega: np.ndarray
    clock_ns_per_m: float
    radius_max_m: float
    front_ns_per_m: float
    output_omega: np.ndarray
    time_edges_ns: np.ndarray
    looks: np.ndarray
    evaluator_optics: dict
    manifest_path: Path
    manifest: dict
    rows: dict
    began: float
    cpu_began: float

    def _point_response(self, rho: float, look: np.ndarray) -> Callable[[np.ndarray], np.ndarray]:
        r"""The point response :math:`G(u, \omega)` of the cone at ``rho`` for the given looks."""
        return cone_point_evaluator(self.bundle, impact_m=float(rho), look=look,
                                    backend='fused-looks', **self.evaluator_optics)

    def _to_bins(self, spectrum: np.ndarray) -> np.ndarray:
        """Charge in the time bins of the check from a spectrum on the frequencies of the pack.

        The spectrum is interpolated by a cubic spline to the finer
        frequencies ``output_omega`` and transformed to the bins
        (``lighthit.readout.inverse_bins``).
        """
        interpolated = CubicSpline(self.omega, spectrum)(self.output_omega)[:, None]
        return inverse_bins(self.output_omega, interpolated, self.time_edges_ns)[0]

    # -- step 2: rows -------------------------------------------------------

    def build_nodes(self) -> None:
        """Build the rows of the requested radii that are not present (step 2)."""
        # Compile before the rows are timed.
        self._point_response(VALIDATION.compile_rho_m, self.looks[:1])(np.array([0., 1.]))
        pending = [float(rho) for rho in sorted(set(self.settings.nodes)) if float(rho) not in self.rows]
        if self.settings.workers == 1:
            for rho in pending:
                self._build(rho)
        elif pending:
            with ThreadPoolExecutor(max_workers=min(self.settings.workers, len(pending))) as pool:
                futures = {pool.submit(self._compute, rho): rho for rho in pending}
                for future in as_completed(futures):
                    self._save_row(futures[future], future.result())

    def _save_manifest(self) -> None:
        """Write the manifest with the rows in increasing radius, in one rename."""
        self.manifest['rows'] = [self.rows[rho] for rho in sorted(self.rows)]
        text = json.dumps(self.manifest, indent=2)
        publish(self.manifest_path, write=lambda temporary: temporary.write_text(text), suffix='.json')

    def _compute(self, rho: float) -> BuiltRow:
        r"""Integrate the row at ``rho`` and divide it by its normalisation (step 2).

        The panels are those of ``track_ge2_axial_edges`` over
        :math:`|u| \le \sqrt{r_{\max}^2 - \rho^2}`.
        """
        rho = float(rho)
        edges = track_ge2_axial_edges(rho, self.radius_max_m, max_panel_m=MAX_PANEL_M, asinh_step=ASINH_STEP)
        cpu = thread_time()
        wall = perf_counter()
        row = build_track_ge2_orientation_row(
            self._point_response(rho, orientation_basis_looks()), edges, self.omega,
            order=self.settings.order, clock_ns_per_m=self.clock_ns_per_m)
        normalization = row_normalization(row)
        row.integrated_coefficients /= normalization
        row.prefix /= normalization
        return BuiltRow(row=row, normalization=normalization, cpu_seconds=thread_time() - cpu,
                        wall_seconds=perf_counter() - wall)

    def _save_row(self, rho: float, built: BuiltRow) -> None:
        r"""Write the full row and its stationary part, and record them in the manifest.

        The stationary file keeps the real part of the plane
        :math:`\omega = 0`: of a complex array over W frequencies that is
        one part in :math:`2W`, the estimate recorded as ``charge_bytes``
        until :meth:`finish` measures the file.
        """
        row = built.row
        panels = len(row.edges_m) - 1
        frequencies = len(self.omega)
        cpu = thread_time()
        wall = perf_counter()
        stem = f'rows/rho-{rho:.9f}'
        savez(self.settings.output / (stem + '.npz'), edges_m=row.edges_m,
              integrated_coefficients=row.integrated_coefficients, prefix=row.prefix)
        coefficients = row.integrated_coefficients.reshape(panels, self.settings.order + 1, MONOMIALS, frequencies)
        prefix = row.prefix.reshape(panels + 1, MONOMIALS, frequencies)
        savez(self.settings.output / (stem + '-charge.npz'), edges_m=row.edges_m,
              integrated_coefficients=coefficients[..., 0].real.copy(), prefix=prefix[..., 0].real.copy())
        full_bytes = row.integrated_coefficients.nbytes + row.prefix.nbytes
        item = dict(
            impact_m=rho, file=stem + '.npz', charge_file=stem + '-charge.npz',
            normalization=built.normalization,
            cpu_seconds=built.cpu_seconds + thread_time() - cpu,
            wall_seconds=built.wall_seconds + perf_counter() - wall, panels=panels,
            full_bytes=full_bytes, charge_bytes=full_bytes // (2 * frequencies), order=self.settings.order,
            sha256=sha256_of_file(self.settings.output / (stem + '.npz')),
            charge_sha256=sha256_of_file(self.settings.output / (stem + '-charge.npz')))
        self.rows[rho] = item
        self._save_manifest()
        report_line(json.dumps(dict(event='row', **item)))

    def _build(self, rho: float) -> None:
        """Build and save the row at ``rho`` unless it is present."""
        rho = float(rho)
        if rho not in self.rows:
            self._save_row(rho, self._compute(rho))

    # -- step 3: check and refine --------------------------------------------

    def _reference(self, rho: float) -> ReferenceSpectra:
        r"""Spectra of the five pieces at ``rho`` by a finer direct quadrature (step 3).

        The panels are ``VALIDATION.reference_refinement`` times shorter
        than those of the atlas and carry ``VALIDATION.reference_order``
        Gauss-Legendre nodes. The point response is evaluated once at the
        nodes of all panels, :math:`u = u_k + h_k(\xi + 1)` with
        :math:`h_k` the half-width of panel :math:`k` and :math:`\xi` the
        Gauss nodes on :math:`[-1, 1]`; ``SegmentPrimitive.build`` of the
        same order asks for the integrand at exactly these points, so it is
        handed the stored values (and refuses other points). The result is
        saved and reused.
        """
        path = self.settings.output / f'references/rho-{rho:.9f}.npz'
        if path.exists():
            return ReferenceSpectra.load(path)
        cpu = process_time()
        order = VALIDATION.reference_order
        edges = track_ge2_axial_edges(rho, self.radius_max_m,
                                      max_panel_m=MAX_PANEL_M / VALIDATION.reference_refinement,
                                      asinh_step=ASINH_STEP / VALIDATION.reference_refinement)
        nodes, _ = leggauss(order)
        half = np.diff(edges) / 2
        nodes_u = (edges[:-1, None] + half[:, None] * (nodes + 1)).ravel()
        values = self._point_response(rho, self.looks)(nodes_u)
        reach = float(np.sqrt(self.radius_max_m * self.radius_max_m - rho * rho))
        cuts = validation_cuts(rho, reach)
        spectra = []
        for look_values in values:
            def stored_values(u: np.ndarray) -> np.ndarray:
                if not np.allclose(u, nodes_u, rtol=ROUNDING_RTOL, atol=ROUNDING_RTOL):
                    raise ValueError('SegmentPrimitive.build asked for points other than the stored Gauss nodes')
                return look_values

            row = SegmentPrimitive.build(stored_values, edges, self.omega, order=order,
                                         clock_ns_per_m=self.clock_ns_per_m)
            spectra.append(row.segment(cuts[:, 0], cuts[:, 1], closest_time_ns=-rho * self.front_ns_per_m,
                                       coefficient0_per_m=FRANK_TAMM_PREFACTOR_NM_PER_M))
        reference = ReferenceSpectra(spectra=np.asarray(spectra), looks=self.looks, cuts=cuts, rho=rho,
                                     cpu_seconds=process_time() - cpu)
        reference.save(path)
        return reference

    def _validate(self, rho: float, atlas: DiskTrackGe2Atlas, *, low_m: float, high_m: float) -> IntervalCheck:
        r"""Compare the atlas with the reference at the held-out radius ``rho`` of an interval (step 3).

        For each look and piece: :func:`cut_errors` and :func:`cut_verdict`.
        The verdicts of the interval hold on every look and piece
        (:func:`interval_check`).
        """
        reference = self._reference(rho)
        details = []
        verdicts = []
        for i, look in enumerate(self.looks):
            whole_bins = self._to_bins(reference.spectra[i, 0])
            for j, (u_start_m, u_end_m) in enumerate(reference.cuts):
                atlas_spectrum = atlas.segment(
                    rho, look, u_start_m, u_end_m, closest_time_ns=-rho * self.front_ns_per_m,
                    coefficient0_per_m=FRANK_TAMM_PREFACTOR_NM_PER_M)
                reference_spectrum = reference.spectra[i, j]
                errors = cut_errors(
                    atlas_spectrum=atlas_spectrum, reference_spectrum=reference_spectrum,
                    atlas_bins=self._to_bins(atlas_spectrum), reference_bins=self._to_bins(reference_spectrum),
                    bright_charge_pe=self.settings.bright_charge_pe)
                verdict = cut_verdict(
                    errors, is_backward=j == BACKWARD_CUT, tolerance=self.settings.tolerance,
                    bright_charge_pe=self.settings.bright_charge_pe,
                    backward_absolute_pe=self.settings.backward_absolute_pe)
                verdicts.append(verdict)
                details.append(CutDetail(
                    orientation=i, cut=j, charge_pe=float(reference_spectrum[0].real),
                    charge_error_pe=errors.charge_error_pe, bins_l1_error_pe=errors.bins_l1_error_pe,
                    charge_scaled_error=errors.charge_scaled_error, bins_scaled_l1=errors.bins_scaled_l1,
                    bins_l1_over_whole_track=bins_over_whole_track(
                        bins_l1_error_pe=errors.bins_l1_error_pe, whole_bins=whole_bins,
                        bright_charge_pe=self.settings.bright_charge_pe),
                    passed=verdict.passed))
        check = interval_check(details, verdicts, impact_m=float(rho), low_m=low_m, high_m=high_m)
        summary = {key: value for key, value in asdict(check).items() if key not in ('details', 'low_m', 'high_m')}
        report_line(json.dumps(summary))
        return check

    def validate_interpolation(self) -> None:
        r"""Check every interval at its geometric midpoint and add rows where it fails (step 3).

        A pass over the intervals :math:`[\rho_j, \rho_{j+1}]` checks
        :math:`\rho = \sqrt{\rho_j\rho_{j+1}}`. The midpoints whose front or
        charge verdict failed become new rows, up to ``--max-nodes`` rows in
        all, and the pass is repeated, at most ``--passes`` times.
        """
        if self.settings.build_only:
            return
        for iteration in range(self.settings.passes):
            checks = self._check_intervals()
            self._record_validation(checks, iteration=iteration)
            failed = [check.impact_m for check in checks if check.refine]
            last_pass = iteration + 1 >= self.settings.passes
            if not failed or last_pass or not self._refine(failed):
                break

    def _check_intervals(self) -> list[IntervalCheck]:
        """The check at the geometric midpoint of every interval between neighbouring rows."""
        nodes = np.array(sorted(self.rows))
        atlas = DiskTrackGe2Atlas(self.settings.output, require_complete=False, require_validated=False)
        return [self._validate(float(np.sqrt(low_m * high_m)), atlas, low_m=float(low_m), high_m=float(high_m))
                for low_m, high_m in zip(nodes[:-1], nodes[1:])]

    def _record_validation(self, checks: list[IntervalCheck], *, iteration: int) -> None:
        """Write the checks of a pass and the settings they were made with into the manifest."""
        self.manifest['validation'] = [asdict(check) for check in checks]
        self.manifest['validation_settings'] = dict(
            tolerance=self.settings.tolerance, bright_charge_pe=self.settings.bright_charge_pe,
            meaning=('errors relative to the reference on bright pieces; relative to bright_charge_pe '
                     'on weak pieces, with the same tolerance'),
            reference='direct quadrature over the source with the same RTE cache; generic cuts, three look directions',
            scope='midpoints of each radial interval, five pieces, three looks',
            iteration=iteration, backward_absolute_tolerance_pe=self.settings.backward_absolute_pe,
            unsupported_region='a piece wholly behind the OM, u_start <= 0, '
                               'when backward_passed of the interval is false')
        self._save_manifest()

    def _refine(self, failed: list[float]) -> bool:
        """Build the rows at the failed midpoints, as many as ``--max-nodes`` allows; False if none fits."""
        allowance = max(0, self.settings.max_nodes - len(self.rows))
        for rho in failed[:allowance]:
            self._build(rho)
        return allowance > 0

    # -- step 4: publish -----------------------------------------------------

    def finish(self) -> None:
        """Record the checksums and the measured stationary size of every row and close the manifest (step 4).

        The checksums are read again from the files on disk, so that rows kept
        from an earlier build are verified against what is stored, not against
        what the manifest of that build recorded.
        """
        for item in self.rows.values():
            for file_key, hash_key in [('file', 'sha256'), ('charge_file', 'charge_sha256')]:
                item[hash_key] = sha256_of_file(self.settings.output / item[file_key])
            with np.load(self.settings.output / item['charge_file']) as charge:
                item['charge_bytes'] = charge['integrated_coefficients'].real.nbytes + charge['prefix'].real.nbytes
        self.manifest['status'] = 'complete'
        self._save_manifest()

    def report(self) -> None:
        """Write ``report.json``: sizes, times and the counts of passed intervals."""
        rows = self.rows.values()
        validation = self.manifest.get('validation', [])
        report = dict(
            rows=len(self.rows), build_cpu_seconds=sum(row['cpu_seconds'] for row in rows),
            process_cpu_seconds=process_time() - self.cpu_began, wall_seconds=perf_counter() - self.began,
            full_disk_bytes=sum((self.settings.output / row['file']).stat().st_size for row in rows),
            charge_preload_bytes=sum(row['charge_bytes'] for row in rows),
            largest3rows_ram_bytes=sum(sorted([row['full_bytes'] for row in rows], reverse=True)[:3]),
            passed_intervals=sum(check['passed'] for check in validation),
            front_passed_intervals=sum(check['front_passed'] for check in validation),
            charge_passed_intervals=sum(check['charge_passed'] for check in validation),
            backward_passed_intervals=sum(check['backward_passed'] for check in validation),
            total_intervals=len(validation), optics_fingerprint=self.metadata['optics_fingerprint'])
        (self.settings.output / 'report.json').write_text(json.dumps(report, indent=2))
        report_line(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
