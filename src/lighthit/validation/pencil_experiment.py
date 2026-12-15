r"""One directed photon: the RTE solution against an independent Monte Carlo, with numerical controls.

Why
---
The point solver of the package (:mod:`lighthit.green`) is truncated in
scattering degree, in spatial degree and in wave number. This experiment
measures what these truncations cost in the hardest case, a photon with one
direction: the fluence of the solver, averaged over finite cells
(:mod:`lighthit.validation.beam_rte`), is compared with a Monte Carlo of
photon paths in the same cells (:mod:`lighthit.validation.beam_mc`), order of
scattering by order. Every resolution, cell, seed and criterion is fixed in
this module before the run (:func:`experiment_profile`). Refinements are
reported, not selected to improve agreement with a particular Monte Carlo
realization.

Notation
--------
One photon leaves the origin along :math:`+z`.

============================  ==========================  ==========================================
symbol                        code                        meaning
============================  ==========================  ==========================================
:math:`\mu_a,\ \mu_s,\ g`     ``medium``                  absorption and scattering (1/m), HG asymmetry
:math:`v`                     ``medium.speed_m_per_ns``   group speed, m/ns
:math:`\omega`                ``omega``                   frequency of :math:`\int dt\,e^{i\omega t}`, rad/ns
:math:`a`                     (formula only)              :math:`\mu_a - i\omega/v`
:math:`d`                     (formula only)              :math:`a + \mu_s`
:math:`\bar\Phi_{c,n}`        ``components``              fluence of order :math:`n` (0, 1, :math:`\ge 2`)
                                                          averaged over the cell :math:`c`, 1/m^2 per photon;
                                                          all passes through the cell count
:math:`Q_n`                   ``global_spectra``          fluence of order :math:`n` over all space, m
:math:`L,\ J`                 ``SolverSettings``          scattering and spatial degree of the solver
:math:`\sigma`                ``se_used``                 standard error of the Monte Carlo mean
pull                          ``pull``                    :math:`(\bar\Phi^{RTE} - \bar\Phi^{MC})/\sigma`
:math:`n_{eff}`               ``effective_histories``     effective number of histories
:math:`\varepsilon`           ``target_relative_error``   relative accuracy asked of a row
============================  ==========================  ==========================================

Method
------
:func:`run_experiment` performs the steps in this order.

1. **Profile** (:func:`experiment_profile`): the cells
   (:func:`default_cells`), the statistics and the resolutions of the
   ``quick`` or the ``full`` run.
2. **Monte Carlo** of the directed photon in independent batches, at
   :math:`\omega` = 0, 0.03 and 0.1 rad/ns.
3. **RTE** on the same cells at every resolution of the profile: a baseline,
   one setting refined at a time, a reference and, in the full profile, a
   verification finer than the reference and a finer quadrature over the
   cell volume.
4. **Point limit**: the RTE on cells shrunk to half
   (``rte-cell-refinement.npz``) and at the cell centres
   (``point-centres.npz``). They separate the effect of the volume average
   from the error of the solution; the comparison never uses them.
5. **No scattering** (:math:`\mu_s = 0`): the Monte Carlo must reproduce the
   attenuated ray exactly.
6. **Other estimators and limits** on the cells within 32 m: analog
   absorption, scattering without the isotropic proposal, a roulette
   threshold 100 times higher; in the full profile an isotropic source and
   isotropic scattering, each with its own RTE.
7. **Comparison** (:func:`compare_orders`): for every cell and order the
   pull against the reference RTE and a status.
8. **Checks of the other estimators** (:func:`control_check`).
9. **Whole space** (:func:`global_check`): the Monte Carlo path length of
   each order against

   .. math::
       Q_0 = \frac 1d,\qquad Q_1 = \frac{\mu_s}{d^2},\qquad
       Q_{\ge2} = \frac{\mu_s^2}{a\,d^2},\qquad
       Q_0 + Q_1 + Q_{\ge2} = \frac{a d + a\mu_s + \mu_s^2}{a\,d^2}
       = \frac{d^2}{a\,d^2} = \frac 1a

   (the last step uses :math:`a = d - \mu_s`), and the RTE at wave number
   zero against the same (:func:`rte_global_spectra`). The test covers the
   normalisation, the phase of the frequency and the split into orders.
10. **Order 1 by another quadrature** (:func:`first_order_checks`): the point
    solver at the cell centres against the integral over the scattering
    angle of :mod:`lighthit.prompt_reference`.
11. **First entry into a sphere** (:func:`sphere_controls`): the probability
    that the unscattered photon reaches a sphere, a quantity different from
    the cell fluence.
12. **Time** (:func:`time_comparison`, optional): the RTE spectrum of one cell on
    a frequency grid, turned into time bins, against the time histogram of
    the Monte Carlo passed through the same finite frequency grid.
13. **Files** (:func:`write_report`): ``report.json``, ``comparison.csv`` and
    ``REPORT.md``; the arrays of every run are saved as ``*.npz`` while it
    runs and reused by ``resume`` when the inputs and the code are unchanged.

Approximations
--------------
The spread of the RTE between resolutions is an observed sensitivity; it
does not bound the error. A pull beyond 3 flags one row; with tens of rows such a
value is expected to occur by chance now and then. The medium is the
synthetic one unless another is given.

The experiment, its files and how to read them: ``docs/pencil-validation.md``.
"""
from __future__ import annotations

import csv
import hashlib
import json
import platform
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter
from zipfile import BadZipFile

import numpy as np
import scipy

from .. import __version__
from ..angular import angular_components
from ..green import PointGreenSolver, SolverSettings
from ..medium import Medium, synthetic_medium
from ..prompt_reference import pencil_order1_bins
from ..readout import inverse_bins
from .beam_mc import BeamMCResult, estimate_cells
from .beam_rte import BeamRTEResult, cell_spectra, global_spectra, sphere_ballistic_probability
from .cells import AxisymmetricCell

#: Labels of the three orders of scattering, in the order of the last axis of ``components``.
ORDERS = ("0", "1", ">=2")

#: Statuses of a comparison row, in the order in which :func:`row_status` tests them.
STATUSES = ("consistent", "structural_zero", "insufficient_histories", "statistics_limited",
            "resolution_limited", "discrepancy")

#: Half thickness of the shells of :func:`default_cells`, m.
SHELL_HALF_WIDTH_M = 1.

#: The angular bands of :func:`default_cells`: label, smallest and largest
#: :math:`\cos\theta`. The cap contains the ray, so its order 0 is finite; the
#: three others lie off the ray (order 0 is exactly zero) in the forward,
#: side and backward directions.
ANGULAR_BANDS = (("cap", .995, 1.), ("forward", .8, .95), ("side", .1, .4), ("backward", -.8, -.4))

#: Outer radius up to which a cell takes part in the controls of step 6, m:
#: the shell at 30 m and all nearer ones.
NEAR_R_MAX_M = 32.

#: Frequencies of the main comparison, rad/ns.
OMEGA_PER_NS = (0., .03, .1)

#: Gauss-Legendre orders of the average over a cell, in radius and in polar
#: cosine (:func:`lighthit.validation.beam_rte.cell_spectra`): the usual pair,
#: the pair of the verification run and the pair of the ``averaging`` run.
CELL_QUADRATURE = (8, 24)
VERIFICATION_QUADRATURE = (12, 32)
AVERAGING_QUADRATURE = (16, 48)

#: A row with fewer effective histories has no usable normal error estimate
#: (:func:`row_status`). The relative error of an estimated standard error is
#: :math:`\approx 1/\sqrt{2(n_{eff} - 1)}`, 10 % at 50: the pull is then still
#: known to a tenth of its value. The threshold is a choice of this module.
MINIMUM_EFFECTIVE_HISTORIES = 50

#: Pull beyond which one row is reported as a discrepancy.
PULL_LIMIT = 3

#: Smallest positive float used as a denominator when both compared numbers are zero.
TINY = 1e-300

#: Radius of the sphere of :func:`sphere_controls`, m: the radius of the glass
#: sphere of an optical module, the geometry of :mod:`lighthit.receiver`
#: (``SphereSurface(0.216)``).
SPHERE_RADIUS_M = .216

#: The sphere control uses at least this many histories (a choice of this
#: module): the binomial standard error :math:`\sqrt{p(1-p)/N}` of a hit
#: probability is then below 0.5 %, absolute.
MINIMUM_SPHERE_PHOTONS = 10000

#: Roulette weight of the main Monte Carlo and of the estimator controls, and
#: the 100 times higher weight of the ``roulette`` control (step 6).
ROULETTE_WEIGHT = 1e-5
CONTROL_ROULETTE_WEIGHT = 1e-3

#: Smallest statistics of the estimator controls: histories per batch and
#: batches. Fewer batches give a standard error of the batch spread with too
#: few degrees of freedom.
MINIMUM_CONTROL_PHOTONS = 1000
MINIMUM_CONTROL_BATCHES = 8

#: Statistics of the Monte Carlo of the time check: at least this many
#: histories per batch, and the isotropic fraction of its proposal.
MINIMUM_TIME_PHOTONS = 2000
TIME_ISOTROPIC_FRACTION = .25

#: The no-scattering Monte Carlo (step 5): with :math:`\mu_s = 0` every history
#: follows the same attenuated ray, so the estimate is exact for any number of
#: histories. Two batches are the least for which a standard error exists.
NO_SCATTERING_PHOTONS = 4
NO_SCATTERING_BATCHES = 2

#: Positions of the sphere of :func:`sphere_controls`: along the ray at the
#: two shell radii and behind the source, m.
SPHERE_Z_M = (30., 125., -30.)

#: Offsets added to the seed of the run for its separate random streams. The
#: values only have to differ.
SEED_OFFSETS = dict(controls=10, isotropic_source=20, isotropic_scattering=21, sphere=100,
                    time=200, no_scattering=300)

#: Label of the cell of the time check: off the ray, so that all its light is scattered.
TIME_CELL = "30m-forward"

#: Bins of the Monte Carlo time histogram of the time check, ns: 2000 bins of
#: 0.5 ns from 0 to 1000 ns.
TIME_HISTOGRAM_START_NS, TIME_HISTOGRAM_STOP_NS, TIME_HISTOGRAM_BIN_NS = 0., 1000., .5

#: Bins of the compared time spectra, ns: 82 bins of 5 ns from 90 to 500 ns.
#: The window starts before the first possible arrival :math:`r_{min}/v`
#: of the cell :data:`TIME_CELL`.
TIME_VIEW_START_NS, TIME_VIEW_STOP_NS, TIME_VIEW_BIN_NS = 90., 500., 5.


# ---------------------------------------------------------------------------
# Step 1: the profile
# ---------------------------------------------------------------------------

def default_cells(profile: str = "quick") -> tuple[AxisymmetricCell, ...]:
    r"""The probe cells: shells 2 m thick at 30 and 125 m (and 10 m in the full profile), four bands each.

    A cell is :math:`r_0 - 1 \le r \le r_0 + 1` m and one band of
    :data:`ANGULAR_BANDS` in :math:`\cos\theta`, over the full azimuth.

    Parameters
    ----------
    profile : {"quick", "full"}
        The full profile adds the shell at 10 m.

    Returns
    -------
    tuple of AxisymmetricCell
        Labelled ``"<r0>m-<band>"``.

    Example
    -------
    >>> [cell.label for cell in default_cells()][:5]
    ['30m-cap', '30m-forward', '30m-side', '30m-backward', '125m-cap']
    >>> len(default_cells("full"))
    12
    """
    radii = (30., 125.) if profile == "quick" else (10., 30., 125.)
    return tuple(AxisymmetricCell(r-SHELL_HALF_WIDTH_M, r+SHELL_HALF_WIDTH_M, lo, hi, f"{r:g}m-{label}")
                 for r in radii for label, lo, hi in ANGULAR_BANDS)


@dataclass(frozen=True)
class ExperimentProfile:
    r"""Everything that is fixed before a run (:func:`experiment_profile`).

    Attributes
    ----------
    name : {"quick", "full"}
        The profile.
    cells : tuple of AxisymmetricCell
        The probe cells.
    photons_per_batch, batches : int
        Statistics of the main Monte Carlo.
    isotropic_fraction : float
        Fraction of isotropic proposals of the main Monte Carlo
        (:func:`lighthit.validation.beam_mc.scattering_cosine`); it fills the
        backward cells of the full profile.
    omega_per_ns : (3,) array
        Frequencies of the comparison, rad/ns.
    baseline : SolverSettings
        Resolution from which one setting at a time is refined.
    reference : SolverSettings
        The finer resolution.
    rte_settings : dict
        Label of every RTE run and its resolution, in the order of the runs.
    comparison_reference : str
        Label of the run that the Monte Carlo is compared with.
    fine_runs : tuple of str
        Labels of the runs whose spread around the comparison run counts as
        the sensitivity to the resolution; empty for all runs.
    time_omega_per_ns : array
        Frequency grid of the time check, rad/ns. Its step
        :math:`\Delta\omega` gives the period :math:`2\pi/\Delta\omega`: 1005
        ns (quick, 0.6/96 rad/ns) and 2011 ns (full, 1.2/384 rad/ns), longer
        than the histogram of 1000 ns.
    time_settings : SolverSettings
        Resolution of the RTE of the time check: the reference in the quick
        profile; in the full profile :math:`L = 64`, :math:`J = 384`,
        :math:`k_{max} = 12`/m, panels of 0.025/m with 10 nodes. The higher
        cutoff follows the frequency grid, which reaches 1.2 rad/ns.
    time_radial_order : int
        Radial order of the cell average of the time check.
    """
    name: str
    cells: tuple[AxisymmetricCell, ...]
    photons_per_batch: int
    batches: int
    isotropic_fraction: float
    omega_per_ns: np.ndarray
    baseline: SolverSettings
    reference: SolverSettings
    rte_settings: dict[str, SolverSettings]
    comparison_reference: str
    fine_runs: tuple[str, ...]
    time_omega_per_ns: np.ndarray
    time_settings: SolverSettings
    time_radial_order: int


def experiment_profile(profile: str, *, photons_per_batch: int | None = None,
                       batches: int | None = None) -> ExperimentProfile:
    r"""The settings of the ``quick`` or the ``full`` run (step 1).

    The runs of the RTE, by label:

    ``baseline``
        :math:`L = 24`, :math:`J = 128`, :math:`k_{max} = 4`/m, panels of
        0.05/m with 8 nodes.
    ``scattering``, ``spatial``, ``cutoff``, ``panels``
        The baseline with :math:`L = 48`, with :math:`J = 256`, with
        :math:`k_{max} = 6`/m, with panels of 0.025/m (the last two in the
        full profile only).
    ``reference``
        Quick: :math:`L = 48`, :math:`J = 256`, 6/m, 0.025/m, 8 nodes. Full:
        :math:`L = 64`, :math:`J = 384`, 8/m, 0.025/m, 10 nodes.
    ``event_bandwidth``, ``verify_scattering``, ``verify_spatial``, ``verification``
        Full profile only: the baseline with :math:`J = 32`; the reference
        with :math:`L = 96`; the reference with :math:`J = 512`; and
        :math:`L = 96`, :math:`J = 512`, 10/m, 0.025/m, 10 nodes, which the
        Monte Carlo is compared with.

    Parameters
    ----------
    profile : {"quick", "full"}
        The profile.
    photons_per_batch, batches : int, optional
        Statistics of the main Monte Carlo in place of 5000 histories in 12
        batches (quick) or 50000 in 32 (full).

    Returns
    -------
    ExperimentProfile

    Raises
    ------
    ValueError
        Unknown profile.

    Example
    -------
    >>> quick = experiment_profile("quick")
    >>> quick.photons_per_batch * quick.batches, list(quick.rte_settings)
    (60000, ['baseline', 'scattering', 'spatial', 'reference'])
    >>> experiment_profile("full").comparison_reference
    'verification'
    """
    if profile not in ("quick", "full"):
        raise ValueError("profile must be quick or full")
    full = profile == "full"
    photons = photons_per_batch if photons_per_batch is not None else (5000 if profile == "quick" else 50000)
    batches = batches if batches is not None else (12 if profile == "quick" else 32)
    base = SolverSettings(scattering_degree=24, spatial_degree=128, k_max_per_m=4., k_panel_per_m=.05, k_order=8)
    configurations = dict(baseline=base, scattering=replace(base, scattering_degree=48),
                          spatial=replace(base, spatial_degree=256))
    if full:
        configurations.update(cutoff=replace(base, k_max_per_m=6.),
                              panels=replace(base, k_panel_per_m=.025))
        reference = SolverSettings(scattering_degree=64, spatial_degree=384, k_max_per_m=8.,
                                   k_panel_per_m=.025, k_order=10)
    else:
        reference = SolverSettings(scattering_degree=48, spatial_degree=256, k_max_per_m=6.,
                                   k_panel_per_m=.025, k_order=8)
    configurations['reference'] = reference
    if full:
        configurations.update(
            event_bandwidth=replace(base, spatial_degree=32),
            verify_scattering=replace(reference, scattering_degree=96),
            verify_spatial=replace(reference, spatial_degree=512),
            verification=SolverSettings(scattering_degree=96, spatial_degree=512, k_max_per_m=10.,
                                        k_panel_per_m=.025, k_order=10))
    return ExperimentProfile(
        name=profile, cells=default_cells(profile), photons_per_batch=photons, batches=batches,
        isotropic_fraction=.25 if full else 0.,
        omega_per_ns=np.array(OMEGA_PER_NS), baseline=base, reference=reference,
        rte_settings=configurations,
        comparison_reference='verification' if full else 'reference',
        fine_runs=('reference', 'verify_scattering', 'verify_spatial') if full else (),
        time_omega_per_ns=np.linspace(0., 1.2, 385) if full else np.linspace(0., .6, 97),
        time_settings=(SolverSettings(scattering_degree=64, spatial_degree=384, k_max_per_m=12.,
                                      k_panel_per_m=.025, k_order=10) if full else reference),
        time_radial_order=12 if full else 8)


# ---------------------------------------------------------------------------
# Saved arrays of the runs
# ---------------------------------------------------------------------------

def _code_hash() -> str:
    """SHA-256 of the sources of the two solutions and of the versions of numpy, scipy and numba."""
    import numba  # optional dependency of the package; the Monte Carlo of the experiment needs it

    from . import beam_mc, beam_rte, cells
    from .. import _angular_numba, angular, green, medium, single, single_fast
    digest = hashlib.sha256()
    for module in (beam_mc, beam_rte, cells, angular, green, single, medium,
                   _angular_numba, single_fast):
        digest.update(Path(module.__file__).read_bytes())
    digest.update(f"numpy={np.__version__};scipy={scipy.__version__};numba={numba.__version__}".encode())
    return digest.hexdigest()


def _key(value) -> str:
    """SHA-256 of ``value`` written as JSON with sorted keys."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _complex(value) -> dict:
    """A complex array as ``{"real": list, "imag": list}``, for JSON."""
    array = np.asarray(value)
    return dict(real=array.real.tolist(), imag=array.imag.tolist())


def _load_arrays(path: Path, key: str):
    """Arrays and metadata of a saved run, or ``None``.

    Reject interrupted, mismatched or nonfinite cached calculations.
    """
    try:
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data['metadata']))
            if metadata['key'] != key:
                return None
            arrays = {name: data[name] for name in data.files if name != 'metadata'}
            if not all(np.isfinite(array).all() for array in arrays.values()):
                return None
        return arrays, metadata
    except (OSError, EOFError, ValueError, KeyError, TypeError, BadZipFile):
        return None


def _save_arrays(path: Path, *, metadata: dict, **arrays) -> None:
    """Write the arrays to a temporary file and rename it.

    An interrupted write must not replace a complete numerical artifact.
    """
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.stem+'-',
                                     suffix='.npz', delete=False) as file:
        temporary = Path(file.name)
    try:
        np.savez_compressed(temporary, **arrays, metadata=json.dumps(metadata))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _cached_rte(output: Path, label: str, *, medium: Medium, cells: Sequence[AxisymmetricCell],
                omega: Sequence[float], settings: SolverSettings, radial: int, polar: int,
                resume: bool, source: str = "beam", progress=None) -> BeamRTEResult:
    """RTE cell averages (:func:`lighthit.validation.beam_rte.cell_spectra`), saved as ``rte-<label>.npz``.

    With ``resume`` a saved file is returned in place of the calculation when
    the medium, the cells, the frequencies, the settings, the quadrature
    orders ``radial`` and ``polar``, the source and the code are the same.
    """
    inputs = dict(medium=asdict(medium), cells=[asdict(c) for c in cells],
                  omega=list(omega), settings=asdict(settings), radial=radial,
                  polar=polar, source=source, code_sha256=_code_hash())
    path = output/f"rte-{label}.npz"
    if resume and path.exists():
        cached = _load_arrays(path, _key(inputs))
        if cached is not None:
            arrays, metadata = cached
            if arrays.get('components', np.empty(0)).shape == (len(omega), len(cells), 3):
                return BeamRTEResult(tuple(cells), np.asarray(omega), arrays['components'],
                                     settings, dict(metadata['diagnostics'], cache_reused=True))
    result = cell_spectra(medium, cells, omega, settings=settings,
                          radial_order=radial, polar_order=polar, source=source,
                          angular_backend="numba", single_backend="numba", progress=progress)
    result.diagnostics['cache_reused'] = False
    _save_arrays(path, components=result.components,
                 metadata=dict(key=_key(inputs), inputs=inputs, diagnostics=result.diagnostics))
    return result


def _cached_mc(output: Path, label: str, *, medium: Medium, cells: Sequence[AxisymmetricCell],
               omega: Sequence[float], photons: int, batches: int, seed: int, resume: bool,
               edges=(), fraction: float = 0., mode: str = "implicit", roulette: float = 1e-5,
               source: str = "beam", progress=None) -> BeamMCResult:
    """Monte Carlo of the cells (:func:`lighthit.validation.beam_mc.estimate_cells`), saved as ``mc-<label>.npz``.

    ``photons`` is the number of histories of a batch, ``edges`` the time
    bins, ``fraction`` the isotropic fraction of the proposal, ``mode`` the
    absorption mode and ``roulette`` the roulette weight. With ``resume`` a
    saved file with the same inputs and code is returned in place of the
    calculation.
    """
    inputs = dict(medium=asdict(medium), cells=[asdict(c) for c in cells],
                  omega=list(omega), photons=photons, batches=batches, seed=seed,
                  edges=list(edges), fraction=fraction, mode=mode, roulette=roulette,
                  source=source, code_sha256=_code_hash())
    path = output/f"mc-{label}.npz"
    if resume and path.exists():
        cached = _load_arrays(path, _key(inputs))
        if cached is not None:
            arrays, metadata = cached
            shapes = dict(components=(batches, len(omega), len(cells), 3),
                          global_components=(batches, len(omega), 3),
                          second=(batches, len(omega), len(cells)+1, 4, 2),
                          bins=(batches, len(cells), max(0, len(edges)-1), 3))
            if all(arrays.get(name, np.empty(0)).shape == shape for name, shape in shapes.items()):
                return BeamMCResult(
                    cells=tuple(cells), omega_per_ns=np.asarray(omega),
                    batch_components=arrays['components'], batch_global=arrays['global_components'],
                    second_moments=arrays['second'], time_edges_ns=np.asarray(edges),
                    batch_bins=arrays['bins'], photons_per_batch=photons, seed=seed,
                    diagnostics=dict(metadata['diagnostics'], cache_reused=True))
    result = estimate_cells(medium, cells, omega_per_ns=omega,
                            photons_per_batch=photons, batches=batches, seed=seed,
                            time_edges_ns=edges, isotropic_fraction=fraction, absorption_mode=mode,
                            roulette_weight=roulette, source=source, progress=progress)
    result.diagnostics['cache_reused'] = False
    _save_arrays(path, components=result.batch_components,
                 global_components=result.batch_global, second=result.second_moments,
                 bins=result.batch_bins, metadata=dict(key=_key(inputs), inputs=inputs,
                                                       diagnostics=result.diagnostics))
    return result


# ---------------------------------------------------------------------------
# Step 3: the RTE at every resolution
# ---------------------------------------------------------------------------

def _rte_runs(output: Path, medium: Medium, profile: ExperimentProfile, resume: bool,
              note: Callable) -> dict[str, BeamRTEResult]:
    """The RTE on the cells of the profile at each of its resolutions: label -> BeamRTEResult (step 3)."""
    results = {}
    for label, settings in profile.rte_settings.items():
        note(f"RTE: {label}")
        radial, polar = VERIFICATION_QUADRATURE if label == 'verification' else CELL_QUADRATURE
        results[label] = _cached_rte(output, label, medium=medium, cells=profile.cells,
                                     omega=profile.omega_per_ns, settings=settings,
                                     radial=radial, polar=polar, resume=resume)
    if profile.name == "full":
        note("RTE: independent volume-quadrature refinement")
        radial, polar = AVERAGING_QUADRATURE
        results['averaging'] = _cached_rte(output, 'averaging', medium=medium, cells=profile.cells,
                                           omega=profile.omega_per_ns, settings=profile.baseline,
                                           radial=radial, polar=polar, resume=resume)
    return results


# ---------------------------------------------------------------------------
# Step 6: other estimators and limits
# ---------------------------------------------------------------------------

def _control_runs(output: Path, medium: Medium, profile: ExperimentProfile, seed: int, resume: bool,
                  note: Callable) -> tuple[dict[str, BeamMCResult], dict[str, BeamRTEResult]]:
    r"""Monte Carlo with other estimators, and limits with their own RTE, on the near cells (step 6).

    ``analog``: absorption drawn once for the history. ``physical-hg``:
    implicit absorption without the isotropic proposal. ``roulette``: the
    roulette weight :math:`10^{-3}` in place of :math:`10^{-5}`. Full profile:
    ``isotropic-source`` and ``isotropic-scattering`` (:math:`g = 0`, where
    :math:`L = 0` is exact).

    Returns
    -------
    controls : dict
        Label -> BeamMCResult.
    control_rte : dict
        Label -> BeamRTEResult of the two limits.
    """
    near = tuple(c for c in profile.cells if c.r_max_m <= NEAR_R_MAX_M)
    photons, batches = profile.photons_per_batch, profile.batches
    radial, polar = CELL_QUADRATURE
    # The controls have a quarter of the histories of the main run (at least
    # MINIMUM_CONTROL_PHOTONS for the estimator controls) and half of its
    # batches (at least MINIMUM_CONTROL_BATCHES): their pulls have a larger
    # standard error, which only has to be small enough to see a bias of the
    # estimator.
    control_photons = photons//4
    control_batches = max(MINIMUM_CONTROL_BATCHES, batches//2)
    controls = {}
    control_rte = {}
    for label, mode, proposal, roulette in [('analog', 'analog', 0., ROULETTE_WEIGHT),
                                            ('physical-hg', 'implicit', 0., ROULETTE_WEIGHT),
                                            ('roulette', 'implicit', profile.isotropic_fraction,
                                             CONTROL_ROULETTE_WEIGHT)]:
        controls[label] = _cached_mc(output, label, medium=medium, cells=near, omega=[0.],
                                     photons=max(MINIMUM_CONTROL_PHOTONS, control_photons),
                                     batches=control_batches,
                                     seed=seed+SEED_OFFSETS['controls']+len(controls),
                                     resume=resume, fraction=proposal, mode=mode, roulette=roulette)
    if profile.name == "full":
        note("Limits: isotropic source and isotropic scattering")
        controls['isotropic-source'] = _cached_mc(
            output, 'isotropic-source', medium=medium, cells=near, omega=[0.],
            photons=control_photons, batches=control_batches,
            seed=seed+SEED_OFFSETS['isotropic_source'], resume=resume, source='isotropic')
        control_rte['isotropic-source'] = _cached_rte(
            output, 'isotropic-source', medium=medium, cells=near, omega=[0.],
            settings=profile.baseline, radial=radial, polar=polar, resume=resume, source='isotropic')
        isotropic_medium = replace(medium, g=0.)
        controls['isotropic-scattering'] = _cached_mc(
            output, 'isotropic-scattering', medium=isotropic_medium, cells=near, omega=[0.],
            photons=control_photons, batches=control_batches,
            seed=seed+SEED_OFFSETS['isotropic_scattering'], resume=resume)
        control_rte['isotropic-scattering'] = _cached_rte(
            output, 'isotropic-scattering', medium=isotropic_medium, cells=near, omega=[0.],
            settings=replace(profile.baseline, scattering_degree=0), radial=radial, polar=polar,
            resume=resume)
    return controls, control_rte


# ---------------------------------------------------------------------------
# Step 7: the comparison
# ---------------------------------------------------------------------------

def row_status(*, observed: float, expected: float, sigma: float, effective: float,
               sensitivity: float, target: float) -> tuple[float | None, str]:
    r"""Pull and status of one cell and order (step 7).

    .. math::
        \text{pull} = \frac{\bar\Phi^{RTE} - \bar\Phi^{MC}}{\sigma},

    and the first status that applies, with
    :math:`s = \max(|\bar\Phi^{MC}|, |\bar\Phi^{RTE}|)`:

    ``structural_zero``
        Both values are exactly zero (order 0 off the ray).
    ``insufficient_histories``
        The Monte Carlo scored nothing, or
        :math:`n_{eff} <` :data:`MINIMUM_EFFECTIVE_HISTORIES`.
    ``statistics_limited``
        :math:`\sigma/s > \varepsilon`.
    ``resolution_limited``
        The spread of the RTE between resolutions exceeds
        :math:`\varepsilon s`.
    ``discrepancy``
        :math:`|\text{pull}| >` :data:`PULL_LIMIT`.
    ``consistent``
        Otherwise.

    Parameters
    ----------
    observed, expected : float
        :math:`\bar\Phi^{MC}` and :math:`\bar\Phi^{RTE}`, 1/m^2.
    sigma : float
        Standard error of ``observed``.
    effective : float
        :math:`n_{eff}`.
    sensitivity : float
        Largest change of the RTE between the resolutions, 1/m^2.
    target : float
        :math:`\varepsilon`.

    Returns
    -------
    pull : float or None
        ``None`` when :math:`\sigma = 0`.
    status : str

    Example
    -------
    A difference of 2 standard errors of 1 %:

    >>> row_status(observed=1.0, expected=1.02, sigma=0.01, effective=4000.0, sensitivity=0.001, target=0.03)
    (2.0000000000000018, 'consistent')
    >>> row_status(observed=0.0, expected=0.0, sigma=0.0, effective=0.0, sensitivity=0.0, target=0.03)
    (None, 'structural_zero')
    """
    scale = max(abs(observed), abs(expected), TINY)
    pull = (expected-observed)/sigma if sigma else None
    if observed == 0. and expected == 0.:
        status = "structural_zero"
    elif observed == 0. or effective < MINIMUM_EFFECTIVE_HISTORIES:
        status = "insufficient_histories"
    elif sigma/scale > target:
        status = "statistics_limited"
    elif sensitivity/scale > target:
        status = "resolution_limited"
    elif pull is not None and abs(pull) > PULL_LIMIT:
        status = "discrepancy"
    else:
        status = "consistent"
    return pull, status


def _largest_change(results: Sequence[BeamRTEResult], reference: BeamRTEResult, zero: int) -> np.ndarray:
    r"""Largest :math:`|\bar\Phi_{run} - \bar\Phi_{reference}|` over the runs at :math:`\omega = 0`: (C, 3) array."""
    change = np.zeros(reference.components[zero].shape)
    for result in results:
        change = np.maximum(change, abs(result.components[zero]-reference.components[zero]))
    return change


def compare_orders(cells: Sequence[AxisymmetricCell], reference: BeamRTEResult, mc: BeamMCResult,
                   refinements: Sequence[BeamRTEResult], target: float,
                   coarse_refinements: Sequence[BeamRTEResult] = ()) -> list[dict]:
    r"""The Monte Carlo against the reference RTE at :math:`\omega = 0`, one row per cell and order (step 7).

    The standard error of a row is the larger of two estimates,

    .. math::
        \sigma = \max(\sigma_{batch}, \sigma_{history}),

    the spread of the batch means and the spread of the single histories
    (:meth:`lighthit.validation.beam_mc.BeamMCResult.standard_error`,
    :meth:`~lighthit.validation.beam_mc.BeamMCResult.history_standard_error`).
    The first has few degrees of freedom with few batches; the second assumes
    independent histories. Pull and status: :func:`row_status`.

    Parameters
    ----------
    cells : sequence of AxisymmetricCell
        The cells of both results.
    reference : BeamRTEResult
        The RTE that the Monte Carlo is compared with.
    mc : BeamMCResult
        The Monte Carlo; its frequencies contain 0.
    refinements : sequence of BeamRTEResult
        Runs whose largest difference from ``reference`` is the sensitivity
        to the resolution (``observed_rte_spread``).
    target : float
        :math:`\varepsilon`.
    coarse_refinements : sequence of BeamRTEResult
        Runs for the column ``coarse_rte_spread``, which is reported and not
        used in the status.

    Returns
    -------
    list of dict
        Keys: ``cell``, ``order``, ``rte``, ``mc``, ``se_batch``,
        ``se_history``, ``se_used``, ``effective_histories``,
        ``observed_rte_spread``, ``pull``, ``status``, ``coarse_rte_spread``.
    """
    zero = int(np.flatnonzero(mc.omega_per_ns == 0.)[0])
    # last axes: (cell, order, real/imaginary part); the history error carries
    # a fourth entry, the total over the orders, which the rows do not use
    batch_se = mc.standard_error()[zero, ..., 0]
    history_se = mc.history_standard_error()[zero, ..., :3, 0]
    # sigma = max(sigma_batch, sigma_history): the larger of the two standard errors
    error = np.maximum(batch_se, history_se)
    mean = mc.components[zero].real
    effective = mc.effective_histories()
    sensitivity = _largest_change(refinements, reference, zero)
    coarse_sensitivity = _largest_change(coarse_refinements, reference, zero)
    rows = []
    for ic, cell in enumerate(cells):
        for order in range(3):
            observed = float(mean[ic, order])
            expected = float(reference.components[zero, ic, order].real)
            sigma = float(error[ic, order])
            pull, status = row_status(observed=observed, expected=expected, sigma=sigma,
                                      effective=effective[ic, order],
                                      sensitivity=sensitivity[ic, order], target=target)
            rows.append(dict(cell=cell.label, order=ORDERS[order], rte=expected, mc=observed,
                             se_batch=float(batch_se[ic, order]), se_history=float(history_se[ic, order]),
                             se_used=sigma, effective_histories=float(effective[ic, order]),
                             observed_rte_spread=float(sensitivity[ic, order]), pull=pull, status=status,
                             coarse_rte_spread=float(coarse_sensitivity[ic, order])))
    return rows


# ---------------------------------------------------------------------------
# Step 8: checks of the other estimators
# ---------------------------------------------------------------------------

def control_check(sample: BeamMCResult, expected: np.ndarray) -> dict:
    r"""Largest pull and largest relative error of a control Monte Carlo at :math:`\omega = 0` (step 8).

    .. math::
        \text{maximum pull} = \max_{c,n}\frac{|\bar\Phi^{MC} - \bar\Phi^{RTE}|}{\sigma},
        \qquad \sigma = \max(\sigma_{batch}, \sigma_{history}),

    over the cells and the orders with :math:`\sigma > 0`.

    Parameters
    ----------
    sample : BeamMCResult
        The control; its only frequency is 0.
    expected : (C, 3) array
        :math:`\bar\Phi^{RTE}` of the same cells, 1/m^2.

    Returns
    -------
    dict
        ``maximum_pull``, ``maximum_relative_standard_error``,
        ``precision_scope``. The scope names the requirement it is not held
        to, ``target_relative_error`` of the run, and not a number: the
        target is a parameter of :func:`run_experiment`.
    """
    mean = sample.components[0].real
    error = np.maximum(sample.standard_error()[0, ..., 0],
                       sample.history_standard_error()[0, ..., :3, 0])
    residual = np.divide(abs(mean-expected), error,
                         out=np.zeros_like(mean), where=error > 0)
    relative_error = np.divide(error, abs(mean), out=np.zeros_like(mean), where=mean != 0)
    return dict(maximum_pull=float(residual.max()),
                maximum_relative_standard_error=float(relative_error.max()),
                precision_scope='supplementary control, not the main precision requirement target_relative_error')


# ---------------------------------------------------------------------------
# Step 9: the whole of space
# ---------------------------------------------------------------------------

def rte_global_spectra(medium: Medium, omega_per_ns: Sequence[float], scattering_degree: int) -> np.ndarray:
    r"""Fluence of each order over all space from the angular solution at :math:`k = 0` (step 9).

    At :math:`k = 0` the transform of the fluence is its integral over
    space, and it does not depend on the direction. The angular solution is
    expanded in Legendre functions normalised on :math:`[-1, 1]`,
    :math:`w = \sum_\ell h_\ell\,p_\ell` with :math:`p_0 = 1/\sqrt2`
    (:func:`lighthit.angular.angular_components`), so that

    .. math::
        Q_n = h^{(n)}_0\,p_0 = \frac{h^{(n)}_0}{\sqrt2} .

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Optical properties.
    omega_per_ns : (W,) sequence
        Frequencies, rad/ns.
    scattering_degree : int
        :math:`L` of the solution.

    Returns
    -------
    (W, 3) complex array
        :math:`Q_0, Q_1, Q_{\ge2}`, m.

    Example
    -------
    :math:`Q_1 = \mu_s/d^2` at :math:`\omega = 0`:

    >>> medium = synthetic_medium()
    >>> q = rte_global_spectra(medium, [0.0], scattering_degree=2)
    >>> round(float(q[0, 1].real), 9), round(medium.scattering_per_m / medium.extinction_per_m ** 2, 9)
    (2.599243856, 2.599243856)
    """
    k_zero = np.array([0.])
    spectra = np.zeros((len(omega_per_ns), 3), dtype=complex)
    for i, omega in enumerate(omega_per_ns):
        orders = angular_components(k_zero, omega, medium, scattering_degree, output_degree=0,
                                    backend='numba')
        for order, h in enumerate(orders):
            spectra[i, order] = h[0, 0]/np.sqrt(2)  # Q_n = h_0^(n) p_0, p_0 = 1/sqrt(2)
    return spectra


def global_check(medium: Medium, mc: BeamMCResult, scattering_degree: int) -> dict:
    r"""The fluence over all space: Monte Carlo and RTE against :math:`Q_0 = 1/d`, :math:`Q_1 = \mu_s/d^2`, :math:`Q_{\ge2} = \mu_s^2/(a d^2)` (step 9).

    For the Monte Carlo the pull of the real and of the imaginary part of
    each order and frequency, with
    :math:`\sigma = \max(\sigma_{batch}, \sigma_{history})`. For the RTE the
    relative error of :func:`rte_global_spectra`.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Optical properties.
    mc : BeamMCResult
        The main Monte Carlo.
    scattering_degree : int
        :math:`L` of the RTE.

    Returns
    -------
    dict
        ``expected``, ``measured``, ``standard_error``, ``maximum_pull``,
        ``rte_zero_k``, ``rte_zero_k_relative_error``.
    """
    omega = mc.omega_per_ns
    global_mean = mc.batch_global.mean(0)
    global_error = np.maximum(mc.standard_error(global_space=True),
                              mc.history_standard_error(global_space=True)[..., :3, :])
    global_exact = global_spectra(medium, omega)
    residual = np.stack(((global_mean-global_exact).real, (global_mean-global_exact).imag), axis=-1)
    pull = np.divide(abs(residual), global_error, out=np.zeros_like(residual), where=global_error > 0)
    zero_k = rte_global_spectra(medium, omega, scattering_degree)
    return dict(expected=_complex(global_exact), measured=_complex(global_mean),
                standard_error=global_error.tolist(), maximum_pull=float(pull.max()),
                rte_zero_k=_complex(zero_k),
                rte_zero_k_relative_error=float(np.max(abs(zero_k-global_exact)/np.maximum(abs(global_exact), TINY))))


# ---------------------------------------------------------------------------
# Step 10: order 1 by another quadrature
# ---------------------------------------------------------------------------

def first_order_checks(cells: Sequence[AxisymmetricCell], medium: Medium, point_order1: np.ndarray) -> list[dict]:
    r"""Order 1 of the point solver at the cell centres against the integral over the scattering angle (step 10).

    The reference is :func:`lighthit.prompt_reference.pencil_order1_bins`
    with the acceptance :math:`A = 1` for every direction (its only Legendre
    coefficient is :math:`\alpha_0 = 4\pi`), which makes the result the
    fluence of order 1 at the point, 1/m^2. With :math:`A = 1` the look
    direction (:math:`c_1 = 1`, :math:`c_3 = 0`) and the single time bin
    have no effect on the total.

    Parameters
    ----------
    cells : sequence of AxisymmetricCell
        Cells whose centres are compared; a centre on the ray has no finite
        order 1.
    medium : lighthit.medium.Medium
        Optical properties.
    point_order1 : (C,) array
        Order 1 of the point solver at the centres, :math:`\omega = 0`, 1/m^2.

    Returns
    -------
    list of dict
        ``cell``, ``chi_quadrature``, ``point_solver``,
        ``relative_difference``.

    Example
    -------
    >>> from lighthit.green import exact_low_orders
    >>> medium, cell = synthetic_medium(), AxisymmetricCell(9.0, 11.0, 0.5, 0.9)
    >>> radius = float(np.linalg.norm(cell.centre_m))
    >>> order1 = exact_low_orders(omega_per_ns=np.array([0.0]), radius_m=np.array([radius]),
    ...                           cosine=np.array([cell.centre_m[2] / radius]), medium=medium,
    ...                           photons=1.0).first[0].real
    >>> abs(first_order_checks([cell], medium, order1)[0]["relative_difference"]) < 1e-8
    True
    """
    rows = []
    for ic, cell in enumerate(cells):
        centre = cell.centre_m
        radius = float(np.linalg.norm(centre))
        theta = float(np.arccos(centre[2]/radius))
        charge, _ = pencil_order1_bins(
            r=radius, theta=theta, c1=1., c3=0., medium=medium,
            alpha=np.array([4*np.pi]), relative_edges_ns=np.array([0., 1.]))
        rows.append(dict(cell=cell.label, chi_quadrature=float(charge),
                         point_solver=float(point_order1[ic]),
                         relative_difference=float(point_order1[ic]/charge-1)))
    return rows


# ---------------------------------------------------------------------------
# Step 11: first entry into a sphere
# ---------------------------------------------------------------------------

def sphere_controls(medium: Medium, photons: int, seed: int) -> list[dict]:
    r"""Probability that the unscattered photon enters a sphere, counted and analytic (step 11).

    An independent counter of order 0 at a finite sphere: a probability, not a cell fluence.
    The ray along :math:`+z` meets a sphere of radius :math:`R` centred at
    :math:`(\rho, 0, z)`, :math:`\rho < R`, :math:`z > 0`, after

    .. math::
        l = z - \sqrt{R^2 - \rho^2},

    and reaches it unscattered and unabsorbed with the probability
    :math:`e^{-(\mu_a + \mu_s)\,l}`
    (:func:`lighthit.validation.beam_rte.sphere_ballistic_probability`). The
    counter draws the first scattering length of ``photons`` histories from
    :math:`\mu_s e^{-\mu_s s}`, counts the fraction :math:`p` with
    :math:`s > l` and multiplies by :math:`e^{-\mu_a l}`; its standard error
    is :math:`e^{-\mu_a l}\sqrt{p(1 - p)/(N - 1)}`. The spheres stand at
    :data:`SPHERE_Z_M` with :math:`\rho = 0`, :math:`0.99R` and
    :math:`1.01R`: on the ray, just inside the rim and just outside it; the
    sphere behind the source and the ones outside the rim are never reached.

    Parameters
    ----------
    medium : lighthit.medium.Medium
        Optical properties.
    photons : int
        Histories :math:`N`.
    seed : int
        Seed of the scattering lengths.

    Returns
    -------
    list of dict
        ``rho_m``, ``z_m``, ``radius_m``, ``expected``, ``mc``, ``sigma``,
        ``hit_histories``, ``analytic_clock_ns`` (:math:`l/v`, or ``None``
        without a hit).

    Example
    -------
    >>> rows = sphere_controls(synthetic_medium(), 1000, seed=1)
    >>> len(rows), rows[1]["rho_m"] / rows[1]["radius_m"], rows[2]["expected"]
    (9, 0.99, 0.0)
    """
    rng = np.random.default_rng(seed)
    radius = SPHERE_RADIUS_M
    # first scattering length: exponential with the mean 1/mu_s; never for mu_s = 0
    if medium.scattering_per_m:
        first_scatter = rng.exponential(1/medium.scattering_per_m, photons)
    else:
        first_scatter = np.full(photons, np.inf)
    rows = []
    for z in SPHERE_Z_M:
        for rho in (0., radius*.99, radius*1.01):
            expected = sphere_ballistic_probability(medium, [rho, 0., z], radius)
            # Independent elementary ray geometry, rather than calling the
            # sphere intersection implementation under test a second time.
            entry = z-np.sqrt(radius*radius-rho*rho) if rho < radius and z > 0 else np.inf
            hits = first_scatter > entry
            p = hits.mean()
            absorption = np.exp(-medium.absorption_per_m*entry)
            value = p*absorption
            sigma = absorption*np.sqrt(p*(1-p)/(photons-1))
            rows.append(dict(rho_m=rho, z_m=z, radius_m=radius, expected=expected,
                             mc=float(value), sigma=float(sigma), hit_histories=int(hits.sum()),
                             analytic_clock_ns=(float(entry/medium.speed_m_per_ns)
                                                if np.isfinite(entry) else None)))
    return rows


# ---------------------------------------------------------------------------
# Step 12: time
# ---------------------------------------------------------------------------

def histogram_spectrum(omega_per_ns: np.ndarray, bins: np.ndarray, centres_ns: np.ndarray) -> np.ndarray:
    r"""Fourier transform of a time histogram, :math:`U(\omega) = \sum_t u_t\,e^{i\omega t_t}` (step 12).

    Parameters
    ----------
    omega_per_ns : (W,) array
        Frequencies, rad/ns.
    bins : (T, 3) array
        Content :math:`u_t` of the bins, by order.
    centres_ns : (T,) array
        Bin centres :math:`t_t`, ns.

    Returns
    -------
    (W, 3) complex array

    Example
    -------
    One bin at 10 ns: :math:`U = e^{10 i\omega}`.

    >>> histogram_spectrum(np.array([0.0, 0.1]), np.array([[1.0, 0.0, 0.0]]), np.array([10.0]))[:, 0].round(6)
    array([1.      +0.j      , 0.540302+0.841471j])
    """
    return np.einsum('to,wt->wo', bins, np.exp(1j*omega_per_ns[:, None]*centres_ns))


def _bin_edges(start_ns: float, stop_ns: float, width_ns: float) -> np.ndarray:
    """Bin edges from ``start_ns`` to ``stop_ns`` inclusive in steps of ``width_ns``.

    Example
    -------
    >>> _bin_edges(0.0, 1.0, 0.5).tolist()
    [0.0, 0.5, 1.0]
    """
    return np.arange(start_ns, stop_ns+width_ns/10, width_ns)


def _view_bins(omega_per_ns: np.ndarray, spectrum: np.ndarray, view_edges_ns: np.ndarray) -> np.ndarray:
    """Time bins of each order from its spectrum (:func:`lighthit.readout.inverse_bins`): (B, 3) array.

    ``spectrum`` is ``(W, 1, 3)``: frequency, the one cell, order.
    """
    return np.stack([inverse_bins(omega_per_ns, spectrum[:, :, order], view_edges_ns)[0]
                     for order in range(3)], axis=-1)


def time_comparison(output: Path, medium: Medium, profile: ExperimentProfile, seed: int, resume: bool,
                    note: Callable) -> tuple[dict, float]:
    r"""The arrival times in one cell: RTE through the frequency grid against the Monte Carlo histogram (step 12).

    1. RTE of the cell :data:`TIME_CELL` on the frequency grid of the profile.
    2. Monte Carlo of the same cell with a histogram of 0.5 ns bins from 0 to
       1000 ns.
    3. Spectrum of the mean histogram (:func:`histogram_spectrum`), and of
       the histogram with its bins merged in pairs.
    4. Both spectra and the RTE spectrum are turned into bins of 5 ns from 90
       to 500 ns (:func:`lighthit.readout.inverse_bins`); the RTE also on
       every second frequency and on the lower half of the grid. The window
       starts before the first possible arrival :math:`r_{min}/v`.
    5. Differences as normalised :math:`L_1` distances,
       :math:`\sum|x - y|/\sum|y|`.

    The Monte Carlo passed through the same finite frequency grid
    (``filtered_mc_bins``) differs from its raw histogram only by the effect
    of the Fourier transform, and from the RTE by the transport.

    Parameters
    ----------
    output : Path
        Directory of the saved arrays.
    medium : lighthit.medium.Medium
        Optical properties.
    profile : ExperimentProfile
        The profile.
    seed : int
        Seed of the run.
    resume : bool
        Reuse saved arrays.
    note : callable
        Receives progress messages.

    Returns
    -------
    report : dict
        The section ``time`` of the report.
    seconds : float
        Time of the two calculations, s.
    """
    note("Time: one regular off-axis cell")
    cell = next(c for c in profile.cells if c.label == TIME_CELL)
    grid = profile.time_omega_per_ns
    photons, batches = profile.photons_per_batch, profile.batches

    # 1. RTE on the frequency grid
    time_rte = _cached_rte(output, 'time', medium=medium, cells=[cell], omega=grid,
                           settings=profile.time_settings, radial=profile.time_radial_order,
                           polar=CELL_QUADRATURE[1], resume=resume,
                           progress=lambda i, n: note(f"Time RTE frequency {i}/{n}") if i % 16 == 0 else None)

    # 2. Monte Carlo histogram
    edges = _bin_edges(TIME_HISTOGRAM_START_NS, TIME_HISTOGRAM_STOP_NS, TIME_HISTOGRAM_BIN_NS)
    time_mc = _cached_mc(output, 'time', medium=medium, cells=[cell], omega=profile.omega_per_ns,
                         photons=max(MINIMUM_TIME_PHOTONS, photons//2),
                         batches=max(MINIMUM_CONTROL_BATCHES, batches//2),
                         seed=seed+SEED_OFFSETS['time'], resume=resume,
                         fraction=TIME_ISOTROPIC_FRACTION, edges=edges)
    mean_bins = time_mc.batch_bins.mean(0)[0]
    centres_ns = (edges[:-1]+edges[1:])/2

    # 3. spectra of the histogram and of its coarser copy
    # A fine raw histogram supplies an independent Fourier approximation;
    # coarsening it quantifies this additional numerical approximation.
    mc_spectrum = histogram_spectrum(grid, mean_bins, centres_ns)
    merged_bins = mean_bins.reshape(-1, 2, 3).sum(1)
    merged_centres_ns = centres_ns.reshape(-1, 2).mean(1)
    merged_mc_spectrum = histogram_spectrum(grid, merged_bins, merged_centres_ns)

    # 4. everything in the same time bins
    view_edges = _bin_edges(TIME_VIEW_START_NS, TIME_VIEW_STOP_NS, TIME_VIEW_BIN_NS)
    locations = np.searchsorted(edges, view_edges)
    raw_view = np.stack([time_mc.batch_bins[:, 0, a:b].sum(1)
                         for a, b in zip(locations[:-1], locations[1:])], axis=1)
    raw_view_mean = raw_view.mean(0)
    raw_view_error = raw_view.std(0, ddof=1)/np.sqrt(len(raw_view))
    rte_bins = _view_bins(grid, time_rte.components, view_edges)
    filtered_mc_bins = _view_bins(grid, mc_spectrum[:, None, :], view_edges)
    filtered_merged_mc_bins = _view_bins(grid, merged_mc_spectrum[:, None, :], view_edges)
    rte_bins_double_step = _view_bins(grid[::2], time_rte.components[::2], view_edges)
    half = (len(grid)+1)//2
    rte_bins_half_cutoff = _view_bins(grid[:half], time_rte.components[:half], view_edges)

    # 5. normalised L1 differences
    norm = max(abs(rte_bins).sum(), TINY)
    report = dict(
        cell=cell.label, period_ns=float(2*np.pi/(grid[1]-grid[0])),
        omega_max_per_ns=float(grid[-1]), frequencies=len(grid),
        settings=asdict(profile.time_settings),
        window_fraction=float(mean_bins.sum()/time_mc.components[0, 0].real.sum()),
        rte_filtered_mc_l1=float(abs(rte_bins-filtered_mc_bins).sum()/norm),
        raw_filtered_mc_l1=float(abs(raw_view_mean-filtered_mc_bins).sum()
                                 / max(abs(raw_view_mean).sum(), TINY)),
        histogram_fourier_l1_change=float(abs(filtered_mc_bins-filtered_merged_mc_bins).sum()
                                          / max(abs(filtered_mc_bins).sum(), TINY)),
        frequency_grid_l1_change=float(abs(rte_bins_double_step-rte_bins).sum()/norm),
        half_cutoff_l1_change=float(abs(rte_bins_half_cutoff-rte_bins).sum()/norm),
        causal_front_ns=float(cell.r_min_m/medium.speed_m_per_ns),
        histogram_edges_ns=edges.tolist(), raw_mc_bins=mean_bins.tolist(),
        view_edges_ns=view_edges.tolist(), raw_mc_view=raw_view_mean.tolist(),
        raw_mc_view_se=raw_view_error.tolist(),
        rte_bins=rte_bins.tolist(), filtered_mc_bins=filtered_mc_bins.tolist())
    return report, time_rte.diagnostics['seconds']+time_mc.diagnostics['seconds']


# ---------------------------------------------------------------------------
# Step 13: the files
# ---------------------------------------------------------------------------

def _markdown(report: dict) -> str:
    """The text of ``REPORT.md``: the comparison table, the checks and how to read them.

    The main tolerance is quoted from ``target_relative_error`` of the
    report, the target the rows were judged against.
    """
    lines = ["# Направленный фотон: RTE, аналитика и независимый МК", "",
             "Источник — один фотон в начале координат, направление +z. "
             "В таблице измеряется объёмно усреднённая скалярная флюенсность [м⁻²]. "
             "Все повторные проходы через ячейку учитываются. Это не вероятность первого входа в OM.", "",
             f"Профиль: `{report['profile']}`. Фотонов: {report['mc']['photons']}. "
             f"Среда: μa={report['medium']['absorption_per_m']:g} м⁻¹, "
             f"μs={report['medium']['scattering_per_m']:g} м⁻¹, g={report['medium']['g']:g}.", "",
             "SE — максимум заранее выбранных оценок по независимым блокам и полным "
             "историям. Статусы различают согласие, недостаток историй/статистики, "
             "чувствительность к разрешению и расхождение. 3 SE — диагностический "
             "критерий одной строки, не одновременная гарантия всех строк. "
             "Наблюдаемый разброс RTE при уточнении не является строгой границей ошибки. "
             f"Сравнение использует заранее заданный профиль `{report['comparison_reference']}`. "
             "Чувствительность грубых профилей хранится отдельно.", "",
             "| Ячейка | Порядок | RTE | МК ± SE | N_eff | Pull | Статус |",
             "|---|---|---:|---:|---:|---:|---|"]
    for row in report['comparisons']:
        pull = f"{row['pull']:.2f}" if row['pull'] is not None else "—"
        lines.append(f"| {row['cell']} | {row['order']} | {row['rte']:.5g} | "
                     f"{row['mc']:.5g} ± {row['se_used']:.2g} | {row['effective_histories']:.0f} | {pull} | {row['status']} |")
    lines += ["", "## Нормировка по всему пространству", "",
              "Аналитические спектры: Q0=1/d, Q1=μs/d², Q≥2=μs²/(a d²), "
              "где a=μa−iω/v, d=μa+μs−iω/v. Сумма=1/a. "
              "Нормировка проверяет также частотную фазу и разделение порядков.", "",
              f"Максимальный нормированный остаток МК: {report['global_check']['maximum_pull']:.3g} SE. "
              f"Ошибка RTE при k=0: {report['global_check']['rte_zero_k_relative_error']:.3g} относительно. "
              "Независимая χ-квадратура Q1 в регулярных точках отличается максимум на "
              f"{max(abs(x['relative_difference']) for x in report['first_order_independent_quadrature']):.3g} относительно.", "",
              "## Разрешение", "",
              "| Расчёт | L рассеяния | J пространства | k_max [м⁻¹] | Δk панели | Время [с] |",
              "|---|---:|---:|---:|---:|---:|"]
    for label, row in report['rte_runs'].items():
        settings = row['settings']
        lines.append(f"| {label} | {settings['scattering_degree']} | {settings['spatial_degree']} | "
                     f"{settings['k_max_per_m']:g} | {settings['k_panel_per_m']:g} | {row['seconds']:.2f} |")
    lines += ["", "## Как читать результат", "",
              "- Полярная шапка включает баллистическую ось: Q0 конечен после усреднения. "
              "На математической оси точечные ответы являются распределениями/сингулярностями.",
              "- Вне оси Q0 строго ноль. Уменьшение ячейки проверяет переход к регулярной точке; "
              "шапка, сжимающаяся к оси, регулярного точечного предела не имеет.",
              "- `rte-cell-refinement.npz` и `point-centres.npz` разделяют усреднение по объёму "
              "и ошибку решения при фиксированном разрешении.",
              "- `mc-physical-hg.npz`, `mc-analog.npz` и `mc-roulette.npz` проверяют "
              "альтернативные несмещённые оценки; их статистика может быть ограничена.",
              "- Никакие заряды и временные бины не обрезаются и не перенормируются.",
              "- Для Q0 конечной сферы отдельно проверяется вероятность первого входа "
              "(без чувствительности, эффективность=1), единицы — безразмерные."]
    lines += ["", "## Дополнительные оценки МК", "",
              "Это проверки альтернативных оценок и предельных случаев. Их меньшая "
              f"статистика не обязана обеспечивать основной допуск {100*report['target_relative_error']:g}%.", "",
              "| Контроль | Максимальный модуль pull | Максимальная относительная SE |",
              "|---|---:|---:|"]
    for name, check in report['control_checks'].items():
        lines.append(f"| {name} | {check['maximum_pull']:.3g} | "
                     f"{100*check['maximum_relative_standard_error']:.2f}% |")
    if 'time' in report:
        time = report['time']
        lines += ["", "## Время", "",
                  f"Ячейка `{time['cell']}`, период частотной сетки {time['period_ns']:.1f} нс. "
                  "Сравниваются исходная гистограмма МК, её восстановление на той же "
                  "конечной частотной сетке и RTE. Отличие первых двух измеряет "
                  "эффект преобразования Фурье, не транспортной модели.",
                  f"Гистограмма покрывает {100*time['window_fraction']:.4f}% измеренного "
                  "МК-заряда. Контроль дополнительного укрупнения гистограммы: "
                  f"{time['histogram_fourier_l1_change']:.3g} по нормированной L1. "
                  f"Шаг частоты вдвое крупнее: {time['frequency_grid_l1_change']:.3g}; "
                  f"изменение верхнего среза вдвое: {time['half_cutoff_l1_change']:.3g}. "
                  f"L1 RTE против МК на одинаковой частотной сетке: {time['rte_filtered_mc_l1']:.3g}; "
                  f"МК до/после частотного ограничения: {time['raw_filtered_mc_l1']:.3g}. "
                  "Это самостоятельные диагностики Фурье; статус таблицы зарядов не означает "
                  "доказанной точности неограниченного временного спектра."]
    lines += ["", "Полные настройки, семена, численные данные и ошибки: `report.json`, "
              "`comparison.csv` и сохранённые массивы NPZ. Графики: `charge.png`, "
              "`geometry.png`, `convergence.png` и, если выбран временной контроль, `time.png`.", ""]
    return "\n".join(lines)


def write_report(output: Path, report: dict) -> None:
    """Write ``report.json``, ``comparison.csv`` (the rows of step 7) and ``REPORT.md`` (step 13)."""
    rows = report['comparisons']
    (output/'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    with (output/'comparison.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output/'REPORT.md').write_text(_markdown(report))


# ---------------------------------------------------------------------------
# Step 8 and the assembly of the report
# ---------------------------------------------------------------------------

def control_checks(controls: dict[str, BeamMCResult], control_rte: dict[str, BeamRTEResult],
                   reference: BeamRTEResult) -> dict[str, dict]:
    """:func:`control_check` of every control against its expected cell averages (step 8).

    A control with its own RTE (the two limits) is compared with it. The
    estimator controls are compared with the reference RTE of the profile at
    :math:`\\omega = 0`, on the cells they share with it, selected by label.
    """
    zero = int(np.flatnonzero(reference.omega_per_ns == 0.)[0])
    reference_index = {cell.label: ic for ic, cell in enumerate(reference.cells)}
    checks = {}
    for name, sample in controls.items():
        if name in control_rte:
            expected = control_rte[name].components[0].real
        else:
            rows = [reference_index[cell.label] for cell in sample.cells]
            expected = reference.components[zero, rows].real
        checks[name] = control_check(sample, expected)
    return checks


def _numerical_work_seconds(*, results: dict[str, BeamRTEResult], controls: dict[str, BeamMCResult],
                            mc: BeamMCResult, refined: BeamRTEResult, no_scatter: BeamMCResult,
                            point, time_seconds: float) -> float:
    """Seconds of all calculations of the run, without the files and the checks."""
    return (sum(x.diagnostics['seconds'] for x in results.values())
            + sum(x.diagnostics['seconds'] for x in controls.values())
            + mc.diagnostics['seconds'] + refined.diagnostics['seconds']
            + no_scatter.diagnostics['seconds'] + point.timings_s['total'] + time_seconds)


def _control_mc_report(controls: dict[str, BeamMCResult], control_rte: dict[str, BeamRTEResult]) -> dict:
    """The section ``control_mc`` of the report: every control with its errors and its RTE."""
    return {name: dict(diagnostics=x.diagnostics,
                       global_measured=_complex(x.batch_global.mean(0)),
                       cells=[asdict(c) for c in x.cells],
                       components=_complex(x.components),
                       standard_error=x.standard_error().tolist(),
                       history_standard_error=x.history_standard_error().tolist(),
                       rte=_complex(control_rte[name].components) if name in control_rte else None)
            for name, x in controls.items()}


# ---------------------------------------------------------------------------
# The experiment
# ---------------------------------------------------------------------------

def run_experiment(output: str | Path, *, profile: str = "quick", medium: Medium | None = None, photons_per_batch: int | None = None,
                   batches: int | None = None, seed: int = 78123, target_relative_error: float = .03,
                   resume: bool = False, time_check: bool | None = None,
                   progress: Callable[[str], None] | None = print) -> dict:
    r"""Run predeclared controls and save a self-contained numerical experiment.

    The thirteen steps of the module docstring: the Monte Carlo and the RTE
    of one directed photon on the same cells, the comparison
    :math:`\text{pull} = (\bar\Phi^{RTE} - \bar\Phi^{MC})/\sigma` by order of
    scattering, and the controls of both calculations.

    Parameters
    ----------
    output : path
        Directory of the results; created if missing.
    profile : {"quick", "full"}
        Quick: 60000 histories, shells at 30 and 125 m, four resolutions of
        the RTE. Full: 1.6 million histories, shells at 10, 30 and 125 m, ten
        resolutions, two more limits and the time check.
    medium : lighthit.medium.Medium, optional
        The water; the synthetic medium by default.
    photons_per_batch, batches : int, optional
        Statistics of the main Monte Carlo in place of those of the profile.
    seed : int
        Seed of the main Monte Carlo; the controls use fixed offsets from it
        (:data:`SEED_OFFSETS`). The default is an arbitrary fixed number.
    target_relative_error : float
        Relative accuracy :math:`\varepsilon` asked of a row
        (:func:`row_status`).
    resume : bool
        Reuse the saved arrays of a previous run with the same inputs and
        code.
    time_check : bool, optional
        Run step 12; by default in the full profile only.
    progress : callable, optional
        Receives one line of text per stage; ``None`` for silence.

    Returns
    -------
    dict
        The report, as written to ``report.json``: the settings, the rows of
        the comparison (``comparisons``), their count by status
        (``status_counts``) and the sections of the checks.

    Raises
    ------
    ValueError
        Unknown profile or a target that is not positive.

    Example
    -------
    The run takes from seconds to minutes and writes files::

        report = run_experiment("results/pencil-quick", profile="quick")
        report["status_counts"]
    """
    if not np.isfinite(target_relative_error) or target_relative_error <= 0:
        raise ValueError("target_relative_error must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    medium = medium or synthetic_medium()
    began = perf_counter()

    def note(value):
        if progress is not None:
            progress(value)

    # 1. the profile (it also checks the name)
    experiment = experiment_profile(profile, photons_per_batch=photons_per_batch, batches=batches)
    cells, omega, base = experiment.cells, experiment.omega_per_ns, experiment.baseline
    photons, batches = experiment.photons_per_batch, experiment.batches

    # 2. Monte Carlo of the directed photon
    note("Monte Carlo: directed source, independent batches")
    mc = _cached_mc(output, 'main', medium=medium, cells=cells, omega=omega, photons=photons,
                    batches=batches, seed=seed, resume=resume, fraction=experiment.isotropic_fraction,
                    progress=lambda i, n: note(f"MC batch {i}/{n}") if i == n or i % 4 == 0 else None)

    # 3. RTE at every resolution
    results = _rte_runs(output, medium, experiment, resume, note)

    # 4. the point limit: smaller cells and the cell centres
    note("Finite-cell versus regular point limit")
    radial, polar = CELL_QUADRATURE
    refined = _cached_rte(output, 'cell-refinement', medium=medium,
                          cells=tuple(c.refined(.5) for c in cells), omega=omega,
                          settings=base, radial=radial, polar=polar, resume=resume)
    # The point output is diagnostic: it must not replace the cell average
    # when comparing with volume-track-length Monte Carlo.
    point = PointGreenSolver(medium, base, angular_backend='numba').solve(
        omega, np.array([c.centre_m for c in cells]))
    point.save(output/'point-centres.npz')

    # 5. no scattering: the attenuated ray
    zero_medium = replace(medium, scattering_per_m=0.)
    no_scatter = _cached_mc(output, 'no-scattering', medium=zero_medium, cells=cells, omega=omega,
                            photons=NO_SCATTERING_PHOTONS, batches=NO_SCATTERING_BATCHES,
                            seed=seed+SEED_OFFSETS['no_scattering'], resume=resume)
    attenuated_ray = cell_spectra(zero_medium, cells, omega).components
    ballistic_error = float(np.max(abs(no_scatter.components-attenuated_ray)))

    # 6. other estimators and limits
    note("Controls: analog absorption, HG proposal and roulette")
    controls, control_rte = _control_runs(output, medium, experiment, seed, resume, note)

    # 7. the comparison by cell and order
    reference = results[experiment.comparison_reference]
    refinements = [results[k] for k in experiment.fine_runs] if experiment.fine_runs else list(results.values())
    rows = compare_orders(cells, reference, mc, refinements, target_relative_error,
                          coarse_refinements=list(results.values()))

    # 8. checks of the other estimators
    checks = control_checks(controls, control_rte, reference)

    # 9. the whole of space
    whole_space = global_check(medium, mc, base.scattering_degree)

    # 10. order 1 by another quadrature
    order1 = first_order_checks(cells, medium, point.components[0, :, 1].real)

    # 11. first entry into a sphere
    spheres = sphere_controls(medium, max(MINIMUM_SPHERE_PHOTONS, photons*batches),
                              seed+SEED_OFFSETS['sphere'])

    # 12. time
    time_seconds = 0.
    time_report = None
    if time_check is None:
        time_check = profile == "full"
    if time_check:
        time_report, time_seconds = time_comparison(output, medium, experiment, seed, resume, note)

    # 13. the report and the files
    report = dict(
        profile=profile, medium=asdict(medium), cells=[asdict(c) for c in cells],
        omega_per_ns=omega.tolist(), package_version=__version__, code_sha256=_code_hash(),
        machine=dict(platform=platform.platform(), numpy=np.__version__),
        mc=mc.diagnostics, seed=seed, batches=batches, photons_per_batch=photons,
        target_relative_error=target_relative_error, comparisons=rows,
        comparison_reference=experiment.comparison_reference,
        global_check=whole_space, first_order_independent_quadrature=order1,
        no_scattering_maximum_absolute_error=ballistic_error, sphere_controls=spheres,
        rte_runs={name: dict(settings=asdict(x.settings), seconds=x.diagnostics['seconds'],
                             components=_complex(x.components)) for name, x in results.items()},
        cell_refinement=_complex(refined.components), point_centres=_complex(point.components),
        control_checks=checks, control_mc=_control_mc_report(controls, control_rte))
    if time_report is not None:
        report['time'] = time_report
    report['seconds'] = perf_counter()-began
    report['numerical_work_seconds'] = _numerical_work_seconds(
        results=results, controls=controls, mc=mc, refined=refined, no_scatter=no_scatter,
        point=point, time_seconds=time_seconds)
    report['status_counts'] = {label: sum(r['status'] == label for r in rows) for label in STATUSES}
    write_report(output, report)
    note(f"Finished: {report['status_counts']}")
    return report
