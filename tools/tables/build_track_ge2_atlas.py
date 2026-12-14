#!/usr/bin/env python3
r"""Build event-independent beta=1 >=2 finite-track optical response rows.

The optical input is a serialized model or an installed optical provider,
together with existing directional RTE splines. The segment geometry uses
a generic straight source and test receivers. Saved events are unnecessary.

Why
---
Integrate multiple-scattering spectra along a finite straight track. The
light scattered two and more times (order :math:`\ge 2`, "GE2") that an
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
                               NM_PER_M``: :math:`c_0`
                               per metre of a real track
:math:`S(\omega)`              spectrum of a piece at the  pe
                               OM
:math:`q,\ b_m`                its charge :math:`S(0)`     pe
                               and its time bins
:math:`N_r`                    ``normalization`` of a row  pe
=============================  ==========================  =========

rho is impact radius and omega is angular frequency. The source clock
for beta=1 advances by the inverse vacuum light speed per metre.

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
   and stationary rows in the GE2 atlas with their manifest.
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
   (:func:`front_slope_ns_per_m`). With the scale
   :math:`q_{\rm bright}` = ``--bright-charge-pe`` the errors are

   .. math::
       \epsilon_q = \frac{|q - q_{\rm ref}|}{\max(|q_{\rm ref}|, q_{\rm bright})},
       \qquad
       \epsilon_b = \frac{\sum_m |b_m - b_{{\rm ref},m}|}
                         {\max(\sum_m |b_{{\rm ref},m}|, q_{\rm bright})},

   and an interval passes when both are within ``--tolerance``
   (:func:`cut_errors`). Add nodes where front or charge accuracy fails, and
   repeat.
4. **Publish** (:meth:`_AtlasBuild.finish`): the checksums of the full and
   stationary rows, the manifest and ``report.json``.

See the table builders README for reference-machine timings.
"""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter, process_time, thread_time
from typing import NamedTuple

import numba
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline

import lighthit as lh
from _atomic import publish, report_line, savez
from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.ge2_kernel_store import Ge2KernelStore
from lighthit.muon.track_ge2_atlas import DiskTrackGe2Atlas, row_normalization, track_ge2_optics_metadata
from lighthit.muon.track_ge2_primitive import (
    ASINH_STEP, MAX_PANEL_M, MONOMIALS, SegmentPrimitive, build_track_ge2_orientation_row,
    cone_point_evaluator, orientation_basis_looks, track_ge2_axial_edges)
from lighthit.readout import inverse_bins
from lighthit.receiver import SphereSurface
from lighthit.receiver_vertex import ReceiverVertexConfig

#: Largest frequency of the pack, 1/ns, and the number of nodes of the full
#: frequency axis: the stored spectrum of the routes is
#: ``lighthit.shower.api.FREQUENCIES_PER_NS = linspace(0, 1.2, 65)``.
OMEGA_MAX_PER_NS = 1.2
FULL_FREQUENCY_NODES = 65

#: Henyey-Greenstein asymmetry given to the medium of an installed optical
#: provider, which does not supply one. Its origin is open.
PROVIDER_G = .9

#: Highest acceptance degree the atlas represents: its rows hold the
#: ``MONOMIALS`` = 10 monomials :math:`n_x^i n_z^j`, :math:`i + j \le 3`
#: (``lighthit.muon.track_ge2_primitive``), which span the looks of an
#: acceptance of degree 3.
MAX_ACCEPTANCE_DEGREE = 3

#: Frank-Tamm prefactor :math:`K = 2\pi\alpha\cdot 10^9`, nm/m, with
#: :math:`1/\alpha = 137.035999084` as this builder writes it: :math:`c_0`
#: per metre of a real track, so the checks are in photoelectrons. It
#: differs from ``lighthit.constants.FRANK_TAMM_PREFACTOR_NM_PER_M`` in the
#: twelfth digit (see ``build_first_beta_charge``) and is kept so that the
#: validation records do not change.
FRANK_TAMM_PREFACTOR_NM_PER_M = 2 * np.pi / 137.035999084 * 1e9

#: Default impact radii, m: from just inside the lower end to just inside
#: the upper end of the radial window (3, 300) m of the kernel
#: (``lighthit.transport.KernelConfig.radial_range_m``). The spacing is a
#: choice of the build, open (README, "Open numerical choices").
DEFAULT_NODES_M = (3.01, 5, 8, 12, 18, 25, 35, 50, 70, 100, 150, 220, 299)


@dataclass(frozen=True)
class ValidationSettings:
    r"""How a midpoint is compared with direct quadrature (step 3).

    The values are the ones the delivered atlas was checked with; their
    justification is open (README, "Open numerical choices") unless a
    source is named.

    Attributes
    ----------
    output_frequencies : int
        Number of frequencies the spectra are interpolated to before the
        time bins are formed: the length of the readout grid of the
        kernel, ``lighthit.transport.KernelConfig.omega_per_ns``,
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
    output_frequencies: int = 321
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
#: all scattered backward, so it is judged by an absolute bound
#: (``--backward-absolute-pe``) and reported as ``backward_passed``.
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


def validation_cuts(rho: float, reach: float) -> np.ndarray:
    r"""The five pieces :math:`[u_e, u_s]` of the midpoint check, as rows :math:`(u_s, u_e)` (step 3).

    In the order of ``CUT_NAMES``:

    * the whole track inside the radial window, :math:`|u| \le` ``reach``;
    * :math:`|u| \le \rho`, through the closest point;
    * :math:`u \in [0.5\rho, 1.5\rho]`, before the OM;
    * :math:`u \in [0.9\rho, 1.1\rho]`, a narrow piece before the OM;
    * :math:`u \in [-1.5\rho, -0.5\rho]`, behind the OM.

    The factors are choices of the check, open.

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


# ---------------------------------------------------------------------------
# Step 1: optics
# ---------------------------------------------------------------------------

class PreparedOptics(NamedTuple):
    """Model kernel, matching directional coefficients, and their optical contract.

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
    """

    kernel: "lh.TransportKernel"
    bundle: dict
    metadata: dict


def provider_acceptance(parameters: np.ndarray):
    r"""Angular acceptance of the installed provider, :math:`a(x) = \max(\sum_k p_k (-x)^k, 0)`.

    :math:`x` is the cosine that LightHit passes to an acceptance and
    :math:`p_k` are the angular parameters of the provider, whose polynomial
    is evaluated at :math:`-x`. Negative values are set to zero.

    Examples
    --------
    >>> provider_acceptance(np.array([0.5, 0.5]))(np.array([-1.0, 0.0, 1.0])).tolist()
    [1.0, 0.5, 0.0]
    """
    def angular(x):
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
        np.asarray(water.wavelength), np.asarray(water.absorption_inv_length),
        np.asarray(water.scattering_inv_length), np.asarray(water.phase_refraction_index),
        np.asarray(water.group_refraction_index), g=PROVIDER_G, provenance='installed optical provider only')

    def efficiency(wavelength_nm):
        return OpticalModule.efficiency(wavelength_nm) * OpticalModule.transmission_gel_glass(wavelength_nm)

    detector = lh.DetectorArray(
        np.zeros((1, 3)), np.array([[0., 0., 1.]]), np.pi * OpticalModule.radius**2,
        provider_acceptance(np.asarray(OpticalModule.angular_parameters, float)), efficiency)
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
            surface.radii(len(kernel.detector)), boundary['radius_m'], rtol=1e-12, atol=0)
        if not same_glass:
            raise ValueError('model glass differs from prepared bank')
    detector = replace(kernel.detector.subset(np.array([0])), receiver_surface=SphereSurface(boundary['radius_m']))
    config = replace(
        kernel.config, cache_directory=cache, wavelength_nodes=len(cache_names),
        receiver_vertex=ReceiverVertexConfig(**boundary['numerics']),
        scattering_degree=settings['scattering_degree'], source_degree=settings['spatial_degree'],
        k_max_per_m=settings['k_max_per_m'], k_panel_per_m=settings['k_panel_per_m'],
        k_order=settings['k_order'], acceptance_degree=bundle['acceptance_degree'],
        radial_range_m=(float(radii_m[0]), float(radii_m[-1])), radial_nodes=len(radii_m))
    rebuilt = lh.TransportKernel(kernel.medium, detector, config)
    if not rebuilt.bundle_matches(bundle):
        raise ValueError('bank source/receiver contract differs')
    return rebuilt


def check_cached_medium(cache: Path, cache_names: tuple, metadata: dict) -> None:
    """Check that the directional tables were solved for the water of the kernel.

    The wavelengths must be equal; absorption, scattering and group index
    must agree to a relative 1e-12 and the asymmetry to an absolute 1e-14
    (roundoff of a value stored as JSON text and read back).
    """
    recorded = [directional_metadata(cache, name)['medium'] for name in cache_names]
    wavelengths = np.array([medium['wavelength_nm'] for medium in recorded])
    if not np.array_equal(wavelengths, np.asarray(metadata['wavelength_nm'])):
        raise ValueError('cached wavelength mismatch')
    for field in ('absorption_per_m', 'scattering_per_m', 'group_index'):
        if not np.allclose([medium[field] for medium in recorded], metadata[field], rtol=1e-12, atol=0):
            raise ValueError('cached optical coefficients mismatch: ' + field)
    if not np.allclose([medium['g'] for medium in recorded], metadata['g'], rtol=0, atol=1e-14):
        raise ValueError('HG mismatch')


def load_optics(
    pack: Path, cache: Path, model_path: Path | None = None, *, frequency_nodes: int = FULL_FREQUENCY_NODES,
) -> PreparedOptics:
    """Pair the model's optics with a directional bank on its recorded grid.

    Parameters
    ----------
    pack, cache : pathlib.Path
        Packed GE2 tensors and the directional files that define their bands.
    model_path : pathlib.Path, optional
        Serialized optical model. If omitted, use the installed optical provider.
    frequency_nodes : int
        Select the matching frequency axis. The stationary pack uses one node;
        the time-dependent pack uses the full frequency axis.

    Returns
    -------
    PreparedOptics
        Single-receiver kernel, the pack entry it can evaluate, and a contract
        containing the verified optical coefficients and radial window.
    """
    config = lh.KernelConfig(omega_per_ns=np.linspace(0, OMEGA_MAX_PER_NS, frequency_nodes),
                             cache_policy='require')
    kernel = lh.load_model(model_path).kernel(config) if model_path is not None else provider_kernel(config)
    store = Ge2KernelStore.load(pack)
    # The key of a bundle is (names of the directional tables, source degree, frequency indices).
    matching = [(key, bundle) for key, bundle in store.bundles.items()
                if len(bundle['omega']) == frequency_nodes]
    if not matching:
        raise ValueError(f'pack has no bundle with {frequency_nodes} frequency nodes')
    key, bundle = matching[0]
    cache_names = key[0]
    if bundle.get('receiver_contract'):
        kernel = kernel_on_bank_contract(kernel, bundle=bundle, cache=cache, cache_names=cache_names,
                                         model_given=model_path is not None)
    metadata = track_ge2_optics_metadata(kernel)
    check_cached_medium(cache, cache_names, metadata)
    if kernel.acceptance()['degree'] > MAX_ACCEPTANCE_DEGREE:
        raise ValueError('ten-component atlas requires acceptance degree<=3')
    metadata.update(
        cache_keys=list(cache_names), source_degree=int(bundle['degree']),
        acceptance_degree=int(bundle['acceptance_degree']),
        radius_window_m=np.exp(bundle['log_r'][[0, -1]]).tolist(),
        normalization='positive orientation-average local-infinite-track charge; fallback absolute channel norm',
        physical_limitations=[
            f'{len(cache_names)} Gauss-Legendre wavelength nodes of the RTE cache (the kernel quadrature)',
            'same finite angular/frequency RTE approximation; no new independent transport solver',
            'local radial cutoff300m is not a bound on omitted physical light',
            'fixed beta=1 and clock1/c; nonrelativistic sources need direct fallback'],
        source_dependency='none: water and OM response only',
        interpolation_phase='individual cumulative endpoint causal front, with scaled u/rho',
        runtime_source_guard='beta=1 reference; near-beta1 clock mismatch needs explicit bound/fallback')
    return PreparedOptics(kernel=kernel, bundle=bundle, metadata=metadata)


# ---------------------------------------------------------------------------
# The build
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> None:
    """Build, check, and publish an order >=2 finite-track atlas."""
    parser = _argument_parser()
    args = parser.parse_args(argv)
    _check_workers(parser, args)

    # 1. Read the directional bank and fix the radial and frequency domains.
    optics = load_optics(args.pack, args.cache, args.model)
    atlas = _open_atlas(args, optics.bundle, optics.metadata)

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


def _open_atlas(args: argparse.Namespace, bundle: dict, metadata: dict) -> "_AtlasBuild":
    """Open the manifest of the output directory, or start one.

    An existing manifest must have the optics fingerprint of this build;
    its rows are kept and its status returns to ``building``.
    """
    omega = bundle['omega']
    clock_ns_per_m = metadata['clock_ns_per_m']
    # One node stands for the spectrum: the middle node of the wavelength rule.
    group_index = metadata['group_index'][len(metadata['group_index']) // 2]
    front_ns_per_m = front_slope_ns_per_m(group_index, clock_ns_per_m)
    evaluator_optics = {key: metadata[key] for key in [
        'alpha', 'wavelength_nm', 'wavelength_weight_nm', 'phase_index', 'efficiency', 'effective_area_m2',
        'beta']}
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / 'rows').mkdir(exist_ok=True)
    (args.output / 'references').mkdir(exist_ok=True)
    manifest_path = args.output / 'manifest.json'
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest['metadata']['optics_fingerprint'] != metadata['optics_fingerprint']:
            raise ValueError('resume optics mismatch')
        rows = {float(item['impact_m']): item for item in manifest['rows']}
        manifest['status'] = 'building'
        manifest['metadata'] = metadata
    else:
        rows = {}
        manifest = dict(schema='lighthit/track-ge2-disk-atlas/1', status='building', metadata=metadata,
                        omega_per_ns=omega.tolist(), front_ns_per_m=front_ns_per_m, rows=[], validation=[])
    return _AtlasBuild(
        args=args, bundle=bundle, metadata=metadata, omega=omega, clock_ns_per_m=clock_ns_per_m,
        radius_max_m=metadata['radius_window_m'][1], front_ns_per_m=front_ns_per_m,
        output_omega=np.linspace(0, omega[-1], VALIDATION.output_frequencies),
        time_edges_ns=np.arange(*VALIDATION.time_edges_ns), looks=np.array(VALIDATION.looks),
        evaluator_optics=evaluator_optics, manifest_path=manifest_path, manifest=manifest, rows=rows,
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
    args : argparse.Namespace
        Command line.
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
    args: argparse.Namespace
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

    def _point_response(self, rho: float, look: np.ndarray):
        r"""The point response :math:`g(u, \omega)` of the cone at ``rho`` for the given looks."""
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
        pending = [float(rho) for rho in sorted(set(self.args.nodes)) if float(rho) not in self.rows]
        if self.args.workers == 1:
            for rho in pending:
                self._build(rho)
        elif pending:
            with ThreadPoolExecutor(max_workers=min(self.args.workers, len(pending))) as pool:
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
            order=self.args.order, clock_ns_per_m=self.clock_ns_per_m)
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
        savez(self.args.output / (stem + '.npz'), edges_m=row.edges_m,
              integrated_coefficients=row.integrated_coefficients, prefix=row.prefix)
        coefficients = row.integrated_coefficients.reshape(panels, self.args.order + 1, MONOMIALS, frequencies)
        prefix = row.prefix.reshape(panels + 1, MONOMIALS, frequencies)
        savez(self.args.output / (stem + '-charge.npz'), edges_m=row.edges_m,
              integrated_coefficients=coefficients[..., 0].real.copy(), prefix=prefix[..., 0].real.copy())
        full_bytes = row.integrated_coefficients.nbytes + row.prefix.nbytes
        item = dict(
            impact_m=rho, file=stem + '.npz', charge_file=stem + '-charge.npz',
            normalization=built.normalization,
            cpu_seconds=built.cpu_seconds + thread_time() - cpu,
            wall_seconds=built.wall_seconds + perf_counter() - wall, panels=panels,
            full_bytes=full_bytes, charge_bytes=full_bytes // (2 * frequencies), order=self.args.order,
            sha256=sha256_of_file(self.args.output / (stem + '.npz')),
            charge_sha256=sha256_of_file(self.args.output / (stem + '-charge.npz')))
        self.rows[rho] = item
        self._save_manifest()
        report_line(json.dumps(dict(event='row', **item)))

    def _build(self, rho: float) -> None:
        """Build and save the row at ``rho`` unless it is present."""
        rho = float(rho)
        if rho not in self.rows:
            self._save_row(rho, self._compute(rho))

    # -- step 3: check and refine --------------------------------------------

    def _reference(self, rho: float) -> dict:
        r"""Spectra of the five pieces at ``rho`` by a finer direct quadrature (step 3).

        The panels are ``VALIDATION.reference_refinement`` times shorter
        than those of the atlas and carry ``VALIDATION.reference_order``
        Gauss-Legendre nodes. The point response is evaluated once at the
        nodes of all panels, :math:`u = u_k + h_k(\xi + 1)` with
        :math:`h_k` the half-width of panel :math:`k` and :math:`\xi` the
        Gauss nodes on :math:`[-1, 1]`; ``SegmentPrimitive.build`` of the
        same order asks for the integrand at exactly these points, so it is
        handed the stored values. The result is saved and reused.

        Returns
        -------
        dict
            ``spectra`` (looks, cuts, W), ``looks``, ``cuts``, ``rho`` and
            ``cpu_seconds``.
        """
        path = self.args.output / f'references/rho-{rho:.9f}.npz'
        if path.exists():
            with np.load(path, allow_pickle=False) as saved:
                return {key: saved[key].copy() for key in saved.files}
        cpu = process_time()
        order = VALIDATION.reference_order
        edges = track_ge2_axial_edges(rho, self.radius_max_m,
                                      max_panel_m=MAX_PANEL_M / VALIDATION.reference_refinement,
                                      asinh_step=ASINH_STEP / VALIDATION.reference_refinement)
        nodes, _ = leggauss(order)
        half = np.diff(edges) / 2
        u = (edges[:-1, None] + half[:, None] * (nodes + 1)).ravel()
        values = self._point_response(rho, self.looks)(u)
        reach = float(np.sqrt(self.radius_max_m * self.radius_max_m - rho * rho))
        cuts = validation_cuts(rho, reach)
        spectra = []
        for i in range(len(self.looks)):
            row = SegmentPrimitive.build(lambda x: values[i], edges, self.omega, order=order,
                                         clock_ns_per_m=self.clock_ns_per_m)
            spectra.append(row.segment(cuts[:, 0], cuts[:, 1], closest_time_ns=-rho * self.front_ns_per_m,
                                       coefficient0_per_m=FRANK_TAMM_PREFACTOR_NM_PER_M))
        data = dict(spectra=np.asarray(spectra), looks=self.looks, cuts=cuts, rho=np.array(rho),
                    cpu_seconds=np.array(process_time() - cpu))
        savez(path, **data)
        return data

    def _validate(self, rho: float, atlas: DiskTrackGe2Atlas) -> dict:
        r"""Compare the atlas with the reference at a held-out radius (step 3).

        For each look and piece: :func:`cut_errors`. The verdicts of the
        interval are

        * ``passed``: :math:`\max(\epsilon_q, \epsilon_b) \le` tolerance on
          every piece;
        * ``charge_passed``: :math:`\epsilon_q \le` tolerance on every piece;
        * ``front_passed``: the same as ``passed`` without the piece behind
          the OM;
        * ``backward_passed``: on the piece behind the OM the time-bin error
          is within :math:`\max(` ``--backward-absolute-pe``,
          tolerance :math:`\cdot \max(\sum_m|b_{{\rm ref},m}|, q_{\rm bright}))`.

        ``bins_l1_over_whole_track`` relates the time-bin error of a piece
        to the time bins of the whole track of the same look.
        """
        tolerance = self.args.tolerance
        bright_charge_pe = self.args.bright_charge_pe
        reference = self._reference(rho)
        details = []
        passed = True
        front_ok = True
        charge_ok = True
        back_ok = True
        for i, look in enumerate(self.looks):
            whole_bins = self._to_bins(reference['spectra'][i, 0])
            for j, (u_start_m, u_end_m) in enumerate(reference['cuts']):
                atlas_spectrum = atlas.segment(
                    rho, look, u_start_m, u_end_m, closest_time_ns=-rho * self.front_ns_per_m,
                    coefficient0_per_m=FRANK_TAMM_PREFACTOR_NM_PER_M)
                reference_spectrum = reference['spectra'][i, j]
                errors = cut_errors(
                    atlas_spectrum=atlas_spectrum, reference_spectrum=reference_spectrum,
                    atlas_bins=self._to_bins(atlas_spectrum), reference_bins=self._to_bins(reference_spectrum),
                    bright_charge_pe=bright_charge_pe)
                ok = max(errors.charge_scaled_error, errors.bins_scaled_l1) <= tolerance
                passed &= ok
                charge_ok &= errors.charge_scaled_error <= tolerance
                if j == BACKWARD_CUT:
                    backward_bound_pe = max(self.args.backward_absolute_pe,
                                            tolerance * max(errors.reference_bins_sum_pe, bright_charge_pe))
                    back_ok &= errors.bins_l1_error_pe <= backward_bound_pe
                else:
                    front_ok &= max(errors.charge_scaled_error, errors.bins_scaled_l1) <= tolerance
                whole_relative = errors.bins_l1_error_pe / max(abs(whole_bins).sum(), bright_charge_pe)
                details.append(dict(
                    orientation=i, cut=j, charge_pe=float(reference_spectrum[0].real),
                    charge_error_pe=errors.charge_error_pe, bins_l1_error_pe=errors.bins_l1_error_pe,
                    charge_scaled_error=errors.charge_scaled_error, bins_scaled_l1=errors.bins_scaled_l1,
                    bins_l1_over_whole_track=whole_relative, passed=bool(ok)))
        result = dict(
            impact_m=float(rho), passed=bool(passed), front_passed=bool(front_ok),
            charge_passed=bool(charge_ok), backward_passed=bool(back_ok),
            max_charge_scaled=max(detail['charge_scaled_error'] for detail in details),
            max_bins_scaled=max(detail['bins_scaled_l1'] for detail in details), details=details)
        report_line(json.dumps({key: value for key, value in result.items() if key != 'details'}))
        return result

    def validate_interpolation(self) -> None:
        r"""Check every interval at its geometric midpoint and add rows where it fails (step 3).

        A pass over the intervals :math:`[\rho_j, \rho_{j+1}]` checks
        :math:`\rho = \sqrt{\rho_j\rho_{j+1}}`. The midpoints whose front or
        charge verdict failed become new rows, up to ``--max-nodes`` rows in
        all, and the pass is repeated, at most ``--passes`` times.
        """
        if self.args.build_only:
            return
        for iteration in range(self.args.passes):
            nodes = np.array(sorted(self.rows))
            atlas = DiskTrackGe2Atlas(self.args.output, require_complete=False, require_validated=False)
            checks = []
            failed = []
            for low_m, high_m in zip(nodes[:-1], nodes[1:]):
                rho = float(np.sqrt(low_m * high_m))
                result = self._validate(rho, atlas)
                result.update(low_m=float(low_m), high_m=float(high_m))
                checks.append(result)
                if not result['front_passed'] or not result['charge_passed']:
                    failed.append(rho)
            self.manifest['validation'] = checks
            self.manifest['validation_settings'] = dict(
                tolerance=self.args.tolerance, bright_charge_pe=self.args.bright_charge_pe,
                meaning='relative charge/L1bins on bright cuts; absolute tolerance=tolerance*bright_charge_pe on weak cuts',
                reference='direct source quadrature same RTE cache; generic cuts,3look directions',
                iteration=iteration, backward_absolute_tolerance_pe=self.args.backward_absolute_pe,
                unsupported_region='fully backward segment u_start<=0 when interval.backward_passed isfalse',
                strict_results_retained=True, production_approved=False)
            self._save_manifest()
            if not failed or iteration + 1 >= self.args.passes:
                break
            allowance = max(0, self.args.max_nodes - len(self.rows))
            if allowance == 0:
                break
            for rho in failed[:allowance]:
                self._build(rho)

    # -- step 4: publish -----------------------------------------------------

    def finish(self) -> None:
        """Record the checksums and the measured stationary size of every row and close the manifest (step 4)."""
        for item in self.rows.values():
            for file_key, hash_key in [('file', 'sha256'), ('charge_file', 'charge_sha256')]:
                item[hash_key] = sha256_of_file(self.args.output / item[file_key])
            with np.load(self.args.output / item['charge_file']) as charge:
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
            full_disk_bytes=sum((self.args.output / row['file']).stat().st_size for row in rows),
            charge_preload_bytes=sum(row['charge_bytes'] for row in rows),
            largest3rows_ram_bytes=sum(sorted([row['full_bytes'] for row in rows], reverse=True)[:3]),
            passed_intervals=sum(check['passed'] for check in validation),
            front_passed_intervals=sum(check.get('front_passed', check['passed']) for check in validation),
            charge_passed_intervals=sum(check.get('charge_passed', check['passed']) for check in validation),
            backward_passed_intervals=sum(check.get('backward_passed', check['passed']) for check in validation),
            total_intervals=len(validation), optics_fingerprint=self.metadata['optics_fingerprint'])
        (self.args.output / 'report.json').write_text(json.dumps(report, indent=2))
        report_line(json.dumps(report, indent=2))


def sha256_of_file(path: Path) -> str:
    """SHA256 of the content of a file, as hexadecimal digits."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == '__main__':
    main()
