#!/usr/bin/env python3
r"""Optics-only lambda/beta response POD and positive cubature, with holdouts.

Why
---
Reduce the number of wavelength evaluations needed for first-scattering
charge. The order-1 charge of a piece of track sums the transport over the
nodes of the primary wavelength rule (``lighthit.muon.response_cubature``,
"Why"); charge is the target of the fit because it is the measured
bottleneck. The responses of all pieces,
radii and speeds are smooth in the wavelength, so a rule with fewer nodes and
positive weights integrates them as well. This script computes the training
responses, fits rules of several ranks and checks them on states that were
not used for the fit.

The training set contains synthetic uniform segments only: G4 events are
never training inputs. The rule is fitted to the charge; the time-bin
(waveform) check of step 5 is an independent test of the fitted rule.

Notation
--------
=============================  ==========================  =========
symbol                         code                        unit
=============================  ==========================  =========
:math:`\lambda_b,\ w_b`        ``reference.wavelength_nm``  nm, nm
                               ``reference.weight_nm``:
                               the reference rule
:math:`\rho`                   ``rho``, ``rho_m``:         m
                               impact radius
:math:`\beta`                  ``beta``                    1
:math:`u`                      position of the emitter     m
                               before the OM along the
                               track; a segment is
                               :math:`[a\rho, b\rho]`
:math:`x_c`                    ``cone_root``: the cone     1
                               point :math:`\cot\theta_c`
:math:`R_{ib}`                 ``response``: charge of     pe per nm
                               snapshot :math:`i` at
                               node :math:`b`
:math:`Q_i`                    :math:`\sum_b w_b R_{ib}`,  pe
                               the charge with the
                               reference rule
:math:`f_{ib}`                 ``features``                1/nm
:math:`x_b`                    weights of the fitted rule  nm
=============================  ==========================  =========

A snapshot is a wavelength-resolved charge for a uniform segment, one
impact radius, source speed and receiver look.

Method
------
1. **Snapshots** (:func:`snapshots`). Use the model and first-entry geometry
   to compute synthetic snapshots. A state is a radius, a speed and one of
   the four segments of :data:`SEGMENT_CUTS`, placed relative to the cone
   point

   .. math::
       \cos\theta_c = \frac{1}{\beta n}, \qquad
       x_c = \cot\theta_c = \frac{1}{\sqrt{\beta^2 n^2 - 1}},

   the position :math:`u = x_c\rho` from which the unscattered cone points
   at the OM. The charge :math:`R_{ib}` is computed at each node of the
   reference rule separately, for the three training looks.
2. **Features** (:func:`normalised_features`): each snapshot is divided by
   its charge, :math:`f_{ib} = R_{ib}/Q_i`, so near and far states weigh
   the same in the fit.
3. **Rules** (:func:`fit_rank`).
   ``lighthit.muon.response_cubature.fit_response_cubature`` fits positive
   weights to response modes: the modes are the weighted proper orthogonal
   decomposition of :math:`f`, and the weights :math:`x_b \ge 0` integrate
   the constant and the first :math:`K` modes as the reference rule does.
   Write ``basis-rank*.npz`` for the subsequent glass-rule validation.
4. **Held-out charge** (:func:`relative_error`). Evaluate withheld charge
   states (other radii, speeds and looks) with the full wavelength rule and
   the fitted rule:

   .. math::
       \epsilon = \frac{|Q_{\rm rule} - Q_{\rm ref}|}{|Q_{\rm ref}|} .

   The rule of the smallest rank with :math:`\max\epsilon` within
   ``CHARGE_TOLERANCE`` is the candidate; if none passes, the largest rank.
5. **Time bins** (:func:`waveform_check`). Separate time-bin examples are
   evaluated with the full wavelength rule and the candidate:

   .. math::
       \epsilon_{\rm bins} = \frac{\sum_m |b_{{\rm rule},m} - b_{{\rm ref},m}|}
                                  {\sum_m |b_{{\rm ref},m}|} .

6. **Report**: ``report.json`` with the states, the summaries of the ranks
   and the waveform checks.

See the table builders README for reference-machine timings.
"""
import argparse
import json
from copy import copy
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter, process_time

import numba
import numpy as np

from _atomic import report_line, savez, write_json
from build_track_first_atlas import optical_kernel
from lighthit import SpectralLightElements
from lighthit.constants import C_VACUUM_M_PER_NS
from lighthit.model import WavelengthQuadrature
from lighthit.muon.first_charge_only import first_scattering_charge_only
from lighthit.muon.muon_integral import order1_integrals
from lighthit.muon.optics_contract import primary_spectral_quadrature, track_first_optical_contract
from lighthit.muon.response_cubature import ResponseCubature, evaluate_cubature, fit_response_cubature
from lighthit.prompt import PromptConfig
from lighthit.receiver import SphereSurface

#: Unit looks of the OM, in the frame of the track, of the training
#: snapshots: one in the plane transverse to the track, one off every
#: symmetry axis, one along the track. Choices of the build; their
#: justification is open (README, "Open numerical choices").
TRAIN_LOOKS = np.array([[-.68, np.sqrt(1 - .68**2), 0.], [.23, .61, np.sqrt(1 - .23**2 - .61**2)], [0., 0., 1.]])

#: Unit looks of the held-out states and of the waveform checks; none of
#: them is a training look. :math:`(0.8, 0, 0.6)` and
#: :math:`(-0.3, 0.4, \sqrt{0.75})` have unit length
#: (:math:`0.64 + 0.36 = 1`, :math:`0.09 + 0.16 + 0.75 = 1`); the third
#: points against the track.
TEST_LOOKS = np.array([[.8, 0., .6], [-.3, .4, np.sqrt(.75)], [0., 0., -1.]])

#: Wavelength at which the phase index of the cone point is taken, nm. A
#: choice of the build; its origin is open.
CONE_REFERENCE_WAVELENGTH_NM = 480.

#: The four segments :math:`[a, b]` of a state, in :math:`x = u/\rho`.
#: ``'wide'`` and ``'back'`` are absolute; ``'root'`` and ``'edge'`` are
#: offsets from the cone point :math:`x_c`:
#:
#: * ``wide``: from one radius after the closest approach to four before it;
#: * ``root``: a segment that contains the cone point;
#: * ``edge``: a segment that ends just after the cone point;
#: * ``back``: a segment the particle has left behind the OM (:math:`u < 0`):
#:   no unscattered cone light reaches the OM from it.
#:
#: The bounds are choices of the build; their justification is open (README,
#: "Open numerical choices").
SEGMENT_CUTS = {'wide': (-1., 4.), 'root': (-.4, .5), 'edge': (-1., .03), 'back': (-6., -2.)}

#: Cuts whose bounds are offsets from the cone point.
CUTS_AT_CONE = ('root', 'edge')

#: Order of the reference wavelength rule
#: (``lighthit.muon.optics_contract.primary_spectral_quadrature``), the same
#: as in the order-1 atlas (``build_track_first_atlas.NUMERICS``).
SPECTRAL_ORDER = 2

#: Ranks of the fitted rules; a rule of rank :math:`K` has at most
#: :math:`K + 1` nodes. A choice of the build, open.
RANKS = (4, 6, 8, 12, 16, 24)

#: Largest relative charge error on the held-out states accepted for the
#: candidate rule. A choice of the build, open.
CHARGE_TOLERANCE = .002

#: Floor of the denominators of the relative errors: a reference of exactly
#: zero gives a finite ratio in place of 0/0. Far below any charge that
#: occurs (the smallest positive normal double is about 2.2e-308).
ZERO_GUARD = 1e-300

#: Radius of the state that is computed once before the timed snapshots, m.
#: It only has to run every compiled kernel.
COMPILE_RHO_M = 10.

#: Time bins of the waveform checks: ``numpy.arange(start, stop, step)``
#: plus an offset, ns. The offset keeps the edges off round times. Choices of
#: the check, open.
WAVEFORM_EDGES_NS = (-5., 2006., 5.)
WAVEFORM_OFFSET_NS = .37

#: States of the waveform checks: (radius in m, beta, cut). Choices of the
#: check, open.
WAVEFORM_STATES = ((10., .9999, 'wide'), (80., .995, 'edge'), (250., .96, 'root'), (30., .95, 'back'))


@dataclass(frozen=True)
class ResponseGrid:
    r"""Radii, speeds and cuts of a set of snapshots.

    Attributes
    ----------
    radii_m : tuple of float
        Impact radii :math:`\rho`, m.
    betas : tuple of float
        Speeds :math:`\beta`.
    cuts : tuple of str
        Names of :data:`SEGMENT_CUTS`.
    """
    radii_m: tuple
    betas: tuple
    cuts: tuple = ('wide', 'root', 'edge', 'back')

    def states(self) -> list:
        """All combinations, radius outermost, as dicts ``rho_m``, ``beta``, ``cut``.

        Examples
        --------
        >>> ResponseGrid(radii_m=(5.0,), betas=(1.0, 0.95), cuts=('wide',)).states()
        [{'rho_m': 5.0, 'beta': 1.0, 'cut': 'wide'}, {'rho_m': 5.0, 'beta': 0.95, 'cut': 'wide'}]
        """
        return [dict(rho_m=rho, beta=beta, cut=cut)
                for rho in self.radii_m for beta in self.betas for cut in self.cuts]


#: Training states: three radii across the range of the atlas and four speeds
#: down to 0.95. Below 0.95 the route uses the full rule (report,
#: ``beta_below_095_policy``). The values are choices of the build, open.
TRAIN_GRID = ResponseGrid(radii_m=(5., 40., 150.), betas=(1., .999, .97, .95))

#: Held-out states: radii and speeds between and outside the training ones.
HOLDOUT_GRID = ResponseGrid(radii_m=(10., 80., 250.), betas=(.9999, .995, .96))


def scenario_kernel(kernel, rho: float, looks: np.ndarray):
    r"""A copy of the kernel whose detector is N optical modules at :math:`(\rho, 0, 0)` with the given looks.

    The track of a snapshot runs along :math:`z` through the origin, so all
    N modules are at the impact radius :math:`\rho` and differ only in
    their look. One evaluation then gives the charge for every look.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        One-OM kernel of ``build_track_first_atlas.optical_kernel``.
    rho : float
        :math:`\rho`, m.
    looks : (N, 3) array
        Unit looks of the modules.

    Returns
    -------
    lighthit.TransportKernel
        Shallow copy with the new detector; the area and the identifiers
        of the first OM are repeated N times and the receiver is the glass
        sphere of the kernel.
    """
    local = copy(kernel)
    detector = kernel.detector
    count = len(looks)
    surface = SphereSurface(kernel.receiver_contract()['radius_m'])
    local.detector = replace(
        detector, positions_m=np.tile([rho, 0., 0.], (count, 1)), orientations=looks,
        effective_area_m2=np.repeat(detector.effective_area_m2[:1], count),
        receiver_surface=surface,
        identifiers={key: np.repeat(value[:1], count) for key, value in detector.identifiers.items()})
    return local


def cone_root(kernel, beta: float) -> float:
    r"""The cone point :math:`x_c = \cot\theta_c = 1/\sqrt{\beta^2 n^2 - 1}` at the reference wavelength.

    With :math:`\cos\theta_c = 1/(\beta n)`,
    :math:`\tan\theta_c = \sqrt{\beta^2 n^2 - 1}`. The emitter at
    :math:`u = x_c\rho` before the OM sends its unscattered cone light at
    the OM. :math:`n` is the phase index at
    ``CONE_REFERENCE_WAVELENGTH_NM``. For :math:`\beta n \le 1` there is no
    cone and the result is not finite.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Its medium gives :math:`n`.
    beta : float
        :math:`\beta`.

    Returns
    -------
    float
        :math:`x_c`, dimensionless.
    """
    n_phase = float(kernel.medium.sample([CONE_REFERENCE_WAVELENGTH_NM])['phase_index'][0])
    return 1 / np.sqrt((beta * n_phase)**2 - 1)


def cut_interval(cut: str, root: float) -> tuple:
    r"""The segment :math:`[a, b]` of a cut in :math:`x = u/\rho`, placed at the cone point ``root``.

    Examples
    --------
    >>> cut_interval('wide', root=1.0), cut_interval('root', root=1.0)
    ((-1.0, 4.0), (0.6, 1.5))
    """
    a, b = SEGMENT_CUTS[cut]
    if cut in CUTS_AT_CONE:
        return (root + a, root + b)
    return (a, b)


def uniform_segment(u_far_m: float, length_m: float, beta: float, *, start_ns: float,
                    end_ns: float) -> SpectralLightElements:
    r"""One straight element on the :math:`z` axis that covers :math:`u \in [u_{\rm far} - \ell,\ u_{\rm far}]`.

    The emitter at :math:`u` is at :math:`(0, 0, -u)`, so the element starts
    at :math:`(0, 0, -u_{\rm far})` and runs along :math:`+z` for the length
    :math:`\ell`. It is a unit source: the Cherenkov coefficients are
    :math:`C_0 = \ell` (one per metre) and :math:`C_2 = -\ell/\beta^2`, so
    its light at a wavelength is
    :math:`C_0 + C_2/n^2 = \ell\,(1 - 1/(\beta n)^2) = \ell\sin^2\theta_c`.

    Parameters
    ----------
    u_far_m : float
        The end of the segment farthest before the OM, where the particle
        enters it, m.
    length_m : float
        :math:`\ell > 0`, m.
    beta : float
        :math:`\beta`.
    start_ns, end_ns : float
        Emission times of the two ends, ns.

    Returns
    -------
    lighthit.SpectralLightElements
        One element with ``cone_model='spectral'``: the cone angle follows
        the phase index of each wavelength.

    Examples
    --------
    The segment :math:`u \in [1, 3]` m:

    >>> element = uniform_segment(3.0, 2.0, beta=1.0, start_ns=0.0, end_ns=1.0)
    >>> element.start_m.tolist(), element.length_m.tolist(), element.coefficient2.tolist()
    ([[0.0, 0.0, -3.0]], [2.0], [-2.0])
    """
    return SpectralLightElements(
        start_m=np.array([[0., 0., -u_far_m]]), direction=np.array([[0., 0., 1.]]),
        length_m=np.array([length_m]), coefficient0=np.array([length_m]),
        coefficient2=np.array([-length_m / beta**2]), beta=np.array([beta]),
        start_ns=np.array([start_ns]), end_ns=np.array([end_ns]),
        row_index=np.array([0]), uid=np.array([0]), cone_model='spectral')


def source_for(kernel, rho: float, beta: float, cut: str) -> SpectralLightElements:
    r"""The uniform segment of a state: cut ``cut`` at radius ``rho`` and speed ``beta`` (step 1).

    The segment is :math:`u \in [a\rho, b\rho]` with :math:`[a, b]` of
    :func:`cut_interval`. The emitter at :math:`u` emits at
    :math:`-u/(\beta c)`, so the element emits from
    :math:`-b\rho/(\beta c)` to :math:`-a\rho/(\beta c)`.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Its medium fixes the cone point.
    rho : float
        :math:`\rho`, m.
    beta : float
        :math:`\beta`.
    cut : str
        Name of :data:`SEGMENT_CUTS`.

    Returns
    -------
    lighthit.SpectralLightElements
    """
    a, b = np.array(cut_interval(cut, cone_root(kernel, beta))) * rho
    return uniform_segment(b, b - a, beta, start_ns=-b / (beta * C_VACUUM_M_PER_NS),
                           end_ns=-a / (beta * C_VACUUM_M_PER_NS))


def check_snapshot_contract(directory: Path, signature: dict) -> None:
    """Pin the inputs of the snapshots of a directory, or compare with the pinned ones.

    ``contract.json`` holds the optical fingerprint, the reference rule and
    the looks. A directory with snapshots and no contract is refused: the
    inputs of those snapshots are unknown.
    """
    contract = directory / 'contract.json'
    if contract.exists():
        if json.loads(contract.read_text()) != signature:
            raise ValueError('snapshot optical/quadrature/orientation contract differs')
        return
    if any(directory.glob('*.npz')):
        raise ValueError('directory contains snapshots without contract.json; choose a fresh output')
    write_json(contract, signature)


def spectral_response(kernel, reference: WavelengthQuadrature, state: dict, looks: np.ndarray) -> np.ndarray:
    r"""The charge of one state at every node of the reference rule, :math:`R_b` (step 1).

    The rule of the kernel is replaced by the single node
    :math:`\lambda_b` with weight 1, so the stationary order-1 charge is the
    integrand at that node.

    Returns
    -------
    (N, B) array
        Looks by wavelength nodes.
    """
    local = scenario_kernel(kernel, state['rho_m'], looks)
    source = source_for(kernel, state['rho_m'], state['beta'], state['cut'])
    response = np.zeros((len(looks), len(reference.wavelength_nm)))
    for j, wavelength in enumerate(reference.wavelength_nm):
        local.wavelength = WavelengthQuadrature(np.array([wavelength]), np.array([1.]))
        response[:, j] = first_scattering_charge_only(local, source)[0]
    return response


def snapshots(kernel, reference: WavelengthQuadrature, states: list, looks: np.ndarray,
              directory: Path) -> np.ndarray:
    """Wavelength-resolved charges of all states, one resumable file per state (step 1).

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        One-OM kernel.
    reference : WavelengthQuadrature
        Reference rule, B nodes.
    states : list of dict
        ``rho_m``, ``beta``, ``cut`` (:meth:`ResponseGrid.states`).
    looks : (N, 3) array
        Unit looks.
    directory : Path
        ``<index>.npz`` per state and ``contract.json``.

    Returns
    -------
    (S, N, B) array
        States by looks by wavelength nodes.
    """
    directory.mkdir(parents=True, exist_ok=True)
    _, fingerprint = track_first_optical_contract(kernel)
    check_snapshot_contract(directory, dict(
        optics_fingerprint=fingerprint, wavelength_nm=reference.wavelength_nm.tolist(),
        weight_nm=reference.weight_nm.tolist(), looks=looks.tolist()))
    values = []
    for index, state in enumerate(states):
        path = directory / f'{index:03d}.npz'
        if path.exists():
            with np.load(path) as data:
                if json.loads(str(data['state'])) != state:
                    raise ValueError('snapshot state differs')
                values.append(data['response'].copy())
            continue
        wall, cpu = perf_counter(), process_time()
        response = spectral_response(kernel, reference, state, looks)
        savez(path, response=response, state=json.dumps(state))
        values.append(response)
        report_line('SNAPSHOT', json.dumps(dict(index=index, total=len(states), **state,
                                                cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)))
    return np.array(values)


def normalised_features(training: np.ndarray, reference: WavelengthQuadrature) -> np.ndarray:
    r"""Spectra of the training snapshots at unit charge, :math:`f_{ib} = R_{ib}/Q_i` (step 2).

    :math:`Q_i = \sum_b w_b R_{ib}` is the charge with the reference rule,
    so :math:`\sum_b w_b f_{ib} = 1` for every row.

    Parameters
    ----------
    training : (S, N, B) array
        Snapshots.
    reference : WavelengthQuadrature
        Reference rule.

    Returns
    -------
    (S N, B) array

    Raises
    ------
    ValueError
        If a snapshot has :math:`Q_i \le 0`.

    Examples
    --------
    Two nodes of weight 1 and 3; the response (2, 2) has
    :math:`Q = 2 + 6 = 8`:

    >>> rule = WavelengthQuadrature(np.array([400.0, 500.0]), np.array([1.0, 3.0]))
    >>> normalised_features(np.array([[[2.0, 2.0]]]), rule).tolist()
    [[0.25, 0.25]]
    """
    rows = training.reshape(-1, len(reference.weight_nm))
    totals = rows @ reference.weight_nm
    if np.any(totals <= 0):
        raise ValueError('nonpositive training response')
    return rows / totals[:, None]


def relative_error(predicted: np.ndarray, expected: np.ndarray) -> np.ndarray:
    r"""Relative error :math:`|Q_{\rm rule} - Q_{\rm ref}|/\max(|Q_{\rm ref}|, \text{ZERO\_GUARD})` (step 4).

    Examples
    --------
    >>> relative_error(np.array([1.01, 0.0]), np.array([1.0, 0.0])).round(12).tolist()
    [0.01, 0.0]
    """
    return abs(predicted - expected) / np.maximum(abs(expected), ZERO_GUARD)


def fit_rank(rank: int, *, kernel, reference: WavelengthQuadrature, features: np.ndarray,
             holdout: np.ndarray, holdout_states: list, optical_contract: dict, fingerprint: str,
             output: Path) -> tuple:
    """Fit the rule of one rank, check it on the held-out charges and save it (steps 3 and 4).

    Parameters
    ----------
    rank : int
        Number of modes.
    kernel : lighthit.TransportKernel
        Kernel whose optics the rule is pinned to.
    reference : WavelengthQuadrature
        Reference rule.
    features : (S N, B) array
        Normalised training spectra.
    holdout : (S', N, B) array
        Held-out snapshots.
    holdout_states : list of dict
        Their states.
    optical_contract, fingerprint
        Of ``track_first_optical_contract``.
    output : Path
        Directory of ``basis-rank<rank>.npz``.

    Returns
    -------
    model : ResponseCubature
    summary : dict
        ``rank``, ``nodes``, the largest and the 95 % relative charge error,
        the largest absolute error, the worst state and the metadata.
    """
    model = fit_response_cubature(reference, features, rank, metadata=dict(
        optics_fingerprint=fingerprint, optical_contract=optical_contract, beta_min=min(TRAIN_GRID.betas),
        training_source='synthetic unit uniform segments only; no G4 inputs',
        target='stationary first-scattering charge',
        training_radii_m=list(TRAIN_GRID.radii_m), validated_radii_m=list(HOLDOUT_GRID.radii_m)))
    model.validate_optics(kernel)
    expected = holdout @ reference.weight_nm
    predicted = evaluate_cubature(model, holdout)
    error = relative_error(predicted, expected)
    worst_state = holdout_states[np.unravel_index(error.argmax(), error.shape)[0]]
    summary = dict(
        rank=rank, nodes=len(model.selected_indices), max_relative_charge_error=float(error.max()),
        p95_relative_charge_error=float(np.quantile(error, .95)),
        max_absolute_charge_error=float(abs(predicted - expected).max()),
        worst_state=worst_state, metadata=model.metadata)
    savez(output / f'basis-rank{rank}.npz', wavelength_nm=model.quadrature.wavelength_nm,
          weight_nm=model.quadrature.weight_nm, selected_indices=model.selected_indices, modes=model.modes,
          singular_values=model.singular_values, metadata=json.dumps(model.metadata),
          reference_wavelength_nm=reference.wavelength_nm, reference_weight_nm=reference.weight_nm)
    return model, summary


@dataclass(frozen=True)
class TimedOrder1:
    """Order 1 of one source with one wavelength rule, and its cost.

    Attributes
    ----------
    charge : (N,) array
        All-time charge per look, pe.
    bins : (N, M) array
        Charge in the time bins, pe.
    cpu_s, wall_s : float
        Cost of the evaluation, s.
    """
    charge: np.ndarray
    bins: np.ndarray
    cpu_s: float
    wall_s: float


def timed_order1(local, source: SpectralLightElements, quadrature: WavelengthQuadrature) -> TimedOrder1:
    """Charge and time bins of order 1 with the given wavelength rule (step 5)."""
    local.wavelength = quadrature
    cpu = process_time()
    wall = perf_counter()
    charge, bins, _ = order1_integrals(local, source, time_origin_ns=np.zeros(len(local.detector.positions_m)),
                                       config=PromptConfig(element_method='segment', screen=False))
    return TimedOrder1(charge=charge, bins=bins, cpu_s=process_time() - cpu, wall_s=perf_counter() - wall)


def waveform_check(kernel, *, reference: WavelengthQuadrature, candidate: ResponseCubature, rho: float,
                   beta: float, cut: str, output: Path) -> dict:
    r"""Compare the time bins of the candidate rule with the reference rule for one state (step 5).

    .. math::
        \epsilon_{\rm bins} = \frac{\sum_m |b_{{\rm rule},m} - b_{{\rm ref},m}|}
                                   {\sum_m |b_{{\rm ref},m}|}

    per look. The charges and bins of both rules are saved in
    ``wave-<rho>-<beta>-<cut>.npz``.

    Returns
    -------
    dict
        The state, the relative errors of the charge and of the bins per
        look, and the CPU and wall times of both evaluations.
    """
    local = scenario_kernel(kernel, rho, TEST_LOOKS)
    source = source_for(kernel, rho, beta, cut)
    local.config = replace(local.config,
                           relative_time_edges_ns=np.arange(*WAVEFORM_EDGES_NS) + WAVEFORM_OFFSET_NS)
    full = timed_order1(local, source, reference)
    fitted = timed_order1(local, source, candidate.quadrature)
    bins_relative_l1 = abs(fitted.bins - full.bins).sum(1) / np.maximum(abs(full.bins).sum(1), ZERO_GUARD)
    savez(output / f'wave-{rho}-{beta}-{cut}.npz', reference_charge=full.charge, candidate_charge=fitted.charge,
          reference_bins=full.bins, candidate_bins=fitted.bins)
    return dict(
        rho_m=rho, beta=beta, cut=cut, charge_relative=relative_error(fitted.charge, full.charge).tolist(),
        bins_relative_l1=bins_relative_l1.tolist(),
        reference_cpu_s=full.cpu_s, candidate_cpu_s=fitted.cpu_s,
        reference_wall_s=full.wall_s, candidate_wall_s=fitted.wall_s)


def compile_kernels(kernel) -> None:
    """Run one order-1 charge before the timed snapshots, so their times exclude compilation."""
    first_scattering_charge_only(scenario_kernel(kernel, COMPILE_RHO_M, TRAIN_LOOKS[:1]),
                                 source_for(kernel, COMPILE_RHO_M, 1., 'root'))


def parse_arguments() -> argparse.Namespace:
    """Read the command line; one Numba thread is required."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='directory of the snapshots, rules and report')
    parser.add_argument('--model', type=Path, required=True, help='serialized model with the actual glass geometry')
    parser.add_argument('--first-entry-tables', type=Path, required=True,
                        help='prepared geometry for first glass entry')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if numba.get_num_threads() != 1:
        parser.error('one Numba thread required')
    return args


def main() -> None:
    """Fit and check the wavelength rules (steps 1 to 6 of the module docstring)."""
    args = parse_arguments()
    kernel = optical_kernel(args.model, args.first_entry_tables)
    reference = primary_spectral_quadrature(kernel.medium, kernel.detector, order=SPECTRAL_ORDER)
    optical_contract, fingerprint = track_first_optical_contract(kernel)
    kernel.wavelength = reference
    compile_kernels(kernel)
    # 1. snapshots of the training and of the held-out states
    training_states = TRAIN_GRID.states()
    holdout_states = HOLDOUT_GRID.states()
    training = snapshots(kernel, reference, training_states, TRAIN_LOOKS, args.output / 'train')
    holdout = snapshots(kernel, reference, holdout_states, TEST_LOOKS, args.output / 'holdout')
    # 2. spectra at unit charge
    features = normalised_features(training, reference)
    # 3-4. one rule per rank, checked on the held-out charges
    models = []
    summaries = []
    for rank in RANKS:
        model, summary = fit_rank(
            rank, kernel=kernel, reference=reference, features=features, holdout=holdout,
            holdout_states=holdout_states, optical_contract=optical_contract, fingerprint=fingerprint,
            output=args.output)
        models.append(model)
        summaries.append(summary)
        report_line('BASIS', json.dumps(summary))
    passing = [index for index, summary in enumerate(summaries)
               if summary['max_relative_charge_error'] <= CHARGE_TOLERANCE]
    selected = passing[0] if passing else len(models) - 1
    # 5. time bins with the candidate
    waveform_checks = []
    for rho, beta, cut in WAVEFORM_STATES:
        item = waveform_check(kernel, reference=reference, candidate=models[selected], rho=rho, beta=beta,
                              cut=cut, output=args.output)
        waveform_checks.append(item)
        report_line('WAVEFORM', json.dumps(item))
    # 6. report
    report = dict(
        optics_fingerprint=fingerprint, reference_nodes=len(reference.weight_nm),
        training_states=training_states, heldout_states=holdout_states,
        training_looks=TRAIN_LOOKS.tolist(), heldout_looks=TEST_LOOKS.tolist(), models=summaries,
        selected_rank=summaries[selected]['rank'], charge_holdout_pass=bool(passing),
        waveform_checks=waveform_checks,
        beta_below_095_policy='direct full quadrature; not covered by learned rule',
        event_input_in_training=False, certified_error=False)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
