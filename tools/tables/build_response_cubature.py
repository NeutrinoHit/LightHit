#!/usr/bin/env python3
r"""Wavelength rules with few nodes and positive weights for the order-1 charge of a track.

The rules are fitted to synthetic wavelength-resolved responses and checked
on held-out states and on time bins.

Why
---
Reduce the number of wavelength evaluations needed for first-scattering
charge. The order-1 charge of a piece of track sums the transport over the
nodes of the primary wavelength rule (``lighthit.muon.response_cubature``,
"Why"); charge is the target of the fit because the wavelength loop is the
bottleneck of the order-1 route (the share of the loop in the route time is
not measured in this repository; ``tools/tables/README.md``, section
"Reference-machine build times", lists the timings that are open). The
responses of all pieces, radii and speeds are smooth in the wavelength, so a
rule with fewer nodes and positive weights integrates them as well. This
script computes the training responses, fits rules of several ranks and
checks them on states that were not used for the fit.

The training set contains synthetic uniform segments only: G4 events are
never training inputs. The rule is fitted to the charge; the time-bin
(waveform) check of step 5 is an independent test of the fitted rule.

Notation
--------
=============================  ==============================  =========
symbol                         code                            unit
=============================  ==============================  =========
:math:`\lambda_b,\ w_b`        ``reference.wavelength_nm``,    nm, nm
                               ``reference.weight_nm``:
                               the reference rule
:math:`\rho`                   ``rho_m``: impact radius        m
:math:`\beta`                  ``beta``                        1
:math:`u`                      position of the emitter         m
                               before the OM along the
                               track
:math:`x_{\rm near},`          ``cut_interval``: bounds of     1
:math:`x_{\rm far}`            a segment in :math:`u/\rho`;
                               the segment is
                               :math:`[x_{\rm near}\rho,\ x_{\rm far}\rho]`
:math:`\ell`                   ``length_m``                    m
:math:`C_0,\ C_2`              ``coefficient0``,               m, m
                               ``coefficient2``
:math:`n`                      ``n_phase``: phase index        1
:math:`x_c`                    ``cone_point``: the cone        1
                               point :math:`\cot\theta_c`
:math:`R_{ib}`                 ``response``: charge of         pe per nm
                               snapshot :math:`i` at
                               node :math:`b`
:math:`Q_i`                    :math:`\sum_b w_b R_{ib}`,      pe
                               the charge with the
                               reference rule
:math:`f_{ib}`                 ``features``                    1/nm
:math:`v_b`                    ``model.quadrature.weight_nm``  nm
                               weights of the fitted rule
:math:`\epsilon`               ``relative_error``              1
:math:`q_m`                    ``bins``: charge in time        pe
                               bin :math:`m`
=============================  ==============================  =========

A snapshot is a wavelength-resolved charge for a uniform segment, one
impact radius, source speed and receiver look.

Method
------
0. **Setup**: the one-OM kernel, the reference wavelength rule, the optical
   contract and the compilation of the numerical kernels (``main`` before
   step 1).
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
3. **Rules** (:func:`fit_rule`).
   ``lighthit.muon.response_cubature.fit_response_cubature`` fits positive
   weights to response modes: the modes :math:`\phi_{kb}` are the weighted
   proper orthogonal decomposition (POD) of :math:`f` (the weighting is
   defined in ``lighthit.muon.response_cubature``, "Method"). On the
   selected nodes :math:`B'` it finds :math:`v_b \ge 0` with

   .. math::
       \sum_{b \in B'} v_b = \sum_b w_b, \qquad
       \sum_{b \in B'} v_b\,\phi_{kb} = \sum_b w_b\,\phi_{kb},
       \quad k = 1, \dots, K,

   so the fitted rule integrates the constant and the first :math:`K` modes
   as the reference rule does. :func:`save_rule` writes
   ``basis-rank*.npz`` for the subsequent glass-rule validation.
4. **Held-out charge** (:func:`holdout_check`). Evaluate withheld charge
   states (other radii, speeds and looks) with the full wavelength rule and
   the fitted rule (:func:`relative_error`):

   .. math::
       \epsilon = \frac{|Q_{\rm rule} - Q_{\rm ref}|}{|Q_{\rm ref}|} .

   :func:`select_candidate` takes the rule of the smallest rank with
   :math:`\max\epsilon` within ``CHARGE_TOLERANCE`` as the candidate; if none
   passes, the largest rank.
5. **Time bins** (:func:`waveform_check`). Separate time-bin examples are
   evaluated with the full wavelength rule and the candidate:

   .. math::
       \epsilon_{\rm bins} = \frac{\sum_m |q_{{\rm rule},m} - q_{{\rm ref},m}|}
                                  {\sum_m |q_{{\rm ref},m}|} .

6. **Report** (:func:`write_report`): ``report.json`` with the states, the
   summaries of the ranks and the waveform checks.

The script needs one Numba thread: the CPU and wall times that it records for
every snapshot and for both rules are then times of the same single-threaded
work.

Timings of the builders on a reference machine are open:
``tools/tables/README.md``, section "Reference-machine build times".
The error of the rule on states and looks that are not in the fit is in the
same file, section "Accuracy of the finished tables".
"""
import argparse
import json
from copy import copy
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from time import perf_counter, process_time

import numba
import numpy as np

from lighthit._atomic import report_line, savez, write_json
from build_track_first_atlas import NUMERICS, optical_kernel
from lighthit import SpectralLightElements, TransportKernel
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
#: symmetry axis, one along the track. The fit is judged on
#: ``TEST_LOOKS``.
TRAIN_LOOKS = np.array([
    [-.68, np.sqrt(1 - .68**2), 0.],                # transverse to the track
    [.23, .61, np.sqrt(1 - .23**2 - .61**2)],       # off every symmetry axis
    [0., 0., 1.],                                   # along the track
])

#: Unit looks of the held-out states and of the waveform checks; none of
#: them is a training look. :math:`(0.8, 0, 0.6)` and
#: :math:`(-0.3, 0.4, \sqrt{0.75})` have unit length
#: (:math:`0.64 + 0.36 = 1`, :math:`0.09 + 0.16 + 0.75 = 1`); the third
#: points against the track. The name is used by ``build_first_beta_charge``.
TEST_LOOKS = np.array([[.8, 0., .6], [-.3, .4, np.sqrt(.75)], [0., 0., -1.]])

#: Wavelength at which the phase index of the cone point is taken, nm.
#: It only places the segments of the check: over 350-610 nm the cone point of
#: water moves by a few per cent of :math:`\rho`, less than the widths of the
#: segments.
CONE_REFERENCE_WAVELENGTH_NM = 480.

#: The four segments :math:`[x_{\rm near}, x_{\rm far}]` of a state, in :math:`x = u/\rho`.
#: ``'wide'`` and ``'back'`` are absolute; ``'root'`` and ``'edge'`` are
#: offsets from the cone point :math:`x_c`:
#:
#: * ``wide``: from one radius after the closest approach to four before it;
#: * ``root``: a segment that contains the cone point;
#: * ``edge``: a segment that ends just after the cone point;
#: * ``back``: a segment the particle has left behind the OM (:math:`u < 0`):
#:   no unscattered cone light reaches the OM from it.
#:
#: ``'root'`` is called ``root`` here and in the cache files of the
#: snapshots; it is the segment across the cone point :math:`x_c`.
#:
#: Together they are the shapes of the pieces a route asks for.
SEGMENT_CUTS = {'wide': (-1., 4.), 'root': (-.4, .5), 'edge': (-1., .03), 'back': (-6., -2.)}

#: Cuts whose bounds are offsets from the cone point.
CUTS_AT_CONE = ('root', 'edge')

#: Order of the reference wavelength rule
#: (``lighthit.muon.optics_contract.primary_spectral_quadrature``), read from
#: the order-1 atlas (``build_track_first_atlas.NUMERICS``) so that the two
#: builders use one number.
SPECTRAL_ORDER = NUMERICS.spectral_order

#: Ranks of the fitted rules; a rule of rank :math:`K` has at most
#: :math:`K + 1` nodes. The smallest that meets ``CHARGE_TOLERANCE`` is taken:
#: 24 for Baikal water (4.0e-4; rank 16 gives 8.5e-3).
RANKS = (4, 6, 8, 12, 16, 24)

#: Largest relative charge error on the held-out states accepted for the
#: candidate rule: a fifth of the 1 % allowed to the tables that use the rule
#: (``build_first_beta_charge.SCALED_TOLERANCE``).
CHARGE_TOLERANCE = .002

#: Floor of the denominators of the relative errors: a reference of exactly
#: zero gives a finite ratio in place of 0/0. Far below any charge that
#: occurs (the smallest positive normal double is about 2.2e-308).
ZERO_GUARD = 1e-300

#: Radius of the state that is computed once before the timed snapshots, m.
#: It only has to run every compiled kernel.
COMPILE_RHO_M = 10.

#: Time bins of the waveform checks: ``numpy.arange(start, stop, step)``
#: plus an offset, ns. The offset keeps the edges off round times. The
#: window holds the light of the farthest radius (300 m, 1.4 us at the group
#: speed) and its tail.
WAVEFORM_EDGES_NS = (-5., 2006., 5.)
WAVEFORM_OFFSET_NS = .37


@dataclass(frozen=True)
class SegmentState:
    """A radius, a speed and a segment cut: the state of one snapshot.

    Attributes
    ----------
    rho_m : float
        Impact radius :math:`\\rho`, m.
    beta : float
        Speed :math:`\\beta`.
    cut : str
        Name of :data:`SEGMENT_CUTS`.
    """
    rho_m: float
    beta: float
    cut: str


#: States of the waveform checks: every segment once, over the range of radii and speeds.
WAVEFORM_STATES = (SegmentState(10., .9999, 'wide'), SegmentState(80., .995, 'edge'),
                   SegmentState(250., .96, 'root'), SegmentState(30., .95, 'back'))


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

    def states(self) -> list[SegmentState]:
        """All combinations, radius outermost.

        Examples
        --------
        >>> ResponseGrid(radii_m=(5.0,), betas=(1.0, 0.95), cuts=('wide',)).states()
        [SegmentState(rho_m=5.0, beta=1.0, cut='wide'), SegmentState(rho_m=5.0, beta=0.95, cut='wide')]
        """
        return [SegmentState(rho_m=rho_m, beta=beta, cut=cut)
                for rho_m in self.radii_m for beta in self.betas for cut in self.cuts]


#: Training states: three radii across the range of the atlas and four speeds
#: down to 0.95. Below 0.95 the route uses the full rule (report,
#: ``beta_below_095_policy``). The rule is judged on
#: other states.
TRAIN_GRID = ResponseGrid(radii_m=(5., 40., 150.), betas=(1., .999, .97, .95))

#: Held-out states: radii and speeds between and outside the training ones.
HOLDOUT_GRID = ResponseGrid(radii_m=(10., 80., 250.), betas=(.9999, .995, .96))


def scenario_kernel(kernel: TransportKernel, rho_m: float, looks: np.ndarray) -> TransportKernel:
    r"""A copy of the kernel whose detector is N optical modules at :math:`(\rho, 0, 0)` with the given looks.

    The track of a snapshot runs along :math:`z` through the origin, so all
    N modules are at the impact radius :math:`\rho` and differ only in
    their look. One evaluation then gives the charge for every look.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        One-OM kernel of ``build_track_first_atlas.optical_kernel``.
    rho_m : float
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
        detector, positions_m=np.tile([rho_m, 0., 0.], (count, 1)), orientations=looks,
        effective_area_m2=np.repeat(detector.effective_area_m2[:1], count),
        receiver_surface=surface,
        identifiers={key: np.repeat(value[:1], count) for key, value in detector.identifiers.items()})
    return local


def reference_phase_index(kernel: TransportKernel) -> float:
    """The phase index :math:`n` of the medium at ``CONE_REFERENCE_WAVELENGTH_NM``,
    or at the nearest wavelength of a medium that does not reach it."""
    low_nm, high_nm = kernel.medium.wavelength_nm[[0, -1]]
    reference_nm = min(max(CONE_REFERENCE_WAVELENGTH_NM, low_nm), high_nm)
    return float(kernel.medium.sample([reference_nm])['phase_index'][0])


def cone_point(beta: float, n_phase: float) -> float:
    r"""The cone point :math:`x_c = \cot\theta_c = 1/\sqrt{\beta^2 n^2 - 1}`.

    With :math:`\cos\theta_c = 1/(\beta n)`,
    :math:`\tan\theta_c = \sqrt{\beta^2 n^2 - 1}`. The emitter at
    :math:`u = x_c\rho` before the OM sends its unscattered cone light at
    the OM.

    Parameters
    ----------
    beta : float
        :math:`\beta`.
    n_phase : float
        :math:`n`, the phase index.

    Returns
    -------
    float
        :math:`x_c`, dimensionless.

    Raises
    ------
    ValueError
        For :math:`\beta n \le 1`: there is no Cherenkov cone.

    Examples
    --------
    :math:`\beta n = 1.25`, :math:`\tan\theta_c = \sqrt{1.5625 - 1} = 0.75`:

    >>> round(cone_point(beta=1.0, n_phase=1.25), 10)
    1.3333333333
    >>> cone_point(beta=0.8, n_phase=1.25)
    Traceback (most recent call last):
        ...
    ValueError: no Cherenkov cone: beta * n = 1.0 <= 1
    """
    if beta * n_phase <= 1:
        raise ValueError(f'no Cherenkov cone: beta * n = {beta * n_phase} <= 1')
    return float(1 / np.sqrt((beta * n_phase)**2 - 1))


def cone_root(kernel: TransportKernel, beta: float) -> float:
    r"""The cone point :math:`x_c` at the phase index of ``CONE_REFERENCE_WAVELENGTH_NM`` (:func:`cone_point`).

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
    return cone_point(beta, reference_phase_index(kernel))


def cut_interval(cut: str, root: float) -> tuple[float, float]:
    r"""The segment :math:`[x_{\rm near}, x_{\rm far}]` of a cut in :math:`x = u/\rho`.

    The absolute cuts ``wide`` and ``back`` are returned as listed in
    :data:`SEGMENT_CUTS`; the cuts of :data:`CUTS_AT_CONE` are shifted by the
    cone point :math:`x_c`, which this function takes as ``root``.

    Parameters
    ----------
    cut : str
        Name of :data:`SEGMENT_CUTS`.
    root : float
        The cone point :math:`x_c` (:func:`cone_point`), dimensionless.

    Returns
    -------
    tuple of float
        :math:`(x_{\rm near}, x_{\rm far})` in units of :math:`\rho`; the
        segment is the part of the track :math:`u \in
        [x_{\rm near}\rho,\ x_{\rm far}\rho]` before the OM.

    Examples
    --------
    >>> cut_interval('wide', root=1.0), cut_interval('root', root=1.0)
    ((-1.0, 4.0), (0.6, 1.5))
    """
    x_near, x_far = SEGMENT_CUTS[cut]
    if cut in CUTS_AT_CONE:
        return (root + x_near, root + x_far)
    return (x_near, x_far)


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


def source_for(kernel: TransportKernel, rho_m: float, beta: float, cut: str) -> SpectralLightElements:
    r"""The uniform segment of a state: cut ``cut`` at radius ``rho_m`` and speed ``beta`` (step 1).

    The segment is :math:`u \in [x_{\rm near}\rho,\ x_{\rm far}\rho]` with
    :math:`[x_{\rm near}, x_{\rm far}]` of :func:`cut_interval`. The emitter
    at :math:`u` emits at :math:`-u/(\beta c)`, so the element emits from
    :math:`-x_{\rm far}\rho/(\beta c)` to
    :math:`-x_{\rm near}\rho/(\beta c)`.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        Its medium fixes the cone point.
    rho_m : float
        :math:`\rho`, m.
    beta : float
        :math:`\beta`.
    cut : str
        Name of :data:`SEGMENT_CUTS`.

    Returns
    -------
    lighthit.SpectralLightElements
    """
    x_c = cone_root(kernel, beta)
    x_near, x_far = cut_interval(cut, root=x_c)
    u_near_m = x_near * rho_m
    u_far_m = x_far * rho_m
    return uniform_segment(
        u_far_m, length_m=u_far_m - u_near_m, beta=beta,
        start_ns=-u_far_m / (beta * C_VACUUM_M_PER_NS), end_ns=-u_near_m / (beta * C_VACUUM_M_PER_NS))


def check_snapshot_contract(directory: Path, signature: dict) -> None:
    """Pin the inputs of the snapshots of a directory, or compare with the pinned ones.

    ``contract.json`` holds the optical fingerprint, the reference rule and
    the looks. A directory with snapshots and no contract is refused: the
    inputs of those snapshots are unknown.

    Parameters
    ----------
    directory : Path
        Directory of the snapshots.
    signature : dict
        The inputs of the snapshots (:func:`snapshots`).

    Raises
    ------
    ValueError
        If the pinned contract differs from ``signature``, or snapshots
        exist without a contract.
    """
    contract = directory / 'contract.json'
    if contract.exists():
        if json.loads(contract.read_text()) != signature:
            raise ValueError('snapshot optical/quadrature/orientation contract differs')
        return
    if any(directory.glob('*.npz')):
        raise ValueError('directory contains snapshots without contract.json; choose a fresh output')
    write_json(contract, signature)


def spectral_response(kernel: TransportKernel, reference: WavelengthQuadrature, state: SegmentState,
                      looks: np.ndarray) -> np.ndarray:
    r"""The charge of one state at every node of the reference rule, :math:`R_b` (step 1).

    The rule of the kernel is replaced by the single node
    :math:`\lambda_b` with weight 1 nm, so the stationary order-1 charge is
    the integrand at that node.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        One-OM kernel.
    reference : WavelengthQuadrature
        Reference rule, B nodes.
    state : SegmentState
        Radius in m, speed and cut.
    looks : (N, 3) array
        Unit looks of the modules.

    Returns
    -------
    (N, B) array
        Looks by wavelength nodes, pe per nm (the single node has weight
        1 nm).
    """
    local = scenario_kernel(kernel, state.rho_m, looks)
    source = source_for(kernel, rho_m=state.rho_m, beta=state.beta, cut=state.cut)
    response = np.zeros((len(looks), len(reference.wavelength_nm)))
    for node, wavelength_nm in enumerate(reference.wavelength_nm):
        local.wavelength = WavelengthQuadrature(np.array([wavelength_nm]), np.array([1.]))
        charge_per_look, _ = first_scattering_charge_only(local, source)
        response[:, node] = charge_per_look
    return response


def load_snapshot(path: Path, state: SegmentState) -> np.ndarray | None:
    """The response stored at ``path``, or ``None`` if there is no file.

    Raises
    ------
    ValueError
        If the file belongs to another state.
    """
    if not path.exists():
        return None
    with np.load(path) as data:
        if json.loads(str(data['state'])) != asdict(state):
            raise ValueError('snapshot state differs')
        return data['response'].copy()


def store_snapshot(path: Path, state: SegmentState, response: np.ndarray) -> None:
    """Write the response of a state, with the state, in one file."""
    savez(path, response=response, state=json.dumps(asdict(state)))


def snapshots(kernel: TransportKernel, reference: WavelengthQuadrature, states: list[SegmentState],
              looks: np.ndarray, directory: Path) -> np.ndarray:
    """Wavelength-resolved charges of all states, one resumable file per state (step 1).

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        One-OM kernel.
    reference : WavelengthQuadrature
        Reference rule, B nodes.
    states : list of SegmentState
        States (:meth:`ResponseGrid.states`).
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
        response = load_snapshot(path, state)
        if response is None:
            wall_start, cpu_start = perf_counter(), process_time()
            response = spectral_response(kernel, reference=reference, state=state, looks=looks)
            store_snapshot(path, state, response)
            report_line('SNAPSHOT', json.dumps(dict(
                index=index, total=len(states), **asdict(state),
                cpu_s=process_time() - cpu_start, wall_s=perf_counter() - wall_start)))
        values.append(response)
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
        :math:`f_{ib}`: the rows of all states and looks, 1/nm.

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


@dataclass(frozen=True)
class RankCheck:
    """The held-out charge errors of the rule of one rank (step 4).

    Attributes
    ----------
    rank : int
        Number of modes :math:`K`.
    nodes : int
        Number of nodes of the rule.
    max_relative_charge_error, p95_relative_charge_error : float
        Largest and 95 % quantile of :math:`\\epsilon` over the held-out
        states and looks.
    max_absolute_charge_error : float
        Largest :math:`|Q_{\\rm rule} - Q_{\\rm ref}|`, pe.
    worst_state : SegmentState
        The state of the largest :math:`\\epsilon`.
    metadata : dict
        Metadata of the rule.
    """
    rank: int
    nodes: int
    max_relative_charge_error: float
    p95_relative_charge_error: float
    max_absolute_charge_error: float
    worst_state: SegmentState
    metadata: dict


def rule_metadata(optical_contract: dict, fingerprint: str) -> dict:
    """The metadata stored with every fitted rule: what it was trained on and for."""
    return dict(
        optics_fingerprint=fingerprint, optical_contract=optical_contract, beta_min=min(TRAIN_GRID.betas),
        training_source='synthetic unit uniform segments only; no G4 inputs',
        target='stationary first-scattering charge',
        training_radii_m=list(TRAIN_GRID.radii_m), validated_radii_m=list(HOLDOUT_GRID.radii_m))


def fit_rule(rank: int, *, kernel: TransportKernel, reference: WavelengthQuadrature, features: np.ndarray,
             optical_contract: dict, fingerprint: str) -> ResponseCubature:
    """Fit the positive rule of one rank to the training spectra and pin it to the optics (step 3).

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
    optical_contract, fingerprint
        Of ``track_first_optical_contract``.

    Returns
    -------
    ResponseCubature
    """
    model = fit_response_cubature(reference, features, rank,
                                  metadata=rule_metadata(optical_contract, fingerprint))
    model.validate_optics(kernel)
    return model


def holdout_check(model: ResponseCubature, *, reference: WavelengthQuadrature, holdout: np.ndarray,
                  holdout_states: list[SegmentState], rank: int) -> RankCheck:
    """Compare the charges of the rule with those of the reference rule on the held-out snapshots (step 4).

    Parameters
    ----------
    model : ResponseCubature
        The fitted rule.
    reference : WavelengthQuadrature
        Reference rule.
    holdout : (S', N, B) array
        Held-out snapshots.
    holdout_states : list of SegmentState
        Their states.
    rank : int
        Rank of the rule.

    Returns
    -------
    RankCheck
    """
    expected = holdout @ reference.weight_nm
    predicted = evaluate_cubature(model, holdout)
    error = relative_error(predicted, expected)
    # error: (states, looks)
    worst_state_index = int(error.max(axis=1).argmax())
    return RankCheck(
        rank=rank, nodes=len(model.selected_indices), max_relative_charge_error=float(error.max()),
        p95_relative_charge_error=float(np.quantile(error, .95)),
        max_absolute_charge_error=float(abs(predicted - expected).max()),
        worst_state=holdout_states[worst_state_index], metadata=model.metadata)


def save_rule(model: ResponseCubature, reference: WavelengthQuadrature, path: Path) -> None:
    """Write the rule and the reference rule it was fitted against to ``path`` (``basis-rank<K>.npz``)."""
    savez(path, wavelength_nm=model.quadrature.wavelength_nm,
          weight_nm=model.quadrature.weight_nm, selected_indices=model.selected_indices, modes=model.modes,
          singular_values=model.singular_values, metadata=json.dumps(model.metadata),
          reference_wavelength_nm=reference.wavelength_nm, reference_weight_nm=reference.weight_nm)


@dataclass(frozen=True)
class FittedRank:
    """The rule of one rank and its held-out check (steps 3 and 4).

    Attributes
    ----------
    model : ResponseCubature
        The fitted rule.
    check : RankCheck
        Its errors on the held-out states.
    """
    model: ResponseCubature
    check: RankCheck


def fit_rank(rank: int, *, kernel: TransportKernel, reference: WavelengthQuadrature, features: np.ndarray,
             holdout: np.ndarray, holdout_states: list[SegmentState], optical_contract: dict, fingerprint: str,
             output: Path) -> FittedRank:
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
    holdout_states : list of SegmentState
        Their states.
    optical_contract, fingerprint
        Of ``track_first_optical_contract``.
    output : Path
        Directory of ``basis-rank<rank>.npz``.

    Returns
    -------
    FittedRank
    """
    model = fit_rule(rank, kernel=kernel, reference=reference, features=features,
                     optical_contract=optical_contract, fingerprint=fingerprint)
    check = holdout_check(model, reference=reference, holdout=holdout, holdout_states=holdout_states,
                          rank=rank)
    save_rule(model, reference, output / f'basis-rank{rank}.npz')
    return FittedRank(model=model, check=check)


def select_candidate(checks: list[RankCheck]) -> int:
    """The index of the candidate: the first rank within ``CHARGE_TOLERANCE``, else the last (step 4).

    The ranks are in increasing order.

    Examples
    --------
    >>> def check(error):
    ...     return RankCheck(rank=0, nodes=0, max_relative_charge_error=error, p95_relative_charge_error=0.,
    ...                      max_absolute_charge_error=0., worst_state=None, metadata={})
    >>> select_candidate([check(0.01), check(0.001), check(0.0001)])
    1
    >>> select_candidate([check(0.01), check(0.005)])
    1
    """
    passing = [index for index, check in enumerate(checks)
               if check.max_relative_charge_error <= CHARGE_TOLERANCE]
    return passing[0] if passing else len(checks) - 1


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


def timed_order1(local: TransportKernel, source: SpectralLightElements,
                 quadrature: WavelengthQuadrature) -> TimedOrder1:
    """Charge and time bins of order 1 with the given wavelength rule (step 5).

    Parameters
    ----------
    local : lighthit.TransportKernel
        Kernel of :func:`scenario_kernel` with the time edges set.
    source : lighthit.SpectralLightElements
        The segment of the state.
    quadrature : WavelengthQuadrature
        The wavelength rule to use.

    Returns
    -------
    TimedOrder1
        ``charge`` (N,) in pe, ``bins`` (N, M) in pe, ``cpu_s`` and
        ``wall_s`` in s.
    """
    local.wavelength = quadrature
    cpu_start = process_time()
    wall_start = perf_counter()
    charge, bins, _ = order1_integrals(local, source, time_origin_ns=np.zeros(len(local.detector.positions_m)),
                                       config=PromptConfig(element_method='segment', screen=False))
    return TimedOrder1(charge=charge, bins=bins, cpu_s=process_time() - cpu_start,
                       wall_s=perf_counter() - wall_start)


@dataclass(frozen=True)
class WaveformCheck:
    """The time-bin comparison of the candidate rule for one state (step 5).

    Attributes
    ----------
    rho_m, beta, cut
        The state (the fields of :class:`SegmentState`).
    charge_relative : list of float
        :math:`\\epsilon` of the all-time charge per look.
    bins_relative_l1 : list of float
        :math:`\\epsilon_{\\rm bins}` per look.
    reference_cpu_s, candidate_cpu_s, reference_wall_s, candidate_wall_s : float
        Cost of the two evaluations, s.
    """
    rho_m: float
    beta: float
    cut: str
    charge_relative: list
    bins_relative_l1: list
    reference_cpu_s: float
    candidate_cpu_s: float
    reference_wall_s: float
    candidate_wall_s: float


def waveform_kernel(kernel: TransportKernel, rho_m: float) -> TransportKernel:
    """The kernel of :func:`scenario_kernel` with the looks ``TEST_LOOKS`` and the time bins of the check."""
    local = scenario_kernel(kernel, rho_m, TEST_LOOKS)
    local.config = replace(local.config,
                           relative_time_edges_ns=np.arange(*WAVEFORM_EDGES_NS) + WAVEFORM_OFFSET_NS)
    return local


def bins_relative_l1(candidate_bins: np.ndarray, reference_bins: np.ndarray) -> np.ndarray:
    r"""Relative L1 error of the time bins per look.

    .. math::
        \epsilon_{\rm bins} = \frac{\sum_m |q_{{\rm rule},m} - q_{{\rm ref},m}|}
                                   {\max(\sum_m |q_{{\rm ref},m}|,\ \text{ZERO\_GUARD})}

    Parameters
    ----------
    candidate_bins, reference_bins : (N, M) array
        Charge of the rule and of the reference rule in M bins for N
        looks, pe.

    Returns
    -------
    (N,) array
        :math:`\epsilon_{\rm bins}` per look.

    Examples
    --------
    One look with bins (1, 3) for the reference and (1.5, 2.5) for the
    rule: :math:`(0.5 + 0.5)/4 = 0.25`.

    >>> bins_relative_l1(np.array([[1.5, 2.5]]), np.array([[1.0, 3.0]])).tolist()
    [0.25]
    """
    return abs(candidate_bins - reference_bins).sum(1) / np.maximum(abs(reference_bins).sum(1), ZERO_GUARD)


def save_waveform(path: Path, *, reference: TimedOrder1, candidate: TimedOrder1) -> None:
    """Write the charges and the bins of both rules to ``path``."""
    savez(path, reference_charge=reference.charge, candidate_charge=candidate.charge,
          reference_bins=reference.bins, candidate_bins=candidate.bins)


def waveform_check(kernel: TransportKernel, *, reference: WavelengthQuadrature, candidate: ResponseCubature,
                   state: SegmentState, output: Path) -> WaveformCheck:
    r"""Compare the time bins of the candidate rule with the reference rule for one state (step 5).

    The charge error :math:`\epsilon` (:func:`relative_error`) and the bin
    error :math:`\epsilon_{\rm bins}` (:func:`bins_relative_l1`) per look,
    with the looks ``TEST_LOOKS``. The charges and bins of both rules are
    saved in ``wave-<rho_m>-<beta>-<cut>.npz``.

    Parameters
    ----------
    kernel : lighthit.TransportKernel
        One-OM kernel.
    reference : WavelengthQuadrature
        Reference rule.
    candidate : ResponseCubature
        The rule to check.
    state : SegmentState
        Radius, speed and cut.
    output : Path
        Directory of the archive.

    Returns
    -------
    WaveformCheck
    """
    local = waveform_kernel(kernel, state.rho_m)
    source = source_for(kernel, rho_m=state.rho_m, beta=state.beta, cut=state.cut)
    full = timed_order1(local, source, reference)
    fitted = timed_order1(local, source, candidate.quadrature)
    save_waveform(output / f'wave-{state.rho_m}-{state.beta}-{state.cut}.npz', reference=full, candidate=fitted)
    return WaveformCheck(
        **asdict(state), charge_relative=relative_error(fitted.charge, full.charge).tolist(),
        bins_relative_l1=bins_relative_l1(fitted.bins, full.bins).tolist(),
        reference_cpu_s=full.cpu_s, candidate_cpu_s=fitted.cpu_s,
        reference_wall_s=full.wall_s, candidate_wall_s=fitted.wall_s)


def compile_kernels(kernel: TransportKernel) -> None:
    """Run one order-1 charge before the timed snapshots, so their times exclude compilation."""
    first_scattering_charge_only(scenario_kernel(kernel, COMPILE_RHO_M, TRAIN_LOOKS[:1]),
                                 source_for(kernel, rho_m=COMPILE_RHO_M, beta=1., cut='root'))


def write_report(output: Path, *, fingerprint: str, reference: WavelengthQuadrature,
                 training_states: list[SegmentState], holdout_states: list[SegmentState],
                 checks: list[RankCheck], selected: int, waveform_checks: list[WaveformCheck]) -> None:
    """Write ``report.json`` (step 6): states, looks, the summaries of the ranks and the waveform checks.

    ``selected`` is the index of the candidate in ``checks``; the charge
    held-out test passed if its error is within ``CHARGE_TOLERANCE``.
    """
    passed = checks[selected].max_relative_charge_error <= CHARGE_TOLERANCE
    write_json(output / 'report.json', dict(
        optics_fingerprint=fingerprint, reference_nodes=len(reference.weight_nm),
        training_states=[asdict(state) for state in training_states],
        heldout_states=[asdict(state) for state in holdout_states],
        training_looks=TRAIN_LOOKS.tolist(), heldout_looks=TEST_LOOKS.tolist(),
        models=[asdict(check) for check in checks],
        selected_rank=checks[selected].rank, charge_holdout_pass=passed,
        waveform_checks=[asdict(check) for check in waveform_checks],
        beta_below_095_policy='direct full quadrature; not covered by learned rule',
        event_input_in_training=False, certified_error=False))


def parse_arguments() -> argparse.Namespace:
    """Read the command line; one Numba thread is required.

    The recorded CPU and wall times are then times of single-threaded work.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='directory of the snapshots, rules and report')
    parser.add_argument('--model', type=Path, required=True, help='serialized model with the actual glass geometry')
    parser.add_argument('--settings', type=Path, help='shower manifest with the bank settings')
    parser.add_argument('--first-entry-tables', type=Path, required=True,
                        help='prepared geometry for first glass entry')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if numba.get_num_threads() != 1:
        parser.error('one Numba thread required: the recorded CPU and wall times are those of one thread')
    return args


def fit_all_ranks(*, kernel: TransportKernel, reference: WavelengthQuadrature, features: np.ndarray,
                  holdout: np.ndarray, holdout_states: list[SegmentState], optical_contract: dict,
                  fingerprint: str, output: Path) -> list[FittedRank]:
    """The rule and the held-out check of every rank of ``RANKS``, logged one line per rank (steps 3 and 4)."""
    fitted = []
    for rank in RANKS:
        item = fit_rank(
            rank, kernel=kernel, reference=reference, features=features, holdout=holdout,
            holdout_states=holdout_states, optical_contract=optical_contract, fingerprint=fingerprint,
            output=output)
        fitted.append(item)
        report_line('BASIS', json.dumps(asdict(item.check)))
    return fitted


def waveform_checks(kernel: TransportKernel, *, reference: WavelengthQuadrature, candidate: ResponseCubature,
                    output: Path) -> list[WaveformCheck]:
    """The time-bin check of the candidate for every state of ``WAVEFORM_STATES``, logged (step 5)."""
    checks = []
    for state in WAVEFORM_STATES:
        item = waveform_check(kernel, reference=reference, candidate=candidate, state=state, output=output)
        checks.append(item)
        report_line('WAVEFORM', json.dumps(asdict(item)))
    return checks


def main() -> None:
    """Fit and check the wavelength rules (steps 0 to 6 of the module docstring)."""
    args = parse_arguments()
    # 0. kernel, reference rule, optical contract, compilation
    kernel = optical_kernel(args.model, args.first_entry_tables, args.settings)
    reference = primary_spectral_quadrature(kernel.medium, kernel.detector, order=SPECTRAL_ORDER)
    optical_contract, fingerprint = track_first_optical_contract(kernel)
    kernel.wavelength = reference
    compile_kernels(kernel)
    # 1. snapshots of the training and of the held-out states
    training_states = TRAIN_GRID.states()
    holdout_states = HOLDOUT_GRID.states()
    training = snapshots(kernel, reference=reference, states=training_states, looks=TRAIN_LOOKS,
                         directory=args.output / 'train')
    holdout = snapshots(kernel, reference=reference, states=holdout_states, looks=TEST_LOOKS,
                        directory=args.output / 'holdout')
    # 2. spectra at unit charge
    features = normalised_features(training, reference)
    # 3. one rule per rank, with its check on the held-out charges (step 4)
    fitted = fit_all_ranks(
        kernel=kernel, reference=reference, features=features, holdout=holdout,
        holdout_states=holdout_states, optical_contract=optical_contract, fingerprint=fingerprint,
        output=args.output)
    checks = [item.check for item in fitted]
    # 4. the candidate
    selected = select_candidate(checks)
    # 5. time bins with the candidate
    waveforms = waveform_checks(kernel, reference=reference, candidate=fitted[selected].model,
                                output=args.output)
    # 6. report
    write_report(args.output, fingerprint=fingerprint, reference=reference, training_states=training_states,
                 holdout_states=holdout_states, checks=checks, selected=selected,
                 waveform_checks=waveforms)


if __name__ == '__main__':
    main()
