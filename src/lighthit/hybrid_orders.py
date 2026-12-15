r"""The hybrid of orders: orders 0 and 1 in physical time from the prompt, order :math:`\ge 2` from the RTE on a source basis.

Why
---
Orders 0 and 1 of a source are sharp in time: the direct cone and the
single-scattering front last a few ns. The prompt solver
(:meth:`lighthit.transport.TransportKernel.transport_prompt`) integrates them
in physical time on the steps. Order :math:`\ge 2` is smooth in time and is
computed in the frequency domain from the directional RTE tables applied to
an axial-slice basis of the source (:mod:`lighthit.basis_response`). The
hybrid routes (:mod:`lighthit.hybrid_basis`, :mod:`lighthit.spectral_hybrid`)
combine the two; this module holds the steps they share.

No order is counted twice: the prompt computes exactly orders 0 and 1
(``computed_orders = (0, 1)``), and the order :math:`\ge 2` kernels hold only
the order :math:`\ge 2` half of the directional tables (order index 1 of
:class:`lighthit._directional_numba.PreparedDirectionalKernel`, kept by
:class:`lighthit.ge2_kernel_store.Ge2KernelStore`).

Notation
--------
==========================  =================================  ======
symbol                      name in the code                   unit
==========================  =================================  ======
:math:`d`                   OM                                 1
:math:`q^{(k)}_d`           ``charge[d, k]``, order :math:`k`  pe
:math:`N_d(\omega)`         order :math:`\ge 2` spectrum       pe
:math:`t_d`                 readout origin of OM :math:`d`     ns
:math:`[e_0, e_B]`          ``relative_time_edges_ns``         ns
:math:`n_g`                 group index                        1
:math:`q_{thr}`             ``threshold_pe``                   pe
==========================  =================================  ======

Method
------
1. **Pieces** (:func:`source_pieces`): the whole source, or a straight
   track (``ShowerBasis.track_uid``) as an axial :math:`m = 0` piece and the
   other elements as a second piece; each piece gets its own basis.
2. **Readout origin** (:func:`readout_origins`): per OM the earliest
   possible arrival of the light, :math:`t_d`; the prompt and the RTE use
   the same :math:`t_d`.
3. **Active OMs** (:func:`active_modules`):
   :math:`q^{(0)}_d + q^{(1)}_d + q^{(\ge 2)}_d \ge q_{thr}` among the OMs
   that see a source point or prompt light.
4. **Order** :math:`\ge 2` **bins** (:func:`ge2_bins`): the spectrum moved
   to the readout origin, :math:`N_d(\omega)\, e^{-i\omega t_d}`,
   interpolated by a cubic spline to the readout frequencies and inverted
   to bins (:func:`lighthit.readout.inverse_bins`).

Documentation: docs/muon-route.md (the slow pieces of a stopping muon),
docs/shower-route.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike

from .basis_response import earliest_element_arrival
from .constants import C_VACUUM_M_PER_NS
from .readout import inverse_bins

if TYPE_CHECKING:
    from .prompt_response import PromptTransportResponse
    from .shower_basis import ShowerBasis
    from .sources import SpectralLightElements

__all__ = ["LOCAL_ORIGIN_SPAN_FRACTION", "ReadoutOrigins", "SourcePiece", "active_modules",
           "check_prompt_clock", "ge2_bins", "prompt_metadata", "readout_origins",
           "source_pieces"]

#: A source that emits for longer than this fraction of the readout window,
#: or is larger than the radial reach of the tables, gets a readout origin of
#: its own at every OM (:func:`readout_origins`): with one common origin
#: the light of its far end would fall outside the window of a near OM.
LOCAL_ORIGIN_SPAN_FRACTION = 0.5


@dataclass(frozen=True)
class SourcePiece:
    """A part of the source with the settings of its own basis (step 1).

    Attributes
    ----------
    label : str
        ``"whole source"``, ``"axial m=0 track"`` or ``"secondary particles"``.
    elements : lighthit.sources.SpectralLightElements
    azimuthal_degree : int
        :math:`M` of its channels; 0 for the track.
    cell_m : float
        Slice spacing :math:`h`, m.
    transverse : str
        ``"stencil"`` or ``"collapse"``.
    """
    label: str
    elements: SpectralLightElements
    azimuthal_degree: int
    cell_m: float
    transverse: str


def source_pieces(elements: SpectralLightElements, basis: ShowerBasis,
                  azimuthal_degree: int) -> list[SourcePiece]:
    r"""Step 1: the whole source, or the straight track ``basis.track_uid`` and the rest.

    The track is nearly straight, so its emission about the axis has only
    :math:`m = 0`; it gets :math:`M = 0`, ``basis.track_cell_m`` and
    ``basis.track_transverse``. The other elements keep :math:`M` and get
    ``basis.secondary_cell_m``.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
    basis : lighthit.shower_basis.ShowerBasis
    azimuthal_degree : int
        :math:`M` of the kernel (``KernelConfig.azimuthal_degree``).

    Returns
    -------
    list of SourcePiece
        One piece, or the track and (if any) the rest.

    Example
    -------
    >>> from dataclasses import replace
    >>> from lighthit.shower_basis import ShowerBasis
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=0.5)
    >>> steps = replace(steps, uid=np.array([7, 7, 3, 3]))
    >>> [(piece.label, len(piece.elements), piece.azimuthal_degree)
    ...  for piece in source_pieces(steps, ShowerBasis(track_uid=7), azimuthal_degree=4)]
    [('axial m=0 track', 2, 0), ('secondary particles', 2, 4)]
    """
    if basis.track_uid is None:
        return [SourcePiece(label="whole source", elements=elements,
                            azimuthal_degree=int(azimuthal_degree), cell_m=basis.cell_m,
                            transverse=basis.transverse)]
    track = elements.uid == basis.track_uid
    if not np.any(track):
        raise ValueError(f"track_uid={basis.track_uid} is absent from the source")
    pieces = [SourcePiece(label="axial m=0 track", elements=elements.subset(track),
                          azimuthal_degree=0, cell_m=basis.track_cell_m,
                          transverse=basis.track_transverse)]
    if np.any(~track):
        pieces.append(SourcePiece(label="secondary particles", elements=elements.subset(~track),
                                  azimuthal_degree=int(azimuthal_degree),
                                  cell_m=basis.secondary_cell_m, transverse=basis.transverse))
    return pieces


@dataclass(frozen=True)
class ReadoutOrigins:
    r"""The readout origin of every OM (step 2) and the size of the source that chose it.

    Attributes
    ----------
    time_origin_ns : (D,) array
        :math:`t_d`, ns.
    local : bool
        Whether every OM has an origin of its own
        (:func:`lighthit.basis_response.earliest_element_arrival`).
    source_extent_m : float
        Length of the diagonal of the box of the element midpoints, m.
    source_time_span_ns : float
        Latest element end minus earliest start, ns.
    """
    time_origin_ns: np.ndarray
    local: bool
    source_extent_m: float
    source_time_span_ns: float


def readout_origins(elements: SpectralLightElements, receivers_m: np.ndarray, *, group_index: float,
                    radial_high_m: float, relative_time_edges_ns: ArrayLike) -> ReadoutOrigins:
    r"""Step 2: the earliest possible arrival of the source's light at every OM.

    A compact and short source (extent at most :math:`r_{max}`, emission at
    most :data:`LOCAL_ORIGIN_SPAN_FRACTION` of the window :math:`e_B - e_0`)
    has one clock: its earliest element :math:`(\mathbf x_0, t_0)` and

    .. math::
        t_d = t_0 + \frac{n_g}{c}\, |\mathbf x_d - \mathbf x_0| .

    Otherwise every OM gets the earliest arrival over all element chords,
    :func:`lighthit.basis_response.earliest_element_arrival`.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
    receivers_m : (D, 3) array
        OM centres, m.
    group_index : float
        :math:`n_g`, the smallest over the spectrum (the fastest light).
    radial_high_m : float
        :math:`r_{max}`, m.
    relative_time_edges_ns : (B + 1,) array
        Readout bins, ns.

    Returns
    -------
    ReadoutOrigins

    Example
    -------
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 1.0).to_elements(step_m=0.5)
    >>> origins = readout_origins(steps, np.array([[3.0, 0.0, 0.0]]), group_index=1.0,
    ...                           radial_high_m=300.0, relative_time_edges_ns=[0.0, 100.0])
    >>> origins.local, round(float(origins.time_origin_ns[0]) * C_VACUUM_M_PER_NS, 9)
    (False, 3.0)
    """
    receivers = np.asarray(receivers_m, float)
    time_width = float(np.ptp(relative_time_edges_ns))
    source_time_span = float(np.max(elements.end_ns) - np.min(elements.start_ns))
    source_extent = float(np.linalg.norm(np.ptp(elements.midpoints_m, axis=0)))
    local = (source_extent > radial_high_m
             or source_time_span > LOCAL_ORIGIN_SPAN_FRACTION * time_width)
    if local:
        origins = earliest_element_arrival(
            receivers=np.ascontiguousarray(receivers),
            starts=np.ascontiguousarray(elements.start_m),
            directions=np.ascontiguousarray(elements.direction),
            lengths=np.ascontiguousarray(elements.length_m),
            start_ns=np.ascontiguousarray(elements.start_ns), group_index=group_index)
    else:
        # t_d = t_0 + n_g |x_d - x_0| / c
        first = int(np.argmin(elements.start_ns))
        origins = (float(elements.start_ns[first])
                   + np.linalg.norm(receivers - elements.start_m[first], axis=1)
                   / (C_VACUUM_M_PER_NS / group_index))
    return ReadoutOrigins(time_origin_ns=origins, local=local, source_extent_m=source_extent,
                          source_time_span_ns=source_time_span)


def check_prompt_clock(prompt: PromptTransportResponse, relative_time_edges_ns: np.ndarray,
                       time_origin_ns: np.ndarray) -> None:
    """Refuse a prompt response read on other bins or other origins than the RTE.

    Parameters
    ----------
    prompt : lighthit.prompt_response.PromptTransportResponse
    relative_time_edges_ns : (B + 1,) array
        ns.
    time_origin_ns : (D,) array
        ns; equal to 1e-10 ns.

    Returns
    -------
    None

    Example
    -------
    >>> from types import SimpleNamespace
    >>> prompt = SimpleNamespace(relative_time_edges_ns=np.array([0.0, 1.0]),
    ...                          time_origin_ns=np.zeros(2))
    >>> check_prompt_clock(prompt, np.array([0.0, 1.0]), np.zeros(2))
    """
    if not np.array_equal(prompt.relative_time_edges_ns, relative_time_edges_ns):
        raise ValueError("prompt and RTE time-bin edges differ")
    if not np.allclose(prompt.time_origin_ns, time_origin_ns, rtol=0, atol=1e-10):
        raise ValueError("prompt and RTE time origins differ")


def active_modules(charge_pe: np.ndarray, *, reachable: np.ndarray, prompt_charge_pe: np.ndarray,
                   threshold_pe: float) -> np.ndarray:
    r"""Step 3: the OMs whose charge of all orders reaches the threshold.

    .. math::
        \text{active}_d = c_d \wedge \Bigl(\sum_k q^{(k)}_d \ge q_{thr}\Bigr),

    where :math:`c_d` (computable) says that OM :math:`d` has a source point
    in its radial window or prompt light; at :math:`q_{thr} = 0` every
    computable OM is active.

    Parameters
    ----------
    charge_pe : (D, 3) array
        :math:`q^{(0)}, q^{(1)}, q^{(\ge 2)}`, pe.
    reachable : (D,) bool array
        A source point lies in the radial window of the OM.
    prompt_charge_pe : (D,) array
        :math:`q^{(0)} + q^{(1)}` of the prompt, pe.
    threshold_pe : float
        :math:`q_{thr}`, pe.

    Returns
    -------
    (D,) bool array

    Example
    -------
    >>> active_modules(np.array([[1.0, 0.0, 0.5], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]]),
    ...                reachable=np.array([True, True, False]),
    ...                prompt_charge_pe=np.array([1.0, 0.1, 0.0]), threshold_pe=1.0).tolist()
    [True, False, False]
    """
    computable = reachable | (prompt_charge_pe > 0)
    if threshold_pe == 0:
        return computable
    return computable & (charge_pe.sum(axis=1) >= threshold_pe)


def ge2_bins(spectrum_pe: np.ndarray, *, omega_per_ns: np.ndarray, output_omega_per_ns: np.ndarray,
             time_origin_ns: np.ndarray, relative_time_edges_ns: np.ndarray) -> np.ndarray:
    r"""Step 4: the order :math:`\ge 2` light of every bin, from its spectrum.

    .. math::
        u_{d}(\omega) = N_d(\omega)\, e^{-i\omega t_d}, \qquad
        q_{d,j} = \mathrm{Re} \sum_i K_{ji}\, \tilde u_d(\omega'_i),

    with :math:`\tilde u` the cubic spline of :math:`u` (real and imaginary
    parts separately) at the readout frequencies :math:`\omega'` when they
    differ from the computed ones, and :math:`K` the bin kernel of
    :func:`lighthit.readout.inverse_bins`. The origin is removed first so
    that the spline interpolates a slowly varying function. The two grids
    are compared value by value: a readout grid of the same length but with
    other frequencies is interpolated too, not read as the computed one.

    Parameters
    ----------
    spectrum_pe : (W, D) complex array
        :math:`N_d(\omega)` on the absolute clock, pe.
    omega_per_ns : (W,) array
        :math:`\omega`, rad/ns, from 0.
    output_omega_per_ns : (W',) array
        :math:`\omega'`, rad/ns.
    time_origin_ns : (D,) array
        :math:`t_d`, ns.
    relative_time_edges_ns : (B + 1,) array
        ns, relative to :math:`t_d`.

    Returns
    -------
    (D, B) array
        :math:`q_{d,j}`, pe.

    Example
    -------
    A flash of 1 pe at 9.5 ns, :math:`N(\omega) = e^{9.5 i\omega}`, read with
    its origin at 2 ns falls into the bin 5-10 ns:

    >>> omega = np.linspace(0.0, 12.0, 1201)
    >>> bins = ge2_bins(np.exp(9.5j * omega)[:, None], omega_per_ns=omega, output_omega_per_ns=omega,
    ...                 time_origin_ns=np.array([2.0]),
    ...                 relative_time_edges_ns=np.array([0.0, 5.0, 10.0, 15.0]))
    >>> np.round(bins, 2).tolist()
    [[0.0, 1.0, 0.0]]
    """
    relative = spectrum_pe * np.exp(-1j * omega_per_ns[:, None] * time_origin_ns[None, :])
    if not np.array_equal(omega_per_ns, output_omega_per_ns):
        from scipy.interpolate import CubicSpline
        relative = (CubicSpline(omega_per_ns, relative.real, axis=0)(output_omega_per_ns)
                    + 1j * CubicSpline(omega_per_ns, relative.imag, axis=0)(output_omega_per_ns))
    return inverse_bins(output_omega_per_ns, relative, relative_time_edges_ns)


def prompt_metadata(prompt: PromptTransportResponse) -> dict:
    """The entries of the hybrid metadata that describe the prompt orders 0 and 1.

    Parameters
    ----------
    prompt : lighthit.prompt_response.PromptTransportResponse

    Returns
    -------
    dict
        ``prompt_bins``, ``prompt_algorithm``, ``prompt_order1_level``,
        ``prompt_timings``, ``prompt_batch_screen``,
        ``prompt_order1_backward_profile`` and
        ``inactive_order1_charge_may_be_coarse``.

    Example
    -------
    >>> from types import SimpleNamespace
    >>> prompt = SimpleNamespace(metadata={"prompt_algorithm": "grouped", "order1_level": [2, 1]})
    >>> prompt_metadata(prompt)["inactive_order1_charge_may_be_coarse"]
    True
    """
    return {
        "prompt_bins": "orders 0 and 1 integrated in physical time",
        "prompt_algorithm": prompt.metadata["prompt_algorithm"],
        "prompt_order1_level": prompt.metadata["order1_level"],
        "prompt_timings": prompt.metadata.get("timings"),
        "prompt_batch_screen": prompt.metadata.get("order1_batch_screen"),
        "prompt_order1_backward_profile": prompt.metadata.get("order1_backward_profile"),
        "inactive_order1_charge_may_be_coarse": bool(np.any(
            np.asarray(prompt.metadata["order1_level"]) == 1)),
    }
