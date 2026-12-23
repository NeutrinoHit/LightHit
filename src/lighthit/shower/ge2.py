r"""Order :math:`\ge 2` of a shower: the axial-slice basis in the node bands, its folded response and its predictor.

Why
---
The shower route (:mod:`lighthit.shower.api`) needs the order :math:`\ge 2`
light of a Geant4 shower at every OM: its charge (:math:`\omega = 0`) to
decide which OMs reach the threshold, and its spectrum at all frequencies
for the active ones. Three economies make it fast:

* the basis is compiled only in the node bands of the band fold
  (:class:`lighthit.band_fold.BandFold`) and applied with the folded kernels,
  which carry the other wavelength nodes;
* the charge of every OM in reach is first *predicted* from the basis
  collapsed to a few points; the exact charge is computed only where the
  threshold decision depends on it;
* steps that emit long after the light front (neutron captures, decays) are
  grouped by delay, so that they do not alias into the readout window.

Notation
--------
==========================  ================================================================  ============
symbol                      name in the code                                                  unit
==========================  ================================================================  ============
:math:`b`                   node band (``fold.bands``)                                        1
:math:`a_b`                 ``fold.scale[b]`` = :math:`w_b\eta_b`                             nm
                            :math:`w_b`: wavelength quadrature weight of node band :math:`b`
                            (nm); :math:`\eta_b`: OM spectral efficiency there (1);
                            see :class:`lighthit.band_fold.BandFold`
:math:`\tilde K_b`          folded kernel of node :math:`b`, per photon and unit area         m\ :sup:`-2`
:math:`A_{b,p}`             channels of point :math:`p` (photons per nm) times :math:`a_b`    photons
:math:`S_d`                 effective area of OM :math:`d`                                    m\ :sup:`2`
:math:`\mathbf n_d`         look direction of OM :math:`d`                                    1
:math:`\alpha`              acceptance coefficients of the OM                                 1
:math:`(r_{min}, r_{max})`  ``radial_window_m`` of the kernels                                m
:math:`\omega`              ``omega_per_ns``, angular frequency                               rad/ns
:math:`N_d(\omega)`         result of :func:`apply_folded`                                    pe
:math:`h_c`                 ``cell_m`` of :func:`collapse`                                    m
:math:`(\mathbf x_0, t_0)`  start of the earliest step                                        m, ns
:math:`\delta_i`            delay of step :math:`i`                                           ns
:math:`n_{g,max}`           largest group index                                               1
:math:`e_B`                 end of the readout window                                         ns
readout origin              :math:`t_0 + n_g|\mathbf x_d - \mathbf x_0|/c` for OM :math:`d`   ns
==========================  ================================================================  ============

Method
------
1. **Delay groups** (:func:`delay_groups`): the delay of a step behind the
   light front,

   .. math::
       \delta_i = t_i - t_0 - |\mathbf x_i - \mathbf x_0|/c ;

   the steps with :math:`\delta_i` up to ``prompt_delay_ns`` are prompt,
   the later ones are grouped in cells of ``cell_ns``, each with its own
   clock shift, and the steps whose light cannot reach the window add only
   to the charge. The route sets ``prompt_delay_ns`` =
   ``ShowerConfig.prompt_delay_ns`` (20 ns) and ``cell_ns`` =
   ``ShowerConfig.delayed_cell_ns`` (20 ns), both chosen by hand and not
   measured, and ``window_end_ns`` = the last readout bin edge
   :math:`e_B`.
   The late cells are many and dim: the 37 cells of a 10 TeV pion bring
   0.55 of 3288 pe, each cell less than 0.003 pe to any OM. The charge of
   every cell at every OM is computed; its pulse shape is that of all cells
   together, unless the cell is bright (:func:`delayed_spectra`).
2. **Node sources** (:func:`node_sources`): the basis of each node band
   :math:`b`, compiled as in the per-band route (threshold, cone and yield of
   band :math:`b`, :func:`lighthit.spectral_bands.band_field`; stencils on
   the shower axis; a slice within :math:`\rho_{thin}` =
   ``ShowerBasis.stencil_threshold_m`` = 0.03 m rms of the axis keeps one
   point), times :math:`a_b`.
3. **Predictor** (:func:`collapse`): the zero-frequency channels summed in
   cubes of side :math:`h_c` (``ShowerConfig.predictor_cell_m`` = 2 m), one
   point per cube at the centroid of :math:`|A_{b,p,00}|`.
4. **Response** (:func:`apply_folded`):

   .. math::
       N_d(\omega) = S_d \sum_b
       \sum_{p:\ r_{min} \le |\mathbf x_d - \mathbf x_p| \le r_{max}}
       \tilde K_b(\mathbf x_d - \mathbf x_p, \mathbf n_d; \alpha, \omega)
       \cdot A_{b,p}(\omega),

   one geometry per pair when the node bands share their points. Points
   nearer than :math:`r_{min}` are computed by :mod:`lighthit.near_field`.

The route (:func:`lighthit.shower.api.transport_shower`) applies step 4 to
the collapsed sources for every OM in reach, adds the light that
``ShowerConfig.predictor_safety`` (2) times the predicted charge may
bring to the threshold decision, and computes the exact charge only for the
OMs that this makes candidates. If an exact charge exceeds that many times
its prediction, every OM gets the exact charge.

Measured on a Geant4 electron of 10 GeV in synthetic water
(``scripts/shower_ge2_settings.py``): with :math:`h_c` = 2 m the predictor
has 10 points and the exact charge is 0.986 to 1.080 times the predicted one
(0.994 to 1.037 with 0.5 m and 33 points), well inside the factor 2. Counted
are the nine of twelve OMs with a positive order :math:`\ge 2` charge of at
least 1e-2 of the largest; the coarse tables of the measurement
(:math:`L = 6`) give the three others a negative or nearly vanishing charge.
The effect of :math:`\rho_{thin}` is given at
``ShowerBasis.stencil_threshold_m``. The fold against the per-band sum:
:mod:`lighthit.band_fold`. The figures of the steps: docs/shower-route.md,
"Order >=2 step by step".
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numba
import numpy as np

from ..axial_slices import compile_axial_slices
from ..basis_response import response_per_band
from ..constants import C_VACUUM_M_PER_NS
from ..spectral_bands import band_field

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from ..axial_source import AxialSource, AxisFrame
    from ..band_fold import BandFold
    from ..shower_basis import ShowerBasis
    from ..sources import SpectralLightElements
    from ..transport import TransportKernel

__all__ = ["ELEMENTS_PER_THREAD", "DelayGroups", "DelayedGroup", "apply_folded", "collapse",
           "delay_groups", "DelayedSpectra", "delayed_spectra", "node_sources"]

#: :func:`node_sources` compiles on at most one Numba thread per this many
#: elements: a delayed group of a few hundred steps does not pay for waking
#: every thread. With this rule the basis compile of a 1 TeV pi+ on 64
#: threads took 14 s instead of 21 s; only this rule
#: and all threads were timed, the value 20000 itself was chosen by hand and
#: not varied. The compiled sources do not depend on the thread count
#: (``tests/test_shower_ge2.py``).
ELEMENTS_PER_THREAD = 20000


@dataclass(frozen=True)
class DelayedGroup:
    """Steps that emit within one delay cell, and the clock shift of the cell.

    Attributes
    ----------
    mask : (N,) bool array
        The steps.
    shift_ns : float
        Smallest delay in the cell, ns.
    """
    mask: np.ndarray
    shift_ns: float


@dataclass(frozen=True)
class DelayGroups:
    r"""The steps of a shower split by delay behind its light front (step 1).

    Attributes
    ----------
    prompt : (N,) bool array
        :math:`\delta_i \le` ``prompt_delay_ns``: the source's own clock.
    delayed : list of DelayedGroup
        Later steps whose light can reach the window, by delay cell.
    beyond : (N,) bool array
        Later steps whose light cannot reach the window: charge only.
    """
    prompt: np.ndarray
    delayed: list[DelayedGroup]
    beyond: np.ndarray


def delay_groups(elements: SpectralLightElements, *, prompt_delay_ns: float, cell_ns: float,
                 window_end_ns: float, group_index_max: float) -> DelayGroups:
    r"""Step 1: split the steps by their emission delay behind the light front.

    .. math::
        \delta_i = t_i - t_0 - \frac{|\mathbf x_i - \mathbf x_0|}{c},

    with :math:`(\mathbf x_0, t_0)` the start of the earliest step. A step
    with :math:`\delta_i` up to ``prompt_delay_ns`` is prompt. A later step
    lies in cell :math:`\lfloor \delta_i/\Delta \rfloor` of width
    :math:`\Delta` = ``cell_ns``. Its light arrives at an OM, counted from
    that OM's readout origin, not before

    .. math::
        \delta_i - (n_{g,max} - 1)\, \frac{|\mathbf x_i - \mathbf x_0|}{c} ,

    so a step for which this exceeds :math:`e_B` is ``beyond``.

    The bound follows from the triangle inequality. The readout origin of
    OM :math:`d` is :math:`t_0 + n_g |\mathbf x_d - \mathbf x_0|/c`
    (:func:`lighthit.hybrid_orders.readout_origins`, :math:`n_g` the group
    index of the fastest light) and the light of step :math:`i` arrives at
    :math:`t_i + n_g |\mathbf x_d - \mathbf x_i|/c` at the earliest. With
    :math:`|\mathbf x_d - \mathbf x_0| \le |\mathbf x_d - \mathbf x_i| +
    |\mathbf x_i - \mathbf x_0|`, the arrival minus the origin is at least

    .. math::
        t_i - t_0 - n_g \frac{|\mathbf x_i - \mathbf x_0|}{c}
        = \delta_i - (n_g - 1) \frac{|\mathbf x_i - \mathbf x_0|}{c}
        \ge \delta_i - (n_{g,max} - 1) \frac{|\mathbf x_i - \mathbf x_0|}{c},

    for every OM and for :math:`n_g \le n_{g,max}`.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        The steps of the shower, with ``start_m`` and ``start_ns``.
    prompt_delay_ns : float
        Largest delay :math:`\delta_i` of a step that keeps the clock of the
        source, ns (``ShowerConfig.prompt_delay_ns``).
    cell_ns : float
        :math:`\Delta`, width of a delay cell, ns (``ShowerConfig.delayed_cell_ns``).
    window_end_ns : float
        :math:`e_B`, end of the readout window, ns.
    group_index_max : float
        :math:`n_{g,max}`, the largest group index of the spectrum.

    Returns
    -------
    DelayGroups

    Example
    -------
    Three steps on a line, the last two 100 ns and 10 µs behind the front:

    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 3.0).to_elements(step_m=1.0)
    >>> flight = steps.start_m[:, 2] / C_VACUUM_M_PER_NS
    >>> steps = replace(steps, start_ns=flight + [0.0, 100.0, 1e4])
    >>> groups = delay_groups(steps, prompt_delay_ns=20.0, cell_ns=20.0, window_end_ns=1000.0,
    ...                       group_index_max=1.4)
    >>> groups.prompt.tolist(), [group.mask.tolist() for group in groups.delayed], groups.beyond.tolist()
    ([True, False, False], [[False, True, False]], [False, False, True])
    """
    first = int(np.argmin(elements.start_ns))
    distance_m = np.linalg.norm(elements.start_m - elements.start_m[first], axis=1)
    flight_ns = distance_m / C_VACUUM_M_PER_NS
    delay_ns = elements.start_ns - elements.start_ns[first] - flight_ns
    prompt = delay_ns <= prompt_delay_ns
    earliest_arrival_ns = delay_ns - (group_index_max - 1.0) * flight_ns
    beyond = ~prompt & (earliest_arrival_ns > window_end_ns)
    within = ~prompt & ~beyond
    delayed = []
    if np.any(within):
        cells = np.floor(delay_ns / cell_ns).astype(np.int64)
        for cell in np.unique(cells[within]):
            mask = within & (cells == cell)
            delayed.append(DelayedGroup(mask=mask, shift_ns=float(delay_ns[mask].min())))
    return DelayGroups(prompt=prompt, delayed=delayed, beyond=beyond)


@dataclass(frozen=True)
class DelayedSpectra:
    """Spectra of the delay cells (:func:`delayed_spectra`).

    Attributes
    ----------
    spectra : (G, W, D) complex array
        Spectrum of every cell at every OM on the absolute clock, pe.
    exact : (G, D) bool array
        The pairs computed by themselves.
    """
    spectra: np.ndarray
    exact: np.ndarray


def delayed_spectra(charge_pe: np.ndarray, *, together: np.ndarray, shift_ns: np.ndarray,
                    omega_per_ns: np.ndarray, exact_pe: float,
                    exact: Callable[[int, np.ndarray], np.ndarray]) -> DelayedSpectra:
    r"""Step 1: the spectra of the delay cells from their charges and one common pulse shape.

    With :math:`q_{gd}` the charge of cell :math:`g` at OM :math:`d`,
    :math:`\delta_g` its clock shift and :math:`P_{gd}(\omega)` its spectrum on
    its own clock, the steps of all cells together, each on the clock of its
    cell, give :math:`T_d = \sum_g P_{gd}`. The bright pairs,
    :math:`q_{gd} \ge q_{ex}`, are computed by themselves; the others share
    the shape of what is left,

    .. math::
        R_d = T_d - \sum_{g\ bright} P_{gd}, \qquad
        P_{gd}(\omega) \approx \frac{q_{gd}}{R_d(0)}\, R_d(\omega) .

    The charge of every cell is kept. The arrival times of a cell inside its
    pulse, of some 10 ns, are those of the mean over the cells.

    Parameters
    ----------
    charge_pe : (G, D) array
        :math:`q_{gd}`, pe.
    together : (W, D) complex array
        :math:`T_d(\omega)`, pe.
    shift_ns : (G,) array
        :math:`\delta_g`, ns.
    omega_per_ns : (W,) array
        Frequencies, rad/ns, the first zero.
    exact_pe : float
        :math:`q_{ex}`, pe.
    exact : callable
        ``exact(g, oms)`` gives the spectrum of cell ``g`` at the OMs of the
        index array ``oms``, on the absolute clock, shape (W, len(oms)).

    Returns
    -------
    DelayedSpectra

    Example
    -------
    Two cells of one OM, 1 and 3 pe, whose pulses are the same: the common
    shape is exact.

    >>> omega = np.array([0.0, 0.1])
    >>> pulse = np.array([[1.0], [0.5]])
    >>> cells = delayed_spectra(np.array([[1.0], [3.0]]), together=4 * pulse, shift_ns=np.array([0.0, 0.0]),
    ...                         omega_per_ns=omega, exact_pe=10.0, exact=None)
    >>> cells.spectra[:, :, 0].real.tolist(), cells.exact.any()
    ([[1.0, 0.5], [3.0, 1.5]], np.False_)
    """
    charge = np.asarray(charge_pe, float)
    clock = np.exp(1j * np.asarray(omega_per_ns)[None, :] * np.asarray(shift_ns)[:, None])
    bright = charge >= exact_pe
    # no common shape where the dim cells together bring no light
    dim_charge = np.where(bright, 0.0, charge).sum(axis=0)
    bright |= ~(dim_charge > 0)
    spectra = np.zeros((len(charge), *np.shape(together)), complex)
    left = np.array(together, complex)
    for g in range(len(charge)):
        oms = np.flatnonzero(bright[g])
        if len(oms):
            spectra[g][:, oms] = exact(g, oms)
            left[:, oms] -= spectra[g][:, oms] * np.conj(clock[g])[:, None]
    # rounding can leave nothing of a few dim cells: they take the shape of all cells
    left = np.where(left[0].real > 0, left, together)
    left_pe = left[0].real
    shape = np.where(left_pe > 0, left / np.where(left_pe > 0, left_pe, 1.0), 0.0)
    for g in range(len(charge)):
        oms = np.flatnonzero(~bright[g])
        spectra[g][:, oms] = charge[g, oms] * shape[:, oms] * clock[g][:, None]
    return DelayedSpectra(spectra=spectra, exact=bright)


@contextmanager
def _numba_threads_for(element_count: int) -> Iterator[None]:
    """Run the block on at most one Numba thread per :data:`ELEMENTS_PER_THREAD` elements.

    The thread count of the caller is restored on exit, also after an error.
    """
    previous = numba.get_num_threads()
    numba.set_num_threads(max(1, min(previous, element_count // ELEMENTS_PER_THREAD)))
    try:
        yield
    finally:
        numba.set_num_threads(previous)


def _compile_emitting_bands(kernel: TransportKernel, elements: SpectralLightElements, *,
                            basis: ShowerBasis, fold: BandFold, omega_per_ns: np.ndarray,
                            frame: AxisFrame) -> dict[int, AxialSource]:
    """The axial-slice basis of every node band in which a step emits, not yet scaled."""
    wavelength_nm = np.asarray(kernel.wavelength.wavelength_nm, float)
    compiled = {}
    with _numba_threads_for(len(elements)):
        for band in fold.bands:
            field = band_field(elements, float(wavelength_nm[band]),
                               float(fold.phase_index[band]))
            if field is None:
                continue
            compiled[band] = compile_axial_slices(
                field, int(kernel.config.source_degree), omega_per_ns,
                azimuthal_degree=int(kernel.config.azimuthal_degree), cell_m=basis.cell_m,
                axial_order=basis.axial_order, transverse=basis.transverse,
                stencil_m=basis.stencil_m, stencil_threshold_m=basis.stencil_threshold_m,
                time_step_ns=basis.time_step_ns, time_deposit=basis.time_deposit, frame=frame)
    return compiled


def node_sources(kernel: TransportKernel, elements: SpectralLightElements, *, basis: ShowerBasis,
                 fold: BandFold, omega_per_ns: np.ndarray, frame: AxisFrame) -> list[AxialSource]:
    r"""Step 2: the axial-slice basis of every node band :math:`b`, times :math:`a_b`.

    1. The light field of band :math:`b` (:func:`lighthit.spectral_bands.band_field`).
    2. Its axial-slice basis on the axis of ``frame``
       (:func:`lighthit.axial_slices.compile_axial_slices`).
    3. A node band in which no step emits gets zero channels on the points
       of another band.
    4. The channels are multiplied by :math:`a_b` = ``fold.scale[b]``.

    Each band has its own threshold, cone, yield and thin-slice centroids,
    so the point sets of the bands may differ slightly. The channel
    :math:`(\ell, m) = (0, 0)` at :math:`\omega = 0` is the photon yield of
    the band per nm times :math:`Y_{00} = 1/\sqrt{4\pi}`.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Wavelengths of the node bands, source degree :math:`L_s` and :math:`M`.
    elements : lighthit.sources.SpectralLightElements
        The steps of the shower (or of one delay group).
    basis : lighthit.shower_basis.ShowerBasis
        Cells, stencils and time deposit of the compilation.
    fold : lighthit.band_fold.BandFold
        The node bands, their phase index and the scale :math:`a_b`.
    omega_per_ns : (W,) array
        Angular frequencies of the spectrum, rad/ns.
    frame : lighthit.axial_source.AxisFrame
        Axis frame of the shower, on which the stencils sit.

    Returns
    -------
    list of lighthit.axial_source.AxialSource
        One per node band, in the order of ``fold.bands``.

    Raises
    ------
    ValueError
        No step emits in any node band.

    Example
    -------
    A 2 m track: the 00 channel at :math:`\omega = 0`, divided by :math:`a_b`
    and :math:`Y_{00}`, is the photon yield of the band.

    >>> from lighthit.axial_source import AxisFrame
    >>> from lighthit.band_fold import BandFold
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> from lighthit.shower_basis import ShowerBasis
    >>> from lighthit.sources import CherenkovTrack
    >>> from lighthit.spectral_bands import band_field
    >>> kernel = example_ge2_kernel()
    >>> steps = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=0.5)
    >>> fold = BandFold.of(kernel, rank=1)
    >>> sources = node_sources(kernel, steps, basis=ShowerBasis(), fold=fold, omega_per_ns=np.zeros(1),
    ...                        frame=AxisFrame.of(steps.field(0)))
    >>> len(sources) == len(fold.bands)
    True
    >>> band = fold.bands[0]
    >>> yield_per_nm = band_field(steps, float(kernel.wavelength.wavelength_nm[band]),
    ...                           float(fold.phase_index[band])).photons.sum()
    >>> channel_00 = sources[0].channels[:, 0, 0].sum().real
    >>> round(float(channel_00 * np.sqrt(4 * np.pi) / fold.scale[band] / yield_per_nm), 6)
    1.0
    """
    compiled = _compile_emitting_bands(kernel, elements, basis=basis, fold=fold,
                                       omega_per_ns=omega_per_ns, frame=frame)
    if not compiled:
        raise ValueError("no element emits in any node band")
    template = next(iter(compiled.values()))
    dark = replace(template, channels=np.zeros_like(template.channels))
    sources = []
    for band in fold.bands:
        item = compiled.get(band, dark)
        sources.append(replace(item, channels=item.channels * fold.scale[band]))
    return sources


def _collapse_one(item: AxialSource, cell_m: float) -> AxialSource:
    r"""One source reduced to one point per cube of side ``cell_m``, at :math:`\omega = 0`."""
    weight = np.abs(item.channels[:, 0, 0])
    coordinates = np.column_stack((item.z_m, item.transverse_m))
    keys = np.floor(coordinates / float(cell_m)).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = np.asarray(inverse).ravel()
    cubes = [np.flatnonzero(inverse == cube) for cube in range(int(inverse.max()) + 1)]
    z_m, transverse_m = [], []
    for cube in cubes:
        total = weight[cube].sum()
        share = (weight[cube] / total if total > 0
                 else np.full(len(cube), 1.0 / len(cube)))
        z_m.append(np.sum(share * item.z_m[cube]))
        transverse_m.append(share @ item.transverse_m[cube])
    channels_per_cube = np.ascontiguousarray(
        [item.channels[cube, :, :1].sum(axis=0) for cube in cubes])
    return replace(item, z_m=np.asarray(z_m), transverse_m=np.asarray(transverse_m),
                   channels=channels_per_cube)


def collapse(sources: list[AxialSource], cell_m: float) -> list[AxialSource]:
    r"""Step 3: the zero-frequency sources reduced to one point per cube of side :math:`h_c`.

    The points of each source are grouped by
    :math:`\lfloor (z, \mathbf t)/h_c \rfloor` in the shower frame; a cube
    keeps the sum of its channels at the centroid of the weights
    :math:`|A_{b,p,00}|` (equal weights when they all vanish). Exact for a
    source whose points share one cube and one position.

    Parameters
    ----------
    sources : list of lighthit.axial_source.AxialSource
        Node sources (:func:`node_sources`). The first frequency of every
        source must be :math:`\omega = 0`: the weights are taken from
        frequency index 0 and only that frequency is kept. (An
        ``AxialSource`` does not store its frequencies, so this is not
        checked.)
    cell_m : float
        :math:`h_c`, m.

    Returns
    -------
    list of lighthit.axial_source.AxialSource
        One frequency, :math:`\omega = 0`.

    Example
    -------
    >>> from lighthit.axial_slices import compile_axial_slices
    >>> from lighthit.sources import CherenkovTrack
    >>> field = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 3.0).to_elements(step_m=0.5).field(0)
    >>> source = compile_axial_slices(field, 2, [0.0], stencil_threshold_m=0.03)
    >>> reduced = collapse([source], cell_m=2.0)[0]
    >>> len(reduced.z_m) < len(source.z_m)
    True
    >>> bool(np.allclose(reduced.channels.sum(axis=0), source.channels.sum(axis=0)))
    True
    """
    return [_collapse_one(item, cell_m) for item in sources]


def _one_band(folded: dict, band: int) -> dict:
    """The folded bundle restricted to the band at position ``band`` of its node bands."""
    keep = slice(band, band + 1)
    return dict(folded, coefficients=folded["coefficients"][keep],
                absorption=folded["absorption"][keep], speed=folded["speed"][keep])


def apply_folded(folded: dict, sources: list[AxialSource], *, receivers_m: np.ndarray,
                 look_directions: np.ndarray, alpha: np.ndarray, area_m2: np.ndarray,
                 radial_window_m: tuple[float, float]) -> np.ndarray:
    r"""Step 4: the order :math:`\ge 2` spectrum of the node sources with the folded kernels.

    .. math::
        N_d(\omega) = S_d \sum_b
        \sum_{p:\ r_{min} \le |\mathbf x_d - \mathbf x_p| \le r_{max}}
        \tilde K_b(\mathbf x_d - \mathbf x_p, \mathbf n_d; \alpha, \omega)
        \cdot A_{b,p}(\omega),

    the sources already carrying :math:`a_b`. Points nearer than
    :math:`r_{min}` are computed by :mod:`lighthit.near_field`. When all node
    bands have the same points, one geometry per pair serves them
    (:func:`lighthit.basis_response.response_per_band`); otherwise each band
    is applied alone.

    Parameters
    ----------
    folded : dict
        Folded bundle (:func:`lighthit.band_fold.fold_bundle`), one band per
        node band. Besides the kernel coefficients it holds ``omega`` (the
        frequencies), ``absorption`` and ``speed`` (per band).
    sources : list of lighthit.axial_source.AxialSource
        :func:`node_sources` or :func:`collapse`.
    receivers_m, look_directions : (D, 3) arrays
        OM centres (m) and the directions :math:`\mathbf n_d` they look into.
    alpha : (L_A + 1,) array
        Acceptance coefficients.
    area_m2 : (D,) array
        :math:`S_d`, m\ :sup:`2`.
    radial_window_m : (2,) tuple
        :math:`(r_{min}, r_{max})`, m.

    Returns
    -------
    (W, D) complex array
        :math:`N_d(\omega)`, pe. No OM gives an array with ``D = 0``.

    Example
    -------
    A 2 m track of spectral cones and one OM 10 m away
    (:func:`lighthit.ge2_kernel_store.example_ge2_kernel`), folded on both of
    its wavelength nodes: the charge is that of the two bands applied one by
    one (the example of :func:`lighthit.spectral_hybrid.zero_frequency_pass`).

    >>> from dataclasses import replace
    >>> from lighthit.axial_source import AxisFrame
    >>> from lighthit.band_fold import BandFold, fold_bundle
    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> from lighthit.shower_basis import ShowerBasis
    >>> from lighthit.sources import CherenkovTrack
    >>> kernel = example_ge2_kernel()
    >>> fold = BandFold.of(kernel, rank=2)
    >>> folded = fold_bundle(kernel.ge2_kernel_store().bundle(kernel, [0, 1, 2]), fold)
    >>> steps = replace(CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=0.5),
    ...                 cone_model="spectral")
    >>> frame = AxisFrame.of(steps.field(0, phase_index=float(np.max(fold.phase_index))))
    >>> sources = node_sources(kernel, steps, basis=ShowerBasis(), fold=fold,
    ...                        omega_per_ns=kernel.config.omega_per_ns, frame=frame)
    >>> oms = kernel.detector
    >>> spectrum = apply_folded(folded, sources, receivers_m=oms.positions_m,
    ...                         look_directions=-oms.orientations, alpha=kernel.acceptance()["alpha"],
    ...                         area_m2=np.full(1, 0.15), radial_window_m=(2.0, 20.0))
    >>> spectrum.shape, round(float(spectrum[0, 0].real), 4)
    ((3, 1), 0.0526)
    """
    if not len(receivers_m):
        return np.zeros((len(folded["omega"]), 0), complex)
    out_scale = np.repeat(np.asarray(area_m2, float)[None, :], len(sources), axis=0)
    points_m = sources[0].points_m()
    shared_points = all(np.array_equal(item.points_m(), points_m) for item in sources[1:])
    if shared_points:
        return response_per_band(folded, sources, receivers_m=receivers_m,
                                 look_directions=look_directions, alpha=alpha,
                                 out_scale=out_scale, radial_window_m=radial_window_m)
    total = 0
    for band, item in enumerate(sources):
        total = total + response_per_band(
            _one_band(folded, band), [item], receivers_m=receivers_m,
            look_directions=look_directions, alpha=alpha, out_scale=out_scale[band:band + 1],
            radial_window_m=radial_window_m)
    return total
