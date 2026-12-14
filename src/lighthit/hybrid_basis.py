r"""Prompt orders 0 and 1 and order :math:`\ge 2` on the axial-slice basis of a source: the hybrid route.

Why
---
The muon route computes the slow pieces of a stopping muon, whose light
the primary-track atlases do not cover, as a source of their own: orders 0
and 1 by the prompt solver, order :math:`\ge 2` by the directional tables on
an axial-slice basis (``muon/ge2_beta_response.py``). The same route with
``representation="cells"`` is the cloud-in-cell reference of order
:math:`\ge 2` (the reference cases of ``experiments/harness``). Which order
comes from where, and why none is counted twice: :mod:`lighthit.hybrid_orders`.

Notation
--------
As in :mod:`lighthit.hybrid_orders` and :mod:`lighthit.basis_response`; in
addition

==========================  =================================  ===========================  =========
symbol                      name in the code                   meaning                      unit
==========================  =================================  ===========================  =========
:math:`b`                   index of ``wavelength_nm``         wavelength node              1
:math:`\lambda_b`           ``wavelength_nm``                  wavelength of the node       nm
:math:`w_b`                 ``kernel.wavelength.weight_nm``    quadrature weight            nm
:math:`\eta_b`              ``efficiency``                     OM efficiency                1
:math:`n_b`                 ``sample["phase_index"]``          phase index                  1
:math:`S_d`                 ``area_m2``                        effective area of OM *d*     m\ :sup:`2`
:math:`A^{(0)}_{p,\ell m}`  ``TwoFieldSource.field_c0``        channels of the yield        photons
                            ``.channels``                      field :math:`c_0`
:math:`A^{(2)}_{p,\ell m}`  ``TwoFieldSource.field_c2``        channels of the yield        photons
                            ``.channels``                      field :math:`-c_2`
:math:`K_{b,dp}(\omega)`    inside ``response_two_fields``     directional kernel of the    1
                                                               pair :math:`(d, p)`
:math:`q^{(\ge 2)}_d`       ``charge[:, GE2_COLUMN]``          order :math:`\ge 2` charge   pe
==========================  =================================  ===========================  =========

Method
------
:func:`transport_hybrid_basis` checks the arguments and sends a source with
spectral cones (each wavelength its own Cherenkov angle) to
:func:`lighthit.spectral_hybrid.transport_spectral_hybrid`. A source with
frozen cones (one angle for all wavelengths, ``cone_model="frozen"``) runs
:func:`frozen_cone_hybrid`:

1. **Elements** above threshold at the smallest phase index, in pieces
   (:func:`select_pieces`, :func:`lighthit.hybrid_orders.source_pieces`).
2. **Basis** of each piece (:func:`compile_two_fields`): the two Cherenkov
   yield fields on the same points, at all frequencies.
3. **Radial window** of each OM and the far-light screen
   (:func:`radial_windows`, :mod:`lighthit.radial_tail`).
4. **Readout origins** (:func:`lighthit.hybrid_orders.readout_origins`).
5. **Order** :math:`\ge 2` **charge** at :math:`\omega = 0` of every OM in
   reach, summed over the wavelength nodes,

   .. math::
       q^{(\ge 2)}_d = \sum_b w_b \eta_b S_d \sum_p \Bigl(
           \frac{A^{(0)}_p}{\lambda_b^2} - \frac{A^{(2)}_p}{\lambda_b^2 n_b^2}\Bigr) \cdot K_{b,dp}(0)

   (:func:`ge2_charge_at_zero_frequency`,
   :func:`lighthit.basis_response.response_two_fields`). The two fields come
   from the Frank-Tamm yield per wavelength of an element of length
   :math:`h`, :math:`dN/d\lambda \propto h\,\lambda^{-2}(1 - 1/(\beta^2 n^2))`,
   written as :math:`\lambda^{-2}(c_0 + c_2/n^2)` with :math:`c_0 \propto h`
   and :math:`c_2 = -c_0/\beta^2 \le 0` (for an element with a spread of
   :math:`\beta`, :math:`-c_0 \langle\beta^{-2}\rangle`;
   :meth:`lighthit.sources.SpectralLightElements.photon_density_per_nm`).
   The wavelength enters only through :math:`\lambda_b^{-2}` and
   :math:`(\lambda_b n_b)^{-2}`, so the channels :math:`A^{(0)}` of
   :math:`c_0` and :math:`A^{(2)}` of :math:`-c_2` are compiled once for all
   wavelengths. The minus sign of the formula is applied by
   ``response_two_fields``: the source of band :math:`b` is
   :math:`\sigma_{1,b} A^{(0)} - \sigma_{2,b} A^{(2)}` with
   :math:`\sigma_{1,b} = \lambda_b^{-2}` (``inverse_wavelength_sq_per_nm2``)
   and :math:`\sigma_{2,b} = (\lambda_b n_b)^{-2}`
   (``inverse_wavelength_index_sq_per_nm2``). The index 0 of the frequency
   grid is :math:`\omega = 0` (checked by :func:`check_zero_frequency_first`),
   so ``frequencies=slice(0, 1)`` selects the charge.
6. **Orders 0 and 1** by the prompt, with :math:`q^{(\ge 2)}` added to its
   selection of OMs.
7. **Active OMs** (:func:`lighthit.hybrid_orders.active_modules`).
8. **Order** :math:`\ge 2` **spectrum** at all frequencies for the active OMs
   (:func:`ge2_spectrum_of_active_modules`).
9. **Bins** (:func:`hybrid_bins`, :func:`lighthit.hybrid_orders.ge2_bins`).

The timings of the stages and the record of the run are plumbing, kept out of
the steps: :class:`StageTimer` and :func:`hybrid_metadata`.

Approximations: those of the basis (:mod:`lighthit.shower_basis`), of the
tables and of the frequency interpolation; measured in docs/accuracy.md.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from time import perf_counter
from typing import TYPE_CHECKING, Literal

import numpy as np

from .axial_slices import compile_axial_slices
from .axial_source import AxisFrame
from .basis_response import response_two_fields
from .ge2_kernel_store import Ge2KernelStore, frequency_indices
from .hybrid_orders import (ReadoutOrigins, SourcePiece, active_modules, check_prompt_clock,
                            ge2_bins, prompt_metadata, readout_origins, source_pieces)
from .radial_tail import (radial_window_counts, screen_radial_tail, spectral_attenuation,
                          two_field_photons)
from .shower_basis import ShowerBasis
from .sources import G4Shower, SpectralLightElements, SyntheticShower
from .spectral_hybrid import transport_spectral_hybrid

if TYPE_CHECKING:
    from .axial_source import AxialSource
    from .prompt import PromptConfig, PromptTransportResponse
    from .transport import HybridTransportResponse, TransportKernel

__all__ = ["DetectorArrays", "RadialWindows", "SelectedPieces", "StageTimer", "TwoFieldSource",
           "YieldScales", "check_zero_frequency_first", "compile_two_fields",
           "frozen_cone_hybrid", "ge2_charge_at_zero_frequency",
           "ge2_spectrum_of_active_modules", "hybrid_bins", "hybrid_metadata", "radial_windows",
           "select_pieces", "transport_hybrid_basis"]

#: Columns of the charge and of the bins: orders 0, 1 and :math:`\ge 2`.
ORDER_COLUMNS = 3

#: Column of order :math:`\ge 2`.
GE2_COLUMN = 2

Representation = Literal["basis", "cells"]
StencilCenter = Literal["axis", "centroid"]
NearPoints = Literal["raise", "exclude"]


def transport_hybrid_basis(kernel: TransportKernel, source: G4Shower | SyntheticShower | SpectralLightElements,
                           basis: ShowerBasis, *, frequency_nodes: int = 65,
                           prompt_config: PromptConfig | None = None,
                           store: Ge2KernelStore | None = None,
                           representation: Representation = "basis",
                           track_stencil_center: StencilCenter = "axis",
                           near_points: NearPoints = "raise") -> HybridTransportResponse:
    r"""Prompt orders 0 and 1 and order :math:`\ge 2` on the axial-slice basis of ``source``.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        The tables, the medium and the detector.
    source : G4Shower, SyntheticShower or SpectralLightElements
        The light to transport.
    basis : lighthit.shower_basis.ShowerBasis
        Settings of the axial-slice basis and of the far-light screen.
    frequency_nodes : int
        Table frequencies used (:func:`lighthit.ge2_kernel_store.frequency_indices`);
        65, all frequencies of the data bundle (``experiments/ideas/shower-frequency-nodes.toml``:
        33 raised order :math:`\ge 2` bin L1 from 0.309 % to 1.33 % on a 100 GeV electron).
    prompt_config : lighthit.prompt.PromptConfig, optional
        Orders 0 and 1; the prompt's default when None.
    store : lighthit.ge2_kernel_store.Ge2KernelStore, optional
        Prepared order :math:`\ge 2` kernels; ``kernel.ge2_kernel_store()``
        when None, for both cone models.
    representation : {"basis", "cells"}
        ``"basis"`` (:func:`lighthit.axial_slices.compile_axial_slices`) or
        ``"cells"``: the cloud-in-cell lattice of ``KernelConfig.cell_m``
        (:func:`lighthit.axial_fast.compile_axial_source_fast`), a reference.
    track_stencil_center : {"axis", "centroid"}
        Spectral cones only: ``"axis"``, or ``"centroid"`` to put the stencils
        of the ``track_uid`` piece on the centroids of its slices.
    near_points : {"raise", "exclude"}
        ``"raise"`` when a source point is closer than the table's
        :math:`r_{min}` to an OM, or ``"exclude"`` (spectral cones only) to
        leave it out of order :math:`\ge 2`; the caller adds its light
        (:mod:`lighthit.near_field`).

    Returns
    -------
    lighthit.transport.HybridTransportResponse
        Method ``"hybrid-basis"``; ``metadata`` records the basis, the
        radial window, the origins, the prompt and the timings.

    Example
    -------
    Orders 0 and 1 need the first-entry tables of a data bundle, whose build
    takes minutes; the call is therefore not run here (it is run in
    ``tests/test_hybrid_basis.py`` on small tables):

    >>> kernel = model.kernel(config)  # README.md, "Tables"  # doctest: +SKIP
    >>> response = transport_hybrid_basis(kernel, shower, ShowerBasis())  # doctest: +SKIP
    >>> response.method, response.charge_components_pe.shape == (len(kernel.detector), 3)  # doctest: +SKIP
    ('hybrid-basis', True)

    A source that is not a shower is refused before any table is read:

    >>> from lighthit.ge2_kernel_store import example_ge2_kernel
    >>> transport_hybrid_basis(example_ge2_kernel(), None, ShowerBasis())
    Traceback (most recent call last):
    ...
    TypeError: the shower basis requires a shower source
    """
    if representation not in ("basis", "cells"):
        raise ValueError("representation must be 'basis' or 'cells'")
    if near_points not in ("raise", "exclude"):
        raise ValueError("near_points must be 'raise' or 'exclude'")
    if not isinstance(source, (G4Shower, SyntheticShower, SpectralLightElements)):
        raise TypeError("the shower basis requires a shower source")
    if not isinstance(basis, ShowerBasis):
        raise TypeError("basis must be a ShowerBasis")
    store = kernel.ge2_kernel_store() if store is None else store
    elements = source if isinstance(source, SpectralLightElements) else source.elements
    options = dict(frequency_nodes=frequency_nodes, prompt_config=prompt_config, store=store,
                   representation=representation)
    if elements.cone_model == "spectral":
        return transport_spectral_hybrid(kernel, source, elements=elements, basis=basis,
                                         track_stencil_center=track_stencil_center,
                                         near_points=near_points, **options)
    if near_points != "raise":
        raise ValueError("near_points='exclude' requires the spectral cone model")
    if track_stencil_center != "axis":
        raise ValueError("track_stencil_center='centroid' requires the spectral cone model")
    if basis.apply_tolerance_pe:
        raise ValueError("apply_tolerance_pe requires the spectral cone model")
    if basis.track_uid is not None and representation != "basis":
        raise ValueError("track_uid is supported only by the shower basis")
    return frozen_cone_hybrid(kernel, source, elements=elements, basis=basis, **options)


# ---------------------------------------------------------------------------
# Steps 1-2: the pieces and their basis
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SelectedPieces:
    r"""The elements above the Cherenkov threshold, in pieces (step 1).

    Attributes
    ----------
    elements : lighthit.sources.SpectralLightElements
        The elements of the source above threshold at the smallest phase index.
    pieces : list of lighthit.hybrid_orders.SourcePiece
        The elements split into pieces, each with its own basis settings.
    degree : int
        Source degree :math:`L_s`.
    original_coefficient : float
        :math:`\sum_i c_{0,i}` before the elements below threshold were dropped, photons nm.
    """
    elements: SpectralLightElements
    pieces: list[SourcePiece]
    degree: int
    original_coefficient: float

    @property
    def coefficient_fraction_dropped(self) -> float:
        r"""Fraction :math:`1 - \sum_i c_{0,i} / \sum_i^{all} c_{0,i}` of the light dropped below threshold."""
        return 1 - float(self.elements.coefficient0.sum()) / self.original_coefficient


def select_pieces(kernel: TransportKernel, elements: SpectralLightElements, *,
                  basis: ShowerBasis, smallest_phase_index: float) -> SelectedPieces:
    r"""Step 1: the elements with :math:`\beta n_{min} > 1`, in pieces.

    The cone :math:`\cos\theta_c = 1/(\beta n)` of an element exists at a
    node :math:`b` only if :math:`\beta n_b > 1`. The route keeps the elements
    for which it exists at every node, that is :math:`\beta n_{min} > 1` at the
    smallest phase index :math:`n_{min}`; the light of the others is dropped,
    and its fraction is reported
    (:attr:`SelectedPieces.coefficient_fraction_dropped`).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Gives the source degree and the azimuthal degree of the basis.
    elements : lighthit.sources.SpectralLightElements
        All elements of the source.
    basis : lighthit.shower_basis.ShowerBasis
        Splits the elements into pieces (:func:`lighthit.hybrid_orders.source_pieces`).
    smallest_phase_index : float
        :math:`n_{min}` over the wavelength nodes.

    Returns
    -------
    SelectedPieces

    Raises
    ------
    ValueError
        No element is above threshold.
    """
    valid = elements.beta * smallest_phase_index > 1
    if not np.any(valid):
        raise ValueError("source is below Cherenkov threshold over the wavelength range")
    original_coefficient = float(elements.coefficient0.sum())
    if not np.all(valid):
        elements = elements.subset(valid)
    pieces = source_pieces(elements, basis, int(kernel.config.azimuthal_degree))
    return SelectedPieces(elements=elements, pieces=pieces,
                          degree=int(kernel.config.source_degree),
                          original_coefficient=original_coefficient)


@dataclass(frozen=True)
class TwoFieldSource:
    r"""The basis of one piece: the two Cherenkov yield fields on the same points (step 2).

    Attributes
    ----------
    piece : lighthit.hybrid_orders.SourcePiece
        The piece of the source.
    field_c0 : lighthit.axial_source.AxialSource
        Channels :math:`A^{(0)}` of the field :math:`c_0`.
    field_c2 : lighthit.axial_source.AxialSource
        Channels :math:`A^{(2)}` of the field :math:`-c_2`.
    """
    piece: SourcePiece
    field_c0: AxialSource
    field_c2: AxialSource


def compile_two_fields(piece: SourcePiece, basis: ShowerBasis, *, degree: int,
                       omega_per_ns: np.ndarray, representation: Representation,
                       lattice_cell_m: float) -> TwoFieldSource:
    r"""Step 2: the basis of the two yield fields of a piece, in the frame of its field :math:`c_0`.

    Parameters
    ----------
    piece : lighthit.hybrid_orders.SourcePiece
        Elements and basis settings of the piece.
    basis : lighthit.shower_basis.ShowerBasis
        Settings of the axial-slice basis.
    degree : int
        Source degree :math:`L_s`.
    omega_per_ns : (W,) array
        rad/ns.
    representation : {"basis", "cells"}
        ``"basis"`` or ``"cells"``.
    lattice_cell_m : float
        Cell of the cloud-in-cell lattice (``"cells"``), m.

    Returns
    -------
    TwoFieldSource

    Example
    -------
    >>> from lighthit.hybrid_orders import SourcePiece
    >>> from lighthit.sources import CherenkovTrack
    >>> steps = CherenkovTrack([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0).to_elements(step_m=0.5)
    >>> piece = SourcePiece(label="whole source", elements=steps, azimuthal_degree=0,
    ...                     cell_m=0.25, transverse="stencil")
    >>> both = compile_two_fields(piece, ShowerBasis(), degree=2, omega_per_ns=np.zeros(1),
    ...                           representation="basis", lattice_cell_m=0.5)
    >>> both.field_c0.channels.shape == both.field_c2.channels.shape
    True
    """
    field0, field2 = piece.elements.field(0), piece.elements.field(2)
    frame = AxisFrame.of(field0)
    if representation == "basis":
        channels_c0, channels_c2 = compile_axial_slices(
            [field0, field2], degree, omega_per_ns, azimuthal_degree=piece.azimuthal_degree,
            cell_m=piece.cell_m, axial_order=basis.axial_order, transverse=piece.transverse,
            stencil_m=basis.stencil_m, stencil_threshold_m=basis.stencil_threshold_m,
            time_step_ns=basis.time_step_ns, time_deposit=basis.time_deposit, frame=frame)
    else:
        from .axial_fast import compile_axial_source_fast
        channels_c0, channels_c2 = (compile_axial_source_fast(
            field, degree, omega_per_ns, azimuthal_degree=piece.azimuthal_degree,
            cell_m=lattice_cell_m, element_order=2, frame=frame)
            for field in (field0, field2))
    return TwoFieldSource(piece=piece, field_c0=channels_c0, field_c2=channels_c2)


# ---------------------------------------------------------------------------
# Step 3: the radial windows
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DetectorArrays:
    r"""The OMs as arrays in the form that the sums read.

    Attributes
    ----------
    positions_m : (D, 3) array
        OM centres, m.
    look_directions : (D, 3) array
        OM axes :math:`\hat n_d`, the negative of the orientation.
    area_m2 : (D,) array
        Effective area :math:`S_d`, m\ :sup:`2`.
    alpha : (L_A + 1,) array
        Acceptance :math:`\alpha_\lambda`, sr.
    """
    positions_m: np.ndarray
    look_directions: np.ndarray
    area_m2: np.ndarray
    alpha: np.ndarray

    @classmethod
    def of(cls, kernel: TransportKernel) -> DetectorArrays:
        """The OMs of ``kernel.detector`` and the acceptance of ``kernel``."""
        detector = kernel.detector
        return cls(positions_m=detector.positions_m,
                   look_directions=np.ascontiguousarray(-detector.orientations, float),
                   area_m2=np.asarray(detector.effective_area_m2, float),
                   alpha=np.ascontiguousarray(kernel.acceptance()["alpha"], float))


@dataclass(frozen=True)
class RadialWindows:
    r"""The radial window of the sum and, per OM, the points that it keeps (step 3).

    Attributes
    ----------
    radial_min_m, radial_max_m : float
        Window :math:`[r_{min}, r_{max}]`, m: pairs outside are skipped.
    used : (D,) int array
        Points of all pieces with :math:`r_{min} \le r_{pd} \le r_{max}`.
    used_by_piece : list of (D,) int arrays
        The same count for each piece separately; an OM that a piece does not
        reach gets nothing from it.
    far : (D,) int array
        Points with :math:`r_{pd} > r_{max}`.
    tail_pe : (D,) array
        Estimate of the light of the far points, pe.
    radial_tail : dict
        Outcome of the screen of that estimate
        (:func:`lighthit.radial_tail.screen_radial_tail`).
    """
    radial_min_m: float
    radial_max_m: float
    used: np.ndarray
    used_by_piece: list[np.ndarray]
    far: np.ndarray
    tail_pe: np.ndarray
    radial_tail: dict

    @property
    def window_m(self) -> tuple[float, float]:
        """The window as ``(radial_min_m, radial_max_m)``, m."""
        return (self.radial_min_m, self.radial_max_m)


def radial_windows(kernel: TransportKernel, compiled: list[TwoFieldSource], *,
                   basis: ShowerBasis, detector: DetectorArrays,
                   efficiency_peak: float) -> RadialWindows:
    r"""Step 3: the radial window :math:`[r_{min}, r_{max}]` and the points of every piece in it.

    :math:`r_{min}` is the validated minimum of the tables, :math:`r_{max}`
    their maximum or ``basis.radial_high_m`` when that is smaller. A source
    point closer than :math:`r_{min}` to an OM is refused; the light of the
    points beyond :math:`r_{max}` is estimated and screened.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Tables, detector and wavelength nodes.
    compiled : list of TwoFieldSource
        The pieces of step 2.
    basis : lighthit.shower_basis.ShowerBasis
        ``radial_high_m`` and the policy of the far-light screen.
    detector : DetectorArrays
        The OMs.
    efficiency_peak : float
        :math:`\max_b \eta_b`, the bound used by the estimate of the far light.

    Returns
    -------
    RadialWindows

    Raises
    ------
    ValueError
        ``basis.radial_high_m`` is not inside the range of the tables, or a
        source point is closer than :math:`r_{min}` to an OM.
    """
    radial_min_m, table_max_m = kernel.config.radial_range_m
    radial_max_m = table_max_m if basis.radial_high_m is None else basis.radial_high_m
    if not radial_min_m < radial_max_m <= table_max_m:
        raise ValueError("basis radial_high_m must lie inside the kernel radial range")
    attenuation = spectral_attenuation(kernel)
    counts = [radial_window_counts(kernel, points_m=piece.field_c0.points_m(),
                                   photons=two_field_photons(kernel, piece.field_c0, piece.field_c2),
                                   receivers_m=detector.positions_m,
                                   radial_window_m=(radial_min_m, radial_max_m),
                                   attenuation=attenuation, efficiency=efficiency_peak)
              for piece in compiled]
    used = sum(count.used for count in counts)
    far = sum(count.far for count in counts)
    near = sum(count.near for count in counts)
    tail_pe = sum(count.tail_pe for count in counts)
    if np.any(near):
        raise ValueError(
            f"{int(np.count_nonzero(near))} OMs have source points closer than "
            f"the validated radial minimum {radial_min_m:g} m")
    return RadialWindows(radial_min_m=radial_min_m, radial_max_m=radial_max_m, used=used,
                         used_by_piece=[count.used for count in counts], far=far, tail_pe=tail_pe,
                         radial_tail=screen_radial_tail(tail_pe, basis, radial_max_m))


# ---------------------------------------------------------------------------
# Steps 5 and 8: order >= 2
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class YieldScales:
    r"""The weights of the wavelength nodes in the sum of the two fields (step 5).

    Attributes
    ----------
    inverse_wavelength_sq_per_nm2 : (B,) array
        :math:`\sigma_{1,b} = \lambda_b^{-2}`, 1/nm\ :sup:`2`: weight of field :math:`c_0`.
    inverse_wavelength_index_sq_per_nm2 : (B,) array
        :math:`\sigma_{2,b} = (\lambda_b n_b)^{-2}`, 1/nm\ :sup:`2`: weight of field :math:`-c_2`.
    out_scale_m2 : (B, D) array
        :math:`o_{b,d} = w_b \eta_b S_d`, nm m\ :sup:`2`.
    """
    inverse_wavelength_sq_per_nm2: np.ndarray
    inverse_wavelength_index_sq_per_nm2: np.ndarray
    out_scale_m2: np.ndarray

    @classmethod
    def of(cls, *, wavelength_nm: np.ndarray, phase_index: np.ndarray, weight_nm: np.ndarray,
           efficiency: np.ndarray, area_m2: np.ndarray) -> YieldScales:
        r"""The weights of the nodes :math:`\lambda_b` of phase index :math:`n_b`.

        Example
        -------
        Two nodes at 400 and 500 nm with :math:`n = 1.25`:

        >>> scales = YieldScales.of(wavelength_nm=np.array([400.0, 500.0]),
        ...     phase_index=np.array([1.25, 1.25]), weight_nm=np.array([2.0, 4.0]),
        ...     efficiency=np.array([0.5, 0.25]), area_m2=np.array([3.0]))
        >>> scales.inverse_wavelength_sq_per_nm2.tolist()
        [6.25e-06, 4e-06]
        >>> scales.inverse_wavelength_index_sq_per_nm2.tolist()
        [4e-06, 2.56e-06]
        >>> scales.out_scale_m2.tolist()
        [[3.0], [3.0]]
        """
        return cls(
            inverse_wavelength_sq_per_nm2=1.0 / wavelength_nm ** 2,
            inverse_wavelength_index_sq_per_nm2=1.0 / (wavelength_nm ** 2 * phase_index ** 2),
            out_scale_m2=(weight_nm * efficiency)[:, None] * area_m2[None, :])


def ge2_charge_at_zero_frequency(compiled: list[TwoFieldSource], windows: RadialWindows, *,
                                 bundle: dict, detector: DetectorArrays,
                                 scales: YieldScales) -> np.ndarray:
    r"""Step 5: :math:`q^{(\ge 2)}_d` of every OM in reach, from the first table frequency :math:`\omega = 0`.

    .. math::
        q^{(\ge 2)}_d = \sum_b w_b \eta_b S_d \sum_p \Bigl(
            \frac{A^{(0)}_p}{\lambda_b^2} - \frac{A^{(2)}_p}{\lambda_b^2 n_b^2}\Bigr)
            \cdot K_{b,dp}(0),

    summed over the pieces; only the first frequency of the channels is read.
    An OM with no point in the radial window of a piece gets nothing from it.

    Parameters
    ----------
    compiled : list of TwoFieldSource
        The pieces of step 2, at all frequencies.
    windows : RadialWindows
        Step 3; ``used_by_piece`` says which OMs a piece reaches.
    bundle : dict
        Prepared order :math:`\ge 2` kernels
        (:meth:`lighthit.ge2_kernel_store.Ge2KernelStore.bundle`).
    detector : DetectorArrays
        The OMs.
    scales : YieldScales
        The weights of the wavelength nodes.

    Returns
    -------
    (D,) array
        :math:`q^{(\ge 2)}_d`, pe; zero for an OM no piece reaches.
    """
    charge_pe = np.zeros(len(detector.positions_m))
    for piece, used in zip(compiled, windows.used_by_piece, strict=True):
        reached = np.flatnonzero(used > 0)
        if not len(reached):
            continue
        at_zero_c0 = replace(piece.field_c0, channels=np.ascontiguousarray(
            piece.field_c0.channels[:, :, :1]))
        at_zero_c2 = replace(piece.field_c2, channels=np.ascontiguousarray(
            piece.field_c2.channels[:, :, :1]))
        charge_pe[reached] += response_two_fields(
            bundle, at_zero_c0, at_zero_c2, receivers_m=detector.positions_m[reached],
            look_directions=detector.look_directions[reached], alpha=detector.alpha,
            first_scale=scales.inverse_wavelength_sq_per_nm2,
            second_scale=scales.inverse_wavelength_index_sq_per_nm2,
            out_scale=scales.out_scale_m2[:, reached], frequencies=slice(0, 1),
            radial_window_m=windows.window_m)[0].real
    return charge_pe


def ge2_spectrum_of_active_modules(compiled: list[TwoFieldSource], windows: RadialWindows, *,
                                   active: np.ndarray, bundle: dict, detector: DetectorArrays,
                                   scales: YieldScales, frequency_count: int) -> np.ndarray:
    r"""Step 8: the spectrum :math:`N^{(\ge 2)}_d(\omega)` of the active OMs at all frequencies.

    The same sum as in step 5 for every frequency of the bundle, over the
    pieces; the columns of the OMs that are not active stay zero.

    Parameters
    ----------
    compiled : list of TwoFieldSource
        The pieces of step 2.
    windows : RadialWindows
        Step 3.
    active : (D,) bool array
        Step 7.
    bundle : dict
        As in :func:`ge2_charge_at_zero_frequency`.
    detector : DetectorArrays
        The OMs.
    scales : YieldScales
        The weights of the wavelength nodes.
    frequency_count : int
        :math:`W`, number of frequencies of the bundle.

    Returns
    -------
    (W, D) complex array
        :math:`N^{(\ge 2)}_d(\omega)`, pe.
    """
    spectrum = np.zeros((frequency_count, len(detector.positions_m)), complex)
    for piece, used in zip(compiled, windows.used_by_piece, strict=True):
        reached = active & (used > 0)
        if np.any(reached):
            spectrum[:, reached] += response_two_fields(
                bundle, piece.field_c0, piece.field_c2,
                receivers_m=detector.positions_m[reached],
                look_directions=detector.look_directions[reached], alpha=detector.alpha,
                first_scale=scales.inverse_wavelength_sq_per_nm2,
                second_scale=scales.inverse_wavelength_index_sq_per_nm2,
                out_scale=scales.out_scale_m2[:, reached], radial_window_m=windows.window_m)
    return spectrum


# ---------------------------------------------------------------------------
# Step 9: the bins
# ---------------------------------------------------------------------------

def hybrid_bins(spectrum_pe: np.ndarray, charge_pe: np.ndarray, prompt: PromptTransportResponse, *,
                active: np.ndarray, omega_per_ns: np.ndarray, readout_omega_per_ns: np.ndarray,
                origins: ReadoutOrigins, relative_time_edges_ns: np.ndarray) -> np.ndarray:
    r"""Step 9: the bins of the active OMs, orders 0 and 1 from the prompt, order :math:`\ge 2` from its spectrum.

    At :math:`\omega = 0` the spectrum is replaced by the charge of step 5,
    which covers every reachable OM (the spectrum of step 8 covers the active
    OMs only), so that the bins and the reported charge of order
    :math:`\ge 2` agree for every OM. The spectrum is changed in place.

    Parameters
    ----------
    spectrum_pe : (W, D) complex array
        Step 8; row 0 (:math:`\omega = 0`) is overwritten.
    charge_pe : (D, 3) array
        Orders 0, 1 and :math:`\ge 2`, pe.
    prompt : lighthit.prompt.PromptTransportResponse
        Orders 0 and 1 (step 6).
    active : (D,) bool array
        Step 7.
    omega_per_ns, readout_omega_per_ns : (W,), (W_out,) arrays
        Frequencies of the spectrum and of the readout, rad/ns.
    origins : lighthit.hybrid_orders.ReadoutOrigins
        Step 4.
    relative_time_edges_ns : (T + 1,) array
        Edges of the time bins, ns.

    Returns
    -------
    (D, T, 3) array
        Bins of orders 0, 1 and :math:`\ge 2`, pe; zero for an OM that is not active.

    Raises
    ------
    ValueError
        The prompt did not compute an active OM.
    """
    spectrum_pe[0] = charge_pe[:, GE2_COLUMN]
    if not np.all(prompt.computed[active]):
        raise ValueError("prompt did not compute every hybrid-active OM")
    components = np.zeros((len(active), len(relative_time_edges_ns) - 1, ORDER_COLUMNS))
    components[active, :, :GE2_COLUMN] = prompt.bins_orders_pe[active]
    if np.any(active):
        components[active, :, GE2_COLUMN] = ge2_bins(
            spectrum_pe[:, active], omega_per_ns=omega_per_ns,
            output_omega_per_ns=readout_omega_per_ns,
            time_origin_ns=origins.time_origin_ns[active],
            relative_time_edges_ns=relative_time_edges_ns)
    return components


# ---------------------------------------------------------------------------
# The route
# ---------------------------------------------------------------------------

def check_zero_frequency_first(omega_per_ns: np.ndarray) -> None:
    r"""Refuse a frequency grid whose first node is not :math:`\omega = 0`.

    Step 5 reads the charge from the first frequency
    (``frequencies=slice(0, 1)``), and step 9 puts that charge in the first
    row of the spectrum; both are right only for :math:`\omega_0 = 0`.

    Parameters
    ----------
    omega_per_ns : (W,) array
        Frequencies in use, rad/ns.

    Example
    -------
    >>> check_zero_frequency_first(np.array([0.0, 0.1]))
    >>> check_zero_frequency_first(np.array([0.1, 0.2]))
    Traceback (most recent call last):
    ...
    ValueError: the first table frequency must be omega = 0, got 0.1 rad/ns
    """
    if omega_per_ns[0] != 0.0:
        raise ValueError(
            f"the first table frequency must be omega = 0, got {omega_per_ns[0]:g} rad/ns")


class StageTimer:
    """Wall-clock time of the stages of a run, s.

    ``start()`` begins a stage and ``stop(name)`` records its duration under
    ``name`` in :attr:`seconds`; :meth:`elapsed` is the time since creation.

    Example
    -------
    >>> timer = StageTimer()
    >>> timer.start()
    >>> timer.stop("work")
    >>> sorted(timer.seconds), timer.seconds["work"] >= 0.0
    (['work'], True)
    """

    def __init__(self) -> None:
        self._began = perf_counter()
        self._stage = self._began
        self.seconds: dict[str, float] = {}

    def start(self) -> None:
        """Begin a stage."""
        self._stage = perf_counter()

    def stop(self, name: str) -> None:
        """End the stage begun by :meth:`start` and record its duration as ``name``."""
        self.seconds[name] = perf_counter() - self._stage

    def elapsed(self) -> float:
        """Seconds since the timer was created."""
        return perf_counter() - self._began


def frozen_cone_hybrid(kernel: TransportKernel, source: G4Shower | SyntheticShower | SpectralLightElements,
                       *, elements: SpectralLightElements, basis: ShowerBasis, frequency_nodes: int,
                       prompt_config: PromptConfig | None, store: Ge2KernelStore,
                       representation: Representation) -> HybridTransportResponse:
    r"""The hybrid of a source with frozen cones (steps 1-9 of the module docstring).

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        The tables, the medium and the detector.
    source : G4Shower, SyntheticShower or SpectralLightElements
        Passed to the prompt.
    elements : lighthit.sources.SpectralLightElements
        The elements of ``source``.
    basis : lighthit.shower_basis.ShowerBasis
        Settings of the axial-slice basis and of the far-light screen.
    frequency_nodes : int
        Table frequencies used (:func:`lighthit.ge2_kernel_store.frequency_indices`).
    prompt_config : lighthit.prompt.PromptConfig or None
        Orders 0 and 1; the prompt's default when None.
    store : lighthit.ge2_kernel_store.Ge2KernelStore
        Prepared order :math:`\ge 2` kernels.
    representation : {"basis", "cells"}
        ``"basis"`` or ``"cells"``.

    Returns
    -------
    lighthit.transport.HybridTransportResponse

    Example
    -------
    Orders 0 and 1 need the first-entry tables of a data bundle, whose build
    takes minutes; the call is therefore not run here (it is run in
    ``tests/test_hybrid_basis.py`` on small tables):

    >>> kernel = model.kernel(config)  # README.md, "Tables"  # doctest: +SKIP
    >>> response = frozen_cone_hybrid(  # doctest: +SKIP
    ...     kernel, shower, elements=shower.elements, basis=ShowerBasis(), frequency_nodes=65,
    ...     prompt_config=None, store=kernel.ge2_kernel_store(), representation="basis")
    >>> response.method  # doctest: +SKIP
    'hybrid-basis'
    """
    from .transport import HybridTransportResponse  # the response type of the routes' layer
    timer = StageTimer()
    indices = frequency_indices(kernel.config.omega_per_ns, frequency_nodes)
    omega_per_ns = kernel.config.omega_per_ns[indices]
    check_zero_frequency_first(omega_per_ns)
    readout_omega_per_ns = (omega_per_ns if kernel.config.readout_omega_per_ns is None
                            else kernel.config.readout_omega_per_ns)
    edges_ns = kernel.config.relative_time_edges_ns
    wavelength_nm = kernel.wavelength.wavelength_nm
    sample = kernel.medium.sample(wavelength_nm)
    detector = DetectorArrays.of(kernel)

    # 1. elements above threshold at the smallest phase index, in pieces
    timer.start()
    selected = select_pieces(kernel, elements, basis=basis,
                             smallest_phase_index=float(np.min(sample["phase_index"])))
    elements = selected.elements

    # 2. the basis of each piece
    compiled = [compile_two_fields(piece, basis, degree=selected.degree, omega_per_ns=omega_per_ns,
                                   representation=representation,
                                   lattice_cell_m=kernel.config.cell_m)
                for piece in selected.pieces]
    timer.stop("compile_seconds")

    # 3. radial windows and the far-light screen
    efficiency = np.array([float(kernel.detector.spectral_weight(float(w))) for w in wavelength_nm])
    windows = radial_windows(kernel, compiled, basis=basis, detector=detector,
                             efficiency_peak=float(np.max(efficiency)))

    # 4. readout origins
    origins = readout_origins(elements, detector.positions_m,
                              group_index=float(np.min(sample["group_index"])),
                              radial_high_m=windows.radial_max_m,
                              relative_time_edges_ns=edges_ns)

    # 5. order >= 2 charge at omega = 0 of every OM in reach
    scales = YieldScales.of(wavelength_nm=wavelength_nm, phase_index=sample["phase_index"],
                            weight_nm=kernel.wavelength.weight_nm, efficiency=efficiency,
                            area_m2=detector.area_m2)
    timer.start()
    bundle = store.bundle(kernel, indices)
    timer.stop("ge2_prepare_seconds")
    timer.start()
    charge_pe = np.zeros((len(detector.positions_m), ORDER_COLUMNS))
    charge_pe[:, GE2_COLUMN] = ge2_charge_at_zero_frequency(
        compiled, windows, bundle=bundle, detector=detector, scales=scales)
    timer.stop("zero_apply_seconds")

    # 6. orders 0 and 1, with the order >= 2 charge in the selection
    timer.start()
    prompt = kernel.transport_prompt(
        source, prompt_config, selection_extra_charge=charge_pe[:, GE2_COLUMN],
        time_origin_ns=origins.time_origin_ns if origins.local else None)
    timer.stop("prompt_elapsed_seconds")
    check_prompt_clock(prompt, edges_ns, origins.time_origin_ns)
    charge_pe[:, :GE2_COLUMN] = prompt.charge_orders_pe

    # 7. active OMs
    active = active_modules(charge_pe, reachable=windows.used > 0,
                            prompt_charge_pe=prompt.charge_pe,
                            threshold_pe=kernel.config.threshold_pe)

    # 8. order >= 2 spectrum of the active OMs
    timer.start()
    spectrum_pe = ge2_spectrum_of_active_modules(
        compiled, windows, active=active, bundle=bundle, detector=detector, scales=scales,
        frequency_count=len(omega_per_ns))
    timer.stop("full_apply_seconds")

    # 9. bins: prompt orders 0 and 1, order >= 2 from its spectrum
    timer.start()
    components = hybrid_bins(spectrum_pe, charge_pe, prompt, active=active,
                             omega_per_ns=omega_per_ns, readout_omega_per_ns=readout_omega_per_ns,
                             origins=origins, relative_time_edges_ns=edges_ns)
    timer.stop("readout_seconds")

    metadata = hybrid_metadata(
        kernel, basis=basis, representation=representation, selected=selected, compiled=compiled,
        windows=windows, origins=origins, prompt=prompt, active=active, store=store,
        timer=timer, wavelength_count=len(wavelength_nm), omega_per_ns=omega_per_ns,
        readout_omega_per_ns=readout_omega_per_ns)
    return HybridTransportResponse(
        detector=kernel.detector, omega_per_ns=omega_per_ns.copy(),
        relative_time_edges_ns=edges_ns.copy(), spectrum_ge2_pe=spectrum_pe.copy(),
        components_pe=components, charge_components_pe=charge_pe,
        time_origin_ns=origins.time_origin_ns, active=active, method="hybrid-basis",
        metadata=metadata)


# ---------------------------------------------------------------------------
# The record of a run
# ---------------------------------------------------------------------------

def _ge2_source_label(basis: ShowerBasis, representation: Representation) -> str:
    """What the order >= 2 light was computed from, in words."""
    if basis.track_uid is not None:
        return "axial-slice shower basis with axial m=0 track"
    if representation == "basis":
        return "axial-slice shower basis"
    return "reference cloud-in-cell cells"


def _basis_summary(compiled: list[TwoFieldSource]) -> dict:
    """The size of the basis: of the one piece, or of every component of several pieces."""
    if len(compiled) == 1:
        field_c0 = compiled[0].field_c0
        summary = {key: value for key, value in field_c0.summary.items() if key != "photons"}
        return {**summary, "cells": len(field_c0.z_m)}
    components = [{"name": piece.piece.label, "elements": len(piece.piece.elements),
                   "cells": len(piece.field_c0.z_m),
                   "azimuthal_degree": piece.field_c0.azimuthal_degree}
                  for piece in compiled]
    return {"cells": sum(len(piece.field_c0.z_m) for piece in compiled),
            "components": components}


def hybrid_metadata(kernel: TransportKernel, *, basis: ShowerBasis,
                    representation: Representation, selected: SelectedPieces,
                    compiled: list[TwoFieldSource], windows: RadialWindows,
                    origins: ReadoutOrigins, prompt: PromptTransportResponse,
                    active: np.ndarray, store: Ge2KernelStore, timer: StageTimer,
                    wavelength_count: int, omega_per_ns: np.ndarray,
                    readout_omega_per_ns: np.ndarray) -> dict:
    """The ``metadata`` of the response: what was computed from what, the sizes, the timings.

    Parameters
    ----------
    kernel : lighthit.transport.TransportKernel
        Gives the threshold and the azimuthal degree.
    basis : lighthit.shower_basis.ShowerBasis
        Settings of the basis.
    representation : {"basis", "cells"}
        Representation of order >= 2.
    selected : SelectedPieces
        Step 1.
    compiled : list of TwoFieldSource
        Step 2.
    windows : RadialWindows
        Step 3.
    origins : lighthit.hybrid_orders.ReadoutOrigins
        Step 4.
    prompt : lighthit.prompt.PromptTransportResponse
        Step 6.
    active : (D,) bool array
        Step 7.
    store : lighthit.ge2_kernel_store.Ge2KernelStore
        The prepared kernels.
    timer : StageTimer
        The stage timings of the run; the prompt's share is subtracted for
        ``rte_elapsed_seconds``.
    wavelength_count : int
        Number of wavelength nodes.
    omega_per_ns, readout_omega_per_ns : (W,), (W_out,) arrays
        Frequencies computed and of the readout, rad/ns.

    Returns
    -------
    dict
        Timings in seconds, sizes and the settings of the run.
    """
    elapsed_seconds = timer.elapsed()
    return {
        **timer.seconds,
        "elapsed_seconds": elapsed_seconds,
        "rte_elapsed_seconds": elapsed_seconds - timer.seconds["prompt_elapsed_seconds"],
        "ge2_source": _ge2_source_label(basis, representation),
        "ge2_basis": asdict(basis),
        "ge2_basis_summary": _basis_summary(compiled),
        "ge2_kernel_store_bytes": store.nbytes,
        "radial_window_m": [float(windows.radial_min_m), float(windows.radial_max_m)],
        "radial_windowed_modules": int(np.count_nonzero(windows.far)),
        "radial_source_points_skipped": int(windows.far.sum()),
        "radial_source_points_used_min": int(windows.used.min()),
        "radial_source_points_used_max": int(windows.used.max()),
        "radial_tail_estimate_max_pe": float(windows.tail_pe.max()),
        "radial_tail_tolerance_pe": basis.radial_tail_tolerance_pe,
        "radial_tail": windows.radial_tail,
        "time_origin": ("earliest local segment and fastest group flight"
                        if origins.local else "earliest element start and fastest group flight"),
        "source_extent_m": origins.source_extent_m,
        "source_time_span_ns": origins.source_time_span_ns,
        "source_elements": len(selected.elements),
        "source_coefficient_fraction_dropped": selected.coefficient_fraction_dropped,
        "active_modules": int(active.sum()),
        "threshold_pe": kernel.config.threshold_pe,
        "wavelength_nodes": wavelength_count,
        "azimuthal_degree": int(kernel.config.azimuthal_degree),
        "source_degree": selected.degree,
        "spectrum_computed_orders": [GE2_COLUMN],
        "frequency_nodes_computed": len(omega_per_ns),
        "frequency_nodes_readout": len(readout_omega_per_ns),
        "frequency_interpolation": "cubic after OM time-origin demodulation",
        **prompt_metadata(prompt),
    }
