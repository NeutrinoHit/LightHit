r"""Pencils of a light source for order 1: its Cherenkov rings binned by position cell and direction pixel.

Why
---
Order 1 sums, for every OM, the light of every emission point and direction
that scatters once into the OM (:mod:`lighthit.prompt`, "Order 1 of one
pencil"). The grouped algorithm of :func:`lighthit.receiver_prompt.grouped_order1`
does not integrate the rings of the elements one by one: it reads
*pencils*, the light of one position cell and one direction pixel with its
moments (:mod:`lighthit._prompt_numba`). This module builds the pencil
tables from the elements, on threads, and their parent pixels. Far from the
direction to an OM, neighbouring pencils scatter into the OM at similar
angles. The pencils are also summed into the pixels of a coarser cube
sphere, and a parent stands for its children for an OM when it lies far from
the OM cone (:func:`lighthit._receiver_first_groups.pencil_groups`). The
screen of the OMs (step 5a of :mod:`lighthit.prompt`) reads such a hierarchy
of coarse pencils; the fine pass reads one with
``PromptConfig.fine_parent_pixel_face`` (:mod:`lighthit.prompt`;
``scripts/route_speed/order1_settings.py``).

Notation
--------
=====================  ===============================  ==================
symbol                 name in the code                 unit
=====================  ===============================  ==================
:math:`\Delta`         ``cell_m``, position cell        m
:math:`F,\ F_p`        ``face``, ``parent_face``:       1
                       pixels along a cube edge
:math:`s`              :math:`F/F_p`, children along    1
                       a parent edge
:math:`N`              ``ring_nodes``, azimuths of a    1
                       ring
:math:`c,\ f`          cell and cube face of a pixel    1
:math:`i,\ j`          pixel on its face                1
:math:`w_0,\ w_2`      light of the two Cherenkov       photons nm
                       fields of a pencil
:math:`t`              emission time of a pencil        ns
:math:`\sigma_t^2`     ``hierarchy_time_var``           ns\ :sup:`2`
=====================  ===============================  ==================

Method
------
1. **Pencils** (:func:`compress`): steps 1-4 of :mod:`lighthit._prompt_numba`.
   Every element is cut into pieces of at most :math:`\Delta/2`, the ring of
   a piece is sampled at :math:`N` azimuths, and the nodes are summed into
   the bins of a position cell and one of the :math:`6F^2` pixels. The
   pieces, sorted by cell, are cut into ranges of whole cells
   (:func:`range_cuts`) that run on :func:`lighthit.prompt.thread_count`
   threads; a pencil sums its nodes in the order of the elements whatever
   the ranges.
2. **Parent** (:func:`parent_keys`): the pencil of cell :math:`c`, face
   :math:`f` and pixel :math:`(i, j)`, numbered
   :math:`c\,6F^2 + (fF + i)F + j`, belongs to the parent
   :math:`c\,6F_p^2 + (fF_p + \lfloor i/s\rfloor)F_p + \lfloor j/s\rfloor`.
   With ``parent_pixel_face`` :func:`compress` sums the nodes of every
   range into both kinds of pixels.
3. **Layout** (:func:`pack_pencils`): every parent is followed by its
   children (preorder). ``hierarchy_parent`` holds the row of the parent of
   a child and :data:`ROOT_PARENT` for a parent; ``next_node`` of a parent
   is the row of the next parent, so an accepted parent skips its children.
   ``hierarchy_time_var`` of a parent is the spread of the times of its
   children,

   .. math::
       \sigma_t^2 = \frac{\sum_{children} w_0\,(t - \bar t)^2}{\sum w_0} .

   Here :math:`\bar t` is the time of the parent, the :math:`w_0`-weighted
   mean of the child times. The sum in the denominator is the parent light,
   with the numerical floor :data:`TINY_LIGHT`.

4. **Screen** (:func:`compress_screen`): the coarse pencils of the screen
   with cells of ``screen_cell_m``, ``screen_ring_nodes`` azimuths, children
   of face ``screen_pixel_face * screen_refine_factor`` and parents of face
   ``screen_pixel_face``.

The light of every parent is the sum of its children, and the pencils do
not depend on the ranges (``tests/test_prompt_pencils.py``). The method in
full: ``docs/order1.md``, "Pencils".
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from functools import partial
from typing import TYPE_CHECKING, NamedTuple, cast

import numpy as np

from .prompt import thread_count

if TYPE_CHECKING:
    from ._prompt_numba import Pencils, SubsegmentCells
    from .prompt import PromptConfig, Segments
    from .sources import SpectralLightElements

__all__ = ["RangePencils", "compress", "range_cuts", "pencil_table", "parent_keys", "pack_pencils",
           "compress_screen"]

#: Ring nodes of one range of pieces in :func:`compress`. The ranges run in
#: parallel, so a range must be small against the source. Its hash table of
#: bins starts with at most :math:`2^{16}` slots (:data:`HASH_BITS_MAX`) and
#: can grow. The compress time of a 100 GeV electron (100,219 steps, 14
#: threads) stays at 0.07-0.09 s (median of 5) from :math:`2^{16}` to
#: :math:`2^{20}` nodes per range; the value is the middle of that range
#: (``python scripts/prompt_settings.py``, "Ranges"; ``docs/prompt.md``,
#: "Settings").
COMPRESS_RANGE_NODES = 1 << 18

#: The hash table of one range has :math:`2^h` slots with
#: :math:`h = \lceil\log_2(2\,\mathrm{nodes} + 2)\rceil` clipped to
#: [:data:`HASH_BITS_MIN`, :data:`HASH_BITS_MAX`]. Before clipping, this
#: allows at least two slots per ring node and two spare slots. The kernel
#: grows the table before a new bin could take it over half capacity
#: (:func:`lighthit._prompt_numba.compress_subsegments`).
HASH_BITS_MIN = 10
HASH_BITS_MAX = 16

#: A pencil is numbered ``cell * 6 F^2 + pixel`` in an int64; the grid of
#: cells times the pixels must stay below this guard, one bit below the
#: signed int64 boundary at :math:`2^{63}`.
LARGEST_PENCIL_KEY = 2.0 ** 62

#: ``hierarchy_parent`` of a parent pixel, as read by
#: :func:`lighthit._receiver_first_groups.pencil_groups`.
ROOT_PARENT = -2

#: Largest relative difference of the light of a parent and the sum of its
#: children: both are sums of the same ring nodes in another order.
CONSERVATION_TOLERANCE = 1e-10

#: Floor on the denominator of the parent's time variance (photons nm).
TINY_LIGHT = 1e-300

#: Keys of a pencil table and the fields of :class:`lighthit._prompt_numba.Pencils`.
PENCIL_KEYS = {
    "position": "position",
    "direction": "direction",
    "w0": "w0",
    "w2": "w2",
    "time": "time",
    "major": "major",
    "var_major": "var_major",
    "var_minor": "var_minor",
    "pos_cov": "position_covariance",
}


class RangePencils(NamedTuple):
    """The pencils of one range of cells, in children and parent pixels (step 2).

    Attributes
    ----------
    fine : lighthit._prompt_numba.Pencils
        The pencils of the child pixels.
    coarse : lighthit._prompt_numba.Pencils
        The pencils of the parent pixels.
    fine_keys : (P,) int64 array
        Sorted numbers of the child pencils with light.
    coarse_keys : (Q,) int64 array
        Sorted numbers of the parent pencils with light.
    """
    fine: Pencils
    coarse: Pencils
    fine_keys: np.ndarray
    coarse_keys: np.ndarray


@dataclass(frozen=True)
class _EmissionArrays:
    start_m: np.ndarray
    direction: np.ndarray
    length_m: np.ndarray
    start_ns: np.ndarray
    end_ns: np.ndarray
    coefficient0: np.ndarray
    coefficient2: np.ndarray
    cone_cosine: np.ndarray


@dataclass(frozen=True)
class _CellGrid:
    cell_m: float
    piece_m: float
    origin_m: np.ndarray
    cells_per_axis: np.ndarray
    face: int


@dataclass(frozen=True)
class _HierarchyLayout:
    order: np.ndarray
    parent: np.ndarray
    next_node: np.ndarray


# ---------------------------------------------------------------------------
# 1. Pencils
# ---------------------------------------------------------------------------

# compress takes 4.4 ms for the 478 pieces of notebooks/order1.ipynb (one thread, 2026-12-12):
# NUMBA_NUM_THREADS=1 python scripts/time_order1.py
def compress(elements: SpectralLightElements, *, cone_cosine: np.ndarray, config: PromptConfig,
             parent_pixel_face: int | None = None) -> dict[str, np.ndarray]:
    r"""The pencils of the elements: their rings binned by position cell and direction pixel (steps 1-2).

    Steps 1-4 of :mod:`lighthit._prompt_numba`: every element is cut into
    pieces of at most :math:`\Delta/2`, the ring of a piece is sampled at
    :math:`N` azimuths and the nodes are summed into bins of a position cell
    and one of the :math:`6F^2` pixels. The pieces, sorted by cell, are cut
    into ranges of whole cells of about :data:`COMPRESS_RANGE_NODES` ring
    nodes that run on :func:`lighthit.prompt.thread_count` threads.

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        The elements.
    cone_cosine : (element count,) array
        :math:`\cos\theta_c` of every element.
    config : lighthit.prompt.PromptConfig
        ``cell_m`` (:math:`\Delta`), ``pixel_face`` (:math:`F`),
        ``ring_nodes`` (:math:`N`).
    parent_pixel_face : int, optional
        :math:`F_p`: also sum the pencils into the parent pixels of this
        face, laid out by :func:`pack_pencils`. It must divide ``pixel_face``.

    Returns
    -------
    dict
        ``position`` (P, 3) m, ``direction`` (P, 3), ``w0``, ``w2`` (P,)
        photons nm, ``time`` (P,) ns, ``major`` (P, 3), ``var_major``,
        ``var_minor`` (P,) rad\ :sup:`2`, ``pos_cov`` (P, 6) m\ :sup:`2`;
        ``ring_nodes_deposited`` without parents is the nominal ring node
        count from the input lengths and settings. With parents the output
        includes the hierarchy arrays of :func:`pack_pencils`. A source with
        zero emission still has pieces but produces no pencil rows.

    Raises
    ------
    ValueError
        The cell grid and cube pixels exceed the key-space guard, or the
        fine face is not a multiple of the parent face.

    Example
    -------
    Four elements of 0.5 m, cut into two pieces of 0.25 m each with rings
    of 96 nodes. The cone uses the track's reference phase index:

    >>> import lighthit as lh
    >>> from lighthit.prompt import PromptConfig
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 2.0, beta=1.0)
    >>> elements = track.to_elements(step_m=0.5)
    >>> config = PromptConfig(cell_m=0.5, ring_nodes=96)
    >>> n_phase = elements.reference_phase_index
    >>> pencils = compress(elements, cone_cosine=np.full(4, 1 / n_phase), config=config)
    >>> bool(np.isclose(pencils["w0"].sum(), elements.coefficient0.sum())), int(pencils["ring_nodes_deposited"])
    (True, 768)
    """
    # 1. Split the elements and form ranges of whole cells.
    emission = _emission_arrays(elements, cone_cosine=cone_cosine)
    grid = _cell_grid(emission, config=config)
    pieces = _sorted_pieces(emission, grid=grid)
    ring_nodes = int(config.ring_nodes)
    cuts = range_cuts(pieces.cell, per_range=max(1, COMPRESS_RANGE_NODES // ring_nodes))

    # 1-2. Bin the ring nodes, with parent pixels when requested.
    bin_range = partial(_compress_range, emission=emission, grid=grid, pieces=pieces,
                        ring_nodes=ring_nodes, parent_pixel_face=parent_pixel_face)
    ranges = [slice(first, stop) for first, stop in zip(cuts, cuts[1:])]
    if len(ranges) == 1:
        parts = [bin_range(ranges[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(thread_count(), len(ranges))) as pool:
            parts = list(pool.map(bin_range, ranges))

    # 3. Assemble one table or the parent-child traversal.
    if parent_pixel_face is not None:
        return pack_pencils(cast(list[RangePencils], parts), face=grid.face, parent_face=int(parent_pixel_face))
    pencils = pencil_table(cast("list[Pencils]", parts))
    pencils["ring_nodes_deposited"] = _ring_nodes_deposited(elements, config=config)
    return pencils


def _emission_arrays(elements: SpectralLightElements, *, cone_cosine: np.ndarray) -> _EmissionArrays:
    return _EmissionArrays(
        start_m=np.ascontiguousarray(elements.start_m, float),
        direction=np.ascontiguousarray(elements.direction, float),
        length_m=np.asarray(elements.length_m, float),
        start_ns=np.asarray(elements.start_ns, float),
        end_ns=np.asarray(elements.end_ns, float),
        coefficient0=np.asarray(elements.coefficient0, float),
        coefficient2=np.asarray(elements.coefficient2, float),
        cone_cosine=np.asarray(cone_cosine, float),
    )


def _piece_length_m(cell_m: float) -> float:
    return 0.5 * cell_m


def _cell_grid(emission: _EmissionArrays, *, config: PromptConfig) -> _CellGrid:
    """Bound the chords by a grid padded by one cell around their endpoints."""
    end_m = emission.start_m + emission.length_m[:, None] * emission.direction
    cell_m = float(config.cell_m)
    low_m = np.minimum(emission.start_m.min(axis=0), end_m.min(axis=0)) - cell_m
    high_m = np.maximum(emission.start_m.max(axis=0), end_m.max(axis=0)) + cell_m
    # Include the cell indexed at the upper grid boundary.
    cells_per_axis = np.ceil((high_m - low_m) / cell_m).astype(np.int64) + 1
    face = int(config.pixel_face)
    if float(np.prod(cells_per_axis.astype(float))) * (6 * face ** 2) >= LARGEST_PENCIL_KEY:
        raise ValueError("cell grid too large for 64-bit pencil keys; increase cell_m")
    return _CellGrid(cell_m=cell_m, piece_m=_piece_length_m(cell_m), origin_m=low_m,
                     cells_per_axis=cells_per_axis, face=face)


def _sorted_pieces(emission: _EmissionArrays, *, grid: _CellGrid) -> SubsegmentCells:
    # Import the accelerated kernels when compression is actually used.
    from . import _prompt_numba as kernels

    pieces = kernels.subsegment_cells(
        start=emission.start_m, direction=emission.direction, length=emission.length_m,
        start_ns=emission.start_ns, end_ns=emission.end_ns, cell_m=grid.cell_m, a_step=grid.piece_m,
        origin_m=grid.origin_m, dims=grid.cells_per_axis)
    order = np.argsort(pieces.cell, kind="stable")
    return kernels.SubsegmentCells(cell=pieces.cell[order], element=pieces.element[order], sub=pieces.sub[order])


def _compress_range(chosen: slice, *, emission: _EmissionArrays, grid: _CellGrid, pieces: SubsegmentCells,
                    ring_nodes: int, parent_pixel_face: int | None) -> Pencils | RangePencils:
    from . import _prompt_numba as kernels

    node_count = (chosen.stop - chosen.start) * ring_nodes
    binned = kernels.compress_subsegments(
        start=emission.start_m, direction=emission.direction, length=emission.length_m,
        coefficient0=emission.coefficient0, coefficient2=emission.coefficient2, cone_cosine=emission.cone_cosine,
        start_ns=emission.start_ns, end_ns=emission.end_ns, cell_m=grid.cell_m, face_pixels=grid.face,
        ring_nodes=ring_nodes, a_step=grid.piece_m, origin_m=grid.origin_m, dims=grid.cells_per_axis,
        element=pieces.element[chosen], sub=pieces.sub[chosen], capacity=_hash_capacity(node_count))
    keys, moments = binned.keys, binned.moments
    fine = kernels.finish_pencils(keys=keys, rows=moments, order=np.argsort(keys))
    if parent_pixel_face is None:
        return fine

    coarse_keys = parent_keys(keys, face=grid.face, parent_face=int(parent_pixel_face))
    # Sum by parent key, with fine key as the tie breaker within each parent.
    coarse = kernels.finish_pencils(keys=coarse_keys, rows=moments, order=np.lexsort((keys, coarse_keys)))
    with_light = moments[:, 0] > 0
    return RangePencils(fine=fine, coarse=coarse, fine_keys=np.sort(keys[with_light]),
                        coarse_keys=np.unique(coarse_keys[with_light]))


def _hash_capacity(node_count: int) -> int:
    r"""Start with :math:`2^h` slots. Clip :math:`h = \lceil\log_2(2N + 2)\rceil` to the hash bounds."""
    target_bits = np.ceil(np.log2(2 * node_count + 2))
    hash_bits = int(min(HASH_BITS_MAX, max(HASH_BITS_MIN, target_bits)))
    return 1 << hash_bits


def _ring_nodes_deposited(elements: SpectralLightElements, *, config: PromptConfig) -> np.ndarray:
    """Count from the input precision and settings used by the table's diagnostic.

    The nodes per piece are ``int(config.ring_nodes)``, the count the kernel bins.
    """
    pieces_per_element = np.maximum(1, np.ceil(np.asarray(elements.length_m) / _piece_length_m(config.cell_m)))
    return np.array(int(pieces_per_element.sum()) * int(config.ring_nodes))


def range_cuts(cells: np.ndarray, *, per_range: int) -> list[int]:
    """Cut a list of pieces sorted by cell into ranges of whole cells (step 1).

    A range ends at the first cell boundary at or before ``per_range``
    pieces from its start; a cell with more pieces than that is a range of
    its own.

    Parameters
    ----------
    cells : (S,) int array
        Cell of every piece, sorted.
    per_range : int
        Pieces of a range.

    Returns
    -------
    list of int
        Start of every range and the end of the last.

    Example
    -------
    >>> range_cuts(np.array([0, 0, 1, 1, 1, 2]), per_range=3)
    [0, 2, 5, 6]
    """
    runs = np.flatnonzero(np.r_[True, cells[1:] != cells[:-1]])
    cuts = [0]
    while cuts[-1] < len(cells):
        target = cuts[-1] + per_range
        if target >= len(cells):
            cuts.append(len(cells))
            break
        cut = int(runs[np.searchsorted(runs, target, side="right") - 1])
        if cut <= cuts[-1]:
            # one cell holds more than a range: keep it whole
            after = int(np.searchsorted(runs, cuts[-1], side="right"))
            cut = int(runs[after]) if after < len(runs) else len(cells)
        cuts.append(cut)
    return cuts


def pencil_table(parts: list[Pencils]) -> dict[str, np.ndarray]:
    """One pencil table from the pencils of several ranges, in their order (step 1).

    Parameters
    ----------
    parts : list of lighthit._prompt_numba.Pencils
        Pencils of the ranges, in the order of the cells.

    Returns
    -------
    dict
        The arrays of :func:`compress` under the keys of :data:`PENCIL_KEYS`.

    Example
    -------
    >>> from lighthit._prompt_numba import Pencils
    >>> one = Pencils(position=np.array([[1., 2., 3.]]), direction=np.array([[0., 0., 1.]]),
    ...               w0=np.array([4.]), w2=np.array([4.]), time=np.array([5.]), major=np.zeros((1, 3)),
    ...               var_major=np.zeros(1), var_minor=np.zeros(1), position_covariance=np.zeros((1, 6)))
    >>> table = pencil_table([one, one])
    >>> table["w0"], table["pos_cov"].shape
    (array([4., 4.]), (2, 6))
    """
    return {key: np.concatenate([getattr(part, field) for part in parts]) for key, field in PENCIL_KEYS.items()}


# ---------------------------------------------------------------------------
# 2-3. Parent pixels
# ---------------------------------------------------------------------------

def parent_keys(keys: np.ndarray, *, face: int, parent_face: int) -> np.ndarray:
    r"""Numbers of the parent pixels of the pencils ``keys`` (step 2).

    .. math::
        c\,6F^2 + (fF + i)F + j \;\mapsto\;
        c\,6F_p^2 + (fF_p + \lfloor i/s\rfloor)F_p + \lfloor j/s\rfloor,
        \qquad s = F/F_p .

    Parameters
    ----------
    keys : (P,) int64 array
        Pencil numbers on the cube of ``face`` pixels per edge.
    face : int
        :math:`F`.
    parent_face : int
        Positive :math:`F_p`; it must divide :math:`F`.

    Returns
    -------
    (P,) int64 array
        Parent numbers.

    Raises
    ------
    ValueError
        A parent pixel cannot be made of a whole number of fine pixels
        along each edge.

    Example
    -------
    Pixel (3, 2) of face 1 in cell 1 of a cube of 4 pixels per edge lies in
    parent (1, 1) of the cube of 2, number :math:`1\cdot 24 + (1\cdot 2 + 1)\cdot 2 + 1`:

    >>> parent_keys(np.array([1 * 96 + (1 * 4 + 3) * 4 + 2]), face=4, parent_face=2)
    array([31])
    """
    if face % parent_face:
        raise ValueError("angular refinement must be a multiple of its parent")
    children_per_edge = face // parent_face
    cell, pixel = np.divmod(keys, 6 * face * face)
    cube_face, on_face = np.divmod(pixel, face * face)
    i, j = np.divmod(on_face, face)
    return (cell * (6 * parent_face * parent_face)
            + (cube_face * parent_face + i // children_per_edge) * parent_face + j // children_per_edge)


def pack_pencils(parts: list[RangePencils], *, face: int, parent_face: int) -> dict[str, np.ndarray]:
    r"""Parents followed by their children, with the links of the hierarchy (step 3).

    Parameters
    ----------
    parts : list of RangePencils
        The ranges of :func:`compress`.
    face, parent_face : int
        :math:`F` and :math:`F_p`.

    Returns
    -------
    dict
        The pencil arrays of :func:`compress` for parents and children in
        preorder, and ``hierarchy_parent``, ``next_node``,
        ``hierarchy_time_var`` (ns\ :sup:`2`, 0 for a child).

    Raises
    ------
    ValueError
        A child without its parent, or a parent whose light is not the sum
        of its children.

    Example
    -------
    One parent of face 1 with its two children of face 2, light 1 and 3 at
    the times 0 and 4 ns (mean 3 ns, spread :math:`(1\cdot 9 + 3\cdot 1)/4`):

    >>> from lighthit._prompt_numba import Pencils
    >>> def pencils(w0, time):
    ...     count = len(w0)
    ...     return Pencils(position=np.zeros((count, 3)), direction=np.zeros((count, 3)), w0=np.array(w0),
    ...                    w2=np.zeros(count), time=np.array(time), major=np.zeros((count, 3)),
    ...                    var_major=np.zeros(count), var_minor=np.zeros(count),
    ...                    position_covariance=np.zeros((count, 6)))
    >>> part = RangePencils(fine=pencils([1.0, 3.0], [0.0, 4.0]), coarse=pencils([4.0], [3.0]),
    ...                     fine_keys=np.array([0, 1]), coarse_keys=np.array([0]))
    >>> table = pack_pencils([part], face=2, parent_face=1)
    >>> table["w0"], table["hierarchy_parent"], table["next_node"], table["hierarchy_time_var"]
    (array([4., 1., 3.]), array([-2,  0,  0]), array([3, 2, 3]), array([3., 0., 0.]))
    """
    fine = pencil_table([part.fine for part in parts])
    coarse = pencil_table([part.coarse for part in parts])
    fine_keys = np.concatenate([part.fine_keys for part in parts])
    coarse_keys = np.concatenate([part.coarse_keys for part in parts])

    child_parent_keys = parent_keys(fine_keys, face=face, parent_face=parent_face)
    parent_rows = _parent_rows(child_parent_keys, coarse_keys=coarse_keys)
    parent_count = len(coarse_keys)
    _check_parent_emission(parent_rows, parent_count=parent_count, fine_w0=fine["w0"], coarse_w0=coarse["w0"])

    layout = _hierarchy_layout(parent_rows, parent_count=parent_count)
    table = {}
    for key in PENCIL_KEYS:
        rows = np.concatenate([coarse[key], fine[key]])
        table[key] = np.ascontiguousarray(rows[layout.order])
    table["hierarchy_parent"] = layout.parent
    table["next_node"] = layout.next_node
    parent_time_var_ns2 = _parent_time_variance_ns2(parent_rows, parent_count=parent_count, fine=fine, coarse=coarse)
    time_var_ns2 = np.concatenate([parent_time_var_ns2, np.zeros(len(parent_rows))])
    table["hierarchy_time_var"] = np.ascontiguousarray(time_var_ns2[layout.order])
    return table


def _parent_rows(child_parent_keys: np.ndarray, *, coarse_keys: np.ndarray) -> np.ndarray:
    parent_rows = np.searchsorted(coarse_keys, child_parent_keys)
    if np.any(parent_rows >= len(coarse_keys)) or not np.array_equal(coarse_keys[parent_rows], child_parent_keys):
        raise ValueError("inconsistent coarse angular hierarchy")
    return parent_rows


def _check_parent_emission(parent_rows: np.ndarray, *, parent_count: int, fine_w0: np.ndarray,
                           coarse_w0: np.ndarray) -> None:
    total = np.bincount(parent_rows, weights=fine_w0, minlength=parent_count)
    if not np.allclose(total, coarse_w0, rtol=CONSERVATION_TOLERANCE, atol=0.):
        raise ValueError("coarse angular hierarchy does not conserve emission")


def _hierarchy_layout(parent_rows: np.ndarray, *, parent_count: int) -> _HierarchyLayout:
    """Sort stably by parent row. Each parent is listed before its own children."""
    order = np.argsort(np.r_[np.arange(parent_count), parent_rows], kind="stable")
    inverse = np.empty(len(order), np.int64)
    inverse[order] = np.arange(len(order))
    parent = np.r_[np.full(parent_count, ROOT_PARENT), parent_rows].astype(np.int64)[order]
    child = parent >= 0
    parent[child] = inverse[parent[child]]
    next_node = np.arange(1, len(order) + 1, dtype=np.int64)
    roots = np.flatnonzero(parent == ROOT_PARENT)
    if len(roots):
        next_node[roots] = np.r_[roots[1:], len(order)]
    return _HierarchyLayout(order=order, parent=parent, next_node=next_node)


def _parent_time_variance_ns2(parent_rows: np.ndarray, *, parent_count: int, fine: dict[str, np.ndarray],
                              coarse: dict[str, np.ndarray]) -> np.ndarray:
    """Use the parent moment as the mean, and the child light as weights."""
    time_offset_ns = fine["time"] - coarse["time"][parent_rows]
    weighted_square = fine["w0"] * time_offset_ns ** 2
    total = np.bincount(parent_rows, weights=weighted_square, minlength=parent_count)
    return total / np.maximum(coarse["w0"], TINY_LIGHT)


# ---------------------------------------------------------------------------
# 4. Screen
# ---------------------------------------------------------------------------

def compress_screen(elements: SpectralLightElements, segments: Segments, config: PromptConfig) -> dict[str, np.ndarray]:
    """The coarse pencils of the screen of the OMs, with their parents (step 4).

    Parameters
    ----------
    elements : lighthit.sources.SpectralLightElements
        The elements.
    segments : lighthit.prompt.Segments
        Their segments; their cones are used.
    config : lighthit.prompt.PromptConfig
        ``screen_cell_m``, ``screen_pixel_face``, ``screen_refine_factor``,
        ``screen_ring_nodes``.

    Returns
    -------
    dict
        The table of :func:`pack_pencils`.

    Example
    -------
    The light of the parents is the light of the elements:

    >>> import lighthit as lh
    >>> from lighthit.prompt import PromptConfig, Segments
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0, beta=1.0)
    >>> elements = track.to_elements(step_m=0.5)
    >>> table = compress_screen(elements, Segments.of_elements(elements), PromptConfig())
    >>> parents = table["hierarchy_parent"] == ROOT_PARENT
    >>> bool(np.isclose(table["w0"][parents].sum(), elements.coefficient0.sum(), rtol=1e-12))
    True
    """
    coarse = replace(config, cell_m=config.screen_cell_m,
                     pixel_face=config.screen_pixel_face * config.screen_refine_factor,
                     ring_nodes=config.screen_ring_nodes)
    return compress(elements, cone_cosine=segments.cone_cosine, config=coarse,
                    parent_pixel_face=int(config.screen_pixel_face))
