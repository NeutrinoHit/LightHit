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
:math:`\sigma_t^2`     ``parent_time_var``              ns\ :sup:`2`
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
2. **Parent** (:func:`lighthit._prompt_numba.hierarchy_keys`): the pencil of cell :math:`c`, face
   :math:`f` and pixel :math:`(i, j)`, numbered
   :math:`c\,6F^2 + (fF + i)F + j`, belongs to the parent
   :math:`c\,6F_p^2 + (fF_p + \lfloor i/s\rfloor)F_p + \lfloor j/s\rfloor`.
   With ``parent_pixel_face`` :func:`compress` sums the nodes of every
   range into both kinds of pixels.
3. **Layout** (:func:`lighthit._prompt_numba.hierarchy_pencils`): every
   parent is followed by its children (preorder). ``parent_rows`` holds the
   rows of the parents and, last, the number of rows, so an accepted parent
   skips its children to the next entry. ``parent_time_var`` of a parent is
   the spread of the times of its children,

   .. math::
       \sigma_t^2 = \frac{\sum_{children} w_0\,(t - \bar t)^2}{\sum w_0} .

   Here :math:`\bar t` is the time of the parent, the :math:`w_0`-weighted
   mean of the child times. The sum in the denominator is the parent light,
   with the numerical floor :data:`TINY_LIGHT`.

4. **One table** (:class:`GrowingTable`): the pencils of a range go into
   the table as soon as the ranges before it are there, and are let go; a
   range is started only when few results wait
   (:func:`lighthit._memory.map_in_order`). A
   pencil takes 144 bytes and a parent 16 more. A shower of
   200 TeV has tens of millions of pencils, more memory than any other array
   of its route, so nothing is kept per pencil that a parent or the other
   columns can give.

5. **Screen** (:func:`compress_screen`): the coarse pencils of the screen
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
from functools import lru_cache, partial
from typing import TYPE_CHECKING

import numpy as np

from ._memory import map_in_order
from .prompt import thread_count

if TYPE_CHECKING:
    from ._prompt_numba import Pencils, PixelTree, SubsegmentCells
    from .prompt import PromptConfig, Segments
    from .sources import SpectralLightElements

__all__ = ["compress", "range_cuts", "GrowingTable", "compress_screen"]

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

#: Largest relative difference of the light of a parent and the sum of its
#: children: both are sums of the same ring nodes in another order.
CONSERVATION_TOLERANCE = 1e-10

#: Floor on the denominator of the parent's time variance (photons nm).
TINY_LIGHT = 1e-300

#: Columns of a pencil table, the fields of :class:`lighthit._prompt_numba.Pencils`.
PENCIL_COLUMNS = ("position", "direction", "w0", "w2", "time", "major", "var_major", "var_minor", "shape")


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


# ---------------------------------------------------------------------------
# 1. Pencils
# ---------------------------------------------------------------------------

@lru_cache(maxsize=1)
def prompt_pool(threads: int) -> ThreadPoolExecutor:
    """Share up to ``threads`` workers between disjoint cell ranges and screening.

    >>> prompt_pool(2) is prompt_pool(2)
    True
    """
    return ThreadPoolExecutor(max_workers=threads)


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
        face, in parent and child order. It must divide ``pixel_face``.

    Returns
    -------
    dict
        ``position`` (P, 3) m, ``direction`` (P, 3), ``w0``, ``w2`` (P,)
        photons nm, ``time`` (P,) ns, ``major`` (P, 3), ``var_major``,
        ``var_minor`` (P,) rad\ :sup:`2`, ``shape`` (P, 4) m\ :sup:`2`
        (:func:`lighthit._prompt_numba.pencil_shape`);
        ``ring_nodes_deposited`` without parents is the nominal ring node
        count from the input lengths and settings. With parents the output
        includes ``parent_rows`` and ``parent_time_var`` of step 3. A source with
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
        parts = map(bin_range, ranges)
    else:
        parts = map_in_order(prompt_pool(thread_count()), bin_range, ranges, ahead=2 * thread_count())

    # 3-4. Put the ranges into one table as they come, the rows of the parents counted from its start.
    table = GrowingTable()
    parent_rows, parent_time_var = [], []
    for part in parts:
        if parent_pixel_face is None:
            table.append(part)
        else:
            parent_rows.append(part.parent_rows[:-1] + table.rows)
            parent_time_var.append(part.parent_time_var)
            table.append(part.pencils)
    pencils = table.columns()
    if parent_pixel_face is None:
        pencils["ring_nodes_deposited"] = _ring_nodes_deposited(elements, config=config)
    else:
        pencils["parent_rows"] = np.concatenate([*parent_rows, [table.rows]])
        pencils["parent_time_var"] = np.concatenate(parent_time_var)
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
                    ring_nodes: int, parent_pixel_face: int | None) -> Pencils | PixelTree:
    from . import _prompt_numba as kernels

    node_count = (chosen.stop - chosen.start) * ring_nodes
    binned = kernels.compress_subsegments(
        start=emission.start_m, direction=emission.direction, length=emission.length_m,
        coefficient0=emission.coefficient0, coefficient2=emission.coefficient2, cone_cosine=emission.cone_cosine,
        start_ns=emission.start_ns, end_ns=emission.end_ns, cell_m=grid.cell_m, face_pixels=grid.face,
        ring_nodes=ring_nodes, a_step=grid.piece_m, origin_m=grid.origin_m, dims=grid.cells_per_axis,
        element=pieces.element[chosen], sub=pieces.sub[chosen], capacity=_hash_capacity(node_count))
    keys, moments = binned.keys, binned.moments
    if parent_pixel_face is None:
        return kernels.finish_pencils(keys=keys, rows=moments, order=np.argsort(keys))
    if grid.face % parent_pixel_face:
        raise ValueError("angular refinement must be a multiple of its parent")
    ratio = grid.face // parent_pixel_face
    ordered = kernels.hierarchy_keys(keys, grid.face, ratio)
    return kernels.hierarchy_pencils(ordered, moments, np.argsort(ordered), ratio, TINY_LIGHT,
                                     CONSERVATION_TOLERANCE)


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


class GrowingTable:
    """One pencil table made of the pencils of several ranges, in the order of :meth:`append` (step 4).

    The number of pencils is known only when the last range is binned. A
    full column moves to twice the rows; the rows not yet written are only
    reserved and take no memory. The columns move one after another, so
    beside the table there is at most one old column.

    Attributes
    ----------
    rows : int
        Pencils in the table.

    Example
    -------
    >>> from lighthit._prompt_numba import Pencils
    >>> one = Pencils(position=np.array([[1., 2., 3.]]), direction=np.array([[0., 0., 1.]]),
    ...               w0=np.array([4.]), w2=np.array([4.]), time=np.array([5.]), major=np.zeros((1, 3)),
    ...               var_major=np.zeros(1), var_minor=np.zeros(1), shape=np.zeros((1, 4)))
    >>> table = GrowingTable()
    >>> table.append(one)
    >>> table.append(one)
    >>> table.columns()["w0"], table.columns()["shape"].shape
    (array([4., 4.]), (2, 4))
    """

    def __init__(self) -> None:
        self.rows = 0
        self._columns: dict[str, np.ndarray] = {}

    def append(self, pencils: Pencils) -> None:
        """Put the pencils of a range after those already in the table."""
        if not self._columns:
            # the arrays of the first range serve as they are: most sources have one range
            self._columns = {name: getattr(pencils, name) for name in PENCIL_COLUMNS}
            self.rows = len(pencils.w0)
            return
        first, self.rows = self.rows, self.rows + len(pencils.w0)
        for name in PENCIL_COLUMNS:
            column = self._columns[name]
            if len(column) < self.rows:
                larger = np.empty((max(self.rows, 2 * len(column)), *column.shape[1:]))
                larger[:first] = column[:first]
                self._columns[name] = column = larger
            column[first:self.rows] = getattr(pencils, name)

    def columns(self) -> dict[str, np.ndarray]:
        """The columns :data:`PENCIL_COLUMNS` of the pencils appended so far."""
        return {name: column[:self.rows] for name, column in self._columns.items()}


# ---------------------------------------------------------------------------
# 5. Screen
# ---------------------------------------------------------------------------

def compress_screen(elements: SpectralLightElements, segments: Segments, config: PromptConfig) -> dict[str, np.ndarray]:
    """The coarse pencils of the screen of the OMs, with their parents (step 5).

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
        The pencils of :func:`compress` in parent and child order.

    Example
    -------
    The light of the parents is the light of the elements:

    >>> import lighthit as lh
    >>> from lighthit.prompt import PromptConfig, Segments
    >>> track = lh.CherenkovTrack.centered([0.0, 0.0, 0.0], [0.0, 0.0, 1.0], 10.0, beta=1.0)
    >>> elements = track.to_elements(step_m=0.5)
    >>> table = compress_screen(elements, Segments.of_elements(elements), PromptConfig())
    >>> parents = table["parent_rows"][:-1]
    >>> bool(np.isclose(table["w0"][parents].sum(), elements.coefficient0.sum(), rtol=1e-12))
    True
    """
    coarse = replace(config, cell_m=config.screen_cell_m,
                     pixel_face=config.screen_pixel_face * config.screen_refine_factor,
                     ring_nodes=config.screen_ring_nodes)
    return compress(elements, cone_cosine=segments.cone_cosine, config=coarse,
                    parent_pixel_face=int(config.screen_pixel_face))
