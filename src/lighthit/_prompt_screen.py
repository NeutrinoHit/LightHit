r"""Parent pixels of the pencils: the pencils of the screen and the hierarchy of the fine pass.

Why
---
A pencil far from the direction of an OM scatters into it alike with its
neighbours in direction; near that direction it does not. The pencils are
therefore also summed into *parent* pixels of a coarser cube sphere, and a
parent stands for its children for an OM when it lies far from the OM cone
(:func:`lighthit._receiver_first_groups.pencil_groups`). The screen of the
OMs (step 5a of :mod:`lighthit.prompt`) reads such a hierarchy of coarse
pencils; the fine pass reads one with ``PromptConfig.fine_parent_pixel_face``
(``docs/route-speed.md``, "Parent pixels").

Notation
--------
=====================  ===============================  ==================
symbol                 name in the code                 unit
=====================  ===============================  ==================
:math:`F,\ F_p`        ``face``, ``parent_face``:       1
                       pixels along a cube edge
:math:`s`              :math:`F/F_p`, children along    1
                       a parent edge
:math:`c,\ f`          cell and cube face of a pixel    1
:math:`i,\ j`          pixel on its face                1
:math:`w_0,\ t`        light and emission time of a     photons nm, ns
                       pencil
=====================  ===============================  ==================

Method
------
1. **Parent** (:func:`parent_keys`): the pencil of cell :math:`c`, face
   :math:`f` and pixel :math:`(i, j)`, numbered
   :math:`c\,6F^2 + (fF + i)F + j`, belongs to the parent
   :math:`c\,6F_p^2 + (fF_p + \lfloor i/s\rfloor)F_p + \lfloor j/s\rfloor`.
2. **Sums** (:func:`lighthit.prompt.compress` with ``parent_pixel_face``):
   the ring nodes of every range of cells go into both kinds of pixels.
3. **Layout** (:func:`pack_pencils`): every parent is followed by its
   children (preorder). ``hierarchy_parent`` holds the row of the parent of
   a child and :data:`ROOT_PARENT` for a parent; ``next_node`` of a parent
   is the row of the next parent, so an accepted parent skips its children.
   ``hierarchy_time_var`` of a parent is the spread of the times of its
   children,

   .. math::
       \sigma_t^2 = \frac{\sum_{children} w_0\,(t - \bar t)^2}{\sum w_0} .

4. **Screen** (:func:`compress_screen`): the coarse pencils of the screen
   with cells of ``screen_cell_m``, ``screen_ring_nodes`` azimuths, children
   of face ``screen_pixel_face * screen_refine_factor`` and parents of face
   ``screen_pixel_face``.

The light of every parent is the sum of its children
(``tests/test_prompt_screen.py``).
"""
from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from ._prompt_numba import Pencils
    from .prompt import PromptConfig, Segments
    from .sources import SpectralLightElements

#: ``hierarchy_parent`` of a parent pixel.
ROOT_PARENT = -2

#: Largest relative difference of the light of a parent and the sum of its
#: children: both are sums of the same ring nodes in another order.
CONSERVATION_TOLERANCE = 1e-10

#: Divides by the light of a parent without light.
TINY_LIGHT = 1e-300

#: Keys of a pencil table and the fields of :class:`lighthit._prompt_numba.Pencils`.
PENCIL_KEYS = {"position": "position", "direction": "direction", "w0": "w0", "w2": "w2", "time": "time",
               "major": "major", "var_major": "var_major", "var_minor": "var_minor",
               "pos_cov": "position_covariance"}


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


def pencil_table(parts: list) -> dict:
    """One pencil table from the pencils of several ranges, in their order.

    Parameters
    ----------
    parts : list of lighthit._prompt_numba.Pencils

    Returns
    -------
    dict
        The arrays of :func:`lighthit.prompt.compress` under the keys of
        :data:`PENCIL_KEYS`.

    Example
    -------
    >>> from lighthit._prompt_numba import Pencils
    >>> one = Pencils(*(np.zeros((1, 3)) for _ in range(9)))
    >>> pencil_table([one, one])["pos_cov"].shape
    (2, 3)
    """
    return {key: np.concatenate([getattr(part, field) for part in parts]) for key, field in PENCIL_KEYS.items()}


def parent_keys(keys: np.ndarray, *, face: int, parent_face: int) -> np.ndarray:
    r"""Numbers of the parent pixels of the pencils ``keys`` (step 1).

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
        :math:`F_p`; it must divide :math:`F`.

    Returns
    -------
    (P,) int64 array
        Parent numbers.

    Example
    -------
    Pixel (3, 2) of face 1 in cell 1 of a cube of 4 pixels per edge lies in
    parent (1, 1) of the cube of 2, number :math:`1\cdot 24 + (1\cdot 2 + 1)\cdot 2 + 1`:

    >>> parent_keys(np.array([1 * 96 + (1 * 4 + 3) * 4 + 2]), face=4, parent_face=2)
    array([31])
    """
    if face % parent_face:
        raise ValueError("angular refinement must be a multiple of its parent")
    children = face // parent_face
    cell, pixel = np.divmod(keys, 6 * face * face)
    cube_face, on_face = np.divmod(pixel, face * face)
    i, j = np.divmod(on_face, face)
    return (cell * (6 * parent_face * parent_face)
            + (cube_face * parent_face + i // children) * parent_face + j // children)


def pack_pencils(parts: list, *, face: int, parent_face: int) -> dict:
    r"""Parents followed by their children, with the links of the hierarchy (step 3).

    Parameters
    ----------
    parts : list of RangePencils
        The ranges of :func:`lighthit.prompt.compress`.
    face, parent_face : int
        :math:`F` and :math:`F_p`.

    Returns
    -------
    dict
        The pencil arrays of :func:`lighthit.prompt.compress` for parents and
        children in preorder, and ``hierarchy_parent``, ``next_node``,
        ``hierarchy_time_var`` (ns\ :sup:`2`, 0 for a child).

    Raises
    ------
    ValueError
        A child without its parent, or a parent whose light is not the sum
        of its children.

    Example
    -------
    ``tests/test_prompt_screen.py`` checks the light of every parent.
    """
    fine = pencil_table([part.fine for part in parts])
    coarse = pencil_table([part.coarse for part in parts])
    fine_keys = np.concatenate([part.fine_keys for part in parts])
    coarse_keys = np.concatenate([part.coarse_keys for part in parts])

    # parent of every child, and the light of every parent
    of_child = parent_keys(fine_keys, face=face, parent_face=parent_face)
    parents = np.searchsorted(coarse_keys, of_child)
    count = len(coarse_keys)
    if np.any(parents >= count) or not np.array_equal(coarse_keys[parents], of_child):
        raise ValueError("inconsistent coarse angular hierarchy")
    total = np.bincount(parents, weights=fine["w0"], minlength=count)
    if not np.allclose(total, coarse["w0"], rtol=CONSERVATION_TOLERANCE, atol=0.):
        raise ValueError("coarse angular hierarchy does not conserve emission")

    # preorder: every parent, then its children
    order = np.argsort(np.r_[np.arange(count), parents], kind="stable")
    inverse = np.empty(len(order), np.int64)
    inverse[order] = np.arange(len(order))
    result = {key: np.ascontiguousarray(np.concatenate([coarse[key], fine[key]])[order]) for key in PENCIL_KEYS}
    parent = np.r_[np.full(count, ROOT_PARENT), parents].astype(np.int64)[order]
    child = parent >= 0
    parent[child] = inverse[parent[child]]
    next_node = np.arange(1, len(order) + 1, dtype=np.int64)
    roots = np.flatnonzero(parent == ROOT_PARENT)
    next_node[roots] = np.r_[roots[1:], len(order)] if len(roots) else []
    result["hierarchy_parent"] = parent
    result["next_node"] = next_node

    # spread of the emission times of the children about their parent
    spread = np.bincount(parents, weights=fine["w0"] * (fine["time"] - coarse["time"][parents]) ** 2,
                         minlength=count) / np.maximum(coarse["w0"], TINY_LIGHT)
    result["hierarchy_time_var"] = np.ascontiguousarray(np.concatenate([spread, np.zeros(len(parents))])[order])
    return result


def compress_screen(elements: SpectralLightElements, segments: Segments, config: PromptConfig) -> dict:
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
    ``tests/test_prompt_screen.py`` checks the light of every parent.
    """
    from .prompt import compress
    coarse = replace(config, cell_m=config.screen_cell_m,
                     pixel_face=config.screen_pixel_face * config.screen_refine_factor,
                     ring_nodes=config.screen_ring_nodes)
    return compress(elements, cone_cosine=segments.cone_cosine, config=coarse,
                    parent_pixel_face=int(config.screen_pixel_face))
