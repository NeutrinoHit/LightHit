"""Pencils of the coarse order-1 screen and their parent/child angular hierarchy.

``compress_screen`` compresses a source into the coarse pencils of the screen
(``PromptConfig.screen_*``); ``pack_pencils`` lays fine pencils out under their
parent pixels so that an accepted parent can skip all of its children.
"""
from dataclasses import replace

import numpy as np


_FIELDS = ("position", "direction", "w0", "w2", "time", "major",
           "var_major", "var_minor", "pos_cov")


def parent_keys(keys, face, parent_face):
    """Exact parent indices of nested equi-angular cube pixels."""
    if face % parent_face:
        raise ValueError("angular refinement must be a multiple of its parent")
    factor = face // parent_face
    cell, pixel = np.divmod(keys, 6 * face * face)
    cube_face, ij = np.divmod(pixel, face * face)
    i, j = np.divmod(ij, face)
    return (cell * (6 * parent_face * parent_face)
            + (cube_face * parent_face + i // factor) * parent_face + j // factor)


def pack_pencils(parts, face, parent_face):
    """Preorder layout lets an accepted parent skip all of its children."""
    fine = {key: np.concatenate([part[0][i] for part in parts])
            for i, key in enumerate(_FIELDS)}
    coarse = {key: np.concatenate([part[1][i] for part in parts])
              for i, key in enumerate(_FIELDS)}
    fine_keys = np.concatenate([part[2] for part in parts])
    coarse_keys = np.concatenate([part[3] for part in parts])
    parents = np.searchsorted(coarse_keys, parent_keys(fine_keys, face, parent_face))
    n = len(coarse_keys)
    if np.any(parents >= n) or not np.array_equal(
            coarse_keys[parents], parent_keys(fine_keys, face, parent_face)):
        raise ValueError("inconsistent coarse angular hierarchy")
    total = np.bincount(parents, weights=fine["w0"], minlength=n)
    if not np.allclose(total, coarse["w0"], rtol=1e-10, atol=0.):
        raise ValueError("coarse angular hierarchy does not conserve emission")
    order = np.argsort(np.r_[np.arange(n), parents], kind="stable")
    inverse = np.empty(len(order), np.int64)
    inverse[order] = np.arange(len(order))
    result = {key: np.ascontiguousarray(np.concatenate([coarse[key], fine[key]])[order])
              for key in _FIELDS}
    parent = np.r_[np.full(n, -2), parents].astype(np.int64)[order]
    child = parent >= 0
    parent[child] = inverse[parent[child]]
    next_node = np.arange(1, len(order) + 1, dtype=np.int64)
    roots = np.flatnonzero(parent == -2)
    next_node[roots] = np.r_[roots[1:], len(order)] if len(roots) else []
    result["hierarchy_parent"] = parent
    result["next_node"] = next_node
    # emission-time variance of each parent about its mean over its children
    spread = np.bincount(parents, weights=fine["w0"] * (fine["time"] - coarse["time"][parents]) ** 2,
                         minlength=n) / np.maximum(coarse["w0"], 1e-300)
    result["hierarchy_time_var"] = np.ascontiguousarray(
        np.concatenate([spread, np.zeros(len(parents))])[order])
    return result


def compress_screen(elements, segments, config):
    from .prompt import compress
    coarse = replace(config, cell_m=config.screen_cell_m,
                     pixel_face=config.screen_pixel_face * config.screen_refine_factor,
                     ring_nodes=config.screen_ring_nodes)
    return compress(elements, segments, coarse,
                    _parent_pixel_face=int(config.screen_pixel_face))
