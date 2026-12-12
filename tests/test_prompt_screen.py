"""Coarse screen pencils: emission conservation and independence of the compression ranges."""
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip('numba')
from lighthit import _prompt_screen as screen
from lighthit import prompt
from test_prompt import shower


@pytest.mark.parametrize('factor', [1, 2, 4])
def test_nested_pencils_conserve_emission_at_every_parent(factor):
    elements = shower().elements
    cfg = prompt.PromptConfig(screen_refine_factor=factor)
    tree = screen.compress_screen(elements, prompt.Segments.of_elements(elements), cfg)
    roots = np.flatnonzero(tree['hierarchy_parent'] == -2)
    for root in roots:
        child = slice(root+1, tree['next_node'][root])
        np.testing.assert_allclose(tree['w0'][child].sum(), tree['w0'][root], rtol=1e-12)
        np.testing.assert_allclose(tree['w2'][child].sum(), tree['w2'][root], rtol=1e-12)
    np.testing.assert_allclose(tree['w0'][roots].sum(), elements.coefficient0.sum(), rtol=1e-12)


def test_zero_emission_builds_an_empty_hierarchy():
    elements = shower().elements
    elements = replace(elements, coefficient0=np.zeros(len(elements)), coefficient2=np.zeros(len(elements)))
    tree = screen.compress_screen(elements, prompt.Segments.of_elements(elements), prompt.PromptConfig())
    assert not len(tree['w0']) and not len(tree['next_node'])


def test_hierarchy_is_independent_of_compression_ranges(monkeypatch):
    elements = shower().elements
    segments = prompt.Segments.of_elements(elements)
    cfg = prompt.PromptConfig()
    whole = screen.compress_screen(elements, segments, cfg)
    monkeypatch.setattr(prompt, 'COMPRESS_RANGE_NODES', 24)
    split = screen.compress_screen(elements, segments, cfg)
    for name in whole:
        np.testing.assert_array_equal(split[name], whole[name])
