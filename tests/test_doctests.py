"""The examples in the docstrings of the rewritten modules run and give their answers."""
import doctest
import importlib

import pytest

#: Modules whose docstring examples are checked.
MODULES = ["constants", "_version", "_memory", "_portable", "medium", "model", "receiver",
           "geometry", "vmf", "hdf5_minimal", "shower_nodes", "figures.medium", "figures.vmf",
           "angular", "_angular_numba", "green", "single", "single_fast", "readout",
           "figures.green", "figures.readout",
           "g4_source", "sources", "track_arrival", "emission_cells", "cell_numbering",
           "figures.sources", "figures.emission_cells", "direct_ring", "_direct_ring_numba",
           "_ring_light_numba", "_ring_strings_numba", "_spread_cone_numba",
           "cache", "rotation", "directional", "_directional_numba", "figures.directional"]


@pytest.mark.parametrize("name", MODULES)
def test_docstring_examples(name):
    module = importlib.import_module(f"lighthit.{name}")
    result = doctest.testmod(module, optionflags=doctest.NORMALIZE_WHITESPACE)
    assert result.failed == 0
