"""Analytic and limiting cases of the transport kernel bookkeeping."""
import numpy as np
import pytest

from lighthit.direct_ring import example_kernel
from lighthit.transport import AcceptanceExpansion, CacheBuildEntry, CacheBuildReport


def test_unit_acceptance_has_only_the_monopole():
    """A(mu) = 1 gives alpha_0 = 2 pi int P_0 dmu = 4 pi and alpha_l = 0 for l > 0."""
    expansion = example_kernel([[3.0, 0.0, 0.0]]).acceptance()
    assert isinstance(expansion, AcceptanceExpansion)
    assert expansion.alpha[0] == pytest.approx(4 * np.pi)
    assert np.max(np.abs(expansion.alpha[1:]), initial=0.0) < 1e-9
    assert expansion["alpha"] is expansion.alpha
    with pytest.raises(KeyError):
        expansion["beta"]


def test_table_file_name_is_prefix_and_key():
    kernel = example_kernel([[3.0, 0.0, 0.0]])
    assert kernel.table_path("directional", "k") is None
    from dataclasses import replace
    kernel.config = replace(kernel.config, cache_directory="cache")
    assert kernel.table_path("directional", "k").name == "directional-k.npz"


def test_memory_hit_adds_one_entry_and_returns_the_open_table():
    """A band whose table is open is served from memory, one entry per call."""
    kernel = example_kernel([[3.0, 0.0, 0.0]])
    open_table = object()
    kernel.directional_caches[kernel.directional_cache_key(450.0)] = open_table
    entries: list[CacheBuildEntry] = []
    for _ in range(2):
        assert kernel.directional_cache_for(450.0, entries=entries) is open_table
    assert [entry.status for entry in entries] == ["memory", "memory"]
    assert CacheBuildReport(tuple(entries)).loaded == 2


def test_empty_build_reports_nothing(tmp_path):
    kernel = example_kernel([[3.0, 0.0, 0.0]]).build(wavelengths_nm=[])
    assert kernel.last_build_report.entries == ()
