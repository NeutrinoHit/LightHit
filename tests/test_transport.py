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


def test_missing_table_without_cache_directory_names_the_cause():
    """Without a cache directory the error says that none is configured."""
    kernel = example_kernel([[3.0, 0.0, 0.0]])
    with pytest.raises(FileNotFoundError, match="no cache_directory is configured"):
        kernel.directional_cache_for(450.0, allow_build=False)


def test_missing_table_with_cache_directory_names_the_file(tmp_path):
    from dataclasses import replace
    kernel = example_kernel([[3.0, 0.0, 0.0]])
    kernel.config = replace(kernel.config, cache_directory=tmp_path)
    with pytest.raises(FileNotFoundError, match=r"directional table .*directional-.*\.npz is missing"):
        kernel.directional_cache_for(450.0, allow_build=False)


@pytest.mark.parametrize("stored_nm, found", [(500.0, "has tables at 500 nm"), (450.0, "for another water, OM")])
def test_missing_table_says_what_the_directory_has(tmp_path, monkeypatch, stored_nm, found):
    from dataclasses import replace
    from types import SimpleNamespace
    kernel = example_kernel([[3.0, 0.0, 0.0]])
    kernel.config = replace(kernel.config, cache_directory=tmp_path)
    stored = SimpleNamespace(metadata={"medium": {"wavelength_nm": stored_nm}})
    monkeypatch.setattr(kernel, "_stored_tables", lambda kind: [stored])
    with pytest.raises(FileNotFoundError, match=f"{found}.*needed is one at 450 nm"):
        kernel.directional_cache_for(450.0, allow_build=False)


def test_retained_degree_follows_the_probe_without_a_request():
    from dataclasses import replace
    from lighthit.transport import RetainedDegree
    kernel = example_kernel([[3.0, 0.0, 0.0]])
    kernel.config = replace(kernel.config, acceptance_degree=None)
    alpha = np.array([4 * np.pi, 0.0, 0.0])
    assert kernel._retained_degree(0, alpha, 0.0) == RetainedDegree(0, 0.0)


def test_requested_degree_below_the_band_limit_reports_the_residual():
    """alpha = (1, 0.5, 0.25), keep L_A = 0: residual = max(0.5, 0.25) / 1 = 0.5."""
    from dataclasses import replace
    from lighthit.transport import RetainedDegree
    kernel = example_kernel([[3.0, 0.0, 0.0]])
    kernel.config = replace(kernel.config, acceptance_degree=0)
    kept = kernel._retained_degree(2, np.array([1.0, 0.5, 0.25]), 0.0)
    assert kept == RetainedDegree(0, 0.5)


def test_prepared_cache_with_home_path_reuses_the_kernel():
    from lighthit.transport import kernel_on_prepared_cache
    grid = np.linspace(0.0, 1.2, 65)
    first = kernel_on_prepared_cache(example_kernel([[3.0, 0.0, 0.0]]), None, cache_directory="~/rte",
                                     omega_per_ns=grid, readout_omega_per_ns=grid)
    again = kernel_on_prepared_cache(first, None, cache_directory="~/rte",
                                     omega_per_ns=grid, readout_omega_per_ns=grid)
    assert again is first
