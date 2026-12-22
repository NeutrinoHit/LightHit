"""Row files of the order-1 atlases: one check per file and process, a limit in bytes (``lighthit.muon.row_files``)."""
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pytest

from lighthit.muon import row_files as rf


class Row(NamedTuple):
    a: np.ndarray
    b: np.ndarray


class Reader:
    """Reads rows and counts the reads and the content checks."""

    def __init__(self):
        self.reads, self.accepted = [], 0

    def read(self, path):
        self.reads.append(path.name)
        return Row(**rf.npz_tables(path, Row._fields))

    def accept(self, row):
        self.accepted += 1
        if not np.isfinite(row.a).all():
            raise ValueError("nonfinite")


def write(path, value, *, save=np.savez):
    """A row of 2 x 100 numbers; returns its digest."""
    save(path, a=np.full((4, 25), value), b=np.asfortranarray(np.arange(100.).reshape(4, 25) + value))
    return hashlib.sha256(path.read_bytes()).hexdigest()


ROW_BYTES = 2 * 100 * 8


@pytest.fixture
def hashed(monkeypatch):
    """Number of files read for their digest."""
    count = []
    original = Path.read_bytes
    monkeypatch.setattr(Path, "read_bytes", lambda self: count.append(self.name) or original(self))
    return count


@pytest.mark.parametrize("save", [np.savez, np.savez_compressed])
def test_tables_equal_numpy_load_and_are_read_only(tmp_path, save):
    path = tmp_path / "row.npz"
    write(path, .1, save=save)
    tables = rf.npz_tables(path, Row._fields)
    with np.load(path) as expected:
        for name in Row._fields:
            assert tables[name].tobytes() == expected[name].tobytes()
            assert tables[name].flags.f_contiguous == expected[name].flags.f_contiguous
            assert not tables[name].flags.writeable
    mapped = isinstance(tables["a"].base, np.memmap)
    assert mapped == (save is np.savez)


def test_a_file_is_digested_once_also_after_its_row_was_dropped(tmp_path, hashed):
    digests = {name: write(tmp_path / name, value) for name, value in (("one.npz", 1.), ("two.npz", 2.))}
    hashed.clear()
    rows, reader = rf.RowFiles(limit_bytes=ROW_BYTES), Reader()
    for name in ("one.npz", "one.npz", "two.npz", "one.npz"):
        row = rows.row(tmp_path / name, sha256=digests[name], read=reader.read, accept=reader.accept)
        assert row.a[0, 0] == {"one.npz": 1., "two.npz": 2.}[name]
        assert rows.resident_bytes() == ROW_BYTES
    assert reader.reads == ["one.npz", "two.npz", "one.npz"]
    assert hashed == ["one.npz", "two.npz"] and reader.accepted == 2


def test_the_least_recently_used_row_leaves_and_a_large_row_is_still_answered(tmp_path):
    digests = {k: write(tmp_path / f"{k}.npz", float(k)) for k in range(3)}

    def ask(rows, reader, order):
        for k in order:
            rows.row(tmp_path / f"{k}.npz", sha256=digests[k], read=reader.read, accept=reader.accept)
        return [int(name[0]) for name in reader.reads]

    assert ask(rf.RowFiles(limit_bytes=2 * ROW_BYTES), Reader(), (0, 1, 0, 2, 0, 1)) == [0, 1, 2, 1]
    small = rf.RowFiles(limit_bytes=1)
    assert ask(small, Reader(), (0, 0, 1)) == [0, 1] and small.resident_bytes() == ROW_BYTES


def test_a_changed_file_is_checked_again_even_with_the_same_size_and_time(tmp_path):
    path, other = tmp_path / "row.npz", tmp_path / "other.npz"
    digest = write(path, 1.)
    rows, reader = rf.RowFiles(limit_bytes=10 * ROW_BYTES), Reader()
    options = dict(read=reader.read, accept=reader.accept)
    old = rows.row(path, sha256=digest, **options)
    # another content of the same size with the same time stamp: only the inode differs
    new_digest = write(other, 2.)
    status = path.stat()
    os.utime(other, ns=(status.st_atime_ns, status.st_mtime_ns))
    assert other.stat().st_size == status.st_size
    other.replace(path)
    with pytest.raises(ValueError, match="checksum"):
        rows.row(path, sha256=digest, **options)
    assert rows.row(path, sha256=new_digest, **options).a[0, 0] == 2.
    assert old.a[0, 0] == 1.                    # a row in use keeps its content
    # the time stamp alone
    os.utime(path, ns=(status.st_atime_ns, status.st_mtime_ns + 1))
    rows.row(path, sha256=new_digest, **options)
    assert reader.accepted == 3


def test_a_refused_table_is_refused_every_time(tmp_path):
    path = tmp_path / "row.npz"
    digest = write(path, np.nan)
    rows, reader = rf.RowFiles(limit_bytes=ROW_BYTES), Reader()
    for _ in range(2):
        with pytest.raises(ValueError, match="nonfinite"):
            rows.row(path, sha256=digest, read=reader.read, accept=reader.accept)
    assert rows.resident_bytes() == 0


def test_threads_share_one_read_per_row(tmp_path, hashed):
    digests = [write(tmp_path / f"{k}.npz", float(k)) for k in range(6)]
    hashed.clear()
    rows, reader = rf.RowFiles(limit_bytes=6 * ROW_BYTES), Reader()

    def ask(i):
        k = i % 6
        row = rows.row(tmp_path / f"{k}.npz", sha256=digests[k], read=reader.read, accept=reader.accept)
        return bool(np.all(row.a == k) and row.b[0, 1] == k + 1.)

    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(ask, range(600)))
    assert len(reader.reads) == len(hashed) == 6
    tight = rf.RowFiles(limit_bytes=ROW_BYTES)
    rows = tight
    with ThreadPoolExecutor(8) as pool:
        assert all(pool.map(ask, range(600)))
    assert tight.resident_bytes() == ROW_BYTES


def test_the_limit_comes_from_the_environment(monkeypatch):
    monkeypatch.delenv(rf.ROW_LIMIT_VARIABLE, raising=False)
    assert rf.row_limit_bytes() == rf.DEFAULT_ROW_LIMIT_BYTES
    monkeypatch.setenv(rf.ROW_LIMIT_VARIABLE, "0.25")
    assert rf.row_limit_bytes() == 250_000_000
    for text in ("0", "-1", "nan", "much"):
        monkeypatch.setenv(rf.ROW_LIMIT_VARIABLE, text)
        with pytest.raises(ValueError, match=rf.ROW_LIMIT_VARIABLE):
            rf.row_limit_bytes()
    with pytest.raises(ValueError, match="positive"):
        rf.RowFiles(limit_bytes=0)


def test_two_atlases_share_the_rows_of_the_process(tmp_path):
    from lighthit.muon.track_first_atlas import TrackFirstAtlasStore, example_atlas, write_atlas_store
    directory = write_atlas_store(example_atlas(), tmp_path)
    first, second = TrackFirstAtlasStore(directory), TrackFirstAtlasStore(directory)
    assert first.rows is second.rows is rf.shared_rows()
    assert first.time_row(0) is second.time_row(0)
    assert (first.time_row_loads, second.time_row_loads) == (1, 0)
