"""The minimal HDF5 reader gives the arrays that h5py gives, on files h5py writes."""
import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from lighthit.hdf5_minimal import File

STEP = np.dtype([("uid", "<i8"), ("x", "<f8"), ("y", "<f4"), ("beta", "<f8"), ("pdg", "<i4")])


def steps(count, seed=0):
    rng = np.random.default_rng(seed)
    rows = np.zeros(count, STEP)
    rows["uid"] = rng.integers(0, 1000, count)
    rows["x"] = rng.normal(size=count)
    rows["y"] = rng.normal(size=count).astype(np.float32)
    rows["beta"] = rng.random(count)
    rows["pdg"] = rng.choice([11, -11, 22], count)
    return rows


@pytest.fixture
def stored(tmp_path):
    """A file in the earliest layout with the storage variants of the step files."""
    path = tmp_path / "steps.h5"
    data = {
        "event_0/tracks": steps(1000),
        "event_0/energy": np.linspace(0.0, 1.0, 17),
        "event_1/tracks": steps(5000, seed=1),
        "event_1/count": np.arange(300, dtype="<u2"),
        "event_2/tracks": steps(2500, seed=2),
        "event_2/name": np.array([b"electron", b"muon"], "S8"),
        "matrix": np.arange(12.0).reshape(3, 4),
    }
    with h5py.File(path, "w", libver="earliest") as f:
        f.create_dataset("event_0/tracks", data=data["event_0/tracks"])
        f.create_dataset("event_0/energy", data=data["event_0/energy"])
        f.create_dataset("event_1/tracks", data=data["event_1/tracks"], chunks=(700,),
                         compression="gzip", shuffle=True, fletcher32=True)
        f.create_dataset("event_1/count", data=data["event_1/count"], chunks=(64,))
        f.create_dataset("event_2/tracks", data=data["event_2/tracks"], chunks=(512,),
                         compression="gzip")
        f.create_dataset("event_2/name", data=data["event_2/name"])
        f.create_dataset("matrix", data=data["matrix"])
        # many attributes push the header messages into continuation blocks
        for k in range(40):
            f["event_0/tracks"].attrs[f"note_{k}"] = np.arange(k + 1.0)
            f["event_1/tracks"].attrs[f"note_{k}"] = k
    return path, data


def test_every_dataset_reads_as_with_h5py(stored):
    path, data = stored
    reader = File(path)
    for name, expected in data.items():
        values = reader.dataset(name)
        assert values.dtype == expected.dtype, name
        np.testing.assert_array_equal(values, expected, err_msg=name)


def test_groups_and_missing_names(stored):
    path, _ = stored
    reader = File(path)
    assert reader.groups() == ["event_0", "event_1", "event_2", "matrix"]
    assert reader.groups("event_2") == ["name", "tracks"]
    with pytest.raises(KeyError):
        reader.dataset("event_3/tracks")


def test_not_an_hdf5_file(tmp_path):
    path = tmp_path / "text.h5"
    path.write_bytes(b"not an hdf5 file at all")
    with pytest.raises(ValueError):
        File(path)


def _compound_message(reader, name):
    """Position and size of the datatype message of the dataset ``name`` in the root group."""
    from lighthit.hdf5_minimal import MESSAGE_DATATYPE
    entry = reader._group_links(reader.root)[name]
    return reader._object_header(entry.header_address).one(MESSAGE_DATATYPE)


def _recode_compound(raw, position, version):
    """A version-1 compound datatype message re-encoded as ``version`` 2 or 3.

    Section IV.A.2.d of the HDF5 File Format Specification 3.0: in version 2
    the name is NUL-padded to a multiple of 8 bytes and followed by a 4-byte
    offset; in version 3 the name is not padded and the offset takes the
    fewest bytes that hold the compound size.
    """
    members = int.from_bytes(raw[position + 1:position + 3], "little")
    size = int.from_bytes(raw[position + 4:position + 8], "little")
    out = bytearray([(version << 4) | 6]) + raw[position + 1:position + 8]
    cursor = position + 8
    for _ in range(members):
        name_end = raw.index(b"\0", cursor)
        name = bytes(raw[cursor:name_end + 1])
        padded_end = cursor + (name_end - cursor + 8) // 8 * 8
        offset = int.from_bytes(raw[padded_end:padded_end + 4], "little")
        member = padded_end + 4 + 1 + 3 + 4 + 4 + 16
        # the members here are fixed- and floating-point: 8 bytes of head and 4 or 12 of properties
        member_end = member + 8 + (4 if raw[member] & 0x0F == 0 else 12)
        if version == 2:
            out += name.ljust((len(name) + 7) // 8 * 8, b"\0") + offset.to_bytes(4, "little")
        else:
            width = max(1, (size.bit_length() + 7) // 8)
            out += name + offset.to_bytes(width, "little")
        out += raw[member:member_end]
        cursor = member_end
    return bytes(out)


@pytest.mark.parametrize("version", [2, 3])
def test_compound_datatype_versions_2_and_3(tmp_path, version):
    # a version-1 compound written by libhdf5, re-encoded by hand; h5py reads the
    # re-encoded file too, so the encoding follows the specification
    path = tmp_path / "compound.h5"
    expected = steps(50)
    with h5py.File(path, "w", libver="earliest") as f:
        f.create_dataset("tracks", data=expected)
    raw = bytearray(path.read_bytes())
    position, body_size = _compound_message(File(path), "tracks")
    assert raw[position] >> 4 == 1
    message = _recode_compound(raw, position, version)
    assert len(message) <= body_size
    raw[position:position + body_size] = message.ljust(body_size, b"\0")
    recoded = tmp_path / f"compound-v{version}.h5"
    recoded.write_bytes(bytes(raw))
    with h5py.File(recoded, "r") as f:
        np.testing.assert_array_equal(f["tracks"][()], expected)
    values = File(recoded).dataset("tracks")
    assert values.dtype == expected.dtype
    np.testing.assert_array_equal(values, expected)


def test_a_chunk_stored_without_its_filters_is_read_as_stored(tmp_path):
    """Bit i of the filter mask of a chunk marks the filter i of the pipeline as not applied:
    two chunks of a gzip dataset written raw (mask 1), one deflated (mask 0)."""
    path = tmp_path / "masked.h5"
    expected = np.arange(15.0)
    with h5py.File(path, "w", libver="earliest") as f:
        dataset = f.create_dataset("x", shape=(15,), dtype="<f8", chunks=(5,), compression="gzip")
        dataset.id.write_direct_chunk((0,), expected[:5].tobytes(), filter_mask=1)
        dataset.id.write_direct_chunk((5,), __import__("zlib").compress(expected[5:10].tobytes()), filter_mask=0)
        dataset.id.write_direct_chunk((10,), expected[10:].tobytes(), filter_mask=1)
    with h5py.File(path, "r") as f:
        np.testing.assert_array_equal(f["x"][()], expected)
    np.testing.assert_array_equal(File(path).dataset("x"), expected)


def test_a_dataset_is_not_a_group(stored):
    path, _ = stored
    reader = File(path)
    with pytest.raises(KeyError, match="is not a group"):
        reader.groups("event_0/energy")
    with pytest.raises(KeyError, match="is not a group"):
        reader.dataset("event_0/energy/x")


def test_compact_datasets_of_more_than_one_dimension_are_read(tmp_path):
    """Compact storage holds the data inside the header; shape and values come back."""
    path = tmp_path / "compact.h5"
    expected = np.arange(12.0).reshape(3, 4)
    with h5py.File(path, "w", libver="earliest") as f:
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_layout(h5py.h5d.COMPACT)
        space = h5py.h5s.create_simple(expected.shape)
        dataset = h5py.h5d.create(f.id, b"compact", h5py.h5t.IEEE_F64LE, space, plist)
        dataset.write(h5py.h5s.ALL, h5py.h5s.ALL, expected)
    np.testing.assert_array_equal(File(path).dataset("compact"), expected)
