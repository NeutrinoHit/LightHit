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
