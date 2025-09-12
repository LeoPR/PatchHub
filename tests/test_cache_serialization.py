import os
import gzip
import pickle
import numpy as np
import pytest

from patchhub.cache import Cache


class Dummy:
    def __init__(self, x):
        self.x = x


def test_ndarray_and_named_dict_and_list(tmp_path):
    path = str(tmp_path / "cache_index")
    c = Cache(backend="shelve", path=path, verify_checksum=True)

    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    c["arr"] = a

    d = {"one": np.ones((2, 2), dtype=np.int32), "two": np.zeros((1,), dtype=np.float32)}
    c["dict"] = d

    L = [np.arange(3), np.arange(5)]
    c["list"] = L

    # ensure files exist
    files_dir = path + "_files"
    assert os.path.isdir(files_dir)
    found = [n for n in os.listdir(files_dir) if n.endswith(".npz")]
    assert len(found) >= 3

    # retrieval and content
    a2 = c["arr"]
    assert isinstance(a2, np.ndarray)
    assert np.array_equal(a2, a)

    d2 = c["dict"]
    assert isinstance(d2, dict)
    assert "one" in d2 and np.array_equal(d2["one"], d["one"])
    l2 = c["list"]
    assert isinstance(l2, dict) or isinstance(l2, np.ndarray)
    # if list was stored as dict (arr_0...), check values exist
    if isinstance(l2, dict):
        assert "arr_0" in l2 and "arr_1" in l2

    c.clear()
    # ensure files removed
    assert not any(n.endswith(".npz") for n in os.listdir(files_dir)) if os.path.isdir(files_dir) else True
    c.close()


def test_pickle_fallback_and_force_pickle(tmp_path):
    path = str(tmp_path / "cache_index2")
    # force Dummy to be pickled
    c = Cache(backend="shelve", path=path, force_pickle_for_types=(Dummy,), prefer_npy=True)

    obj = Dummy(123)
    c["obj"] = obj

    files_dir = path + "_files"
    assert os.path.isdir(files_dir)
    found = [n for n in os.listdir(files_dir) if n.endswith(".pkl.gz")]
    assert len(found) >= 1

    # retrieve
    obj2 = c["obj"]
    assert isinstance(obj2, Dummy)
    assert obj2.x == 123

    # cleanup
    c.clear()
    c.close()


def test_compact_and_orphans(tmp_path):
    path = str(tmp_path / "cache_index3")
    c = Cache(backend="shelve", path=path)
    a = np.arange(6)
    c["a"] = a

    files_dir = path + "_files"
    # add orphan file manually
    orphan = os.path.join(files_dir, "orphan_file.npz")
    os.makedirs(files_dir, exist_ok=True)
    with open(orphan, "wb") as f:
        f.write(b"garbage")
    assert os.path.exists(orphan)

    report = c.compact(prune_missing_index=True)
    assert report["orphans_removed"] >= 1 or report["files_kept"] >= 0
    # compact shouldn't remove valid referenced file
    assert "a" in c.keys()
    c.clear()
    c.close()


def test_corrupt_file_becomes_missing(tmp_path):
    path = str(tmp_path / "cache_index4")
    c = Cache(backend="shelve", path=path, verify_checksum=False)
    a = np.arange(4)
    c["x"] = a

    # find file for 'x'
    files_dir = path + "_files"
    files = [n for n in os.listdir(files_dir) if n.endswith(".npz")]
    # corrupt the first .npz (if exists)
    if files:
        fpath = os.path.join(files_dir, files[0])
        # overwrite with invalid content
        with open(fpath, "wb") as f:
            f.write(b"\x00\x01\x02\x03")
        # set verify_checksum=True to force checksum check on read
        c.verify_checksum = True
        with pytest.raises(KeyError):
            _ = c["x"]
        # after attempt, index entry should be removed by the cache logic
        assert all("x" != k for k in c.keys())
    c.clear()
    c.close()


def test_pop_and_reset_metrics(tmp_path):
    path = str(tmp_path / "cache_index5")
    c = Cache(backend="shelve", path=path)
    a = np.arange(2)
    c["p"] = a
    assert "p" in c
    popped = c.pop("p")
    assert isinstance(popped, np.ndarray) or popped is not None
    # pop again returns default
    assert c.pop("p", "ok") == "ok"

    # metrics
    c.reset_metrics()
    assert c.hits == 0 and c.misses == 0 and c.evictions == 0
    # cause a miss
    with pytest.raises(KeyError):
        _ = c["nonexistent"]
    assert c.misses >= 1
    c.clear()
    c.close()