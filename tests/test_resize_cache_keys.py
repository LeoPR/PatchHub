import numpy as np
from PIL import Image

from patchhub.cache import Cache
from patchhub.resize_cache import make_cached_resize


def simple_resize_numpy(img, size, **kwargs):
    if isinstance(img, np.ndarray):
        pil = Image.fromarray(img)
    else:
        pil = img
    resized = pil.resize(size, resample=Image.NEAREST)
    return np.array(resized)


def test_version_and_dataset_id_affect_keys(tmp_path):
    path = str(tmp_path / "cache_resize_keys")
    cache = Cache(backend="shelve", path=path)

    img = np.full((12, 12, 3), 77, dtype=np.uint8)
    size = (6, 6)

    # mesma função, mas com version e dataset_id distintos
    cached_v1_a = make_cached_resize(cache, simple_resize_numpy, prefix="rz", namespace="ns", version=1, dataset_id="A")
    cached_v2_a = make_cached_resize(cache, simple_resize_numpy, prefix="rz", namespace="ns", version=2, dataset_id="A")
    cached_v1_b = make_cached_resize(cache, simple_resize_numpy, prefix="rz", namespace="ns", version=1, dataset_id="B")

    # 3 misses esperados (chaves diferentes)
    _ = cached_v1_a(img, size)
    _ = cached_v2_a(img, size)
    _ = cached_v1_b(img, size)

    m = cache.get_metrics()
    assert m["misses"] >= 3

    cache.clear()
    cache.close()


def test_min_bytes_for_disk_only_promotes_disk_then_memory_on_second_hit(tmp_path):
    path = str(tmp_path / "cache_resize_threshold")
    cache = Cache(backend="hybrid", path=path, max_entries=10)

    img = np.full((40, 40, 3), 200, dtype=np.uint8)
    size = (30, 30)  # resultado terá ~2700*3 bytes = ~8100 bytes

    cached = make_cached_resize(
        cache,
        simple_resize_numpy,
        prefix="rz",
        namespace="ns",
        version=1,
        dataset_id="D",
        min_bytes_for_disk_only=1,   # limiar minúsculo para forçar disk-only
        store_disk_only=False,
    )

    # Primeiro acesso -> miss -> grava só no disco
    _ = cached(img, size)
    m1 = cache.get_metrics()
    assert m1["misses"] >= 1
    # como usamos disk-only, a camada de memória deve ficar vazia após a primeira escrita
    assert m1["mem_size"] == 0

    # Segundo acesso -> hit -> promove à memória
    _ = cached(img, size)
    m2 = cache.get_metrics()
    assert m2["hits"] >= 1
    assert m2["mem_size"] >= 1

    cache.clear()
    cache.close()