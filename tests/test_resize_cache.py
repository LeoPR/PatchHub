import os
from PIL import Image
import numpy as np
import pytest

from patchhub.cache import Cache
from patchhub.resize_cache import make_cached_resize


def resize_fn_numpy(img, size, **kwargs):
    """
    Exemplo simples de resize que sempre retorna numpy.ndarray.
    Converte para PIL para usar o algoritmo de redimensionamento do Pillow.
    """
    if isinstance(img, np.ndarray):
        pil = Image.fromarray(img)
    else:
        pil = img
    resized = pil.resize(size, resample=Image.NEAREST)
    return np.array(resized)


def resize_fn_pil(img, size, **kwargs):
    """
    Exemplo simples de resize que sempre retorna PIL.Image.
    """
    if isinstance(img, np.ndarray):
        pil = Image.fromarray(img)
    else:
        pil = img
    return pil.resize(size, resample=Image.NEAREST)


def test_cached_resize_numpy_returns_and_metrics(tmp_path):
    path = str(tmp_path / "cache_resize_numpy")
    cache = Cache(backend="shelve", path=path)
    cached = make_cached_resize(cache=cache, resize_fn=resize_fn_numpy, store_disk_only=False)

    img = np.full((20, 20, 3), 128, dtype=np.uint8)
    size = (10, 10)

    # Primeiro acesso: miss
    out1 = cached(img, size)
    assert isinstance(out1, np.ndarray)
    metrics = cache.get_metrics()
    assert metrics["misses"] >= 1

    # Segundo acesso: hit
    out2 = cached(img, size)
    assert isinstance(out2, np.ndarray)
    metrics2 = cache.get_metrics()
    assert metrics2["hits"] >= 1

    cache.clear()
    cache.close()


def test_cached_resize_pil_returns_and_metrics(tmp_path):
    path = str(tmp_path / "cache_resize_pil")
    cache = Cache(backend="shelve", path=path)
    cached = make_cached_resize(cache=cache, resize_fn=resize_fn_pil, store_disk_only=False)

    img = Image.fromarray(np.full((16, 16, 3), 200, dtype=np.uint8))
    size = (8, 8)

    # Primeiro acesso: miss
    out1 = cached(img, size)
    assert isinstance(out1, Image.Image)
    metrics = cache.get_metrics()
    assert metrics["misses"] >= 1

    # Segundo acesso: hit
    out2 = cached(img, size)
    assert isinstance(out2, Image.Image)
    metrics2 = cache.get_metrics()
    assert metrics2["hits"] >= 1

    cache.clear()
    cache.close()