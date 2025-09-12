import numpy as np
import pytest

from patchhub.cache import Cache


def test_read_mmap_true_returns_memmap_and_is_readonly(tmp_path):
    path = str(tmp_path / "cache_mmap")
    c = Cache(backend="shelve", path=path, read_mmap=True)

    a = np.arange(1024 * 64, dtype=np.float32).reshape(1024, 64)
    c["big"] = a

    b = c["big"]
    # Com mmap_mode='r', numpy retorna memmap (subclasse de ndarray)
    import numpy as _np
    assert isinstance(b, _np.memmap), f"esperava np.memmap quando read_mmap=True, veio {type(b)}"
    # Conteúdo correto
    assert np.array_equal(np.asarray(b), a)
    # Deve ser somente leitura (escrita deve falhar)
    with pytest.raises((ValueError, TypeError)):
        b[0, 0] = 123.0

    c.clear()
    c.close()


def test_read_mmap_false_returns_ndarray(tmp_path):
    path = str(tmp_path / "cache_mmap2")
    c = Cache(backend="shelve", path=path, read_mmap=False)

    a = np.arange(256, dtype=np.int16).reshape(64, 4)
    c["x"] = a

    x2 = c["x"]
    # Com read_mmap=False deve retornar um ndarray padrão (não memmap)
    import numpy as _np
    assert isinstance(x2, _np.ndarray)
    assert not isinstance(x2, _np.memmap)
    assert np.array_equal(x2, a)

    c.clear()
    c.close()