import os

import numpy as np
import pytest

from patchhub.quantization import QuantizedDataset, ImageQuantizer
from patchhub.cache import Cache, _key_to_str


class FakeDataset:
    """Dataset mínimo usado nos testes (image, label)."""
    def __init__(self, images, labels):
        self.images = images
        self.labels = labels

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        return (self.images[idx], self.labels[idx])


def test_shared_cache_persistence_between_instances(tmp_path):
    """
    Teste A: garantir que uma cache híbrida persistida em disco permanece entre instâncias.
    Fluxo:
      - cria um Cache(backend='hybrid') em tmp_path e anexa ao dataset subjacente
      - popula a cache via QuantizedDataset qds1[1]
      - fecha o cache para simular fim de processo
      - cria nova QuantizedDataset qds2 e verifica que a chave esperada está presente
    """
    shared_path = str(tmp_path / "patchhub_shared_a")
    imgs = [
        np.full((2, 2, 3), 0, dtype=np.uint8),
        np.full((2, 2, 3), 255, dtype=np.uint8),
    ]
    labels = [0, 1]
    base = FakeDataset(imgs, labels)

    ops = [("bit_depth_reduction", {"bits": 1})]

    # Cria explicitamente um cache híbrido no underlying com caminho em tmp_path
    cache = Cache(backend="hybrid", path=shared_path, max_entries=10)
    setattr(base, "_patchhub_quant_cache", cache)

    # Cria wrapper e popula cache para index 1
    qds1 = QuantizedDataset(base, ops=ops, cache=True, share_cache_with_base=True, output_format="numpy")
    _ = qds1[1]

    # Fecha cache para simular fim de processo (flush para disco)
    cache.close()

    # Recria o QuantizedDataset (novo objeto) que deverá reutilizar o cache persistente
    qds2 = QuantizedDataset(base, ops=ops, cache=True, share_cache_with_base=True, output_format="numpy")
    store2 = qds2._get_cache_store()

    expected_key = (qds2._ops_sig, 1)
    # A store2.keys() deve expor chaves lógicas (tuplas) — garantimos compatibilidade
    assert expected_key in store2, "esperava encontrar a chave persistida no cache entre instâncias"

    # cleanup
    try:
        store2.clear()
        store2.close()
    except Exception:
        pass


def test_disk_value_is_numpy_uint8(tmp_path):
    """
    Teste B: verifica que a representação gravada no disco é um numpy.ndarray dtype uint8.
    - anexamos um Cache(backend='hybrid') ao dataset;
    - acessamos qds[0] para popular o cache;
    - lemos o valor bruto do disco via cache._disk usando a chave convertida por _key_to_str.
    """
    shared_path = str(tmp_path / "patchhub_shared_b")
    imgs = [np.full((2, 2, 3), 123, dtype=np.uint8)]
    labels = [0]
    base = FakeDataset(imgs, labels)

    ops = [("bit_depth_reduction", {"bits": 2})]

    # Configura cache híbrido em tmp_path
    cache = Cache(backend="hybrid", path=shared_path, max_entries=10)
    setattr(base, "_patchhub_quant_cache", cache)

    qds = QuantizedDataset(base, ops=ops, cache=True, share_cache_with_base=True, output_format="numpy")
    _ = qds[0]

    # Recupera chave lógica a partir das keys expostas pela Cache
    logical_keys = cache.keys()
    assert logical_keys, "esperava encontrar chaves no cache"
    key = logical_keys[0]

    # Converte para a chave bruta usada no disco e lê diretamente do shelf (implementação interna)
    raw_key = _key_to_str(key)
    # Acesso direto ao backend shelve (implementação interna do Cache)
    assert getattr(cache, "_disk", None) is not None, "esperava que o backend de disco existisse"
    raw_val = cache._disk[raw_key]

    # Verifica formato: numpy.ndarray dtype uint8
    assert isinstance(raw_val, np.ndarray), "esperava um numpy.ndarray no disco"
    assert raw_val.dtype == np.uint8, f"esperava dtype uint8 no disco, achado: {raw_val.dtype}"

    # cleanup
    try:
        cache.clear()
        cache.close()
    except Exception:
        pass