"""
Wrapper pequeno para adicionar cache ao passo de resize sem alterar a função
de resize original.

Como usar:
- from patchhub.resize_cache import make_cached_resize
- cached_fn = make_cached_resize(cache=Cache(...), resize_fn=your_resize_fn, store_disk_only=False)
- out = cached_fn(image, size, **kwargs)

Detalhes:
- A chave do cache é gerada a partir de um hash do conteúdo da imagem + tamanho + kwargs.
- No miss, chama resize_fn(image, size, **kwargs), armazena o resultado no cache e retorna.
- Pode optar por armazenar somente no disco (store_disk_only=True) usando cache.set_disk_only.
- Mantém o tipo de retorno da função (se a função retornar PIL.Image, será retornada PIL.Image).
"""
from __future__ import annotations

import hashlib
import io
import pickle
from typing import Any, Callable, Tuple

import numpy as np
from PIL import Image

from patchhub.cache import Cache


def _image_to_bytes(img: Any) -> bytes:
    """
    Converte PIL.Image ou numpy.ndarray em bytes determinísticos para hashing.
    - numpy.ndarray: usa tobytes() + shape + dtype
    - PIL.Image: usa modo + size + raw bytes (tobytes())
    """
    if isinstance(img, np.ndarray):
        arr = np.ascontiguousarray(img)
        meta = f"nd|{arr.shape}|{arr.dtype}".encode("utf-8")
        return meta + b"::" + arr.tobytes()
    if isinstance(img, Image.Image):
        # usar modo, size e bytes brutos (tobytes) para identificar imagem
        meta = f"pil|{img.mode}|{img.size}".encode("utf-8")
        return meta + b"::" + img.tobytes()
    # fallback: pickle (menos eficiente, mas seguro)
    try:
        return b"pkl::" + pickle.dumps(img, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        # última tentativa: repr
        return repr(img).encode("utf-8")


def _image_hash(img: Any) -> str:
    b = _image_to_bytes(img)
    return hashlib.sha256(b).hexdigest()


def _normalize_size(size: Tuple[int, int]) -> Tuple[int, int]:
    # garante que seja tupla de ints (w,h) ou (h,w) conforme sua API; deixamos como passada
    return tuple(int(x) for x in size)


def make_cached_resize(
    cache: Cache,
    resize_fn: Callable[[Any, Tuple[int, int], Any], Any],
    *,
    prefix: str = "resize",
    store_disk_only: bool = False,
) -> Callable[[Any, Tuple[int, int], Any], Any]:
    """
    Retorna uma função que faz resize usando resize_fn com cache.

    Args:
      cache: instância de patchhub.cache.Cache
      resize_fn: função original (image, size, **kwargs) -> result (np.ndarray or PIL.Image or outro)
      prefix: prefixo textual para a chave (útil para distinguir caches)
      store_disk_only: se True, ao gravar para o cache usa cache.set_disk_only(key, value),
                       senão usa cache[key] = value (memória+disco).
    """
    def cached(image: Any, size: Tuple[int, int], **fn_kwargs: Any) -> Any:
        sz = _normalize_size(size)
        img_hash = _image_hash(image)
        # key lógica: tuple, a Cache cuidará de serializar para string quando necessário
        key = (prefix, img_hash, sz, tuple(sorted(fn_kwargs.items())))
        # Tenta obter do cache
        try:
            val = cache[key]
            return val
        except KeyError:
            # miss -> computa
            result = resize_fn(image, sz, **fn_kwargs)
            # armazena no cache; se preferir set_disk_only (não promover à memória) use set_disk_only
            try:
                if store_disk_only and hasattr(cache, "set_disk_only"):
                    cache.set_disk_only(key, result)
                else:
                    cache[key] = result
            except Exception:
                # falha ao escrever no cache não deve quebrar pipeline
                pass
            return result

    return cached