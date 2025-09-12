"""
Wrapper pequeno para adicionar cache ao passo de resize sem alterar a função
de resize original.

Como usar:
- from patchhub.resize_cache import make_cached_resize
- cached_fn = make_cached_resize(
      cache=Cache(...),
      resize_fn=your_resize_fn,
      prefix="resize",
      namespace=None,
      version=1,
      dataset_id=None,
      min_bytes_for_disk_only=None,
      store_disk_only=False
  )
- out = cached_fn(image, size, **kwargs)

Detalhes:
- A chave do cache é gerada a partir de:
  (prefix, namespace, version, dataset_id, sha256(image), size, kwargs_ordenados)
- No miss, chama resize_fn(image, size, **kwargs), armazena o resultado no cache e retorna.
- Pode optar por armazenar somente no disco (store_disk_only=True) ou ativar um threshold
  (min_bytes_for_disk_only) para gravar grandes resultados somente no disco.
- Mantém o tipo de retorno da função (np.ndarray, PIL.Image, etc.).
"""
from __future__ import annotations

import hashlib
import io
import pickle
from typing import Any, Callable, Optional, Tuple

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
        meta = f"pil|{img.mode}|{img.size}".encode("utf-8")
        return meta + b"::" + img.tobytes()
    try:
        return b"pkl::" + pickle.dumps(img, protocol=pickle.HIGHEST_PROTOCOL)
    except Exception:
        return repr(img).encode("utf-8")


def _image_hash(img: Any) -> str:
    b = _image_to_bytes(img)
    return hashlib.sha256(b).hexdigest()


def _normalize_size(size: Tuple[int, int]) -> Tuple[int, int]:
    return tuple(int(x) for x in size)


def _approx_size_bytes(obj: Any) -> int:
    """
    Estima o tamanho do objeto em bytes para decidir store_disk_only automático.
    """
    try:
        if isinstance(obj, np.ndarray):
            return int(obj.nbytes)
        if isinstance(obj, Image.Image):
            # raw bytes (modo determinístico)
            return len(obj.tobytes())
        # fallback: pickle
        return len(pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL))
    except Exception:
        # pior caso: palpite pequeno
        return 0


def make_cached_resize(
    cache: Cache,
    resize_fn: Callable[[Any, Tuple[int, int]], Any],
    *,
    prefix: str = "resize",
    namespace: Optional[str] = None,
    version: int = 1,
    dataset_id: Optional[str] = None,
    min_bytes_for_disk_only: Optional[int] = None,
    store_disk_only: bool = False,
) -> Callable[[Any, Tuple[int, int]], Any]:
    """
    Retorna uma função que faz resize usando resize_fn com cache.

    Args:
      cache: instância de patchhub.cache.Cache
      resize_fn: função original (image, size, **kwargs) -> result (np.ndarray, PIL.Image, etc.)
      prefix: prefixo textual para a chave (útil para distinguir caches)
      namespace: namespace lógico adicional (p.ex. "train", "val", "mnist")
      version: versão do algoritmo (ao mudar, evita colisão com entradas antigas)
      dataset_id: identificador da origem dos dados (p.ex. caminho, nome do dataset)
      min_bytes_for_disk_only: se definido, e o resultado exceder esse tamanho, grava usando set_disk_only
      store_disk_only: força gravar sempre com set_disk_only independentemente do tamanho
    """
    def cached(image: Any, size: Tuple[int, int], **fn_kwargs: Any) -> Any:
        sz = _normalize_size(size)
        img_hash = _image_hash(image)
        # kwargs ordenados para determinismo; assumimos valores hashable/serializáveis
        kw_tuple = tuple(sorted(fn_kwargs.items()))
        key = (prefix, namespace, int(version), dataset_id, img_hash, sz, kw_tuple)

        # tenta obter do cache
        try:
            val = cache[key]
            return val
        except KeyError:
            pass

        # miss -> computa
        result = resize_fn(image, sz, **fn_kwargs)

        # decide se armazena apenas em disco
        use_disk_only = bool(store_disk_only)
        if not use_disk_only and (min_bytes_for_disk_only is not None):
            try:
                if _approx_size_bytes(result) >= int(min_bytes_for_disk_only):
                    use_disk_only = True
            except Exception:
                # se falhar cálculo, ignora threshold
                pass

        # grava no cache
        try:
            if use_disk_only and hasattr(cache, "set_disk_only"):
                cache.set_disk_only(key, result)
            else:
                cache[key] = result
        except Exception:
            # falha ao escrever no cache não deve quebrar pipeline
            pass

        return result

    return cached