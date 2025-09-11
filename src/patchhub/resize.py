"""
Resize utilities and a ResizedDataset wrapper.

- ImageResizer: operações determinísticas para redimensionar imagens.
- ResizedDataset: wrapper dataset que aplica resize lazy no __getitem__.
  - Cache local por wrapper (cache=True) e cache compartilhado opt-in no dataset base
    via atributo `_patchkit_resize_cache` (share_cache_with_base=True).

Assume Pillow está disponível (nenhum fallback implementado). Aceita PIL.Image, numpy.ndarray (HWC ou HxW)
e torch.Tensor (CHW ou HWC). Por padrão retorna o mesmo tipo de entrada (output_format='same').

Size specification (size_spec):
 - Inteiro n:
    - se ratio_mode == "div" (default): divide dimensões por n -> metade se n==2
    - se ratio_mode == "mult": multiplica dimensões por n
 - Tupla (h, w) ou lista -> pixels absolutos
 - String:
    - "p:HxW" ou "p:H" ou "H x W" (ex: "14x14" ou "p:14") -> pixels absolutos
    - "r:mxn" ou "r:m" -> proporção (multiplicador)
      Ex.: "r:2x3" -> H*2, W*3 ; "r:2" -> H*2,W*2

Interpolation modes: NEAREST_EXACT, NEAREST, BILINEAR, BICUBIC, LANCZOS
"""
from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple, Union
import hashlib
import math

import numpy as np
from PIL import Image

try:
    import torch
except Exception:
    torch = None  # type: ignore


def _as_pil(img: Any) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Converte PIL.Image / numpy / torch -> PIL.Image.
    Retorna (pil_img, meta) onde meta indica tipo original e informações para reconstruir.
    Trabalha assumindo Pillow está instalado.
    """
    meta: Dict[str, Any] = {}
    if isinstance(img, Image.Image):
        meta["type"] = "pil"
        meta["mode"] = img.mode
        return img, meta

    if isinstance(img, np.ndarray):
        meta["type"] = "numpy"
        meta["dtype"] = img.dtype
        meta["orig_shape"] = img.shape
        arr = img
        # uint8 assumed 0..255, floats assumed 0..1 or >1 -> normalize heuristically
        if np.issubdtype(arr.dtype, np.integer):
            arr_u8 = arr.astype(np.uint8)
        else:
            # float
            a = arr
            if a.max() <= 1.0:
                arr_u8 = (a * 255.0).round().astype(np.uint8)
            else:
                arr_u8 = np.clip(a, 0, 255).round().astype(np.uint8)
        # handle channels
        if arr_u8.ndim == 2:
            return Image.fromarray(arr_u8, mode="L"), meta
        if arr_u8.ndim == 3 and arr_u8.shape[2] == 1:
            return Image.fromarray(arr_u8[:, :, 0], mode="L"), meta
        if arr_u8.ndim == 3 and arr_u8.shape[2] == 3:
            return Image.fromarray(arr_u8, mode="RGB"), meta
        if arr_u8.ndim == 3 and arr_u8.shape[2] == 4:
            return Image.fromarray(arr_u8, mode="RGBA"), meta
        # fallback
        return Image.fromarray(arr_u8), meta

    if torch is not None and isinstance(img, torch.Tensor):
        meta["type"] = "torch"
        meta["dtype"] = img.dtype
        meta["orig_shape"] = tuple(img.shape)
        np_arr = img.detach().cpu().numpy()
        # CHW -> HWC
        if np_arr.ndim == 3 and np_arr.shape[0] <= 4:
            np_arr = np.transpose(np_arr, (1, 2, 0))
        return _as_pil(np_arr)

    # try coercing
    arr = np.asarray(img)
    return _as_pil(arr)


def _from_pil_to_output(pil_img: Image.Image, meta: Dict[str, Any], output_format: str = "same") -> Any:
    """
    Converte PIL.Image para formato pedido:
      - 'same' -> tipo em meta['type']
      - 'pil' -> PIL.Image
      - 'numpy' -> float32 0..1 HWC ou HxW
      - 'torch' -> torch.Tensor CHW float32 0..1
    """
    out_fmt = output_format
    if out_fmt == "same":
        out_fmt = meta.get("type", "numpy")

    if out_fmt == "pil":
        return pil_img

    arr_u8 = np.asarray(pil_img)  # uint8 or similar
    arr_f = arr_u8.astype(np.float32) / 255.0

    if out_fmt == "numpy":
        return arr_f.astype(np.float32)

    if out_fmt == "torch":
        if torch is None:
            raise RuntimeError("torch não está disponível para retornar torch.Tensor")
        t = torch.from_numpy(arr_f.astype(np.float32))
        if t.ndim == 3:
            t = t.permute(2, 0, 1).contiguous()
        return t

    # default numpy
    return arr_f.astype(np.float32)


def _size_sig(size_spec: Any, ratio_mode: str) -> str:
    return hashlib.sha1(repr((size_spec, ratio_mode)).encode("utf-8")).hexdigest()


def _parse_size_spec(size_spec: Any, orig_size: Tuple[int, int], ratio_mode: str = "div") -> Tuple[int, int]:
    """
    Parse size_spec into (new_h, new_w) given original size (H, W).
    ratio_mode: "div" (default) means integer N -> divide dims by N; "mult" means multiply by N.
    """
    orig_h, orig_w = int(orig_size[1]), int(orig_size[0])  # PIL size is (W,H) but orig_size may be (W,H) or (H,W)
    # Normalize orig to (h,w)
    # If orig_size is provided as (width,height) we need to accept either; we'll treat tuple as (width,height)
    # Safer approach: assume orig_size in this function is (width, height) from PIL. We'll convert:
    # We'll expect caller to pass pil.size (width,height) and we'll invert to (h,w)
    # To avoid confusion, accept both; here orig_size is width,height -> convert:
    if isinstance(orig_size, tuple) and len(orig_size) == 2:
        w0, h0 = orig_size
        orig_h, orig_w = int(h0), int(w0)

    def ensure_positive(x: int) -> int:
        return max(1, int(x))

    # If size_spec is tuple/list
    if isinstance(size_spec, (tuple, list)) and len(size_spec) == 2:
        h = ensure_positive(size_spec[0])
        w = ensure_positive(size_spec[1])
        return h, w

    # If string
    if isinstance(size_spec, str):
        s = size_spec.strip()
        # pixel absolute e.g. "p:14x14" or "14x14"
        if s.startswith("p:"):
            s2 = s[2:]
            if "x" in s2:
                parts = s2.split("x")
                h = ensure_positive(int(parts[0]))
                w = ensure_positive(int(parts[1]))
                return h, w
            else:
                v = int(s2)
                return ensure_positive(v), ensure_positive(v)
        # ratio e.g. "r:2x3" or "r:2"
        if s.startswith("r:"):
            s2 = s[2:]
            if "x" in s2:
                parts = s2.split("x")
                m_h = float(parts[0])
                m_w = float(parts[1])
            else:
                m_h = float(s2)
                m_w = float(s2)
            new_h = int(round(orig_h * m_h))
            new_w = int(round(orig_w * m_w))
            return ensure_positive(new_h), ensure_positive(new_w)
        # bare "HxW" pixels
        if "x" in s:
            parts = s.split("x")
            h = ensure_positive(int(parts[0]))
            w = ensure_positive(int(parts[1]))
            return h, w
        # bare number as pixels
        try:
            v = int(s)
            return ensure_positive(v), ensure_positive(v)
        except Exception:
            raise ValueError(f"size_spec string não reconhecida: {size_spec}")

    # If integer/float scalar
    if isinstance(size_spec, (int, float)):
        n = float(size_spec)
        if ratio_mode == "div":
            # divide dims by n
            new_h = int(round(orig_h / max(1.0, n)))
            new_w = int(round(orig_w / max(1.0, n)))
        else:
            # multiply dims by n
            new_h = int(round(orig_h * n))
            new_w = int(round(orig_w * n))
        return ensure_positive(new_h), ensure_positive(new_w)

    raise ValueError(f"size_spec tipo não suportado: {type(size_spec)}")


def _pil_resample_from_mode(mode: str):
    """
    Map mode name to PIL resample constant.
    Supported: NEAREST_EXACT, NEAREST, BILINEAR, BICUBIC, LANCZOS
    """
    m = (mode or "").upper()
    if m in ("NEAREST_EXACT", "NEAREST"):
        return Image.NEAREST
    if m == "BILINEAR":
        return Image.BILINEAR
    if m == "BICUBIC":
        return Image.BICUBIC
    if m == "LANCZOS":
        # Pillow defines LANCZOS; if not present will raise on import earlier
        return Image.LANCZOS
    # default
    return Image.NEAREST


class ImageResizer:
    """
    Operações utilitárias para redimensionamento de imagens.
    """

    @staticmethod
    def resize(img: Any, size_spec: Any, mode: str = "NEAREST_EXACT", ratio_mode: str = "div", output_format: str = "same") -> Any:
        """
        Redimensiona uma única imagem conforme size_spec.
        output_format: 'same'|'pil'|'numpy'|'torch'
        ratio_mode: 'div'|'mult' (default 'div' interpreta inteiro como divisor)
        """
        pil_img, meta = _as_pil(img)
        orig_size = pil_img.size  # (width, height)
        new_h, new_w = _parse_size_spec(size_spec, orig_size, ratio_mode=ratio_mode)
        # PIL expects (width, height)
        resample = _pil_resample_from_mode(mode)
        resized = pil_img.resize((int(new_w), int(new_h)), resample=resample)
        return _from_pil_to_output(resized, meta, output_format=output_format)


class ResizedDataset:
    """
    Wrapper dataset que aplica redimensionamento ao item retornado pelo dataset base.
    Mantém a estrutura do retorno do base (image, label, ...).

    Args:
      base_dataset: dataset com __len__ e __getitem__ retornando (image, label, ...)
      size_spec: ver doc acima (int, tuple, str)
      mode: interpolação
      cache: ativa cache local por-wrapper
      share_cache_with_base: se True, usa/gera atributo `_patchkit_resize_cache` no dataset subjacente
      output_format: 'same'|'pil'|'numpy'|'torch'
      ratio_mode: 'div'|'mult' (default 'div')
    """

    def __init__(
        self,
        base_dataset: Any,
        size_spec: Any,
        mode: str = "NEAREST_EXACT",
        cache: bool = True,
        share_cache_with_base: bool = False,
        output_format: str = "same",
        ratio_mode: str = "div",
    ) -> None:
        self.base = base_dataset
        self.size_spec = size_spec
        self.mode = mode
        self.cache = bool(cache)
        self.share_cache_with_base = bool(share_cache_with_base)
        self.output_format = output_format
        self.ratio_mode = ratio_mode
        self.cache_local: Dict[Tuple[str, int], Any] = {}
        self._size_sig = _size_sig(size_spec, ratio_mode)

    def __len__(self) -> int:
        return len(self.base)

    @staticmethod
    def _resolve_underlying_dataset_and_index(dataset: Any, idx: int) -> Tuple[Any, int]:
        curr = dataset
        curr_idx = int(idx)
        while True:
            if hasattr(curr, "indices") and hasattr(curr, "base"):
                curr_idx = curr.indices[curr_idx]
                curr = curr.base
                continue
            break
        return curr, curr_idx

    def _get_cache_store(self) -> Dict[Any, Any]:
        if self.share_cache_with_base:
            underlying, _ = self._resolve_underlying_dataset_and_index(self.base, 0 if len(self) > 0 else 0)
            if not hasattr(underlying, "_patchkit_resize_cache"):
                setattr(underlying, "_patchkit_resize_cache", {})
            return getattr(underlying, "_patchkit_resize_cache")
        return self.cache_local

    def _apply_resize(self, img: Any) -> Any:
        return ImageResizer.resize(img, self.size_spec, mode=self.mode, ratio_mode=self.ratio_mode, output_format=self.output_format)

    def __getitem__(self, idx: int) -> Any:
        underlying, base_idx = self._resolve_underlying_dataset_and_index(self.base, idx)
        key = (self._size_sig, self.mode, self.ratio_mode, int(base_idx))
        cache_store = self._get_cache_store() if self.cache else None

        if self.cache and key in cache_store:
            resized_img = cache_store[key]
            base_item = self._fetch_base_item_for_return(idx)
            return self._rebuild_return_from_resized(resized_img, base_item)

        base_item = self._fetch_base_item_for_return(idx)
        if isinstance(base_item, (tuple, list)) and len(base_item) >= 1:
            image = base_item[0]
            rest = tuple(base_item[1:])
        else:
            image = base_item
            rest = tuple()

        resized_img = self._apply_resize(image)

        if self.cache:
            cache_store[key] = resized_img

        if rest:
            return (resized_img, *rest)
        return resized_img

    def _fetch_base_item_for_return(self, wrapper_idx: int) -> Any:
        return self.base[wrapper_idx]

    @staticmethod
    def _rebuild_return_from_resized(resized_image: Any, base_item: Any) -> Any:
        if isinstance(base_item, (tuple, list)) and len(base_item) >= 1:
            rest = tuple(base_item[1:])
            if rest:
                return (resized_image, *rest)
            return (resized_image,)
        return resized_image

    def get_cached_indices(self) -> Sequence[int]:
        return [k[3] for k in self.cache_local.keys()]

    def clear_cache(self) -> None:
        self.cache_local.clear()
        if self.share_cache_with_base:
            underlying, _ = self._resolve_underlying_dataset_and_index(self.base, 0 if len(self) > 0 else 0)
            if hasattr(underlying, "_patchkit_resize_cache"):
                getattr(underlying, "_patchkit_resize_cache").clear()