"""
Quantization utilities and a QuantizedDataset wrapper.

- ImageQuantizer: funções determinísticas e leves para quantizar imagens.
- QuantizedDataset: wrapper dataset que aplica uma sequência de ops ao item retornado pelo dataset base.
  - Lazy evaluation: a quantização ocorre quando __getitem__ é chamado.
  - Cache opcional por-wrapper (cache=True) e cache compartilhado opcional no dataset base
    (share_cache_with_base=True) usando uma chave derivada do índice do dataset base e
    da assinatura das operações.

Suporta entradas/saídas em PIL.Image, numpy.ndarray e (opcionalmente) torch.Tensor se torch estiver instalado.
Por padrão a saída respeita o mesmo tipo do item de entrada (output_format='same').

Implementação intencionalmente simples e determinística (sem dithering, sem k-means).
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import hashlib

import numpy as np

try:
    from PIL import Image
except Exception:  # pragma: no cover - pillow may not be installed in some envs
    Image = None  # type: ignore

try:
    import torch
except Exception:
    torch = None  # type: ignore


def _as_numpy_float01(img: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Converte PIL.Image / numpy array / torch tensor para numpy float32 com valores em [0,1].
    Retorna (arr, meta) onde meta contém informações para reconstruir o tipo original:
      - "type": "pil"/"numpy"/"torch"
      - "mode": PIL mode (se pil)
      - "dtype": original dtype (np.dtype or torch.dtype)
      - "orig_shape": shape original
    """
    meta: Dict[str, Any] = {}
    # PIL.Image
    if Image is not None and isinstance(img, Image.Image):
        meta["type"] = "pil"
        meta["mode"] = img.mode
        arr = np.asarray(img)  # uint8 typically HWC or HW
        orig_shape = arr.shape
        meta["orig_shape"] = orig_shape
        meta["dtype"] = arr.dtype
        if arr.dtype == np.uint8:
            arr = arr.astype(np.float32) / 255.0
        else:
            arr = arr.astype(np.float32)
            # if values already 0..1 we cannot be sure, but assume 0..1 if max <=1
            if arr.max() > 1.0:
                arr = arr / 255.0
        return arr, meta

    # numpy array
    if isinstance(img, np.ndarray):
        meta["type"] = "numpy"
        meta["dtype"] = img.dtype
        meta["orig_shape"] = img.shape
        arr = img
        if np.issubdtype(arr.dtype, np.integer):
            if arr.dtype == np.uint8:
                out = arr.astype(np.float32) / 255.0
            else:
                # generic integer -> scale by max of dtype
                maxval = np.iinfo(arr.dtype).max
                out = arr.astype(np.float32) / float(maxval)
        else:
            out = arr.astype(np.float32)
            if out.max() > 1.0:
                out = out / 255.0
        return out, meta

    # torch tensor
    if torch is not None and isinstance(img, torch.Tensor):
        meta["type"] = "torch"
        meta["dtype"] = img.dtype
        meta["orig_shape"] = tuple(img.shape)
        np_arr = img.detach().cpu().numpy()
        # torch tensors often are CHW; convert to HWC
        if np_arr.ndim == 3 and np_arr.shape[0] <= 4:
            np_arr = np.transpose(np_arr, (1, 2, 0))
        if np_arr.dtype == np.uint8:
            np_arr = np_arr.astype(np.float32) / 255.0
        else:
            np_arr = np_arr.astype(np.float32)
            if np_arr.max() > 1.0:
                np_arr = np_arr / 255.0
        return np_arr, meta

    # Unknown type: attempt to coerce to numpy
    try:
        arr = np.asarray(img)
        meta["type"] = "numpy"
        meta["dtype"] = arr.dtype
        meta["orig_shape"] = arr.shape
        return _as_numpy_float01(arr)
    except Exception as e:
        raise TypeError(f"Tipo de imagem não suportado para quantização: {type(img)}") from e


def _from_numpy_to_output(arr: np.ndarray, meta: Dict[str, Any], output_format: str = "same") -> Any:
    """
    Converte numpy float32 [0,1] de volta para o formato pedido:
      - output_format: 'same' | 'pil' | 'numpy' | 'torch'
    Usa informações em meta para reconstruir (quando possível).
    """
    out_fmt = output_format
    if out_fmt == "same":
        out_fmt = meta.get("type", "numpy")

    # Clamping
    arr_clamped = np.clip(arr, 0.0, 1.0)

    if out_fmt == "pil":
        if Image is None:
            raise RuntimeError("Pillow não está disponível para retornar PIL.Image")
        # Decide mode: if arr 2D -> L, if arr 3D with 3 channels -> RGB, with 4 -> RGBA
        if arr_clamped.ndim == 2:
            arr_u8 = (arr_clamped * 255.0).round().astype(np.uint8)
            return Image.fromarray(arr_u8, mode="L")
        elif arr_clamped.ndim == 3 and arr_clamped.shape[2] == 1:
            arr_u8 = (arr_clamped[:, :, 0] * 255.0).round().astype(np.uint8)
            return Image.fromarray(arr_u8, mode="L")
        else:
            arr_u8 = (arr_clamped * 255.0).round().astype(np.uint8)
            # choose mode based on channels
            ch = arr_u8.shape[2] if arr_u8.ndim == 3 else 1
            if ch == 3:
                return Image.fromarray(arr_u8, mode="RGB")
            if ch == 4:
                return Image.fromarray(arr_u8, mode="RGBA")
            # fallback
            return Image.fromarray(arr_u8)
    elif out_fmt == "numpy":
        # Return as float32 in 0..1, keep shape
        return arr_clamped.astype(np.float32)
    elif out_fmt == "torch":
        if torch is None:
            raise RuntimeError("torch não está disponível para retornar torch.Tensor")
        # convert to CHW if possible
        t = torch.from_numpy(arr_clamped.astype(np.float32))
        if t.ndim == 3:
            t = t.permute(2, 0, 1).contiguous()
        return t
    elif out_fmt == "numpy_uint8":
        return (arr_clamped * 255.0).round().astype(np.uint8)
    else:
        # same as numpy
        return arr_clamped.astype(np.float32)


class ImageQuantizer:
    """
    Conjunto de operações determinísticas para quantização de imagens.

    Todas as operações recebem/retornam numa forma intermediária (numpy float32 0..1).
    Métodos públicos aceitam PIL.Image / numpy.ndarray / torch.Tensor e retornam no mesmo tipo
    por padrão (output_format='same').
    """

    @staticmethod
    def to_grayscale(img: Any, output_format: str = "same") -> Any:
        arr, meta = _as_numpy_float01(img)
        alpha = None
        # handle cases
        if arr.ndim == 3 and arr.shape[2] == 4:
            rgb = arr[:, :, :3]
            alpha = arr[:, :, 3]
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[:, :, :3]
        elif arr.ndim == 2:
            # already grayscale HxW
            out = arr
            return _from_numpy_to_output(out, meta, output_format)
        else:
            # unexpected shape, return as-is
            return _from_numpy_to_output(arr, meta, output_format)

        # luminance
        r = rgb[:, :, 0]
        g = rgb[:, :, 1]
        b = rgb[:, :, 2]
        lum = 0.2989 * r + 0.5870 * g + 0.1140 * b
        if alpha is not None:
            out = np.stack([lum, alpha], axis=2)
        else:
            out = lum
        return _from_numpy_to_output(out, meta, output_format)

    @staticmethod
    def rgb_to_bgr(img: Any, output_format: str = "same") -> Any:
        arr, meta = _as_numpy_float01(img)
        if arr.ndim == 3 and arr.shape[2] >= 3:
            arr2 = arr.copy()
            arr2[:, :, :3] = arr[:, :, :3][:, :, ::-1]
        else:
            arr2 = arr
        return _from_numpy_to_output(arr2, meta, output_format)

    @staticmethod
    def reduce_colors_by_levels(img: Any, n_levels_per_channel: Union[int, Sequence[int]] = 4, output_format: str = "same") -> Any:
        """
        Reduce cada canal a n níveis uniformes.
        n_levels_per_channel can be int or sequence of ints with length == channels.
        """
        arr, meta = _as_numpy_float01(img)
        # only operate on color channels, preserve alpha
        alpha = None

        if arr.ndim == 3 and arr.shape[2] == 4:
            alpha = arr[:, :, 3].copy()
            rgb = arr[:, :, :3]
        elif arr.ndim == 3 and arr.shape[2] >= 3:
            rgb = arr[:, :, :3]
        elif arr.ndim == 2:
            # single channel: operate on arr directly
            levels = int(n_levels_per_channel) if isinstance(n_levels_per_channel, int) else int(n_levels_per_channel[0])
            if levels <= 1:
                out = np.zeros_like(arr)
            else:
                out = np.floor(arr * levels) / float(max(1, levels - 1))
            return _from_numpy_to_output(out, meta, output_format)
        else:
            return _from_numpy_to_output(arr, meta, output_format)

        if isinstance(n_levels_per_channel, int):
            levels = [n_levels_per_channel] * 3
        else:
            levels = list(n_levels_per_channel)
            if len(levels) < 3:
                levels = (levels * 3)[:3]

        out_rgb = np.zeros_like(rgb)
        for c in range(3):
            lv = max(1, int(levels[c]))
            if lv == 1:
                out_rgb[:, :, c] = 0.0
            else:
                # map to discrete levels then rescale to 0..1
                out_rgb[:, :, c] = np.floor(rgb[:, :, c] * lv) / float(max(1, lv - 1))
        if alpha is not None:
            out = np.dstack([out_rgb, alpha])
        else:
            out = out_rgb
        return _from_numpy_to_output(out, meta, output_format)

    @staticmethod
    def bit_depth_reduction(img: Any, bits: int = 4, output_format: str = "same") -> Any:
        """
        Reduce bit depth per channel to `bits` (1..8). Deterministic.
        """
        if bits < 1:
            raise ValueError("bits must be >= 1")
        arr, meta = _as_numpy_float01(img)
        # Convert to 0..255 integers
        arr_u8 = np.clip((arr * 255.0).round(), 0, 255).astype(np.uint8)
        levels = 2 ** bits
        # quantize: map 0..255 into levels buckets, then back to 0..255 representative
        bucket = np.floor(arr_u8.astype(np.int32) * levels / 256).astype(np.int32)
        # representative value: center-ish or scaled
        if levels > 1:
            rep = np.round(bucket * (255.0 / (levels - 1))).astype(np.uint8)
        else:
            rep = np.zeros_like(arr_u8)
        out = rep.astype(np.float32) / 255.0
        return _from_numpy_to_output(out, meta, output_format)

    @staticmethod
    def to_binary(img: Any, threshold: float = 0.5, channel: str = "lum", output_format: str = "same") -> Any:
        """
        Binarize image by threshold. channel can be 'lum'|'r'|'g'|'b'|'any'.
        Threshold interpreted in 0..1 domain.
        """
        arr, meta = _as_numpy_float01(img)
        if channel == "lum":
            # compute luminance
            if arr.ndim == 3 and arr.shape[2] >= 3:
                r = arr[:, :, 0]
                g = arr[:, :, 1]
                b = arr[:, :, 2]
                sig = 0.2989 * r + 0.5870 * g + 0.1140 * b
            elif arr.ndim == 2:
                sig = arr
            else:
                sig = arr
        elif channel in ("r", "g", "b"):
            idx = {"r": 0, "g": 1, "b": 2}[channel]
            if arr.ndim == 3 and arr.shape[2] >= idx + 1:
                sig = arr[:, :, idx]
            else:
                sig = arr
        else:
            # any: use mean across channels
            sig = arr.mean(axis=2) if arr.ndim == 3 else arr

        binary = (sig >= float(threshold)).astype(np.float32)
        # keep shape: if original had 3 channels, expand binary to 3 channels
        if arr.ndim == 3 and arr.shape[2] >= 3:
            out = np.stack([binary, binary, binary], axis=2)
            # preserve alpha if present
            if arr.shape[2] == 4:
                out = np.dstack([out, arr[:, :, 3]])
        else:
            out = binary
        return _from_numpy_to_output(out, meta, output_format)

    @staticmethod
    def rescale_range(img: Any, dst_min: float = 0.0, dst_max: float = 1.0, output_format: str = "same") -> Any:
        arr, meta = _as_numpy_float01(img)
        lo = float(np.nanmin(arr))
        hi = float(np.nanmax(arr))
        if hi - lo <= 1e-12:
            out = np.clip(arr, 0.0, 1.0)
        else:
            out = (arr - lo) / (hi - lo)
            # map to dst_min..dst_max normalized to 0..1 range then scale if dst differs
            if not (dst_min == 0.0 and dst_max == 1.0):
                out = out * (dst_max - dst_min) + dst_min
                # if dst_min/dst_max beyond 0..1, we still keep floats (caller decides cast)
        # If dst requested outside 0..1, we still return float normalized; conversion happens in _from_numpy_to_output
        return _from_numpy_to_output(out, meta, output_format)

    @staticmethod
    def clamp_and_cast(img: Any, dtype: str = "uint8", output_format: str = "same") -> Any:
        """
        Clamp and cast to dtype (only 'uint8' supported for now).
        If dtype == 'uint8' returns image in 0..255 as uint8 when output_format='numpy_uint8',
        or converts to PIL if requested.
        """
        arr, meta = _as_numpy_float01(img)
        if dtype == "uint8":
            if output_format == "numpy_uint8":
                return (np.clip(arr, 0.0, 1.0) * 255.0).round().astype(np.uint8)
            # else produce via normal path
        return _from_numpy_to_output(arr, meta, output_format)


class QuantizedDataset:
    """
    Dataset wrapper que aplica operações de quantização ao item retornado pelo dataset base.

    Args:
      base_dataset: dataset que implementa __len__ e __getitem__ retornando (image, label, ...)
      ops: sequence of tuples (op_name, kwargs) OR a callable list. Supported op_names:
           - 'to_grayscale'
           - 'rgb_to_bgr'
           - 'reduce_colors_by_levels'
           - 'bit_depth_reduction'
           - 'to_binary'
           - 'rescale_range'
           - 'clamp_and_cast'
           Example: ops=[('to_grayscale', {}), ('bit_depth_reduction', {'bits':1})]
      cache: se True, armazena resultados no cache local do wrapper (por índice do dataset base).
      share_cache_with_base: se True, armazena/usa cache no dataset base em atributo
           base._patchhub_quant_cache para reuso entre wrappers (opcional; é opt-in).
      output_format: 'same'|'pil'|'numpy'|'torch'|'numpy_uint8' (passado para ImageQuantizer methods)
      seed: reservado para futuras operações estocásticas (não usado na versão atual).
    """

    def __init__(
        self,
        base_dataset: Any,
        ops: Optional[Sequence[Tuple[str, Dict[str, Any]]]] = None,
        cache: bool = True,
        share_cache_with_base: bool = False,
        output_format: str = "same",
        seed: Optional[int] = None,
    ) -> None:
        self.base = base_dataset
        self.ops = list(ops) if ops is not None else []
        self.cache_local: Dict[Tuple[str, int], Any] = {}
        self.cache = bool(cache)
        self.share_cache_with_base = bool(share_cache_with_base)
        self.output_format = output_format
        self.seed = seed
        # precompute ops signature
        self._ops_sig = self._compute_ops_signature(self.ops)

    def _compute_ops_signature(self, ops: Sequence[Tuple[str, Dict[str, Any]]]) -> str:
        # deterministic signature of ops: repr -> sha1
        rep = repr([(name, tuple(sorted(kwargs.items()))) for name, kwargs in ops])
        return hashlib.sha1(rep.encode("utf-8")).hexdigest()

    def __len__(self) -> int:
        # Delegate length to base wrapper: if base has attribute indices and base is a wrapper,
        # QuantizedDataset is also wrapper-like, so __len__ is just len(self.base)
        return len(self.base)

    @staticmethod
    def _resolve_underlying_dataset_and_index(dataset: Any, idx: int) -> Tuple[Any, int]:
        """
        Resolve recursively wrappers that expose 'indices' and 'base' into the ultimate underlying dataset
        and the corresponding base index.
        """
        curr = dataset
        curr_idx = int(idx)
        while True:
            if hasattr(curr, "indices") and hasattr(curr, "base"):
                # assume indices is indexable by curr_idx
                curr_idx = curr.indices[curr_idx]
                curr = curr.base
                continue
            break
        return curr, curr_idx

    def _get_cache_store(self) -> Dict[Any, Any]:
        """
        Return the dict to use for shared cache on base dataset (create if needed) or local cache.
        """
        if self.share_cache_with_base:
            # resolve underlying dataset object (not wrapper)
            underlying, _ = self._resolve_underlying_dataset_and_index(self.base, 0 if len(self) > 0 else 0)
            if not hasattr(underlying, "_patchhub_quant_cache"):
                setattr(underlying, "_patchhub_quant_cache", {})
            return getattr(underlying, "_patchhub_quant_cache")
        return self.cache_local

    def _apply_ops_to_image(self, img: Any) -> Any:
        """
        Apply the configured ops in order to the image (img can be PIL/numpy/torch).
        """
        out = img
        for name, kwargs in self.ops:
            if not hasattr(ImageQuantizer, name):
                raise ValueError(f"Op de quantização desconhecida: {name}")
            func = getattr(ImageQuantizer, name)
            # ensure we pass output_format so functions can return requested type
            kw = dict(kwargs)
            # Only override output_format at final step? We'll pass output_format each op so it keeps format consistent.
            kw.setdefault("output_format", self.output_format)
            out = func(out, **kw)
        return out

    def __getitem__(self, idx: int) -> Any:
        """
        Retorna item quantizado correspondente ao índice `idx` no wrapper.
        Mantém a estrutura de retorno do base dataset (assume pelo menos (image, label)).
        """
        # Resolve underlying dataset and index for cache key
        underlying, base_idx = self._resolve_underlying_dataset_and_index(self.base, idx)

        # Cache key is (ops_sig, base_idx)
        cache_key = (self._ops_sig, int(base_idx))

        cache_store = self._get_cache_store() if self.cache else None

        if self.cache and cache_key in cache_store:
            quantized_image = cache_store[cache_key]
            # fetch label/other fields from base (call the wrapper's __getitem__ to preserve transforms/structure)
            base_item = self._fetch_base_item_for_return(idx)
            return self._rebuild_return_from_quantized(quantized_image, base_item)

        # Fetch original item using wrapper (so transforms applied by wrappers are respected)
        base_item = self._fetch_base_item_for_return(idx)
        # Extract image and other parts
        if isinstance(base_item, (tuple, list)) and len(base_item) >= 1:
            image = base_item[0]
            rest = tuple(base_item[1:])
        else:
            image = base_item
            rest = tuple()

        quantized_image = self._apply_ops_to_image(image)

        if self.cache:
            cache_store[cache_key] = quantized_image

        # Repack and return with same structure
        if rest:
            return (quantized_image, *rest)
        return quantized_image

    def _fetch_base_item_for_return(self, wrapper_idx: int) -> Any:
        """
        Fetch the dataset item using the wrapper's __getitem__ chain so that transforms are applied.
        We call self.base[wrapper_idx] (not underlying[base_idx]) because the wrapper layers might
        define transforms or remapping that we want to preserve for label/other metadata.
        """
        return self.base[wrapper_idx]

    @staticmethod
    def _rebuild_return_from_quantized(quantized_image: Any, base_item: Any) -> Any:
        """
        Rebuild the return structure using quantized_image and the rest of base_item.
        """
        if isinstance(base_item, (tuple, list)) and len(base_item) >= 1:
            rest = tuple(base_item[1:])
            if rest:
                return (quantized_image, *rest)
            return (quantized_image,)
        else:
            return quantized_image

    def get_cached_indices(self) -> List[int]:
        """Retorna a lista de base indices que estão no cache local (não considera cache compartilhado)."""
        return [k[1] for k in self.cache_local.keys()]

    def clear_cache(self) -> None:
        """Limpa cache local e, se configurado para share_cache_with_base, limpa o cache no dataset base também."""
        self.cache_local.clear()
        if self.share_cache_with_base:
            underlying, _ = self._resolve_underlying_dataset_and_index(self.base, 0 if len(self) > 0 else 0)
            if hasattr(underlying, "_patchhub_quant_cache"):
                getattr(underlying, "_patchhub_quant_cache").clear()