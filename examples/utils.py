import os
import json
import random
import secrets
from datetime import datetime
from typing import List, Optional, Tuple, Dict, Any

import numpy as np
import torch
from torchvision import utils as vutils
from torchvision.transforms import functional as TF
from PIL import Image


def make_run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    token = secrets.token_hex(4)
    return f"{ts}_{token}"


def _ensure_run_dir(base_output_dir: str, run_id: str, split: Optional[str] = None) -> str:
    if split:
        run_dir = os.path.join(base_output_dir, split, run_id)
    else:
        run_dir = os.path.join(base_output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def ensure_tensor_chw(img: Any) -> torch.Tensor:
    """
    Normaliza a entrada para um torch.Tensor float32 em CHW (C,H,W) com valores em [0,1].
    Aceita torch.Tensor, PIL.Image, numpy.ndarray.
    - Grayscale -> C=1
    - RGB -> C=3
    - Se houver alpha, alpha é descartado (para visualização / pipeline)
    """
    if isinstance(img, torch.Tensor):
        t = img
        if t.dtype != torch.float32:
            t = t.float()
        # If tensor looks like HxW (2D)
        if t.ndim == 2:
            t = t.unsqueeze(0)
        elif t.ndim == 3:
            # If CHW already
            if t.shape[0] in (1, 3, 4):
                pass
            else:
                # assume HWC -> convert to CHW
                t = t.permute(2, 0, 1)
        else:
            raise ValueError(f"Tensor com ndim inesperado: {t.ndim}")
        # If has alpha channel (C==4) drop alpha for visualization
        if t.shape[0] == 4:
            t = t[:3, :, :]
        return t.clamp(0.0, 1.0)

    # PIL.Image or numpy
    if isinstance(img, Image.Image):
        # to_tensor returns float in [0,1] CHW
        t = TF.to_tensor(img)
        if t.shape[0] == 4:
            t = t[:3, :, :]
        return t
    if isinstance(img, np.ndarray):
        # numpy -> to tensor via TF.to_tensor expects HWC or HW
        try:
            pil = Image.fromarray(img.astype(np.uint8))
            t = TF.to_tensor(pil)
            if t.shape[0] == 4:
                t = t[:3, :, :]
            return t
        except Exception:
            # fallback: coerce then TF
            arr = np.asarray(img)
            pil = Image.fromarray(arr.astype(np.uint8))
            t = TF.to_tensor(pil)
            if t.shape[0] == 4:
                t = t[:3, :, :]
            return t

    # last resort: try to coerce to numpy then to tensor
    arr = np.asarray(img)
    pil = Image.fromarray(arr.astype(np.uint8))
    t = TF.to_tensor(pil)
    if t.shape[0] == 4:
        t = t[:3, :, :]
    return t


def sample_images(dataset, num: int, seed: Optional[int] = None) -> Tuple[torch.Tensor, List[int], List[int], int]:
    """
    Amostra `num` itens do dataset (wrapper-style), normaliza para tensor (N,C,H,W) float32 [0,1]
    e retorna (batch, indices, labels, used_seed).
    """
    total = len(dataset)
    n = max(1, min(num, total))
    used_seed = seed if seed is not None else secrets.randbits(32)
    rng = random.Random(used_seed)
    indices = rng.sample(range(total), n)
    imgs, labels = [], []
    for i in indices:
        item = dataset[i]
        # assume dataset returns (image, label, ...)
        if isinstance(item, (tuple, list)) and len(item) >= 1:
            img = item[0]
            lbl = item[1] if len(item) > 1 else None
        else:
            img = item
            lbl = None
        t = ensure_tensor_chw(img)
        imgs.append(t)
        labels.append(int(lbl) if lbl is not None else -1)
    batch = torch.stack(imgs, dim=0)  # N,C,H,W
    batch = batch.clamp(0.0, 1.0)
    return batch, indices, labels, used_seed


def _ensure_vis_tensor(batch: torch.Tensor) -> torch.Tensor:
    """
    Prepara batch (N,C,H,W) para visualização com torchvision:
    - Se C==1 -> duplica para 3
    - Se C>3 -> corta para 3
    - Garante dtype float32 e interval 0..1
    """
    if batch.ndim != 4:
        raise ValueError("batch deve ter shape (N,C,H,W)")
    n, c, h, w = batch.shape
    if c == 1:
        batch_vis = batch.repeat(1, 3, 1, 1)
    elif c >= 3:
        batch_vis = batch[:, :3, :, :]
    else:
        # unexpected c==2 etc -> convert by padding or repeating
        if c < 3:
            pad = 3 - c
            extras = batch[:, :1, :, :].repeat(1, pad, 1, 1)
            batch_vis = torch.cat([batch, extras], dim=1)
        else:
            batch_vis = batch[:, :3, :, :]
    return batch_vis.float().clamp(0.0, 1.0)


def save_grid_image(
    batch: torch.Tensor,
    fpath: str,
    cols: int = 3,
) -> str:
    """
    Salva grid (batch N,C,H,W) em fpath (arquivo png). Retorna fpath.
    Agora faz upscale 8x (NEAREST) no grid final para visualização mais nítida, sem distorcer.
    """
    os.makedirs(os.path.dirname(fpath), exist_ok=True)
    batch_vis = _ensure_vis_tensor(batch)

    # Cria o grid como tensor (C,H,W)
    grid_tensor = vutils.make_grid(batch_vis, nrow=max(1, cols), padding=2)

    # Converte para PIL e aplica upscale 8x mantendo proporção (mesmo fator em W e H)
    pil = TF.to_pil_image(grid_tensor)
    factor = 8  # upscale padrão solicitado
    new_size = (pil.width * factor, pil.height * factor)
    pil_up = pil.resize(new_size, resample=Image.NEAREST)

    # Salva no caminho informado
    pil_up.save(fpath)
    return fpath


def save_individual_images(batch: torch.Tensor, indices: List[int], out_dir: str, prefix: str = "idx"):
    """
    Salva imagens individuais (uma por tensor em batch) em out_dir.
    Cada imagem é convertida pra PIL RGB e salva como PNG.
    filenames: {prefix}_{index:04d}.png
    """
    os.makedirs(out_dir, exist_ok=True)
    for i, idx in enumerate(indices):
        t = batch[i:i+1]  # 1,C,H,W
        t_vis = _ensure_vis_tensor(t)[0]  # C,H,W
        pil = TF.to_pil_image(t_vis)
        if pil.mode != "RGB":
            pil = pil.convert("RGB")
        fname = os.path.join(out_dir, f"{prefix}_{idx:04d}.png")
        pil.save(fname)


def save_pipeline_per_item(original_batch: torch.Tensor, quant_batch: torch.Tensor, r14_batch: torch.Tensor, r7_batch: torch.Tensor, indices: List[int], out_dir: str):
    """
    Para cada índice salva um PNG concatenando horizontalmente:
      original | quantized | resized_14x14 | resized_7x7
    As imagens são convertidas para RGB para visualização.
    """
    os.makedirs(out_dir, exist_ok=True)
    n = original_batch.shape[0]
    pipelines = []
    for i in range(n):
        orig = original_batch[i]
        quant = quant_batch[i]
        r14 = r14_batch[i]
        r7 = r7_batch[i]

        # Ensure visual tensors
        orig_p = TF.to_pil_image(_ensure_vis_tensor(orig.unsqueeze(0))[0])
        quant_p = TF.to_pil_image(_ensure_vis_tensor(quant.unsqueeze(0))[0])
        r14_p = TF.to_pil_image(_ensure_vis_tensor(r14.unsqueeze(0))[0])
        r7_p = TF.to_pil_image(_ensure_vis_tensor(r7.unsqueeze(0))[0])

        # Convert to RGB to avoid mode issues
        orig_p = orig_p.convert("RGB")
        quant_p = quant_p.convert("RGB")
        r14_p = r14_p.convert("RGB")
        r7_p = r7_p.convert("RGB")

        # Canvas: height = max heights, width = sum widths
        heights = [img.height for img in (orig_p, quant_p, r14_p, r7_p)]
        widths = [img.width for img in (orig_p, quant_p, r14_p, r7_p)]
        H = max(heights)
        # Option: keep original sizes; we'll align at top-left and leave background black
        W = sum(widths)
        canvas = Image.new("RGB", (W, H), color=(0, 0, 0))
        x = 0
        for img in (orig_p, quant_p, r14_p, r7_p):
            canvas.paste(img, (x, 0))
            x += img.width

        out_path = os.path.join(out_dir, f"pipeline_{indices[i]:04d}.png")
        canvas.save(out_path)
        pipelines.append(out_path)

    # Also create a grid of pipelines (small thumbnails)
    # Load each pipeline image, convert to tensor and stack
    thumbs = []
    for p in pipelines:
        img = Image.open(p).convert("RGB")
        t = TF.to_tensor(img)
        thumbs.append(t)
    if thumbs:
        stacked = torch.stack(thumbs, dim=0)  # N,3,H,W
        grid_path = os.path.join(out_dir, "pipeline_grid.png")
        save_grid_image(stacked, grid_path, cols=3)


def quantization_presets() -> Dict[str, List[Tuple[str, dict]]]:
    """
    Presets determinísticos de quantização para demonstração.
    Retorna um dicionário: nome -> lista de operações (op_name, kwargs).
    """
    return {
        "bits1": [
            ("to_grayscale", {}),
            ("bit_depth_reduction", {"bits": 1}),
        ],
        "bits2": [
            ("to_grayscale", {}),
            ("bit_depth_reduction", {"bits": 2}),
        ],
        "binary": [
            ("to_grayscale", {}),
            ("to_binary", {"threshold": 0.5}),
        ],
        "levels4": [
            ("to_grayscale", {}),
            ("reduce_colors_by_levels", {"n_levels_per_channel": 4}),
        ],
    }


def is_binary_preset(ops: List[Tuple[str, Dict[str, Any]]]) -> bool:
    """
    Detecta se um preset de quantização produz imagens binárias (0/1).
    Heurística simples.
    """
    for name, kwargs in ops:
        n = name.lower()
        if n == "to_binary":
            return True
        if n == "bit_depth_reduction":
            bits = int(kwargs.get("bits", 8))
            if bits <= 1:
                return True
        if n == "reduce_colors_by_levels":
            lv = kwargs.get("n_levels_per_channel", None)
            if lv is None:
                continue
            if isinstance(lv, int):
                if lv == 2:
                    return True
            else:
                try:
                    vals = list(lv)
                    if all(int(x) == 2 for x in vals):
                        return True
                except Exception:
                    pass
    return False