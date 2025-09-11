import os
import json
import random
import secrets
from datetime import datetime
from typing import List, Optional, Tuple, Dict, Any

import torch
from torchvision import utils as vutils


def make_run_id() -> str:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    token = secrets.token_hex(4)
    return f"{ts}_{token}"


def sample_images(dataset, num: int, seed: Optional[int] = None) -> Tuple[torch.Tensor, List[int], List[int], int]:
    total = len(dataset)
    n = max(1, min(num, total))
    used_seed = seed if seed is not None else secrets.randbits(32)
    rng = random.Random(used_seed)
    indices = rng.sample(range(total), n)
    imgs, labels = [], []
    for i in indices:
        img, label = dataset[i]
        imgs.append(img)
        labels.append(int(label))
    batch = torch.stack(imgs, dim=0)
    return batch, indices, labels, used_seed


def _ensure_run_dir(base_output_dir: str, run_id: str, split: Optional[str] = None) -> str:
    if split:
        run_dir = os.path.join(base_output_dir, split, run_id)
    else:
        run_dir = os.path.join(base_output_dir, run_id)
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def save_grid_image(
    batch: torch.Tensor,
    base_output_dir: str,
    run_id: str,
    cols: int = 3,
    split: Optional[str] = None,
) -> str:
    """
    Salva uma grade a partir de um batch tensor (N,C,H,W) ou (N,H,W).
    Normaliza número de canais antes de salvar para evitar PIL errors (p.ex. C==5).
    """
    run_dir = _ensure_run_dir(base_output_dir, run_id, split)
    fpath = os.path.join(run_dir, f"{run_id}.png")

    # Gera grid como tensor (C,H,W)
    grid = vutils.make_grid(batch, nrow=max(1, cols), padding=2)

    # Normaliza canais: torchvision.save_image / PIL espera 1,3 ou 4 canais.
    # Se 1 canal -> repetir para 3 (RGB). Se >3 -> cortar para 3.
    if grid.ndim == 3:
        c, h, w = grid.shape
        if c == 1:
            grid = grid.repeat(3, 1, 1)
        elif c > 3:
            grid = grid[:3, :, :]
    # Garantir que esteja em float e no intervalo 0..1 (vutils.save_image espera isso)
    if grid.dtype != torch.float32:
        grid = grid.float()
    grid = grid.clamp(0.0, 1.0)

    vutils.save_image(grid, fpath)
    return fpath


def save_run_metadata(
    base_output_dir: str,
    run_id: str,
    indices: List[int],
    labels: List[int],
    seed: int,
    split: Optional[str] = None,
    dataset_name: str = "MNIST",
) -> str:
    run_dir = _ensure_run_dir(base_output_dir, run_id, split)
    fpath = os.path.join(run_dir, f"{run_id}.json")

    items = [{"index": int(idx), "label": int(lbl), "class_name": str(lbl)} for idx, lbl in zip(indices, labels)]

    payload = {
        "run_id": run_id,
        "dataset": dataset_name,
        "split": split,
        "seed": int(seed),
        "count": len(indices),
        "indices": [int(i) for i in indices],
        "labels": [int(l) for l in labels],
        "class_names": [str(l) for l in labels],
        "items": items,
    }

    with open(fpath, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    return fpath


def quantization_presets() -> Dict[str, List[Tuple[str, dict]]]:
    """
    Presets determinísticos de quantização para demonstração.
    Retorna um dicionário: nome -> lista de operações (op_name, kwargs).
    Nota: MNIST já é grayscale, então incluímos 'to_grayscale' por consistência.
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
    Heurística simples:
     - 'to_binary' presente -> True
     - 'bit_depth_reduction' com bits <= 1 -> True
     - 'reduce_colors_by_levels' com n_levels_per_channel == 2 -> True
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