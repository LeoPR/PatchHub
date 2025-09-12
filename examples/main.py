import argparse
import os
import sys
import importlib.util
import json

# Import garantido por examples/__init__.py

import torch
from patchhub import LabelSubset
from patchhub.quantization import QuantizedDataset
from patchhub.resize import ResizedDataset
from patchhub.cache import Cache

from examples.utils import (
    sample_images,
    save_grid_image,
    make_run_id,
    quantization_presets,
    is_binary_preset,
)

# Carrega configurações gerais
CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")
with open(CONFIG_PATH, "r", encoding="utf-8") as f:
    config = json.load(f)

def parse_args():
    parser = argparse.ArgumentParser(description="Exemplo: subset -> quantization -> resize (salva PNGs e JSON).")
    parser.add_argument("--root", type=str, default=config.get("data_root", ".data"), help="Pasta raiz para o MNIST (será baixado se necessário).")
    parser.add_argument("--output-dir", type=str, default=config.get("output_dir", "output/mnist"), help="Pasta de saída base.")
    parser.add_argument("--num", type=int, default=config.get("default_num", 12), help="Quantidade total de imagens na grade.")
    parser.add_argument("--cols", type=int, default=config.get("default_cols", 3), help="Quantidade de imagens por linha (colunas).")
    parser.add_argument("--seed", type=int, default=config.get("default_seed", None), help="Seed para reprodutibilidade (opcional).")
    parser.add_argument("--train", action="store_true", default=config.get("default_train", True), help="Usar split de treino (padrão).")
    parser.add_argument("--test", action="store_true", default=config.get("default_test", False), help="Usar split de teste.")
    return parser.parse_args()


def _mkdir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def main():
    args = parse_args()

    use_train = True if (args.train or not args.test) else False
    split_name = "train" if use_train else "test"

    # Carrega MNIST
    from torchvision import datasets, transforms
    transform = transforms.ToTensor()
    mnist = datasets.MNIST(root=args.root, train=use_train, download=True, transform=transform)

    # Subset: ex.: classes [1,8], 3 por classe (ajuste como quiser)
    subset = LabelSubset(mnist, classes=[1, 8], per_class=3, seed=args.seed)

    # Run dir base
    run_id = make_run_id()
    base_run_dir = os.path.join(args.output_dir, run_id)
    _mkdir(base_run_dir)

    # Caches globais na pasta configurada
    cache_root = config.get("cache_dir", ".cache")
    _mkdir(cache_root)
    quant_cache_index = os.path.join(cache_root, config.get("quantization_cache_name", "quantization"))
    resize_cache_index = os.path.join(cache_root, config.get("resize_cache_name", "resize"))

    quant_cache = Cache(backend="shelve", path=quant_cache_index, read_mmap=False)
    resize_cache = Cache(backend="shelve", path=resize_cache_index, read_mmap=False)

    try:
        print(f"[INFO] Quantized cache items antes: {len(list(quant_cache.keys()))}")
        print(f"[INFO] Resize cache items antes: {len(list(resize_cache.keys()))}")

        # Diretório "subset"
        subset_dir = os.path.join(base_run_dir, "subset")
        _mkdir(subset_dir)

        # 1) Amostra original (PNG + JSON)
        orig_batch, orig_indices, orig_labels, used_seed = sample_images(subset, num=args.num, seed=args.seed)
        save_grid_image(orig_batch, os.path.join(subset_dir, "original.png"), cols=args.cols)

        subset_meta = {
            "run_id": run_id,
            "dataset": "MNIST",
            "split": split_name,
            "seed": used_seed,
            "count": len(orig_indices),
            "indices": [int(i) for i in orig_indices],
            "labels": [int(l) for l in orig_labels],
            "classes_selected": subset.get_selected_classes(),
            "classes_param": subset.classes_param,
            "per_class": subset.per_class,
        }
        with open(os.path.join(subset_dir, "subset_meta.json"), "w", encoding="utf-8") as f:
            json.dump(subset_meta, f, ensure_ascii=False, indent=2)

        # 2) Quantization (um PNG por preset)
        presets = quantization_presets()
        quant_root = os.path.join(subset_dir, "quantization")
        _mkdir(quant_root)

        for preset_name, ops in presets.items():
            preset_dir = os.path.join(quant_root, preset_name)
            _mkdir(preset_dir)

            # Dataset quantizado e amostra
            qdataset = QuantizedDataset(
                subset,
                ops=ops,
                cache=True,
                output_format="torch"
            )
            qbatch, qindices, qlabels, _ = sample_images(qdataset, num=args.num, seed=args.seed)
            save_grid_image(qbatch, os.path.join(preset_dir, "grid.png"), cols=args.cols)

            # 3) Resize dentro de cada quantização (um PNG por variante)
            resize_root = os.path.join(preset_dir, "resize")
            _mkdir(resize_root)

            # 14x14 NEAREST
            rd14 = ResizedDataset(
                qdataset,
                size_spec="p:14x14",
                mode="NEAREST",
                cache=True,
                output_format="torch",
                cache_obj=resize_cache,
            )
            r14_batch, _, _, _ = sample_images(rd14, num=args.num, seed=args.seed)

            # 7x7 LANCZOS
            rd7 = ResizedDataset(
                qdataset,
                size_spec="p:7x7",
                mode="LANCZOS",
                cache=True,
                output_format="torch",
                cache_obj=resize_cache,
            )
            r7_batch, _, _, _ = sample_images(rd7, num=args.num, seed=args.seed)

            # Re-binariza se preset binário (mantém artefatos do interpolador e normaliza para 0/1)
            if is_binary_preset(ops):
                r14_batch = (r14_batch >= 0.5).float()
                r7_batch = (r7_batch >= 0.5).float()

            r14_dir = os.path.join(resize_root, "14x14_NEAREST")
            r7_dir = os.path.join(resize_root, "7x7_LANCZOS")
            _mkdir(r14_dir)
            _mkdir(r7_dir)

            save_grid_image(r14_batch, os.path.join(r14_dir, "grid.png"), cols=args.cols)
            save_grid_image(r7_batch, os.path.join(r7_dir, "grid.png"), cols=args.cols)

        print(f"[INFO] Quantized cache items depois: {len(list(quant_cache.keys()))}")
        print(f"[INFO] Resize cache items depois: {len(list(resize_cache.keys()))}")

        print(f"Saídas salvas em: {base_run_dir}")
    finally:
        # Fecha os caches
        try:
            quant_cache.close()
        except Exception:
            pass
        try:
            resize_cache.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()