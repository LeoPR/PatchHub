import argparse
import os
import sys
import importlib.util

# Tentativa limpa de importar patchhub como se estivesse instalado.
# Se não encontrado, adiciona automaticamente uma pasta local ao sys.path:
# 1) se existir variável de ambiente PATCHHUB_SRC, usa ela;
# 2) senão, usa ../src (pasta src do repositório).
# Só insere no sys.path se o diretório existir.
if importlib.util.find_spec("patchhub") is None:
    src_override = os.environ.get("PATCHHUB_SRC")
    if src_override:
        src_path = os.path.abspath(src_override)
    else:
        ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        src_path = os.path.join(ROOT, "src")
    if os.path.isdir(src_path) and src_path not in sys.path:
        sys.path.insert(0, src_path)

import torch
import json
from patchhub import LabelSubset
from patchhub.quantization import QuantizedDataset
from patchhub.resize import ResizedDataset

from examples.utils import (
    sample_images,
    save_grid_image,
    save_individual_images,
    save_pipeline_per_item,
    make_run_id,
    quantization_presets,
    is_binary_preset,
    _ensure_run_dir,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Exemplo: gera uma hierarquia de imagens (subset -> quant -> resize) e salva PNG + JSON.")
    parser.add_argument("--root", type=str, default=".data", help="Pasta raiz para o MNIST (será baixado se necessário).")
    parser.add_argument("--output-dir", type=str, default="output/mnist", help="Pasta de saída base.")
    parser.add_argument("--num", type=int, default=12, help="Quantidade total de imagens na grade.")
    parser.add_argument("--cols", type=int, default=3, help="Quantidade de imagens por linha (colunas).")
    parser.add_argument("--seed", type=int, default=None, help="Seed para reprodutibilidade (opcional).")
    parser.add_argument("--train", action="store_true", help="Usar split de treino (padrão).")
    parser.add_argument("--test", action="store_true", help="Usar split de teste.")
    return parser.parse_args()


def _mkdir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def main():
    args = parse_args()

    use_train = True if (args.train or not args.test) else False
    split_name = "train" if use_train else "test"

    # Import torchvision MNIST lazily (torch é obrigatório para o projeto)
    from torchvision import datasets, transforms

    transform = transforms.ToTensor()  # imagens em [0,1], shape [1,28,28]
    mnist = datasets.MNIST(root=args.root, train=use_train, download=True, transform=transform)

    # Subset: filtrar classes e pegar alguns por classe
    subset = LabelSubset(mnist, classes=[1, 8], per_class=3, seed=args.seed)

    # Preparar run dir
    run_id = make_run_id()
    base_run_dir = os.path.join(args.output_dir, run_id)
    _mkdir(base_run_dir)

    # --- SAMPLE ORIGINAL ---
    orig_batch, orig_indices, orig_labels, used_seed = sample_images(subset, num=args.num, seed=args.seed)
    # Save originals
    orig_dir = os.path.join(base_run_dir, "original")
    _mkdir(orig_dir)
    orig_grid_path = os.path.join(orig_dir, "original_grid.png")
    save_grid_image(orig_batch, orig_grid_path, cols=args.cols)
    save_individual_images(orig_batch, orig_indices, os.path.join(orig_dir, "per_item"), prefix="orig")

    # --- QUANTIZATION PRESETS ---
    presets = quantization_presets()
    for preset_name, ops in presets.items():
        preset_dir = os.path.join(base_run_dir, "quantization", preset_name)
        _mkdir(preset_dir)

        # Quantized dataset (force torch output)
        qdataset = QuantizedDataset(subset, ops=ops, cache=True, output_format="torch")
        qbatch, qindices, qlabels, qs = sample_images(qdataset, num=args.num, seed=args.seed)
        # Save quantized results
        q_grid_path = os.path.join(preset_dir, f"{preset_name}_grid.png")
        save_grid_image(qbatch, q_grid_path, cols=args.cols)
        save_individual_images(qbatch, qindices, os.path.join(preset_dir, "per_item"), prefix="quant")

        # --- RESIZE variants for this preset ---
        resize_dir = os.path.join(base_run_dir, "resize", preset_name)
        _mkdir(resize_dir)

        # 14x14 NEAREST (clean)
        rd14 = ResizedDataset(qdataset, size_spec="p:14x14", mode="NEAREST", cache=True, output_format="torch")
        r14_batch, r14_indices, r14_labels, _ = sample_images(rd14, num=args.num, seed=args.seed)
        # 7x7 LANCZOS (more artifacts)
        rd7 = ResizedDataset(qdataset, size_spec="p:7x7", mode="LANCZOS", cache=True, output_format="torch")
        r7_batch, r7_indices, r7_labels, _ = sample_images(rd7, num=args.num, seed=args.seed)

        # If preset is binary, re-binarize resized outputs after interpolation (keep artifacts visible then threshold)
        if is_binary_preset(ops):
            r14_batch = (r14_batch >= 0.5).float()
            r7_batch = (r7_batch >= 0.5).float()

        # Save resized variants
        r14_dir = os.path.join(resize_dir, "14x14_NEAREST")
        r7_dir = os.path.join(resize_dir, "7x7_LANCZOS")
        _mkdir(r14_dir)
        _mkdir(r7_dir)

        save_grid_image(r14_batch, os.path.join(r14_dir, "grid.png"), cols=args.cols)
        save_individual_images(r14_batch, r14_indices, os.path.join(r14_dir, "per_item"), prefix="r14")

        save_grid_image(r7_batch, os.path.join(r7_dir, "grid.png"), cols=args.cols)
        save_individual_images(r7_batch, r7_indices, os.path.join(r7_dir, "per_item"), prefix="r7")

        # --- PIPELINE: original -> quantized -> r14 -> r7 (per item) ---
        pipeline_dir = os.path.join(base_run_dir, "pipeline", preset_name)
        _mkdir(pipeline_dir)
        # Note: sample_images used same seed, so orig_indices and qindices maps align for sample; use orig selection as base
        # build per-item pipeline using orig_batch, qbatch, r14_batch, r7_batch
        save_pipeline_per_item(orig_batch, qbatch, r14_batch, r7_batch, orig_indices, os.path.join(pipeline_dir, "per_item"))

        # Save metadata JSON for this preset (indices, labels, seed)
        meta = {
            "preset": preset_name,
            "ops": ops,
            "indices": orig_indices,
            "labels": orig_labels,
            "seed": used_seed,
            "quant_indices": qindices,
            "resize_14_indices": r14_indices,
            "resize_7_indices": r7_indices,
        }
        with open(os.path.join(preset_dir, f"{preset_name}_meta.json"), "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"All outputs saved under: {base_run_dir}")


if __name__ == "__main__":
    main()