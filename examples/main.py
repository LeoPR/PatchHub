import argparse
import os
import json
import sys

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


DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config.json")
ALLOWED_BACKENDS = {"shelve", "diskcache", "hybrid", "hybrid-diskcache"}


def load_config(path=None):
    path = path or DEFAULT_CONFIG_PATH
    if not os.path.isfile(path):
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def parse_args(config):
    parser = argparse.ArgumentParser(description="Exemplo: subset -> quantization -> resize (salva PNGs e JSON).")
    parser.add_argument("--config", type=str, default=None, help="Arquivo de configuração JSON")
    parser.add_argument("--root", type=str, default=config.get("data_root", ".data"), help="Pasta raiz para o dataset.")
    parser.add_argument("--output-dir", type=str, default=config.get("output_dir", "output/mnist"), help="Pasta de saída base.")
    parser.add_argument("--num", type=int, default=config.get("default_num", 12), help="Quantidade total de imagens na grade.")
    parser.add_argument("--cols", type=int, default=config.get("default_cols", 3), help="Quantidade de colunas na grade.")
    parser.add_argument("--seed", type=int, default=config.get("default_seed", None), help="Seed para reprodutibilidade (opcional).")
    parser.add_argument("--train", action="store_true", help="Usar split de treino (padrão).")
    parser.add_argument("--test", action="store_true", help="Usar split de teste.")
    return parser.parse_args()


def _mkdir(path: str):
    os.makedirs(path, exist_ok=True)
    return path


def make_cache_obj(cache_cfg, root_cache_dir):
    """
    Cria um objeto Cache a partir da configuração:
    cache_cfg: dict com keys backend, name, path (opcional), read_mmap (opcional)
    root_cache_dir: fallback root se cache_cfg['path'] for None
    """
    backend = cache_cfg.get("backend", "shelve")
    if backend not in ALLOWED_BACKENDS:
        print(f"[WARN] Backend '{backend}' não reconhecido. Usando 'shelve'.")
        backend = "shelve"
    explicit_path = cache_cfg.get("path")
    if explicit_path:
        path = explicit_path
    else:
        name = cache_cfg.get("name", "cache")
        path = os.path.join(root_cache_dir, name)
    read_mmap = cache_cfg.get("read_mmap", False)
    _mkdir(os.path.dirname(path) or ".")
    return Cache(backend=backend, path=path, read_mmap=read_mmap)


def main():
    # Carrega config padrão
    base_config = load_config()

    # Parse inicial para permitir --config apontando a outro arquivo
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config", type=str, default=None)
    known, _ = parser.parse_known_args()
    if known.config:
        base_config = load_config(known.config) or base_config

    args = parse_args(base_config)

    # Se o usuário passou --config via args, recarrega e ele tem prioridade para preencher valores não passados
    if getattr(args, "config", None):
        cfg = load_config(args.config)
        # Merge: values from cfg fill defaults, but CLI explicitly passed args should override later
        if cfg:
            # Re-parse args with cfg defaults (simple approach: override variables from cfg if not present)
            base_config.update(cfg)
    else:
        cfg = base_config

    # Resolve final values (CLI has priority over config)
    root = args.root
    output_dir = args.output_dir
    num = args.num
    cols = args.cols
    seed = args.seed
    use_train = True if (args.train or not args.test) else False
    split_name = "train" if use_train else "test"

    # Dataset
    from torchvision import datasets, transforms
    transform = transforms.ToTensor()
    mnist = datasets.MNIST(root=root, train=use_train, download=True, transform=transform)

    subset = LabelSubset(mnist, classes=[1, 8], per_class=3, seed=seed)

    # Run dir
    run_id = make_run_id()
    base_run_dir = os.path.join(output_dir, run_id)
    _mkdir(base_run_dir)

    # Cache root
    cache_root = cfg.get("cache_dir", ".cache")
    _mkdir(cache_root)

    # Create cache objects based on config
    caches_cfg = cfg.get("caches", {})
    quant_cfg = caches_cfg.get("quantization", {"backend": "shelve", "name": "quantization"})
    resize_cfg = caches_cfg.get("resize", {"backend": "shelve", "name": "resize"})

    # Instancia caches (quant_cache pode não ser usado por QuantizedDataset, mas instanciamos para inspeção/reuso)
    quant_cache = make_cache_obj(quant_cfg, cache_root)
    resize_cache = make_cache_obj(resize_cfg, cache_root)

    try:
        print(f"[INFO] Quantized cache items antes: {len(list(quant_cache.keys()))}")
        print(f"[INFO] Resize cache items antes: {len(list(resize_cache.keys()))}")

        subset_dir = os.path.join(base_run_dir, "subset")
        _mkdir(subset_dir)

        orig_batch, orig_indices, orig_labels, used_seed = sample_images(subset, num=num, seed=seed)
        save_grid_image(orig_batch, os.path.join(subset_dir, "original.png"), cols=cols)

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

        # Quantization
        presets = quantization_presets()
        quant_root = os.path.join(subset_dir, "quantization")
        _mkdir(quant_root)

        for preset_name, ops in presets.items():
            preset_dir = os.path.join(quant_root, preset_name)
            _mkdir(preset_dir)

            qdataset = QuantizedDataset(
                subset,
                ops=ops,
                cache=True,
                output_format="torch"
            )
            qbatch, qindices, qlabels, _ = sample_images(qdataset, num=num, seed=seed)
            save_grid_image(qbatch, os.path.join(preset_dir, "grid.png"), cols=cols)

            # Resize
            resize_root = os.path.join(preset_dir, "resize")
            _mkdir(resize_root)

            rd14 = ResizedDataset(
                qdataset,
                size_spec="p:14x14",
                mode="NEAREST",
                cache=True,
                output_format="torch",
                cache_obj=resize_cache,
            )
            r14_batch, _, _, _ = sample_images(rd14, num=num, seed=seed)

            rd7 = ResizedDataset(
                qdataset,
                size_spec="p:7x7",
                mode="LANCZOS",
                cache=True,
                output_format="torch",
                cache_obj=resize_cache,
            )
            r7_batch, _, _, _ = sample_images(rd7, num=num, seed=seed)

            if is_binary_preset(ops):
                r14_batch = (r14_batch >= 0.5).float()
                r7_batch = (r7_batch >= 0.5).float()

            r14_dir = os.path.join(resize_root, "14x14_NEAREST")
            r7_dir = os.path.join(resize_root, "7x7_LANCZOS")
            _mkdir(r14_dir)
            _mkdir(r7_dir)

            save_grid_image(r14_batch, os.path.join(r14_dir, "grid.png"), cols=cols)
            save_grid_image(r7_batch, os.path.join(r7_dir, "grid.png"), cols=cols)

        print(f"[INFO] Quantized cache items depois: {len(list(quant_cache.keys()))}")
        print(f"[INFO] Resize cache items depois: {len(list(resize_cache.keys()))}")

        print(f"Saídas salvas em: {base_run_dir}")
    finally:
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