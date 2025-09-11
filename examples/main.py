import argparse

import torch
from torchvision import datasets, transforms

from .utils import sample_images, save_grid_image, save_run_metadata, make_run_id, quantization_presets
from src.patchhub import LabelSubset
from src.patchhub.quantization import QuantizedDataset


def parse_args():
    parser = argparse.ArgumentParser(description="Exemplo: gera uma grade de imagens do MNIST e salva PNG + JSON.")
    parser.add_argument("--root", type=str, default=".data", help="Pasta raiz para o MNIST (será baixado se necessário).")
    parser.add_argument("--output-dir", type=str, default="output/mnist", help="Pasta de saída base.")
    parser.add_argument("--num", type=int, default=12, help="Quantidade total de imagens na grade.")
    parser.add_argument("--cols", type=int, default=3, help="Quantidade de imagens por linha (colunas).")
    parser.add_argument("--seed", type=int, default=None, help="Seed para reprodutibilidade (opcional).")
    parser.add_argument("--train", action="store_true", help="Usar split de treino (padrão).")
    parser.add_argument("--test", action="store_true", help="Usar split de teste.")
    return parser.parse_args()


def main():
    args = parse_args()

    use_train = True if (args.train or not args.test) else False
    split_name = "train" if use_train else "test"

    # Carrega MNIST diretamente aqui (sem função)
    transform = transforms.ToTensor()  # imagens em [0,1], shape [1,28,28]
    mnist = datasets.MNIST(root=args.root, train=use_train, download=True, transform=transform)

    # Aplica LabelSubset do patchhub: filtrar classes 1 e 8 e 3 elementos por classe
    subset = LabelSubset(mnist, classes=[1, 8], per_class=3, seed=args.seed)

    # Amostra imagens do subset (note que sample_images faz min(num, len(dataset)) internamente)
    batch, indices, labels, used_seed = sample_images(subset, num=args.num, seed=args.seed)

    # Gera um run_id e subpasta de saída
    run_id = make_run_id()

    # Salva a grade e os metadados (baseline, sem quantização)
    png_path = save_grid_image(batch, base_output_dir=args.output_dir, run_id=run_id, cols=args.cols, split=split_name)
    json_path = save_run_metadata(
        base_output_dir=args.output_dir,
        run_id=run_id,
        indices=indices,
        labels=labels,
        seed=used_seed,
        split=split_name,
        dataset_name="MNIST",
    )

    print(f"PNG salvo:  {png_path}")
    print(f"JSON salvo: {json_path}")
    print(f"Split: {split_name} | Imagens: {batch.size(0)} | Colunas: {args.cols} | Seed: {used_seed}")
    print(f"Índices selecionados: {indices}")
    print(f"Rótulos: {labels}")

    # --- Demonstração simples de variações de quantização ---
    presets = quantization_presets()  # definido em utils.py
    for preset_name, ops in presets.items():
        qdataset = QuantizedDataset(subset, ops=ops, cache=True, output_format="torch")
        qbatch, qindices, qlabels, qseed = sample_images(qdataset, num=args.num, seed=args.seed)

        q_run_id = make_run_id()
        q_png_path = save_grid_image(qbatch, base_output_dir=args.output_dir, run_id=q_run_id, cols=args.cols, split=split_name)
        q_json_path = save_run_metadata(
            base_output_dir=args.output_dir,
            run_id=q_run_id,
            indices=qindices,
            labels=qlabels,
            seed=qseed,
            split=split_name,
            dataset_name=f"MNIST|quant:{preset_name}",
        )

        print(f"[quant:{preset_name}] PNG salvo:  {q_png_path}")
        print(f"[quant:{preset_name}] JSON salvo: {q_json_path}")


if __name__ == "__main__":
    main()