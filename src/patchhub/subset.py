from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union
import math
import random

try:
    import torch  # usado apenas para detectar Tensor em .targets
except Exception:  # pragma: no cover
    torch = None  # type: ignore


class LabelSubset:
    """
    Subset estratificado por rótulos a partir de um dataset base.

    Parâmetros principais:
      - base_dataset: dataset que retorna (imagem, label) em __getitem__
      - classes: pode ser:
          * Sequence[int] -> classes explícitas (ex.: [1, 8])
          * int             -> número de classes aleatórias a selecionar (ex.: 2)
          * float           -> percentual de classes a selecionar (ex.: 0.20 para 20%)
          * None (default)  -> usa percentual padrão de 20% das classes únicas
      - per_class: pode ser:
          * int   -> número de itens por classe (ex.: 10)
          * float -> percentual dos itens da classe (ex.: 0.05 para 5%)
          * None  -> usa valor padrão (10)
      - seed: semente para reprodutibilidade (se None, gerada aleatoriamente)
      - shuffle_result: se True (padrão) embaralha a lista final de índices

    Observações importantes:
      - Se quiser filtrar a classe "2" explicitamente, passe classes=[2].
        Passar classes=2 será interpretado como "escolher 2 classes aleatórias".
      - Validações são feitas para floats (devem estar em (0,1]).
    """

    def __init__(
        self,
        base_dataset,
        classes: Optional[Union[Sequence[int], int, float]] = None,
        per_class: Optional[Union[int, float]] = 10,
        seed: Optional[int] = None,
        shuffle_result: bool = True,
    ) -> None:
        self.base = base_dataset
        self.shuffle_result = bool(shuffle_result)

        # Seed única para todas as escolhas
        self.seed_used: int = int(seed) if seed is not None else random.SystemRandom().getrandbits(32)
        rng = random.Random(self.seed_used)

        # Coleta rótulos do dataset e mapeia classe -> índices
        labels = self._get_all_labels(self.base)
        class_to_indices: Dict[int, List[int]] = {}
        for idx, lbl in enumerate(labels):
            class_to_indices.setdefault(lbl, []).append(idx)

        unique_classes = sorted(class_to_indices.keys())
        n_classes_total = len(unique_classes)
        if n_classes_total == 0:
            raise ValueError("Dataset não contém classes válidas.")

        # --- Determina classes selecionadas ---
        if classes is None:
            # Default: 20% das classes (ao menos 1)
            pct = 0.20
            k = max(1, math.ceil(pct * n_classes_total))
            classes_selected = rng.sample(unique_classes, k)
        elif isinstance(classes, int):
            k = max(1, min(classes, n_classes_total))
            classes_selected = rng.sample(unique_classes, k)
        elif isinstance(classes, float):
            if not (0 < classes <= 1):
                raise ValueError("Se 'classes' é float, deve estar em (0, 1].")
            k = max(1, math.ceil(classes * n_classes_total))
            classes_selected = rng.sample(unique_classes, k)
        else:
            # Assume sequência/explícito de labels
            try:
                provided = [int(c) for c in classes]
            except Exception as e:
                raise ValueError("Parametro 'classes' inválido. Use Sequence[int], int, float ou None.") from e
            # Intersecção mantendo a ordem do usuário
            classes_selected = [c for c in provided if c in class_to_indices and len(class_to_indices[c]) > 0]
            if len(classes_selected) == 0:
                raise ValueError("Nenhuma das classes fornecidas existe no dataset ou não possui instâncias.")

        # --- Determina quantidades por classe ---
        # per_class: int => count por classe; float => percentual por classe; None => default 10
        if per_class is None:
            per_class_count = 10
            per_class_pct = None
        elif isinstance(per_class, int):
            per_class_count = max(0, int(per_class))
            per_class_pct = None
        elif isinstance(per_class, float):
            if not (0 < per_class <= 1):
                raise ValueError("Se 'per_class' é float, deve estar em (0, 1].")
            per_class_count = None
            per_class_pct = per_class
        else:
            raise ValueError("Parametro 'per_class' inválido. Use int, float ou None.")

        def pick_for_class(n_available: int) -> int:
            if n_available <= 0:
                return 0
            if per_class_count is not None:
                return max(0, min(per_class_count, n_available))
            # percent
            assert per_class_pct is not None
            n = math.floor(per_class_pct * n_available)
            # garante pelo menos 1 se houver elementos
            return max(1, n)

        # Seleciona índices por classe
        selected_indices: List[int] = []
        for c in classes_selected:
            idxs = list(class_to_indices.get(c, []))
            if not idxs:
                continue
            rng.shuffle(idxs)
            take = pick_for_class(len(idxs))
            if take > 0:
                chosen = idxs[:take]
                selected_indices.extend(chosen)

        # Embaralha resultado final
        if self.shuffle_result:
            rng.shuffle(selected_indices)

        self.indices: List[int] = selected_indices
        self.classes_selected: List[int] = list(classes_selected)
        self.per_class = per_class
        self.classes_param = classes

    # ---------- Protocolo básico de Dataset ----------
    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        base_idx = self.indices[idx]
        return self.base[base_idx]

    # ---------- Utilidades ----------
    def get_indices(self) -> List[int]:
        """Retorna os índices do dataset base que compõem este subset."""
        return list(self.indices)

    def get_selected_classes(self) -> List[int]:
        """Retorna as classes efetivamente selecionadas."""
        return list(self.classes_selected)

    # ---------- Internos ----------
    @staticmethod
    def _get_all_labels(dataset) -> List[int]:
        """
        Tenta obter todos os rótulos do dataset:
          1) dataset.targets (torchvision) ou dataset.labels
          2) fallback: iterar por __getitem__
        """
        for attr in ("targets", "labels"):
            if hasattr(dataset, attr):
                vals = getattr(dataset, attr)
                if torch is not None:
                    try:
                        import torch as _torch  # local import leve
                        if isinstance(vals, _torch.Tensor):
                            return [int(x) for x in vals.tolist()]
                    except Exception:
                        pass
                try:
                    return [int(x) for x in list(vals)]
                except Exception:
                    continue

        # Fallback: iteração (pode ser lento)
        labels: List[int] = []
        for i in range(len(dataset)):
            try:
                _, lbl = dataset[i]
                labels.append(int(lbl))
            except Exception:
                continue
        if not labels:
            raise ValueError("Não foi possível extrair rótulos do dataset (targets/labels ausentes e fallback falhou).")
        return labels