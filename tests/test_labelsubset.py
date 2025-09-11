import os
import sys
import math
import random
import pytest

# Permite executar os testes sem instalar o pacote (assume layout src/patchhub)
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

from patchhub import LabelSubset  # importa a classe a testar


class FakeDataset:
    """
    Dataset mínimo que retorna (data, label) e expõe attribute 'targets' para speed-up.
    """
    def __init__(self, labels):
        self.targets = list(labels)

    def __len__(self):
        return len(self.targets)

    def __getitem__(self, idx):
        # retorna um "imagem" fictícia (pode ser None) e o label
        return (None, self.targets[idx])


def labels_for_n_classes(n_classes: int, per_class: int):
    """
    Gera lista de labels: cada classe i repetida per_class vezes.
    Ex.: n_classes=3, per_class=2 -> [0,0,1,1,2,2]
    """
    return [i for i in range(n_classes) for _ in range(per_class)]


def test_explicit_classes_and_per_class_count_and_seed_reproducible():
    labels = labels_for_n_classes(n_classes=5, per_class=5)  # 5 classes, 5 itens cada -> 25 items
    ds = FakeDataset(labels)

    # explicit classes [1,3], per_class=2
    subset = LabelSubset(ds, classes=[1, 3], per_class=2, seed=42, shuffle_result=True)
    indices = subset.get_indices()
    assert len(indices) == 4  # 2 classes * 2 itens
    selected_labels = [labels[i] for i in indices]
    # devem conter apenas 1 e 3
    assert set(selected_labels).issubset({1, 3})
    assert set(subset.get_selected_classes()) == {1, 3}

    # Reprodutibilidade: mesmo seed produz os mesmos índices
    subset2 = LabelSubset(ds, classes=[1, 3], per_class=2, seed=42, shuffle_result=True)
    assert subset2.get_indices() == indices


def test_classes_as_int_and_per_class_as_float():
    labels = labels_for_n_classes(n_classes=5, per_class=5)
    ds = FakeDataset(labels)

    # classes=2 (escolher 2 classes aleatórias), per_class=0.4 -> floor(0.4*5)=2 por classe
    subset = LabelSubset(ds, classes=2, per_class=0.4, seed=123, shuffle_result=False)
    indices = subset.get_indices()
    assert len(indices) == 4  # 2 classes * 2 itens por classe
    # classes escolhidas devem ser subset de únicas presentes
    assert set(subset.get_selected_classes()).issubset(set(range(5)))


def test_default_classes_pct_and_default_per_class():
    labels = labels_for_n_classes(n_classes=5, per_class=5)
    ds = FakeDataset(labels)

    # classes=None -> default 20% das classes => ceil(0.2*5)=1 classe
    # per_class default 10 -> mas cada classe tem 5 itens => pega 5
    subset = LabelSubset(ds, classes=None, per_class=None, seed=7, shuffle_result=False)
    indices = subset.get_indices()
    assert len(indices) == 5
    assert len(subset.get_selected_classes()) == 1


def test_invalid_float_params_raise():
    labels = labels_for_n_classes(n_classes=3, per_class=3)
    ds = FakeDataset(labels)

    # classes=float > 1 inválido
    with pytest.raises(ValueError):
        LabelSubset(ds, classes=1.5)

    # per_class=float > 1 inválido
    with pytest.raises(ValueError):
        LabelSubset(ds, classes=None, per_class=1.2)


def test_zero_available_items_and_behavior():
    # Cria dataset com uma classe vazia (na prática não há índices para a classe 99)
    labels = labels_for_n_classes(n_classes=2, per_class=3)  # classes 0 and 1
    ds = FakeDataset(labels)

    # Se solicitar classe que não existe explicitamente, deve lançar ValueError
    with pytest.raises(ValueError):
        LabelSubset(ds, classes=[99], per_class=1)

    # Se classes como int maior que numero de classes totais, k é truncado para n_classes
    subset = LabelSubset(ds, classes=10, per_class=1, seed=10)
    # no máximo 2 classes * 1 item = 2
    assert len(subset.get_indices()) <= 2