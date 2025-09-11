# PatchHub (início)

PatchHub é uma biblioteca mínima para manipulação de subdatasets (e, futuramente, funcionalidades relacionadas a "patchs"). Este repositório contém a implementação inicial de `LabelSubset` (filtro estratificado por rótulos) em `src/patchhub/` e exemplos em `examples/`.

Objetivos deste README
- Instruções rápidas para executar os exemplos e testes localmente.
- Exemplos de uso básico da classe `LabelSubset`.
- Notas sobre como rodar sem instalar a biblioteca e como instalar em modo desenvolvimento.

Obs: sigo a sua preferência de usar o termo "patchs" nos módulos futuros.

Sumário
- Requisitos
- Instalação (dev)
- Rodando os exemplos
- Rodando os testes (pytest)
- Exemplo de uso de LabelSubset
- Estrutura mínima do projeto
- Próximos passos

Requisitos
- Python 3.9+
- Recomenda-se usar um virtualenv/venv
- Para os exemplos que usam MNIST: instale `torch` e `torchvision` conforme sua plataforma (opcional para os testes unitários, que não dependem de Torch).

Instalação (modo desenvolvimento — recomendada)
1. Crie e ative um virtualenv:
   - macOS / Linux:
     python -m venv .venv
     source .venv/bin/activate
   - Windows PowerShell:
     python -m venv .venv
     .\.venv\Scripts\Activate.ps1

2. Atualize pip e instale em modo editável:
   pip install -U pip
   pip install -e .

Observação: instalar em modo editável (`pip install -e .`) faz com que `from patchhub import LabelSubset` funcione sem ajustes de PYTHONPATH.

Rodando os exemplos
Opção A — se você instalou com `pip install -e .`:
- Executar o exemplo principal:
  python -m examples.main --help
  python -m examples.main --train --seed 42

Opção B — sem instalar (executando a partir da raiz):
- Torne `examples` um pacote (adicione `examples/__init__.py`) para usar:
  python -m examples.main --train --seed 42
- Alternativamente, rode com `PYTHONPATH=src`:
  # macOS/Linux
  PYTHONPATH=src python examples/main.py --train --seed 42
  # Windows PowerShell
  $env:PYTHONPATH="src"; python examples/main.py --train --seed 42

Rodando os testes (pytest)
- Instale pytest no venv:
  pip install pytest
- Execute todos os testes:
  pytest -q
- Executar apenas o teste de LabelSubset:
  pytest tests/test_labelsubset.py -q

Notas:
- O teste unitário fornecido não depende de Torch e usa um `FakeDataset`, portanto é rápido e isolado.
- O arquivo de teste adiciona `src/` ao `sys.path`, logo não é necessário instalar a biblioteca para rodar os testes.

Exemplo de uso de LabelSubset
Exemplo mínimo (apenas ilustração — rode dentro de um script ou REPL):

```python
from patchhub import LabelSubset
from torchvision import datasets, transforms

mnist = datasets.MNIST(root=".data", train=True, download=True, transform=transforms.ToTensor())

# Filtra explicitamente classes 1 e 8 e pega 3 itens por classe
subset = LabelSubset(mnist, classes=[1, 8], per_class=3, seed=42)

print("classes escolhidas:", subset.get_selected_classes())
print("número de itens no subset:", len(subset))
```

Observações sobre a API de LabelSubset
- `classes` aceita Sequence[int] (lista explícita de labels), int (número de classes aleatórias) ou float (percentual de classes).
  - Ex.: `classes=[1,8]`, `classes=2`, `classes=0.2`
  - Importante: para filtrar a classe com label `2` passe `[2]` (sequência). `classes=2` significa "escolher 2 classes aleatórias".
- `per_class` aceita int (n itens por classe) ou float (percentual dos itens da classe).
- `seed` garante reprodutibilidade das escolhas.
- Métodos úteis: `get_indices()`, `get_selected_classes()`.

Estrutura mínima do projeto
- pyproject.toml
- README.md
- src/
  - patchhub/
    - __init__.py
    - subset.py           # LabelSubset
- examples/
  - __init__.py?         # (opcional) transformar examples em pacote para `python -m examples.main`
  - main.py
  - utils.py
- tests/
  - test_labelsubset.py

Próximos passos sugeridos (pequenas etapas)
- (Opcional) Adicionar `examples/__init__.py` para facilitar `python -m examples.main`.
- Integrar o uso do `LabelSubset` no `examples/main.py` (já proposto anteriormente).
- Começar a implementar módulos relacionados a "patchs" quando `LabelSubset` estiver validado em testes reais.

Licença
- MIT (adicione ou altere conforme desejar).

Contato / notas finais
- Este README é intencionalmente conciso para você testar rapidamente as etapas.
- Se quiser, gero o arquivo `examples/__init__.py` agora (arquivo pequeno) ou atualizo o `examples/main.py` para garantir imports relativos — me avise qual dessas próximas ações prefere.