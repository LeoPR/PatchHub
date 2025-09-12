# scripts package initializer.
# Insere "src" no sys.path durante desenvolvimento quando o pacote `patchhub`
# não estiver instalado/importável. Isso permite executar:
#   python -m scripts.cache_inspect ...
# a partir da raiz do repositório sem exigir `pip install -e .` nem exportar PYTHONPATH.
#
# Quando o pacote for instalado via pip, a inserção não fará nada (patchhub já será importável).

from __future__ import annotations

import os
import sys

try:
    # Se patchhub já puder ser importado, não fazemos nada.
    import patchhub  # type: ignore
except Exception:
    # Determina o diretório src relativo à raiz do repositório.
    _THIS_DIR = os.path.abspath(os.path.dirname(__file__))
    _REPO_ROOT = os.path.abspath(os.path.join(_THIS_DIR, os.pardir))
    _SRC_DIR = os.path.join(_REPO_ROOT, "src")
    if os.path.isdir(_SRC_DIR) and _SRC_DIR not in sys.path:
        # Insere no início para garantir que a versão local seja preferida.
        sys.path.insert(0, _SRC_DIR)

__all__ = []