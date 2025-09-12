# package marker for examples; allows running with "python -m examples.main"
# Durante desenvolvimento, se o pacote `patchhub` não estiver instalado via pip,
# insere o diretório "src" do repositório no sys.path para permitir imports locais.
#
# Quando o pacote for instalado (pip install . / pip install -e .), isso não faz nada.

from __future__ import annotations

import os
import sys

try:
    import patchhub  # type: ignore
except Exception:
    ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    SRC = os.path.join(ROOT, "src")
    if os.path.isdir(SRC) and SRC not in sys.path:
        # insere no início para preferir a cópia local durante dev
        sys.path.insert(0, SRC)

__all__ = []