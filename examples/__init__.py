# Permite rodar scripts do pacote usando "python -m examples.main"
# Garante que patchhub pode ser importado localmente durante o desenvolvimento.

import os
import sys

try:
    import patchhub  # type: ignore
except ImportError:
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    src_dir = os.path.join(repo_root, "src")
    if os.path.isdir(src_dir) and src_dir not in sys.path:
        sys.path.insert(0, src_dir)