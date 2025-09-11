import os
import sys

# Adiciona a pasta src/ (projeto) ao sys.path para que imports como
# "from patchhub import ..." funcionem em todos os testes sem repetição.
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)