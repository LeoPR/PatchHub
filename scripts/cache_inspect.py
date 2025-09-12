#!/usr/bin/env python
"""
Ferramenta de inspeção do Cache.

Exemplos:
  - Listar entradas:
      python -m scripts.cache_inspect --backend shelve --path .cache/idx list
  - Mostrar métricas e tamanhos:
      python -m scripts.cache_inspect --backend shelve --path .cache/idx metrics
  - Rodar compact():
      python -m scripts.cache_inspect --backend shelve --path .cache/idx compact
  - Filtrar por substring na representação da chave:
      python -m scripts.cache_inspect --backend shelve --path .cache/idx list --filter "resize"

Observações:
- Funciona melhor com backends de disco (shelve, hybrid, diskcache/hybrid-diskcache).
- Para 'hybrid' e 'shelve', os blobs ficam em <path>_files.
"""
from __future__ import annotations

# Ajuste para permitir importar 'patchhub' sem instalar o pacote (layout em src/)
import os
import sys


import argparse
from typing import Any

from patchhub.cache import Cache, _key_to_str  # type: ignore


def _human_bytes(n: int) -> str:
    units = ["B", "KB", "MB", "GB", "TB"]
    x = float(n)
    i = 0
    while x >= 1024 and i < len(units) - 1:
        x /= 1024.0
        i += 1
    return f"{x:.2f} {units[i]}"


def _disk_files_dir(cache: Cache) -> str | None:
    d = getattr(cache, "_disk_dir", None)
    if isinstance(d, str) and os.path.isdir(d):
        return d
    return None


def cmd_list(cache: Cache, args: argparse.Namespace) -> int:
    flt = args.filter or ""
    print(f"Backend: {cache.backend} (requested={cache.backend_requested})")
    print("Entradas no índice:")
    total = 0
    file_count = 0
    total_files_bytes = 0

    for key in cache.keys():
        if flt and flt not in str(key):
            continue
        total += 1
        raw_key = _key_to_str(key)
        try:
            raw_val: Any = cache._disk[raw_key]  # type: ignore[attr-defined]
        except Exception:
            raw_val = None
        kind = "inline"
        fsize = ""
        if isinstance(raw_val, dict) and raw_val.get("type") == "file":
            kind = f"file:{raw_val.get('filename','?')}"
            files_dir = _disk_files_dir(cache)
            if files_dir:
                fpath = os.path.join(files_dir, raw_val.get("filename", ""))
                try:
                    st = os.stat(fpath)
                    total_files_bytes += st.st_size
                    file_count += 1
                    fsize = _human_bytes(st.st_size)
                except Exception:
                    fsize = "?"
        print(f"- key={key} kind={kind} size={fsize}")

    print(f"\nResumo:")
    print(f"- index_entries={total}")
    print(f"- file_entries={file_count} total_file_bytes={_human_bytes(total_files_bytes)}")
    return 0


def cmd_metrics(cache: Cache, args: argparse.Namespace) -> int:
    m = cache.get_metrics()
    print("Métricas:")
    for k, v in m.items():
        print(f"- {k}: {v}")

    files_dir = _disk_files_dir(cache)
    if files_dir:
        try:
            total = 0
            count = 0
            for name in os.listdir(files_dir):
                if name.endswith(".npz") or name.endswith(".pkl.gz") or name.endswith(".npy"):
                    fpath = os.path.join(files_dir, name)
                    try:
                        st = os.stat(fpath)
                        total += st.st_size
                        count += 1
                    except Exception:
                        pass
            print(f"- files_in_dir: {count} total_size: {_human_bytes(total)}")
        except Exception:
            pass
    return 0


def cmd_compact(cache: Cache, args: argparse.Namespace) -> int:
    rep = cache.compact(prune_missing_index=True)
    print("Compact report:")
    for k, v in rep.items():
        print(f"- {k}: {v}")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PatchHub Cache Inspector")
    p.add_argument("--backend", default="shelve", choices=["shelve", "hybrid", "diskcache", "hybrid-diskcache"], help="backend do Cache")
    p.add_argument("--path", required=True, help="caminho base do índice (ex.: .cache/index)")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="listar entradas do índice")
    p_list.add_argument("--filter", default="", help="filtrar por substring na representação da chave")

    sub.add_parser("metrics", help="mostrar métricas e tamanho de arquivos")

    sub.add_parser("compact", help="executar compact() e reportar")

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    ns = parse_args(sys.argv[1:] if argv is None else argv)
    cache = Cache(backend=ns.backend, path=ns.path)
    try:
        if ns.cmd == "list":
            return cmd_list(cache, ns)
        if ns.cmd == "metrics":
            return cmd_metrics(cache, ns)
        if ns.cmd == "compact":
            return cmd_compact(cache, ns)
        print("Comando desconhecido.")
        return 2
    finally:
        try:
            cache.close()
        except Exception:
            pass


if __name__ == "__main__":
    raise SystemExit(main())