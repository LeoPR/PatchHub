import os
import sys
import argparse
import glob
import json
import shelve

DEFAULT_CONFIG = os.path.join("examples", "config.json")

def format_bytes(n):
    for unit in ['B', 'KB', 'MB', 'GB', 'TB']:
        if n < 1024.0:
            return f"{n:.1f}{unit}"
        n /= 1024.0
    return f"{n:.1f}PB"

def inspect_cache(cache_path):
    print(f"\n[Cache] {cache_path}")
    file_list = glob.glob(cache_path + "*")
    for f in file_list:
        if os.path.isfile(f):
            sz = os.path.getsize(f)
            print(f"  - {os.path.basename(f)} : {format_bytes(sz)}")
    try:
        with shelve.open(cache_path, flag="r") as db:
            keys = list(db.keys())
            print(f"  - Total de itens: {len(keys)}")
            if len(keys) > 0:
                print(f"  - Algumas chaves:")
                for k in keys[:5]:
                    print(f"    * {str(k)[:200]}")
    except Exception as e:
        print(f"  [ERRO]: Não foi possível abrir o cache: {e}")

def main():
    parser = argparse.ArgumentParser(description="Inspeciona caches configurados (usa config.json se informado).")
    parser.add_argument("--config", type=str, default=None, help="Arquivo de configuração JSON (opcional).")
    parser.add_argument("--cache-dir", type=str, default=".cache", help="Pasta raiz dos caches (usado se config não especificar).")
    args = parser.parse_args()

    cfg_path = args.config or (DEFAULT_CONFIG if os.path.isfile(DEFAULT_CONFIG) else None)
    cfg = {}
    if cfg_path:
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
        except Exception as e:
            print(f"[WARN] Não foi possível ler config {cfg_path}: {e}. Prosseguindo com argumentos CLI.")

    cache_dir = cfg.get("cache_dir", args.cache_dir)
    caches_cfg = cfg.get("caches", {})

    if not os.path.isdir(cache_dir):
        print(f"[ERRO] Pasta {cache_dir} não encontrada.")
        sys.exit(1)

    cache_paths = []
    # Procura caches definidos no config
    for cname, ccfg in caches_cfg.items():
        if ccfg.get("path"):
            cache_paths.append(ccfg.get("path"))
        else:
            name = ccfg.get("name", cname)
            cache_paths.append(os.path.join(cache_dir, name))

    # Se não houver caches no config, tenta quantization/resize por padrão
    if not cache_paths:
        for base in ["quantization", "resize"]:
            p = os.path.join(cache_dir, base)
            if glob.glob(p + "*"):
                cache_paths.append(p)

    if not cache_paths:
        print("[INFO] Nenhum cache encontrado.")
        return

    for p in cache_paths:
        inspect_cache(p)


if __name__ == "__main__":
    main()