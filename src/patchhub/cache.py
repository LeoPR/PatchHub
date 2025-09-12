"""
Cache genérico com backends:
- 'memory'           : LRU em memória (OrderedDict)
- 'shelve'           : índice em shelve + arquivos em disco para blobs
- 'hybrid'           : memória (LRU) + disco (shelve)
- 'diskcache'        : índice usando diskcache (se instalado) + arquivos em disco
- 'hybrid-diskcache' : memória + diskcache index

Serialização automática (configurável):
- numpy.ndarray -> .npz (np.savez_compressed) por padrão, ou .npy quando read_mmap=True (para suportar memmap)
- dict[str, ndarray] -> .npz (named arrays)
- list/tuple of ndarray -> .npz (arr_0, arr_1, ...)
- outros objetos -> pickle + gzip -> .pkl.gz

Parâmetros:
- force_pickle_for_types: Optional[Tuple[type,...]] -> força pickle+gzip para instâncias desses tipos
- prefer_npy: bool -> preferência por formatos numpy quando aplicável (mantido)
- read_mmap: bool -> se True, lê .npy/.npz com mmap_mode='r' quando possível (memmap é suportado apenas para .npy)

Mantém:
- compact() (remove órfãos / entradas quebradas)
- checksum SHA-256 + FILE_FORMAT_VERSION
- comportamento atômico de escrita (tmp -> replace)
- set_disk_only(), flush(), clear_memory(), clear_disk(), pop(), close(), etc.

Pequenas conveniências:
- propriedades .hits/.misses/.evictions
- reset_metrics()
"""
from __future__ import annotations

import atexit
import gzip
import hashlib
import os
import pickle
import shelve
import threading
import weakref
from collections import OrderedDict
from typing import Any, Dict, Iterable, Optional, Tuple

import numpy as np

# diskcache é opcional
try:
    import diskcache as dcache  # type: ignore
    _HAS_DISKCACHE = True
except Exception:
    dcache = None  # type: ignore
    _HAS_DISKCACHE = False

DEFAULT_MAX_ENTRIES = 1024
FILE_FORMAT_VERSION = 1

_REGISTERED_DISK_CACHES: "weakref.WeakSet[Cache]" = weakref.WeakSet()


def _close_all_disk_caches() -> None:
    for c in list(_REGISTERED_DISK_CACHES):
        try:
            c.close()
        except Exception:
            pass


atexit.register(_close_all_disk_caches)


def _key_to_str(key: Any) -> str:
    if isinstance(key, str):
        return key
    if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str) and isinstance(key[1], int):
        return f"{key[0]}:{key[1]}"
    try:
        return "pkl:" + pickle.dumps(key).hex()
    except Exception:
        return "repr:" + repr(key)


def _str_to_possible_tuple(key_str: str) -> Any:
    parts = key_str.rsplit(":", 1)
    if len(parts) != 2:
        return key_str
    left, right = parts
    if len(left) == 40 and all(c in "0123456789abcdef" for c in left.lower()):
        try:
            return (left, int(right))
        except Exception:
            return key_str
    return key_str


def _filename_for_key_str(key_str: str) -> str:
    h = hashlib.sha1(key_str.encode("utf-8")).hexdigest()
    return f"{h}"  # extensão será adicionada conforme serializer


def _sha256_file(path: str, chunk_size: int = 1024 * 1024) -> str:
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            sha.update(b)
    return sha.hexdigest()


class Cache:
    def __init__(
        self,
        backend: str = "memory",
        path: Optional[str] = None,
        max_entries: Optional[int] = None,
        verify_checksum: bool = True,
        force_pickle_for_types: Optional[Tuple[type, ...]] = None,
        prefer_npy: bool = True,
        read_mmap: bool = False,
    ):
        """
        Args:
          backend: 'memory' | 'shelve' | 'hybrid' | 'diskcache' | 'hybrid-diskcache'
          path: requerido para backends que usam disco (shelve/diskcache/hybrid)
          max_entries: limite LRU em memória (None para ilimitado)
          verify_checksum: validar SHA-256 na leitura
          force_pickle_for_types: tupla de tipos para os quais sempre usar pickle+gzip (p.ex. (MyClass,))
          prefer_npy: quando aplicável, preferir formatos numpy (True por padrão)
          read_mmap: se True, usa np.load(..., mmap_mode='r') quando possível (.npy)
        """
        backend_req = str(backend).lower()
        allowed = ("memory", "shelve", "hybrid", "diskcache", "hybrid-diskcache")
        if backend_req not in allowed:
            raise ValueError(f"Unknown backend: {backend_req}. Allowed: {allowed}")
        self.backend_requested = backend_req
        self.backend = backend_req
        self.verify_checksum = bool(verify_checksum)
        self.force_pickle_for_types = tuple(force_pickle_for_types) if force_pickle_for_types else tuple()
        self.prefer_npy = bool(prefer_npy)
        self.read_mmap = bool(read_mmap)

        if max_entries is None:
            self.max_entries = DEFAULT_MAX_ENTRIES
        else:
            self.max_entries = max_entries if (max_entries is None or max_entries > 0) else None

        self._lock = threading.RLock()
        self._closed = False

        self._mem: Optional[OrderedDict] = None
        self._disk = None  # shelve or diskcache
        self._disk_path: Optional[str] = None
        self._disk_dir: Optional[str] = None

        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0

        if self.backend in ("memory", "hybrid", "hybrid-diskcache"):
            self._mem = OrderedDict()

        if self.backend in ("shelve", "hybrid", "diskcache", "hybrid-diskcache"):
            if not path:
                raise ValueError("path is required for disk-based backends ('shelve'|'hybrid'|'diskcache'|'hybrid-diskcache')")
            self._disk_path = os.path.abspath(path)
            os.makedirs(os.path.dirname(self._disk_path) or ".", exist_ok=True)

            if self.backend in ("diskcache", "hybrid-diskcache") and not _HAS_DISKCACHE:
                # fallback silencioso para shelve/hybrid se diskcache não estiver instalado
                self.backend = "shelve" if self.backend == "diskcache" else "hybrid"

            if self.backend in ("shelve", "hybrid"):
                self._disk = shelve.open(self._disk_path, writeback=False)
                self._disk_dir = self._disk_path + "_files"
            else:
                os.makedirs(self._disk_path, exist_ok=True)
                self._disk = dcache.Cache(self._disk_path)  # type: ignore
                self._disk_dir = self._disk_path + "_files"

            os.makedirs(self._disk_dir, exist_ok=True)
            try:
                _REGISTERED_DISK_CACHES.add(self)
            except Exception:
                pass

    # ---- métricas ----
    @property
    def hits(self) -> int:
        with self._lock:
            return int(self._hits)

    @property
    def misses(self) -> int:
        with self._lock:
            return int(self._misses)

    @property
    def evictions(self) -> int:
        with self._lock:
            return int(self._evictions)

    def reset_metrics(self) -> None:
        with self._lock:
            self._hits = 0
            self._misses = 0
            self._evictions = 0

    def get_metrics(self) -> Dict[str, int]:
        with self._lock:
            mem_size = len(self._mem) if self._mem is not None else 0
            disk_size = None
            if self._disk is not None:
                try:
                    disk_size = len(self._disk)  # type: ignore
                except Exception:
                    disk_size = None
            return {
                "hits": int(self._hits),
                "misses": int(self._misses),
                "evictions": int(self._evictions),
                "mem_size": mem_size,
                "disk_size": disk_size if disk_size is not None else -1,
            }

    # ---- helpers de arquivo ----
    def _disk_file_base(self, key_str: str) -> Optional[str]:
        if not self._disk_dir:
            return None
        return os.path.join(self._disk_dir, _filename_for_key_str(key_str))

    def _is_metadata_file(self, meta: Any) -> bool:
        return isinstance(meta, dict) and meta.get("type") == "file" and "filename" in meta

    def _save_value_to_file(self, value: Any, key_str: str) -> Tuple[str, str, str]:
        """
        Serializa value para arquivo. Retorna (filename, sha_hex, serializer_name).
        Serializer_name é 'npz', 'npy' ou 'pkl_gz'.
        """
        base = self._disk_file_base(key_str)
        if not base:
            raise RuntimeError("disk files dir not configured")

        # Se o tipo do objeto está na lista force_pickle_for_types -> pkl_gz
        for t in self.force_pickle_for_types:
            if isinstance(value, t):
                fname = base + ".pkl.gz"
                tmp = fname + ".tmp"
                with gzip.open(tmp, "wb") as gz:
                    pickle.dump(value, gz, protocol=pickle.HIGHEST_PROTOCOL)
                sha = _sha256_file(tmp)
                os.replace(tmp, fname)
                return os.path.basename(fname), sha, "pkl_gz"

        # 1) numpy.ndarray -> npy (quando read_mmap=True) ou npz (read_mmap=False)
        if isinstance(value, np.ndarray):
            if self.read_mmap:
                # salvar .npy para suportar memmap posteriormente
                fname = base + ".npy"
                tmp_base = base + ".tmp"  # np.save adicionará .npy
                np.save(tmp_base, value, allow_pickle=False)
                candidate = tmp_base + ".npy"
                sha = _sha256_file(candidate)
                os.replace(candidate, fname)
                # limpeza de sobras
                try:
                    if os.path.exists(tmp_base):
                        os.remove(tmp_base)
                except Exception:
                    pass
                try:
                    if os.path.exists(candidate):
                        os.remove(candidate)
                except Exception:
                    pass
                return os.path.basename(fname), sha, "npy"
            else:
                # manter .npz para compatibilidade com testes existentes
                fname = base + ".npz"
                tmp_base = fname + ".tmp"
                np.savez_compressed(tmp_base, value)
                candidate = tmp_base if os.path.exists(tmp_base) else tmp_base + ".npz"
                if not os.path.exists(candidate):
                    candidate = tmp_base + ".npz"
                sha = _sha256_file(candidate)
                os.replace(candidate, fname)
                try:
                    if os.path.exists(tmp_base):
                        os.remove(tmp_base)
                except Exception:
                    pass
                return os.path.basename(fname), sha, "npz"

        # 2) dict[str, ndarray] -> npz named (se prefer_npy True)
        if isinstance(value, dict) and all(isinstance(k, str) and isinstance(v, np.ndarray) for k, v in value.items()):
            if self.prefer_npy:
                fname = base + ".npz"
                tmp_base = fname + ".tmp"
                np.savez_compressed(tmp_base, **value)
                candidate = tmp_base if os.path.exists(tmp_base) else tmp_base + ".npz"
                if not os.path.exists(candidate):
                    candidate = tmp_base + ".npz"
                sha = _sha256_file(candidate)
                os.replace(candidate, fname)
                try:
                    if os.path.exists(tmp_base):
                        os.remove(tmp_base)
                except Exception:
                    pass
                return os.path.basename(fname), sha, "npz"

        # 3) list/tuple of ndarray -> npz arr_0...
        if isinstance(value, (list, tuple)) and all(isinstance(v, np.ndarray) for v in value):
            if self.prefer_npy:
                fname = base + ".npz"
                tmp_base = fname + ".tmp"
                data = {f"arr_{i}": v for i, v in enumerate(value)}
                np.savez_compressed(tmp_base, **data)
                candidate = tmp_base if os.path.exists(tmp_base) else tmp_base + ".npz"
                if not os.path.exists(candidate):
                    candidate = tmp_base + ".npz"
                sha = _sha256_file(candidate)
                os.replace(candidate, fname)
                try:
                    if os.path.exists(tmp_base):
                        os.remove(tmp_base)
                except Exception:
                    pass
                return os.path.basename(fname), sha, "npz"

        # fallback: pickle + gzip
        fname = base + ".pkl.gz"
        tmp = fname + ".tmp"
        with gzip.open(tmp, "wb") as gz:
            pickle.dump(value, gz, protocol=pickle.HIGHEST_PROTOCOL)
        sha = _sha256_file(tmp)
        os.replace(tmp, fname)
        return os.path.basename(fname), sha, "pkl_gz"

    def _load_value_from_file_meta(self, meta: Dict[str, Any]) -> Any:
        fname = os.path.join(self._disk_dir, meta["filename"])
        # Detecta serializer pelo meta/filename
        serializer = meta.get("serializer")
        if not serializer:
            if meta.get("filename", "").endswith(".npz"):
                serializer = "npz"
            elif meta.get("filename", "").endswith(".npy"):
                serializer = "npy"
            else:
                serializer = "pkl_gz"

        if serializer == "npz":
            # Observação: mmap_mode não tem efeito em .npz (zip); retorna ndarray normal
            if self.read_mmap:
                with np.load(fname, allow_pickle=False, mmap_mode="r") as npz:
                    keys = list(npz.keys())
                    if len(keys) == 1 and keys[0] == "arr_0":
                        return npz["arr_0"]
                    return {k: npz[k] for k in keys}
            else:
                with np.load(fname, allow_pickle=False) as npz:
                    keys = list(npz.keys())
                    if len(keys) == 1 and keys[0] == "arr_0":
                        return npz["arr_0"]
                    return {k: npz[k] for k in keys}
        elif serializer == "npy":
            if self.read_mmap:
                return np.load(fname, mmap_mode="r", allow_pickle=False)
            else:
                return np.load(fname, allow_pickle=False)
        else:
            with gzip.open(fname, "rb") as gz:
                return pickle.load(gz)

    # ---- core ops ----
    def __contains__(self, key: Any) -> bool:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            if self._mem is not None and key in self._mem:
                return True
            if self._disk is not None:
                try:
                    return k in self._disk  # type: ignore
                except Exception:
                    return False
            return False

    def __getitem__(self, key: Any) -> Any:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            # memória
            if self._mem is not None and key in self._mem:
                val = self._mem[key]
                try:
                    self._mem.move_to_end(key)
                except Exception:
                    pass
                self._hits += 1
                return val

            # disco
            if self._disk is not None:
                try:
                    if k in self._disk:  # type: ignore
                        meta = self._disk[k]  # type: ignore
                    else:
                        self._misses += 1
                        raise KeyError(key)
                except Exception:
                    self._misses += 1
                    raise KeyError(key)

                if self._is_metadata_file(meta):
                    fname = os.path.join(self._disk_dir, meta["filename"])
                    if self.verify_checksum and "sha256" in meta:
                        try:
                            sha_now = _sha256_file(fname)
                            if sha_now != meta["sha256"]:
                                try:
                                    del self._disk[k]  # type: ignore
                                    try:
                                        self._disk.sync()  # type: ignore
                                    except Exception:
                                        pass
                                except Exception:
                                    pass
                                self._misses += 1
                                raise KeyError(key)
                        except Exception:
                            self._misses += 1
                            raise KeyError(key)
                    try:
                        val = self._load_value_from_file_meta(meta)
                    except Exception:
                        try:
                            del self._disk[k]  # type: ignore
                            try:
                                self._disk.sync()  # type: ignore
                            except Exception:
                                pass
                        except Exception:
                            pass
                        self._misses += 1
                        raise KeyError(key)
                else:
                    val = meta

                # promote to memory
                if self._mem is not None:
                    self._mem[key] = val
                    try:
                        self._mem.move_to_end(key)
                    except Exception:
                        pass
                    if self.max_entries is not None:
                        while len(self._mem) > self.max_entries:
                            try:
                                self._mem.popitem(last=False)
                                self._evictions += 1
                            except Exception:
                                break
                self._hits += 1
                return val

            self._misses += 1
            raise KeyError(key)

    def __setitem__(self, key: Any, value: Any) -> None:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            if self._mem is not None:
                self._mem[key] = value
                try:
                    self._mem.move_to_end(key)
                except Exception:
                    pass
                if self.max_entries is not None:
                    while len(self._mem) > self.max_entries:
                        try:
                            self._mem.popitem(last=False)
                            self._evictions += 1
                        except Exception:
                            break

            if self._disk is not None:
                try:
                    # se for um valor serializável para arquivo, grava arquivo e índice com metadata
                    if isinstance(value, (np.ndarray, list, tuple, dict)) or any(isinstance(value, t) for t in self.force_pickle_for_types):
                        filename, sha, serializer = self._save_value_to_file(value, k)
                        self._disk[k] = {"type": "file", "filename": filename, "sha256": sha, "serializer": serializer, "ver": FILE_FORMAT_VERSION}  # type: ignore
                    else:
                        self._disk[k] = value  # type: ignore
                except Exception:
                    try:
                        self._disk[k] = value  # type: ignore
                    except Exception:
                        pass
                try:
                    self._disk.sync()  # type: ignore
                except Exception:
                    pass

    def set_disk_only(self, key: Any, value: Any) -> None:
        """
        Grava apenas no backend de disco (quando disponível), sem tocar a camada de memória.

        Comportamento especial:
        - Se o backend resolvido usa shelve (self.backend em ('shelve','hybrid')), grava o objeto
          diretamente no shelf (mantendo compatibilidade com casos que esperam o objeto no índice).
        - Caso contrário (p.ex. diskcache), grava como arquivo (.npz/.npy/.pkl.gz) e salva metadata.
        """
        if self._disk is None:
            self.__setitem__(key, value)
            return
        k = _key_to_str(key)
        with self._lock:
            try:
                if self.backend in ("shelve", "hybrid"):
                    try:
                        self._disk[k] = value  # type: ignore
                        try:
                            self._disk.sync()  # type: ignore
                        except Exception:
                            pass
                        return
                    except Exception:
                        # fallback para arquivo
                        pass

                if isinstance(value, (np.ndarray, list, tuple, dict)) or any(isinstance(value, t) for t in self.force_pickle_for_types):
                    filename, sha, serializer = self._save_value_to_file(value, k)
                    self._disk[k] = {"type": "file", "filename": filename, "sha256": sha, "serializer": serializer, "ver": FILE_FORMAT_VERSION}  # type: ignore
                else:
                    self._disk[k] = value  # type: ignore
            except Exception:
                try:
                    self._disk[k] = value  # type: ignore
                except Exception:
                    pass
            try:
                self._disk.sync()  # type: ignore
            except Exception:
                pass

    def flush(self) -> None:
        with self._lock:
            if self._disk is not None:
                try:
                    self._disk.sync()  # type: ignore
                except Exception:
                    pass

    def _iter_disk_keys(self) -> Iterable[str]:
        if self._disk is None:
            return []
        try:
            if hasattr(self._disk, "iterkeys"):
                return list(self._disk.iterkeys())  # type: ignore
            else:
                return list(self._disk.keys())  # type: ignore
        except Exception:
            return []

    def keys(self) -> Iterable:
        with self._lock:
            logical_keys = []
            mem_keys = []
            if self._mem is not None:
                mem_keys = list(self._mem.keys())
                logical_keys.extend(mem_keys)
            if self._disk is not None:
                for dk in self._iter_disk_keys():
                    lk = _str_to_possible_tuple(dk)
                    if lk not in mem_keys:
                        logical_keys.append(lk)
            return logical_keys

    def clear_memory(self) -> None:
        with self._lock:
            if self._mem is not None:
                self._mem.clear()

    def clear_disk(self) -> None:
        with self._lock:
            if self._disk is not None:
                for k in list(self._iter_disk_keys()):
                    meta = None
                    try:
                        meta = self._disk.get(k)  # type: ignore
                    except Exception:
                        meta = None
                    if self._is_metadata_file(meta):
                        fname = os.path.join(self._disk_dir, meta["filename"])
                        try:
                            if os.path.exists(fname):
                                os.remove(fname)
                        except Exception:
                            pass
                    try:
                        del self._disk[k]  # type: ignore
                    except Exception:
                        pass
                try:
                    self._disk.sync()  # type: ignore
                except Exception:
                    pass

            if self._disk_dir and os.path.isdir(self._disk_dir):
                try:
                    for name in os.listdir(self._disk_dir):
                        if name.endswith(".npz") or name.endswith(".pkl.gz") or name.endswith(".npy"):
                            fpath = os.path.join(self._disk_dir, name)
                            try:
                                os.remove(fpath)
                            except Exception:
                                pass
                except Exception:
                    pass

    def compact(self, prune_missing_index: bool = True) -> Dict[str, int]:
        removed_orphans = 0
        removed_missing_index = 0
        kept = 0
        with self._lock:
            referenced = set()
            if self._disk is not None:
                for k in self._iter_disk_keys():
                    try:
                        meta = self._disk.get(k)  # type: ignore
                    except Exception:
                        meta = None
                    if self._is_metadata_file(meta):
                        referenced.add(meta["filename"])

                if prune_missing_index:
                    for k in list(self._iter_disk_keys()):
                        try:
                            meta = self._disk.get(k)  # type: ignore
                        except Exception:
                            meta = None
                        if self._is_metadata_file(meta):
                            fname = os.path.join(self._disk_dir, meta["filename"])
                            if not os.path.exists(fname):
                                try:
                                    del self._disk[k]  # type: ignore
                                    removed_missing_index += 1
                                except Exception:
                                    pass
                    try:
                        self._disk.sync()  # type: ignore
                    except Exception:
                        pass

            if self._disk_dir and os.path.isdir(self._disk_dir):
                try:
                    for name in os.listdir(self._disk_dir):
                        if not (name.endswith(".npz") or name.endswith(".pkl.gz") or name.endswith(".npy")):
                            continue
                        if name in referenced:
                            kept += 1
                            continue
                        fpath = os.path.join(self._disk_dir, name)
                        try:
                            os.remove(fpath)
                            removed_orphans += 1
                        except Exception:
                            pass
                except Exception:
                    pass

            index_entries = 0
            if self._disk is not None:
                try:
                    index_entries = len(self._disk)  # type: ignore
                except Exception:
                    index_entries = 0

        return {
            "orphans_removed": removed_orphans,
            "missing_index_removed": removed_missing_index,
            "files_kept": kept,
            "index_entries": index_entries,
        }

    def clear(self) -> None:
        self.clear_memory()
        self.clear_disk()

    def pop(self, key: Any, default: Any = None) -> Any:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            val = default
            # Tenta pegar da memória
            if self._mem is not None and key in self._mem:
                val = self._mem.pop(key)
            # Tenta pegar do disco antes de remover
            elif self._disk is not None and k in self._disk:  # type: ignore
                meta = None
                try:
                    meta = self._disk[k]  # type: ignore
                    # Se for arquivo, lê antes de apagar
                    if self._is_metadata_file(meta):
                        try:
                            val = self._load_value_from_file_meta(meta)
                        except Exception:
                            val = default
                    else:
                        val = meta
                except Exception:
                    val = default
                # Agora remove do índice e arquivo
                try:
                    del self._disk[k]  # type: ignore
                except Exception:
                    pass
                if self._is_metadata_file(meta):
                    fname = os.path.join(self._disk_dir, meta["filename"])
                    try:
                        if os.path.exists(fname):
                            os.remove(fname)
                    except Exception:
                        pass
                try:
                    self._disk.sync()  # type: ignore
                except Exception:
                    pass
            return val

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            try:
                if self in _REGISTERED_DISK_CACHES:
                    _REGISTERED_DISK_CACHES.discard(self)
            except Exception:
                pass
            if self._disk is not None:
                try:
                    self._disk.close()  # type: ignore
                except Exception:
                    pass

    def __len__(self) -> int:
        with self._lock:
            if self._disk is not None:
                try:
                    return len(self._disk)  # type: ignore
                except Exception:
                    pass
            if self._mem is not None:
                return len(self._mem)
            return 0

    def __repr__(self) -> str:
        return (
            f"<Cache backend={self.backend_requested} resolved={self.backend} "
            f"hits={self._hits} misses={self._misses} evictions={self._evictions} entries={len(self)}>"
        )

    def __enter__(self) -> "Cache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()