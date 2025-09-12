"""
Cache minimalista com backends:
- 'memory'  : LRU opcional em memória (OrderedDict)
- 'shelve'  : índice em shelve + arquivos em disco para arrays (.npz)
- 'hybrid'  : memória (LRU) + disco (index shelve + arquivos .npz)

Objetivo desta versão: gravar numpy.ndarray como arquivos .npz compactados para reduzir
o tamanho no disco e evitar pickling de grandes arrays dentro do shelve.
Mantém APIs: __getitem__, __setitem__, set_disk_only, flush, clear_memory, clear_disk, get_metrics, close, etc.
"""
from __future__ import annotations

import atexit
import hashlib
import os
import threading
import shelve
import pickle
import weakref
from collections import OrderedDict
from typing import Any, Iterable, Optional, Dict

import numpy as np

# Valor padrão para número máximo de entradas mantidas em memória (LRU).
DEFAULT_MAX_ENTRIES = 1024

# Registro fraco de caches com backend de disco para fechamento automático ao sair
_REGISTERED_DISK_CACHES: "weakref.WeakSet[Cache]" = weakref.WeakSet()


def _close_all_disk_caches() -> None:
    """
    Fecha (close) todos os caches registrados com backend de disco.
    Chamado automaticamente via atexit.register.
    """
    for c in list(_REGISTERED_DISK_CACHES):
        try:
            c.close()
        except Exception:
            pass


atexit.register(_close_all_disk_caches)


def _key_to_str(key: Any) -> str:
    """
    Converte uma chave (possivelmente tuple) para string estável.
    - (str,int) -> "str:int"
    - str -> str
    - fallback: pickle.hex para objetos arbitrários (determinístico por processo)
    """
    if isinstance(key, str):
        return key
    if isinstance(key, tuple) and len(key) == 2 and isinstance(key[0], str) and isinstance(key[1], int):
        return f"{key[0]}:{key[1]}"
    try:
        return "pkl:" + pickle.dumps(key).hex()
    except Exception:
        return "repr:" + repr(key)


def _str_to_possible_tuple(key_str: str) -> Any:
    """
    Tenta reconstituir uma chave lógica (ops_sig:str, idx:int) a partir de uma string "ops_sig:idx".
    Se não for possível, devolve a própria string.
    Heurística: ops_sig é SHA1 (40 hex chars) e idx é int.
    """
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
    """
    Gera nome de arquivo seguro para um key_str usando sha1.
    """
    h = hashlib.sha1(key_str.encode("utf-8")).hexdigest()
    return f"{h}.npz"


class Cache:
    """
    Cache dict-like.

    Args:
      backend: 'memory' | 'shelve' | 'hybrid'
      path: caminho base (sem extensão) quando backend usa disco ('shelve'|'hybrid').
            Diretórios serão criados se necessário.
      max_entries: para backends com memória (memory/hybrid), máximo de entradas mantidas em RAM (LRU).
                   None -> usa DEFAULT_MAX_ENTRIES.
    """

    def __init__(self, backend: str = "memory", path: Optional[str] = None, max_entries: Optional[int] = None):
        backend = str(backend).lower()
        if backend not in ("memory", "shelve", "hybrid"):
            raise ValueError(f"Unknown backend: {backend}")
        self.backend = backend

        # Se usuário não forneceu max_entries, usamos um padrão seguro.
        if max_entries is None:
            self.max_entries = DEFAULT_MAX_ENTRIES
        else:
            self.max_entries = max_entries if (max_entries is None or max_entries > 0) else None

        self._lock = threading.RLock()
        self._closed = False

        self._mem: Optional[OrderedDict] = None
        self._disk = None  # shelve index that contains metadata (not large arrays)
        self._disk_path: Optional[str] = None
        self._disk_dir: Optional[str] = None  # directory where .npz files are stored

        # Métricas básicas
        self._hits: int = 0
        self._misses: int = 0
        self._evictions: int = 0

        if self.backend in ("memory", "hybrid"):
            self._mem = OrderedDict()

        if self.backend in ("shelve", "hybrid"):
            if not path:
                raise ValueError("path is required for 'shelve' or 'hybrid' backend")
            # Use path as shelf base (shelve will add extension), and create a parallel files dir
            self._disk_path = os.path.abspath(path)
            os.makedirs(os.path.dirname(self._disk_path) or ".", exist_ok=True)
            # Open shelf index (it will store small metadata dicts; large arrays saved as files)
            self._disk = shelve.open(self._disk_path, writeback=False)
            # files directory
            self._disk_dir = self._disk_path + "_files"
            os.makedirs(self._disk_dir, exist_ok=True)
            try:
                _REGISTERED_DISK_CACHES.add(self)
            except Exception:
                pass

    # --------------------- Métricas / utilitários --------------------- #
    def get_metrics(self) -> Dict[str, int]:
        """
        Retorna um dicionário com as métricas atuais:
        { "hits": int, "misses": int, "evictions": int, "mem_size": int, "disk_size": int_or_none }
        """
        with self._lock:
            mem_size = len(self._mem) if self._mem is not None else 0
            disk_size = None
            if self._disk is not None:
                try:
                    disk_size = len(self._disk)
                except Exception:
                    disk_size = None
            return {
                "hits": int(self._hits),
                "misses": int(self._misses),
                "evictions": int(self._evictions),
                "mem_size": mem_size,
                "disk_size": disk_size if disk_size is not None else -1,
            }

    # --------------------- Helpers disco (.npz) --------------------- #
    def _disk_file_path(self, key_str: str) -> Optional[str]:
        if not self._disk_dir:
            return None
        return os.path.join(self._disk_dir, _filename_for_key_str(key_str))

    def _is_metadata_file(self, meta: Any) -> bool:
        return isinstance(meta, dict) and meta.get("type") == "file" and "filename" in meta

    # --------------------- Core ops --------------------- #
    def __contains__(self, key: Any) -> bool:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            if self._mem is not None and key in self._mem:
                return True
            if self._disk is not None:
                return k in self._disk
            return False

    def __getitem__(self, key: Any) -> Any:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            # memória primeiro
            if self._mem is not None and key in self._mem:
                val = self._mem[key]
                try:
                    self._mem.move_to_end(key)
                except Exception:
                    pass
                self._hits += 1
                return val

            # disco
            if self._disk is not None and k in self._disk:
                meta = self._disk[k]
                # novo formato: metadata dict apontando para arquivo
                if self._is_metadata_file(meta):
                    fname = os.path.join(self._disk_dir, meta["filename"])
                    try:
                        with np.load(fname) as npz:
                            # single array saved uses key 'arr_0'
                            arr = npz["arr_0"]
                    except Exception as e:
                        # fallback: se algo deu errado, tentamos devolver a entry bruta (legacy)
                        val = meta.get("fallback") if isinstance(meta, dict) else meta
                        self._hits += 1
                        if self._mem is not None:
                            self._mem[key] = val
                        return val
                    val = arr
                else:
                    # legacy: shelf may contain the object itself (pickle); return as-is
                    val = meta

                # promove para memória (se houver)
                if self._mem is not None:
                    self._mem[key] = val
                    try:
                        self._mem.move_to_end(key)
                    except Exception:
                        pass
                    # aplica LRU e conta evictions
                    if self.max_entries is not None:
                        while len(self._mem) > self.max_entries:
                            try:
                                self._mem.popitem(last=False)
                                self._evictions += 1
                            except Exception:
                                break
                self._hits += 1
                return val

            # não encontrado
            self._misses += 1
            raise KeyError(key)

    def __setitem__(self, key: Any, value: Any) -> None:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            # grava em memória (se houver)
            if self._mem is not None:
                self._mem[key] = value
                try:
                    self._mem.move_to_end(key)
                except Exception:
                    pass
                # aplica LRU e conta evictions
                if self.max_entries is not None:
                    while len(self._mem) > self.max_entries:
                        try:
                            self._mem.popitem(last=False)
                            self._evictions += 1
                        except Exception:
                            break

            # write-through em disco (se houver)
            if self._disk is not None:
                # Se for numpy.ndarray, gravamos em arquivo .npz separado (compactado)
                try:
                    if isinstance(value, np.ndarray):
                        key_str = k if isinstance(k, str) else _key_to_str(key)
                        target = self._disk_file_path(key_str)
                        if not target:
                            # fallback: store in shelf directly
                            self._disk[k] = value
                        else:
                            tmp = target + ".tmp"
                            # atomic write: salvar em tmp e renomear
                            try:
                                # np.savez_compressed salva arrays com chaves arr_0, arr_1...
                                np.savez_compressed(tmp, value)
                                os.replace(tmp, target)
                                self._disk[k] = {"type": "file", "filename": os.path.basename(target)}
                            finally:
                                if os.path.exists(tmp):
                                    try:
                                        os.remove(tmp)
                                    except Exception:
                                        pass
                    else:
                        # fallback: store object in shelf (legacy behavior)
                        self._disk[k] = value
                except Exception:
                    # se qualquer erro ao tentar serializar como arquivo, fallback para shelve
                    try:
                        self._disk[k] = value
                    except Exception:
                        pass
                try:
                    self._disk.sync()
                except Exception:
                    pass

    def set_disk_only(self, key: Any, value: Any) -> None:
        """
        Grava apenas no backend de disco (quando disponível), sem tocar a camada de memória.
        Use o mesmo formato: arrays -> arquivos .npz; outros -> shelve diretamente.
        """
        if self._disk is None:
            self.__setitem__(key, value)
            return
        k = _key_to_str(key)
        with self._lock:
            try:
                if isinstance(value, np.ndarray):
                    target = self._disk_file_path(k)
                    if target:
                        tmp = target + ".tmp"
                        try:
                            np.savez_compressed(tmp, value)
                            os.replace(tmp, target)
                            self._disk[k] = {"type": "file", "filename": os.path.basename(target)}
                        finally:
                            if os.path.exists(tmp):
                                try:
                                    os.remove(tmp)
                                except Exception:
                                    pass
                    else:
                        self._disk[k] = value
                else:
                    self._disk[k] = value
            except Exception:
                try:
                    self._disk[k] = value
                except Exception:
                    pass
            try:
                self._disk.sync()
            except Exception:
                pass

    def flush(self) -> None:
        """
        Força sincronização do backend de disco (se presente).
        """
        with self._lock:
            if self._disk is not None:
                try:
                    self._disk.sync()
                except Exception:
                    pass
            # não há fsync explícito para arquivos .npz, mas escrever com os.replace finaliza gravação.

    def get(self, key: Any, default: Any = None) -> Any:
        try:
            return self[key]
        except Exception:
            return default

    def keys(self) -> Iterable:
        """
        Retorna chaves lógicas:
        - Se houver memória: começa pelas chaves da memória (originais, tipicamente tuplas).
        - Se houver disco: inclui chaves do disco convertidas de volta para forma lógica quando possível.
        """
        with self._lock:
            logical_keys = []
            mem_keys = []
            if self._mem is not None:
                mem_keys = list(self._mem.keys())
                logical_keys.extend(mem_keys)

            if self._disk is not None:
                for dk in list(self._disk.keys()):
                    lk = _str_to_possible_tuple(dk)
                    if lk not in mem_keys:
                        logical_keys.append(lk)
            return logical_keys

    def clear_memory(self) -> None:
        """
        Limpa apenas a camada em memória (LRU), sem tocar o disco.
        """
        with self._lock:
            if self._mem is not None:
                self._mem.clear()

    def clear_disk(self) -> None:
        """
        Limpa apenas o backend em disco: remove arquivos .npz associados e limpa o índice shelve.
        """
        with self._lock:
            if self._disk is not None:
                # apagar files referenciados
                for k in list(self._disk.keys()):
                    meta = self._disk.get(k)
                    if self._is_metadata_file(meta):
                        fname = os.path.join(self._disk_dir, meta["filename"])
                        try:
                            if os.path.exists(fname):
                                os.remove(fname)
                        except Exception:
                            pass
                    try:
                        del self._disk[k]
                    except Exception:
                        pass
                try:
                    self._disk.sync()
                except Exception:
                    pass

    def clear(self) -> None:
        """
        Limpa memória e disco.
        """
        self.clear_memory()
        self.clear_disk()

    def pop(self, key: Any, default: Any = None) -> Any:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            val = default
            if self._mem is not None and key in self._mem:
                val = self._mem.pop(key)
            if self._disk is not None:
                if k in self._disk:
                    meta = self._disk.pop(k)
                    # se era um arquivo, removemos também
                    if self._is_metadata_file(meta):
                        fname = os.path.join(self._disk_dir, meta["filename"])
                        try:
                            if os.path.exists(fname):
                                os.remove(fname)
                        except Exception:
                            pass
                    try:
                        self._disk.sync()
                    except Exception:
                        pass
                    # se meta contiver o objeto (legacy), devolvemos; caso contrário None
                    if not self._is_metadata_file(meta):
                        val = meta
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
                    self._disk.close()
                except Exception:
                    pass

    # Conveniências
    def __len__(self) -> int:
        with self._lock:
            if self._disk is not None:
                try:
                    return len(self._disk)
                except Exception:
                    pass
            if self._mem is not None:
                return len(self._mem)
            return 0

    def __repr__(self) -> str:
        return f"<Cache backend={self.backend} hits={self._hits} misses={self._misses} evictions={self._evictions} entries={len(self)}>"

    def __enter__(self) -> "Cache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()