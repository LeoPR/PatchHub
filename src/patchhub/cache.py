"""
Cache minimalista com backends:
- 'memory'  : LRU opcional em memória (OrderedDict)
- 'shelve'  : persistente em disco via stdlib shelve (pickle)
- 'hybrid'  : memória (LRU) + disco (write-through)

Interface dict-like suficiente para integrar no QuantizedDataset sem mudar a lógica:
    __contains__, __getitem__, __setitem__, keys, clear, close, __len__

Adição mínima: registro global de caches com disco e fechamento automático via atexit.
Também inclui set_disk_only(key, value) para gravar apenas no disco sem tocar a memória.
"""
from __future__ import annotations

import atexit
import os
import threading
import shelve
import pickle
import weakref
from collections import OrderedDict
from typing import Any, Iterable, List, Optional


# Registro fraco de caches com backend de disco para fechamento automático ao sair
_REGISTERED_DISK_CACHES: "weakref.WeakSet[Cache]" = weakref.WeakSet()


def _close_all_disk_caches() -> None:
    """
    Fecha (close) todos os caches registrados com backend de disco.
    Chamado automaticamente via atexit.register.
    """
    # fazemos uma cópia da lista para evitar mutações durante iteração
    for c in list(_REGISTERED_DISK_CACHES):
        try:
            c.close()
        except Exception:
            pass


# Registrar o fechador automático no final do processo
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


class Cache:
    """
    Cache dict-like.

    Args:
      backend: 'memory' | 'shelve' | 'hybrid'
      path: caminho base (sem extensão) quando backend usa disco ('shelve'|'hybrid').
            Diretórios serão criados se necessário.
      max_entries: para backends com memória (memory/hybrid), máximo de entradas mantidas em RAM (LRU).
                   None -> ilimitado.
    """
    def __init__(self, backend: str = "memory", path: Optional[str] = None, max_entries: Optional[int] = None):
        backend = str(backend).lower()
        if backend not in ("memory", "shelve", "hybrid"):
            raise ValueError(f"Unknown backend: {backend}")
        self.backend = backend
        self.max_entries = max_entries if (max_entries is None or max_entries > 0) else None

        self._lock = threading.RLock()
        self._closed = False

        self._mem: Optional[OrderedDict] = None
        self._disk = None
        self._disk_path: Optional[str] = None

        if self.backend in ("memory", "hybrid"):
            self._mem = OrderedDict()

        if self.backend in ("shelve", "hybrid"):
            if not path:
                raise ValueError("path is required for 'shelve' or 'hybrid' backend")
            # Use path as shelf base (shelve will add extension)
            self._disk_path = os.path.abspath(path)
            os.makedirs(os.path.dirname(self._disk_path) or ".", exist_ok=True)
            # writeback=False para comportamento de memória previsível
            self._disk = shelve.open(self._disk_path, writeback=False)
            # registra este cache para fechamento automático ao sair
            try:
                _REGISTERED_DISK_CACHES.add(self)
            except Exception:
                # se registro falhar, não é crítico para funcionalidade do cache
                pass

    # --------------------- Core ops --------------------- #
    def __contains__(self, key: Any) -> bool:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            # memória primeiro
            if self._mem is not None and key in self._mem:
                return True
            # disco (se houver)
            if self._disk is not None:
                return k in self._disk
            return False

    def __getitem__(self, key: Any) -> Any:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            # tenta memória
            if self._mem is not None and key in self._mem:
                val = self._mem[key]
                # LRU: move para o final
                try:
                    self._mem.move_to_end(key)
                except Exception:
                    pass
                return val

            # tenta disco
            if self._disk is not None and k in self._disk:
                val = self._disk[k]
                # promove para memória (se houver)
                if self._mem is not None:
                    self._mem[key] = val
                    try:
                        self._mem.move_to_end(key)
                    except Exception:
                        pass
                    # aplica LRU
                    if self.max_entries is not None:
                        while len(self._mem) > self.max_entries:
                            self._mem.popitem(last=False)
                return val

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
                if self.max_entries is not None:
                    while len(self._mem) > self.max_entries:
                        self._mem.popitem(last=False)

            # write-through em disco (se houver)
            if self._disk is not None:
                self._disk[k] = value
                try:
                    self._disk.sync()
                except Exception:
                    pass

    def set_disk_only(self, key: Any, value: Any) -> None:
        """
        Grava apenas no backend de disco (quando disponível), sem tocar a camada de memória.
        Útil para quando queremos armazenar uma representação 'disk-safe' enquanto mantemos o objeto
        original em memória.
        """
        if self._disk is None:
            # sem disco, fallback para comportamento normal
            self.__setitem__(key, value)
            return
        k = _key_to_str(key)
        with self._lock:
            # grava somente no disco
            self._disk[k] = value
            try:
                self._disk.sync()
            except Exception:
                pass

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
                    # evita duplicar chaves que já estão em memória
                    if lk not in mem_keys:
                        logical_keys.append(lk)
            return logical_keys

    def clear(self) -> None:
        with self._lock:
            if self._mem is not None:
                self._mem.clear()
            if self._disk is not None:
                for k in list(self._disk.keys()):
                    try:
                        del self._disk[k]
                    except Exception:
                        pass
                try:
                    self._disk.sync()
                except Exception:
                    pass

    def pop(self, key: Any, default: Any = None) -> Any:
        k = _key_to_str(key) if self._disk is not None else key
        with self._lock:
            val = default
            if self._mem is not None and key in self._mem:
                val = self._mem.pop(key)
            if self._disk is not None:
                if k in self._disk:
                    val = self._disk.pop(k)
                    try:
                        self._disk.sync()
                    except Exception:
                        pass
            return val

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            # remove do registro (se presente)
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
        return f"<Cache backend={self.backend} entries={len(self)}>"

    def __enter__(self) -> "Cache":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()