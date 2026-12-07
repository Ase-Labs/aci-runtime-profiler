from __future__ import annotations

import threading
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

from aci.models import ModelObject
from aci.scanner.gguf_scanner import GGUFScanner


class ModelIndex:
    """Small mtime-based model scan cache.

    Large model folders can contain many files; API calls should not rescan the
    tree on every request. The cache invalidates when directory mtimes change or
    when rescan(force=True) is requested.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._signature: Tuple[Tuple[str, float], ...] = ()
        self._models: List[ModelObject] = []

    def scan(self, model_dirs: Iterable[str], force: bool = False) -> List[ModelObject]:
        dirs = [str(d) for d in model_dirs if d]
        sig = self._signature_for(dirs)
        with self._lock:
            if force or sig != self._signature:
                self._models = GGUFScanner(dirs).scan()
                self._signature = sig
            return list(self._models)

    def clear(self) -> None:
        with self._lock:
            self._signature = ()
            self._models = []

    def status(self) -> Dict[str, object]:
        with self._lock:
            return {"cached_models": len(self._models), "signature": list(self._signature)}

    def _signature_for(self, dirs: List[str]) -> Tuple[Tuple[str, float], ...]:
        out = []
        for raw in dirs:
            path = Path(raw).expanduser()
            try:
                mtime = path.stat().st_mtime if path.exists() else 0.0
            except OSError:
                mtime = 0.0
            out.append((str(path), float(mtime)))
        return tuple(sorted(out))
