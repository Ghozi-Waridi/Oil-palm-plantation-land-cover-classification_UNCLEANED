"""Muat modul penelitian berdasarkan path, tanpa meninggalkan impor global."""

import importlib.util
import sys
import threading
from pathlib import Path
from types import ModuleType

SOURCE_LOCK = threading.RLock()


def load_source(path: Path, dependencies: dict[str, Path] | None = None) -> ModuleType:
    path = Path(path)
    with SOURCE_LOCK:
        old_path = sys.path[:]
        aliases = dependencies or {}
        previous = {name: sys.modules.get(name) for name in aliases}
        try:
            for name, dependency in aliases.items():
                sys.modules[name] = load_source(dependency)
            spec = importlib.util.spec_from_file_location(f"_sawit_{path.stem}", path)
            if spec is None or spec.loader is None:
                raise ImportError("Modul penelitian tidak dapat dimuat")
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        finally:
            sys.path[:] = old_path
            for name, module in previous.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
