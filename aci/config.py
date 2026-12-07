from __future__ import annotations

import json
import os
import threading
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = ROOT / "config"
DATA_DIR = ROOT / "data"
LOG_DIR = ROOT / "logs"
_JSON_LOCK = threading.RLock()


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    """Atomically save JSON for local memory files.

    ACI writes ProfileMemory/ExperienceDB from API calls and watchdog actions.
    A temp-file + os.replace pattern prevents partially written JSON when a
    process is interrupted during save.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with _JSON_LOCK:
        with tmp.open("w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)


def load_settings() -> Dict[str, Any]:
    settings_path = CONFIG_DIR / "settings.json"
    if settings_path.exists():
        return load_json(settings_path, {})
    return load_json(CONFIG_DIR / "settings.example.json", {})


def load_model_dirs() -> List[str]:
    data = load_json(CONFIG_DIR / "model_dirs.json", {"model_dirs": []})
    return data.get("model_dirs", [])
