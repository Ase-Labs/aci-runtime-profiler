from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from aci.config import DATA_DIR, save_json
from aci.memory.profile_memory import ProfileMemory


class RollbackManager:
    def __init__(self, memory: ProfileMemory | None = None):
        self.memory = memory or ProfileMemory()
        self.rollback_dir = DATA_DIR / "rollback"
        self.rollback_dir.mkdir(parents=True, exist_ok=True)

    def snapshot_profile(self, profile: Dict[str, Any]) -> str:
        safe_id = profile.get("id", "profile").replace("/", "_").replace("\\", "_")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = self.rollback_dir / f"{safe_id}_{stamp}.json"
        save_json(path, profile)
        return str(path)

    def last_stable(self, model_id: str) -> Dict[str, Any] | None:
        return self.memory.get_last_stable(model_id)
