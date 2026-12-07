from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

from aci.config import DATA_DIR, load_json, load_settings, save_json
from aci.models import RuntimeProfile

_MEMORY_LOCK = threading.RLock()


class ProfileMemory:
    def __init__(self, path: Path | None = None):
        self.path = path or DATA_DIR / "profile_memory.json"
        self.data: Dict[str, Any] = load_json(self.path, {"models": {}, "events": []})

    def save(self) -> None:
        self._compact()
        save_json(self.path, self.data)

    def record_success(self, profile: RuntimeProfile, metrics: Dict[str, Any] | None = None) -> None:
        with _MEMORY_LOCK:
            model_entry = self.data.setdefault("models", {}).setdefault(profile.model_id, {})
            model_entry["last_stable_profile"] = profile.to_dict()
            model_entry.setdefault("successful_profiles", []).append(profile.to_dict())
            model_entry["successful_profiles"] = model_entry["successful_profiles"][-50:]
            self._event("success", profile, metrics or {})
            self.save()

    def record_failure(self, profile: RuntimeProfile, error_class: str, reason: str) -> None:
        with _MEMORY_LOCK:
            model_entry = self.data.setdefault("models", {}).setdefault(profile.model_id, {})
            model_entry.setdefault("failed_profiles", []).append({
                "profile": profile.to_dict(),
                "error_class": error_class,
                "reason": reason,
                "timestamp": _now(),
            })
            model_entry["failed_profiles"] = model_entry["failed_profiles"][-100:]
            self._event("failure", profile, {"error_class": error_class, "reason": reason})
            self.save()

    def record_benchmark(self, profile: RuntimeProfile, result: Dict[str, Any]) -> None:
        with _MEMORY_LOCK:
            model_entry = self.data.setdefault("models", {}).setdefault(profile.model_id, {})
            model_entry.setdefault("benchmarks", []).append({
                "profile": profile.to_dict(),
                "result": _maybe_redact(result),
                "timestamp": _now(),
            })
            model_entry["benchmarks"] = model_entry["benchmarks"][-200:]
            self._event("benchmark", profile, _maybe_redact(result))
            self.save()

    def get_last_stable(self, model_id: str) -> Dict[str, Any] | None:
        return self.data.get("models", {}).get(model_id, {}).get("last_stable_profile")

    def to_dict(self) -> Dict[str, Any]:
        return self.data

    def _event(self, event_type: str, profile: RuntimeProfile, payload: Dict[str, Any]) -> None:
        self.data.setdefault("events", []).append({
            "type": event_type,
            "timestamp": _now(),
            "profile_id": profile.id,
            "model_id": profile.model_id,
            "payload": payload,
        })

    def _compact(self) -> None:
        memory_cfg = (load_settings().get("memory") or {})
        max_events = int(memory_cfg.get("max_events", 2000))
        max_events = max(100, max_events)
        self.data["events"] = list(self.data.get("events", []))[-max_events:]


def _maybe_redact(data: Dict[str, Any]) -> Dict[str, Any]:
    cfg = (load_settings().get("memory") or {})
    store_prompts = bool(cfg.get("store_prompts", False))
    store_raw = bool(cfg.get("store_raw_responses", False))
    if store_prompts and store_raw:
        return data

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                kl = str(k).lower()
                if not store_prompts and kl in {"prompt", "messages"}:
                    out[k] = "[redacted]"
                elif not store_raw and kl in {"raw", "response_text", "content", "reasoning_content"}:
                    out[k] = "[redacted]"
                else:
                    out[k] = scrub(v)
            return out
        if isinstance(value, list):
            return [scrub(v) for v in value]
        return value

    return scrub(data)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()
