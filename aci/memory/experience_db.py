from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from aci.config import DATA_DIR, load_json, load_settings, save_json
from aci.models import RuntimeProfile

_EXPERIENCE_LOCK = threading.RLock()


class ExperienceDB:
    def __init__(self, path: Path | None = None):
        self.path = path or DATA_DIR / "experience_db.json"
        self.data: Dict[str, Any] = load_json(self.path, {"experiences": [], "latest_by_key": {}, "aggregates": {}, "runtime_events": []})

    def key(self, model_fingerprint: str, hardware_fingerprint: str, request_mode: str, profile_id: str) -> str:
        return f"{model_fingerprint}|{hardware_fingerprint}|{request_mode}|{profile_id}"

    def get_hint(self, model_fingerprint: str, hardware_fingerprint: str, request_mode: str, profile_id: str) -> Optional[Dict[str, Any]]:
        key = self.key(model_fingerprint, hardware_fingerprint, request_mode, profile_id)
        latest = self.data.get("latest_by_key", {}).get(key) or {}
        aggregate = self.data.get("aggregates", {}).get(key) or {}
        if not latest and not aggregate:
            return None
        out = dict(latest)
        out.update({f"aggregate_{k}": v for k, v in aggregate.items()})
        if "stability_score" in aggregate:
            out["stability_score"] = aggregate["stability_score"]
        return out

    def record(
        self,
        profile: RuntimeProfile,
        model_fingerprint: str,
        hardware_fingerprint: str,
        request_mode: str,
        status: str,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        with _EXPERIENCE_LOCK:
            event = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "model_fingerprint": model_fingerprint,
                "hardware_fingerprint": hardware_fingerprint,
                "request_mode": request_mode,
                "profile_id": profile.id,
                "profile": profile.to_dict(),
                "status": status,
                "metrics": _maybe_redact(metrics or {}),
            }
            key = self.key(model_fingerprint, hardware_fingerprint, request_mode, profile.id)
            self.data.setdefault("experiences", []).append(event)
            self.data.setdefault("latest_by_key", {})[key] = {
                "last_status": status,
                "tokens_per_second": _extract_tps(metrics or {}),
                "timestamp": event["timestamp"],
            }
            self._update_aggregate(key, status, metrics or {})
            self._compact()
            save_json(self.path, self.data)
            return event

    def record_runtime_event(self, profile: RuntimeProfile, event_type: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        with _EXPERIENCE_LOCK:
            event = {
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "event_type": event_type,
                "profile_id": profile.id,
                "model_id": profile.model_id,
                "payload": _maybe_redact(payload),
            }
            self.data.setdefault("runtime_events", []).append(event)
            self._compact()
            save_json(self.path, self.data)
            return event

    def to_dict(self) -> Dict[str, Any]:
        return self.data

    def _update_aggregate(self, key: str, status: str, metrics: Dict[str, Any]) -> None:
        aggs = self.data.setdefault("aggregates", {})
        agg = aggs.setdefault(key, {
            "success_count": 0,
            "failure_count": 0,
            "sample_count": 0,
            "avg_tokens_per_second": None,
            "last_good_timestamp": None,
            "last_failure_timestamp": None,
            "stability_score": 0.0,
        })
        agg["sample_count"] = int(agg.get("sample_count", 0)) + 1
        ok = status in {"prompt_passed", "success", "healthy", "stable", "ok"}
        now = datetime.now(timezone.utc).isoformat()
        if ok:
            agg["success_count"] = int(agg.get("success_count", 0)) + 1
            agg["last_good_timestamp"] = now
        else:
            agg["failure_count"] = int(agg.get("failure_count", 0)) + 1
            agg["last_failure_timestamp"] = now
        tps = _extract_tps(metrics)
        if tps is not None:
            old = agg.get("avg_tokens_per_second")
            if isinstance(old, (int, float)):
                agg["avg_tokens_per_second"] = round((float(old) + float(tps)) / 2.0, 4)
            else:
                agg["avg_tokens_per_second"] = round(float(tps), 4)
        total = max(1, int(agg.get("success_count", 0)) + int(agg.get("failure_count", 0)))
        agg["stability_score"] = round(int(agg.get("success_count", 0)) / total, 4)

    def _compact(self) -> None:
        cfg = load_settings().get("memory") or {}
        max_events = max(100, int(cfg.get("max_events", 2000)))
        self.data["experiences"] = list(self.data.get("experiences", []))[-max_events:]
        self.data["runtime_events"] = list(self.data.get("runtime_events", []))[-max_events:]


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


def _extract_tps(metrics: Dict[str, Any]) -> Optional[float]:
    for path in [
        ("prompt_test", "tokens_per_second"),
        ("prompt_benchmark", "tokens_per_second"),
        ("tokens_per_second",),
    ]:
        cur: Any = metrics
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur:
                cur = cur[key]
            else:
                ok = False
                break
        if ok and isinstance(cur, (int, float)):
            return float(cur)
    return None
