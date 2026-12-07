from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from aci.config import DATA_DIR, load_json, load_settings, save_json
from aci.models import RuntimeProfile

_SESSION_EXPERIENCE_LOCK = threading.RLock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cfg() -> Dict[str, Any]:
    try:
        return dict((load_settings().get("workload_sessions") or {}).get("session_learning", {}) or {})
    except Exception:
        return {}


def session_learning_enabled() -> bool:
    return bool(_cfg().get("enabled", True))


def _max_events() -> int:
    try:
        return max(100, min(int(_cfg().get("max_events", 2000)), 20000))
    except Exception:
        return 2000


def _success_status(status: str) -> bool:
    return str(status or "").lower() in {"success", "ok", "healthy", "prompt_passed", "canary_passed", "stable", "valid", "valid_with_warning"}


def _warning_status(status: str, metrics: Dict[str, Any]) -> bool:
    text = str(status or "").lower()
    if "warning" in text or text in {"low_vram", "valid_with_warning"}:
        return True
    hw = metrics.get("health_window") or metrics.get("window_summary") or {}
    if isinstance(hw, dict) and int(hw.get("low_vram_count", 0) or 0) > 0:
        return True
    hc = metrics.get("hot_control") or metrics.get("hot_control_after_start") or {}
    if isinstance(hc, dict) and (hc.get("state") or {}).get("active"):
        return True
    return False


def _extract_tps(metrics: Dict[str, Any]) -> Optional[float]:
    for path in [
        ("prompt_test", "tokens_per_second"),
        ("prompt_benchmark", "tokens_per_second"),
        ("benchmark", "prompt_test", "tokens_per_second"),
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


def _redact_metrics(data: Dict[str, Any]) -> Dict[str, Any]:
    # Keep learning useful but safe: do not store prompts/raw content unless memory settings allow it.
    cfg = (load_settings().get("memory") or {})
    store_prompts = bool(cfg.get("store_prompts", False))
    store_raw = bool(cfg.get("store_raw_responses", False))

    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                kl = str(k).lower()
                if not store_prompts and kl in {"prompt", "messages"}:
                    out[k] = "[redacted]"
                elif not store_raw and kl in {"raw", "response_text", "content", "reasoning_content"}:
                    out[k] = "[redacted]"
                elif kl in {"powershell", "args", "model_path", "llama_server", "log_file"}:
                    out[k] = "[redacted]"
                else:
                    out[k] = scrub(v)
            return out
        if isinstance(value, list):
            return [scrub(v) for v in value]
        return value

    return scrub(data)


class SessionExperienceDB:
    """Local learning memory for Workload Sessions.

    It links a session to model/hardware/profile outcomes so the Session
    Autopilot can prefer sessions that were actually stable on this machine and
    this model instead of relying only on prompt heuristics.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or DATA_DIR / "session_experience_db.json"
        self.data: Dict[str, Any] = load_json(self.path, {"version": 1, "events": [], "aggregates": {}, "session_totals": {}})
        self.data.setdefault("version", 1)
        self.data.setdefault("events", [])
        self.data.setdefault("aggregates", {})
        self.data.setdefault("session_totals", {})

    def key(self, session_id: str, model_id: str = "*", hardware_fingerprint: str = "*") -> str:
        return f"{session_id or 'stable_production'}|{model_id or '*'}|{hardware_fingerprint or '*'}"

    def record(
        self,
        session_id: str,
        status: str,
        metrics: Optional[Dict[str, Any]] = None,
        *,
        model_id: str = "*",
        model_fingerprint: str = "*",
        hardware_fingerprint: str = "*",
        profile: Optional[RuntimeProfile] = None,
        source: str = "api",
    ) -> Dict[str, Any]:
        if not session_learning_enabled():
            return {"ok": False, "disabled": True}
        metrics = metrics or {}
        with _SESSION_EXPERIENCE_LOCK:
            event = {
                "timestamp": _now(),
                "type": "session_experience_recorded",
                "session_id": str(session_id or "stable_production"),
                "model_id": str(model_id or "*"),
                "model_fingerprint": str(model_fingerprint or "*"),
                "hardware_fingerprint": str(hardware_fingerprint or "*"),
                "profile_id": getattr(profile, "id", None),
                "status": str(status or "unknown"),
                "source": str(source or "api"),
                "tokens_per_second": _extract_tps(metrics),
                "warning": _warning_status(str(status or ""), metrics),
                "metrics": _redact_metrics(metrics),
            }
            self.data.setdefault("events", []).append(event)
            self._update_aggregate(event)
            self._compact()
            save_json(self.path, self.data)
            return event

    def _update_aggregate(self, event: Dict[str, Any]) -> None:
        key = self.key(event.get("session_id"), event.get("model_id"), event.get("hardware_fingerprint"))
        for agg_key in [key, self.key(event.get("session_id"), event.get("model_id"), "*"), self.key(event.get("session_id"), "*", "*")]:
            agg = self.data.setdefault("aggregates", {}).setdefault(agg_key, self._empty_aggregate(agg_key, event))
            self._apply_event(agg, event)
        total = self.data.setdefault("session_totals", {}).setdefault(event.get("session_id"), self._empty_aggregate(event.get("session_id"), event))
        self._apply_event(total, event)

    def _empty_aggregate(self, key: str, event: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "key": key,
            "session_id": event.get("session_id"),
            "model_id": event.get("model_id"),
            "hardware_fingerprint": event.get("hardware_fingerprint"),
            "sample_count": 0,
            "success_count": 0,
            "failure_count": 0,
            "warning_count": 0,
            "hot_control_count": 0,
            "recovery_count": 0,
            "avg_tokens_per_second": None,
            "last_status": None,
            "last_event_at": None,
            "quality_score": 0.0,
        }

    def _apply_event(self, agg: Dict[str, Any], event: Dict[str, Any]) -> None:
        agg["sample_count"] = int(agg.get("sample_count", 0) or 0) + 1
        if _success_status(event.get("status")):
            agg["success_count"] = int(agg.get("success_count", 0) or 0) + 1
        else:
            agg["failure_count"] = int(agg.get("failure_count", 0) or 0) + 1
        if event.get("warning"):
            agg["warning_count"] = int(agg.get("warning_count", 0) or 0) + 1
        status = str(event.get("status") or "").lower()
        if "hot_control" in str(event.get("metrics") or "").lower():
            agg["hot_control_count"] = int(agg.get("hot_control_count", 0) or 0) + 1
        if "recovery" in status or "recovery" in str(event.get("source") or "").lower():
            agg["recovery_count"] = int(agg.get("recovery_count", 0) or 0) + 1
        tps = event.get("tokens_per_second")
        if isinstance(tps, (int, float)):
            old = agg.get("avg_tokens_per_second")
            agg["avg_tokens_per_second"] = round((float(old) + float(tps)) / 2.0, 4) if isinstance(old, (int, float)) else round(float(tps), 4)
        agg["last_status"] = event.get("status")
        agg["last_event_at"] = event.get("timestamp")
        self._recompute_quality(agg)

    def _recompute_quality(self, agg: Dict[str, Any]) -> None:
        total = max(1, int(agg.get("sample_count", 0) or 0))
        success_rate = int(agg.get("success_count", 0) or 0) / total
        warning_penalty = min(0.25, 0.05 * int(agg.get("warning_count", 0) or 0))
        failure_penalty = min(0.35, 0.08 * int(agg.get("failure_count", 0) or 0))
        confidence_bonus = min(0.12, 0.02 * total)
        agg["success_rate"] = round(success_rate, 4)
        agg["quality_score"] = round(max(0.0, min(1.0, success_rate - warning_penalty - failure_penalty + confidence_bonus)), 4)

    def _compact(self) -> None:
        self.data["events"] = list(self.data.get("events", []))[-_max_events():]

    def learning_context(self, model_id: str = "*", hardware_fingerprint: str = "*") -> Dict[str, Any]:
        return {
            "enabled": session_learning_enabled(),
            "model_id": model_id or "*",
            "hardware_fingerprint": hardware_fingerprint or "*",
            "aggregates": self.data.get("aggregates", {}),
            "session_totals": self.data.get("session_totals", {}),
        }

    def hint_for(self, session_id: str, model_id: str = "*", hardware_fingerprint: str = "*") -> Optional[Dict[str, Any]]:
        for key in [self.key(session_id, model_id, hardware_fingerprint), self.key(session_id, model_id, "*"), self.key(session_id, "*", "*")]:
            hint = self.data.get("aggregates", {}).get(key)
            if hint:
                return dict(hint)
        return None

    def matrix(self) -> Dict[str, Any]:
        rows = []
        for key, agg in sorted((self.data.get("aggregates") or {}).items()):
            if "|*|*" in key:
                continue
            rows.append(dict(agg))
        rows.sort(key=lambda r: (str(r.get("model_id")), -float(r.get("quality_score") or 0), str(r.get("session_id"))))
        return {"ok": True, "rows": rows, "count": len(rows), "generated_at": _now()}

    def analytics(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "enabled": session_learning_enabled(),
            "session_totals": self.data.get("session_totals", {}),
            "event_count": len(self.data.get("events", [])),
            "recent_events": list(self.data.get("events", []))[-50:],
        }

    def events(self, limit: int = 100) -> list[Dict[str, Any]]:
        return list(self.data.get("events", []))[-max(1, min(int(limit), 1000)):]

    def to_dict(self) -> Dict[str, Any]:
        return self.data
