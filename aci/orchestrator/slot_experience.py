from __future__ import annotations

import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from aci.config import DATA_DIR, load_json, load_settings, save_json

_SLOT_EXPERIENCE_LOCK = threading.RLock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _cfg() -> Dict[str, Any]:
    try:
        return dict((load_settings().get("orchestrator") or {}).get("slot_experience", {}) or {})
    except Exception:
        return {}


def slot_experience_enabled() -> bool:
    return bool(_cfg().get("enabled", True))


def _max_events() -> int:
    try:
        return max(100, min(int(_cfg().get("max_events", 3000)), 50000))
    except Exception:
        return 3000


def _quality_decay_days() -> int:
    try:
        return max(0, min(int(_cfg().get("quality_decay_days", 30)), 3650))
    except Exception:
        return 30


def _parse_ts(value: Any) -> Optional[datetime]:
    if not value:
        return None
    try:
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except Exception:
        return None


def _age_days(value: Any) -> Optional[float]:
    dt = _parse_ts(value)
    if not dt:
        return None
    return max(0.0, (datetime.now(timezone.utc) - dt).total_seconds() / 86400.0)


def _success_status(status: str) -> bool:
    return str(status or "").lower() in {
        "success",
        "ok",
        "healthy",
        "prompt_passed",
        "canary_passed",
        "stable",
        "valid",
        "valid_with_warning",
    }


def _warning_status(status: str, metrics: Dict[str, Any]) -> bool:
    text = str(status or "").lower()
    if "warning" in text or text in {"low_vram", "valid_with_warning"}:
        return True
    hw = metrics.get("health_window") or metrics.get("window_summary") or {}
    if isinstance(hw, dict) and int(hw.get("low_vram_count", 0) or 0) > 0:
        return True
    hc = metrics.get("hot_control") or metrics.get("hot_control_after_start") or {}
    if isinstance(hc, dict) and ((hc.get("state") or {}).get("active") or hc.get("active")):
        return True
    return False


def _extract_tps(metrics: Dict[str, Any]) -> Optional[float]:
    for path in [
        ("benchmark", "prompt_test", "tokens_per_second"),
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


_SENSITIVE_KEYS = {
    "prompt",
    "messages",
    "raw",
    "raw_response",
    "response",
    "response_text",
    "content",
    "reasoning_content",
    "powershell",
    "args",
    "model_path",
    "llama_server",
    "log_file",
    "path",
    "file_path",
    "full_path",
    "directory",
    "admin_token",
    "token",
    "authorization",
    "bearer",
    "env",
    "environment",
    "username",
    "user",
}

_PATH_RE = re.compile(r"(?i)([a-z]:\\[^\n\r\t]+|/(?:home|mnt|tmp|var|users|opt)/[^\n\r\t]+)")


def _sensitive_key(key: Any) -> bool:
    kl = str(key).lower()
    return (
        kl in _SENSITIVE_KEYS
        or kl.endswith("_path")
        or kl.endswith("_token")
        or "authorization" in kl
        or "bearer" in kl
        or kl.endswith("secret")
    )


def _redact_string(value: str) -> str:
    if _PATH_RE.search(value):
        return _PATH_RE.sub("[redacted-path]", value)
    return value


def _redact_metrics(data: Dict[str, Any]) -> Dict[str, Any]:
    def scrub(value: Any) -> Any:
        if isinstance(value, dict):
            out = {}
            for k, v in value.items():
                if _sensitive_key(k):
                    out[k] = "[redacted]"
                else:
                    out[k] = scrub(v)
            return out
        if isinstance(value, list):
            return [scrub(v) for v in value]
        if isinstance(value, str):
            return _redact_string(value)
        return value

    return scrub(data)


class SlotExperienceDB:
    """Local learning memory for Runtime Orchestrator slots.

    v2.3.1 links slot decisions to real outcomes so slot routing can prefer
    slots that worked well for the current model/hardware and avoid slots that
    repeatedly triggered Hot-Control, recovery or failures.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or DATA_DIR / "slot_experience_db.json"
        self.data: Dict[str, Any] = load_json(
            self.path,
            {"version": 1, "events": [], "aggregates": {}, "slot_totals": {}},
        )
        if not isinstance(self.data, dict):
            self.data = {"version": 1, "events": [], "aggregates": {}, "slot_totals": {}}
        self.data.setdefault("version", 1)
        self.data.setdefault("events", [])
        self.data.setdefault("aggregates", {})
        self.data.setdefault("slot_totals", {})

    def key(self, slot_id: str, model_id: str = "*", hardware_fingerprint: str = "*") -> str:
        return f"{slot_id or 'stable'}|{model_id or '*'}|{hardware_fingerprint or '*'}"

    def record(
        self,
        slot_id: str,
        status: str,
        metrics: Optional[Dict[str, Any]] = None,
        *,
        model_id: str = "*",
        hardware_fingerprint: str = "*",
        profile_id: Optional[str] = None,
        session_id: Optional[str] = None,
        source: str = "api",
    ) -> Dict[str, Any]:
        if not slot_experience_enabled():
            return {"ok": False, "disabled": True}
        metrics = metrics or {}
        with _SLOT_EXPERIENCE_LOCK:
            event = {
                "timestamp": _now(),
                "type": "slot_experience_recorded",
                "slot_id": str(slot_id or "stable"),
                "session_id": str(session_id or ""),
                "model_id": str(model_id or "*"),
                "hardware_fingerprint": str(hardware_fingerprint or "*"),
                "profile_id": profile_id,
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
        for agg_key in [
            self.key(event.get("slot_id"), event.get("model_id"), event.get("hardware_fingerprint")),
            self.key(event.get("slot_id"), event.get("model_id"), "*"),
            self.key(event.get("slot_id"), "*", "*"),
        ]:
            agg = self.data.setdefault("aggregates", {}).setdefault(agg_key, self._empty_aggregate(agg_key, event))
            self._apply_event(agg, event)
        total = self.data.setdefault("slot_totals", {}).setdefault(event.get("slot_id"), self._empty_aggregate(event.get("slot_id"), event))
        self._apply_event(total, event)

    def _empty_aggregate(self, key: str, event: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "key": key,
            "slot_id": event.get("slot_id"),
            "session_id": event.get("session_id"),
            "model_id": event.get("model_id"),
            "hardware_fingerprint": event.get("hardware_fingerprint"),
            "sample_count": 0,
            "success_count": 0,
            "failure_count": 0,
            "warning_count": 0,
            "hot_control_count": 0,
            "recovery_count": 0,
            "tps_sum": 0.0,
            "tps_count": 0,
            "avg_tokens_per_second": None,
            "last_status": None,
            "last_event_at": None,
            "raw_quality_score": 0.0,
            "quality_score": 0.0,
            "decayed_quality_score": 0.0,
            "quality_decay_factor": 1.0,
            "quality_age_days": 0.0,
            "quality_stale": False,
            "canary_required": False,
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
        metrics_s = str(event.get("metrics") or "").lower()
        if "hot_control" in metrics_s or "max_tokens_cap" in metrics_s:
            agg["hot_control_count"] = int(agg.get("hot_control_count", 0) or 0) + 1
        if "recovery" in status or "recovery" in str(event.get("source") or "").lower():
            agg["recovery_count"] = int(agg.get("recovery_count", 0) or 0) + 1
        tps = event.get("tokens_per_second")
        if isinstance(tps, (int, float)):
            old_avg = agg.get("avg_tokens_per_second")
            prev_count = int(agg.get("tps_count", 0) or 0)
            prev_sum = float(agg.get("tps_sum", 0.0) or 0.0)
            # Migration path for pre-v2.2.1 aggregates that only had avg_tokens_per_second.
            if prev_count <= 0 and isinstance(old_avg, (int, float)):
                prev_count = max(1, int(agg.get("sample_count", 1) or 1) - 1)
                prev_sum = float(old_avg) * prev_count
            agg["tps_count"] = prev_count + 1
            agg["tps_sum"] = round(prev_sum + float(tps), 4)
            agg["avg_tokens_per_second"] = round(float(agg["tps_sum"]) / max(1, int(agg["tps_count"])), 4)
        agg["last_status"] = event.get("status")
        agg["last_event_at"] = event.get("timestamp")
        self._recompute_quality(agg)

    def _base_quality(self, agg: Dict[str, Any]) -> float:
        total = max(1, int(agg.get("sample_count", 0) or 0))
        success_rate = int(agg.get("success_count", 0) or 0) / total
        warning_penalty = min(0.22, 0.045 * int(agg.get("warning_count", 0) or 0))
        failure_penalty = min(0.40, 0.10 * int(agg.get("failure_count", 0) or 0))
        recovery_penalty = min(0.20, 0.05 * int(agg.get("recovery_count", 0) or 0))
        confidence_bonus = min(0.12, 0.02 * total)
        speed_bonus = 0.0
        if isinstance(agg.get("avg_tokens_per_second"), (int, float)):
            speed_bonus = min(0.08, float(agg["avg_tokens_per_second"]) / 250.0)
        agg["success_rate"] = round(success_rate, 4)
        return max(0.0, min(1.0, success_rate - warning_penalty - failure_penalty - recovery_penalty + confidence_bonus + speed_bonus))

    def _decay_factor_for(self, last_event_at: Any) -> Dict[str, Any]:
        decay_days = _quality_decay_days()
        age = _age_days(last_event_at)
        if age is None:
            return {
                "quality_age_days": None,
                "quality_decay_days": decay_days,
                "quality_decay_factor": 1.0,
                "quality_stale": False,
                "canary_required": False,
            }
        if decay_days <= 0 or age <= decay_days:
            factor = 1.0
        else:
            # Gradually reduce old experience. After roughly 3x the configured
            # decay window the quality signal is capped at 55% strength, so it
            # can still inform routing without dominating fresh evidence.
            over = age - decay_days
            factor = max(0.55, 1.0 - min(0.45, over / max(1.0, float(decay_days) * 2.0) * 0.45))
        return {
            "quality_age_days": round(age, 3),
            "quality_decay_days": decay_days,
            "quality_decay_factor": round(factor, 4),
            "quality_stale": bool(decay_days > 0 and age > decay_days),
            "canary_required": bool(decay_days > 0 and age > decay_days),
        }

    def _with_decay(self, agg: Dict[str, Any]) -> Dict[str, Any]:
        out = dict(agg)
        raw = float(out.get("raw_quality_score") if out.get("raw_quality_score") is not None else out.get("quality_score") or 0.0)
        decay = self._decay_factor_for(out.get("last_event_at"))
        out.update(decay)
        out["raw_quality_score"] = round(raw, 4)
        out["decayed_quality_score"] = round(max(0.0, min(1.0, raw * float(decay.get("quality_decay_factor", 1.0)))), 4)
        out["quality_score"] = out["decayed_quality_score"]
        return out

    def _recompute_quality(self, agg: Dict[str, Any]) -> None:
        raw = self._base_quality(agg)
        agg["raw_quality_score"] = round(raw, 4)
        agg.update(self._with_decay({**agg, "raw_quality_score": raw}))

    def _compact(self) -> None:
        self.data["events"] = list(self.data.get("events", []))[-_max_events():]

    def hint_for(self, slot_id: str, model_id: str = "*", hardware_fingerprint: str = "*") -> Optional[Dict[str, Any]]:
        for key in [self.key(slot_id, model_id, hardware_fingerprint), self.key(slot_id, model_id, "*"), self.key(slot_id, "*", "*")]:
            hint = self.data.get("aggregates", {}).get(key)
            if hint:
                return self._with_decay(dict(hint))
        return None

    def learning_context(self, model_id: str = "*", hardware_fingerprint: str = "*") -> Dict[str, Any]:
        slot_quality: Dict[str, Any] = {}
        for slot_id in (self.data.get("slot_totals") or {}).keys():
            hint = self.hint_for(slot_id, model_id, hardware_fingerprint)
            if hint:
                slot_quality[slot_id] = hint
        return {
            "enabled": slot_experience_enabled(),
            "model_id": model_id or "*",
            "hardware_fingerprint": hardware_fingerprint or "*",
            "slot_quality": slot_quality,
            "slot_aggregates": {k: self._with_decay(dict(v)) for k, v in (self.data.get("aggregates", {}) or {}).items()},
            "slot_totals": {k: self._with_decay(dict(v)) for k, v in (self.data.get("slot_totals", {}) or {}).items()},
        }

    def matrix(self) -> Dict[str, Any]:
        rows = []
        for key, agg in sorted((self.data.get("aggregates") or {}).items()):
            if "|*|*" in key:
                continue
            rows.append(self._with_decay(dict(agg)))
        rows.sort(key=lambda r: (str(r.get("model_id")), -float(r.get("quality_score") or 0), str(r.get("slot_id"))))
        return {"ok": True, "rows": rows, "count": len(rows), "generated_at": _now()}

    def analytics(self) -> Dict[str, Any]:
        totals = {k: self._with_decay(dict(v)) for k, v in (self.data.get("slot_totals", {}) or {}).items()}
        cards = self.slot_cards(limit=8).get("cards", [])
        return {
            "ok": True,
            "enabled": slot_experience_enabled(),
            "slot_totals": totals,
            "event_count": len(self.data.get("events", [])),
            "recent_events": list(self.data.get("events", []))[-50:],
            "cards": cards,
            "best_slots": sorted([dict(v) for v in totals.values()], key=lambda r: -float(r.get("quality_score") or 0))[:5],
            "risky_slots": sorted([dict(v) for v in totals.values()], key=lambda r: (float(r.get("quality_score") or 0), -int(r.get("sample_count") or 0)))[:5],
        }

    def slot_cards(self, limit: int = 12) -> Dict[str, Any]:
        rows = [self._with_decay(dict(v)) for v in (self.data.get("slot_totals") or {}).values()]
        rows.sort(key=lambda r: (-float(r.get("quality_score") or 0), str(r.get("slot_id") or "")))
        cards = []
        for row in rows[:max(1, min(int(limit), 50))]:
            cards.append({
                "slot_id": row.get("slot_id"),
                "quality_score": row.get("quality_score"),
                "sample_count": row.get("sample_count", 0),
                "success_count": row.get("success_count", 0),
                "failure_count": row.get("failure_count", 0),
                "warning_count": row.get("warning_count", 0),
                "hot_control_count": row.get("hot_control_count", 0),
                "recovery_count": row.get("recovery_count", 0),
                "avg_tokens_per_second": row.get("avg_tokens_per_second"),
                "last_status": row.get("last_status"),
                "last_event_at": row.get("last_event_at"),
                "raw_quality_score": row.get("raw_quality_score"),
                "quality_decay_factor": row.get("quality_decay_factor"),
                "quality_stale": row.get("quality_stale"),
                "canary_required": row.get("canary_required"),
                "raw_quality_score": row.get("raw_quality_score"),
                "quality_decay_factor": row.get("quality_decay_factor"),
                "quality_age_days": row.get("quality_age_days"),
                "quality_stale": row.get("quality_stale"),
                "canary_required": row.get("canary_required"),
            })
        return {"ok": True, "cards": cards, "count": len(cards), "generated_at": _now()}

    def compatibility_matrix(self) -> Dict[str, Any]:
        """Return a compact Model × Slot compatibility view for the cockpit.

        Aggregates with concrete model IDs become rows. This is intentionally
        API/UI-friendly rather than a full data dump.
        """
        models: Dict[str, Dict[str, Any]] = {}
        for key, agg in (self.data.get("aggregates") or {}).items():
            row = self._with_decay(dict(agg))
            model_id = str(row.get("model_id") or "*")
            hw = str(row.get("hardware_fingerprint") or "*")
            slot_id = str(row.get("slot_id") or "stable")
            if model_id in {"", "*"}:
                continue
            m = models.setdefault(model_id, {"model_id": model_id, "hardware": {}, "slots": {}, "best_slot_id": None, "risk_slot_ids": []})
            m["hardware"].setdefault(hw, 0)
            m["hardware"][hw] += int(row.get("sample_count", 0) or 0)
            m["slots"][slot_id] = {
                "quality_score": row.get("quality_score"),
                "sample_count": row.get("sample_count", 0),
                "success_count": row.get("success_count", 0),
                "failure_count": row.get("failure_count", 0),
                "warning_count": row.get("warning_count", 0),
                "avg_tokens_per_second": row.get("avg_tokens_per_second"),
                "last_status": row.get("last_status"),
                "last_event_at": row.get("last_event_at"),
                "raw_quality_score": row.get("raw_quality_score"),
                "quality_decay_factor": row.get("quality_decay_factor"),
                "quality_stale": row.get("quality_stale"),
                "canary_required": row.get("canary_required"),
                "raw_quality_score": row.get("raw_quality_score"),
                "quality_decay_factor": row.get("quality_decay_factor"),
                "quality_age_days": row.get("quality_age_days"),
                "quality_stale": row.get("quality_stale"),
                "canary_required": row.get("canary_required"),
            }
        for m in models.values():
            ranked = sorted(m["slots"].items(), key=lambda kv: -float((kv[1] or {}).get("quality_score") or 0))
            m["best_slot_id"] = ranked[0][0] if ranked else None
            m["risk_slot_ids"] = [sid for sid, data in ranked if float((data or {}).get("quality_score") or 0) < 0.45][:5]
        return {"ok": True, "models": list(models.values()), "count": len(models), "generated_at": _now()}

    def events(self, limit: int = 100) -> list[Dict[str, Any]]:
        return list(self.data.get("events", []))[-max(1, min(int(limit), 1000)):]

    def to_dict(self) -> Dict[str, Any]:
        return self.data
