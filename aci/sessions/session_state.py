from __future__ import annotations

import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from aci.config import DATA_DIR, load_json, save_json, load_settings
from aci.sessions.workload_sessions import get_workload_session, session_events_max

_SESSION_LOCK = threading.RLock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _workload_cfg() -> Dict[str, Any]:
    try:
        return dict((load_settings().get("workload_sessions") or {}))
    except Exception:
        return {}


def _configured_default_session_id() -> str:
    try:
        cfg = _workload_cfg()
        return get_workload_session(str(cfg.get("default_session") or "stable_production")).id
    except Exception:
        return "stable_production"


def _persist_enabled() -> bool:
    return bool(_workload_cfg().get("persist_active_session", True))


class WorkloadSessionState:
    """Small persistent state for the currently selected workload session.

    The session is a user-level operating goal such as Coding, Reasoning,
    Long Context, Laptop Saver or Stable Production. It does not replace
    RuntimeProfile memory; it sets request defaults and policy constraints that
    are then combined with active Hot-Control.
    """

    def __init__(self, path: Optional[Path] = None):
        self.path = path or DATA_DIR / "workload_session_state.json"
        self.data: Dict[str, Any] = load_json(self.path, self._default()) if _persist_enabled() else self._default()
        self._ensure_shape()

    def _default(self) -> Dict[str, Any]:
        session = get_workload_session(_configured_default_session_id())
        return {
            "active_session_id": session.id,
            "updated_at": _now(),
            "source": "default",
            "history": [],
            "events": [],
            "analytics": {},
        }

    def _ensure_shape(self) -> None:
        sid = self.data.get("active_session_id") or _configured_default_session_id()
        self.data["active_session_id"] = get_workload_session(sid).id
        self.data.setdefault("updated_at", _now())
        self.data.setdefault("source", "loaded")
        self.data.setdefault("history", [])
        self.data.setdefault("events", [])
        self.data.setdefault("analytics", {})

    def save(self) -> None:
        with _SESSION_LOCK:
            max_events = session_events_max()
            self.data["history"] = list(self.data.get("history", []))[-max(50, min(max_events, 5000)):]
            self.data["events"] = list(self.data.get("events", []))[-max(50, min(max_events, 5000)):]
            if _persist_enabled():
                save_json(self.path, self.data)

    def active_session_id(self) -> str:
        with _SESSION_LOCK:
            return str(self.data.get("active_session_id") or _configured_default_session_id())

    def active_session(self) -> Dict[str, Any]:
        sid = self.active_session_id()
        return get_workload_session(sid).to_dict()

    def set_active(self, session_id: str, source: str = "api") -> Dict[str, Any]:
        session = get_workload_session(session_id)
        with _SESSION_LOCK:
            previous = str(self.data.get("active_session_id") or _configured_default_session_id())
            now = _now()
            self.data["active_session_id"] = session.id
            self.data["updated_at"] = now
            self.data["source"] = source
            event = {
                "timestamp": now,
                "type": "workload_session_activated",
                "previous_session_id": previous,
                "active_session_id": session.id,
                "session_id": session.id,
                "source": source,
            }
            self.data.setdefault("history", []).append(event)
            self.data.setdefault("events", []).append(event)
            stats = self.data.setdefault("analytics", {}).setdefault(session.id, {
                "session_id": session.id,
                "activations": 0,
                "recommendations": 0,
                "auto_activations": 0,
                "last_activated_at": None,
                "last_recommended_at": None,
            })
            stats["activations"] = int(stats.get("activations", 0)) + 1
            stats["last_activated_at"] = now
            if "autopilot" in str(source):
                stats["auto_activations"] = int(stats.get("auto_activations", 0)) + 1
            self.save()
        return self.to_dict()

    def record_recommendation(self, recommendation: Dict[str, Any], source: str = "session_autopilot", activated: bool = False) -> Dict[str, Any]:
        with _SESSION_LOCK:
            now = _now()
            rec_id = str(recommendation.get("recommended_session_id") or "")
            top = []
            for item in (recommendation.get("top_recommendations") or [])[:5]:
                top.append({
                    "session_id": item.get("session_id"),
                    "score": item.get("score"),
                    "confidence": item.get("confidence"),
                    "reasons": list(item.get("reasons") or [])[:3],
                })
            event = {
                "timestamp": now,
                "type": "workload_session_recommended",
                "recommended_session_id": rec_id,
                "session_id": rec_id,
                "confidence": recommendation.get("confidence"),
                "top_recommendations": top,
                "source": source,
                "activated": bool(activated),
            }
            self.data.setdefault("history", []).append(event)
            self.data.setdefault("events", []).append(event)
            if rec_id:
                stats = self.data.setdefault("analytics", {}).setdefault(rec_id, {
                    "session_id": rec_id,
                    "activations": 0,
                    "recommendations": 0,
                    "auto_activations": 0,
                    "last_activated_at": None,
                    "last_recommended_at": None,
                })
                stats["recommendations"] = int(stats.get("recommendations", 0)) + 1
                stats["last_recommended_at"] = now
            self.save()
        return self.to_dict()

    def events(self, limit: int = 100) -> list[Dict[str, Any]]:
        with _SESSION_LOCK:
            return list(self.data.get("events", []))[-max(1, min(int(limit), 1000)):]

    def analytics(self) -> Dict[str, Any]:
        with _SESSION_LOCK:
            out = {}
            for sid, raw in dict(self.data.get("analytics", {})).items():
                item = dict(raw or {})
                activations = int(item.get("activations", 0) or 0)
                recommendations = int(item.get("recommendations", 0) or 0)
                item["activation_ratio"] = round(activations / recommendations, 4) if recommendations else None
                item["recommendation_to_activation_gap"] = max(0, recommendations - activations)
                out[sid] = item
            return out

    def to_dict(self) -> Dict[str, Any]:
        with _SESSION_LOCK:
            session = get_workload_session(str(self.data.get("active_session_id") or _configured_default_session_id()))
            return {
                "active_session_id": session.id,
                "active_session": session.to_dict(),
                "updated_at": self.data.get("updated_at"),
                "source": self.data.get("source"),
                "history": list(self.data.get("history", []))[-50:],
                "events": list(self.data.get("events", []))[-50:],
                "analytics": dict(self.data.get("analytics", {})),
            }
