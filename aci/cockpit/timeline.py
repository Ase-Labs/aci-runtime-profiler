from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List

from aci.memory.known_combinations import KnownCombinationMemory
from aci.memory.profile_memory import ProfileMemory


def build_runtime_timeline(
    healthwatch: Any,
    autopilot: Any | None = None,
    profile_memory: ProfileMemory | None = None,
    known_memory: KnownCombinationMemory | None = None,
    hot_control_service: Any | None = None,
    workload_state: Any | None = None,
    session_experience: Any | None = None,
    orchestrator: Any | None = None,
    slot_experience: Any | None = None,
    limit: int = 200,
) -> Dict[str, Any]:
    """Merge health, autopilot and memory events into one UI-friendly timeline."""
    events: List[Dict[str, Any]] = []
    limit = max(1, min(int(limit), 1000))

    if hasattr(healthwatch, "to_dict"):
        for s in (healthwatch.to_dict().get("history") or [])[-limit:]:
            events.append({
                "timestamp": s.get("timestamp"),
                "source": "healthwatch",
                "type": s.get("status_level"),
                "severity": _severity_for_watch(s.get("status_level")),
                "summary": s.get("reason"),
                "profile_id": s.get("profile_id"),
                "data": _compact_sample(s),
            })

    if autopilot is not None and hasattr(autopilot, "status"):
        status = autopilot.status()
        plan = (status.get("controller") or {}).get("last_plan") or status.get("last_plan")
        if plan:
            events.append({
                "timestamp": plan.get("created_at") or datetime.now(timezone.utc).isoformat(),
                "source": "autopilot",
                "type": plan.get("action"),
                "severity": plan.get("severity", "info"),
                "summary": _plan_summary(plan),
                "profile_id": None,
                "data": plan,
            })


    if hot_control_service is not None and hasattr(hot_control_service, "status"):
        try:
            hc_status = hot_control_service.status()
            for e in (hc_status.get("events") or [])[-limit:]:
                events.append({
                    "timestamp": e.get("timestamp"),
                    "source": "hot_control",
                    "type": e.get("event_type"),
                    "severity": _severity_for_hot_control(e),
                    "summary": e.get("summary"),
                    "profile_id": None,
                    "data": e,
                })
        except Exception:
            pass


    if workload_state is not None:
        try:
            source_events = []
            if hasattr(workload_state, "events"):
                source_events = workload_state.events(limit)
            elif hasattr(workload_state, "to_dict"):
                source_events = (workload_state.to_dict().get("events") or workload_state.to_dict().get("history") or [])[-limit:]
            for e in source_events[-limit:]:
                events.append({
                    "timestamp": e.get("timestamp"),
                    "source": "workload_session",
                    "type": e.get("type"),
                    "severity": "ok" if e.get("type") == "workload_session_activated" else "info",
                    "summary": _session_event_summary(e),
                    "profile_id": None,
                    "data": e,
                })
        except Exception:
            pass


    if session_experience is not None:
        try:
            for e in (session_experience.events(limit) or [])[-limit:]:
                events.append({
                    "timestamp": e.get("timestamp"),
                    "source": "session_learning",
                    "type": e.get("type"),
                    "severity": "ok" if str(e.get("status")) in {"success", "prompt_passed", "canary_passed"} else "warning",
                    "summary": _session_learning_summary(e),
                    "profile_id": e.get("profile_id"),
                    "data": e,
                })
        except Exception:
            pass

    if orchestrator is not None:
        try:
            for e in (orchestrator.events(limit) or [])[-limit:]:
                events.append({
                    "timestamp": e.get("timestamp"),
                    "source": "orchestrator",
                    "type": e.get("type"),
                    "severity": "ok" if e.get("type") == "runtime_slot_activated" else "info",
                    "summary": e.get("summary") or "Runtime orchestrator event",
                    "profile_id": None,
                    "data": e,
                })
        except Exception:
            pass

    if slot_experience is not None:
        try:
            for e in (slot_experience.events(limit) or [])[-limit:]:
                events.append({
                    "timestamp": e.get("timestamp"),
                    "source": "slot_experience",
                    "type": e.get("type"),
                    "severity": "ok" if str(e.get("status")) in {"success", "prompt_passed", "canary_passed"} else "warning",
                    "summary": _slot_experience_summary(e),
                    "profile_id": e.get("profile_id"),
                    "data": e,
                })
        except Exception:
            pass

    pm = (profile_memory or ProfileMemory()).to_dict()
    for e in (pm.get("events") or [])[-limit:]:
        events.append({
            "timestamp": e.get("timestamp"),
            "source": "profile_memory",
            "type": e.get("type"),
            "severity": "warning" if e.get("type") == "failure" else "info",
            "summary": f"ProfileMemory {e.get('type')} for {e.get('profile_id')}",
            "profile_id": e.get("profile_id"),
            "data": e,
        })

    km = (known_memory or KnownCombinationMemory()).to_dict()
    for e in (km.get("events") or [])[-limit:]:
        events.append({
            "timestamp": e.get("timestamp"),
            "source": "known_combinations",
            "type": e.get("event_type"),
            "severity": "info" if e.get("grade") not in {"blocked", "unstable"} else "warning",
            "summary": f"KnownCombination {e.get('status')} → {e.get('grade')}",
            "profile_id": e.get("profile_id"),
            "data": e,
        })

    events = [e for e in events if e.get("timestamp")]
    events.sort(key=lambda x: str(x.get("timestamp")))
    visible = _limit_timeline_events(events, limit)
    return {
        "ok": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "count": len(visible),
        "events": visible,
    }


def cockpit_snapshot(runner: Any, healthwatch: Any, autopilot: Any | None = None) -> Dict[str, Any]:
    latest = healthwatch.latest() if hasattr(healthwatch, "latest") else None
    status = runner.status() if hasattr(runner, "status") else {}
    auto = autopilot.status() if autopilot is not None and hasattr(autopilot, "status") else None
    hw_data = healthwatch.to_dict() if hasattr(healthwatch, "to_dict") else {}
    cards = _cockpit_cards(status, latest, auto, hw_data.get("window_summary") or {})
    return {
        "ok": True,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "runner": status,
        "latest_healthwatch": latest,
        "health_window": hw_data.get("window_summary"),
        "autopilot": auto,
        "live_state": _live_state(status, latest, auto),
        "cards": cards,
    }


def _cockpit_cards(status: Dict[str, Any], latest: Dict[str, Any] | None, auto: Dict[str, Any] | None, window: Dict[str, Any]) -> List[Dict[str, Any]]:
    live = _live_state(status, latest, auto)
    plan = None
    if auto:
        plan = (auto.get("controller") or {}).get("last_plan") or auto.get("last_plan")
    return [
        {"title": "Runtime", "value": live.get("status_level"), "detail": f"PID {live.get('pid') or '-'} · ready={live.get('ready')}"},
        {"title": "VRAM", "value": live.get("vram_level") or "unknown", "detail": f"min frei: {live.get('min_vram_free_mb') or '-'} MB"},
        {"title": "Autopilot", "value": (auto or {}).get("mode") or "unknown", "detail": f"next: {(plan or {}).get('action') or '-'}"},
        {"title": "Healthy Window", "value": f"{window.get('healthy_duration_s', 0)}s", "detail": f"healthy tail samples: {window.get('healthy_tail_samples', 0)}"},
    ]


def _live_state(status: Dict[str, Any], latest: Dict[str, Any] | None, auto: Dict[str, Any] | None) -> Dict[str, Any]:
    level = str((latest or {}).get("status_level") or ("running" if status.get("running") else "idle"))
    plan = None
    if auto:
        plan = (auto.get("controller") or {}).get("last_plan") or auto.get("last_plan")
    return {
        "status_level": level,
        "running": bool(status.get("running")),
        "pid": status.get("pid"),
        "ready": bool((latest or {}).get("runtime_ready")),
        "vram_level": (latest or {}).get("vram_level"),
        "min_vram_free_mb": (latest or {}).get("min_vram_free_mb"),
        "autopilot_action": (plan or {}).get("action"),
        "autopilot_state": (plan or {}).get("state"),
    }


def _severity_for_watch(level: Any) -> str:
    if level in {"critical_vram", "dead"}:
        return "critical"
    if level in {"low_vram", "starting_or_unready"}:
        return "warning"
    if level == "healthy":
        return "ok"
    return "info"


def _severity_for_hot_control(event: Dict[str, Any]) -> str:
    t = str(event.get("event_type") or "")
    if "critical" in str(event.get("data") or "").lower():
        return "critical"
    if any(x in t for x in ["kept", "applied"]):
        return "warning"
    if "released" in t or "cleared" in t:
        return "ok"
    return "info"


def _compact_sample(s: Dict[str, Any]) -> Dict[str, Any]:
    keys = ["timestamp", "running", "pid", "profile_id", "runtime_ready", "vram_level", "min_vram_free_mb", "ram_available_gb", "status_level"]
    return {k: s.get(k) for k in keys}


def _plan_summary(plan: Dict[str, Any]) -> str:
    reasons = plan.get("reason") or plan.get("reasons") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    if reasons:
        return "; ".join(str(r) for r in reasons if r)
    return "Autopilot Action Plan"


def _limit_timeline_events(events: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
    if len(events) <= limit:
        return events
    visible = events[-limit:]
    # Keep the current live signal explainable: do not let long memory histories
    # push the latest Healthwatch/Autopilot events completely out of view.
    for source in ("healthwatch", "autopilot", "hot_control", "workload_session", "session_learning", "orchestrator", "slot_experience"):
        if any(e.get("source") == source for e in visible):
            continue
        candidates = [e for e in events if e.get("source") == source]
        if candidates:
            visible = visible[1:] + [candidates[-1]]
    visible.sort(key=lambda x: str(x.get("timestamp")))
    return visible[-limit:]



def _session_event_summary(event: Dict[str, Any]) -> str:
    t = str(event.get("type") or "workload_session")
    sid = event.get("session_id") or event.get("active_session_id") or event.get("recommended_session_id") or "-"
    if t == "workload_session_recommended":
        return f"Session Autopilot empfiehlt {sid} ({event.get('confidence', '-')})"
    if t == "workload_session_activated":
        prev = event.get("previous_session_id") or "-"
        return f"Workload Session gewechselt: {prev} → {sid}"
    return f"Workload Session Event: {t} · {sid}"


def _slot_experience_summary(event: Dict[str, Any]) -> str:
    slot = event.get("slot_id") or "-"
    status = event.get("status") or "unknown"
    q = ((event.get("metrics") or {}).get("quality_score") if isinstance(event.get("metrics"), dict) else None)
    suffix = f" · quality={q}" if q is not None else ""
    return f"Slot Experience: {slot} → {status}{suffix}"
