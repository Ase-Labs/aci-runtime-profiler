from __future__ import annotations

import threading
import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from aci.config import DATA_DIR, load_json, load_settings, save_json
from aci.sessions.workload_sessions import get_workload_session, recommend_workload_session

logger = logging.getLogger("aci.orchestrator")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _settings() -> Dict[str, Any]:
    try:
        return dict((load_settings().get("orchestrator") or {}))
    except Exception:
        return {}


def _events_max() -> int:
    try:
        return max(100, min(int(_settings().get("events_max", 1000)), 20000))
    except Exception:
        return 1000


def policy_strictness_modes() -> Dict[str, Any]:
    """Available policy strictness presets for the single-process orchestrator.

    These are intentionally small, transparent knobs. They do not bypass
    Hot-Control or disabled-slot guards; they only tune activation thresholds
    and how conservative ACI is with low-headroom slot activations.
    """
    return {
        "conservative": {
            "label": "Conservative",
            "min_route_score_for_activation": 0.65,
            "min_route_margin_for_activation": 0.10,
            "allow_activation_when_low_headroom": False,
            "respect_hot_control_fast_block": True,
            "description": "Prefer stable/recovery unless the route is clearly better."
        },
        "balanced": {
            "label": "Balanced",
            "min_route_score_for_activation": 0.55,
            "min_route_margin_for_activation": 0.06,
            "allow_activation_when_low_headroom": False,
            "respect_hot_control_fast_block": True,
            "description": "Default policy for local workstation use."
        },
        "aggressive": {
            "label": "Aggressive",
            "min_route_score_for_activation": 0.45,
            "min_route_margin_for_activation": 0.03,
            "allow_activation_when_low_headroom": True,
            "respect_hot_control_fast_block": True,
            "description": "Allow more route changes, while still respecting Hot-Control."
        },
        "manual_only": {
            "label": "Manual only",
            "min_route_score_for_activation": 1.01,
            "min_route_margin_for_activation": 1.00,
            "allow_activation_when_low_headroom": False,
            "respect_hot_control_fast_block": True,
            "manual_only": True,
            "description": "Plan routes but do not auto-activate them."
        },
    }


def _policy_settings() -> Dict[str, Any]:
    cfg = _settings()
    policy = dict(cfg.get("policy") or {})
    mode = str(policy.get("strictness_mode") or "balanced").strip().lower()
    modes = policy_strictness_modes()
    if mode not in modes:
        mode = "balanced"
    preset = dict(modes[mode])
    overrides = dict(policy.get("overrides") or {})

    def val(name: str, default: Any) -> Any:
        # v2.3.1: strictness presets are the source of truth. Numeric values
        # only override the preset when explicitly placed under policy.overrides.
        # Existing legacy configs can opt back in with use_legacy_threshold_overrides=true.
        if name in overrides and overrides.get(name) is not None:
            return overrides.get(name)
        if bool(policy.get("use_legacy_threshold_overrides", False)) and name in policy:
            return policy.get(name)
        return default

    merged = {
        "enabled": bool(policy.get("enabled", True)),
        "strictness_mode": mode,
        "strictness_preset": preset,
        "strictness_overrides": overrides,
        "min_route_score_for_activation": float(val("min_route_score_for_activation", preset["min_route_score_for_activation"])),
        "min_route_margin_for_activation": float(val("min_route_margin_for_activation", preset["min_route_margin_for_activation"])),
        "allow_activation_when_low_headroom": bool(val("allow_activation_when_low_headroom", preset["allow_activation_when_low_headroom"])),
        "prefer_recovery_on_critical": bool(val("prefer_recovery_on_critical", True)),
        "respect_hot_control_fast_block": bool(val("respect_hot_control_fast_block", preset["respect_hot_control_fast_block"])),
        "fallback_max_depth": max(1, min(int(val("fallback_max_depth", 6)), 12)),
        "prefer_pinned_model_slots": bool(val("prefer_pinned_model_slots", True)),
        "explain_top_n": max(1, min(int(val("explain_top_n", 3)), 10)),
        "manual_only": bool(val("manual_only", preset.get("manual_only", False))),
    }
    return merged


def _policy_settings_for(strictness_mode: Optional[str] = None) -> Dict[str, Any]:
    policy = dict(_policy_settings())
    mode = str(strictness_mode or policy.get("strictness_mode") or "balanced").strip().lower()
    modes = policy_strictness_modes()
    if strictness_mode and mode in modes:
        preset = modes[mode]
        policy["strictness_mode"] = mode
        policy["strictness_preset"] = preset
        policy["min_route_score_for_activation"] = float(preset["min_route_score_for_activation"])
        policy["min_route_margin_for_activation"] = float(preset["min_route_margin_for_activation"])
        policy["allow_activation_when_low_headroom"] = bool(preset["allow_activation_when_low_headroom"])
        policy["respect_hot_control_fast_block"] = bool(preset["respect_hot_control_fast_block"])
        policy["manual_only"] = bool(preset.get("manual_only", False))
    return policy


@dataclass(frozen=True)
class RuntimeSlot:
    id: str
    label: str
    role: str
    session_id: str
    model_id: Optional[str] = None
    profile_id: Optional[str] = None
    port: Optional[int] = None
    priority: int = 50
    enabled: bool = True
    fallback_slot_id: Optional[str] = None
    allow_start: bool = True
    allow_autotune: bool = False
    allow_recovery: bool = False
    notes: List[str] = field(default_factory=list)
    custom: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_BUILTIN_SLOTS: Dict[str, RuntimeSlot] = {
    "stable": RuntimeSlot(
        id="stable",
        label="Stable Slot",
        role="stable",
        session_id="stable_production",
        priority=40,
        fallback_slot_id="recovery",
        allow_autotune=False,
        notes=["Default slot for safe local work."],
    ),
    "fast": RuntimeSlot(
        id="fast",
        label="Fast Chat Slot",
        role="fast",
        session_id="fast_chat",
        priority=35,
        fallback_slot_id="stable",
        allow_autotune=False,
        notes=["Short interactive requests when enough headroom is available."],
    ),
    "reasoning": RuntimeSlot(
        id="reasoning",
        label="Reasoning Slot",
        role="reasoning",
        session_id="reasoning",
        priority=30,
        fallback_slot_id="stable",
        allow_autotune=False,
        notes=["Reasoning, coding and longer output requests."],
    ),
    "long_context": RuntimeSlot(
        id="long_context",
        label="Long Context Slot",
        role="long_context",
        session_id="long_context",
        priority=45,
        fallback_slot_id="stable",
        allow_autotune=False,
        notes=["Document and long-context requests."],
    ),
    "benchmark": RuntimeSlot(
        id="benchmark",
        label="Benchmark Slot",
        role="benchmark",
        session_id="benchmark",
        priority=60,
        fallback_slot_id="stable",
        allow_autotune=True,
        notes=["Controlled lab/test slot."],
    ),
    "recovery": RuntimeSlot(
        id="recovery",
        label="Recovery Slot",
        role="recovery",
        session_id="recovery",
        priority=10,
        fallback_slot_id=None,
        allow_recovery=True,
        allow_autotune=False,
        notes=["Fallback slot for dead/unready/critical runtime states."],
    ),
}


def _slot_from_payload(payload: Dict[str, Any], *, custom_default: bool = True) -> RuntimeSlot:
    data = dict(payload or {})
    sid = str(data.get("id") or "").strip().lower().replace(" ", "_")[:64]
    if not sid or not sid[0].isalpha():
        raise ValueError("slot id must start with a letter")
    label = str(data.get("label") or sid).strip()[:120]
    role = str(data.get("role") or data.get("kind") or "custom").strip().lower()[:64]
    session_id = str(data.get("session_id") or "stable_production").strip()[:80]
    try:
        get_workload_session(session_id)
    except Exception:
        session_id = "stable_production"
    notes = data.get("notes") or []
    if not isinstance(notes, list):
        notes = [str(notes)]
    return RuntimeSlot(
        id=sid,
        label=label,
        role=role,
        session_id=session_id,
        model_id=str(data.get("model_id") or "").strip()[:240] or None,
        profile_id=str(data.get("profile_id") or "").strip()[:240] or None,
        port=int(data["port"]) if data.get("port") not in (None, "") else None,
        priority=max(0, min(int(data.get("priority", 50)), 100)),
        enabled=bool(data.get("enabled", True)),
        fallback_slot_id=str(data.get("fallback_slot_id") or "").strip()[:64] or None,
        allow_start=bool(data.get("allow_start", True)),
        allow_autotune=bool(data.get("allow_autotune", False)),
        allow_recovery=bool(data.get("allow_recovery", False)),
        notes=[str(n)[:500] for n in notes[:20]],
        custom=bool(data.get("custom", custom_default)),
    )


def _signals(
    prompt: str = "",
    max_tokens: Optional[int] = None,
    operating_mode: str = "auto",
    health_window: Optional[Dict[str, Any]] = None,
    hot_control_state: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    text = (prompt or "").lower()
    mode = str(operating_mode or "auto").strip().lower()
    tokens = int(max_tokens or 0)
    hw = health_window or {}
    hc = hot_control_state or {}
    status = str(hw.get("latest_status") or hw.get("status_level") or "").lower()
    hot_fast_block = bool(hc.get("fast_mode_blocked"))
    low = bool(hc.get("active")) or status in {"low_vram", "critical_vram", "dead", "starting_or_unready"}
    recovery = status in {"dead", "starting_or_unready", "critical_vram"} or any(k in text for k in ["recovery", "oom", "out of memory", "startet nicht", "kaputt"])
    coding = mode == "coding" or any(k in text for k in ["code", "python", "powershell", "javascript", "typescript", "bug", "stacktrace", "debug", "refactor", "klasse", "funktion"])
    reasoning = mode == "reasoning" or any(k in text for k in ["reasoning", "denke", "analysiere", "beweise", "logik", "warum", "bewerte"])
    long_context = mode == "long_context" or len(prompt or "") > 6000 or tokens >= 768 or any(k in text for k in ["langes dokument", "pdf", "zusammenfassen", "transkript", "kontext"])
    benchmark = mode == "benchmark" or any(k in text for k in ["benchmark", "autotune", "profiltest", "tokens/s", "testen"])
    fast = mode == "fast" or (len(prompt or "") < 300 and 0 < tokens <= 192)
    return {
        "mode": mode,
        "tokens": tokens,
        "status": status,
        "hot_control_active": bool(hc.get("active")),
        "hot_control_fast_blocked": hot_fast_block,
        "low_headroom": low,
        "recovery": recovery,
        "coding": coding,
        "reasoning": reasoning,
        "long_context": long_context,
        "benchmark": benchmark,
        "fast": fast,
        "prompt_chars": len(prompt or ""),
    }


class RuntimeOrchestrator:
    """Single-process slot orchestrator for local LLM runtimes.

    v2.3.1 adds decayed Slot Experience on top of policy guards: route scoring,
    fallback chains, low-headroom protection, activation gates and local
    learning from slot outcomes. ACI still starts one llama-server process by
    default; the orchestrator decides intent and safest route before the start.
    """

    def __init__(self, path: Path | None = None):
        self.path = path or DATA_DIR / "orchestrator_state.json"
        self._lock = threading.RLock()
        self.data = load_json(self.path, {"version": 2, "active_slot_id": "stable", "custom_slots": [], "events": []})
        if not isinstance(self.data, dict):
            self.data = {"version": 2, "active_slot_id": "stable", "custom_slots": [], "events": []}
        self.data.setdefault("version", 2)
        self.data.setdefault("active_slot_id", "stable")
        self.data.setdefault("custom_slots", [])
        self.data.setdefault("events", [])

    def _save(self) -> None:
        self.data["events"] = list(self.data.get("events", []))[-_events_max():]
        save_json(self.path, self.data)

    def _custom_slots(self) -> Dict[str, RuntimeSlot]:
        result: Dict[str, RuntimeSlot] = {}
        for raw in self.data.get("custom_slots") or []:
            try:
                slot = _slot_from_payload(raw, custom_default=True)
                if slot.id in _BUILTIN_SLOTS:
                    continue
                result[slot.id] = slot
            except Exception as exc:
                logger.warning("Ignoring invalid custom runtime slot in state: %s", exc)
                continue
        return result

    def slots(self) -> Dict[str, RuntimeSlot]:
        slots = dict(_BUILTIN_SLOTS)
        slots.update(self._custom_slots())
        return slots

    def policy(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "settings": _settings(),
            "policy": _policy_settings(),
            "routing_mode": "single_process_slot_orchestration",
            "learning": "slot_experience_db",
            "strictness_modes": policy_strictness_modes(),
            "guards": [
                "disabled slots are never selected",
                "allow_start=false slots are skipped for start-health",
                "critical/dead states prefer recovery fallback",
                "Hot-Control fast block prevents fast/long/benchmark activation",
                "activation uses score and margin guards",
                "Slot Experience can bias routing toward slots that worked on this model/hardware",
            ],
        }

    def status(self) -> Dict[str, Any]:
        with self._lock:
            slots = [s.to_dict() for s in self.slots().values()]
            active = self.active_slot().to_dict()
            return {
                "ok": True,
                "enabled": bool(_settings().get("enabled", True)),
                "active_slot_id": active.get("id"),
                "active_slot": active,
                "slots": slots,
                "slot_count": len(slots),
                "events": self.events(50),
                "settings": _settings(),
                "policy": _policy_settings(),
            }

    def active_slot(self) -> RuntimeSlot:
        slots = self.slots()
        sid = str(self.data.get("active_slot_id") or _settings().get("default_slot") or "stable")
        return slots.get(sid) or slots.get("stable") or next(iter(slots.values()))

    def guard_slot_activation(self, slot_id: str, *, signals: Optional[Dict[str, Any]] = None, start_intent: bool = False, force: bool = False) -> Dict[str, Any]:
        """Validate an explicit slot selection against the same safety policy used by routing.

        This prevents /api/orchestrator/start-health with an explicit slot_id from
        bypassing disabled slots, allow_start=false, low-headroom protection or
        Hot-Control fast/heavy blocks. A deliberate expert override may pass
        force=True; force never overrides disabled or allow_start=false slots.
        """
        slots = self.slots()
        sid = str(slot_id or "")
        policy = _policy_settings()
        sig = dict(signals or {})
        blockers: List[str] = []
        warnings: List[str] = []
        slot = slots.get(sid)
        if not slot:
            return {"ok": False, "slot_id": sid, "blockers": [f"unknown runtime slot: {sid}"]}
        if not slot.enabled:
            blockers.append("slot is disabled")
        if start_intent and not slot.allow_start:
            blockers.append("slot allow_start=false blocks start-health")
        role = str(slot.role or "").lower()
        policy_blockers: List[str] = []
        if policy.get("respect_hot_control_fast_block") and sig.get("hot_control_fast_blocked") and role in {"fast", "long_context", "benchmark"}:
            policy_blockers.append("Hot-Control fast/heavy block prevents this slot")
        if sig.get("recovery") and policy.get("prefer_recovery_on_critical") and role not in {"stable", "recovery"}:
            policy_blockers.append("critical/dead/unready state prefers stable/recovery slot")
        if sig.get("low_headroom") and not policy.get("allow_activation_when_low_headroom", False) and role not in {"stable", "recovery"}:
            policy_blockers.append("low headroom blocks non-safe slot activation")
        if policy_blockers and force:
            warnings.extend(["force=true override: " + b for b in policy_blockers])
        else:
            blockers.extend(policy_blockers)
        return {
            "ok": not blockers,
            "slot_id": sid,
            "slot": slot.to_dict(),
            "force": bool(force),
            "start_intent": bool(start_intent),
            "blockers": blockers,
            "warnings": warnings,
            "signals": sig,
        }

    def activate(self, slot_id: str, source: str = "api") -> Dict[str, Any]:
        with self._lock:
            slots = self.slots()
            if slot_id not in slots:
                raise ValueError(f"Unknown runtime slot: {slot_id}")
            slot = slots[slot_id]
            if not slot.enabled:
                raise ValueError(f"Runtime slot is disabled: {slot_id}")
            old = self.data.get("active_slot_id")
            self.data["active_slot_id"] = slot_id
            event = self._event("runtime_slot_activated", f"Runtime slot activated: {slot.label}", {"slot_id": slot_id, "old_slot_id": old, "source": source})
            self._save()
            return {"ok": True, "active_slot": slot.to_dict(), "event": event}

    def upsert_slot(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if not bool(_settings().get("allow_custom_slots", True)):
                raise ValueError("Custom runtime slots are disabled by settings.")
            slot = _slot_from_payload(payload, custom_default=True)
            if slot.id in _BUILTIN_SLOTS:
                raise ValueError("Built-in runtime slots cannot be overwritten. Use a custom id.")
            custom = self._custom_slots()
            custom[slot.id] = slot
            self.data["custom_slots"] = [s.to_dict() for s in custom.values()]
            event = self._event("runtime_slot_upserted", f"Runtime slot saved: {slot.label}", {"slot_id": slot.id})
            self._save()
            return {"ok": True, "slot": slot.to_dict(), "event": event, "slots": [s.to_dict() for s in self.slots().values()]}

    def delete_slot(self, slot_id: str) -> Dict[str, Any]:
        with self._lock:
            sid = str(slot_id or "")
            if sid in _BUILTIN_SLOTS:
                raise ValueError("Built-in runtime slots cannot be deleted.")
            custom = self._custom_slots()
            existed = sid in custom
            custom.pop(sid, None)
            self.data["custom_slots"] = [s.to_dict() for s in custom.values()]
            if self.data.get("active_slot_id") == sid:
                self.data["active_slot_id"] = "stable"
            event = self._event("runtime_slot_deleted", f"Runtime slot deleted: {sid}", {"slot_id": sid, "existed": existed})
            self._save()
            return {"ok": True, "deleted": existed, "active_slot_id": self.data.get("active_slot_id"), "event": event, "slots": [s.to_dict() for s in self.slots().values()]}

    def fallback_chain(self, slot_id: str, *, include_start: bool = True) -> Dict[str, Any]:
        slots = self.slots()
        sid = str(slot_id or "")
        if sid not in slots:
            raise ValueError(f"Unknown runtime slot: {sid}")
        max_depth = int(_policy_settings().get("fallback_max_depth", 6))
        seen = set()
        chain: List[Dict[str, Any]] = []
        cur = sid
        depth = 0
        while cur and cur in slots and cur not in seen and depth < max_depth:
            seen.add(cur)
            slot = slots[cur]
            if include_start or depth > 0:
                chain.append(slot.to_dict())
            cur = slot.fallback_slot_id or ""
            depth += 1
        return {"ok": True, "slot_id": sid, "chain": chain, "cycle_detected": bool(cur and cur in seen), "max_depth_reached": depth >= max_depth}

    def route(
        self,
        *,
        prompt: str = "",
        max_tokens: Optional[int] = None,
        operating_mode: str = "auto",
        model_id: Optional[str] = None,
        health_window: Optional[Dict[str, Any]] = None,
        hot_control_state: Optional[Dict[str, Any]] = None,
        learning_context: Optional[Dict[str, Any]] = None,
        top_k: int = 3,
        start_intent: bool = False,
        strictness_mode: Optional[str] = None,
    ) -> Dict[str, Any]:
        sig = _signals(prompt, max_tokens, operating_mode, health_window, hot_control_state)
        try:
            rec = recommend_workload_session(
                prompt=prompt,
                max_tokens=max_tokens,
                operating_mode=operating_mode,
                health_window=health_window or {},
                hot_control_state=hot_control_state or {},
                top_k=max(3, top_k),
                learning_context=learning_context,
            )
        except Exception as exc:
            logger.exception("Session recommendation failed during orchestrator routing")
            rec = {"recommended_session_id": "stable_production", "error": str(exc), "top_recommendations": []}
        recommended_session = str(rec.get("recommended_session_id") or (rec.get("recommended_session") or {}).get("id") or "stable_production")
        ranked = []
        for slot in self.slots().values():
            if not slot.enabled:
                continue
            score, reasons = self._score_slot(slot, sig, recommended_session, model_id, learning_context or {})
            entry = {
                "slot": slot.to_dict(),
                "slot_id": slot.id,
                "score": round(score, 4),
                "reasons": reasons,
                "session": get_workload_session(slot.session_id).to_dict(),
                "target_model_id": model_id or slot.model_id,
                "fallback_slot_id": slot.fallback_slot_id,
            }
            if start_intent and not slot.allow_start:
                entry["start_blocked"] = True
                entry["reasons"] = list(entry["reasons"]) + ["Slot allow_start=false; skipped for start-health."]
                entry["score"] = max(0.0, round(float(entry["score"]) - 0.5, 4))
            ranked.append(entry)
        ranked.sort(key=lambda r: (-float(r.get("score") or 0), int((r.get("slot") or {}).get("priority") or 50), str(r.get("slot_id"))))
        raw_selected = ranked[0] if ranked else None
        selected, policy_report = self._apply_policy(raw_selected, ranked, sig, start_intent=start_intent, strictness_mode=strictness_mode)
        top_n = max(1, min(int(top_k), 10))
        result = {
            "ok": bool(selected),
            "generated_at": _now(),
            "signals": sig,
            "requested_model_id": model_id,
            "recommended_session_id": recommended_session,
            "session_recommendation": rec,
            "selected": selected,
            "selected_before_policy": raw_selected,
            "top_routes": ranked[:top_n],
            "routing_mode": "single_process_slot_orchestration",
            "policy": policy_report,
            "fallback_chain": self.fallback_chain((selected or {}).get("slot_id", "stable"))["chain"] if selected else [],
            "route_confidence": self._route_confidence(selected, ranked),
            "explain": self._explain_route(selected, sig, recommended_session, policy_report, ranked),
        }
        with self._lock:
            self._event("runtime_route_planned", f"Route planned: {(selected or {}).get('slot_id', '-')}", {"selected_slot_id": (selected or {}).get("slot_id"), "raw_selected_slot_id": (raw_selected or {}).get("slot_id"), "recommended_session_id": recommended_session, "signals": sig, "policy": policy_report})
            self._save()
        return result

    def _score_slot(self, slot: RuntimeSlot, sig: Dict[str, Any], recommended_session_id: str, model_id: Optional[str], learning_context: Dict[str, Any]) -> Tuple[float, List[str]]:
        policy = _policy_settings()
        score = 0.2 + (100 - int(slot.priority)) / 300.0
        reasons = [f"Slot role={slot.role}, session={slot.session_id}."]
        role = slot.role.lower()
        if slot.session_id == recommended_session_id:
            score += 0.42
            reasons.append("Matches Session Autopilot recommendation.")
        if sig.get("recovery") and (role == "recovery" or slot.allow_recovery):
            score += 0.65
            reasons.append("Recovery/dead/critical signal prefers recovery slot.")
        elif sig.get("low_headroom") and role in {"stable", "recovery"}:
            score += 0.22
            reasons.append("Low headroom prefers stable/recovery slot.")
        if sig.get("coding") and role in {"coding", "reasoning", "stable"}:
            score += 0.18
            reasons.append("Coding signal fits this slot.")
        if sig.get("reasoning") and role in {"reasoning", "stable"}:
            score += 0.2
            reasons.append("Reasoning signal fits this slot.")
        if sig.get("long_context") and role == "long_context":
            score += 0.28
            reasons.append("Long-context signal fits this slot.")
        if sig.get("benchmark") and role == "benchmark":
            score += 0.35
            reasons.append("Benchmark/autotune signal fits this slot.")
        if sig.get("fast") and role == "fast" and not sig.get("low_headroom"):
            score += 0.25
            reasons.append("Fast short request fits this slot.")
        if model_id and slot.model_id == model_id:
            score += 0.18 if not policy.get("prefer_pinned_model_slots") else 0.28
            reasons.append("Slot is pinned to the requested model.")
        if model_id and slot.model_id and slot.model_id != model_id:
            score -= 0.15
            reasons.append("Slot is pinned to another model.")
        # Session learning context may contain per-session quality scores.
        try:
            session_scores = learning_context.get("session_quality") or learning_context.get("scores") or {}
            quality = session_scores.get(slot.session_id)
            if isinstance(quality, dict):
                quality = quality.get("quality_score") or quality.get("quality") or quality.get("score")
            if quality is not None:
                q = float(quality)
                score += max(-0.15, min(0.15, (q - 0.5) * 0.25))
                reasons.append(f"Session learning quality signal considered: {q:.2f}.")
        except Exception:
            pass
        # v2.2 Slot Experience: per-slot quality is stronger than session-only
        # hints because it reflects the actual routed slot on this model/HW.
        try:
            slot_scores = learning_context.get("slot_quality") or learning_context.get("slot_scores") or {}
            quality = slot_scores.get(slot.id)
            if isinstance(quality, dict):
                quality = quality.get("quality_score") or quality.get("quality") or quality.get("score")
            if quality is not None:
                q = float(quality)
                score += max(-0.22, min(0.22, (q - 0.5) * 0.38))
                reasons.append(f"Slot experience quality signal considered: {q:.2f}.")
        except Exception:
            pass
        if sig.get("low_headroom") and role in {"fast", "long_context", "benchmark"}:
            score -= 0.25
            reasons.append("Low headroom penalizes fast/long/benchmark slots.")
        if sig.get("hot_control_fast_blocked") and role in {"fast", "long_context", "benchmark"}:
            score -= 0.35
            reasons.append("Hot-Control fast/heavy block penalizes this slot.")
        return max(0.0, min(1.5, score)), reasons

    def _apply_policy(self, selected: Optional[Dict[str, Any]], ranked: List[Dict[str, Any]], sig: Dict[str, Any], *, start_intent: bool = False, strictness_mode: Optional[str] = None) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        policy = _policy_settings_for(strictness_mode)
        report: Dict[str, Any] = {
            "enabled": bool(policy.get("enabled", True)),
            "applied": False,
            "selected_slot_id_before_policy": (selected or {}).get("slot_id"),
            "selected_slot_id_after_policy": (selected or {}).get("slot_id"),
            "activation_allowed": True,
            "activation_blockers": [],
            "fallback_applied": False,
            "reasons": [],
            "score_margin": self._score_margin(ranked),
            "strictness_mode": policy.get("strictness_mode", "balanced"),
        }
        if not selected or not policy.get("enabled", True):
            return selected, report

        def unsafe(entry: Dict[str, Any]) -> bool:
            role = str((entry.get("slot") or {}).get("role") or "").lower()
            if start_intent and entry.get("start_blocked"):
                return True
            if policy.get("respect_hot_control_fast_block") and sig.get("hot_control_fast_blocked") and role in {"fast", "long_context", "benchmark"}:
                return True
            if sig.get("recovery") and policy.get("prefer_recovery_on_critical") and role not in {"recovery", "stable"}:
                return True
            if sig.get("low_headroom") and role in {"fast", "long_context", "benchmark"}:
                return True
            return False

        if unsafe(selected):
            fallback = self._find_safe_fallback(selected, ranked, sig, start_intent=start_intent)
            if fallback:
                report["applied"] = True
                report["fallback_applied"] = True
                report["reasons"].append(f"Policy moved route from {selected.get('slot_id')} to {fallback.get('slot_id')}.")
                selected = fallback

        score = float((selected or {}).get("score") or 0)
        margin = float(report.get("score_margin") or 0)
        if score < float(policy.get("min_route_score_for_activation", 0.55)):
            report["activation_allowed"] = False
            report["activation_blockers"].append("selected route score is below activation threshold")
        if margin < float(policy.get("min_route_margin_for_activation", 0.06)) and len(ranked) > 1:
            report["activation_allowed"] = False
            report["activation_blockers"].append("top route margin is too small; ask user or keep current slot")
        if policy.get("manual_only"):
            report["activation_allowed"] = False
            report["activation_blockers"].append("policy strictness manual_only blocks automatic activation")
        if sig.get("low_headroom") and not policy.get("allow_activation_when_low_headroom", False):
            role = str(((selected or {}).get("slot") or {}).get("role") or "").lower()
            if role not in {"stable", "recovery"}:
                report["activation_allowed"] = False
                report["activation_blockers"].append("low headroom blocks non-safe slot activation")
        report["selected_slot_id_after_policy"] = (selected or {}).get("slot_id")
        return selected, report

    def _find_safe_fallback(self, selected: Dict[str, Any], ranked: List[Dict[str, Any]], sig: Dict[str, Any], *, start_intent: bool = False) -> Optional[Dict[str, Any]]:
        slots = self.slots()
        sid = str(selected.get("slot_id") or "")
        chain = self.fallback_chain(sid).get("chain") or []
        preferred_ids = [str(s.get("id")) for s in chain[1:]]
        if sig.get("recovery"):
            preferred_ids = ["recovery", "stable"] + preferred_ids
        elif sig.get("low_headroom"):
            preferred_ids = ["stable", "recovery"] + preferred_ids
        by_id = {r.get("slot_id"): r for r in ranked}
        for pid in preferred_ids:
            entry = by_id.get(pid)
            slot = slots.get(pid)
            if not entry or not slot or not slot.enabled:
                continue
            role = str(slot.role or "").lower()
            if start_intent and not slot.allow_start:
                continue
            if sig.get("hot_control_fast_blocked") and role in {"fast", "long_context", "benchmark"}:
                continue
            if sig.get("low_headroom") and role in {"fast", "long_context", "benchmark"}:
                continue
            return entry
        for entry in ranked:
            slot = entry.get("slot") or {}
            role = str(slot.get("role") or "").lower()
            if start_intent and not bool(slot.get("allow_start", True)):
                continue
            if role in {"stable", "recovery"}:
                return entry
        return selected

    def _score_margin(self, ranked: List[Dict[str, Any]]) -> float:
        if len(ranked) < 2:
            return 1.0
        return round(float(ranked[0].get("score") or 0) - float(ranked[1].get("score") or 0), 4)

    def _route_confidence(self, selected: Optional[Dict[str, Any]], ranked: List[Dict[str, Any]]) -> float:
        if not selected:
            return 0.0
        score = float(selected.get("score") or 0)
        margin = self._score_margin(ranked)
        return round(max(0.0, min(1.0, score / 1.5 * 0.75 + min(margin, 0.5) * 0.5)), 4)

    def _explain_route(self, selected: Optional[Dict[str, Any]], sig: Dict[str, Any], recommended_session_id: str, policy_report: Dict[str, Any], ranked: List[Dict[str, Any]]) -> List[str]:
        if not selected:
            return ["No route selected."]
        slot = selected.get("slot") or {}
        out = [f"Selected slot '{slot.get('label')}' because it best matches session '{recommended_session_id}' under current policy."]
        out.extend((selected.get("reasons") or [])[: int(_policy_settings().get("explain_top_n", 3))])
        if policy_report.get("fallback_applied"):
            out.extend(policy_report.get("reasons") or [])
        if sig.get("low_headroom"):
            out.append("Low VRAM/runtime pressure was considered before selecting the slot.")
        if not policy_report.get("activation_allowed", True):
            out.append("Automatic activation is blocked: " + "; ".join(policy_report.get("activation_blockers") or []))
        return out

    def simulate(self, scenario: str = "low_vram", **kwargs: Any) -> Dict[str, Any]:
        scenario = str(scenario or "low_vram").lower()
        health = {"latest_status": "healthy"}
        hot = {"active": False, "fast_mode_blocked": False}
        if scenario in {"low_vram", "low"}:
            health = {"latest_status": "low_vram"}
            hot = {"active": True, "fast_mode_blocked": True, "source": "simulation_low_vram"}
        elif scenario in {"critical_vram", "critical", "dead", "unready"}:
            health = {"latest_status": "critical_vram" if "critical" in scenario else "dead"}
            hot = {"active": True, "fast_mode_blocked": True, "source": "simulation_critical"}
        elif scenario == "idle":
            health = {"latest_status": "idle"}
        route = self.route(
            prompt=str(kwargs.get("prompt") or ""),
            max_tokens=kwargs.get("max_tokens"),
            operating_mode=str(kwargs.get("operating_mode") or "auto"),
            model_id=kwargs.get("model_id"),
            health_window=kwargs.get("health_window") or health,
            hot_control_state=kwargs.get("hot_control_state") or hot,
            learning_context=kwargs.get("learning_context") or {},
            top_k=int(kwargs.get("top_k") or 3),
            start_intent=bool(kwargs.get("start_intent", False)),
            strictness_mode=kwargs.get("strictness_mode"),
        )
        return {"ok": True, "scenario": scenario, "route": route, "policy": self.policy()}

    def events(self, limit: int = 100) -> List[Dict[str, Any]]:
        return list(self.data.get("events", []))[-max(1, min(int(limit), 1000)):]

    def _event(self, event_type: str, summary: str, data: Dict[str, Any]) -> Dict[str, Any]:
        event = {"timestamp": _now(), "type": event_type, "summary": summary, "data": data}
        self.data.setdefault("events", []).append(event)
        return event

    def to_dict(self) -> Dict[str, Any]:
        return self.status()
