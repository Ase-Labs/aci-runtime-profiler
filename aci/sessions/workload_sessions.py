from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from aci.config import DATA_DIR, ROOT, load_json, save_json, load_settings
from aci.modes.operating_modes import MODES, normalize_mode_id

_SESSION_ID_RE = re.compile(r"^[a-z][a-z0-9_\-]{1,63}$")
_CUSTOM_PATH = DATA_DIR / "workload_sessions.custom.json"


def _custom_path() -> Path:
    try:
        cfg = (load_settings().get("workload_sessions") or {})
        raw = str(cfg.get("custom_sessions_file") or "data/workload_sessions.custom.json")
        path = Path(raw)
        return path if path.is_absolute() else ROOT / path
    except Exception:
        return _CUSTOM_PATH


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def workload_session_settings() -> Dict[str, Any]:
    try:
        return dict((load_settings().get("workload_sessions") or {}))
    except Exception:
        return {}


def custom_sessions_enabled() -> bool:
    return bool(workload_session_settings().get("allow_custom_sessions", True))


def session_autopilot_enabled() -> bool:
    return bool(workload_session_settings().get("session_autopilot_enabled", True))


def session_autopilot_rank_custom_enabled() -> bool:
    return bool(workload_session_settings().get("session_autopilot_rank_custom", True))


def session_events_max() -> int:
    try:
        return max(50, min(int(workload_session_settings().get("session_events_max", 500)), 5000))
    except Exception:
        return 500


def session_autopilot_min_confidence() -> float:
    try:
        return max(0.0, min(float(workload_session_settings().get("session_autopilot_min_confidence_for_activation", 0.75)), 1.0))
    except Exception:
        return 0.75


def session_autopilot_switch_cooldown_s() -> int:
    try:
        return max(0, min(int(workload_session_settings().get("session_autopilot_auto_switch_cooldown_s", 300)), 86400))
    except Exception:
        return 300


def session_autopilot_switch_mode() -> str:
    mode = str(workload_session_settings().get("session_autopilot_auto_switch_mode", "recommend") or "recommend").strip().lower()
    return mode if mode in {"off", "recommend", "auto_switch_safe", "auto_switch_all"} else "recommend"


def session_learning_enabled_setting() -> bool:
    cfg = workload_session_settings().get("session_learning") or {}
    if isinstance(cfg, dict):
        return bool(cfg.get("enabled", True))
    return True


def session_learning_weight() -> float:
    cfg = workload_session_settings().get("session_learning") or {}
    try:
        return max(0.0, min(float((cfg or {}).get("ranking_weight", 0.18)), 0.5))
    except Exception:
        return 0.18


def normalize_custom_operating_mode(value: str | None) -> tuple[str, Optional[str]]:
    raw = str(value or "auto").strip().lower()[:64]
    normalized = normalize_mode_id(raw)
    if raw and raw not in MODES:
        return normalized, f"Unknown operating_mode '{raw}'; using '{normalized}'."
    return normalized or "auto", None


@dataclass(frozen=True)
class WorkloadSession:
    id: str
    label: str
    description: str
    operating_mode: str
    default_max_tokens: int
    allow_fast: bool = True
    allow_autotune: bool = True
    allow_canary: bool = True
    prefer_hot_control: bool = True
    risk_bias: str = "balanced"
    notes: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    source: str = "built_in"
    custom: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


_BUILTIN_SESSIONS: Dict[str, WorkloadSession] = {
    "stable_production": WorkloadSession(
        id="stable_production",
        label="Stabile Arbeit",
        description="Für wichtige lokale KI-Arbeit: stabil, erklärbar, mit vorsichtigen Defaults.",
        operating_mode="stable",
        default_max_tokens=256,
        allow_fast=False,
        allow_autotune=False,
        allow_canary=True,
        risk_bias="stability",
        notes=["Fast-/Long-Context-Upgrades bleiben Empfehlung.", "Hot-Control darf weich drosseln."],
    ),
    "fast_chat": WorkloadSession(
        id="fast_chat",
        label="Schneller Chat",
        description="Kurze Antworten und schnelle Interaktion, solange genug Headroom vorhanden ist.",
        operating_mode="fast",
        default_max_tokens=192,
        allow_fast=True,
        allow_autotune=False,
        allow_canary=True,
        risk_bias="speed",
    ),
    "coding": WorkloadSession(
        id="coding",
        label="Coding",
        description="Code-Antworten mit moderatem Kontext und längeren Outputs.",
        operating_mode="coding",
        default_max_tokens=768,
        allow_fast=False,
        allow_autotune=False,
        allow_canary=True,
        risk_bias="quality",
    ),
    "reasoning": WorkloadSession(
        id="reasoning",
        label="Reasoning / schweres Denken",
        description="Für Modelle mit reasoning_content und längerer Denkphase.",
        operating_mode="reasoning",
        default_max_tokens=1024,
        allow_fast=False,
        allow_autotune=False,
        allow_canary=True,
        risk_bias="quality",
        notes=["Leerer content bei reasoning_content ist nicht automatisch ein Startfehler."],
    ),
    "long_context": WorkloadSession(
        id="long_context",
        label="Langer Kontext",
        description="Für Dokumente und lange Chats. Geschwindigkeit wird zugunsten von Kontext reduziert.",
        operating_mode="long_context",
        default_max_tokens=768,
        allow_fast=False,
        allow_autotune=False,
        allow_canary=True,
        risk_bias="memory",
    ),
    "benchmark": WorkloadSession(
        id="benchmark",
        label="Benchmark / Profiltest",
        description="Für kontrollierte Tests und Autotuning mit Canary-Grenzen.",
        operating_mode="auto",
        default_max_tokens=128,
        allow_fast=True,
        allow_autotune=True,
        allow_canary=True,
        risk_bias="lab",
        notes=["Respektiert Hot-Control-Pausen und Fast-Block."],
    ),
    "laptop_saver": WorkloadSession(
        id="laptop_saver",
        label="Laptop-schonend",
        description="Für kleine Systeme: stabil, kühl, weniger Speicher- und Antwortlast.",
        operating_mode="laptop_saver",
        default_max_tokens=128,
        allow_fast=False,
        allow_autotune=False,
        allow_canary=False,
        risk_bias="low_power",
    ),
    "recovery": WorkloadSession(
        id="recovery",
        label="Recovery",
        description="Für instabile Zustände: nur sichere Profile und kurze Tests.",
        operating_mode="recovery",
        default_max_tokens=96,
        allow_fast=False,
        allow_autotune=False,
        allow_canary=True,
        risk_bias="recovery",
    ),
}


def _validate_session_payload(payload: Dict[str, Any], *, require_id: bool = True) -> Dict[str, Any]:
    data = dict(payload or {})
    sid = str(data.get("id") or "").strip()
    if require_id and not _SESSION_ID_RE.match(sid):
        raise ValueError("Session id must match ^[a-z][a-z0-9_-]{1,63}$")
    label = str(data.get("label") or sid or "Custom Session").strip()[:120]
    description = str(data.get("description") or "Benutzerdefinierte Workload Session.").strip()[:1000]
    operating_mode, mode_warning = normalize_custom_operating_mode(data.get("operating_mode"))
    try:
        default_max_tokens = max(1, min(8192, int(data.get("default_max_tokens", 256))))
    except Exception:
        default_max_tokens = 256
    notes = data.get("notes") or []
    if not isinstance(notes, list):
        notes = [str(notes)]
    warnings = []
    if isinstance(data.get("warnings"), list):
        warnings.extend([str(w)[:500] for w in data.get("warnings", [])[:20]])
    if mode_warning:
        warnings.append(mode_warning)
    return {
        "id": sid,
        "label": label or sid,
        "description": description,
        "operating_mode": operating_mode or "auto",
        "default_max_tokens": default_max_tokens,
        "allow_fast": bool(data.get("allow_fast", True)),
        "allow_autotune": bool(data.get("allow_autotune", True)),
        "allow_canary": bool(data.get("allow_canary", True)),
        "prefer_hot_control": bool(data.get("prefer_hot_control", True)),
        "risk_bias": str(data.get("risk_bias") or "custom")[:64],
        "notes": [str(n)[:500] for n in notes[:20]],
        "warnings": warnings,
    }


def _custom_store(path: Optional[Path] = None) -> Dict[str, Any]:
    path = path or _custom_path()
    data = load_json(path, {"version": 1, "sessions": [], "updated_at": None})
    if not isinstance(data, dict):
        data = {"version": 1, "sessions": [], "updated_at": None}
    data.setdefault("version", 1)
    data.setdefault("sessions", [])
    return data


def load_custom_workload_sessions(path: Optional[Path] = None) -> Dict[str, WorkloadSession]:
    store = _custom_store(path)
    result: Dict[str, WorkloadSession] = {}
    if not custom_sessions_enabled():
        return result
    for raw in store.get("sessions") or []:
        try:
            data = _validate_session_payload(raw)
            if data["id"] in _BUILTIN_SESSIONS:
                # Built-ins are intentionally immutable; custom sessions should use distinct ids.
                continue
            result[data["id"]] = WorkloadSession(**data, source="custom", custom=True)
        except Exception:
            continue
    return result


def save_custom_workload_sessions(sessions: Dict[str, WorkloadSession], path: Optional[Path] = None) -> Dict[str, Any]:
    path = path or _custom_path()
    payload = {
        "version": 1,
        "updated_at": _now(),
        "sessions": [s.to_dict() for s in sessions.values() if s.custom],
    }
    save_json(path, payload)
    return payload


def all_workload_sessions() -> Dict[str, WorkloadSession]:
    sessions = dict(_BUILTIN_SESSIONS)
    sessions.update(load_custom_workload_sessions())
    return sessions


def list_workload_sessions(include_custom: bool = True) -> List[Dict[str, Any]]:
    sessions = all_workload_sessions() if include_custom else dict(_BUILTIN_SESSIONS)
    return [s.to_dict() for s in sessions.values()]


def get_workload_session(session_id: str | None) -> WorkloadSession:
    sid = str(session_id or "stable_production")
    sessions = all_workload_sessions()
    return sessions.get(sid) or sessions["stable_production"]


def is_known_workload_session(session_id: str | None) -> bool:
    return str(session_id or "") in all_workload_sessions()


def upsert_custom_workload_session(payload: Dict[str, Any]) -> Dict[str, Any]:
    if not custom_sessions_enabled():
        raise ValueError("Custom workload sessions are disabled by settings.workload_sessions.allow_custom_sessions.")
    data = _validate_session_payload(payload)
    if data["id"] in _BUILTIN_SESSIONS:
        raise ValueError("Built-in workload sessions cannot be overwritten. Use a custom id.")
    custom = load_custom_workload_sessions()
    session = WorkloadSession(**data, source="custom", custom=True)
    custom[session.id] = session
    save_custom_workload_sessions(custom)
    return session.to_dict()


def delete_custom_workload_session(session_id: str) -> Dict[str, Any]:
    if not custom_sessions_enabled():
        raise ValueError("Custom workload sessions are disabled by settings.workload_sessions.allow_custom_sessions.")
    sid = str(session_id or "").strip()
    if sid in _BUILTIN_SESSIONS:
        raise ValueError("Built-in workload sessions cannot be deleted.")
    custom = load_custom_workload_sessions()
    existed = sid in custom
    custom.pop(sid, None)
    save_custom_workload_sessions(custom)
    return {"deleted": existed, "session_id": sid}


def export_workload_sessions(include_builtins: bool = True, include_custom: bool = True) -> Dict[str, Any]:
    sessions: List[Dict[str, Any]] = []
    include_custom = bool(include_custom and custom_sessions_enabled())
    if include_builtins:
        sessions.extend([s.to_dict() for s in _BUILTIN_SESSIONS.values()])
    if include_custom:
        sessions.extend([s.to_dict() for s in load_custom_workload_sessions().values()])
    return {"version": 1, "exported_at": _now(), "sessions": sessions}


def import_custom_workload_sessions(payload: Dict[str, Any], *, replace: bool = False) -> Dict[str, Any]:
    if not custom_sessions_enabled():
        raise ValueError("Custom workload sessions are disabled by settings.workload_sessions.allow_custom_sessions.")
    raw_sessions = payload.get("sessions") if isinstance(payload, dict) else None
    if raw_sessions is None and isinstance(payload, list):
        raw_sessions = payload
    if not isinstance(raw_sessions, list):
        raise ValueError("Import payload must contain a sessions list.")
    custom = {} if replace else load_custom_workload_sessions()
    imported: List[str] = []
    skipped: List[Dict[str, Any]] = []
    for raw in raw_sessions:
        try:
            data = _validate_session_payload(raw)
            if data["id"] in _BUILTIN_SESSIONS:
                skipped.append({"id": data["id"], "reason": "built_in_immutable"})
                continue
            session = WorkloadSession(**data, source="custom", custom=True)
            custom[session.id] = session
            imported.append(session.id)
        except Exception as exc:
            skipped.append({"id": str((raw or {}).get("id", "")) if isinstance(raw, dict) else "", "reason": str(exc)})
    save_custom_workload_sessions(custom)
    return {"imported": imported, "skipped": skipped, "count": len(imported)}



def _signal_context(prompt: str, max_tokens: Optional[int], operating_mode: str, health_window: Dict[str, Any], hot_control_state: Dict[str, Any]) -> Dict[str, Any]:
    text = (prompt or "").lower()
    tokens = int(max_tokens or 0)
    mode = str(operating_mode or "auto").strip().lower()
    status = str(health_window.get("latest_status") or health_window.get("status_level") or "").strip().lower()
    hot_active = bool(hot_control_state.get("active"))
    coding = mode in {"coding", "code"} or any(k in text for k in ["code", "python", "powershell", "javascript", "typescript", "bug", "stacktrace", "funktion", "klasse", "debug", "refactor"])
    reasoning = mode == "reasoning" or any(k in text for k in ["reason", "reasoning", "denke", "analysiere", "beweise", "argumentiere", "schritt", "logik", "warum", "bewerte"])
    long_context = mode == "long_context" or len(prompt or "") > 6000 or tokens >= 768 or any(k in text for k in ["langes dokument", "zusammenfassen", "kontext", "pdf", "bericht", "transkript"])
    fast = mode == "fast" or (len(prompt or "") < 300 and tokens and tokens <= 192)
    benchmark = mode == "benchmark" or any(k in text for k in ["benchmark", "autotune", "profiltest", "tokens/s", "testen"])
    recovery = status in {"dead", "starting_or_unready"} or "recovery" in mode or any(k in text for k in ["recovery", "kaputt", "startet nicht", "oom", "out of memory"])
    low_headroom = hot_active or status in {"low_vram", "critical_vram", "dead", "starting_or_unready"}
    return {
        "text": text,
        "tokens": tokens,
        "mode": mode,
        "status": status,
        "hot_active": hot_active,
        "coding": coding,
        "reasoning": reasoning,
        "long_context": long_context,
        "fast": fast,
        "benchmark": benchmark,
        "recovery": recovery,
        "low_headroom": low_headroom,
        "prompt_chars": len(prompt or ""),
    }


def _text_match_score(session: WorkloadSession, text: str) -> tuple[float, List[str]]:
    if not text:
        return 0.0, []
    hay = " ".join([session.id, session.label, session.description, session.operating_mode, session.risk_bias] + list(session.notes or [])).lower()
    raw_words = re.findall(r"[a-zA-ZäöüÄÖÜß0-9_\-]{4,}", hay)
    stop = {"session", "custom", "workload", "lokale", "local", "eine", "mein", "meine", "arbeit", "defaults", "with", "true", "false", "auto"}
    words = []
    for w in raw_words:
        w = w.lower()
        if w not in stop and w not in words:
            words.append(w)
    hits = [w for w in words[:40] if w in text]
    if not hits:
        return 0.0, []
    score = min(0.18, 0.04 * len(hits))
    return score, ["Session-Beschreibung/Notizen passen zum Prompt: " + ", ".join(hits[:5]) + "."]


def _learning_score(session: WorkloadSession, learning_context: Optional[Dict[str, Any]]) -> tuple[float, List[str], Optional[Dict[str, Any]]]:
    if not learning_context or not learning_context.get("enabled", True) or not session_learning_enabled_setting():
        return 0.0, [], None
    aggs = learning_context.get("aggregates") or {}
    totals = learning_context.get("session_totals") or {}
    model_id = str(learning_context.get("model_id") or "*")
    hw = str(learning_context.get("hardware_fingerprint") or "*")
    keys = [f"{session.id}|{model_id}|{hw}", f"{session.id}|{model_id}|*", f"{session.id}|*|*"]
    hint = None
    for key in keys:
        if key in aggs:
            hint = dict(aggs[key])
            break
    if hint is None and session.id in totals:
        hint = dict(totals[session.id])
    if not hint:
        return 0.0, [], None
    quality = float(hint.get("quality_score") or 0.0)
    samples = int(hint.get("sample_count", 0) or 0)
    failures = int(hint.get("failure_count", 0) or 0)
    warnings = int(hint.get("warning_count", 0) or 0)
    weight = session_learning_weight()
    bonus = weight * (quality - 0.50)
    if samples >= 3 and quality >= 0.75:
        bonus += min(0.08, 0.015 * samples)
    if failures and quality < 0.45:
        bonus -= min(0.16, 0.04 * failures)
    if warnings and quality < 0.70:
        bonus -= min(0.08, 0.02 * warnings)
    reasons: List[str] = []
    if samples > 0:
        if bonus >= 0.03:
            reasons.append(f"Session Learning: bisher stabil ({samples} Samples, quality={quality:.2f}).")
        elif bonus <= -0.03:
            reasons.append(f"Session Learning: bisher riskant ({samples} Samples, quality={quality:.2f}).")
        else:
            reasons.append(f"Session Learning: neutrale Erfahrung ({samples} Samples, quality={quality:.2f}).")
    return bonus, reasons, hint


def _score_session(session: WorkloadSession, ctx: Dict[str, Any], learning_context: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    score = 0.40
    reasons: List[str] = []
    mode = session.operating_mode
    risk = str(session.risk_bias or "balanced").lower()

    if session.id == "stable_production":
        score += 0.08
        reasons.append("Stabile Arbeit ist der sichere Default.")

    if ctx["recovery"]:
        if mode == "recovery" or session.id == "recovery" or risk == "recovery":
            score += 0.50
            reasons.append("Runtime/Prompt deutet auf Recovery oder instabilen Zustand hin.")
        else:
            score -= 0.20

    if ctx["low_headroom"]:
        if mode == "laptop_saver" or risk == "low_power":
            score += 0.42
            reasons.append("Hot-Control/Healthwatch deutet auf wenig Headroom; Laptop-schonende Session bevorzugt.")
        elif mode == "recovery" or risk == "recovery":
            score += 0.18
            reasons.append("Recovery bleibt als vorsichtige Alternative verfügbar.")
        elif risk == "memory":
            score += 0.16
            reasons.append("Speicherbewusste Session passt teilweise zu wenig Headroom.")
        if session.allow_fast:
            score -= 0.15
            reasons.append("Fast ist bei wenig Headroom weniger passend.")

    if ctx["benchmark"]:
        if session.id == "benchmark" or risk == "lab" or session.allow_autotune:
            score += 0.42
            reasons.append("Benchmark-/Autotune-Ziel passt zu dieser Session.")

    if ctx["coding"]:
        if mode == "coding" or "coding" in session.id or "code" in session.label.lower() or "coding" in session.description.lower():
            score += 0.42
            reasons.append("Prompt oder Betriebsmodus sieht nach Coding aus.")
        elif risk == "quality":
            score += 0.10

    if ctx["reasoning"]:
        if mode == "reasoning" or "reason" in session.id or "reason" in session.label.lower() or "denken" in session.label.lower():
            score += 0.40
            reasons.append("Prompt verlangt Analyse/Reasoning oder längere Denkantwort.")
        elif risk == "quality":
            score += 0.12

    if ctx["long_context"]:
        if mode == "long_context" or risk == "memory" or session.default_max_tokens >= 768:
            score += 0.34
            reasons.append("Langer Prompt oder hoher Output-Wunsch erkannt.")
        if session.allow_fast:
            score -= 0.05

    if ctx["fast"] and not ctx["low_headroom"]:
        if mode == "fast" or risk == "speed" or session.id == "fast_chat":
            score += 0.32
            reasons.append("Kurzer Prompt mit kleinem Output passt zu schneller Chat-Session.")

    text_score, text_reasons = _text_match_score(session, ctx["text"])
    score += text_score
    reasons.extend(text_reasons)

    if session.custom:
        # Custom Sessions are user intent. Give a small boost when they otherwise
        # match, but do not let an unrelated custom session win by default.
        if score >= 0.70:
            score += 0.08
            reasons.append("Benutzerdefinierte Session passt zum erkannten Ziel und wird bevorzugt.")
        else:
            score += 0.01

    if not session.allow_canary and ctx["benchmark"]:
        score -= 0.18
        reasons.append("Canary ist in dieser Session deaktiviert; weniger passend für Tests.")
    if not session.allow_autotune and ctx["benchmark"]:
        score -= 0.12
    if not session.allow_fast and ctx["fast"] and not ctx["low_headroom"]:
        score -= 0.10

    learn_score, learn_reasons, learn_hint = _learning_score(session, learning_context)
    if learn_score:
        score += learn_score
        reasons.extend(learn_reasons)

    score = max(0.01, min(0.97, score))
    if not reasons:
        reasons.append("Keine starke Speziallast erkannt; diese Session bleibt eine mögliche Option.")
    return {
        "session_id": session.id,
        "session": session.to_dict(),
        "score": round(score, 4),
        "confidence": round(score, 4),
        "reasons": reasons[:6],
    }


def recommend_workload_session(
    prompt: str = "",
    max_tokens: Optional[int] = None,
    operating_mode: str = "auto",
    health_window: Optional[Dict[str, Any]] = None,
    hot_control_state: Optional[Dict[str, Any]] = None,
    top_k: int = 3,
    learning_context: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if not session_autopilot_enabled():
        return {
            "enabled": False,
            "recommended_session_id": None,
            "recommended_session": None,
            "confidence": 0.0,
            "top_recommendations": [],
            "reasons": ["Session Autopilot is disabled by settings.workload_sessions.session_autopilot_enabled."],
            "input": {"operating_mode": operating_mode, "max_tokens": max_tokens, "prompt_chars": len(prompt or "")},
        }
    try:
        cfg = workload_session_settings()
        if top_k == 3:
            top_k = int(cfg.get("session_autopilot_top_k", 3))
    except Exception:
        top_k = 3
    top_k = max(1, min(int(top_k or 3), 10))
    health_window = health_window or {}
    hot_control_state = hot_control_state or {}
    ctx = _signal_context(prompt, max_tokens, operating_mode, health_window, hot_control_state)
    rank_custom = session_autopilot_rank_custom_enabled()
    sessions = all_workload_sessions() if rank_custom else dict(_BUILTIN_SESSIONS)
    scored = [_score_session(s, ctx, learning_context=learning_context) for s in sessions.values()]
    scored.sort(key=lambda x: (float(x.get("score", 0)), bool(x.get("session", {}).get("custom"))), reverse=True)
    top = scored[:top_k]
    best = top[0] if top else _score_session(get_workload_session("stable_production"), ctx, learning_context=learning_context)
    return {
        "enabled": True,
        "recommended_session_id": best["session_id"],
        "recommended_session": best["session"],
        "confidence": best["confidence"],
        "reasons": best["reasons"],
        "top_recommendations": top,
        "ranking_count": len(scored),
        "settings": {
            "rank_custom": rank_custom,
            "auto_switch_mode": session_autopilot_switch_mode(),
            "min_confidence_for_activation": session_autopilot_min_confidence(),
            "auto_switch_cooldown_s": session_autopilot_switch_cooldown_s(),
            "session_learning_enabled": bool(learning_context.get("enabled", True)) if isinstance(learning_context, dict) else session_learning_enabled_setting(),
            "session_learning_weight": session_learning_weight(),
        },
        "input": {
            "operating_mode": operating_mode,
            "max_tokens": max_tokens,
            "prompt_chars": len(prompt or ""),
            "health_status": ctx.get("status") or None,
            "hot_control_active": bool(hot_control_state.get("active")),
            "signals": {k: v for k, v in ctx.items() if k not in {"text"}},
            "learning_model_id": (learning_context or {}).get("model_id") if isinstance(learning_context, dict) else None,
            "learning_hardware_fingerprint": (learning_context or {}).get("hardware_fingerprint") if isinstance(learning_context, dict) else None,
        },
    }

def session_request_defaults(session_id: str | None, requested_max_tokens: Optional[int] = None, hot_defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    session = get_workload_session(session_id)
    user_max_tokens_provided = requested_max_tokens is not None
    resolved_requested = int(requested_max_tokens if user_max_tokens_provided else session.default_max_tokens)
    hot_defaults = dict(hot_defaults or {})
    hot_effective = int(hot_defaults.get("effective_max_tokens", resolved_requested))
    effective = min(hot_effective, resolved_requested)
    fast_allowed = bool(hot_defaults.get("fast_mode_allowed", True)) and session.allow_fast
    autotune_allowed = bool(hot_defaults.get("autotuning_allowed", True)) and session.allow_autotune
    canary_allowed = bool(hot_defaults.get("canary_allowed", True)) and session.allow_canary
    return {
        "session": session.to_dict(),
        "session_id": session.id,
        "requested_max_tokens": requested_max_tokens,
        "resolved_requested_max_tokens": resolved_requested,
        "session_default_max_tokens": session.default_max_tokens,
        "user_max_tokens_provided": user_max_tokens_provided,
        "effective_max_tokens": max(1, effective),
        "operating_mode": session.operating_mode,
        "fast_mode_allowed": fast_allowed,
        "autotuning_allowed": autotune_allowed,
        "canary_allowed": canary_allowed,
        "hot_control": hot_defaults,
        "hot_control_cap": hot_defaults.get("max_tokens_cap"),
        "explain": _explain(session, hot_defaults, fast_allowed, autotune_allowed, canary_allowed, user_max_tokens_provided),
    }


def _explain(session: WorkloadSession, hot_defaults: Dict[str, Any], fast_allowed: bool, autotune_allowed: bool, canary_allowed: bool, user_max_tokens_provided: bool = False) -> List[str]:
    reasons = [f"Workload-Session '{session.label}' setzt operating_mode={session.operating_mode}."]
    if session.custom:
        reasons.append("Diese Session stammt aus data/workload_sessions.custom.json.")
    if user_max_tokens_provided:
        reasons.append("Explizites max_tokens des Nutzers wird respektiert; Hot-Control darf nur senken.")
    else:
        reasons.append(f"Kein max_tokens gesetzt; Session-Default {session.default_max_tokens} wird verwendet.")
    if not session.allow_fast:
        reasons.append("Fast-/Heavy-Upgrades sind für diese Session standardmäßig gesperrt.")
    if not session.allow_autotune:
        reasons.append("Autotuning ist für diese Session nicht automatisch aktiv.")
    if hot_defaults.get("active"):
        reasons.append("Active Hot-Control ist aktiv und kann Request-Defaults weiter drosseln.")
    if not fast_allowed:
        reasons.append("Fast-Modus ist aktuell nicht erlaubt.")
    if not autotune_allowed:
        reasons.append("Autotuning ist aktuell nicht erlaubt.")
    if not canary_allowed:
        reasons.append("Canary-Tests sind aktuell nicht erlaubt.")
    return reasons + list(session.notes)



def session_runtime_policy(session_id: str | None, hot_defaults: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    defaults = session_request_defaults(session_id, None, hot_defaults or {})
    session = defaults["session"]
    return {
        "session_id": session["id"],
        "operating_mode": defaults["operating_mode"],
        "default_max_tokens": session["default_max_tokens"],
        "effective_max_tokens": defaults["effective_max_tokens"],
        "fast_mode_allowed": defaults["fast_mode_allowed"],
        "autotuning_allowed": defaults["autotuning_allowed"],
        "canary_allowed": defaults["canary_allowed"],
        "risk_bias": session.get("risk_bias", "balanced"),
        "custom": bool(session.get("custom")),
        "explain": defaults.get("explain", []),
    }
