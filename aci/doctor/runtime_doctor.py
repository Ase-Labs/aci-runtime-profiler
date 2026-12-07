from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional
import copy

from aci.benchmark.runtime_health import check_runtime_health
from aci.hardware.hardware_profiler import get_hardware_profile, vram_headroom
from aci.healing.error_classifier import classify_error
from aci.healing.self_healing_advisor import suggest_for_error
from aci.memory.known_combinations import TRUST_ORDER, KnownCombinationMemory
from aci.memory.profile_memory import ProfileMemory
from aci.models import RuntimeProfile


@dataclass
class DoctorFinding:
    severity: str
    code: str
    title: str
    detail: str
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RuntimeDoctorReport:
    ok: bool
    timestamp: str
    status: str
    summary: str
    active_profile: Optional[Dict[str, Any]]
    runtime_health: Optional[Dict[str, Any]]
    latest_healthwatch: Optional[Dict[str, Any]]
    hardware_headroom: Dict[str, Any]
    known_profile_status: Optional[Dict[str, Any]]
    findings: List[DoctorFinding] = field(default_factory=list)
    next_actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["findings"] = [f.to_dict() for f in self.findings]
        return data


def diagnose_runtime(
    runner: Any,
    healthwatch: Any | None = None,
    known_memory: KnownCombinationMemory | None = None,
    profile_memory: ProfileMemory | None = None,
    log_text: str = "",
) -> RuntimeDoctorReport:
    """Build a human-readable runtime diagnosis from live state and memory.

    The doctor intentionally does not change profiles. It explains what ACI sees,
    classifies likely problems and suggests safe next steps for the Autopilot.
    """
    known_memory = known_memory or KnownCombinationMemory()
    profile_memory = profile_memory or ProfileMemory()
    now = datetime.now(timezone.utc).isoformat()
    findings: List[DoctorFinding] = []
    actions: List[str] = []

    status = runner.status() if hasattr(runner, "status") else {}
    active: Optional[RuntimeProfile] = getattr(runner, "active_profile", None)
    latest = None
    if healthwatch is not None and hasattr(healthwatch, "latest"):
        latest = healthwatch.latest()

    hardware = get_hardware_profile()
    headroom = vram_headroom(hardware)
    health_dict: Optional[Dict[str, Any]] = None

    running = bool(status.get("running"))
    if active and running:
        try:
            health_dict = check_runtime_health(active, timeout_s=2.5).to_dict()
        except Exception as exc:
            health_dict = {"ok": False, "ready": False, "error": str(exc)}

    if not active:
        findings.append(DoctorFinding(
            "info", "no_active_profile", "Keine aktive Runtime",
            "ACI hat aktuell kein laufendes Profil registriert.",
            "Modell wählen und zuerst 'Bestes bekanntes Profil' oder 'Autopilot-Empfehlung' nutzen.",
        ))
        actions.append("Modell auswählen und Known/Autopilot-Empfehlung abrufen")
    elif not running:
        findings.append(DoctorFinding(
            "warning", "process_not_running", "Runtime-Prozess läuft nicht",
            "Ein Profil ist aktiv registriert, aber der Prozess läuft nicht oder ist beendet.",
            "Last-Stable oder Recovery-Profil starten; Runtime-Log analysieren.",
        ))
        actions.append("Runtime-Log prüfen")
        actions.append("Recovery oder Rollback vorbereiten")
    elif health_dict and not health_dict.get("ready"):
        findings.append(DoctorFinding(
            "warning", "runtime_unready", "Runtime ist noch nicht bereit",
            f"Healthcheck meldet: {health_dict.get('reason') or health_dict.get('error')}",
            "Warten, Healthwatch weiterlaufen lassen; bei Timeout Runtime Doctor mit Log ausführen.",
        ))
        actions.append("Healthwatch 3–5 Samples abwarten")
    elif health_dict and health_dict.get("ready"):
        findings.append(DoctorFinding(
            "ok", "runtime_ready", "Runtime bereit",
            "TCP und Modell-Endpunkte antworten.",
            "Profil weiter beobachten; nach längerer stabiler Laufzeit als Stable/Golden markieren.",
        ))

    level = headroom.get("level")
    if level == "critical":
        findings.append(DoctorFinding(
            "critical", "critical_vram", "VRAM kritisch",
            f"Minimale freie VRAM-Reserve: {headroom.get('min_free_mb')} MB ({headroom.get('min_free_ratio')}).",
            "Keine Fast-Upgrades; Recovery-Profil oder geringeres ngl/ctx/batch vorbereiten.",
        ))
        actions.append("Recovery-Profil planen")
    elif level == "low":
        findings.append(DoctorFinding(
            "warning", "low_vram", "VRAM niedrig",
            f"Minimale freie VRAM-Reserve: {headroom.get('min_free_mb')} MB ({headroom.get('min_free_ratio')}).",
            "Hot-Control bevorzugen: max_tokens senken, Benchmarks pausieren; Cold-Restart erst bei wiederholter Verschlechterung.",
        ))
        actions.append("Neue Fast-/Long-Context-Tests vermeiden")
    elif level in {"medium", "good"}:
        findings.append(DoctorFinding(
            "ok", "vram_headroom_ok", "VRAM-Reserve ausreichend",
            f"VRAM-Level: {level}; minimale freie Reserve: {headroom.get('min_free_mb')} MB.",
            "Aktuelles Profil kann weiter beobachtet werden.",
        ))

    if latest:
        slevel = str(latest.get("status_level", "unknown"))
        if slevel in {"critical_vram", "dead", "starting_or_unready"}:
            findings.append(DoctorFinding(
                "warning" if slevel != "dead" else "critical",
                f"healthwatch_{slevel}",
                f"Healthwatch meldet {slevel}",
                str(latest.get("reason", "Kein Grund angegeben")),
                "Autopilot Action-Plan prüfen und erst nach Hysterese/Cooldown handeln.",
            ))
            actions.append("Autopilot Action-Plan abrufen")

    known_status = _known_status_for_active(active, known_memory) if active else None
    if known_status:
        grade = known_status.get("grade")
        if grade == "golden":
            findings.append(DoctorFinding(
                "ok", "known_golden", "Golden-Profil aktiv",
                "Diese Kombination ist als Golden bekannt.",
                "Kein voller Benchmark nötig; Healthwatch reicht für Normalbetrieb.",
            ))
        elif TRUST_ORDER.get(str(grade), 0) >= TRUST_ORDER.get("canary_passed", 20):
            findings.append(DoctorFinding(
                "ok", "known_trusted", "Bekanntes vertrauenswürdiges Profil",
                f"Profil-Reifegrad: {grade}.",
                "Fast-Start ist beim nächsten Öffnen möglich, sofern Dirty-Check sauber bleibt.",
            ))
        elif grade in {"unstable", "blocked"}:
            findings.append(DoctorFinding(
                "critical", "known_bad", "Profil ist instabil/blockiert",
                f"Profil-Reifegrad: {grade}.",
                "Nicht automatisch starten; Recovery oder anderes bekanntes Profil wählen.",
            ))
            actions.append("Blocked/unstable Profil vermeiden")

    if log_text.strip():
        err = classify_error(log_text)
        if err.kind != "unknown":
            detail = f"Fehlerklasse: {err.kind}; Confidence: {err.confidence}; {err.message}"
            findings.append(DoctorFinding(
                "warning", f"log_{err.kind}", "Runtime-Log enthält bekannten Fehler",
                detail,
                "Self-Healing-Vorschläge prüfen.",
            ))
            for suggestion in suggest_for_error(err, None, active):
                actions.append(suggestion.message)

    if not actions:
        actions.append("Keine Sofortaktion nötig")

    worst = _worst_severity(f.severity for f in findings)
    summary = _summary_for_severity(worst, active, running)
    return RuntimeDoctorReport(
        ok=worst not in {"critical"},
        timestamp=now,
        status=worst,
        summary=summary,
        active_profile=active.to_dict() if active else None,
        runtime_health=health_dict,
        latest_healthwatch=latest,
        hardware_headroom=headroom,
        known_profile_status=known_status,
        findings=findings,
        next_actions=_dedupe(actions),
    )


def build_diagnostic_report(
    runner: Any,
    healthwatch: Any,
    autopilot: Any | None = None,
    known_memory: KnownCombinationMemory | None = None,
    profile_memory: ProfileMemory | None = None,
    include_history: bool = True,
    share_safe: bool = False,
) -> Dict[str, Any]:
    doctor = diagnose_runtime(runner, healthwatch, known_memory, profile_memory).to_dict()
    hw = get_hardware_profile().to_dict()
    known = (known_memory or KnownCombinationMemory()).to_dict()
    profile_mem = (profile_memory or ProfileMemory()).to_dict()
    watch = healthwatch.to_dict() if hasattr(healthwatch, "to_dict") else {}
    if not include_history:
        watch = dict(watch)
        watch["history"] = []
    report = {
        "ok": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "product": "ACI Runtime Profiler",
        "runtime_doctor": doctor,
        "hardware": hw,
        "runner_status": runner.status() if hasattr(runner, "status") else {},
        "autopilot": autopilot.status() if autopilot is not None and hasattr(autopilot, "status") else None,
        "healthwatch": watch,
        "known_combinations_summary": _known_summary(known),
        "profile_memory_summary": _profile_memory_summary(profile_mem),
        "privacy": {
            "prompts_redacted_by_default": True,
            "raw_responses_redacted_by_default": True,
            "share_safe": bool(share_safe),
            "note": "share_safe redacts local paths, tokens, prompts and raw response fields for support exports.",
        },
    }
    return redact_report_for_sharing(report) if share_safe else report


def render_markdown_report(report: Dict[str, Any]) -> str:
    doctor = report.get("runtime_doctor", {})
    lines = [
        "# ACI Diagnosebericht",
        "",
        f"Erstellt: {report.get('generated_at')}",
        f"Status: **{doctor.get('status')}**",
        f"Zusammenfassung: {doctor.get('summary')}",
        "",
        "## Nächste Aktionen",
    ]
    for action in doctor.get("next_actions") or []:
        lines.append(f"- {action}")
    lines.extend(["", "## Befunde"])
    for f in doctor.get("findings") or []:
        lines.append(f"- **{f.get('severity')} / {f.get('code')}**: {f.get('title')} — {f.get('detail')} Empfehlung: {f.get('recommendation')}")
    hw = report.get("hardware") or {}
    lines.extend([
        "", "## Hardware",
        f"- Klasse: {hw.get('hardware_class')}",
        f"- RAM: {hw.get('ram_total_gb')} GB total, {hw.get('ram_available_gb')} GB frei",
        f"- GPUs: {len(hw.get('gpus') or [])}",
        "", "## Known Combinations",
        f"- Kombinationen: {report.get('known_combinations_summary', {}).get('combination_count')}",
        f"- Golden Profiles: {report.get('known_combinations_summary', {}).get('golden_count')}",
        "", "## Profile Memory",
        f"- Modelle: {report.get('profile_memory_summary', {}).get('model_count')}",
        f"- Events: {report.get('profile_memory_summary', {}).get('event_count')}",
    ])
    return "\n".join(lines) + "\n"


SENSITIVE_KEYS = {
    "model_path", "llama_server", "directory", "start_shard", "source_files",
    "log_file", "path", "token", "admin_token", "powershell", "args",
    "prompt", "response_text", "raw", "raw_response", "content", "reasoning_content",
}


def redact_report_for_sharing(report: Dict[str, Any]) -> Dict[str, Any]:
    return _redact_value(copy.deepcopy(report))


def _redact_value(value: Any, key: str = "") -> Any:
    if isinstance(value, dict):
        out: Dict[str, Any] = {}
        for k, v in value.items():
            lk = str(k).lower()
            if lk in SENSITIVE_KEYS or lk.endswith("_path") or "token" in lk:
                out[k] = "[redacted]"
            else:
                out[k] = _redact_value(v, lk)
        return out
    if isinstance(value, list):
        return [_redact_value(v, key) for v in value]
    if isinstance(value, str) and _looks_like_local_path(value):
        return "[redacted_path]"
    return value


def _looks_like_local_path(text: str) -> bool:
    t = text.replace("\\", "/")
    if len(t) >= 3 and t[1] == ":" and t[2] in {"/", "\\"}:
        return True
    return t.startswith("/") and ("/mnt/" in t or "/home/" in t or "/Users/" in t)


def _known_status_for_active(active: RuntimeProfile, memory: KnownCombinationMemory) -> Optional[Dict[str, Any]]:
    for combo in (memory.to_dict().get("combinations") or {}).values():
        rec = (combo.get("profiles") or {}).get(active.id)
        if rec:
            return {
                "combination_id": combo.get("combination_id"),
                "similarity_key": combo.get("similarity_key"),
                "profile_id": active.id,
                "grade": rec.get("grade"),
                "success_count": rec.get("success_count", 0),
                "failure_count": rec.get("failure_count", 0),
                "last_status": rec.get("last_status"),
                "avg_tokens_per_second": rec.get("avg_tokens_per_second"),
            }
    return None


def _known_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    combos = data.get("combinations") or {}
    golden = 0
    blocked = 0
    trusted = 0
    profiles = 0
    for combo in combos.values():
        for rec in (combo.get("profiles") or {}).values():
            profiles += 1
            grade = rec.get("grade")
            if grade == "golden":
                golden += 1
            if grade == "blocked":
                blocked += 1
            if TRUST_ORDER.get(str(grade), 0) >= TRUST_ORDER.get("canary_passed", 20):
                trusted += 1
    return {"combination_count": len(combos), "profile_count": profiles, "golden_count": golden, "trusted_count": trusted, "blocked_count": blocked}


def _profile_memory_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    return {"model_count": len(data.get("models") or {}), "event_count": len(data.get("events") or [])}


def _worst_severity(severities: Iterable[str]) -> str:
    order = {"ok": 0, "info": 1, "warning": 2, "critical": 3}
    worst = "ok"
    for s in severities:
        if order.get(s, 0) > order.get(worst, 0):
            worst = s
    return worst


def _summary_for_severity(severity: str, active: Optional[RuntimeProfile], running: bool) -> str:
    if severity == "critical":
        return "Kritischer Zustand erkannt. Recovery/Rollback prüfen, bevor weitere Last erzeugt wird."
    if severity == "warning":
        return "Runtime nutzbar oder startbar, aber mit Warnungen. Action-Plan prüfen."
    if active and running:
        return "Runtime wirkt gesund. Weiter beobachten und bekannte stabile Kombination nutzen."
    return "Kein kritischer Fehler erkannt. ACI wartet auf Modellstart oder Nutzeraktion."


def _dedupe(items: List[str]) -> List[str]:
    out: List[str] = []
    for item in items:
        if item and item not in out:
            out.append(item)
    return out
