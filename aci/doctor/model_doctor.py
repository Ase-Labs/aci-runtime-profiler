from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from aci.fingerprint.model_fingerprint import ModelFingerprint, build_model_fingerprint
from aci.hardware.hardware_profiler import HardwareProfile, get_hardware_profile
from aci.models import ModelObject, RuntimeProfile
from aci.scanner.shard_detector import parse_shard


@dataclass
class ModelDoctorFinding:
    severity: str
    code: str
    title: str
    detail: str
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ModelDoctorReport:
    ok: bool
    status: str
    summary: str
    model: Dict[str, Any]
    fingerprint: Dict[str, Any]
    hardware: Dict[str, Any]
    profile: Optional[Dict[str, Any]] = None
    checks: Dict[str, Any] = field(default_factory=dict)
    findings: List[ModelDoctorFinding] = field(default_factory=list)
    next_actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["findings"] = [f.to_dict() for f in self.findings]
        return data


def diagnose_model(
    model: ModelObject,
    hardware: Optional[HardwareProfile] = None,
    profile: Optional[RuntimeProfile] = None,
    known_record: Optional[Dict[str, Any]] = None,
) -> ModelDoctorReport:
    """Static model/shard/start-readiness diagnosis.

    This doctor never starts llama-server. It only inspects file layout,
    fingerprints, sharding, default profile shape and hardware capacity signals.
    """
    hardware = hardware or get_hardware_profile()
    fingerprint = build_model_fingerprint(model)
    findings: List[ModelDoctorFinding] = []
    checks: Dict[str, Any] = {}

    checks["paths"] = _check_paths(model, findings)
    checks["shards"] = _check_shards(model, findings)
    checks["quantization"] = _check_quantization(model, fingerprint, findings)
    checks["template"] = _check_template(fingerprint, profile, findings)
    checks["size_vs_vram"] = _check_size_vs_vram(fingerprint, hardware, findings)
    checks["profile"] = _check_profile(profile, fingerprint, findings)
    checks["golden_fingerprint"] = _check_known_fingerprint(fingerprint, known_record, findings)

    worst = _worst_severity(findings)
    ok = worst not in {"error", "critical"}
    status = "ready" if ok and worst == "info" else ("warning" if ok else "blocked")
    summary = _summary(status, findings)
    next_actions = _next_actions(findings)
    return ModelDoctorReport(
        ok=ok,
        status=status,
        summary=summary,
        model=model.to_dict(),
        fingerprint=fingerprint.to_dict(),
        hardware=hardware.to_dict(),
        profile=profile.to_dict() if profile else None,
        checks=checks,
        findings=findings,
        next_actions=next_actions,
    )


def diagnose_models(models: Iterable[ModelObject], hardware: Optional[HardwareProfile] = None, profiles: Optional[Dict[str, RuntimeProfile]] = None) -> Dict[str, Any]:
    hardware = hardware or get_hardware_profile()
    reports = []
    for model in models:
        profile = profiles.get(model.id) if profiles else None
        reports.append(diagnose_model(model, hardware=hardware, profile=profile).to_dict())
    return {
        "ok": all(r.get("ok") for r in reports),
        "count": len(reports),
        "blocked": sum(1 for r in reports if r.get("status") == "blocked"),
        "warning": sum(1 for r in reports if r.get("status") == "warning"),
        "ready": sum(1 for r in reports if r.get("status") == "ready"),
        "reports": reports,
    }


def _check_paths(model: ModelObject, findings: List[ModelDoctorFinding]) -> Dict[str, Any]:
    start = Path(model.start_shard)
    directory = Path(model.directory)
    source_files = [Path(p) for p in (model.source_files or [model.start_shard])]
    missing = [str(p) for p in source_files if not p.exists()]
    result = {
        "directory_exists": directory.exists(),
        "start_shard_exists": start.exists(),
        "source_file_count": len(source_files),
        "missing_files": missing,
        "total_size_gb": _total_size_gb(source_files),
    }
    if not directory.exists():
        findings.append(_finding("critical", "model_directory_missing", "Modellordner fehlt", f"Der Ordner existiert nicht: {directory}", "model_dirs.json prüfen oder Modellordner erneut auswählen."))
    if not start.exists():
        findings.append(_finding("critical", "start_shard_missing", "Start-GGUF fehlt", f"Die Startdatei existiert nicht: {start}", "Modell neu scannen oder fehlende GGUF-Datei wiederherstellen."))
    if missing:
        findings.append(_finding("critical", "source_files_missing", "GGUF-Dateien fehlen", f"{len(missing)} Datei(en) aus der Modellquelle fehlen.", "Shard-/Modellordner vervollständigen und dann neu scannen."))
    if not missing and directory.exists() and start.exists():
        findings.append(_finding("info", "paths_ok", "Dateipfade gefunden", "Modellordner und Start-GGUF sind vorhanden.", "Keine Aktion nötig."))
    return result


def _check_shards(model: ModelObject, findings: List[ModelDoctorFinding]) -> Dict[str, Any]:
    if not model.is_sharded:
        parsed = parse_shard(Path(model.start_shard))
        result = {"is_sharded": False, "start_name_looks_sharded": bool(parsed), "ok": not bool(parsed and parsed.index > 1)}
        if parsed and parsed.index > 1:
            findings.append(_finding("critical", "followup_shard_exposed", "Follow-up-Shard als Startdatei", f"Startdatei ist Shard {parsed.index} statt 1.", "Nur 00001-of-N als Start-Shard verwenden."))
        return result

    parsed = [parse_shard(Path(s.path)) for s in model.shards]
    parsed = [p for p in parsed if p]
    expected_total = parsed[0].total if parsed else 0
    indexes = sorted({p.index for p in parsed})
    missing_indexes = [i for i in range(1, expected_total + 1) if i not in indexes]
    duplicates = _duplicates([p.index for p in parsed])
    start = parse_shard(Path(model.start_shard))
    ok = bool(start and start.index == 1 and expected_total and not missing_indexes and not duplicates and len(indexes) == expected_total)
    result = {
        "is_sharded": True,
        "expected_total": expected_total,
        "found_count": len(parsed),
        "indexes": indexes,
        "missing_indexes": missing_indexes,
        "duplicates": duplicates,
        "start_is_00001": bool(start and start.index == 1),
        "ok": ok,
    }
    if not start or start.index != 1:
        findings.append(_finding("critical", "shard_start_invalid", "Ungültiger Start-Shard", "Der sichtbare Start-Shard ist nicht 00001-of-N.", "Shard-Gruppe neu scannen; nur Start-Shard 00001-of-N starten."))
    if missing_indexes:
        findings.append(_finding("critical", "shards_missing", "Shard-Gruppe unvollständig", f"Fehlende Shards: {missing_indexes}", "Fehlende GGUF-Shards nachladen/kopieren und Modell neu scannen."))
    if duplicates:
        findings.append(_finding("warning", "duplicate_shard_index", "Doppelte Shard-Indizes", f"Doppelte Indizes: {duplicates}", "Shard-Dateien im Modellordner prüfen."))
    if ok:
        findings.append(_finding("info", "shards_ok", "Shard-Gruppe vollständig", f"{len(indexes)} von {expected_total} Shards vorhanden; Start-Shard ist korrekt.", "Keine Aktion nötig."))
    return result


def _check_quantization(model: ModelObject, fingerprint: ModelFingerprint, findings: List[ModelDoctorFinding]) -> Dict[str, Any]:
    quant = model.quantization or fingerprint.quantization
    result = {"quantization": quant, "detected": bool(quant), "parameter_hint_b": fingerprint.parameter_hint_b, "family": fingerprint.family}
    if not quant:
        findings.append(_finding("warning", "quantization_unknown", "Quantisierung nicht erkannt", "ACI konnte die Quantisierung nicht aus dem Dateinamen ableiten.", "Dateinamen prüfen; bei ungewöhnlicher Quantisierung konservatives Profil verwenden."))
    else:
        findings.append(_finding("info", "quantization_detected", "Quantisierung erkannt", f"Erkannt: {quant}", "Keine Aktion nötig."))
    return result


def _check_template(fingerprint: ModelFingerprint, profile: Optional[RuntimeProfile], findings: List[ModelDoctorFinding]) -> Dict[str, Any]:
    jinja = getattr(profile, "jinja", None) if profile else None
    result = {"requires_template": fingerprint.requires_template, "profile_jinja": jinja, "family": fingerprint.family}
    if fingerprint.requires_template and profile and not profile.jinja:
        findings.append(_finding("warning", "template_likely_needed", "Chat-Template/Jinja wahrscheinlich nötig", f"Familie {fingerprint.family} wirkt template-sensitiv, Profil hat jinja=false.", "Bei leeren Antworten/Reasoning-only-Ausgaben --jinja oder korrektes Chat-Template prüfen."))
    elif fingerprint.requires_template:
        findings.append(_finding("info", "template_awareness", "Template-Hinweis", f"Familie {fingerprint.family} kann Chat-Template/Jinja benötigen.", "Bei Antwortproblemen Template/Jinja prüfen."))
    return result


def _check_size_vs_vram(fingerprint: ModelFingerprint, hardware: HardwareProfile, findings: List[ModelDoctorFinding]) -> Dict[str, Any]:
    size = fingerprint.file_size_gb or 0.0
    vram_total_gb = round(sum((g.memory_total_mb or 0) for g in hardware.gpus) / 1024, 2)
    vram_free_gb = round(sum((g.memory_free_mb or 0) for g in hardware.gpus) / 1024, 2)
    result = {"model_file_size_gb": size or None, "vram_total_gb": vram_total_gb or None, "vram_free_gb": vram_free_gb or None, "risk": "unknown"}
    if not size:
        result["risk"] = "unknown"
        findings.append(_finding("warning", "model_size_unknown", "Modellgröße unbekannt", "Die GGUF-Dateigröße konnte nicht gelesen werden.", "Dateipfade prüfen und neu scannen."))
        return result
    if vram_total_gb <= 0:
        result["risk"] = "cpu_or_unknown_gpu"
        findings.append(_finding("warning", "no_gpu_vram_detected", "Keine GPU-VRAM-Daten", "nvidia-smi/GPU-VRAM wurde nicht erkannt.", "NVIDIA-Treiber/CUDA/nvidia-smi prüfen oder CPU-Profil verwenden."))
        return result
    ratio_total = size / max(0.1, vram_total_gb)
    ratio_free = size / max(0.1, vram_free_gb) if vram_free_gb else 999.0
    result.update({"size_to_total_vram_ratio": round(ratio_total, 3), "size_to_free_vram_ratio": round(ratio_free, 3)})
    if ratio_total > 1.15:
        result["risk"] = "too_large_for_vram"
        findings.append(_finding("critical", "model_larger_than_vram", "Modell größer als Gesamt-VRAM", f"GGUF-Größe {size} GB vs. Gesamt-VRAM {vram_total_gb} GB.", "CPU/RAM-Offload, kleinere Quantisierung oder konservativeres ngl/ctx verwenden."))
    elif ratio_free > 1.0:
        result["risk"] = "larger_than_free_vram"
        findings.append(_finding("warning", "model_larger_than_free_vram", "Modell größer als freier VRAM", f"GGUF-Größe {size} GB vs. freier VRAM {vram_free_gb} GB.", "Andere GPU-Prozesse schließen oder mit konservativem Profil starten."))
    elif ratio_total > 0.85:
        result["risk"] = "tight_vram"
        findings.append(_finding("warning", "tight_vram_budget", "VRAM-Budget eng", f"GGUF-Größe nutzt grob {round(ratio_total*100)}% des Gesamt-VRAMs.", "Hot-Control aktiv lassen; ctx/batch/ngl konservativ wählen."))
    else:
        result["risk"] = "ok"
        findings.append(_finding("info", "vram_budget_ok", "VRAM-Budget plausibel", f"GGUF-Größe {size} GB bei {vram_total_gb} GB Gesamt-VRAM.", "Trotzdem echten Start per Start + Healthcheck validieren."))
    return result


def _check_profile(profile: Optional[RuntimeProfile], fingerprint: ModelFingerprint, findings: List[ModelDoctorFinding]) -> Dict[str, Any]:
    if not profile:
        return {"available": False}
    result = {
        "available": True,
        "id": profile.id,
        "ctx": profile.ctx,
        "ngl": profile.ngl,
        "batch": profile.batch,
        "ubatch": profile.ubatch,
        "tensor_split": profile.tensor_split,
        "main_gpu": profile.main_gpu,
        "llama_server_configured": bool(profile.llama_server),
        "llama_server_exists": Path(profile.llama_server).exists() if profile.llama_server else False,
    }
    if not profile.llama_server:
        findings.append(_finding("warning", "llama_server_not_configured", "llama-server nicht konfiguriert", "settings.json enthält keinen llama_server_path.", "llama_server_path setzen oder Installer Doctor ausführen."))
    elif not Path(profile.llama_server).exists():
        findings.append(_finding("warning", "llama_server_missing", "llama-server-Pfad nicht gefunden", f"Pfad existiert nicht: {profile.llama_server}", "settings.json prüfen oder llama-server neu auswählen."))
    if profile.ctx >= 65536 and fingerprint.size_class in {"large", "ultra_large"}:
        findings.append(_finding("warning", "ctx_high_for_large_model", "Sehr hoher Kontext für großes Modell", f"ctx={profile.ctx} bei size_class={fingerprint.size_class}.", "Für ersten Start ctx 8192/16384/32768 testen und später erhöhen."))
    if profile.ngl >= 99 and fingerprint.size_class == "ultra_large":
        findings.append(_finding("warning", "full_offload_ultra_large", "Sehr hoher GPU-Offload bei Ultra-Large-Modell", f"ngl={profile.ngl} kann VRAM stark belasten.", "Bei OOM zuerst ngl reduzieren oder Known Stable Profil verwenden."))
    return result


def _check_known_fingerprint(fingerprint: ModelFingerprint, known_record: Optional[Dict[str, Any]], findings: List[ModelDoctorFinding]) -> Dict[str, Any]:
    if not known_record:
        return {"known_record": False}
    known_fp = str(known_record.get("model_fingerprint") or known_record.get("fingerprint") or "")
    dirty = bool(known_fp and known_fp != fingerprint.fingerprint)
    result = {"known_record": True, "known_fingerprint": known_fp or None, "current_fingerprint": fingerprint.fingerprint, "changed": dirty}
    if dirty:
        findings.append(_finding("warning", "model_changed_since_known", "Modell seit bekannter Kombination verändert", "Der aktuelle Fingerprint unterscheidet sich vom gespeicherten Known/Golden-Fingerprint.", "Golden/Stable nicht blind nutzen; Mini-Canary oder Start + Healthcheck ausführen."))
    return result


def render_model_doctor_markdown(report: Dict[str, Any]) -> str:
    model = report.get("model") or {}
    lines = [
        "# ACI Model Doctor",
        "",
        f"Modell: **{model.get('label', '-') }**",
        f"Status: **{report.get('status', '-')}**",
        f"Zusammenfassung: {report.get('summary', '-')}",
        "",
        "## Nächste Aktionen",
    ]
    for action in report.get("next_actions") or []:
        lines.append(f"- {action}")
    lines.extend(["", "## Befunde"])
    for f in report.get("findings") or []:
        lines.append(f"- **{f.get('severity')} / {f.get('code')}**: {f.get('title')} — {f.get('detail')} Empfehlung: {f.get('recommendation')}")
    checks = report.get("checks") or {}
    lines.extend(["", "## Checks"])
    for key, value in checks.items():
        lines.append(f"- **{key}**: `{value}`")
    return "\n".join(lines)


def _total_size_gb(paths: List[Path]) -> Optional[float]:
    total = 0
    seen = set()
    for path in paths:
        try:
            resolved = path.resolve()
            if resolved in seen or not path.exists() or not path.is_file():
                continue
            seen.add(resolved)
            total += path.stat().st_size
        except Exception:
            continue
    if total <= 0:
        return None
    return round(total / (1024**3), 2)


def _duplicates(values: List[int]) -> List[int]:
    seen = set()
    dup = set()
    for v in values:
        if v in seen:
            dup.add(v)
        seen.add(v)
    return sorted(dup)


def _finding(severity: str, code: str, title: str, detail: str, recommendation: str) -> ModelDoctorFinding:
    return ModelDoctorFinding(severity=severity, code=code, title=title, detail=detail, recommendation=recommendation)


def _worst_severity(findings: List[ModelDoctorFinding]) -> str:
    order = {"info": 0, "warning": 1, "error": 2, "critical": 3}
    if not findings:
        return "info"
    return max((f.severity for f in findings), key=lambda s: order.get(s, 0))


def _summary(status: str, findings: List[ModelDoctorFinding]) -> str:
    critical = sum(1 for f in findings if f.severity in {"critical", "error"})
    warnings = sum(1 for f in findings if f.severity == "warning")
    if status == "blocked":
        return f"Modell ist vorerst nicht startklar: {critical} kritische Befunde, {warnings} Warnungen."
    if status == "warning":
        return f"Modell ist startbar, aber mit {warnings} Warnung(en). Start + Healthcheck empfohlen."
    return "Modellpfade, Shards und Grundprofil wirken plausibel. Echter Runtime-Test steht noch aus."


def _next_actions(findings: List[ModelDoctorFinding]) -> List[str]:
    actions: List[str] = []
    for finding in findings:
        if finding.severity in {"critical", "error", "warning"} and finding.recommendation not in actions:
            actions.append(finding.recommendation)
    if not actions:
        actions.append("Start + Healthcheck ausführen, um reale llama-server/GPU-Laufzeit zu validieren.")
    return actions[:8]
