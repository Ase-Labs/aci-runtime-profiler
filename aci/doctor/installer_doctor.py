from __future__ import annotations

import os
import platform
import shutil
import socket
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from aci.config import CONFIG_DIR, DATA_DIR, ROOT, load_model_dirs, load_settings
from aci.environment.dependency_checker import check_dependencies


@dataclass
class InstallerFinding:
    severity: str
    code: str
    title: str
    detail: str
    recommendation: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class InstallerDoctorReport:
    ok: bool
    status: str
    summary: str
    system: Dict[str, Any]
    checks: Dict[str, Any] = field(default_factory=dict)
    findings: List[InstallerFinding] = field(default_factory=list)
    next_actions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        data["findings"] = [f.to_dict() for f in self.findings]
        return data


def diagnose_installer() -> InstallerDoctorReport:
    findings: List[InstallerFinding] = []
    settings = load_settings()
    checks: Dict[str, Any] = {}

    checks["python"] = _check_python(findings)
    checks["venv"] = _check_venv(findings)
    checks["dependencies"] = _check_dependencies(findings)
    checks["powershell"] = _check_powershell(findings)
    checks["llama_server"] = _check_llama_server(settings, findings)
    checks["config"] = _check_config(findings)
    checks["model_dirs"] = _check_model_dirs(findings)
    checks["port"] = _check_port(settings, findings)
    checks["token"] = _check_admin_token(settings, findings)
    checks["nvidia"] = _check_nvidia(findings)

    worst = _worst(findings)
    ok = worst not in {"error", "critical"}
    status = "ready" if ok and worst == "info" else ("warning" if ok else "blocked")
    summary = _summary(status, findings)
    next_actions = _next_actions(findings)
    return InstallerDoctorReport(
        ok=ok,
        status=status,
        summary=summary,
        system={
            "platform": platform.platform(),
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "root": str(ROOT),
        },
        checks=checks,
        findings=findings,
        next_actions=next_actions,
    )


def render_installer_doctor_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# ACI Installer Doctor",
        "",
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
    lines.extend(["", "## Checks"])
    for key, value in (report.get("checks") or {}).items():
        lines.append(f"- **{key}**: `{value}`")
    return "\n".join(lines)


def _check_python(findings: List[InstallerFinding]) -> Dict[str, Any]:
    version = sys.version_info
    ok = version >= (3, 10)
    result = {"version": sys.version.split()[0], "ok": ok, "executable": sys.executable}
    if ok:
        findings.append(_finding("info", "python_ok", "Python-Version OK", f"Python {result['version']} aktiv.", "Keine Aktion nötig."))
    else:
        findings.append(_finding("critical", "python_too_old", "Python zu alt", f"Python {result['version']} gefunden.", "Python 3.10 oder neuer installieren und install.ps1 erneut ausführen."))
    return result


def _check_venv(findings: List[InstallerFinding]) -> Dict[str, Any]:
    expected = ROOT / ".venv"
    in_venv = bool(getattr(sys, "base_prefix", sys.prefix) != sys.prefix or os.environ.get("VIRTUAL_ENV"))
    exists = expected.exists()
    result = {"expected_path": str(expected), "exists": exists, "active": in_venv, "virtual_env": os.environ.get("VIRTUAL_ENV")}
    if exists:
        findings.append(_finding("info", "venv_exists", "Virtuelle Umgebung vorhanden", ".venv wurde gefunden.", "Keine Aktion nötig."))
    else:
        findings.append(_finding("warning", "venv_missing", "Virtuelle Umgebung fehlt", ".venv wurde nicht gefunden.", "install.ps1 ausführen."))
    if not in_venv:
        findings.append(_finding("warning", "venv_not_active", "Python läuft nicht in .venv", "Der aktuelle Prozess nutzt möglicherweise nicht die Projekt-.venv.", "ACI über run_aci.ps1 starten."))
    return result


def _check_dependencies(findings: List[InstallerFinding]) -> Dict[str, Any]:
    deps = check_dependencies(include_optional=True).to_dict()
    if deps.get("ok"):
        findings.append(_finding("info", "dependencies_ok", "Python-Abhängigkeiten OK", "Pflichtpakete sind installiert.", "Keine Aktion nötig."))
    else:
        findings.append(_finding("critical", "dependencies_missing", "Python-Abhängigkeiten fehlen", "Mindestens ein Pflichtpaket fehlt oder ist zu alt.", "install.ps1 erneut ausführen und Fehlermeldungen prüfen."))
    return deps


def _check_powershell(findings: List[InstallerFinding]) -> Dict[str, Any]:
    exe = shutil.which("powershell") or shutil.which("pwsh")
    result = {"available": bool(exe), "executable": exe, "version": None}
    if not exe:
        findings.append(_finding("warning", "powershell_missing", "PowerShell nicht gefunden", "powershell/pwsh ist im PATH nicht sichtbar.", "Unter Windows PowerShell 5.1 oder PowerShell 7 nutzen."))
        return result
    try:
        proc = subprocess.run([exe, "-NoProfile", "-Command", "$PSVersionTable.PSVersion.ToString()"], capture_output=True, text=True, timeout=5)
        result["version"] = (proc.stdout or "").strip() or None
    except Exception:
        pass
    findings.append(_finding("info", "powershell_available", "PowerShell verfügbar", f"Gefunden: {exe} {result.get('version') or ''}".strip(), "Keine Aktion nötig."))
    return result


def _check_llama_server(settings: Dict[str, Any], findings: List[InstallerFinding]) -> Dict[str, Any]:
    raw = str(settings.get("llama_server_path") or "")
    path = Path(raw) if raw else None
    exists = bool(path and path.exists())
    result = {"configured": bool(raw), "path": raw or None, "exists": exists, "executable_hint": bool(path and path.suffix.lower() in {".exe", ""})}
    if not raw:
        findings.append(_finding("critical", "llama_server_not_configured", "llama-server nicht konfiguriert", "settings.json enthält keinen llama_server_path.", "config/settings.json aus settings.example.json anlegen und llama_server_path setzen."))
    elif not exists:
        findings.append(_finding("critical", "llama_server_path_missing", "llama-server wurde nicht gefunden", f"Pfad existiert nicht: {raw}", "llama.cpp Build/Pfad prüfen und settings.json korrigieren."))
    else:
        findings.append(_finding("info", "llama_server_found", "llama-server gefunden", raw, "Keine Aktion nötig."))
    return result


def _check_config(findings: List[InstallerFinding]) -> Dict[str, Any]:
    settings_json = CONFIG_DIR / "settings.json"
    settings_example = CONFIG_DIR / "settings.example.json"
    result = {"settings_json_exists": settings_json.exists(), "settings_example_exists": settings_example.exists(), "config_dir": str(CONFIG_DIR)}
    if settings_json.exists():
        findings.append(_finding("info", "settings_json_exists", "settings.json vorhanden", "Lokale Konfiguration wurde gefunden.", "Keine Aktion nötig."))
    else:
        findings.append(_finding("warning", "settings_json_missing", "settings.json fehlt", "ACI nutzt aktuell settings.example.json als Fallback.", "settings.example.json nach settings.json kopieren und lokale Pfade setzen."))
    return result


def _check_model_dirs(findings: List[InstallerFinding]) -> Dict[str, Any]:
    dirs = load_model_dirs()
    existing = [d for d in dirs if d and Path(d).expanduser().exists()]
    result = {"configured_count": len(dirs), "existing_count": len(existing), "model_dirs": dirs}
    if not dirs:
        findings.append(_finding("warning", "model_dirs_empty", "Keine Modellordner konfiguriert", "config/model_dirs.json enthält keine Modellordner.", "Modellordner eintragen und Modelle scannen."))
    elif not existing:
        findings.append(_finding("critical", "model_dirs_missing", "Modellordner nicht erreichbar", "Keiner der konfigurierten Modellordner existiert.", "Pfade in config/model_dirs.json korrigieren."))
    else:
        findings.append(_finding("info", "model_dirs_ok", "Modellordner erreichbar", f"{len(existing)} von {len(dirs)} Ordner(n) erreichbar.", "Keine Aktion nötig."))
    return result


def _check_port(settings: Dict[str, Any], findings: List[InstallerFinding]) -> Dict[str, Any]:
    host = str(settings.get("default_host", "127.0.0.1"))
    port = int(settings.get("default_port", 8080))
    free = _port_free(host, port)
    result = {"host": host, "port": port, "free": free}
    if free:
        findings.append(_finding("info", "port_free", "Port frei", f"{host}:{port} ist frei.", "Keine Aktion nötig."))
    else:
        findings.append(_finding("warning", "port_busy", "Port belegt", f"{host}:{port} scheint belegt zu sein.", "Anderen Port wählen oder laufenden Prozess stoppen."))
    return result


def _check_admin_token(settings: Dict[str, Any], findings: List[InstallerFinding]) -> Dict[str, Any]:
    token_file = DATA_DIR / "admin_token.txt"
    env_token = bool(os.environ.get("ACI_ADMIN_TOKEN"))
    settings_token = bool(((settings.get("security") or {}).get("admin_token") or ""))
    result = {"token_file_exists": token_file.exists(), "env_token": env_token, "settings_token": settings_token}
    if token_file.exists() or env_token or settings_token:
        findings.append(_finding("info", "admin_token_available", "Admin-Token vorhanden", "Ein Admin-Token ist verfügbar.", "Token nicht öffentlich teilen."))
    else:
        findings.append(_finding("warning", "admin_token_missing", "Admin-Token noch nicht vorhanden", "run_aci.ps1 erzeugt beim Start normalerweise data/admin_token.txt.", "run_aci.ps1 starten und Token aus data/admin_token.txt nutzen."))
    return result


def _check_nvidia(findings: List[InstallerFinding]) -> Dict[str, Any]:
    exe = shutil.which("nvidia-smi")
    result: Dict[str, Any] = {"nvidia_smi_available": bool(exe), "executable": exe, "gpus": []}
    if not exe:
        findings.append(_finding("warning", "nvidia_smi_missing", "nvidia-smi nicht gefunden", "NVIDIA GPU/Treiber sind im PATH nicht sichtbar.", "NVIDIA-Treiber/CUDA prüfen; bei CPU-only ignorierbar."))
        return result
    try:
        proc = subprocess.run([exe, "--query-gpu=index,name,memory.total,driver_version", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        for line in proc.stdout.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                result["gpus"].append({"index": parts[0], "name": parts[1], "memory_total_mb": parts[2], "driver_version": parts[3] if len(parts) > 3 else None})
    except Exception as exc:
        result["error"] = str(exc)
    if result["gpus"]:
        findings.append(_finding("info", "nvidia_visible", "NVIDIA GPU sichtbar", f"{len(result['gpus'])} GPU(s) über nvidia-smi erkannt.", "Keine Aktion nötig."))
    else:
        findings.append(_finding("warning", "nvidia_no_gpus", "nvidia-smi ohne GPU-Liste", "nvidia-smi ist vorhanden, liefert aber keine GPU-Daten.", "Treiber/CUDA prüfen."))
    return result


def _port_free(host: str, port: int) -> bool:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.4)
            return sock.connect_ex((host, port)) != 0
    except Exception:
        return False


def _finding(severity: str, code: str, title: str, detail: str, recommendation: str) -> InstallerFinding:
    return InstallerFinding(severity=severity, code=code, title=title, detail=detail, recommendation=recommendation)


def _worst(findings: List[InstallerFinding]) -> str:
    order = {"info": 0, "warning": 1, "error": 2, "critical": 3}
    if not findings:
        return "info"
    return max((f.severity for f in findings), key=lambda s: order.get(s, 0))


def _summary(status: str, findings: List[InstallerFinding]) -> str:
    critical = sum(1 for f in findings if f.severity in {"critical", "error"})
    warning = sum(1 for f in findings if f.severity == "warning")
    if status == "blocked":
        return f"Installation ist nicht startklar: {critical} kritische Befunde, {warning} Warnungen."
    if status == "warning":
        return f"Installation ist grundsätzlich nutzbar, aber mit {warning} Warnung(en)."
    return "Installation wirkt startklar."


def _next_actions(findings: List[InstallerFinding]) -> List[str]:
    actions: List[str] = []
    for f in findings:
        if f.severity in {"critical", "error", "warning"} and f.recommendation not in actions:
            actions.append(f.recommendation)
    if not actions:
        actions.append("ACI starten und ersten Start + Healthcheck ausführen.")
    return actions[:8]
