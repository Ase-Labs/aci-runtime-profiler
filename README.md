# ACI Runtime Profiler

## Überblick

ACI Runtime Profiler ist eine lokale Steuer- und Beobachtungsschicht für llama.cpp `llama-server` mit REST-API (FastAPI) und Weboberfläche (`ui/Slot.html`).
ACI scannt GGUF-Modellordner (inkl. Shards), erzeugt aus Profilen sichtbare `llama-server`-Startbefehle, startet und stoppt den Server und misst Gesundheit und Durchsatz.
Darauf bauen Healthwatch, ein Autopilot mit den Modi observe/assist/auto, Hot-Control bei knappem VRAM, gespeicherte bekannte Kombinationen, ein begrenztes Autotuning-Lab, Workload-Sessions und ein Slot-Orchestrator mit Erfahrungswerten auf. Alle Daten bleiben lokal unter `data/` und `logs/`.

- **Status:** Alpha / Forschungsstand (v2.3.1). Mehrprozess-Slots sind laut Konfiguration eine spätere Erweiterung.
- **Voraussetzungen:** Windows mit PowerShell, Python 3 (hier mit 3.10 getestet), ein vorhandener llama.cpp-Build mit `llama-server`, Pakete aus `requirements.txt` (FastAPI, Uvicorn, psutil, pydantic, packaging).
- **Schnellstart:** im Projektordner `install.ps1` ausführen (legt `.venv` und `config/settings.json` an), in `config/settings.json` den Pfad zu `llama-server` und in `config/model_dirs.json` die Modellordner eintragen, dann `run_aci.ps1` starten und die angezeigte lokale URL mit Admin-Token öffnen (Standard `http://127.0.0.1:8765`).
- **Tests:** `python -m pytest -q` im Projektordner (pytest separat installieren).
- **Lizenz:** MIT – siehe [`LICENSE`](LICENSE). Nutzung, Änderung und Weitergabe sind frei, auch kommerziell; der Urhebervermerk „Copyright (c) 2026 Ahmet Ase“ muss erhalten bleiben.
- **Verwandtes Projekt:** [Llama Autopilot](https://github.com/schopferahmet/llama-autopilot) – misst Sweetspots je Modell, Hardware und Kontextgröße und verhindert stilles Abschneiden von Antworten.

---

# ACI Runtime Profiler v2.3.1 – Slot Intelligence Correctness & Policy Polish

ACI v2.3.1 ist ein gezielter Polish-Release nach v2.3.0. Die Slot-Intelligence bleibt sichtbar im Cockpit, aber die Entscheidungsqualität wird sauberer: alte Slot-Erfahrungen verlieren Gewicht, Strictness Modes werden eindeutiger angewendet und Raw-/Expert-Pfade werden als inferred Slot-Learning markiert.

## Highlights

- `quality_decay_days` wird jetzt wirklich für Slot Experience angewendet
- stale Slot Experience setzt `quality_stale=true` und `canary_required=true`
- Policy Strictness Modes sind jetzt die Quelle der Schwellenwerte
- numerische Policy-Overrides greifen nur noch explizit über `policy.overrides`
- Raw-/Nicht-Orchestrator-Pfade schreiben Slot Experience als `active_slot_inferred`
- Model/Slot Compatibility und Slot Cards zeigen Decay-/Canary-Hinweise
- API-Doku und UI-Texte auf v2.3.1 aktualisiert
- kleine Release-/Code-Cleanups aus der v2.3.0-Prüfung

## Wichtige API-Endpunkte

```text
GET  /api/orchestrator/experience
GET  /api/orchestrator/experience/cards
GET  /api/orchestrator/experience/matrix
GET  /api/orchestrator/experience/compatibility
GET  /api/orchestrator/policy/strictness-modes
POST /api/orchestrator/simulate
POST /api/orchestrator/route
POST /api/orchestrator/start-health
```

## Policy Strictness Modes

```text
conservative  – vorsichtiger, höhere Score-/Margin-Hürden
balanced      – Standardmodus
aggressive    – erlaubt mehr Wechsel, Hot-Control bleibt aktiv
manual_only   – planen, erklären, aber nicht automatisch aktivieren
```

In v2.3.1 setzt `strictness_mode` die Preset-Schwellen. Manuelle Werte gehören in:

```json
"policy": {
  "strictness_mode": "balanced",
  "overrides": {
    "min_route_score_for_activation": null,
    "min_route_margin_for_activation": null,
    "allow_activation_when_low_headroom": null
  }
}
```

## Start

```powershell
cd D:\ACI\aci-runtime-profiler-v2.3.1
powershell -ExecutionPolicy Bypass -File .\install.ps1
powershell -ExecutionPolicy Bypass -File .\run_aci.ps1
```

Dann die angezeigte lokale Auth-URL öffnen.
