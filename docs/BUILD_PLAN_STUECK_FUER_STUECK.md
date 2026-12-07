# Stück-für-Stück Bauplan

## Stück 1 — Scanner

Ziel:

- Modellordner scannen
- GGUF-Dateien erkennen
- Shards gruppieren
- Folgeshards ausblenden

Dateien:

- `aci/scanner/gguf_scanner.py`
- `aci/scanner/shard_detector.py`

## Stück 2 — Profile

Ziel:

- bekannte Spezialprofile erkennen
- konservative Defaultprofile erzeugen
- Dual-GPU-Profil vorbereiten

Dateien:

- `aci/profiles/profile_registry.py`

## Stück 3 — Runtime Command Builder

Ziel:

- aus Modell + Profil einen sichtbaren `llama-server`-Befehl erzeugen
- PowerShell-Ausgabe bereitstellen

Dateien:

- `aci/runtime/command_builder.py`

## Stück 4 — Process Runner

Ziel:

- `llama-server` starten
- Prozessstatus anzeigen
- Prozess stoppen
- Logs schreiben

Dateien:

- `aci/runtime/llama_server_runner.py`

## Stück 5 — Self-Healing

Ziel:

- Logfehler klassifizieren
- Empfehlungen generieren
- keine automatische Änderung ohne Bestätigung

Dateien:

- `aci/healing/error_classifier.py`
- `aci/healing/self_healing_advisor.py`

## Stück 6 — Profile Memory

Ziel:

- erfolgreiche Profile speichern
- fehlgeschlagene Profile speichern
- letztes stabiles Profil abrufen

Dateien:

- `aci/memory/profile_memory.py`

## Stück 7 — Rollback

Ziel:

- Snapshots speichern
- letztes stabiles Profil wiederherstellen

Dateien:

- `aci/rollback/rollback_manager.py`

## Stück 8 — API/UI

Ziel:

- lokale REST-API
- lokale Weboberfläche
- transparente Bedienung

Dateien:

- `aci/api/slot_server.py`
- `ui/Slot.html`


## v0.6.0 – Live Autopilot Loop

Ziel: Healthwatch nicht nur anzeigen, sondern über eine sichere Policy Engine in Action-Pläne übersetzen.

Bausteine:

```text
Healthwatch → Autopilot Policy → Action Plan → Observe/Assist/Auto → Memory/ExperienceDB → Rollback
```

Wichtig: Harte Runtime-Knobs wie `ctx`, `ngl`, `batch`, `ubatch` und `tensor_split` bleiben Cold-Control-Werte und werden nur durch kontrollierten Neustart geändert.
