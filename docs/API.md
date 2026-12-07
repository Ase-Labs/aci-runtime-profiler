# ACI API – v2.3.1 Kurzüberblick

Alle schreibenden/sensiblen Endpunkte benötigen den Header:

```text
X-ACI-Admin-Token: <token>
```

## Kern

```text
GET  /api/health
GET  /api/security
GET  /api/models
POST /api/models/rescan
POST /api/command
POST /api/start
POST /api/start-health
POST /api/stop
```

## Healthwatch / Governor

```text
POST /api/healthwatch/start
GET  /api/healthwatch
POST /api/healthwatch/sample
POST /api/healthwatch/stop
POST /api/autopilot/start
GET  /api/autopilot/status
POST /api/autopilot/evaluate-current
POST /api/autopilot/action-plan
POST /api/autopilot/apply-action
```

## Runtime Memory / Autotuning

```text
GET  /api/known-combinations
POST /api/known-combinations/recommend
POST /api/known-combinations/fast-start
POST /api/known-combinations/mark-golden
POST /api/autotune/plan
POST /api/autotune/run
POST /api/autotune/profile-diff
```

## Runtime Manager v2.x

```text
GET  /api/cockpit
POST /api/cockpit/timeline
POST /api/doctor/runtime
POST /api/doctor/report
POST /api/doctor/export
```

Der Runtime Doctor erklärt den aktuellen Zustand, erkennt typische Risiken und gibt nächste sichere Aktionen aus. Der Markdown-Export ist für Support/Fehlerberichte gedacht und sollte vor Weitergabe geprüft werden.

## v2.x Hot-Control

### Hot-Control auswerten

```text
POST /api/hot-control/evaluate
```

Body:

```json
{
  "prompt": "optional",
  "max_tokens": 256,
  "operating_mode": "auto",
  "force_sample": true
}
```

Antwort:

```json
{
  "ok": true,
  "latest_healthwatch": {},
  "hot_control": {
    "state": "healthy | low_vram | critical_vram | watch | dead",
    "requires_restart": false,
    "actions": []
  }
}
```

Hot-Control empfiehlt nur reversible Sofortmaßnahmen wie Token-Caps, Autotuning-Pause oder Fast-Mode-Block. Cold-Knobs wie `ngl`, `ctx`, `batch`, `ubatch` oder `tensor_split` werden nicht live geändert.


## v2.x Active Hot-Control

- `POST /api/hot-control/evaluate` erzeugt einen Plan und setzt den temporären Hot-Control-State.
- `GET /api/hot-control/state` zeigt den aktiven State.
- `POST /api/hot-control/clear` löscht weiche Runtime-Regeln.
- `GET /api/runtime/request-defaults?max_tokens=256` liefert Hot-Control-Defaults.
- `GET /api/runtime/effective-request-defaults` liefert die kombinierte Wahrheit aus Workload Session + Nutzerwert + Hot-Control.

Betroffene Endpunkte respektieren den State: Benchmark, Start-Health, Autotune, Known Fast-Start und Adaptive Recommend.


## Workload Sessions v2.x

```text
GET  /api/workload-sessions
GET  /api/workload-sessions/active
POST /api/workload-sessions/activate
POST /api/workload-sessions/defaults
GET  /api/workload-sessions/custom
POST /api/workload-sessions/custom/upsert
POST /api/workload-sessions/custom/delete
GET  /api/workload-sessions/export
POST /api/workload-sessions/import
POST /api/workload-sessions/recommend
GET  /api/workload-sessions/events
GET  /api/workload-sessions/analytics
```

Workload Sessions setzen ein Nutzerziel wie Coding, Reasoning, Long Context oder Laptop Saver und werden mit Active Hot-Control kombiniert. Custom Sessions werden in `data/workload_sessions.custom.json` gespeichert, sind per Settings abschaltbar und erscheinen ab v2.x dynamisch in der UI-Auswahl. Built-ins bleiben unveränderlich.

Wichtige Settings:

```json
{
  "workload_sessions": {
    "default_session": "stable_production",
    "persist_active_session": true,
    "session_autopilot_enabled": true,
    "allow_custom_sessions": true,
    "session_autopilot_rank_custom": true,
    "session_autopilot_auto_switch_mode": "recommend",
    "session_autopilot_auto_switch_cooldown_s": 300,
    "session_autopilot_min_confidence_for_activation": 0.75,
    "session_events_max": 500
  }
}
```

Bei `POST /api/workload-sessions/import` mit `replace=true` fällt ACI auf die konfigurierte Default-Session zurück, falls die vorher aktive Custom Session nicht mehr existiert.

### Session Autopilot v2.x

`POST /api/workload-sessions/recommend` bewertet Built-in und, wenn `session_autopilot_rank_custom=true`, Custom Sessions gemeinsam. Die Antwort enthält neben `recommended_session_id` auch `top_recommendations` mit Score, Confidence, Gründen und `activation_guard`. Empfehlungen und Aktivierungen werden als Session-Events gespeichert und erscheinen in Timeline/Analytics. Bei `activate=true` wird nur aktiviert, wenn Mindest-Confidence und Cooldown erfüllt sind.

Beispielantwort gekürzt:

```json
{
  "recommended_session_id": "my_daily_coding",
  "confidence": 0.97,
  "top_recommendations": [
    {"session_id": "my_daily_coding", "score": 0.97, "reasons": ["Prompt sieht nach Coding aus."]},
    {"session_id": "coding", "score": 0.82, "reasons": ["Prompt sieht nach Coding aus."]},
    {"session_id": "stable_production", "score": 0.48, "reasons": ["sicherer Default"]}
  ]
}
```


## Effective Request Defaults v2.x

```text
GET /api/runtime/effective-request-defaults
```

Query-Parameter:

```text
max_tokens optional
session_id optional
refresh=true|false
prompt optional
operating_mode=auto|...
apply_session=true|false
```

Wenn `max_tokens` fehlt, wird der Default der aktiven oder angegebenen Workload Session verwendet. Wenn `max_tokens` explizit gesetzt ist, wird der Nutzerwert respektiert. Active Hot-Control darf nur senken.

Beispielantwort:

```json
{
  "session_id": "reasoning",
  "requested_max_tokens": null,
  "resolved_requested_max_tokens": 1024,
  "session_default_max_tokens": 1024,
  "user_max_tokens_provided": false,
  "hot_control_cap": 192,
  "effective_max_tokens": 192,
  "fast_mode_allowed": false,
  "autotuning_allowed": false,
  "canary_allowed": true,
  "explain": []
}
```

## Raw/Expert Start

```text
POST /api/command
POST /api/start
```

Diese Pfade sind bewusst Expert/Raw. Sie wenden keine Workload Session, keine Hot-Control-Token-Caps und keine Health-/Canary-Validierung an. Für normalen Betrieb ist empfohlen:

```text
POST /api/start-health
```

## v2.x Doctor Endpoints

```text
POST /api/doctor/model
GET  /api/doctor/model/all
POST /api/doctor/model/export
GET  /api/doctor/installer
GET  /api/doctor/installer/export
```

`/api/doctor/model` prüft ein Modell statisch auf GGUF-/Shard-/VRAM-/Template-/Profilrisiken.  
`/api/doctor/installer` prüft die lokale Installation: Python, venv, Dependencies, PowerShell, llama-server, Port, Admin-Token und NVIDIA-Sichtbarkeit.

Beide Doctors starten kein Modell. Für den echten Runtime-Test bleibt `/api/start-health` der empfohlene Pfad.

## v2.x Live Health Sync

`POST /api/start-health` ist der empfohlene session-aware Startpfad. Nach erfolgreichem Start wird jetzt sofort ein frischer Healthwatch-Sample gezogen und Hot-Control erneut auf den laufenden Prozess angewendet.

Wichtige Felder:

```text
benchmark.hot_control_before_start
benchmark.hot_control_after_start
benchmark.health_window
request_defaults.requested_operating_mode
request_defaults.effective_operating_mode
request_defaults.mode_guard_applied
```

Wenn eine aktive Workload Session `allow_fast=false` hat, wird `operating_mode=fast` oder `operating_mode=long_context` auf den Session-Modus begrenzt. Für bewusst rohe Starts bleiben `POST /api/start` und `POST /api/command` Expert-Pfade.

### Session Learning v2.x

```text
GET /api/workload-sessions/experience
GET /api/workload-sessions/experience/matrix
GET /api/workload-sessions/learning?model_id=<model_id>
```

Session Learning speichert lokale Erfahrung pro Workload Session, Modell, Hardware-Fingerprint und Profil. Start-Health, Prompt-Benchmark, Known Fast-Start und Autotune schreiben Lernereignisse. Der Session Autopilot kann diese Daten als Ranking-Signal nutzen.


## Runtime Orchestrator v2.3.1

Runtime Slots sind lokale Betriebsziele wie Stable, Fast, Reasoning, Long Context, Benchmark und Recovery. Standardmäßig orchestriert ACI diese Slots um den vorhandenen Single-Process `llama-server` Runner herum.

```text
GET  /api/orchestrator/status
GET  /api/orchestrator/policy
GET  /api/orchestrator/fallback-chain?slot_id=fast
GET  /api/orchestrator/slots
POST /api/orchestrator/slots/upsert
POST /api/orchestrator/slots/delete
POST /api/orchestrator/activate
GET  /api/orchestrator/events
GET  /api/orchestrator/experience
GET  /api/orchestrator/experience/cards
GET  /api/orchestrator/experience/matrix
GET  /api/orchestrator/experience/compatibility
GET  /api/orchestrator/policy/strictness-modes
GET  /api/orchestrator/learning
POST /api/orchestrator/route
POST /api/orchestrator/simulate
POST /api/orchestrator/start-health
```

`POST /api/orchestrator/route` kombiniert Prompt-Signale, Workload Session Autopilot, Session Learning, Healthwatch und Hot-Control. Die Antwort enthält `selected`, `selected_before_policy`, `top_routes`, `signals`, `policy`, `fallback_chain`, `route_confidence` und `explain`. Bei `activate_slot=true` wird nur aktiviert, wenn die Orchestrator-Policy es erlaubt.

`POST /api/orchestrator/start-health` ist der empfohlene geführte Startpfad: zuerst Route planen, Policy/Fallback anwenden, Slot/Session anwenden, dann Start + Healthcheck ausführen. Slots mit `allow_start=false` werden dabei übersprungen.

`GET /api/orchestrator/experience`, `GET /api/orchestrator/experience/cards`, `GET /api/orchestrator/experience/matrix`, `GET /api/orchestrator/experience/compatibility` und `GET /api/orchestrator/learning` zeigen Slot-Erfahrung, Cockpit-Cards, Slot/Modell/Hardware-Matrix, Model/Slot-Kompatibilität und den Learning-Kontext für Routing. Neben Orchestrator Start-Health schreiben auch Start-Health, Prompt-Benchmark, Known Fast-Start und Autotune Slot-Erfahrungen, sofern ein aktiver Slot bekannt ist.

`GET /api/orchestrator/policy/strictness-modes` listet `conservative`, `balanced`, `aggressive` und `manual_only`. `POST /api/orchestrator/simulate` simuliert typische Zustände wie `healthy`, `low_vram`, `critical_vram`, `dead` oder `idle`, ohne einen echten Runtime-Start auszuführen; optional kann `strictness_mode` für die Simulation gesetzt werden.

### Slot Intelligence Correctness v2.3.1

`orchestrator.slot_experience.quality_decay_days` wird beim Lesen von Slot Experience angewendet. Antworten aus `experience`, `experience/cards`, `experience/matrix`, `experience/compatibility` und `learning` können deshalb zusätzlich enthalten:

```text
raw_quality_score
decayed_quality_score
quality_decay_factor
quality_age_days
quality_stale
canary_required
```

`quality_score` ist der decayed Score, den Routing und Cockpit verwenden. `raw_quality_score` bleibt erhalten, damit die UI erklären kann, wie stark alte Erfahrung abgewertet wurde.

Policy-Strictness nutzt in v2.3.1 das Preset als Quelle der Aktivierungsschwellen. Manuelle Änderungen gehören nach `orchestrator.policy.overrides`; alte Top-Level-Werte werden nur noch genutzt, wenn `use_legacy_threshold_overrides=true` gesetzt ist.

Slot Experience aus Raw-/Nicht-Orchestrator-Pfaden wird als `slot_assignment.method=active_slot_inferred` markiert. Das signalisiert: Der aktive Slot wurde als Lernkontext verwendet, aber der Pfad wurde nicht explizit über den Orchestrator geroutet.
