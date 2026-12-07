# Release Notes – v2.3.1 Slot Intelligence Correctness & Policy Polish

## Neu / Behoben

- `quality_decay_days` aus `orchestrator.slot_experience` wird jetzt angewendet.
- Alte Slot-Erfahrungen werden in `quality_score` abgewertet, behalten aber `raw_quality_score`.
- Stale Slot-Erfahrung markiert `quality_stale=true` und `canary_required=true`.
- Policy Strictness Modes überdecken nicht mehr unbeabsichtigt durch alte Top-Level-Thresholds.
- Numerische Policy-Anpassungen laufen jetzt sauber über `policy.overrides`.
- Raw-/Nicht-Orchestrator-Pfade markieren Slot Experience als `active_slot_inferred`.
- Slot Cards und Model/Slot Compatibility enthalten Decay-/Canary-Hinweise.
- UI-/Doku-Texte und Release-Metadaten auf v2.3.1 aktualisiert.

## Warum das wichtig ist

v2.3.0 brachte das Slot Intelligence Cockpit. v2.3.1 macht die darunterliegende Entscheidungsschicht korrekter: alte Erfahrungen dominieren nicht dauerhaft, Strictness-Presets verhalten sich vorhersagbar und Slot-Learning aus Raw-Pfaden wird klar als abgeleitetes Signal gekennzeichnet.

## Validierung

```text
validate_project.py: ACI validation OK
pytest: 147 passed
Release-ZIP: sauber
Runtime/Testdaten im Release: keine
settings.json nicht im Release
admin_token.txt nicht im Release
requirements-dev.txt nicht im Release
ZIP-Pfad-Traversal: keine gefunden
```
