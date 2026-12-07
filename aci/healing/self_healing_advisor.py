from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List

from aci.healing.error_classifier import ErrorClassification
from aci.models import ModelObject, RuntimeProfile


@dataclass
class HealingSuggestion:
    title: str
    explanation: str
    proposed_changes: Dict[str, Any]
    requires_confirmation: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def suggest_for_error(error: ErrorClassification, model: ModelObject | None, profile: RuntimeProfile | None) -> List[HealingSuggestion]:
    suggestions: List[HealingSuggestion] = []

    if model and model.is_sharded:
        suggestions.append(
            HealingSuggestion(
                title="Shard-Startdatei prüfen",
                explanation="Dieses Modell ist ein Shard-Verbund. Nur 00001-of-000XX.gguf sollte gestartet werden.",
                proposed_changes={"model_path": model.start_shard},
            )
        )

    if not profile:
        return suggestions

    if error.error_class == "out_of_memory":
        suggestions.append(
            HealingSuggestion(
                title="Speicherlast reduzieren",
                explanation="Der Fehler sieht nach OOM aus. Reduziere ngl, batch, ubatch oder ctx.",
                proposed_changes={
                    "ngl": max(0, int(profile.ngl * 0.75)),
                    "batch": max(64, int((profile.batch or 512) * 0.5)),
                    "ubatch": max(32, int((profile.ubatch or 128) * 0.5)),
                },
            )
        )
    elif error.error_class == "port_in_use":
        suggestions.append(
            HealingSuggestion(
                title="Alternativen Port verwenden",
                explanation="Der aktuelle Port ist belegt. Vorschlag: nächster Port.",
                proposed_changes={"port": profile.port + 1},
            )
        )
    elif error.error_class == "path_not_found":
        suggestions.append(
            HealingSuggestion(
                title="Pfade prüfen",
                explanation="Ein Modell- oder llama-server-Pfad fehlt. Prüfe settings.json und model_dirs.json.",
                proposed_changes={},
            )
        )
    elif error.error_class == "template_problem":
        suggestions.append(
            HealingSuggestion(
                title="Jinja/Template aktivieren",
                explanation="Aktiviere --jinja oder prüfe das Chat-Template des Modells.",
                proposed_changes={"jinja": True},
            )
        )
    else:
        suggestions.append(
            HealingSuggestion(
                title="Konservatives Profil testen",
                explanation="Unbekannter Fehler. ACI empfiehlt konservative Startwerte.",
                proposed_changes={
                    "ngl": min(profile.ngl, 16),
                    "batch": min(profile.batch or 512, 512),
                    "ubatch": min(profile.ubatch or 128, 128),
                },
            )
        )

    return suggestions
