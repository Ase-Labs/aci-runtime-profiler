from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List


@dataclass(frozen=True)
class OperatingMode:
    """User-facing operating mode.

    This is the product bridge between normal language (stable, fast, laptop)
    and technical runtime knobs (ctx, ngl, batch, ubatch, timeout policy).
    ACI uses the mode as a policy bias, not as a blind fixed profile.
    """

    id: str
    label: str
    goal: str
    description: str
    stability_bias: int
    speed_bias: int
    memory_safety_bias: int
    context_bias: int
    reasoning_bias: int
    expert_visible: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


MODES: Dict[str, OperatingMode] = {
    "auto": OperatingMode(
        id="auto",
        label="Automatisch",
        goal="ACI wählt den besten sicheren Kandidaten anhand Modell, Hardware, Request und Erfahrung.",
        description="Standardmodus für die meisten Nutzer. ACI entscheidet situativ.",
        stability_bias=2,
        speed_bias=1,
        memory_safety_bias=2,
        context_bias=1,
        reasoning_bias=1,
    ),
    "stable": OperatingMode(
        id="stable",
        label="Stabil",
        goal="Zuverlässiger Betrieb mit geringer Absturz- und OOM-Gefahr.",
        description="Konservativer GPU-Offload, geringere Batch-Werte, gute Speicherreserve.",
        stability_bias=5,
        speed_bias=0,
        memory_safety_bias=4,
        context_bias=1,
        reasoning_bias=1,
    ),
    "fast": OperatingMode(
        id="fast",
        label="Schnell",
        goal="Mehr Geschwindigkeit bei akzeptablem Risiko.",
        description="Aggressiverer GPU-Offload, wenn genug VRAM-Headroom vorhanden ist.",
        stability_bias=1,
        speed_bias=5,
        memory_safety_bias=1,
        context_bias=0,
        reasoning_bias=0,
    ),
    "laptop_saver": OperatingMode(
        id="laptop_saver",
        label="Laptop-schonend",
        goal="Kühl, stabil und sparsam auf kleinen Geräten laufen.",
        description="Kleiner Kontext, niedrige Batch-Werte, wenig Speicher- und GPU-Druck.",
        stability_bias=4,
        speed_bias=0,
        memory_safety_bias=5,
        context_bias=-1,
        reasoning_bias=0,
    ),
    "long_context": OperatingMode(
        id="long_context",
        label="Langer Kontext",
        goal="Mehr Dokument-/Chat-Kontext statt maximaler Geschwindigkeit.",
        description="Kontextfenster priorisieren, speicherkritische Werte vorsichtiger wählen.",
        stability_bias=3,
        speed_bias=0,
        memory_safety_bias=3,
        context_bias=5,
        reasoning_bias=1,
    ),
    "low_memory": OperatingMode(
        id="low_memory",
        label="Wenig Speicher",
        goal="Ein Modell auf knapper Hardware möglichst stabil nutzbar machen.",
        description="Sehr konservative Speicherwerte und Recovery-nahe Einstellungen.",
        stability_bias=5,
        speed_bias=-1,
        memory_safety_bias=5,
        context_bias=-2,
        reasoning_bias=0,
    ),
    "reasoning": OperatingMode(
        id="reasoning",
        label="Reasoning / schweres Denken",
        goal="Längere Denkprozesse und reasoning_content korrekt behandeln.",
        description="Mehr Toleranz für lange Antwortzeiten und reasoning-only Zwischenzustände.",
        stability_bias=3,
        speed_bias=0,
        memory_safety_bias=2,
        context_bias=2,
        reasoning_bias=5,
    ),
    "coding": OperatingMode(
        id="coding",
        label="Coding",
        goal="Stabile Codeantworten mit brauchbarem Kontext und Ausgabeumfang.",
        description="Mittlerer bis großer Kontext, stabile Ausgabe, keine aggressive Kürzung.",
        stability_bias=3,
        speed_bias=1,
        memory_safety_bias=2,
        context_bias=3,
        reasoning_bias=2,
    ),
    "recovery": OperatingMode(
        id="recovery",
        label="Recovery",
        goal="Nach Fehlern wieder sicher lauffähig werden.",
        description="Niedrigstes Risiko: ctx, ngl, batch und ubatch stark reduzieren.",
        stability_bias=6,
        speed_bias=-2,
        memory_safety_bias=6,
        context_bias=-3,
        reasoning_bias=0,
    ),
    "expert": OperatingMode(
        id="expert",
        label="Experte",
        goal="Volle Kontrolle und Transparenz für Power-User.",
        description="ACI zeigt technische Parameter offen und greift nur minimal ein.",
        stability_bias=1,
        speed_bias=1,
        memory_safety_bias=1,
        context_bias=1,
        reasoning_bias=1,
        expert_visible=True,
    ),
}


def list_operating_modes() -> List[Dict[str, Any]]:
    return [m.to_dict() for m in MODES.values()]


def get_operating_mode(mode_id: str | None) -> OperatingMode:
    if not mode_id:
        return MODES["auto"]
    return MODES.get(str(mode_id).strip().lower(), MODES["auto"])


def normalize_mode_id(mode_id: str | None) -> str:
    return get_operating_mode(mode_id).id
