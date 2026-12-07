from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict

from aci.modes.operating_modes import normalize_mode_id


@dataclass
class RequestProfile:
    prompt: str
    input_tokens_estimate: int
    target_output_tokens: int
    mode: str
    operation_mode: str = "auto"
    latency_priority: str = "medium"
    stability_priority: str = "high"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_tokens(text: str) -> int:
    # Conservative mixed-language estimate. This is backend-neutral and avoids tokenizer dependencies.
    if not text:
        return 0
    chars = len(text)
    words = len(text.split())
    return max(1, int(max(chars / 3.8, words * 1.35)))


def analyze_request(prompt: str, target_output_tokens: int = 256, operation_mode: str = "auto") -> RequestProfile:
    lower = prompt.lower()
    if any(x in lower for x in ["json", "schema", "nur dieses json"]):
        mode = "json_strict"
    elif any(x in lower for x in ["analysiere", "beurteile", "gründlich", "vollständig", "warum"]):
        mode = "reasoning"
    elif any(x in lower for x in ["code", "python", "powershell", "fehler", "stacktrace"]):
        mode = "code_or_debug"
    elif len(prompt) > 8000:
        mode = "long_context"
    else:
        mode = "short_answer"
    return RequestProfile(
        prompt=prompt,
        input_tokens_estimate=estimate_tokens(prompt),
        target_output_tokens=max(1, int(target_output_tokens)),
        mode=mode,
        operation_mode=normalize_mode_id(operation_mode),
    )
