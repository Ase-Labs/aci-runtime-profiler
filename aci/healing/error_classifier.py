from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class ErrorClassification:
    error_class: str
    confidence: float
    explanation: str


def classify_error(log_text: str) -> ErrorClassification:
    lower = log_text.lower()

    if "out of memory" in lower or "cuda error" in lower and "memory" in lower or "oom" in lower:
        return ErrorClassification("out_of_memory", 0.9, "The log indicates GPU or CUDA memory exhaustion.")
    if "failed to load" in lower and "gguf" in lower:
        return ErrorClassification("model_load_failed", 0.8, "The model file could not be loaded.")
    if "address already in use" in lower or "only one usage of each socket" in lower:
        return ErrorClassification("port_in_use", 0.9, "The configured host/port is already occupied.")
    if "no such file" in lower or "cannot find" in lower or "not found" in lower:
        return ErrorClassification("path_not_found", 0.85, "A configured path is missing.")
    if "template" in lower or "chat template" in lower:
        return ErrorClassification("template_problem", 0.65, "The log indicates a template or prompt formatting problem.")
    if "0000" in lower and "of" in lower and "shard" in lower:
        return ErrorClassification("shard_problem", 0.7, "The log indicates a possible shard selection problem.")

    return ErrorClassification("unknown", 0.2, "No known error pattern matched.")
