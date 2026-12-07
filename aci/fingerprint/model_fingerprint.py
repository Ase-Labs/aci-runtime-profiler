from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from aci.models import ModelObject


@dataclass
class ModelFingerprint:
    model_id: str
    label: str
    family: str
    size_class: str
    parameter_hint_b: Optional[float]
    quantization: Optional[str]
    format: str
    is_sharded: bool
    file_size_gb: Optional[float]
    requires_template: bool
    fingerprint: str
    shard_files: List[str]
    shard_sizes_bytes: List[int]
    shard_mtimes: List[int]
    quick_hash: Optional[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def build_model_fingerprint(model: ModelObject) -> ModelFingerprint:
    label = model.label
    text = f"{label} {model.start_shard}".lower()
    family = detect_family(text)
    param_b = detect_parameter_hint_b(text)
    size_class = classify_size(param_b)
    paths = _model_paths(model)
    file_size_gb = _total_file_size_gb(paths) or _file_size_gb(model.start_shard)
    requires_template = family in {"qwen", "glm", "deepseek"} or "instruct" in text or "chat" in text
    shard_files = [p.name for p in paths]
    shard_sizes = [_safe_stat_size(p) for p in paths]
    shard_mtimes = [_safe_stat_mtime(p) for p in paths]
    quick_hash = _quick_hash(paths)
    raw = f"{family}|{param_b}|{model.quantization}|{model.format}|{file_size_gb}|{model.is_sharded}|{label}|{shard_files}|{shard_sizes}|{quick_hash}"
    return ModelFingerprint(
        model_id=model.id,
        label=label,
        family=family,
        size_class=size_class,
        parameter_hint_b=param_b,
        quantization=model.quantization,
        format=model.format,
        is_sharded=model.is_sharded,
        file_size_gb=file_size_gb,
        requires_template=requires_template,
        fingerprint=hashlib.sha1(raw.encode("utf-8", errors="ignore")).hexdigest()[:16],
        shard_files=shard_files,
        shard_sizes_bytes=shard_sizes,
        shard_mtimes=shard_mtimes,
        quick_hash=quick_hash,
    )


def detect_family(text: str) -> str:
    if "qwen" in text:
        return "qwen"
    if "llama" in text:
        return "llama"
    if "glm" in text:
        return "glm"
    if "granite" in text:
        return "granite"
    if "mistral" in text or "mixtral" in text:
        return "mistral"
    if "deepseek" in text:
        return "deepseek"
    return "unknown"


def detect_parameter_hint_b(text: str) -> Optional[float]:
    # Match 70b, 122B, 3.5b style tokens. Prefer the largest plausible hint.
    matches = re.findall(r"(?<![a-z0-9])([0-9]+(?:\.[0-9]+)?)\s*b(?![a-z])", text, flags=re.IGNORECASE)
    values = []
    for item in matches:
        try:
            value = float(item)
            if 0.1 <= value <= 1000:
                values.append(value)
        except ValueError:
            pass
    return max(values) if values else None


def classify_size(parameter_hint_b: Optional[float]) -> str:
    if parameter_hint_b is None:
        return "unknown_size"
    if parameter_hint_b < 14:
        return "small"
    if parameter_hint_b < 40:
        return "medium_large"
    if parameter_hint_b < 90:
        return "large"
    return "ultra_large"


def _model_paths(model: ModelObject) -> List[Path]:
    raw = model.source_files or [model.start_shard]
    paths = [Path(p) for p in raw]
    # Keep start shard first, then stable sort others to make the fingerprint reproducible.
    start = Path(model.start_shard)
    rest = sorted([p for p in paths if p != start], key=lambda p: str(p).lower())
    return [start] + rest if start not in rest else rest


def _file_size_gb(path: str) -> Optional[float]:
    try:
        p = Path(path)
        if p.exists():
            return round(p.stat().st_size / (1024**3), 2)
    except Exception:
        pass
    return None


def _total_file_size_gb(paths: List[Path]) -> Optional[float]:
    vals = [_safe_stat_size(p) for p in paths]
    vals = [v for v in vals if v > 0]
    if not vals:
        return None
    return round(sum(vals) / (1024**3), 2)


def _safe_stat_size(path: Path) -> int:
    try:
        return int(path.stat().st_size)
    except Exception:
        return 0


def _safe_stat_mtime(path: Path) -> int:
    try:
        return int(path.stat().st_mtime)
    except Exception:
        return 0


def _quick_hash(paths: List[Path]) -> Optional[str]:
    h = hashlib.sha1()
    any_read = False
    for path in paths:
        try:
            if not path.exists() or not path.is_file():
                continue
            size = path.stat().st_size
            h.update(path.name.encode("utf-8", errors="ignore"))
            h.update(str(size).encode("ascii"))
            with path.open("rb") as f:
                head = f.read(65536)
                h.update(head)
                if size > 65536:
                    f.seek(max(0, size - 65536))
                    h.update(f.read(65536))
            any_read = True
        except Exception:
            continue
    return h.hexdigest()[:16] if any_read else None
