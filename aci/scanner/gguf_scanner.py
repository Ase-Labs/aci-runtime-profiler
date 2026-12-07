from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Set

from aci.models import ModelObject, ShardInfo, safe_model_id
from aci.scanner.shard_detector import group_is_complete, group_shards, parse_shard, start_shard_for_group


def detect_quantization(name: str) -> str | None:
    upper = name.upper()
    known_markers = [
        "UD-IQ2_M", "IQ2_M", "IQ3_M", "IQ4_XS", "IQ4_NL", "Q2_K", "Q3_K_M",
        "Q4_K_M", "Q4_K_S", "Q5_K_M", "Q6_K", "Q8_0", "F16", "BF16",
    ]
    for marker in known_markers:
        if marker.upper() in upper:
            return marker
    return None


def scan_gguf_files(model_dirs: Iterable[str]) -> List[Path]:
    files: List[Path] = []
    for raw_dir in model_dirs:
        if not raw_dir:
            continue
        root = Path(raw_dir).expanduser()
        if not root.exists():
            continue
        files.extend(sorted(root.rglob("*.gguf")))
    return files


def build_model_objects(gguf_files: List[Path]) -> List[ModelObject]:
    groups = group_shards(gguf_files)
    consumed: Set[Path] = set()
    models: List[ModelObject] = []

    for _key, shards in groups.items():
        start = start_shard_for_group(shards)
        if not start:
            # Incomplete shard set without 00001. Do not expose as startable model.
            for shard in shards:
                consumed.add(shard.path)
            continue

        for shard in shards:
            consumed.add(shard.path)

        label = start.prefix
        model = ModelObject(
            id=safe_model_id(label, str(start.path.parent)),
            label=label,
            format="GGUF",
            quantization=detect_quantization(label),
            directory=str(start.path.parent),
            is_sharded=True,
            start_shard=str(start.path),
            shards=[
                ShardInfo(
                    index=s.index,
                    total=s.total,
                    path=str(s.path),
                    name=s.path.name,
                    is_start_shard=s.index == 1,
                )
                for s in shards
            ],
            visible_in_ui=True,
            followup_shards_visible=False,
            requires_special_profile=_requires_special_profile(label),
            source_files=[str(s.path) for s in shards],
        )
        if not group_is_complete(shards):
            model.requires_special_profile = True
        models.append(model)

    for path in gguf_files:
        if path in consumed:
            continue
        parsed = parse_shard(path)
        if parsed and parsed.index > 1:
            continue
        label = path.stem
        models.append(
            ModelObject(
                id=safe_model_id(label, str(path.parent)),
                label=label,
                format="GGUF",
                quantization=detect_quantization(label),
                directory=str(path.parent),
                is_sharded=False,
                start_shard=str(path),
                shards=[],
                visible_in_ui=True,
                followup_shards_visible=False,
                requires_special_profile=_requires_special_profile(label),
                source_files=[str(path)],
            )
        )

    return sorted(models, key=lambda m: (m.label.lower(), m.directory.lower()))


def _requires_special_profile(label: str) -> bool:
    upper = label.upper()
    return "GLM-5.2" in upper or "GLM_5_2" in upper or "UD-IQ2_M" in upper


class GGUFScanner:
    def __init__(self, model_dirs: Iterable[str]):
        self.model_dirs = list(model_dirs)

    def scan(self) -> List[ModelObject]:
        files = scan_gguf_files(self.model_dirs)
        return build_model_objects(files)
