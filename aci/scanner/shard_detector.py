from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

SHARD_RE = re.compile(
    r"^(?P<prefix>.+)-(?P<index>\d{5})-of-(?P<total>\d{5})\.gguf$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedShardName:
    prefix: str
    index: int
    total: int
    path: Path

    @property
    def is_start_shard(self) -> bool:
        return self.index == 1

    @property
    def group_key(self) -> Tuple[str, int, str]:
        return (str(self.path.parent).lower(), self.total, self.prefix.lower())


def parse_shard(path: Path) -> Optional[ParsedShardName]:
    match = SHARD_RE.match(path.name)
    if not match:
        return None
    return ParsedShardName(
        prefix=match.group("prefix"),
        index=int(match.group("index")),
        total=int(match.group("total")),
        path=path,
    )


def is_followup_shard(path: Path) -> bool:
    parsed = parse_shard(path)
    return bool(parsed and parsed.index > 1)


def group_shards(paths: Iterable[Path]) -> Dict[Tuple[str, int, str], List[ParsedShardName]]:
    groups: Dict[Tuple[str, int, str], List[ParsedShardName]] = {}
    for path in paths:
        parsed = parse_shard(path)
        if not parsed:
            continue
        groups.setdefault(parsed.group_key, []).append(parsed)

    for key in list(groups.keys()):
        groups[key] = sorted(groups[key], key=lambda item: item.index)
    return groups


def start_shard_for_group(shards: List[ParsedShardName]) -> Optional[ParsedShardName]:
    for shard in shards:
        if shard.index == 1:
            return shard
    return None


def group_is_complete(shards: List[ParsedShardName]) -> bool:
    if not shards:
        return False
    expected_total = shards[0].total
    indexes = {s.index for s in shards}
    return indexes == set(range(1, expected_total + 1))
