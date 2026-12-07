from pathlib import Path

from aci.scanner.shard_detector import parse_shard, group_shards, start_shard_for_group


def test_parse_shard():
    parsed = parse_shard(Path("GLM-5.2-UD-IQ2_M-00001-of-00006.gguf"))
    assert parsed is not None
    assert parsed.index == 1
    assert parsed.total == 6
    assert parsed.is_start_shard is True


def test_group_shards():
    paths = [
        Path("D:/m/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf"),
        Path("D:/m/GLM-5.2-UD-IQ2_M-00002-of-00006.gguf"),
    ]
    groups = group_shards(paths)
    assert len(groups) == 1
    shards = list(groups.values())[0]
    assert start_shard_for_group(shards).index == 1
