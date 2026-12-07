from pathlib import Path

from aci.scanner.gguf_scanner import build_model_objects


def test_followup_shard_without_start_is_not_exposed():
    models = build_model_objects([Path("D:/m/model-00002-of-00006.gguf")])
    assert models == []


def test_shard_group_and_normal_file_are_both_exposed_once():
    files = [
        Path("D:/m/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf"),
        Path("D:/m/GLM-5.2-UD-IQ2_M-00002-of-00006.gguf"),
        Path("D:/m/granite-4.1-30b.Q4_K_M.gguf"),
    ]
    models = build_model_objects(files)
    labels = [m.label for m in models]
    assert "GLM-5.2-UD-IQ2_M" in labels
    assert "granite-4.1-30b.Q4_K_M" in labels
    assert len(models) == 2
