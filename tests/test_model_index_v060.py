from __future__ import annotations

from pathlib import Path

from aci.index.model_index import ModelIndex


def test_model_index_caches_and_rescans(tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    first = model_dir / "Tiny-Q4_K_M.gguf"
    first.write_text("mock")
    index = ModelIndex()
    models = index.scan([str(model_dir)])
    assert len(models) == 1
    assert index.status()["cached_models"] == 1
    second = model_dir / "Other-Q4_K_M.gguf"
    second.write_text("mock")
    # Directory mtime can be coarse on some platforms; force must always rescan.
    models2 = index.scan([str(model_dir)], force=True)
    assert len(models2) == 2
