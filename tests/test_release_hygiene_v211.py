from pathlib import Path

from scripts.build_release import is_excluded


def test_requirements_dev_is_excluded_from_release():
    root = Path(__file__).resolve().parents[1]
    assert is_excluded(root / "requirements-dev.txt", root) is True


def test_requirements_lock_is_present_for_reproducible_snapshot():
    root = Path(__file__).resolve().parents[1]
    lock = root / "requirements.lock.txt"
    text = lock.read_text(encoding="utf-8")
    assert "fastapi==" in text
    assert "pydantic==" in text
