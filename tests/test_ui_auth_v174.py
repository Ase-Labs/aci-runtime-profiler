from __future__ import annotations

from pathlib import Path


def test_ui_appends_token_query_and_uses_bearer_header():
    html = (Path(__file__).resolve().parents[1] / "ui" / "Slot.html").read_text(encoding="utf-8")
    assert "function withTokenQuery" in html
    assert "headers['Authorization'] = 'Bearer ' + token" in html
    assert "url.searchParams.set('token', token)" in html
    assert "cache:'no-store'" in html


def test_healthwatch_not_marked_as_public_path():
    html = (Path(__file__).resolve().parents[1] / "ui" / "Slot.html").read_text(encoding="utf-8")
    assert "path === '/api/health'" in html
    assert "path.startsWith('/api/health') ||" not in html
