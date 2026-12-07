from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from aci.api.slot_server import app
from aci.models import RuntimeProfile
from aci.security import OverrideError, apply_safe_profile_override


def test_safe_profile_override_allows_runtime_knobs():
    profile = RuntimeProfile(id="p", model_id="m", label="P", model_path="model.gguf")
    audit = apply_safe_profile_override(profile, {"ctx": 8192, "ngl": 28, "tensor_split": "0.9,1.1", "jinja": False})
    assert profile.ctx == 8192
    assert profile.ngl == 28
    assert profile.tensor_split == "0.9,1.1"
    assert profile.jinja is False
    assert audit.applied["ngl"] == 28


def test_profile_override_blocks_dangerous_fields():
    profile = RuntimeProfile(id="p", model_id="m", label="P", model_path="model.gguf")
    with pytest.raises(OverrideError) as exc:
        apply_safe_profile_override(profile, {"llama_server": "C:/Windows/System32/calc.exe", "extra_args": ["--bad"]})
    assert "llama_server" in exc.value.audit.blocked
    assert "extra_args" in exc.value.audit.blocked
    assert profile.llama_server == ""


def test_admin_token_required_when_configured(monkeypatch):
    monkeypatch.setenv("ACI_ADMIN_TOKEN", "test-token")
    client = TestClient(app)
    unauth = client.get("/api/settings")
    assert unauth.status_code == 401
    ok = client.get("/api/settings", headers={"X-ACI-Admin-Token": "test-token"})
    assert ok.status_code == 200


def test_admin_token_can_be_supplied_as_query_parameter(monkeypatch):
    monkeypatch.setenv("ACI_ADMIN_TOKEN", "query-token")
    client = TestClient(app)
    ok = client.get("/api/settings?token=query-token")
    assert ok.status_code == 200
    bad = client.get("/api/settings?token=wrong-token")
    assert bad.status_code == 401


def test_query_token_is_localhost_only_by_default(monkeypatch):
    monkeypatch.setenv("ACI_ADMIN_TOKEN", "remote-query-token")
    remote_client = TestClient(app, client=("203.0.113.10", 4321))
    denied = remote_client.get("/api/settings?token=remote-query-token")
    assert denied.status_code == 401
    ok = remote_client.get("/api/settings", headers={"Authorization": "Bearer remote-query-token"})
    assert ok.status_code == 200
