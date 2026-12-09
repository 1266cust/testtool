from __future__ import annotations

import json
from pathlib import Path

import pytest

from test_tool.web import app


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    from test_tool import web as web_mod
    from test_tool.llm import config_loader

    config_path = tmp_path / "llm_config.json"
    monkeypatch.setattr(web_mod, "_WEB_ACCESS_TOKEN", "")
    monkeypatch.setattr(config_loader, "get_llm_config_path", lambda: config_path)
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c, config_path


class TestLLMConfigApi:
    def test_save_mask_and_reload_config(self, client):
        c, config_path = client

        resp = c.post(
            "/api/llm/config",
            json={
                "name": "DeepSeek 常用",
                "provider": "deepseek",
                "model_name": "deepseek-chat",
                "api_key": "sk-test-123456789",
                "base_url": "https://api.deepseek.com/v1",
            },
        )

        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True
        assert data["active_profile"] == "DeepSeek 常用"
        assert data["provider"] == "deepseek"
        assert data["model_name"] == "deepseek-chat"
        assert data["available"] is True
        assert "sk-test-123456789" not in resp.get_data(as_text=True)
        assert data["profiles"][0]["api_key_masked"] == "sk-t****6789"

        saved = json.loads(config_path.read_text(encoding="utf-8"))
        assert saved["active_profile"] == "DeepSeek 常用"
        assert saved["profiles"]["DeepSeek 常用"]["api_key"] == "sk-test-123456789"

        resp = c.get("/api/llm/config")
        assert resp.status_code == 200
        assert resp.get_json()["model_name"] == "deepseek-chat"

    def test_switch_profile_and_keep_saved_key(self, client):
        c, config_path = client

        c.post(
            "/api/llm/config",
            json={
                "name": "OpenAI 生产",
                "provider": "openai",
                "model_name": "gpt-test",
                "api_key": "sk-old-key-123456",
            },
        )
        c.post(
            "/api/llm/config",
            json={
                "name": "DeepSeek 常用",
                "provider": "deepseek",
                "model_name": "deepseek-chat",
                "api_key": "sk-deepseek-123456",
            },
        )
        c.post(
            "/api/llm/config",
            json={
                "name": "OpenAI 生产",
                "provider": "openai",
                "model_name": "gpt-test-new",
                "api_key": "",
                "activate": True,
            },
        )

        saved = json.loads(config_path.read_text(encoding="utf-8"))
        assert saved["profiles"]["OpenAI 生产"]["api_key"] == "sk-old-key-123456"
        assert saved["profiles"]["OpenAI 生产"]["model_name"] == "gpt-test-new"
        assert saved["active_profile"] == "OpenAI 生产"

        resp = c.post("/api/llm/switch", json={"name": "DeepSeek 常用"})
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["success"] is True
        assert data["active_profile"] == "DeepSeek 常用"
        assert data["model_name"] == "deepseek-chat"

    def test_invalid_profile_name_returns_400(self, client):
        c, _ = client

        resp = c.post(
            "/api/llm/config",
            json={"name": "", "provider": "deepseek", "model_name": "deepseek-chat"},
        )

        assert resp.status_code == 400
        assert resp.get_json()["success"] is False

    def test_switch_missing_profile_returns_400(self, client):
        c, _ = client

        resp = c.post("/api/llm/switch", json={"name": "不存在"})

        assert resp.status_code == 400
        assert "不存在" in resp.get_json()["error"]
