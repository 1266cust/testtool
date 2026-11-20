from __future__ import annotations

from pathlib import Path

import pytest

from test_tool.web import app


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    from test_tool import web as web_mod
    from test_tool.agent import session as session_mod

    monkeypatch.setattr(web_mod, "_WEB_ACCESS_TOKEN", "")
    # 下载端点按 OUTPUT_ROOT/<job> 与 OUTPUT_ROOT/agent/<job> 查找，
    # 故 AGENT_OUTPUT_ROOT 需挂在 OUTPUT_ROOT/agent 下，与真实结构一致
    monkeypatch.setattr(web_mod, "OUTPUT_ROOT", tmp_path / "outputs")
    web_mod.AGENT_UPLOAD_ROOT = tmp_path / "agent_uploads"
    web_mod.AGENT_OUTPUT_ROOT = tmp_path / "outputs" / "agent"
    session_mod._SESSIONS.clear()
    session_mod._SESSION_DIRS.clear()
    app.config["TESTING"] = True
    with app.test_client() as c:
        yield c
    session_mod._SESSIONS.clear()
    session_mod._SESSION_DIRS.clear()


class TestAgentHistoryEndpoint:
    def test_missing_session_id(self, client):
        resp = client.get("/agent-history")
        assert resp.status_code == 400
        assert resp.get_json()["exists"] is False

    def test_empty_session_not_exists(self, client):
        resp = client.get("/agent-history?session_id=ghost")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["exists"] is False

    def test_existing_session_returns_messages_and_status(self, client, tmp_path: Path):
        from test_tool.agent.session import get_or_create_session
        from test_tool.core.models import TestCase

        session = get_or_create_session("hist1", tmp_path / "agent_uploads", tmp_path / "outputs" / "agent")
        session.requirement_text = "登录需求" * 50
        session.cases = [
            TestCase(
                case_id="TC-000001", module="登录模块", name="用例1",
                acceptance_purpose="验证", preconditions="无", steps="1. 操作",
                expected_result="成功", case_type="功能测试", priority="P1",
            )
        ]
        session.messages = [
            {"role": "user", "content": "生成用例"},
            {"role": "assistant", "content": "已生成 1 条用例。"},
        ]

        resp = client.get("/agent-history?session_id=hist1")
        assert resp.status_code == 200
        data = resp.get_json()
        assert data["exists"] is True
        assert data["session_id"] == "hist1"
        assert [m["role"] for m in data["messages"]] == ["user", "assistant"]
        assert data["status"]["total_cases"] == 1
        assert data["status"]["modules"] == ["登录模块"]
        assert data["status"]["reviewed"] is False

    def test_history_restores_after_server_restart(self, client, tmp_path: Path):
        from test_tool.agent import session as session_mod
        from test_tool.agent.session import get_or_create_session

        session = get_or_create_session(
            "hist2", tmp_path / "agent_uploads", tmp_path / "outputs" / "agent"
        )
        session.requirement_text = "订单需求"
        session.messages = [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好！"}]
        session.persist()

        # 模拟重启：清空内存
        session_mod._SESSIONS.clear()
        session_mod._SESSION_DIRS.clear()

        resp = client.get("/agent-history?session_id=hist2")
        data = resp.get_json()
        assert data["exists"] is True
        assert data["status"]["requirement_chars"] == len("订单需求")

    def test_reset_clears_disk_state(self, client, tmp_path: Path):
        from test_tool.agent.session import get_or_create_session

        get_or_create_session("hist3", tmp_path / "agent_uploads", tmp_path / "outputs" / "agent")
        state_file = tmp_path / "outputs" / "agent" / "hist3" / "session_state.json"

        resp = client.post("/agent-reset", json={"session_id": "hist3"})
        assert resp.get_json()["success"] is True
        assert not state_file.exists()

        # 重启后不可恢复
        resp = client.get("/agent-history?session_id=hist3")
        assert resp.get_json()["exists"] is False


class TestDownloadPath:
    def test_download_with_hyphenated_session_id(self, client, tmp_path: Path):
        """agent 会话 ID 常见 e2e-xxx 形式（含连字符），下载不能 404"""
        from test_tool.agent.session import get_or_create_session

        session = get_or_create_session(
            "e2e-abcd1234", tmp_path / "agent_uploads", tmp_path / "outputs" / "agent"
        )
        py_file = session.output_dir / "test_automation.py"
        py_file.write_text("import pytest\n", encoding="utf-8")

        resp = client.get("/download/e2e-abcd1234/test_automation.py")
        assert resp.status_code == 200
        assert b"import pytest" in resp.data

    def test_download_rejects_path_separator_in_job_id(self, client):
        resp = client.get("/download/..%2Fetc/x.txt")
        assert resp.status_code == 404

    def test_download_rejects_dotdot_job_id(self, client):
        resp = client.get("/download/../x/x.txt")
        assert resp.status_code == 404
