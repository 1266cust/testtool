from __future__ import annotations

from pathlib import Path

import pytest

from test_tool.web import app


@pytest.fixture
def client(tmp_path: Path, monkeypatch):
    from test_tool import web as web_mod
    from test_tool.agent import session as session_mod

    monkeypatch.setattr(web_mod, "_WEB_ACCESS_TOKEN", "")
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


class TestAgentRunEndpoint:
    def test_missing_session_id(self, client):
        resp = client.post("/agent-run", data={})
        assert resp.status_code == 400
        assert resp.get_json()["success"] is False

    def test_direct_regression_streams_events_and_persists(self, client, tmp_path: Path, monkeypatch):
        from test_tool import web as web_mod
        from test_tool.agent.session import get_or_create_session

        session = get_or_create_session(
            "run1", tmp_path / "agent_uploads", tmp_path / "outputs" / "agent"
        )
        (session.output_dir / "test_automation.py").write_text(
            "def test_tc_000001():\n    assert True\n",
            encoding="utf-8",
        )

        def fake_run(ctx):
            ctx.emit("progress", {
                "tool": "run_automation_code",
                "stage": "executing",
                "current": 0,
                "total": 1,
                "message": "正在执行整体回归脚本",
            })
            run = {
                "run_id": "r1",
                "started_at": "2026-12-02T10:00:00",
                "finished_at": "2026-12-02T10:00:01",
                "duration_seconds": 1,
                "total": 1,
                "passed": 1,
                "failed": 0,
                "errors": 0,
                "skipped": 0,
                "all_passed": True,
                "case_results": [{"case_id": "TC-000001", "status": "passed"}],
            }
            ctx.session.execution_runs.append(run)
            return {
                "ok": True,
                "run_id": "r1",
                "total": 1,
                "passed": 1,
                "failed": 0,
                "errors": 0,
                "skipped": 0,
                "all_passed": True,
                "duration_seconds": 1,
                "case_results": run["case_results"],
                "report_file": {"name": "report.json", "url": "/download/run1/report.json", "format": "json"},
                "files": [],
            }

        monkeypatch.setattr(web_mod, "run_automation_code", fake_run)

        resp = client.post("/agent-run", data={"session_id": "run1"})

        assert resp.status_code == 200
        assert resp.mimetype == "text/event-stream"
        text = resp.data.decode("utf-8")
        assert "event: session" in text
        assert "event: tool_call" in text
        assert "event: progress" in text
        assert "event: tool_result" in text
        assert "event: done" in text
        assert session.execution_runs
        assert (session.output_dir / "session_state.json").exists()
