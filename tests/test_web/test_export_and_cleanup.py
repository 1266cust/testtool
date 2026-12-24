from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_tool.agent.agent import TestAgent, _tool_result_limit
from test_tool.agent.session import create_session
from test_tool.agent.tools import ToolContext, export_test_cases
from test_tool.core.models import TestCase


@pytest.fixture
def session(tmp_path: Path):
    return create_session("t-export", "t-export", tmp_path / "uploads", tmp_path / "outputs")


@pytest.fixture
def llm_env():
    return SimpleNamespace(
        provider="deepseek", model_name="glm-5.3-flash", api_key=None, base_url=None,
        vision_provider=None, vision_model_name=None, vision_api_key=None, vision_base_url=None,
    )


def make_ctx(session, llm_env):
    return ToolContext(session=session, llm_client=None, llm_env=llm_env, emit=lambda *_: None)


class TestExportFormats:
    @pytest.fixture(autouse=True)
    def _prepare(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        session.cases = [
            TestCase("TC-000001", "登录模块", "账号密码登录", "验证登录", "无", "1. 输入\n2. 点击", "登录成功", "功能测试", "P0"),
        ]
        self.ctx = ctx

    def test_export_markdown(self, session):
        result = export_test_cases(self.ctx, format="markdown")
        assert result["ok"] is True
        assert result["exported_formats"] == ["markdown"]
        assert (session.output_dir / "test_cases.md").exists()
        assert result["latest"]["url"] == "/download/t-export/test_cases.md"

    def test_export_defaults_to_markdown(self, session):
        result = export_test_cases(self.ctx)
        assert result["ok"] is True
        assert result["exported_formats"] == ["markdown"]
        assert (session.output_dir / "test_cases.md").exists()

    def test_export_xmind(self, session):
        result = export_test_cases(self.ctx, format="xmind")
        assert result["ok"] is True
        assert result["exported_formats"] == ["xmind"]
        assert (session.output_dir / "test_cases.xmind").exists()
        assert result["latest"]["url"] == "/download/t-export/test_cases.xmind"

    def test_export_freemind(self, session):
        result = export_test_cases(self.ctx, format="freemind")
        assert result["ok"] is True
        assert (session.output_dir / "test_cases.mm").exists()

    def test_export_all_formats(self, session):
        result = export_test_cases(self.ctx, format="all")
        assert result["ok"] is True
        assert result["exported_formats"] == ["markdown", "excel", "csv", "word", "xmind", "freemind"]
        for name in ("test_cases.md", "test_cases.xlsx", "test_cases.csv", "test_cases.docx", "test_cases.xmind", "test_cases.mm"):
            assert (session.output_dir / name).exists(), name
        assert len(result["files"]) == 6

    def test_export_unknown_format_falls_back_markdown(self, session):
        result = export_test_cases(self.ctx, format="pdf")
        assert result["ok"] is True
        assert result["exported_formats"] == ["markdown"]

    def test_export_no_cases(self, session):
        session.cases = []
        result = export_test_cases(self.ctx, format="excel")
        assert result["ok"] is False


class TestToolResultLimits:
    def test_custom_limits(self):
        assert _tool_result_limit("get_session_status") == 8000
        assert _tool_result_limit("get_case_statistics") == 8000
        assert _tool_result_limit("review_test_cases") == 6000
        assert _tool_result_limit("export_test_cases") == 4000  # 默认
        assert _tool_result_limit("unknown_tool") == 4000

    def test_serialize_result_with_tool_name(self):
        long_result = {"data": "x" * 9000}
        text = TestAgent._serialize_result(long_result, "export_test_cases")
        assert len(text) < 5000
        assert "已截断" in text
        assert "分页" in text

    def test_serialize_result_within_limit_not_truncated(self):
        result = {"ok": True, "count": 5}
        text = TestAgent._serialize_result(result, "generate_test_cases")
        assert "已截断" not in text


class TestDiskCleanup:
    def test_cleanup_removes_expired_dirs(self, tmp_path: Path, monkeypatch):
        from test_tool import web as web_mod

        upload_root = tmp_path / "uploads"
        output_root = tmp_path / "outputs"
        upload_root.mkdir()
        output_root.mkdir()
        monkeypatch.setattr(web_mod, "UPLOAD_ROOT", upload_root)
        monkeypatch.setattr(web_mod, "OUTPUT_ROOT", output_root)

        # 过期目录（20 天前）
        old_dir = output_root / "old-job"
        old_dir.mkdir()
        old_file = old_dir / "test_cases.xlsx"
        old_file.write_bytes(b"x")
        old_time = time.time() - 20 * 86400
        import os
        os.utime(old_file, (old_time, old_time))

        # 新目录
        new_dir = output_root / "new-job"
        new_dir.mkdir()
        (new_dir / "test_cases.xlsx").write_bytes(b"x")

        removed = web_mod.cleanup_expired_dirs(14)
        assert removed == 1
        assert not old_dir.exists()
        assert new_dir.exists()

    def test_cleanup_disabled_when_zero(self, tmp_path: Path, monkeypatch):
        from test_tool import web as web_mod

        output_root = tmp_path / "outputs"
        output_root.mkdir()
        monkeypatch.setattr(web_mod, "UPLOAD_ROOT", tmp_path / "uploads")
        monkeypatch.setattr(web_mod, "OUTPUT_ROOT", output_root)
        assert web_mod.cleanup_expired_dirs(0) == 0
