from __future__ import annotations

from pathlib import Path

import pytest

from test_tool.agent.session import (
    AgentSession,
    create_session,
    get_or_create_session,
    remove_session,
)
from test_tool.core.models import (
    MissingScenario,
    ReviewIssue,
    ReviewResult,
    TestCase,
)


def _make_case(i: int = 1, module: str = "登录模块") -> TestCase:
    return TestCase(
        case_id=f"TC-{i:06d}",
        module=module,
        name=f"用例{i}",
        acceptance_purpose="验证功能",
        preconditions="无",
        steps="1. 打开页面",
        expected_result="页面正常",
        case_type="功能测试",
        priority="P1",
    )


def _make_review() -> ReviewResult:
    return ReviewResult(
        overall_score=88.5,
        dimension_scores={"completeness": 90.0},
        issues=[
            ReviewIssue(
                case_id="TC-000001",
                issue_type="vague_step",
                description="步骤模糊",
                suggestion="细化步骤",
                severity="low",
            )
        ],
        missing_scenarios=[
            MissingScenario(scenario_name="异常登录", priority="P1", suggestion="补充", module_name="登录模块")
        ],
        improvement_suggestions=["建议A"],
        reviewed_at="2026-09-30 10:00:00",
        total_cases=10,
        redundant_cases_count=1,
        missing_scenarios_count=1,
    )


@pytest.fixture
def roots(tmp_path: Path):
    return tmp_path / "uploads", tmp_path / "outputs"


@pytest.fixture(autouse=True)
def _clean_registry():
    yield
    from test_tool.agent import session as session_mod

    session_mod._SESSIONS.clear()
    session_mod._SESSION_DIRS.clear()


class TestPersistRestore:
    def test_persist_then_restore_in_memory_lost(self, roots):
        upload_root, output_root = roots
        session = get_or_create_session("s1", upload_root, output_root)
        session.requirement_text = "登录需求"
        session.cases = [_make_case(1), _make_case(2, module="订单模块")]
        session.review_result = _make_review()
        session.messages = [
            {"role": "user", "content": "生成用例"},
            {"role": "assistant", "content": "已生成 2 条"},
        ]
        session.llm_provider = "deepseek"
        session.llm_model = "glm-5.3-flash"
        session.execution_runs = [{
            "run_id": "r1",
            "total": 1,
            "passed": 1,
            "failed": 0,
            "errors": 0,
            "skipped": 0,
            "case_results": [{"case_id": "TC-000001", "status": "passed"}],
        }]
        session.persist()

        # 模拟服务重启：清空内存注册表
        from test_tool.agent import session as session_mod

        session_mod._SESSIONS.clear()
        session_mod._SESSION_DIRS.clear()

        restored = get_or_create_session("s1", upload_root, output_root)
        assert restored is not session
        assert restored.requirement_text == "登录需求"
        assert len(restored.cases) == 2
        assert all(isinstance(c, TestCase) for c in restored.cases)
        assert restored.cases[0].case_id == "TC-000001"

        review = restored.review_result
        assert isinstance(review, ReviewResult)
        assert review.overall_score == 88.5
        assert isinstance(review.issues[0], ReviewIssue)
        assert isinstance(review.missing_scenarios[0], MissingScenario)
        assert review.issues[0].case_id == "TC-000001"

        assert restored.chat_messages() == [
            {"role": "user", "content": "生成用例"},
            {"role": "assistant", "content": "已生成 2 条"},
        ]
        assert restored.llm_model == "glm-5.3-flash"
        assert restored.execution_runs[0]["run_id"] == "r1"
        assert restored.status_summary()["case_execution_status"]["TC-000001"] == "passed"
        assert restored.status_summary()["execution_history"][0]["run_id"] == "r1"

    def test_status_summary(self, roots):
        upload_root, output_root = roots
        session = get_or_create_session("s2", upload_root, output_root)
        session.requirement_text = "需求" * 100
        session.cases = [_make_case(1), _make_case(2, module="订单模块")]
        session.review_result = _make_review()
        session.export_files = [{"name": "test_cases.xlsx", "url": "/download/s2/test_cases.xlsx", "format": "excel"}]

        summary = session.status_summary()
        assert summary["session_id"] == "s2"
        assert summary["total_cases"] == 2
        assert set(summary["modules"]) == {"登录模块", "订单模块"}
        assert summary["reviewed"] is True
        assert summary["review_score"] == 88.5
        assert len(summary["export_files"]) == 1
        assert summary["latest_execution"] is None

    def test_chat_messages_filters_tool_role(self, roots):
        upload_root, output_root = roots
        session = get_or_create_session("s3", upload_root, output_root)
        session.messages = [
            {"role": "user", "content": "你好"},
            {"role": "assistant", "content": "", "tool_calls": []},
            {"role": "tool", "tool_call_id": "c1", "content": "工具结果"},
            {"role": "assistant", "content": "完成"},
        ]
        visible = session.chat_messages()
        assert [m["role"] for m in visible] == ["user", "assistant"]

    def test_remove_session_purges_disk_state(self, roots):
        upload_root, output_root = roots
        session = get_or_create_session("s4", upload_root, output_root)
        session.requirement_text = "需求"
        session.persist()
        assert (output_root / "s4" / "session_state.json").is_file()

        remove_session("s4")
        assert not (output_root / "s4" / "session_state.json").exists()

        from test_tool.agent import session as session_mod

        assert "s4" not in session_mod._SESSIONS

    def test_restore_corrupted_state_returns_none(self, roots, tmp_path: Path):
        upload_root, output_root = roots
        out_dir = output_root / "s5"
        out_dir.mkdir(parents=True)
        (out_dir / "session_state.json").write_text("{broken json", encoding="utf-8")

        restored = AgentSession.load_from_disk("s5", "s5", upload_root / "s5", out_dir)
        assert restored is None

        # get_or_create 应回退为新建会话
        session = get_or_create_session("s5", upload_root, output_root)
        assert session.requirement_text == ""

    def test_new_session_without_state_file(self, roots):
        upload_root, output_root = roots
        session = get_or_create_session("s6", upload_root, output_root)
        assert isinstance(session, AgentSession)
        assert not session.state_path.is_file()
