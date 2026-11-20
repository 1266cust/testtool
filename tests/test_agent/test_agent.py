from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from test_tool.agent.agent import TestAgent
from test_tool.agent.session import create_session
from test_tool.agent.tools import (
    TOOL_HANDLERS,
    TOOL_SCHEMAS,
    ToolContext,
    auto_fix_test_cases,
    clear_requirement_context,
    delete_test_cases,
    export_test_cases,
    generate_test_cases,
    get_case_statistics,
    get_requirement_text,
    get_session_status,
    get_test_case_detail,
    import_test_cases,
    list_test_cases,
    parse_requirements,
    review_test_cases,
    update_test_case,
)

REQUIREMENT = """# 登录模块
- 支持账号密码登录
- 支持验证码登录
- 密码错误应提示
# 订单模块
- 新增订单
- 取消订单
"""


@pytest.fixture
def session(tmp_path: Path):
    return create_session(
        "test-session",
        "test-session",
        tmp_path / "uploads",
        tmp_path / "outputs",
    )


@pytest.fixture
def llm_env():
    return SimpleNamespace(
        provider="deepseek",
        model_name="deepseek-chat",
        api_key=None,
        base_url=None,
        vision_provider=None,
        vision_model_name=None,
        vision_api_key=None,
        vision_base_url=None,
    )


def make_ctx(session, llm_env):
    return ToolContext(session=session, llm_client=None, llm_env=llm_env, emit=lambda *_: None)


class TestToolSchemas:
    def test_expected_tools_registered(self):
        names = {t["function"]["name"] for t in TOOL_SCHEMAS}
        assert names == {
            "parse_requirements",
            "generate_test_cases",
            "list_test_cases",
            "get_test_case_detail",
            "update_test_case",
            "delete_test_cases",
            "get_case_statistics",
            "import_test_cases",
            "review_test_cases",
            "auto_fix_test_cases",
            "export_test_cases",
            "generate_automation_code",
            "run_automation_code",
            "get_session_status",
            "get_requirement_text",
            "clear_requirement_context",
        }
        assert names == set(TOOL_HANDLERS.keys())


class TestToolsDirectly:
    def test_parse_requirements_from_text(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        result = parse_requirements(ctx, text=REQUIREMENT)
        assert result["ok"] is True
        assert result["added_chars"] > 0
        assert "登录模块" in session.requirement_text

    def test_generate_then_list_then_export(self, session, llm_env, tmp_path: Path):
        ctx = make_ctx(session, llm_env)
        assert parse_requirements(ctx, text=REQUIREMENT)["ok"] is True

        gen = generate_test_cases(ctx, mode="template", min_cases=10)
        assert gen["ok"] is True
        assert gen["count"] >= 10
        assert session.cases

        listed = list_test_cases(ctx, limit=5)
        assert listed["ok"] is True
        assert listed["total"] == len(session.cases)
        assert len(listed["cases"]) <= 5

        exported = export_test_cases(ctx, format="excel")
        assert exported["ok"] is True
        assert exported["latest"]["url"].startswith("/download/")
        assert (tmp_path / "outputs" / "test_cases.xlsx").exists()

    def test_review_requires_llm(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        parse_requirements(ctx, text=REQUIREMENT)
        generate_test_cases(ctx, mode="template", min_cases=5)
        result = review_test_cases(ctx)
        assert result["ok"] is False
        assert "API Key" in result["error"]

    def test_auto_fix_requires_review(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        parse_requirements(ctx, text=REQUIREMENT)
        generate_test_cases(ctx, mode="template", min_cases=5)
        result = auto_fix_test_cases(ctx)
        assert result["ok"] is False
        assert "评审" in result["error"]


class TestNewTools:
    @pytest.fixture
    def prepared(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        assert parse_requirements(ctx, text=REQUIREMENT)["ok"] is True
        assert generate_test_cases(ctx, mode="template", min_cases=10)["ok"] is True
        return ctx

    def test_get_session_status(self, prepared, session):
        result = get_session_status(prepared)
        assert result["ok"] is True
        assert result["requirement_chars"] > 0
        assert result["total_cases"] == len(session.cases)
        assert result["reviewed"] is False
        assert result["modules"]

    def test_get_requirement_text_pagination(self, prepared):
        first = get_requirement_text(prepared, offset=0, limit=50)
        assert first["ok"] is True
        assert len(first["content"]) == 50
        assert first["has_more"] is True
        assert first["total_chars"] > 50

        second = get_requirement_text(prepared, offset=50, limit=5000)
        assert second["ok"] is True
        assert second["has_more"] is False

    def test_get_requirement_text_empty(self, session, llm_env):
        result = get_requirement_text(make_ctx(session, llm_env))
        assert result["ok"] is False
        assert "parse_requirements" in result["error"]

    def test_get_test_case_detail(self, prepared, session):
        case_id = session.cases[0].case_id
        result = get_test_case_detail(prepared, case_id=case_id)
        assert result["ok"] is True
        assert result["case"]["case_id"] == case_id
        for field in ("name", "steps", "expected_result", "priority"):
            assert field in result["case"]

        missing = get_test_case_detail(prepared, case_id="TC-999999")
        assert missing["ok"] is False
        assert "list_test_cases" in missing["error"]

    def test_update_test_case_partial_fields(self, prepared, session):
        case_id = session.cases[0].case_id
        result = update_test_case(
            prepared, case_id=case_id, name="新用例名称", priority="p0"
        )
        assert result["ok"] is True
        assert set(result["updated_fields"]) == {"name", "priority"}
        assert session.cases[0].name == "新用例名称"
        assert session.cases[0].priority == "P0"
        # 未提供的字段保持不变
        old_steps = session.cases[0].steps
        assert result["case"]["steps"] == old_steps

    def test_update_test_case_requires_fields(self, prepared, session):
        case_id = session.cases[0].case_id
        result = update_test_case(prepared, case_id=case_id)
        assert result["ok"] is False
        assert "未提供任何要更新的字段" in result["error"]

    def test_delete_test_cases_by_ids(self, prepared, session):
        before = len(session.cases)
        target_ids = [c.case_id for c in session.cases[:3]]
        result = delete_test_cases(prepared, case_ids=target_ids)
        assert result["ok"] is True
        assert result["deleted_count"] == 3
        assert result["remaining_count"] == before - 3
        assert result["missing_ids"] == []
        assert len(session.cases) == before - 3

    def test_delete_test_cases_reports_missing(self, prepared):
        result = delete_test_cases(prepared, case_ids=["TC-999999"])
        assert result["ok"] is False
        assert "TC-999999" in result["error"]

    def test_delete_test_cases_requires_args(self, prepared):
        result = delete_test_cases(prepared)
        assert result["ok"] is False
        assert "case_ids" in result["error"]

    def test_get_case_statistics(self, prepared):
        result = get_case_statistics(prepared)
        assert result["ok"] is True
        assert result["total"] == sum(result["by_module"].values())
        assert result["total"] == sum(result["by_priority"].values())
        assert result["total"] == sum(result["by_case_type"].values())

    def test_import_test_cases_append(self, prepared, session, tmp_path):
        csv_path = tmp_path / "existing.csv"
        csv_path.write_text(
            "\ufeff用例ID,用例模块,用例名称,验收目的,预置条件,操作步骤,预期结果,用例类型,优先级\n"
            "TC-000001,导入模块,导入的用例,验证导入,无,1. 打开页面,页面正常显示,功能测试,P1\n",
            encoding="utf-8",
        )
        before = len(session.cases)
        result = import_test_cases(prepared, path=str(csv_path))
        assert result["ok"] is True
        assert result["imported_count"] == 1
        assert result["mode"] == "append"
        assert len(session.cases) == before + 1
        assert "导入模块" in result["modules"]

    def test_import_test_cases_renumber_conflicts(self, prepared, session, tmp_path):
        csv_path = tmp_path / "dup.csv"
        csv_path.write_text(
            "\ufeff用例ID,用例模块,用例名称,操作步骤,预期结果,优先级\n"
            f"{session.cases[0].case_id},冲突模块,冲突用例,1. 操作,结果,P2\n",
            encoding="utf-8",
        )
        result = import_test_cases(prepared, path=str(csv_path))
        assert result["ok"] is True
        assert result["renumbered_count"] == 1
        ids = [c.case_id for c in session.cases]
        assert len(ids) == len(set(ids))

    def test_import_test_cases_missing_file(self, prepared):
        result = import_test_cases(prepared, path="/nonexistent/file.csv")
        assert result["ok"] is False
        assert "不存在" in result["error"]

    def test_clear_requirement_context(self, prepared, session):
        result = clear_requirement_context(prepared)
        assert result["ok"] is True
        assert session.requirement_text == ""
        assert session.cases == []
        assert session.source_files == []


class FakeToolLLM:
    """模拟支持原生工具调用的 LLM"""

    supports_tools = True

    def __init__(self, script):
        self.script = script
        self.index = 0

    def chat_with_tools(self, messages, tools):
        step = self.script[self.index]
        self.index += 1
        return step

    def generate(self, prompt, system_prompt=None):  # pragma: no cover - not used
        raise AssertionError("native 模式不应调用 generate")


def _tool_orchestration_script():
    parse_args = json.dumps({"text": REQUIREMENT}, ensure_ascii=False)
    gen_args = json.dumps({"mode": "template", "min_cases": 5}, ensure_ascii=False)
    return [
        {
            "content": "",
            "tool_calls": [{"id": "c1", "name": "parse_requirements", "arguments": parse_args}],
            "assistant_message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "type": "function",
                                "function": {"name": "parse_requirements", "arguments": parse_args}}],
            },
        },
        {
            "content": "",
            "tool_calls": [{"id": "c2", "name": "generate_test_cases", "arguments": gen_args}],
            "assistant_message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c2", "type": "function",
                                "function": {"name": "generate_test_cases", "arguments": gen_args}}],
            },
        },
        {"content": "已完成用例生成。", "tool_calls": [], "assistant_message": {"role": "assistant", "content": "已完成用例生成。"}},
    ]


class TestAgentNativeLoop:
    def test_multi_step_tool_calls(self, session, llm_env):
        agent = TestAgent(FakeToolLLM(_tool_orchestration_script()), llm_env)
        events = []
        answer = agent.run(session, "生成用例", lambda t, d: events.append((t, d)))

        assert answer == "已完成用例生成。"
        assert session.cases
        tool_events = [d["name"] for t, d in events if t == "tool_call"]
        assert tool_events == ["parse_requirements", "generate_test_cases"]
        assert any(t == "assistant" for t, _ in events)


class FakeJsonLLM:
    """模拟不支持原生工具调用的 LLM（走 JSON 协议）"""

    supports_tools = False

    def __init__(self, replies):
        self.replies = replies
        self.index = 0

    def generate(self, prompt, system_prompt=None):
        reply = self.replies[self.index]
        self.index += 1
        return reply

    def chat_with_tools(self, messages, tools):  # pragma: no cover
        raise NotImplementedError


class TestAgentJsonFallback:
    def test_json_protocol_loop(self, session, llm_env):
        replies = [
            json.dumps({"action": "parse_requirements", "action_input": {"text": REQUIREMENT}}, ensure_ascii=False),
            json.dumps({"action": "generate_test_cases", "action_input": {"mode": "template", "min_cases": 5}}, ensure_ascii=False),
            json.dumps({"final_answer": "完成"}, ensure_ascii=False),
        ]
        agent = TestAgent(FakeJsonLLM(replies), llm_env)
        answer = agent.run(session, "生成用例")
        assert answer == "完成"
        assert session.cases
