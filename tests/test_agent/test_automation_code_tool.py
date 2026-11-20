from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from test_tool.agent.session import create_session
from test_tool.agent.tools import (
    ToolContext,
    generate_automation_code,
    generate_test_cases,
    parse_requirements,
    run_automation_code,
)
from test_tool.core.models import TestCase

REQUIREMENT = """# 登录模块
- 支持账号密码登录
- 密码错误应提示
# 订单模块
- 新增订单
- 取消订单
"""


@pytest.fixture
def session(tmp_path: Path):
    return create_session("t-code", "t-code", tmp_path / "uploads", tmp_path / "outputs")


@pytest.fixture
def llm_env():
    return SimpleNamespace(
        provider="deepseek", model_name="glm-5.3", api_key=None, base_url=None,
        vision_provider=None, vision_model_name=None, vision_api_key=None, vision_base_url=None,
    )


def make_ctx(session, llm_env):
    return ToolContext(session=session, llm_client=None, llm_env=llm_env, emit=lambda *_: None)


class _FakeSmartClient:
    def __init__(self):
        self.calls = []

    def generate(self, prompt, system_prompt=None, **kwargs):
        self.calls.append(prompt)
        return (
            "page.goto(BASE_URL)\n"
            "page.get_by_role('button', name='操作').click()\n"
            "expect(page.get_by_text('成功')).to_be_visible()"
        )


def _fill_cases(session):
    session.cases = [
        TestCase("TC-000001", "登录模块", "账号密码登录", "验证登录", "已注册",
                 "1. 打开登录页\n2. 输入账号密码\n3. 点击登录", "跳转首页", "功能测试", "P0"),
        TestCase("TC-000002", "登录模块", "密码错误提示", "验证提示", "已注册",
                 "1. 输入错误密码", "提示错误", "异常测试", "P1"),
        TestCase("TC-000003", "订单模块", "新增订单", "验证下单", "已登录",
                 "1. 点击新增", "创建成功", "功能测试", "P0"),
    ]


class TestGenerateAutomationCode:
    def test_registered_in_handlers_and_schemas(self):
        from test_tool.agent.tools import TOOL_HANDLERS, TOOL_SCHEMAS

        names = {t["function"]["name"] for t in TOOL_SCHEMAS}
        assert "generate_automation_code" in names
        assert "generate_automation_code" in TOOL_HANDLERS

    def test_requires_cases(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        result = generate_automation_code(ctx)
        assert result["ok"] is False
        assert "generate_test_cases" in result["error"]

    def test_template_mode_full(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        _fill_cases(session)
        result = generate_automation_code(ctx, mode="template")
        assert result["ok"] is True
        assert result["mode"] == "template"
        assert result["selected_cases"] == 3
        assert result["syntax_ok"] is True
        code_file = session.output_dir / "test_automation.py"
        assert code_file.exists()
        code = code_file.read_text(encoding="utf-8")
        assert "test_tc_000001" in code
        assert "class Test" in code
        assert result["code_file"]["url"] == "/download/t-code/test_automation.py"

    def test_default_generates_one_regression_file_with_case_methods(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        _fill_cases(session)

        result = generate_automation_code(ctx, mode="template")

        assert result["ok"] is True
        assert result["generated_cases"] == 3
        assert len(result["case_methods"]) == 3
        assert [item["case_id"] for item in result["case_methods"]] == [
            "TC-000001", "TC-000002", "TC-000003",
        ]
        code_path = session.output_dir / "test_automation.py"
        code = code_path.read_text(encoding="utf-8")
        assert "整体回归测试脚本" in code
        assert code.count("原始操作步骤:") == 3
        assert code.count("原始预期结果:") == 3
        for item in result["case_methods"]:
            assert f"def {item['method_name']}(" in code
        assert list(session.output_dir.glob("test_tc_*.py")) == []

    def test_positive_max_cases_limits_generation(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        _fill_cases(session)

        result = generate_automation_code(ctx, mode="template", max_cases=2)

        assert result["ok"] is True
        assert result["selected_cases"] == 3
        assert result["generated_cases"] == 2
        assert len(result["case_methods"]) == 2

    def test_filter_by_module(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        _fill_cases(session)
        result = generate_automation_code(ctx, mode="template", module="订单模块")
        assert result["ok"] is True
        assert result["selected_cases"] == 1
        assert (session.output_dir / "test_automation_订单模块.py").exists()

    def test_filter_by_case_ids(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        _fill_cases(session)
        result = generate_automation_code(ctx, mode="template", case_ids=["TC-000001", "TC-000002"])
        assert result["ok"] is True
        assert result["selected_cases"] == 2

    def test_filter_missing_ids(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        _fill_cases(session)
        result = generate_automation_code(ctx, mode="template", case_ids=["TC-999999"])
        assert result["ok"] is False
        assert "TC-999999" in result["error"]

    def test_filter_missing_module(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        _fill_cases(session)
        result = generate_automation_code(ctx, mode="template", module="不存在模块")
        assert result["ok"] is False

    def test_smart_without_key_falls_back_template(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        _fill_cases(session)
        result = generate_automation_code(ctx, mode="smart")
        assert result["ok"] is True
        assert result["mode"] == "template"

    def test_smart_mode_generates_case_by_case(self, session, llm_env):
        llm_env.api_key = "test-key"
        client = _FakeSmartClient()
        events = []
        ctx = ToolContext(
            session=session, llm_client=client, llm_env=llm_env,
            emit=lambda t, d: events.append((t, d)),
        )
        _fill_cases(session)

        result = generate_automation_code(ctx, mode="smart")

        assert result["ok"] is True
        assert result["mode"] == "smart"
        assert result["generated_cases"] == 3
        assert result["syntax_ok"] is True
        assert len(client.calls) == 3
        code = (session.output_dir / "test_automation.py").read_text(encoding="utf-8")
        assert "def test_tc_000001" in code
        assert "def test_tc_000003" in code
        assert len(result["case_methods"]) == 3

        generating = [d for t, d in events if t == "progress" and d.get("stage") == "generating"]
        assert generating
        assert all(d["total"] == 3 for d in generating)
        assert any("1/3" in d["message"] for d in generating)

    def test_progress_events_emitted(self, session, llm_env):
        events = []
        ctx = ToolContext(
            session=session, llm_client=None, llm_env=llm_env,
            emit=lambda t, d: events.append((t, d)),
        )
        _fill_cases(session)
        generate_automation_code(ctx, mode="template")
        assert any(t == "progress" for t, _ in events)

    def test_export_files_registered(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        _fill_cases(session)
        result = generate_automation_code(ctx, mode="template")
        assert result["files"][-1]["format"] == "python"


def _write_simple_automation(session, fail: bool = False):
    session.output_dir.mkdir(parents=True, exist_ok=True)
    body = "    assert False, '预期失败'" if fail else "    assert True"
    (session.output_dir / "test_automation.py").write_text(
        "def test_tc_000001():\n" + body + "\n",
        encoding="utf-8",
    )


class TestRunAutomationCode:
    def test_registered_in_handlers_and_schemas(self):
        from test_tool.agent.tools import TOOL_HANDLERS, TOOL_SCHEMAS

        names = {t["function"]["name"] for t in TOOL_SCHEMAS}
        assert "run_automation_code" in names
        assert "run_automation_code" in TOOL_HANDLERS

    def test_requires_generated_script(self, session, llm_env):
        ctx = make_ctx(session, llm_env)
        result = run_automation_code(ctx)
        assert result["ok"] is False
        assert "generate_automation_code" in result["error"]

    def test_runs_script_and_records_results(self, session, llm_env):
        _write_simple_automation(session)
        events = []
        ctx = ToolContext(
            session=session, llm_client=None, llm_env=llm_env,
            emit=lambda t, d: events.append((t, d)),
        )

        result = run_automation_code(ctx)

        assert result["ok"] is True
        assert result["all_passed"] is True
        assert result["total"] == 1
        assert result["passed"] == 1
        assert result["failed"] == 0
        assert result["case_results"][0]["case_id"] == "TC-000001"
        assert result["case_results"][0]["status"] == "passed"
        assert session.execution_runs
        assert session.status_summary()["case_execution_status"]["TC-000001"] == "passed"
        assert result["report_file"]["url"].startswith("/download/t-code/execution_")
        assert next(session.output_dir.glob("execution_*_report.json")).is_file()
        assert any(t == "progress" and d.get("stage") == "executing" for t, d in events)

    def test_failed_case_is_recorded_and_reported(self, session, llm_env):
        _write_simple_automation(session, fail=True)
        ctx = make_ctx(session, llm_env)

        result = run_automation_code(ctx)

        assert result["ok"] is True
        assert result["all_passed"] is False
        assert result["failed"] == 1
        assert result["case_results"][0]["status"] == "failed"
        assert "预期失败" in result["case_results"][0]["message"]
        assert session.status_summary()["latest_execution"]["failed"] == 1
