from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from test_tool.agent.session import create_session
from test_tool.agent.tools import ToolContext, generate_test_cases, parse_requirements

REQUIREMENT = """# 登录模块
- 支持账号密码登录
- 支持验证码登录
- 密码错误应提示
"""


@pytest.fixture
def session(tmp_path: Path):
    return create_session("t-progress", "t-progress", tmp_path / "uploads", tmp_path / "outputs")


@pytest.fixture
def llm_env():
    return SimpleNamespace(
        provider="deepseek", model_name="glm-5.3", api_key=None, base_url=None,
        vision_provider=None, vision_model_name=None, vision_api_key=None, vision_base_url=None,
    )


class TestGenerationProgress:
    def test_template_mode_emits_progress(self, session, llm_env):
        events = []
        ctx = ToolContext(
            session=session, llm_client=None, llm_env=llm_env,
            emit=lambda t, d: events.append((t, d)),
        )
        parse_requirements(ctx, text=REQUIREMENT)
        result = generate_test_cases(ctx, mode="template", min_cases=5)
        assert result["ok"] is True

        progress_events = [d for t, d in events if t == "progress"]
        # 模板模式也应至少有 parsing 阶段进度
        assert progress_events, "应产生 progress 事件"
        assert all("stage" in d and "message" in d for d in progress_events)

    def test_callback_exception_swallowed(self, session, llm_env):
        def bad_emit(event_type, data):
            if event_type == "progress":
                raise RuntimeError("emit broken")

        ctx = ToolContext(session=session, llm_client=None, llm_env=llm_env, emit=bad_emit)
        parse_requirements(ctx, text=REQUIREMENT)
        result = generate_test_cases(ctx, mode="template", min_cases=5)
        # 回调异常不影响生成
        assert result["ok"] is True

    def test_smart_mode_without_key_emits_progress(self, session, llm_env):
        events = []
        ctx = ToolContext(
            session=session, llm_client=None, llm_env=llm_env,
            emit=lambda t, d: events.append((t, d)),
        )
        parse_requirements(ctx, text=REQUIREMENT)
        # smart 但无 key -> 回落 template，仍有进度
        result = generate_test_cases(ctx, mode="smart", min_cases=5)
        assert result["ok"] is True
        assert result["mode"] == "template"
        assert any(t == "progress" for t, _ in events)
