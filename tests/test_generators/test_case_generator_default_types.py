from __future__ import annotations

from test_tool.core.config import GenerationConfig
from test_tool.core.models import RequirementSection
from test_tool.generators.case_generator import sections_to_test_cases


def _section(title: str, content: list[str]) -> RequirementSection:
    return RequirementSection(level=2, title=title, content=content)


def test_default_generation_only_contains_functional_types():
    sections = [_section("登录模块", ["支持账号密码登录，登录成功后进入首页。"])]
    cases = sections_to_test_cases(sections, GenerationConfig())

    assert cases
    assert {case.case_type for case in cases} <= {"功能测试", "核心功能测试"}


def test_explicitly_requested_type_is_generated():
    sections = [
        _section("登录模块", ["支持账号密码登录，登录成功后进入首页。"]),
        _section("安全要求", ["需要进行安全测试，防止暴力破解。"]),
    ]
    cases = sections_to_test_cases(sections, GenerationConfig())
    case_types = {case.case_type for case in cases}

    assert "功能测试" in case_types or "核心功能测试" in case_types
    assert "安全测试" in case_types
