from __future__ import annotations

from typing import Any, Dict, List

from test_tool.core.models import RequirementSection
from test_tool.generators.document_understanding import (
    ROLE_BACKGROUND,
    ROLE_EXISTING_CASE,
    ROLE_MIXED,
    ROLE_PROCESS,
    ROLE_REQUIREMENT,
    ROLE_TEST_RECORD_TEMPLATE,
    DocumentUnderstanding,
    understand_document,
)


class FakeLLM:
    def __init__(self, responses: List[Dict[str, Any]] | Exception):
        self.responses = responses
        self.calls: List[Dict[str, str]] = []

    def generate_json(self, prompt: str, system_prompt: str = ""):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if isinstance(self.responses, Exception):
            raise self.responses
        if isinstance(self.responses, dict):
            return self.responses
        index = min(len(self.calls) - 1, len(self.responses) - 1)
        return self.responses[index]


def _section(title: str, *lines: str, level: int = 2) -> RequirementSection:
    return RequirementSection(level=level, title=title, content=list(lines))


def test_mixed_document_roles_and_usable_sections():
    sections = [
        _section("登录需求", "用户输入账号密码，点击登录。"),
        _section("下单流程", "1. 选择商品 2. 提交订单 3. 支付"),
        _section("已有用例表", "用例编号 | 用例名称 | 操作步骤 | 预期结果"),
        _section("测试记录模板", "用例编号 | 测试步骤 | 预期结果 | 实际结果 | 执行结果 | 测试日期"),
        _section("项目背景", "本项目用于统一管理订单。"),
    ]
    llm = FakeLLM({
        "document_type": "mixed",
        "document_summary": "包含登录需求、下单流程和一份测试记录模板。",
        "sections": [
            {"index": 1, "title": "登录需求", "role": ROLE_REQUIREMENT, "testable": True, "summary": "账号密码登录"},
            {"index": 2, "title": "下单流程", "role": ROLE_PROCESS, "testable": True, "summary": "下单三步流程"},
            {"index": 3, "title": "已有用例表", "role": ROLE_EXISTING_CASE, "testable": False, "summary": "已有用例"},
            {"index": 4, "title": "测试记录模板", "role": ROLE_TEST_RECORD_TEMPLATE, "testable": False, "summary": "空模板"},
            {"index": 5, "title": "项目背景", "role": ROLE_BACKGROUND, "testable": False, "summary": "背景"},
        ],
        "non_requirements": ["测试记录模板只是表格模板"],
        "ambiguities": [],
    })

    understanding, usable = understand_document(llm, sections)

    assert understanding.document_type == "mixed"
    assert understanding.llm_used is True
    assert [s.title for s in usable] == ["登录需求", "下单流程"]
    assert understanding.role_for(4, sections[4]) == ROLE_BACKGROUND
    assert understanding.role_for(3, sections[3]) == ROLE_TEST_RECORD_TEMPLATE
    assert understanding.role_for(1, sections[1]) == ROLE_PROCESS
    assert "下单流程" in understanding.prompt_context()


def test_matches_section_by_index_even_when_llm_renames_title():
    sections = [
        _section("一、账号登录", "输入账号密码登录"),
        _section("二、空模板", "执行结果 | 备注"),
    ]
    llm = FakeLLM({
        "document_type": "mixed",
        "document_summary": "登录需求和空模板",
        "sections": [
            {"index": 1, "title": "账号登录（LLM 简称）", "role": "requirement", "testable": True},
            {"index": 2, "title": "记录模板", "role": "test_record_template", "testable": False},
        ],
    })

    understanding, usable = understand_document(llm, sections)

    assert [s.title for s in usable] == ["一、账号登录"]
    assert understanding.role_for(0, sections[0]) == ROLE_REQUIREMENT
    assert understanding.role_for(1, sections[1]) == ROLE_TEST_RECORD_TEMPLATE


def test_long_document_is_chunked_without_dropping_sections():
    sections = [
        _section(f"模块{i}", *(["需求内容" * 200] * 6))
        for i in range(1, 4)
    ]

    class ChunkAwareLLM:
        def __init__(self):
            self.prompts: List[str] = []

        def generate_json(self, prompt: str, system_prompt: str = ""):
            self.prompts.append(prompt)
            import re
            indices = sorted({int(m) for m in re.findall(r"\[章节 (\d+)\]", prompt)})
            return {
                "document_type": "requirement",
                "document_summary": f"涵盖章节{indices}",
                "sections": [
                    {"index": i, "title": f"模块{i}", "role": "requirement", "testable": True}
                    for i in indices
                ],
            }

    llm = ChunkAwareLLM()
    understanding, usable = understand_document(llm, sections, max_chars=1200)

    assert len(llm.prompts) > 1
    assert len(usable) == 3
    for idx in range(3):
        assert understanding.role_for(idx, sections[idx]) == ROLE_REQUIREMENT


def test_all_non_testable_sections_are_not_fallen_back_to_all():
    sections = [
        _section("测试记录模板", "用例编号 | 执行结果 | 实际结果 | 备注"),
    ]
    llm = FakeLLM({
        "document_type": "test_record_template",
        "document_summary": "只有一份测试记录模板",
        "sections": [
            {"index": 1, "title": "测试记录模板", "role": "test_record_template", "testable": False},
        ],
    })

    understanding, usable = understand_document(llm, sections)

    assert usable == []
    assert understanding.llm_used is True
    assert "测试记录模板" in understanding.prompt_context()


def test_llm_failure_falls_back_to_all_sections():
    sections = [_section("登录", "输入账号密码")]
    llm = FakeLLM(RuntimeError("network down"))

    understanding, usable = understand_document(llm, sections)

    assert usable == sections
    assert understanding.llm_used is False


def test_aliases_and_boolean_strings_are_normalized():
    sections = [
        _section("流程说明", "提交后进入审核"),
        _section("记录表", "执行结果 | 备注"),
    ]
    llm = FakeLLM({
        "document_type": "process",
        "document_summary": "流程说明及记录模板",
        "sections": [
            {"index": 1, "title": "流程说明", "role": "流程描述", "testable": "true"},
            {"index": 2, "title": "记录表", "role": "测试记录模板", "testable": "false"},
        ],
    })

    understanding, usable = understand_document(llm, sections)

    assert understanding.role_for(0, sections[0]) == ROLE_PROCESS
    assert understanding.role_for(1, sections[1]) == ROLE_TEST_RECORD_TEMPLATE
    assert [s.title for s in usable] == ["流程说明"]


def test_missing_section_in_llm_result_defaults_to_mixed_when_doc_is_mixed():
    sections = [_section("新章节", "某个可验证行为")]
    llm = FakeLLM({
        "document_type": "mixed",
        "document_summary": "混合文档",
        "sections": [],
    })

    understanding, usable = understand_document(llm, sections)

    assert understanding.role_for(0, sections[0]) == ROLE_MIXED
    assert usable == sections
