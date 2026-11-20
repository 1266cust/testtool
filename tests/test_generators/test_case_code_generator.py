from __future__ import annotations

import pytest

from test_tool.core.models import TestCase
from test_tool.generators.code_generator import generate_code_from_cases_llm


def make_cases():
    return [
        TestCase(
            "TC-000001", "登录模块", "账号密码登录", "验证登录成功", "已注册账号",
            "1. 打开登录页\n2. 输入账号密码\n3. 点击登录", "跳转首页", "功能测试", "P0",
        ),
        TestCase(
            "TC-000002", "登录模块", "密码错误提示", "验证错误提示", "已注册账号",
            "1. 输入错误密码\n2. 点击登录", "提示账号或密码错误", "异常测试", "P1",
        ),
        TestCase(
            "TC-000003", "订单模块", "新增订单", "验证下单成功", "已登录",
            "1. 点击新增订单\n2. 填写订单信息\n3. 提交", "订单创建成功", "功能测试", "P0",
        ),
    ]


class FakeLLMClient:
    def __init__(self, responses=None):
        self.calls = []
        self.responses = responses or []

    def generate(self, prompt, system_prompt=None, **kwargs):
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        if self.responses:
            return self.responses.pop(0)
        return (
            "page.goto(BASE_URL)\n"
            "page.get_by_role('button', name='提交').click()\n"
            "expect(page.get_by_text('操作成功')).to_be_visible()"
        )


class TestGenerateCodeFromCasesLLM:
    def test_generates_one_llm_call_per_case(self):
        cases = make_cases()
        client = FakeLLMClient()

        result = generate_code_from_cases_llm(cases, client, base_url="https://demo.test")

        assert len(client.calls) == 3
        # 每次请求只包含一条用例，避免批量转换丢失细节
        for call in client.calls:
            assert call["prompt"].count("【TC-") == 1
        assert "https://demo.test" in result.code
        assert "class Test登录模块" in result.code
        assert "class Test订单模块" in result.code
        assert "def test_tc_000001" in result.code
        assert "def test_tc_000003" in result.code
        compile(result.code, "<generated>", "exec")
        assert len(result.case_methods) == 3
        for method, case in zip(result.case_methods, cases):
            assert method["case_id"] == case.case_id
            assert result.code.count(f"def {method['method_name']}(") == 1
        assert result.code.count("原始操作步骤:") == 3
        assert result.code.count("原始预期结果:") == 3
        assert "整体回归测试脚本" in result.code

    def test_invalid_body_falls_back_but_keeps_file_compilable(self):
        cases = make_cases()
        client = FakeLLMClient(
            responses=[
                "这不是合法的 Python 代码!!!",
                "page.goto(BASE_URL)",
                "expect(page.get_by_text('ok')).to_be_visible()",
            ]
        )

        result = generate_code_from_cases_llm(cases, client)

        assert "回退为用例骨架" in result.code
        assert "1 条用例生成结果无效" in "\n".join(result.integration_instructions)
        compile(result.code, "<generated>", "exec")

    def test_requires_cases(self):
        with pytest.raises(ValueError):
            generate_code_from_cases_llm([], FakeLLMClient())

    def test_multiline_preconditions_are_valid_python_comments(self):
        case = TestCase(
            "TC-000101", "登录模块", "多行预置条件", "验证脚本可编译",
            "1. 已注册账号\n2. 账号已启用\n3. 网络可访问",
            "1. 打开登录页", "登录成功", "功能测试", "P0",
        )

        result = generate_code_from_cases_llm([case], FakeLLMClient())

        precondition_lines = [
            line for line in result.code.splitlines()
            if "已注册账号" in line or "账号已启用" in line or "网络可访问" in line
        ]
        assert len(precondition_lines) == 3
        assert all(line.lstrip().startswith("#") for line in precondition_lines)
        compile(result.code, "<generated>", "exec")

    def test_comment_then_extra_indent_falls_back_to_skeleton(self):
        case = TestCase(
            "TC-000102", "登录模块", "缩进异常输出", "验证坏输出会被回退",
            "无", "1. 打开登录页", "页面可见", "功能测试", "P0",
        )
        client = FakeLLMClient(
            responses=[
                "# 预置条件\n    page.goto(BASE_URL)\n    expect(page).to_have_url(BASE_URL)"
            ]
        )

        result = generate_code_from_cases_llm([case], client)

        assert "回退为用例骨架" in result.code
        compile(result.code, "<generated>", "exec")
